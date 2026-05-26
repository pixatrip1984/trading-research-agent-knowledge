"""
F2 de v8: encoder multi-escala (3 ramas GRU) + salidas continuas.

Arquitectura:
  Input: ventana deslizante de SEQ_LEN=48 velas × N features

  Tres ramas GRU paralelas sobre distintas resoluciones temporales:
    - Micro : últimas 12 velas  (5m nativo)    → hidden 32
    - Meso  : 48 → pool 3:1 → 16 velas (15m)  → hidden 32
    - Macro : 48 → pool 6:1 →  8 velas (30m)  → hidden 32

  Fused: concat [32,32,32] → 96-dim
  Head MLP: 96 → 64 → 32

  Salidas continuas (sin gate discreto):
    direction_score  ∈ [-1, 1]   tanh  — dirección + convicción
    magnitude        ∈ [ 0, 1]   sigmoid — qué tan tradeable
    vol_forecast     ≥ 0         softplus — auxiliar

Labels: triple-barrier vol-adjusted de F1
  Preset recomendado por F1: TIMEOUT=12, TP=1.25, SL=1.00,
  SIGMA_FLOOR=0.001, SIGMA_CAP=0.007

Decisión de trading:
  BUY  si direction_score >  DIR_THR  y magnitude > MAG_THR
  SELL si direction_score < -DIR_THR  y magnitude > MAG_THR
  HOLD en otro caso
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from torch.utils.data import DataLoader, Dataset

from iteracion8f1_common import (
    DEVICE,
    LABEL_BUY,
    LABEL_HOLD,
    LABEL_SELL,
    RECENT_DAYS,
    TRAIN_END,
    VAL_END,
    SimpleStandardScaler,
    build_f1_frame,
    maybe_limit,
    selection_value,
    simulate_pnl,
)


BASE_DIR = Path(__file__).parent

# ── configuración por env-vars ──────────────────────────────────────────────
RUN_NAME    = os.getenv("RUN_NAME",    "v8f2_smoke")
OUT_DIR     = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START  = os.getenv("DATA_START",  "2022-01-01")

# Labels F1 (usar preset del agente)
VOL_LOOKBACK = int(os.getenv("VOL_LOOKBACK", "288"))
TIMEOUT_BARS = int(os.getenv("TIMEOUT_BARS", "12"))
TP_MULT      = float(os.getenv("TP_MULT",    "1.25"))
SL_MULT      = float(os.getenv("SL_MULT",    "1.00"))
SIGMA_FLOOR  = float(os.getenv("SIGMA_FLOOR","0.0010"))
SIGMA_CAP    = float(os.getenv("SIGMA_CAP",  "0.0070"))

# Arquitectura multi-escala
SEQ_LEN      = int(os.getenv("SEQ_LEN",     "48"))    # ventana total (4h)
GRU_HIDDEN   = int(os.getenv("GRU_HIDDEN",  "32"))    # hidden por rama
HEAD_H1      = int(os.getenv("HEAD_H1",     "64"))
HEAD_H2      = int(os.getenv("HEAD_H2",     "32"))
DROPOUT      = float(os.getenv("DROPOUT",   "0.10"))

# Entrenamiento
EPOCHS          = int(os.getenv("EPOCHS",          "20"))
BS              = int(os.getenv("BS",              "512"))
LR              = float(os.getenv("LR",            "5e-4"))
WD              = float(os.getenv("WD",            "1e-5"))
RECENCY_LAMBDA  = float(os.getenv("RECENCY_LAMBDA","3.0"))
PRINT_EVERY     = int(os.getenv("PRINT_EVERY",     "1"))
MIN_VAL_TRADES  = int(os.getenv("MIN_VAL_TRADES",  "20"))

# Pesos de loss
W_DIR  = float(os.getenv("W_DIR",  "1.0"))
W_MAG  = float(os.getenv("W_MAG",  "0.8"))
W_VOL  = float(os.getenv("W_VOL",  "0.2"))
DIR_HOLD_WEIGHT = float(os.getenv("DIR_HOLD_WEIGHT", "0.25"))
DIR_ACTIVE_WEIGHT = float(os.getenv("DIR_ACTIVE_WEIGHT", "1.00"))
DIR_BUY_WEIGHT = float(os.getenv("DIR_BUY_WEIGHT", "1.00"))
DIR_SELL_WEIGHT = float(os.getenv("DIR_SELL_WEIGHT", "1.00"))
MAG_SCALE = float(os.getenv("MAG_SCALE", "0.90"))
MAG_SHIFT = float(os.getenv("MAG_SHIFT", "1.25"))
MAG_TIME_DECAY = float(os.getenv("MAG_TIME_DECAY", "0.35"))
MAG_HOLD_TARGET = float(os.getenv("MAG_HOLD_TARGET", "0.00"))
MAG_HOLD_WEIGHT = float(os.getenv("MAG_HOLD_WEIGHT", "1.00"))
MAG_ACTIVE_WEIGHT = float(os.getenv("MAG_ACTIVE_WEIGHT", "1.00"))
CLASS_BALANCE_POWER = float(os.getenv("CLASS_BALANCE_POWER", "0.00"))
BUY_SAMPLE_MULT = float(os.getenv("BUY_SAMPLE_MULT", "1.00"))
SELL_SAMPLE_MULT = float(os.getenv("SELL_SAMPLE_MULT", "1.00"))
HOLD_SAMPLE_MULT = float(os.getenv("HOLD_SAMPLE_MULT", "1.00"))

# Límites opcionales de datos
LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL   = int(os.getenv("LIMIT_VAL",   "0"))

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

print(f"Device: {DEVICE}")
print(f"RUN_NAME={RUN_NAME}  SEQ_LEN={SEQ_LEN}  TIMEOUT={TIMEOUT_BARS}  TP={TP_MULT}σ  SL={SL_MULT}σ")
print(f"EPOCHS={EPOCHS}  BS={BS}  LR={LR}  RECENCY_LAMBDA={RECENCY_LAMBDA}")


# ── modelo ───────────────────────────────────────────────────────────────────

class MultiScaleGRU(nn.Module):
    """
    Tres ramas GRU paralelas a distintas resoluciones + head continuo.

    Micro : últimas 12 velas en 5m nativo
    Meso  : promedio 3:1 sobre las 48 velas → 16 pasos de 15m
    Macro : promedio 6:1 sobre las 48 velas →  8 pasos de 30m

    Salidas:
      direction_score  ∈ [-1,1]  (tanh)
      magnitude        ∈ [0,1]   (sigmoid)
      vol_forecast     ≥ 0       (softplus, auxiliar)
    """
    def __init__(self, n_feat: int, seq_len: int, gru_hidden: int,
                 head_h1: int, head_h2: int, dropout: float):
        super().__init__()
        assert seq_len % 6 == 0, "SEQ_LEN debe ser múltiplo de 6"
        self.seq_len = seq_len
        self.n_micro = 12
        self.n_meso  = seq_len // 3   # 16 pasos de 15m
        self.n_macro = seq_len // 6   # 8 pasos de 30m

        self.gru_micro = nn.GRU(n_feat, gru_hidden, num_layers=1, batch_first=True)
        self.gru_meso  = nn.GRU(n_feat, gru_hidden, num_layers=1, batch_first=True)
        self.gru_macro = nn.GRU(n_feat, gru_hidden, num_layers=1, batch_first=True)
        self.attn_micro = nn.Linear(gru_hidden, 1)
        self.attn_meso = nn.Linear(gru_hidden, 1)
        self.attn_macro = nn.Linear(gru_hidden, 1)

        fused = gru_hidden * 3
        self.head = nn.Sequential(
            nn.Linear(fused, head_h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_h1, head_h2), nn.ReLU(),
        )
        self.dir_head = nn.Linear(head_h2, 1)
        self.mag_head = nn.Linear(head_h2, 1)
        self.vol_head = nn.Linear(head_h2, 1)

    @staticmethod
    def _attn_pool(seq_out: torch.Tensor, attn_layer: nn.Linear) -> torch.Tensor:
        scores = attn_layer(seq_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(seq_out * weights.unsqueeze(-1), dim=1)

    def forward(self, x: torch.Tensor):
        # x: [B, SEQ_LEN, F]
        B, T, Nf = x.shape

        # Micro: últimas 12 velas sin downsampling
        x_micro = x[:, -self.n_micro:, :]                # [B, 12, F]
        o_micro, _ = self.gru_micro(x_micro)
        h_micro = self._attn_pool(o_micro, self.attn_micro)

        # Meso: pool 3:1 → [B, 16, F]
        x_meso = x.reshape(B, self.n_meso, 3, Nf).mean(2)
        o_meso, _ = self.gru_meso(x_meso)
        h_meso = self._attn_pool(o_meso, self.attn_meso)

        # Macro: pool 6:1 → [B, 8, F]
        x_macro = x.reshape(B, self.n_macro, 6, Nf).mean(2)
        o_macro, _ = self.gru_macro(x_macro)
        h_macro = self._attn_pool(o_macro, self.attn_macro)

        fused = torch.cat([h_micro, h_meso, h_macro], dim=1)           # [B, 3H]
        h = self.head(fused)                                            # [B, head_h2]

        direction = torch.tanh(self.dir_head(h)).squeeze(-1)            # [B]
        magnitude = torch.sigmoid(self.mag_head(h)).squeeze(-1)         # [B]
        vol_pred  = F_nn.softplus(self.vol_head(h)).squeeze(-1)         # [B]
        return direction, magnitude, vol_pred


# ── dataset de secuencias deslizantes ────────────────────────────────────────

class SeqDataset(Dataset):
    """
    Construye secuencias [SEQ_LEN, F] en __getitem__ sin pre-alocar
    toda la memoria. Cada muestra i corresponde a la vela i + SEQ_LEN-1
    del array original (i=0 es la primera vela con ventana completa).
    """
    def __init__(self, x: np.ndarray, y_cls: np.ndarray,
                 y_dir_signed: np.ndarray, y_mag: np.ndarray, y_vol: np.ndarray,
                 seq_len: int, weights: np.ndarray | None = None):
        assert len(x) >= seq_len
        self.x      = x               # [N, F]
        self.y_cls  = y_cls           # [N] int  (0=SELL,1=HOLD,2=BUY)
        self.y_dir_signed = y_dir_signed   # [N] float [-1,0,1]
        self.y_mag  = y_mag           # [N] float
        self.y_vol  = y_vol           # [N] float
        self.seq_len = seq_len
        self.offset  = seq_len - 1
        self.weights = weights        # [N] float o None

    def __len__(self):
        return len(self.x) - self.offset

    def __getitem__(self, idx: int):
        i = idx + self.offset
        seq = self.x[i - self.seq_len + 1: i + 1]          # [seq_len, F]
        w   = self.weights[i] if self.weights is not None else 1.0
        return (
            torch.tensor(seq, dtype=torch.float32),
            torch.tensor(int(self.y_cls[i]), dtype=torch.long),
            torch.tensor(float(self.y_dir_signed[i]), dtype=torch.float32),
            torch.tensor(float(self.y_mag[i]),  dtype=torch.float32),
            torch.tensor(float(self.y_vol[i]),  dtype=torch.float32),
            torch.tensor(float(w), dtype=torch.float32),
        )


# ── helpers de inferencia ────────────────────────────────────────────────────

def predict_continuous(model: MultiScaleGRU, x_np: np.ndarray,
                        seq_len: int, batch_size: int = 256):
    """
    x_np: [N, F] — devuelve (dir_scores [N-seq+1], magnitudes [N-seq+1])
    Índice 0 corresponde a la vela seq_len-1 del array original.
    """
    model.eval()
    dirs, mags = [], []
    N = len(x_np) - seq_len + 1
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            seqs = np.stack([x_np[i: i + seq_len] for i in range(start, end)])
            xb   = torch.tensor(seqs, dtype=torch.float32, device=DEVICE)
            d, m, _ = model(xb)
            dirs.append(d.cpu().numpy())
            mags.append(m.cpu().numpy())
    return np.concatenate(dirs), np.concatenate(mags)


def make_actions_continuous(dir_scores: np.ndarray, magnitudes: np.ndarray,
                             dir_thr: float, mag_thr: float) -> np.ndarray:
    buy  = (dir_scores >  dir_thr) & (magnitudes > mag_thr)
    sell = (dir_scores < -dir_thr) & (magnitudes > mag_thr)
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def sweep_continuous(dir_scores, magnitudes, prices,
                     dir_thrs, mag_thrs):
    rows = []
    for dt in dir_thrs:
        for mt in mag_thrs:
            acts = make_actions_continuous(dir_scores, magnitudes, dt, mt)
            rows.append((dt, mt, simulate_pnl(acts, prices)))
    return rows


# ── construcción de targets para entrenamiento ───────────────────────────────

def build_targets(frame: pd.DataFrame):
    """
    Extrae targets del frame construido por build_f1_frame.
    - y_cls: label ternario (SELL=0, HOLD=1, BUY=2)
    - y_dir_signed: direccion continua [-1,0,1]
    - y_mag: magnitud de la oportunidad, solo alta en trades resueltos
    - y_vol: sigma del horizonte (target de vol_forecast)
    """
    y_cls = frame["tb_label"].to_numpy(dtype=np.int64)
    y_dir_signed = frame["tb_signed_label"].to_numpy(dtype=np.float32)
    resolution = frame["tb_resolution"].to_numpy(dtype=np.float32)
    timeout = max(TIMEOUT_BARS, 1)

    # Magnitud: solo cuenta la excursion del lado ganador.
    # HOLD queda en cero para no premiar barras ambiguas o timeout.
    mfe_win = np.where(
        y_cls == LABEL_BUY,  frame["tb_mfe_up"].to_numpy(dtype=np.float32),
        np.where(
            y_cls == LABEL_SELL, frame["tb_mfe_down"].to_numpy(dtype=np.float32),
            0.0,
        )
    )
    mfe_win = np.nan_to_num(mfe_win, nan=0.0)
    base_mag = 1.0 / (1.0 + np.exp(-MAG_SCALE * (mfe_win - MAG_SHIFT)))
    speed = 1.0 - np.clip((resolution - 1.0) / timeout, 0.0, 1.0)
    speed_mult = 1.0 - MAG_TIME_DECAY * (1.0 - speed)
    y_mag = np.where(y_cls == LABEL_HOLD, MAG_HOLD_TARGET, base_mag * speed_mult).astype(np.float32)
    y_mag = np.clip(y_mag, 0.0, 1.0)

    y_vol = frame["tb_sigma_h"].to_numpy(dtype=np.float32)
    y_vol = np.nan_to_num(y_vol, nan=float(np.nanmean(y_vol)))

    return y_cls, y_dir_signed, y_mag, y_vol


# ── entrenamiento ─────────────────────────────────────────────────────────────

def train_epoch(model, dl, opt, device, w_dir, w_mag, w_vol):
    model.train()
    total_loss = 0.; n = 0
    for seqs, y_cls, y_dir_signed, y_mag, y_vol, wt in dl:
        seqs  = seqs.to(device)
        y_cls = y_cls.to(device)
        y_dir_signed = y_dir_signed.to(device)
        y_mag = y_mag.to(device)
        y_vol = y_vol.to(device)
        wt    = wt.to(device)

        d_pred, m_pred, v_pred = model(seqs)

        # direction: regression firmada.
        # HOLD pesa menos; BUY/SELL empujan la orientacion de verdad.
        dir_weight = torch.where(
            y_cls == LABEL_HOLD,
            torch.full_like(y_dir_signed, DIR_HOLD_WEIGHT),
            torch.where(
                y_cls == LABEL_BUY,
                torch.full_like(y_dir_signed, DIR_ACTIVE_WEIGHT * DIR_BUY_WEIGHT),
                torch.full_like(y_dir_signed, DIR_ACTIVE_WEIGHT * DIR_SELL_WEIGHT),
            ),
        )
        l_dir = F_nn.smooth_l1_loss(d_pred, y_dir_signed, reduction="none") * dir_weight

        # magnitude: BCE
        mag_weight = torch.where(
            y_cls == LABEL_HOLD,
            torch.full_like(y_mag, MAG_HOLD_WEIGHT),
            torch.full_like(y_mag, MAG_ACTIVE_WEIGHT),
        )
        l_mag = F_nn.binary_cross_entropy(m_pred, y_mag.clamp(0, 1), reduction="none") * mag_weight

        # volatility forecast: MSE normalizado
        l_vol = (v_pred - y_vol).pow(2)

        loss_raw = w_dir * l_dir + w_mag * l_mag + w_vol * l_vol
        loss = (loss_raw * wt).sum() / wt.sum().clamp_min(1e-6)

        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * len(seqs); n += len(seqs)
    return total_loss / max(n, 1)


# ── main ──────────────────────────────────────────────────────────────────────

cfg = dict(
    vol_lookback=VOL_LOOKBACK, timeout_bars=TIMEOUT_BARS,
    tp_mult=TP_MULT, sl_mult=SL_MULT,
    sigma_floor=SIGMA_FLOOR, sigma_cap=SIGMA_CAP,
)

print(f"\nConstruyendo frame desde {DATA_START}...")
frame, feature_cols = build_f1_frame(DATA_START, cfg)
print(f"Frame total: {len(frame):,} velas | features: {len(feature_cols)}")

ts = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_frame  = maybe_limit(frame[ts <= TRAIN_END].reset_index(drop=True), LIMIT_TRAIN)
val_frame    = maybe_limit(frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True), LIMIT_VAL)
test_frame   = frame[ts > VAL_END].reset_index(drop=True)
recent_frame = frame[ts >= recent_start].reset_index(drop=True)

# distribución de labels
for name, fr in [("train", train_frame), ("val", val_frame),
                 ("test", test_frame), ("recent", recent_frame)]:
    n = len(fr)
    n_b = (fr["tb_label"] == LABEL_BUY).sum()
    n_s = (fr["tb_label"] == LABEL_SELL).sum()
    n_h = (fr["tb_label"] == LABEL_HOLD).sum()
    print(f"  {name:7s}: {n:6,}  BUY={n_b:5,} SELL={n_s:5,} HOLD={n_h:5,}")

# scaler sobre train
scaler = SimpleStandardScaler()
X_train = scaler.fit_transform(train_frame[feature_cols].to_numpy(dtype=np.float32))
X_val   = scaler.transform(val_frame[feature_cols].to_numpy(dtype=np.float32))
X_test  = scaler.transform(test_frame[feature_cols].to_numpy(dtype=np.float32))
X_rec   = scaler.transform(recent_frame[feature_cols].to_numpy(dtype=np.float32))

y_cls_tr, y_dir_tr, y_mag_tr, y_vol_tr = build_targets(train_frame)
y_cls_v,  y_dir_v,  y_mag_v,  y_vol_v  = build_targets(val_frame)
y_cls_te, y_dir_te, y_mag_te, y_vol_te = build_targets(test_frame)
y_cls_re, y_dir_re, y_mag_re, y_vol_re = build_targets(recent_frame)

# recency weighting: lineal de 1x a (1+λ)x sobre el train
recency = np.linspace(1.0, 1.0 + RECENCY_LAMBDA, len(X_train), dtype=np.float32)
class_counts = np.bincount(y_cls_tr, minlength=3).astype(np.float32)
class_balance = np.power(class_counts.sum() / np.maximum(class_counts, 1.0), CLASS_BALANCE_POWER)
class_balance = class_balance / class_balance.mean()
class_balance[LABEL_BUY] *= BUY_SAMPLE_MULT
class_balance[LABEL_SELL] *= SELL_SAMPLE_MULT
class_balance[LABEL_HOLD] *= HOLD_SAMPLE_MULT
sample_weights = recency * class_balance[y_cls_tr].astype(np.float32)

# datasets y dataloaders
train_ds = SeqDataset(X_train, y_cls_tr, y_dir_tr, y_mag_tr, y_vol_tr, SEQ_LEN, weights=sample_weights)
val_ds   = SeqDataset(X_val,   y_cls_v,  y_dir_v,  y_mag_v,  y_vol_v,  SEQ_LEN)
train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True,  num_workers=0)
# val_dl no necesario: predict_continuous es más eficiente

print(f"\nDataset train: {len(train_ds):,} seqs  val: {len(val_ds):,} seqs")
print(f"  SEQ_LEN={SEQ_LEN} → micro={12} meso={SEQ_LEN//3} macro={SEQ_LEN//6}")
print(
    "  class_balance="
    + " | ".join(
        [
            f"SELL={class_balance[LABEL_SELL]:.3f}",
            f"HOLD={class_balance[LABEL_HOLD]:.3f}",
            f"BUY={class_balance[LABEL_BUY]:.3f}",
        ]
    )
)

# modelo
n_feat = len(feature_cols)
model  = MultiScaleGRU(n_feat, SEQ_LEN, GRU_HIDDEN, HEAD_H1, HEAD_H2, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nMultiScaleGRU: {n_params:,} params  (feat={n_feat}, H={GRU_HIDDEN}x3→{HEAD_H1}→{HEAD_H2})")

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

# thresholds para val sweep
dir_thrs = [round(x, 2) for x in np.arange(0.15, 0.65, 0.05)]
mag_thrs = [round(x, 2) for x in np.arange(0.30, 0.75, 0.05)]

best_state  = None
best_metric = -1e18
best_dir_thr= dir_thrs[3]   # 0.30 seed
best_mag_thr= mag_thrs[2]   # 0.40 seed
best_test   = None
best_recent = None

for ep in range(1, EPOCHS + 1):
    train_loss = train_epoch(model, train_dl, opt, DEVICE, W_DIR, W_MAG, W_VOL)

    # validación
    d_val, m_val = predict_continuous(model, X_val, SEQ_LEN)
    prices_val   = val_frame["close"].to_numpy()[SEQ_LEN - 1:]

    best_ep_metric = -1e18
    best_ep_dt = dir_thrs[0]; best_ep_mt = mag_thrs[0]
    for dt, mt, res in sweep_continuous(d_val, m_val, prices_val, dir_thrs, mag_thrs):
        m = selection_value(res, MIN_VAL_TRADES)
        if m > best_ep_metric:
            best_ep_metric = m; best_ep_dt = dt; best_ep_mt = mt

    if best_ep_metric > best_metric:
        best_metric   = best_ep_metric
        best_dir_thr  = best_ep_dt
        best_mag_thr  = best_ep_mt
        best_state    = copy.deepcopy(model.state_dict())

        # evaluar TEST y RECENT con los mismos thresholds
        d_te, m_te = predict_continuous(model, X_test, SEQ_LEN)
        prices_te  = test_frame["close"].to_numpy()[SEQ_LEN - 1:]
        best_test  = simulate_pnl(
            make_actions_continuous(d_te, m_te, best_dir_thr, best_mag_thr), prices_te)

        d_re, m_re = predict_continuous(model, X_rec, SEQ_LEN)
        prices_re  = recent_frame["close"].to_numpy()[SEQ_LEN - 1:]
        best_recent = simulate_pnl(
            make_actions_continuous(d_re, m_re, best_dir_thr, best_mag_thr), prices_re)

    if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
        tag = "★" if best_ep_metric == best_metric else " "
        print(
            f"{tag} ep{ep:03d} loss={train_loss:.4f} "
            f"val_metric={best_ep_metric:.3f} "
            f"(dir≥{best_ep_dt:.2f} mag≥{best_ep_mt:.2f})"
            + (f"  → TEST n={best_test['n_trades']} WR={best_test['win_rate']:.1f}% PnL={best_test['pnl']:+.2f}"
               f"  REC n={best_recent['n_trades']} PnL={best_recent['pnl']:+.2f}"
               if best_ep_metric == best_metric else "")
        )

print("\n" + "=" * 72)
print(f"RESULTADO FINAL  {RUN_NAME}")
print("=" * 72)
print(f"  Thresholds: dir≥{best_dir_thr:.2f}  mag≥{best_mag_thr:.2f}")
print(f"  TEST  : n={best_test['n_trades']}  WR={best_test['win_rate']:.1f}%  PnL={best_test['pnl']:+.2f}")
print(f"          (objetivo: n>130  WR>60%  PnL>+18)")
print(f"  RECENT: n={best_recent['n_trades']}  PnL={best_recent['pnl']:+.2f}")
print(f"          (baseline meta_v6bd_ctx_v1: n=7  PnL=+1.31)")

# Guardar
model.load_state_dict(best_state)
torch.save({
    "model_state": best_state,
    "feature_cols": feature_cols,
    "scaler_mean":  scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "seq_len":      SEQ_LEN,
    "best_dir_thr": best_dir_thr,
    "best_mag_thr": best_mag_thr,
    "arch": {"n_feat": n_feat, "seq_len": SEQ_LEN, "gru_hidden": GRU_HIDDEN,
             "head_h1": HEAD_H1, "head_h2": HEAD_H2, "dropout": DROPOUT, "pooling": "attn"},
    "label_cfg": cfg,
    "target_cfg": {
        "dir_hold_weight": DIR_HOLD_WEIGHT,
        "dir_active_weight": DIR_ACTIVE_WEIGHT,
        "mag_scale": MAG_SCALE,
        "mag_shift": MAG_SHIFT,
        "mag_time_decay": MAG_TIME_DECAY,
        "mag_hold_target": MAG_HOLD_TARGET,
        "mag_hold_weight": MAG_HOLD_WEIGHT,
        "mag_active_weight": MAG_ACTIVE_WEIGHT,
        "dir_buy_weight": DIR_BUY_WEIGHT,
        "dir_sell_weight": DIR_SELL_WEIGHT,
        "w_dir": W_DIR,
        "w_mag": W_MAG,
        "w_vol": W_VOL,
        "recency_lambda": RECENCY_LAMBDA,
        "class_balance_power": CLASS_BALANCE_POWER,
        "buy_sample_mult": BUY_SAMPLE_MULT,
        "sell_sample_mult": SELL_SAMPLE_MULT,
        "hold_sample_mult": HOLD_SAMPLE_MULT,
    },
    "best_test":   best_test,
    "best_recent": best_recent,
}, OUT_DIR / "model_final.pt")

summary = {
    "version": RUN_NAME, "dir_thr": best_dir_thr, "mag_thr": best_mag_thr,
    "test":   best_test,   "recent": best_recent,
    "label_cfg": cfg,
    "target_cfg": {
        "dir_hold_weight": DIR_HOLD_WEIGHT,
        "dir_active_weight": DIR_ACTIVE_WEIGHT,
        "mag_scale": MAG_SCALE,
        "mag_shift": MAG_SHIFT,
        "mag_time_decay": MAG_TIME_DECAY,
        "mag_hold_target": MAG_HOLD_TARGET,
        "mag_hold_weight": MAG_HOLD_WEIGHT,
        "mag_active_weight": MAG_ACTIVE_WEIGHT,
        "dir_buy_weight": DIR_BUY_WEIGHT,
        "dir_sell_weight": DIR_SELL_WEIGHT,
        "w_dir": W_DIR,
        "w_mag": W_MAG,
        "w_vol": W_VOL,
        "recency_lambda": RECENCY_LAMBDA,
        "class_balance_power": CLASS_BALANCE_POWER,
        "buy_sample_mult": BUY_SAMPLE_MULT,
        "sell_sample_mult": SELL_SAMPLE_MULT,
        "hold_sample_mult": HOLD_SAMPLE_MULT,
    },
    "arch": {"seq_len": SEQ_LEN, "gru_hidden": GRU_HIDDEN, "pooling": "attn"},
}
with open(OUT_DIR / "summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(f"\nGuardado en {OUT_DIR}")

# ── barrido post-hoc completo sobre TEST ──────────────────────────────────────
model.load_state_dict(best_state)
d_te, m_te = predict_continuous(model, X_test, SEQ_LEN)
prices_te   = test_frame["close"].to_numpy()[SEQ_LEN - 1:]
d_re, m_re  = predict_continuous(model, X_rec,  SEQ_LEN)
prices_re   = recent_frame["close"].to_numpy()[SEQ_LEN - 1:]

rows = sweep_continuous(d_te, m_te, prices_te, dir_thrs, mag_thrs)
# filtro: TEST positivo + RECENT >= 0
good = []
for dt, mt, tr in rows:
    rr = simulate_pnl(make_actions_continuous(d_re, m_re, dt, mt), prices_re)
    if tr["pnl"] > 0 and rr["pnl"] >= 0:
        good.append((dt, mt, tr, rr))

good.sort(key=lambda r: r[2]["pnl"], reverse=True)
print("\nTOP_TEST (test>0 y recent>=0):")
print(f"  {'dir_thr':>7} {'mag_thr':>7} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'PnL':>7}")
print("  " + "-"*60)
for dt, mt, tr, rr in good[:15]:
    print(f"  {dt:>7.2f} {mt:>7.2f} | {tr['n_trades']:>6d} {tr['win_rate']:>5.1f}% {tr['pnl']:>+8.2f} | {rr['n_trades']:>5d} {rr['pnl']:>+7.2f}")
if not good:
    print("  (ningún punto con test>0 y recent>=0)")

good_rec = sorted(good, key=lambda r: (r[3]["n_trades"], r[2]["pnl"]), reverse=True)
print("\nTOP_RECENT_N:")
print(f"  {'dir_thr':>7} {'mag_thr':>7} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'PnL':>7}")
print("  " + "-"*60)
for dt, mt, tr, rr in good_rec[:10]:
    print(f"  {dt:>7.2f} {mt:>7.2f} | {tr['n_trades']:>6d} {tr['win_rate']:>5.1f}% {tr['pnl']:>+8.2f} | {rr['n_trades']:>5d} {rr['pnl']:>+7.2f}")
