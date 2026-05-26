"""
F3 de v8: Multi-scale GRU + attention pooling + Mixture of Experts por regimen.

Objetivo:
  - mantener la base valida de F2 (`SEQ_LEN` largo + attention pooling)
  - introducir especializacion por regimen sin cambiar labels ni dataset base
  - medir si el gate de regimen rompe el colapso monolitico observado en F2
"""
from __future__ import annotations

import copy
import hashlib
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
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RUN_NAME = os.getenv("RUN_NAME", "v8f3_moe_smoke")
OUT_DIR = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START = os.getenv("DATA_START", "2022-01-01")

# labels F1 / F2
VOL_LOOKBACK = int(os.getenv("VOL_LOOKBACK", "288"))
TIMEOUT_BARS = int(os.getenv("TIMEOUT_BARS", "12"))
TP_MULT = float(os.getenv("TP_MULT", "1.25"))
SL_MULT = float(os.getenv("SL_MULT", "1.00"))
SIGMA_FLOOR = float(os.getenv("SIGMA_FLOOR", "0.0010"))
SIGMA_CAP = float(os.getenv("SIGMA_CAP", "0.0070"))

# arquitectura
SEQ_LEN = int(os.getenv("SEQ_LEN", "72"))
GRU_HIDDEN = int(os.getenv("GRU_HIDDEN", "32"))
GATE_H1 = int(os.getenv("GATE_H1", "32"))
EXPERT_H1 = int(os.getenv("EXPERT_H1", "64"))
EXPERT_H2 = int(os.getenv("EXPERT_H2", "32"))
N_EXPERTS = int(os.getenv("N_EXPERTS", "3"))
DROPOUT = float(os.getenv("DROPOUT", "0.10"))
GATE_TEMP = float(os.getenv("GATE_TEMP", "1.0"))

# entrenamiento
EPOCHS = int(os.getenv("EPOCHS", "6"))
BS = int(os.getenv("BS", "256"))
LR = float(os.getenv("LR", "5e-4"))
WD = float(os.getenv("WD", "1e-5"))
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "3.0"))
PRINT_EVERY = int(os.getenv("PRINT_EVERY", "1"))
MIN_VAL_TRADES = int(os.getenv("MIN_VAL_TRADES", "20"))

# losses / targets
W_DIR = float(os.getenv("W_DIR", "1.0"))
W_MAG = float(os.getenv("W_MAG", "0.8"))
W_VOL = float(os.getenv("W_VOL", "0.2"))
GATE_SAMPLE_ENTROPY_WEIGHT = float(os.getenv("GATE_SAMPLE_ENTROPY_WEIGHT", "0.00"))
GATE_BALANCE_WEIGHT = float(os.getenv("GATE_BALANCE_WEIGHT", "0.03"))
DIR_HOLD_WEIGHT = float(os.getenv("DIR_HOLD_WEIGHT", "0.25"))
DIR_ACTIVE_WEIGHT = float(os.getenv("DIR_ACTIVE_WEIGHT", "1.00"))
DIR_BUY_WEIGHT = float(os.getenv("DIR_BUY_WEIGHT", "1.00"))
DIR_SELL_WEIGHT = float(os.getenv("DIR_SELL_WEIGHT", "1.00"))
MAG_SCALE = float(os.getenv("MAG_SCALE", "0.90"))
MAG_SHIFT = float(os.getenv("MAG_SHIFT", "1.25"))
MAG_TIME_DECAY = float(os.getenv("MAG_TIME_DECAY", "0.35"))
MAG_HOLD_TARGET = float(os.getenv("MAG_HOLD_TARGET", "0.00"))
MAG_HOLD_LOSS_WEIGHT = float(os.getenv("MAG_HOLD_LOSS_WEIGHT", "1.00"))
MAG_BUY_WEIGHT = float(os.getenv("MAG_BUY_WEIGHT", "1.00"))
MAG_SELL_WEIGHT = float(os.getenv("MAG_SELL_WEIGHT", "1.00"))

# barrido de operating point
DIR_THR_MIN = float(os.getenv("DIR_THR_MIN", "0.15"))
DIR_THR_MAX = float(os.getenv("DIR_THR_MAX", "0.65"))
DIR_THR_STEP = float(os.getenv("DIR_THR_STEP", "0.05"))
MAG_THR_MIN = float(os.getenv("MAG_THR_MIN", "0.30"))
MAG_THR_MAX = float(os.getenv("MAG_THR_MAX", "0.75"))
MAG_THR_STEP = float(os.getenv("MAG_THR_STEP", "0.05"))

# datos
LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL = int(os.getenv("LIMIT_VAL", "0"))

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Device: {DEVICE}")
print(f"RUN_NAME={RUN_NAME}  SEQ_LEN={SEQ_LEN}  EXPERTS={N_EXPERTS}  TIMEOUT={TIMEOUT_BARS}  TP={TP_MULT}σ  SL={SL_MULT}σ")
print(f"EPOCHS={EPOCHS}  BS={BS}  LR={LR}  RECENCY_LAMBDA={RECENCY_LAMBDA}")


class MultiScaleMoE(nn.Module):
    def __init__(
        self,
        n_feat: int,
        seq_len: int,
        regime_dim: int,
        gru_hidden: int,
        gate_h1: int,
        expert_h1: int,
        expert_h2: int,
        n_experts: int,
        dropout: float,
        gate_temp: float,
    ):
        super().__init__()
        assert seq_len % 6 == 0, "SEQ_LEN debe ser multiplo de 6"
        self.seq_len = seq_len
        self.n_micro = 12
        self.n_meso = seq_len // 3
        self.n_macro = seq_len // 6
        self.n_experts = n_experts
        self.gate_temp = gate_temp

        self.gru_micro = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.gru_meso = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.gru_macro = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.attn_micro = nn.Linear(gru_hidden, 1)
        self.attn_meso = nn.Linear(gru_hidden, 1)
        self.attn_macro = nn.Linear(gru_hidden, 1)

        fused_dim = gru_hidden * 3
        self.gate = nn.Sequential(
            nn.Linear(regime_dim, gate_h1),
            nn.ReLU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(gate_h1, n_experts),
        )

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fused_dim, expert_h1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(expert_h1, expert_h2),
                nn.ReLU(),
            )
            for _ in range(n_experts)
        ])
        self.dir_heads = nn.ModuleList([nn.Linear(expert_h2, 1) for _ in range(n_experts)])
        self.mag_heads = nn.ModuleList([nn.Linear(expert_h2, 1) for _ in range(n_experts)])
        self.vol_heads = nn.ModuleList([nn.Linear(expert_h2, 1) for _ in range(n_experts)])

    @staticmethod
    def _attn_pool(seq_out: torch.Tensor, attn_layer: nn.Linear) -> torch.Tensor:
        scores = attn_layer(seq_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(seq_out * weights.unsqueeze(-1), dim=1)

    def forward(self, x: torch.Tensor, regime_x: torch.Tensor):
        bsz, _, n_feat = x.shape
        x_micro = x[:, -self.n_micro:, :]
        o_micro, _ = self.gru_micro(x_micro)
        h_micro = self._attn_pool(o_micro, self.attn_micro)

        x_meso = x.reshape(bsz, self.n_meso, 3, n_feat).mean(2)
        o_meso, _ = self.gru_meso(x_meso)
        h_meso = self._attn_pool(o_meso, self.attn_meso)

        x_macro = x.reshape(bsz, self.n_macro, 6, n_feat).mean(2)
        o_macro, _ = self.gru_macro(x_macro)
        h_macro = self._attn_pool(o_macro, self.attn_macro)

        fused = torch.cat([h_micro, h_meso, h_macro], dim=1)
        gate_logits = self.gate(regime_x)
        gate_probs = torch.softmax(gate_logits / max(self.gate_temp, 1e-4), dim=1)

        dir_raws = []
        mag_raws = []
        vol_raws = []
        for idx in range(self.n_experts):
            h = self.experts[idx](fused)
            dir_raws.append(self.dir_heads[idx](h))
            mag_raws.append(self.mag_heads[idx](h))
            vol_raws.append(self.vol_heads[idx](h))

        dir_raw = torch.cat(dir_raws, dim=1)
        mag_raw = torch.cat(mag_raws, dim=1)
        vol_raw = torch.cat(vol_raws, dim=1)

        dir_mix = torch.sum(gate_probs * dir_raw, dim=1)
        mag_mix = torch.sum(gate_probs * mag_raw, dim=1)
        vol_mix = torch.sum(gate_probs * vol_raw, dim=1)

        direction = torch.tanh(dir_mix)
        magnitude = torch.sigmoid(mag_mix)
        vol_pred = F_nn.softplus(vol_mix)
        return direction, magnitude, vol_pred, gate_probs


class SeqDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        regime_x: np.ndarray,
        y_cls: np.ndarray,
        y_dir_signed: np.ndarray,
        y_mag: np.ndarray,
        y_vol: np.ndarray,
        seq_len: int,
        weights: np.ndarray | None = None,
    ):
        assert len(x) >= seq_len
        self.x = x
        self.regime_x = regime_x
        self.y_cls = y_cls
        self.y_dir_signed = y_dir_signed
        self.y_mag = y_mag
        self.y_vol = y_vol
        self.seq_len = seq_len
        self.offset = seq_len - 1
        self.weights = weights

    def __len__(self):
        return len(self.x) - self.offset

    def __getitem__(self, idx: int):
        i = idx + self.offset
        seq = self.x[i - self.seq_len + 1: i + 1]
        w = self.weights[i] if self.weights is not None else 1.0
        return (
            torch.tensor(seq, dtype=torch.float32),
            torch.tensor(self.regime_x[i], dtype=torch.float32),
            torch.tensor(int(self.y_cls[i]), dtype=torch.long),
            torch.tensor(float(self.y_dir_signed[i]), dtype=torch.float32),
            torch.tensor(float(self.y_mag[i]), dtype=torch.float32),
            torch.tensor(float(self.y_vol[i]), dtype=torch.float32),
            torch.tensor(float(w), dtype=torch.float32),
        )


def predict_continuous(
    model: MultiScaleMoE,
    x_np: np.ndarray,
    regime_np: np.ndarray,
    seq_len: int,
    batch_size: int = 256,
    return_gate: bool = False,
):
    model.eval()
    dirs, mags = [], []
    gates = []
    n_rows = len(x_np) - seq_len + 1
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            seqs = np.stack([x_np[i:i + seq_len] for i in range(start, end)])
            reg = regime_np[start + seq_len - 1:end + seq_len - 1]
            xb = torch.tensor(seqs, dtype=torch.float32, device=DEVICE)
            rb = torch.tensor(reg, dtype=torch.float32, device=DEVICE)
            d, m, _, gate = model(xb, rb)
            dirs.append(d.cpu().numpy())
            mags.append(m.cpu().numpy())
            if return_gate:
                gates.append(gate.cpu().numpy())
    if not return_gate:
        return np.concatenate(dirs), np.concatenate(mags)
    return np.concatenate(dirs), np.concatenate(mags), np.concatenate(gates)


def gate_stats(gate_probs: np.ndarray) -> tuple[np.ndarray, float]:
    mean_gate = gate_probs.mean(axis=0)
    entropy = float(-(gate_probs * np.log(np.clip(gate_probs, 1e-8, 1.0))).sum(axis=1).mean())
    return mean_gate, entropy


def make_actions_continuous(dir_scores: np.ndarray, magnitudes: np.ndarray, dir_thr: float, mag_thr: float) -> np.ndarray:
    buy = (dir_scores > dir_thr) & (magnitudes > mag_thr)
    sell = (dir_scores < -dir_thr) & (magnitudes > mag_thr)
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def sweep_continuous(dir_scores, magnitudes, prices, dir_thrs, mag_thrs):
    rows = []
    for dt in dir_thrs:
        for mt in mag_thrs:
            acts = make_actions_continuous(dir_scores, magnitudes, dt, mt)
            rows.append((dt, mt, simulate_pnl(acts, prices)))
    return rows


def build_targets(frame: pd.DataFrame):
    y_cls = frame["tb_label"].to_numpy(dtype=np.int64)
    y_dir_signed = frame["tb_signed_label"].to_numpy(dtype=np.float32)
    resolution = frame["tb_resolution"].to_numpy(dtype=np.float32)
    timeout = max(TIMEOUT_BARS, 1)

    mfe_win = np.where(
        y_cls == LABEL_BUY, frame["tb_mfe_up"].to_numpy(dtype=np.float32),
        np.where(y_cls == LABEL_SELL, frame["tb_mfe_down"].to_numpy(dtype=np.float32), 0.0),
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


def build_regime_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    ts = pd.to_datetime(frame["timestamp"])
    close = pd.Series(frame["close"].to_numpy(dtype=np.float64))
    log_close = np.log(close)
    ret_1 = log_close.diff()
    sigma_24h = ret_1.rolling(288, min_periods=288).std() * np.sqrt(288)

    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std()
    bb_width = (4.0 * std20 / sma20.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    trend_strength = frame["ret_288"].abs() / sigma_24h.replace(0, np.nan)
    trend_strength = trend_strength.replace([np.inf, -np.inf], np.nan)
    vol_expansion = frame["vol_12"] / frame["vol_48"].replace(0, np.nan)
    vol_expansion = vol_expansion.replace([np.inf, -np.inf], np.nan)

    regime = pd.DataFrame({
        "sigma_24h": sigma_24h,
        "trend_strength_24h": trend_strength,
        "hour_sin_gate": frame["hour_sin"].to_numpy(dtype=np.float32),
        "hour_cos_gate": frame["hour_cos"].to_numpy(dtype=np.float32),
        "bb_width": bb_width,
        "vol_expansion_ratio": vol_expansion,
        "volume_regime": frame["vol_z50"].to_numpy(dtype=np.float32),
        "bb_pos_gate": frame["bb_pos"].to_numpy(dtype=np.float32),
        "price_pos_288_gate": frame["price_pos_288"].to_numpy(dtype=np.float32),
    })
    regime = regime.replace([np.inf, -np.inf], np.nan)
    regime_cols = list(regime.columns)
    med = regime.median(numeric_only=True)
    regime = regime.fillna(med).fillna(0.0)
    return regime.astype(np.float32), regime_cols


def load_cached_f3_bundle(data_start: str, cfg: dict):
    key_src = json.dumps({"data_start": data_start, **cfg}, sort_keys=True)
    key = hashlib.md5(key_src.encode("utf-8")).hexdigest()[:12]
    cache_path = CACHE_DIR / f"v8f3_bundle_{key}.pkl"
    if cache_path.exists():
        bundle = pd.read_pickle(cache_path)
        print(f"Usando cache F3: {cache_path.name}")
        return bundle["frame"], bundle["feature_cols"], bundle["regime_frame"], bundle["regime_cols"]

    frame, feature_cols = build_f1_frame(data_start, cfg)
    regime_frame, regime_cols = build_regime_frame(frame)
    pd.to_pickle(
        {
            "frame": frame,
            "feature_cols": feature_cols,
            "regime_frame": regime_frame,
            "regime_cols": regime_cols,
        },
        cache_path,
    )
    print(f"Cache F3 guardado: {cache_path.name}")
    return frame, feature_cols, regime_frame, regime_cols


def train_epoch(model, dl, opt, device, w_dir, w_mag, w_vol, gate_sample_entropy_weight, gate_balance_weight):
    model.train()
    total_loss = 0.0
    n = 0
    for seqs, regime_x, y_cls, y_dir_signed, y_mag, y_vol, wt in dl:
        seqs = seqs.to(device)
        regime_x = regime_x.to(device)
        y_cls = y_cls.to(device)
        y_dir_signed = y_dir_signed.to(device)
        y_mag = y_mag.to(device)
        y_vol = y_vol.to(device)
        wt = wt.to(device)

        d_pred, m_pred, v_pred, gate_probs = model(seqs, regime_x)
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
        mag_weight = torch.where(
            y_cls == LABEL_HOLD,
            torch.full_like(y_mag, MAG_HOLD_LOSS_WEIGHT),
            torch.where(
                y_cls == LABEL_BUY,
                torch.full_like(y_mag, MAG_BUY_WEIGHT),
                torch.full_like(y_mag, MAG_SELL_WEIGHT),
            ),
        )
        l_mag = F_nn.binary_cross_entropy(m_pred, y_mag.clamp(0, 1), reduction="none") * mag_weight
        l_vol = (v_pred - y_vol).pow(2)

        entropy = -(gate_probs.clamp_min(1e-8) * torch.log(gate_probs.clamp_min(1e-8))).sum(dim=1)
        mean_gate = gate_probs.mean(dim=0)
        balance_kl = torch.sum(mean_gate * torch.log(mean_gate.clamp_min(1e-8) * gate_probs.shape[1]))

        main_raw = w_dir * l_dir + w_mag * l_mag + w_vol * l_vol
        main_loss = (main_raw * wt).sum() / wt.sum().clamp_min(1e-6)
        entropy_loss = (entropy * wt).sum() / wt.sum().clamp_min(1e-6)
        loss = main_loss + gate_sample_entropy_weight * entropy_loss + gate_balance_weight * balance_kl

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * len(seqs)
        n += len(seqs)
    return total_loss / max(n, 1)


cfg = dict(
    vol_lookback=VOL_LOOKBACK,
    timeout_bars=TIMEOUT_BARS,
    tp_mult=TP_MULT,
    sl_mult=SL_MULT,
    sigma_floor=SIGMA_FLOOR,
    sigma_cap=SIGMA_CAP,
)

print(f"\nConstruyendo frame F3 desde {DATA_START}...")
frame, feature_cols, regime_frame, regime_cols = load_cached_f3_bundle(DATA_START, cfg)
print(f"Frame total: {len(frame):,} velas | features: {len(feature_cols)} | regime: {len(regime_cols)}")

ts = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_mask = ts <= TRAIN_END
val_mask = (ts > TRAIN_END) & (ts <= VAL_END)
test_mask = ts > VAL_END
recent_mask = ts >= recent_start

train_frame = maybe_limit(frame[train_mask].reset_index(drop=True), LIMIT_TRAIN)
val_frame = maybe_limit(frame[val_mask].reset_index(drop=True), LIMIT_VAL)
test_frame = frame[test_mask].reset_index(drop=True)
recent_frame = frame[recent_mask].reset_index(drop=True)

train_regime = maybe_limit(regime_frame[train_mask].reset_index(drop=True), LIMIT_TRAIN)
val_regime = maybe_limit(regime_frame[val_mask].reset_index(drop=True), LIMIT_VAL)
test_regime = regime_frame[test_mask].reset_index(drop=True)
recent_regime = regime_frame[recent_mask].reset_index(drop=True)

for name, fr in [("train", train_frame), ("val", val_frame), ("test", test_frame), ("recent", recent_frame)]:
    print(
        f"  {name:7s}: {len(fr):6,}  BUY={(fr['tb_label'] == LABEL_BUY).sum():5,} "
        f"SELL={(fr['tb_label'] == LABEL_SELL).sum():5,} HOLD={(fr['tb_label'] == LABEL_HOLD).sum():5,}"
    )

feat_scaler = SimpleStandardScaler()
reg_scaler = SimpleStandardScaler()
X_train = feat_scaler.fit_transform(train_frame[feature_cols].to_numpy(dtype=np.float32))
X_val = feat_scaler.transform(val_frame[feature_cols].to_numpy(dtype=np.float32))
X_test = feat_scaler.transform(test_frame[feature_cols].to_numpy(dtype=np.float32))
X_rec = feat_scaler.transform(recent_frame[feature_cols].to_numpy(dtype=np.float32))

R_train = reg_scaler.fit_transform(train_regime[regime_cols].to_numpy(dtype=np.float32))
R_val = reg_scaler.transform(val_regime[regime_cols].to_numpy(dtype=np.float32))
R_test = reg_scaler.transform(test_regime[regime_cols].to_numpy(dtype=np.float32))
R_rec = reg_scaler.transform(recent_regime[regime_cols].to_numpy(dtype=np.float32))

y_cls_tr, y_dir_tr, y_mag_tr, y_vol_tr = build_targets(train_frame)
y_cls_v, y_dir_v, y_mag_v, y_vol_v = build_targets(val_frame)
y_cls_te, y_dir_te, y_mag_te, y_vol_te = build_targets(test_frame)
y_cls_re, y_dir_re, y_mag_re, y_vol_re = build_targets(recent_frame)

recency = np.linspace(1.0, 1.0 + RECENCY_LAMBDA, len(X_train), dtype=np.float32)
train_ds = SeqDataset(X_train, R_train, y_cls_tr, y_dir_tr, y_mag_tr, y_vol_tr, SEQ_LEN, weights=recency)
val_ds = SeqDataset(X_val, R_val, y_cls_v, y_dir_v, y_mag_v, y_vol_v, SEQ_LEN)
train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=0)

print(f"\nDataset train: {len(train_ds):,} seqs  val: {len(val_ds):,} seqs")
print(f"  SEQ_LEN={SEQ_LEN} → micro={12} meso={SEQ_LEN // 3} macro={SEQ_LEN // 6}")

model = MultiScaleMoE(
    n_feat=len(feature_cols),
    seq_len=SEQ_LEN,
    regime_dim=len(regime_cols),
    gru_hidden=GRU_HIDDEN,
    gate_h1=GATE_H1,
    expert_h1=EXPERT_H1,
    expert_h2=EXPERT_H2,
    n_experts=N_EXPERTS,
    dropout=DROPOUT,
    gate_temp=GATE_TEMP,
).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nMultiScaleMoE: {n_params:,} params  (feat={len(feature_cols)}, regime={len(regime_cols)}, experts={N_EXPERTS})")

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

dir_thrs = [round(float(x), 2) for x in np.arange(DIR_THR_MIN, DIR_THR_MAX, DIR_THR_STEP)]
mag_thrs = [round(float(x), 2) for x in np.arange(MAG_THR_MIN, MAG_THR_MAX, MAG_THR_STEP)]

best_state = None
best_metric = -1e18
best_dir_thr = dir_thrs[3]
best_mag_thr = mag_thrs[2]
best_test = None
best_recent = None

for ep in range(1, EPOCHS + 1):
    train_loss = train_epoch(
        model,
        train_dl,
        opt,
        DEVICE,
        W_DIR,
        W_MAG,
        W_VOL,
        GATE_SAMPLE_ENTROPY_WEIGHT,
        GATE_BALANCE_WEIGHT,
    )

    d_val, m_val, g_val = predict_continuous(model, X_val, R_val, SEQ_LEN, return_gate=True)
    prices_val = val_frame["close"].to_numpy()[SEQ_LEN - 1:]
    gate_mean, gate_ent = gate_stats(g_val)

    best_ep_metric = -1e18
    best_ep_dt = dir_thrs[0]
    best_ep_mt = mag_thrs[0]
    for dt, mt, res in sweep_continuous(d_val, m_val, prices_val, dir_thrs, mag_thrs):
        metric = selection_value(res, MIN_VAL_TRADES)
        if metric > best_ep_metric:
            best_ep_metric = metric
            best_ep_dt = dt
            best_ep_mt = mt

    if best_ep_metric > best_metric:
        best_metric = best_ep_metric
        best_dir_thr = best_ep_dt
        best_mag_thr = best_ep_mt
        best_state = copy.deepcopy(model.state_dict())

        d_te, m_te = predict_continuous(model, X_test, R_test, SEQ_LEN)
        prices_te = test_frame["close"].to_numpy()[SEQ_LEN - 1:]
        best_test = simulate_pnl(make_actions_continuous(d_te, m_te, best_dir_thr, best_mag_thr), prices_te)

        d_re, m_re = predict_continuous(model, X_rec, R_rec, SEQ_LEN)
        prices_re = recent_frame["close"].to_numpy()[SEQ_LEN - 1:]
        best_recent = simulate_pnl(make_actions_continuous(d_re, m_re, best_dir_thr, best_mag_thr), prices_re)

    if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
        tag = "★" if best_ep_metric == best_metric else " "
        print(
            f"{tag} ep{ep:03d} loss={train_loss:.4f} "
            f"val_metric={best_ep_metric:.3f} "
            f"(dir≥{best_ep_dt:.2f} mag≥{best_ep_mt:.2f}) "
            f"gate_ent={gate_ent:.3f} gate_mean={[round(float(x), 3) for x in gate_mean.tolist()]}"
            + (
                f"  → TEST n={best_test['n_trades']} WR={best_test['win_rate']:.1f}% PnL={best_test['pnl']:+.2f}"
                f"  REC n={best_recent['n_trades']} PnL={best_recent['pnl']:+.2f}"
                if best_ep_metric == best_metric else ""
            )
        )

print("\n" + "=" * 72)
print(f"RESULTADO FINAL  {RUN_NAME}")
print("=" * 72)
print(f"  Thresholds: dir≥{best_dir_thr:.2f}  mag≥{best_mag_thr:.2f}")
print(f"  TEST  : n={best_test['n_trades']}  WR={best_test['win_rate']:.1f}%  PnL={best_test['pnl']:+.2f}")
print(f"  RECENT: n={best_recent['n_trades']}  PnL={best_recent['pnl']:+.2f}")
print(f"  Baseline F2 fuerte: seq72 buy=sell=0.35 mag=0.40 -> TEST 273 / +11.41 ; RECENT 13 / +1.50")

model.load_state_dict(best_state)
torch.save({
    "model_state": best_state,
    "feature_cols": feature_cols,
    "regime_cols": regime_cols,
    "feat_scaler_mean": feat_scaler.mean_.tolist(),
    "feat_scaler_scale": feat_scaler.scale_.tolist(),
    "reg_scaler_mean": reg_scaler.mean_.tolist(),
    "reg_scaler_scale": reg_scaler.scale_.tolist(),
    "seq_len": SEQ_LEN,
    "best_dir_thr": best_dir_thr,
    "best_mag_thr": best_mag_thr,
    "arch": {
        "n_feat": len(feature_cols),
        "regime_dim": len(regime_cols),
        "seq_len": SEQ_LEN,
        "gru_hidden": GRU_HIDDEN,
        "gate_h1": GATE_H1,
        "expert_h1": EXPERT_H1,
        "expert_h2": EXPERT_H2,
        "n_experts": N_EXPERTS,
        "dropout": DROPOUT,
        "gate_temp": GATE_TEMP,
    },
    "label_cfg": cfg,
    "best_test": best_test,
    "best_recent": best_recent,
}, OUT_DIR / "model_final.pt")

summary = {
    "version": RUN_NAME,
    "dir_thr": best_dir_thr,
    "mag_thr": best_mag_thr,
    "test": best_test,
    "recent": best_recent,
    "label_cfg": cfg,
    "arch": {
        "seq_len": SEQ_LEN,
        "gru_hidden": GRU_HIDDEN,
        "n_experts": N_EXPERTS,
    },
    "regime_cols": regime_cols,
}
with open(OUT_DIR / "summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(f"\nGuardado en {OUT_DIR}")

d_te, m_te = predict_continuous(model, X_test, R_test, SEQ_LEN)
prices_te = test_frame["close"].to_numpy()[SEQ_LEN - 1:]
d_re, m_re = predict_continuous(model, X_rec, R_rec, SEQ_LEN)
prices_re = recent_frame["close"].to_numpy()[SEQ_LEN - 1:]

rows = sweep_continuous(d_te, m_te, prices_te, dir_thrs, mag_thrs)
good = []
for dt, mt, tr in rows:
    rr = simulate_pnl(make_actions_continuous(d_re, m_re, dt, mt), prices_re)
    if tr["pnl"] > 0 and rr["pnl"] >= 0:
        good.append((dt, mt, tr, rr))

good.sort(key=lambda row: row[2]["pnl"], reverse=True)
print("\nTOP_TEST (test>0 y recent>=0):")
print(f"  {'dir_thr':>7} {'mag_thr':>7} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'PnL':>7}")
print("  " + "-" * 60)
for dt, mt, tr, rr in good[:15]:
    print(f"  {dt:>7.2f} {mt:>7.2f} | {tr['n_trades']:>6d} {tr['win_rate']:>5.1f}% {tr['pnl']:>+8.2f} | {rr['n_trades']:>5d} {rr['pnl']:>+7.2f}")
if not good:
    print("  (ningun punto con test>0 y recent>=0)")

good_rec = sorted(good, key=lambda row: (row[3]["n_trades"], row[2]["pnl"]), reverse=True)
print("\nTOP_RECENT_N:")
print(f"  {'dir_thr':>7} {'mag_thr':>7} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'PnL':>7}")
print("  " + "-" * 60)
for dt, mt, tr, rr in good_rec[:10]:
    print(f"  {dt:>7.2f} {mt:>7.2f} | {tr['n_trades']:>6d} {tr['win_rate']:>5.1f}% {tr['pnl']:>+8.2f} | {rr['n_trades']:>5d} {rr['pnl']:>+7.2f}")
