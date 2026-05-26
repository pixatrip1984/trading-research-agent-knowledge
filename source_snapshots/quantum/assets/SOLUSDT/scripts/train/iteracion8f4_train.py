"""
F4 de v8: multi-task aux (vol prediction) + curriculum learning.

Añade sobre F3b:
  - vol_head: Linear(enc_out_dim, 1) que predice sigma_24h normalizada
    → fuerza al encoder GRU a capturar dinámica de volatilidad
  - Curriculum: primeras N_CURRICULUM épocas usan WeightedRandomSampler
    que sobre-muestrea señales de alta calidad (MFE > MFE_CUR_THR)
    y muestras HOLD; luego entrena con toda la distribución
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from iteracion8f1_common import (
    DEVICE, LABEL_BUY, LABEL_HOLD, LABEL_SELL, RECENT_DAYS,
    TRAIN_END, VAL_END, SimpleStandardScaler,
    build_f1_frame, maybe_limit, selection_value, simulate_pnl,
)

BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── config ────────────────────────────────────────────────────────────────────
RUN_NAME    = os.getenv("RUN_NAME",    "v8f4_smoke")
OUT_DIR     = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START  = os.getenv("DATA_START",  "2022-01-01")

VOL_LOOKBACK = int(os.getenv("VOL_LOOKBACK",  "288"))
TIMEOUT_BARS = int(os.getenv("TIMEOUT_BARS",  "12"))
TP_MULT      = float(os.getenv("TP_MULT",     "1.25"))
SL_MULT      = float(os.getenv("SL_MULT",     "1.00"))
SIGMA_FLOOR  = float(os.getenv("SIGMA_FLOOR", "0.0010"))
SIGMA_CAP    = float(os.getenv("SIGMA_CAP",   "0.0070"))

SEQ_LEN     = int(os.getenv("SEQ_LEN",    "72"))
GRU_HIDDEN  = int(os.getenv("GRU_HIDDEN", "32"))
GATE_H1     = int(os.getenv("GATE_H1",    "32"))
N_REG_EXP   = int(os.getenv("N_REG_EXP",  "2"))
HEAD_H      = int(os.getenv("HEAD_H",     "48"))
DROPOUT     = float(os.getenv("DROPOUT",  "0.10"))
GATE_TEMP   = float(os.getenv("GATE_TEMP","0.75"))

EPOCHS         = int(os.getenv("EPOCHS",           "15"))
BS             = int(os.getenv("BS",               "256"))
LR             = float(os.getenv("LR",             "3e-4"))
WD             = float(os.getenv("WD",             "1e-4"))
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "3.0"))
PRINT_EVERY    = int(os.getenv("PRINT_EVERY",      "1"))
MIN_VAL_TRADES = int(os.getenv("MIN_VAL_TRADES",   "20"))

W_BUY           = float(os.getenv("W_BUY",           "1.0"))
W_SELL          = float(os.getenv("W_SELL",          "1.0"))
GATE_BAL_W      = float(os.getenv("GATE_BAL_W",     "0.03"))
MFE_WEIGHT_BUY  = float(os.getenv("MFE_WEIGHT_BUY",  "1.0"))
MFE_WEIGHT_SELL = float(os.getenv("MFE_WEIGHT_SELL", "1.0"))
POS_WEIGHT_BUY_OVERRIDE  = float(os.getenv("POS_WEIGHT_BUY",  "0"))
POS_WEIGHT_SELL_OVERRIDE = float(os.getenv("POS_WEIGHT_SELL", "0"))

# ── F4: aux task + curriculum ─────────────────────────────────────────────────
W_AUX        = float(os.getenv("W_AUX",        "0.10"))   # peso pérdida auxiliar vol
N_CURRICULUM = int(os.getenv("N_CURRICULUM",   "5"))      # épocas de curriculum (0=off)
MFE_CUR_THR  = float(os.getenv("MFE_CUR_THR", "0.85"))   # umbral MFE para "fácil" (BUY min=0.625, por eso >0.85 filtra ~40-50%)
EASY_WEIGHT  = float(os.getenv("EASY_WEIGHT",  "5.0"))    # factor sobre-muestreo fáciles

BUY_THR_FROM  = float(os.getenv("BUY_THR_FROM",  "0.35"))
BUY_THR_TO    = float(os.getenv("BUY_THR_TO",    "0.80"))
BUY_THR_STEP  = float(os.getenv("BUY_THR_STEP",  "0.05"))
SELL_THR_FROM = float(os.getenv("SELL_THR_FROM", "0.35"))
SELL_THR_TO   = float(os.getenv("SELL_THR_TO",   "0.80"))
SELL_THR_STEP = float(os.getenv("SELL_THR_STEP", "0.05"))
LIMIT_TRAIN   = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL     = int(os.getenv("LIMIT_VAL",   "0"))

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
print(f"Device: {DEVICE}")
print(f"RUN={RUN_NAME}  SEQ={SEQ_LEN}  EPOCHS={EPOCHS}  LR={LR}  WD={WD}")
print(f"N_REG_EXP={N_REG_EXP}  GATE_TEMP={GATE_TEMP}  W_BUY={W_BUY}  W_SELL={W_SELL}")
print(f"W_AUX={W_AUX}  N_CURRICULUM={N_CURRICULUM}  MFE_CUR_THR={MFE_CUR_THR}  EASY_WEIGHT={EASY_WEIGHT}")


# ── modelo ────────────────────────────────────────────────────────────────────

class F4BilateralMoE(nn.Module):
    """
    F3b encoder (MultiScale GRU + MoE gate + bilateral decoders)
    + vol_head auxiliar para regularización multi-task.
    """
    def __init__(self, n_feat: int, regime_dim: int, seq_len: int,
                 gru_h: int, gate_h1: int, head_h: int,
                 n_reg_exp: int, dropout: float, gate_temp: float):
        super().__init__()
        assert seq_len % 6 == 0
        self.seq_len  = seq_len
        self.n_micro  = 12
        self.n_meso   = seq_len // 3
        self.n_macro  = seq_len // 6
        self.gate_temp = gate_temp
        self.n_reg_exp = n_reg_exp

        self.gru_micro  = nn.GRU(n_feat, gru_h, batch_first=True)
        self.gru_meso   = nn.GRU(n_feat, gru_h, batch_first=True)
        self.gru_macro  = nn.GRU(n_feat, gru_h, batch_first=True)
        self.attn_micro = nn.Linear(gru_h, 1)
        self.attn_meso  = nn.Linear(gru_h, 1)
        self.attn_macro = nn.Linear(gru_h, 1)

        fused_dim   = gru_h * 3
        self.gate   = nn.Sequential(
            nn.Linear(regime_dim, gate_h1), nn.ReLU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(gate_h1, n_reg_exp),
        )
        enc_out_dim = fused_dim + n_reg_exp

        self.buy_dec = nn.Sequential(
            nn.Linear(enc_out_dim, head_h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_h, 1),
        )
        self.sell_dec = nn.Sequential(
            nn.Linear(enc_out_dim, head_h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_h, 1),
        )
        # Cabeza auxiliar: predice sigma_24h normalizada para regularizar encoder
        self.vol_head = nn.Linear(enc_out_dim, 1)

    @staticmethod
    def _attn_pool(out, layer):
        w = torch.softmax(layer(out).squeeze(-1), dim=1)
        return (out * w.unsqueeze(-1)).sum(1)

    def encode(self, x: torch.Tensor, regime_x: torch.Tensor):
        B, T, F = x.shape
        o_mic, _ = self.gru_micro(x[:, -self.n_micro:, :])
        h_mic = self._attn_pool(o_mic, self.attn_micro)

        x_mes = x.reshape(B, self.n_meso, 3, F).mean(2)
        o_mes, _ = self.gru_meso(x_mes)
        h_mes = self._attn_pool(o_mes, self.attn_meso)

        x_mac = x.reshape(B, self.n_macro, 6, F).mean(2)
        o_mac, _ = self.gru_macro(x_mac)
        h_mac = self._attn_pool(o_mac, self.attn_macro)

        fused       = torch.cat([h_mic, h_mes, h_mac], dim=1)
        gate_logits = self.gate(regime_x)
        gate_probs  = torch.softmax(gate_logits / max(self.gate_temp, 1e-4), dim=1)
        enc         = torch.cat([fused, gate_probs], dim=1)
        return enc, gate_probs

    def forward(self, x, regime_x):
        enc, gate_probs = self.encode(x, regime_x)
        buy_logit  = self.buy_dec(enc).squeeze(-1)
        sell_logit = self.sell_dec(enc).squeeze(-1)
        vol_pred   = self.vol_head(enc).squeeze(-1)   # aux: solo en train
        return buy_logit, sell_logit, vol_pred, gate_probs


# ── dataset ───────────────────────────────────────────────────────────────────

class SeqDataset(Dataset):
    def __init__(self, x, regime_x, y_buy, y_sell, y_mfe_buy, y_mfe_sell,
                 sigma_target, seq_len, weights=None):
        self.x = x; self.regime_x = regime_x
        self.y_buy = y_buy; self.y_sell = y_sell
        self.y_mfe_buy = y_mfe_buy; self.y_mfe_sell = y_mfe_sell
        self.sigma_target = sigma_target
        self.seq_len = seq_len; self.offset = seq_len - 1
        self.weights = weights

    def __len__(self):
        return len(self.x) - self.offset

    def __getitem__(self, idx):
        i = idx + self.offset
        seq = self.x[i - self.seq_len + 1: i + 1]
        w = float(self.weights[i]) if self.weights is not None else 1.0
        return (
            torch.tensor(seq,                          dtype=torch.float32),
            torch.tensor(self.regime_x[i],             dtype=torch.float32),
            torch.tensor(float(self.y_buy[i]),         dtype=torch.float32),
            torch.tensor(float(self.y_sell[i]),        dtype=torch.float32),
            torch.tensor(float(self.y_mfe_buy[i]),     dtype=torch.float32),
            torch.tensor(float(self.y_mfe_sell[i]),    dtype=torch.float32),
            torch.tensor(w,                            dtype=torch.float32),
            torch.tensor(float(self.sigma_target[i]),  dtype=torch.float32),
        )


# ── helpers ───────────────────────────────────────────────────────────────────

def predict_bilateral(model: F4BilateralMoE, x_np, regime_np, seq_len, bs=256):
    model.eval()
    buys, sells = [], []
    N = len(x_np) - seq_len + 1
    with torch.no_grad():
        for s in range(0, N, bs):
            e = min(s + bs, N)
            seqs = np.stack([x_np[i: i + seq_len] for i in range(s, e)])
            reg  = regime_np[s + seq_len - 1: e + seq_len - 1]
            xb   = torch.tensor(seqs, dtype=torch.float32, device=DEVICE)
            rb   = torch.tensor(reg,  dtype=torch.float32, device=DEVICE)
            bl, sl, _, _ = model(xb, rb)   # vol_pred y gate_probs no se usan en inferencia
            buys.append(torch.sigmoid(bl).cpu().numpy())
            sells.append(torch.sigmoid(sl).cpu().numpy())
    return np.concatenate(buys), np.concatenate(sells)


def make_actions_bilateral(buy_scores, sell_scores, buy_thr, sell_thr):
    buy  = buy_scores  > buy_thr
    sell = sell_scores > sell_thr
    conflict = buy & sell
    buy  = buy  & (~conflict | (buy_scores >= sell_scores))
    sell = sell & (~conflict | (sell_scores >  buy_scores))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def sweep_bilateral(buy_sc, sell_sc, prices, buy_thrs, sell_thrs):
    rows = []
    for bt in buy_thrs:
        for st in sell_thrs:
            acts = make_actions_bilateral(buy_sc, sell_sc, bt, st)
            rows.append((bt, st, simulate_pnl(acts, prices)))
    return rows


def build_bilateral_targets(frame: pd.DataFrame):
    y_cls  = frame["tb_label"].to_numpy(np.int64)
    mfe_up = np.nan_to_num(frame["tb_mfe_up"].to_numpy(np.float32),   nan=0.)
    mfe_dn = np.nan_to_num(frame["tb_mfe_down"].to_numpy(np.float32), nan=0.)
    y_buy  = (y_cls == LABEL_BUY).astype(np.float32)
    y_sell = (y_cls == LABEL_SELL).astype(np.float32)
    mfe_buy_w  = np.clip(mfe_up  / 2.0, 0., 1.)
    mfe_sell_w = np.clip(mfe_dn  / 2.0, 0., 1.)
    return y_buy, y_sell, mfe_buy_w, mfe_sell_w


def build_regime_frame(frame: pd.DataFrame):
    close    = pd.Series(frame["close"].to_numpy(np.float64))
    ret_1    = np.log(close).diff()
    sigma24  = ret_1.rolling(288, min_periods=288).std() * np.sqrt(288)
    sma20    = close.rolling(20, min_periods=20).mean()
    std20    = close.rolling(20, min_periods=20).std()
    bb_width = (4. * std20 / sma20.replace(0, np.nan))
    trend    = frame["ret_288"].abs() / sigma24.replace(0, np.nan)
    vol_exp  = frame["vol_12"] / frame["vol_48"].replace(0, np.nan)
    regime   = pd.DataFrame({
        "sigma_24h":           sigma24,
        "trend_strength_24h":  trend,
        "hour_sin_gate":       frame["hour_sin"].to_numpy(np.float32),
        "hour_cos_gate":       frame["hour_cos"].to_numpy(np.float32),
        "bb_width":            bb_width,
        "vol_expansion_ratio": vol_exp,
        "volume_regime":       frame["vol_z50"].to_numpy(np.float32),
        "bb_pos_gate":         frame["bb_pos"].to_numpy(np.float32),
        "price_pos_288_gate":  frame["price_pos_288"].to_numpy(np.float32),
    }).replace([np.inf, -np.inf], np.nan)
    cols   = list(regime.columns)
    regime = regime.fillna(regime.median(numeric_only=True)).fillna(0.0)
    return regime.to_numpy(np.float32), cols


def load_bundle(data_start, cfg):
    key = hashlib.md5(json.dumps({"data_start": data_start, **cfg},
                                 sort_keys=True).encode()).hexdigest()[:12]
    cp  = CACHE_DIR / f"v8f3_bundle_{key}.pkl"
    if cp.exists():
        b = pd.read_pickle(cp); print(f"Cache: {cp.name}")
        return b["frame"], b["feature_cols"], b["regime_frame"], b["regime_cols"]
    frame, feature_cols = build_f1_frame(data_start, cfg)
    regime_np, regime_cols = build_regime_frame(frame)
    pd.to_pickle({"frame": frame, "feature_cols": feature_cols,
                  "regime_frame": regime_np, "regime_cols": regime_cols}, cp)
    print(f"Cache guardado: {cp.name}")
    return frame, feature_cols, regime_np, regime_cols


def train_epoch(model, dl, opt, pw_buy_t, pw_sell_t, sigma_mean_t, sigma_std_t):
    model.train(); tot = 0.; n = 0
    for seqs, reg, yb, ys, mfeb, mfes, wt, sigma_t in dl:
        seqs    = seqs.to(DEVICE);    reg     = reg.to(DEVICE)
        yb      = yb.to(DEVICE);      ys      = ys.to(DEVICE)
        mfeb    = mfeb.to(DEVICE);    mfes    = mfes.to(DEVICE)
        wt      = wt.to(DEVICE);      sigma_t = sigma_t.to(DEVICE)

        bl, sl, vol_pred, gate_probs = model(seqs, reg)

        l_buy  = F_nn.binary_cross_entropy_with_logits(
            bl, yb, pos_weight=pw_buy_t, reduction="none")
        l_sell = F_nn.binary_cross_entropy_with_logits(
            sl, ys, pos_weight=pw_sell_t, reduction="none")

        wb = torch.where(yb > 0.5, 1.0 + MFE_WEIGHT_BUY  * mfeb, torch.ones_like(yb))
        ws = torch.where(ys > 0.5, 1.0 + MFE_WEIGHT_SELL * mfes, torch.ones_like(ys))
        l_buy  = l_buy  * wb
        l_sell = l_sell * ws

        mean_g   = gate_probs.mean(0)
        bal_loss = (mean_g * torch.log(mean_g.clamp_min(1e-8) * gate_probs.shape[1])).sum()

        # Aux: MSE sobre sigma normalizada (regulariza encoder hacia dinámica de vol)
        sigma_norm = (sigma_t - sigma_mean_t) / sigma_std_t.clamp_min(1e-8)
        l_aux = F_nn.mse_loss(vol_pred, sigma_norm)

        loss_raw = W_BUY * l_buy + W_SELL * l_sell
        loss = (loss_raw * wt).sum() / wt.sum().clamp_min(1e-6) + GATE_BAL_W * bal_loss + W_AUX * l_aux

        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * len(seqs); n += len(seqs)
    return tot / max(n, 1)


# ── main ──────────────────────────────────────────────────────────────────────

cfg = dict(vol_lookback=VOL_LOOKBACK, timeout_bars=TIMEOUT_BARS,
           tp_mult=TP_MULT, sl_mult=SL_MULT,
           sigma_floor=SIGMA_FLOOR, sigma_cap=SIGMA_CAP)

print(f"\nCargando bundle desde {DATA_START}...")
frame, feature_cols, regime_raw, regime_cols = load_bundle(DATA_START, cfg)
if isinstance(regime_raw, pd.DataFrame):
    regime_np_full = regime_raw.to_numpy(np.float32)
else:
    regime_np_full = np.asarray(regime_raw, dtype=np.float32)
print(f"Frame: {len(frame):,} velas | feats: {len(feature_cols)} | regime: {len(regime_cols)}")

ts           = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_frame  = maybe_limit(frame[ts <= TRAIN_END].reset_index(drop=True), LIMIT_TRAIN)
val_frame    = maybe_limit(frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True), LIMIT_VAL)
test_frame   = frame[ts > VAL_END].reset_index(drop=True)
recent_frame = frame[ts >= recent_start].reset_index(drop=True)

ts_all      = pd.to_datetime(frame["timestamp"])
mask_train  = (ts_all <= TRAIN_END).to_numpy()
mask_val    = ((ts_all > TRAIN_END) & (ts_all <= VAL_END)).to_numpy()
mask_test   = (ts_all > VAL_END).to_numpy()
mask_recent = (ts_all >= recent_start).to_numpy()

scaler2 = SimpleStandardScaler()
X_tr_sc = scaler2.fit_transform(train_frame[feature_cols].to_numpy(np.float32))
X_all   = scaler2.transform(frame[feature_cols].to_numpy(np.float32))

X_train = X_all[mask_train]; X_val  = X_all[mask_val]
X_test  = X_all[mask_test];  X_rec  = X_all[mask_recent]

R_train = regime_np_full[mask_train]; R_val  = regime_np_full[mask_val]
R_test  = regime_np_full[mask_test];  R_rec  = regime_np_full[mask_recent]

yb_tr, ys_tr, mfeb_tr, mfes_tr = build_bilateral_targets(train_frame)
yb_v,  ys_v,  mfeb_v,  mfes_v  = build_bilateral_targets(val_frame)

n_buy_tr  = yb_tr.sum(); n_sell_tr = ys_tr.sum()
n_hold_tr = len(yb_tr) - (yb_tr + ys_tr).clip(0, 1).sum()
print(f"Train labels: BUY={int(n_buy_tr):,} SELL={int(n_sell_tr):,} HOLD={int(n_hold_tr):,}")

# Sigma aux: columna 0 de regime_frame = sigma_24h
sigma_tr_raw   = R_train[:, 0]
sigma_mean_val = float(np.nanmean(sigma_tr_raw))
sigma_std_val  = float(max(np.nanstd(sigma_tr_raw), 1e-8))
sigma_mean_t   = torch.tensor(sigma_mean_val, dtype=torch.float32, device=DEVICE)
sigma_std_t    = torch.tensor(sigma_std_val,  dtype=torch.float32, device=DEVICE)
print(f"Sigma aux: mean={sigma_mean_val:.5f}  std={sigma_std_val:.5f}")

# Curriculum: easy = HOLD OR (BUY con MFE propio alto) OR (SELL con MFE propio alto)
# Condicionar primero la clase: mfeb_tr > thr solo cuenta si el bar ES BUY
easy_mask_tr  = (
    ((yb_tr > 0.5) & (mfeb_tr > MFE_CUR_THR)) |   # BUY de alta calidad
    ((ys_tr > 0.5) & (mfes_tr > MFE_CUR_THR)) |   # SELL de alta calidad
    ((yb_tr + ys_tr) < 0.5)                         # HOLD (nunca es "difícil")
)
easy_mask_ds  = easy_mask_tr[SEQ_LEN - 1:]   # alineado con índices de SeqDataset
cur_weights   = np.where(easy_mask_ds, EASY_WEIGHT, 1.0).astype(np.float32)
n_easy = int(easy_mask_ds.sum()); n_hard = len(easy_mask_ds) - n_easy
print(f"Curriculum: easy={n_easy:,} ({100*n_easy/len(easy_mask_ds):.1f}%)  hard={n_hard:,}")

recency  = np.linspace(1., 1. + RECENCY_LAMBDA, len(X_train), dtype=np.float32)
train_ds = SeqDataset(X_train, R_train, yb_tr, ys_tr, mfeb_tr, mfes_tr,
                      sigma_tr_raw, SEQ_LEN, recency)
train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=0)
print(f"Train seqs: {len(train_ds):,}  Val frame: {len(val_frame):,}")

regime_dim = len(regime_cols)
model = F4BilateralMoE(
    n_feat=len(feature_cols), regime_dim=regime_dim, seq_len=SEQ_LEN,
    gru_h=GRU_HIDDEN, gate_h1=GATE_H1, head_h=HEAD_H,
    n_reg_exp=N_REG_EXP, dropout=DROPOUT, gate_temp=GATE_TEMP,
).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"F4BilateralMoE: {n_params:,} params")

n_tr        = float(len(yb_tr))
pw_buy_val  = POS_WEIGHT_BUY_OVERRIDE  if POS_WEIGHT_BUY_OVERRIDE  > 0 else (n_tr - n_buy_tr)  / max(n_buy_tr,  1)
pw_sell_val = POS_WEIGHT_SELL_OVERRIDE if POS_WEIGHT_SELL_OVERRIDE > 0 else (n_tr - n_sell_tr) / max(n_sell_tr, 1)
pw_buy_t    = torch.tensor(pw_buy_val,  dtype=torch.float32, device=DEVICE)
pw_sell_t   = torch.tensor(pw_sell_val, dtype=torch.float32, device=DEVICE)
print(f"pos_weight: BUY={pw_buy_val:.2f}  SELL={pw_sell_val:.2f}")

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

buy_thrs  = [round(x, 2) for x in np.arange(BUY_THR_FROM,  BUY_THR_TO  + 1e-9, BUY_THR_STEP)]
sell_thrs = [round(x, 2) for x in np.arange(SELL_THR_FROM, SELL_THR_TO + 1e-9, SELL_THR_STEP)]

best_state  = None; best_metric = -1e18
best_bt = buy_thrs[0]; best_st = sell_thrs[0]
best_test = best_recent = None
buy_te = sell_te = buy_re = sell_re = 0

for ep in range(1, EPOCHS + 1):
    # Curriculum: sobre-muestrea fáciles en primeras N_CURRICULUM épocas
    if N_CURRICULUM > 0 and ep <= N_CURRICULUM:
        sampler = WeightedRandomSampler(
            torch.from_numpy(cur_weights), num_samples=len(train_ds), replacement=True
        )
        dl = DataLoader(train_ds, batch_size=BS, sampler=sampler, num_workers=0)
    else:
        dl = train_dl

    tr_loss = train_epoch(model, dl, opt, pw_buy_t, pw_sell_t, sigma_mean_t, sigma_std_t)

    b_val, s_val = predict_bilateral(model, X_val, R_val, SEQ_LEN)
    prices_val   = val_frame["close"].to_numpy()[SEQ_LEN - 1:]

    ep_best = -1e18; ep_bt = buy_thrs[0]; ep_st = sell_thrs[0]
    for bt, st, res in sweep_bilateral(b_val, s_val, prices_val, buy_thrs, sell_thrs):
        m = selection_value(res, MIN_VAL_TRADES)
        if m > ep_best:
            ep_best = m; ep_bt = bt; ep_st = st

    if ep_best > best_metric:
        best_metric = ep_best; best_bt = ep_bt; best_st = ep_st
        best_state  = copy.deepcopy(model.state_dict())

        b_te, s_te  = predict_bilateral(model, X_test, R_test, SEQ_LEN)
        prices_te   = test_frame["close"].to_numpy()[SEQ_LEN - 1:]
        acts_te     = make_actions_bilateral(b_te, s_te, best_bt, best_st)
        best_test   = simulate_pnl(acts_te, prices_te)
        buy_te  = int((acts_te == "BUY").sum()); sell_te = int((acts_te == "SELL").sum())

        b_re, s_re  = predict_bilateral(model, X_rec, R_rec, SEQ_LEN)
        prices_re   = recent_frame["close"].to_numpy()[SEQ_LEN - 1:]
        acts_re     = make_actions_bilateral(b_re, s_re, best_bt, best_st)
        best_recent = simulate_pnl(acts_re, prices_re)
        buy_re  = int((acts_re == "BUY").sum()); sell_re = int((acts_re == "SELL").sum())

    if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
        cur_tag = "C" if (N_CURRICULUM > 0 and ep <= N_CURRICULUM) else " "
        star    = "★" if ep_best == best_metric else " "
        info = (
            f" TEST n={best_test['n_trades']} WR={best_test['win_rate']:.1f}%"
            f" PnL={best_test['pnl']:+.2f} [{buy_te}B/{sell_te}S]"
            f" | REC n={best_recent['n_trades']} PnL={best_recent['pnl']:+.2f}"
            f" [{buy_re}B/{sell_re}S]"
        ) if ep_best == best_metric else ""
        print(f"{star}{cur_tag}ep{ep:03d} loss={tr_loss:.4f} val={ep_best:.2f}"
              f" (b≥{ep_bt:.2f} s≥{ep_st:.2f}){info}")

print("\n" + "=" * 72)
print(f"RESULTADO FINAL  {RUN_NAME}")
print("=" * 72)
print(f"  Thresholds: BUY≥{best_bt:.2f}  SELL≥{best_st:.2f}")
print(f"  TEST  : n={best_test['n_trades']}  WR={best_test['win_rate']:.1f}%  PnL={best_test['pnl']:+.2f}")
print(f"          BUY={buy_te}  SELL={sell_te}")
print(f"  RECENT: n={best_recent['n_trades']}  PnL={best_recent['pnl']:+.2f}")
print(f"          BUY={buy_re}  SELL={sell_re}")
print(f"  Baseline meta_v6bd_ctx_v1: TEST 131 WR=62.6% PnL=+18.14 | RECENT 7")

model.load_state_dict(best_state)
torch.save({
    "model_state": best_state,
    "feature_cols": feature_cols, "regime_cols": regime_cols,
    "scaler_mean": scaler2.mean_.tolist(), "scaler_scale": scaler2.scale_.tolist(),
    "seq_len": SEQ_LEN, "best_buy_thr": best_bt, "best_sell_thr": best_st,
    "arch": dict(n_feat=len(feature_cols), regime_dim=regime_dim, seq_len=SEQ_LEN,
                 gru_h=GRU_HIDDEN, head_h=HEAD_H, n_reg_exp=N_REG_EXP),
    "label_cfg": cfg, "best_test": best_test, "best_recent": best_recent,
}, OUT_DIR / "model_final.pt")
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump({"version": RUN_NAME, "buy_thr": best_bt, "sell_thr": best_st,
               "test": best_test, "recent": best_recent, "label_cfg": cfg}, f, indent=2)

# ── barrido post-hoc sobre TEST ───────────────────────────────────────────────
model.load_state_dict(best_state)
b_te, s_te = predict_bilateral(model, X_test, R_test, SEQ_LEN)
b_re, s_re = predict_bilateral(model, X_rec,  R_rec,  SEQ_LEN)
prices_te  = test_frame["close"].to_numpy()[SEQ_LEN - 1:]
prices_re  = recent_frame["close"].to_numpy()[SEQ_LEN - 1:]

asym_thrs = [round(x, 2) for x in np.arange(0.30, 0.90, 0.05)]
rows = [(bt, st,
         simulate_pnl(make_actions_bilateral(b_te, s_te, bt, st), prices_te),
         simulate_pnl(make_actions_bilateral(b_re, s_re, bt, st), prices_re),
         make_actions_bilateral(b_te, s_te, bt, st))
        for bt in asym_thrs for st in asym_thrs]

good = [(bt, st, tr, rr, acts)
        for bt, st, tr, rr, acts in rows
        if tr["pnl"] > 0 and rr["pnl"] >= 0]
good.sort(key=lambda r: r[2]["pnl"], reverse=True)

print("\nTOP_TEST post-hoc (test>0 y recent>=0):")
print(f"  {'B≥':>5} {'S≥':>5} | {'n':>5} {'WR':>6} {'PnL':>8} | {'Bn':>4} {'Sn':>4} | {'rn':>4} {'rPnL':>7}")
print("  " + "-" * 60)
for bt, st, tr, rr, acts in good[:15]:
    bn = int((acts == "BUY").sum()); sn = int((acts == "SELL").sum())
    print(f"  {bt:>5.2f} {st:>5.2f} | {tr['n_trades']:>5d} {tr['win_rate']:>5.1f}%"
          f" {tr['pnl']:>+8.2f} | {bn:>4d} {sn:>4d} | {rr['n_trades']:>4d} {rr['pnl']:>+7.2f}")
if not good:
    print("  (ningún punto con test>0 y recent>=0 — revisar modelo)")

print("\nTOP_RECENT_N post-hoc:")
good_rec = sorted(good, key=lambda r: (r[3]["n_trades"], r[2]["pnl"]), reverse=True)
for bt, st, tr, rr, acts in good_rec[:10]:
    bn = int((acts == "BUY").sum()); sn = int((acts == "SELL").sum())
    print(f"  {bt:>5.2f} {st:>5.2f} | {tr['n_trades']:>5d} {tr['win_rate']:>5.1f}%"
          f" {tr['pnl']:>+8.2f} | {bn:>4d} {sn:>4d} | {rr['n_trades']:>4d} {rr['pnl']:>+7.2f}")
print(f"\nGuardado en {OUT_DIR}")
