"""
F5: calibración de temperatura sobre modelo v8f4_mfe70.

Pasos:
  1. Carga checkpoint del mejor F4
  2. Obtiene logits en VAL, TEST, RECENT
  3. Aprende temperatura T_buy y T_sell (minimiza BCE en VAL)
  4. Re-barre umbrales con probabilidades calibradas (grid 0.30-0.95, paso 0.025)
  5. Reporta TOP_TEST y TOP_RECENT_N sin/con calibración
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from iteracion8f1_common import (
    DEVICE, LABEL_BUY, LABEL_SELL, RECENT_DAYS,
    TRAIN_END, VAL_END, SimpleStandardScaler,
    build_f1_frame, simulate_pnl,
)

BASE_DIR   = Path(__file__).parent
CKPT_NAME  = os.getenv("CKPT", "v8f4_mfe70_ep1check")
CKPT_PATH  = BASE_DIR / "imitation_results" / CKPT_NAME / "model_final.pt"
RUN_NAME   = os.getenv("RUN_NAME", "v8f5_cal")
OUT_DIR    = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_START = os.getenv("DATA_START", "2022-01-01")

print(f"F5 calibración — checkpoint: {CKPT_NAME}")
print(f"Device: {DEVICE}")

# ── modelo (copiado de F4, sin importar el módulo principal) ──────────────────

class F4BilateralMoE(nn.Module):
    def __init__(self, n_feat, regime_dim, seq_len,
                 gru_h, gate_h1, head_h, n_reg_exp, dropout, gate_temp):
        super().__init__()
        assert seq_len % 6 == 0
        self.seq_len   = seq_len
        self.n_micro   = 12
        self.n_meso    = seq_len // 3
        self.n_macro   = seq_len // 6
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
        self.vol_head = nn.Linear(enc_out_dim, 1)

    @staticmethod
    def _attn_pool(out, layer):
        w = torch.softmax(layer(out).squeeze(-1), dim=1)
        return (out * w.unsqueeze(-1)).sum(1)

    def encode(self, x, regime_x):
        B, T, F = x.shape
        o_mic, _ = self.gru_micro(x[:, -self.n_micro:, :])
        h_mic = self._attn_pool(o_mic, self.attn_micro)
        x_mes = x.reshape(B, self.n_meso, 3, F).mean(2)
        o_mes, _ = self.gru_meso(x_mes)
        h_mes = self._attn_pool(o_mes, self.attn_meso)
        x_mac = x.reshape(B, self.n_macro, 6, F).mean(2)
        o_mac, _ = self.gru_macro(x_mac)
        h_mac = self._attn_pool(o_mac, self.attn_macro)
        fused      = torch.cat([h_mic, h_mes, h_mac], dim=1)
        gate_logits = self.gate(regime_x)
        gate_probs  = torch.softmax(gate_logits / max(self.gate_temp, 1e-4), dim=1)
        enc = torch.cat([fused, gate_probs], dim=1)
        return enc, gate_probs

    def forward(self, x, regime_x):
        enc, gate_probs = self.encode(x, regime_x)
        return (self.buy_dec(enc).squeeze(-1),
                self.sell_dec(enc).squeeze(-1),
                self.vol_head(enc).squeeze(-1),
                gate_probs)


def build_regime_frame(frame):
    close   = pd.Series(frame["close"].to_numpy(np.float64))
    ret_1   = np.log(close).diff()
    sigma24 = ret_1.rolling(288, min_periods=288).std() * np.sqrt(288)
    sma20   = close.rolling(20, min_periods=20).mean()
    std20   = close.rolling(20, min_periods=20).std()
    bb_width = 4. * std20 / sma20.replace(0, np.nan)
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
    regime = regime.fillna(regime.median(numeric_only=True)).fillna(0.0)
    return regime.to_numpy(np.float32)


def build_bilateral_targets(frame):
    y_cls  = frame["tb_label"].to_numpy(np.int64)
    mfe_up = np.nan_to_num(frame["tb_mfe_up"].to_numpy(np.float32),   nan=0.)
    mfe_dn = np.nan_to_num(frame["tb_mfe_down"].to_numpy(np.float32), nan=0.)
    y_buy  = (y_cls == LABEL_BUY).astype(np.float32)
    y_sell = (y_cls == LABEL_SELL).astype(np.float32)
    return y_buy, y_sell


def make_actions_bilateral(buy_scores, sell_scores, buy_thr, sell_thr):
    buy  = buy_scores  > buy_thr
    sell = sell_scores > sell_thr
    conflict = buy & sell
    buy  = buy  & (~conflict | (buy_scores >= sell_scores))
    sell = sell & (~conflict | (sell_scores >  buy_scores))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


# ── cargar checkpoint ─────────────────────────────────────────────────────────

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
arch = ckpt["arch"]
seq_len      = arch["seq_len"]
feature_cols = ckpt["feature_cols"]
label_cfg    = ckpt["label_cfg"]

model = F4BilateralMoE(
    n_feat=arch["n_feat"], regime_dim=arch["regime_dim"], seq_len=seq_len,
    gru_h=arch["gru_h"], gate_h1=32, head_h=arch["head_h"],
    n_reg_exp=arch["n_reg_exp"], dropout=0.10, gate_temp=0.75,
).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"Modelo: {sum(p.numel() for p in model.parameters()):,} params")

scaler = SimpleStandardScaler()
scaler.mean_  = np.array(ckpt["scaler_mean"],  dtype=np.float32)
scaler.scale_ = np.array(ckpt["scaler_scale"], dtype=np.float32)

# ── datos ─────────────────────────────────────────────────────────────────────

key = hashlib.md5(json.dumps({"data_start": DATA_START, **label_cfg},
                              sort_keys=True).encode()).hexdigest()[:12]
cache_path = BASE_DIR / "cache" / f"v8f3_bundle_{key}.pkl"
print(f"\nCargando bundle (cache: {cache_path.name})...")
b = pd.read_pickle(cache_path)
frame        = b["frame"]
regime_cols  = b["regime_cols"]
regime_full  = np.asarray(b["regime_frame"], dtype=np.float32)

ts           = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

mask_val    = ((ts > TRAIN_END) & (ts <= VAL_END)).to_numpy()
mask_test   = (ts > VAL_END).to_numpy()
mask_recent = (ts >= recent_start).to_numpy()

X_all  = scaler.transform(frame[feature_cols].to_numpy(np.float32))
X_val  = X_all[mask_val];  X_test = X_all[mask_test]; X_rec = X_all[mask_recent]
R_val  = regime_full[mask_val]
R_test = regime_full[mask_test]
R_rec  = regime_full[mask_recent]

val_frame    = frame[mask_val].reset_index(drop=True)
test_frame   = frame[mask_test].reset_index(drop=True)
recent_frame = frame[mask_recent].reset_index(drop=True)

yb_v, ys_v = build_bilateral_targets(val_frame)
print(f"Val: {len(val_frame):,}  Test: {len(test_frame):,}  Recent: {len(recent_frame):,}")

# ── inferencia → logits ───────────────────────────────────────────────────────

def predict_logits(x_np, regime_np):
    buy_l, sell_l = [], []
    N = len(x_np) - seq_len + 1
    with torch.no_grad():
        for s in range(0, N, 512):
            e    = min(s + 512, N)
            seqs = np.stack([x_np[i: i + seq_len] for i in range(s, e)])
            reg  = regime_np[s + seq_len - 1: e + seq_len - 1]
            xb   = torch.tensor(seqs, dtype=torch.float32, device=DEVICE)
            rb   = torch.tensor(reg,  dtype=torch.float32, device=DEVICE)
            bl, sl, _, _ = model(xb, rb)
            buy_l.append(bl.cpu()); sell_l.append(sl.cpu())
    return torch.cat(buy_l), torch.cat(sell_l)

print("\nInfiriendo logits...")
logits_buy_v,  logits_sell_v  = predict_logits(X_val,  R_val)
logits_buy_te, logits_sell_te = predict_logits(X_test, R_test)
logits_buy_re, logits_sell_re = predict_logits(X_rec,  R_rec)

yb_v_t = torch.tensor(yb_v[seq_len - 1:], dtype=torch.float32)
ys_v_t = torch.tensor(ys_v[seq_len - 1:], dtype=torch.float32)

# ── temperature scaling ────────────────────────────────────────────────────────

def nll_t(T, logits, y):
    return F_nn.binary_cross_entropy_with_logits(logits / max(T, 1e-3), y).item()

print("\nAprendiendo temperatura en VAL...")
T_buy  = float(minimize_scalar(lambda T: nll_t(T, logits_buy_v,  yb_v_t), bounds=(0.1, 10.), method="bounded").x)
T_sell = float(minimize_scalar(lambda T: nll_t(T, logits_sell_v, ys_v_t), bounds=(0.1, 10.), method="bounded").x)
print(f"  T_buy={T_buy:.4f}  T_sell={T_sell:.4f}")
print(f"  NLL buy:  {nll_t(1., logits_buy_v, yb_v_t):.4f} → {nll_t(T_buy, logits_buy_v, yb_v_t):.4f}")
print(f"  NLL sell: {nll_t(1., logits_sell_v, ys_v_t):.4f} → {nll_t(T_sell, logits_sell_v, ys_v_t):.4f}")

b_te_raw = torch.sigmoid(logits_buy_te).numpy()
s_te_raw = torch.sigmoid(logits_sell_te).numpy()
b_re_raw = torch.sigmoid(logits_buy_re).numpy()
s_re_raw = torch.sigmoid(logits_sell_re).numpy()

b_te_cal = torch.sigmoid(logits_buy_te  / T_buy).numpy()
s_te_cal = torch.sigmoid(logits_sell_te / T_sell).numpy()
b_re_cal = torch.sigmoid(logits_buy_re  / T_buy).numpy()
s_re_cal = torch.sigmoid(logits_sell_re / T_sell).numpy()

prices_te = test_frame["close"].to_numpy()[seq_len - 1:]
prices_re = recent_frame["close"].to_numpy()[seq_len - 1:]

# ── barrido post-hoc ──────────────────────────────────────────────────────────

asym_thrs = [round(x, 3) for x in np.arange(0.30, 0.951, 0.025)]

def sweep(b_te, s_te, b_re, s_re):
    rows = []
    for bt in asym_thrs:
        for st in asym_thrs:
            acts_te = make_actions_bilateral(b_te, s_te, bt, st)
            acts_re = make_actions_bilateral(b_re, s_re, bt, st)
            tr = simulate_pnl(acts_te, prices_te)
            rr = simulate_pnl(acts_re, prices_re)
            rows.append((bt, st, tr, rr, acts_te))
    good = [(bt, st, tr, rr, acts)
            for bt, st, tr, rr, acts in rows if tr["pnl"] > 0 and rr["pnl"] >= 0]
    good.sort(key=lambda r: r[2]["pnl"], reverse=True)
    return good

def print_sweep(good, label, n=15):
    print(f"\nTOP_TEST ({label})  [test>0 y recent>=0]:")
    print(f"  {'B≥':>6} {'S≥':>6} | {'n':>5} {'WR':>6} {'PnL':>8} | {'Bn':>5} {'Sn':>5} | {'rn':>4} {'rPnL':>7}")
    print("  " + "-" * 66)
    shown = 0
    for bt, st, tr, rr, acts in good:
        if shown >= n: break
        bn = int((acts == "BUY").sum()); sn = int((acts == "SELL").sum())
        print(f"  {bt:>6.3f} {st:>6.3f} | {tr['n_trades']:>5d} {tr['win_rate']:>5.1f}%"
              f" {tr['pnl']:>+8.2f} | {bn:>5d} {sn:>5d} | {rr['n_trades']:>4d} {rr['pnl']:>+7.2f}")
        shown += 1
    if not good:
        print("  (ningún punto válido)")
    print(f"\nTOP_RECENT_N ({label}):")
    good_rec = sorted(good, key=lambda r: (r[3]["n_trades"], r[2]["pnl"]), reverse=True)
    shown = 0
    for bt, st, tr, rr, acts in good_rec:
        if shown >= 10: break
        bn = int((acts == "BUY").sum()); sn = int((acts == "SELL").sum())
        print(f"  {bt:>6.3f} {st:>6.3f} | {tr['n_trades']:>5d} {tr['win_rate']:>5.1f}%"
              f" {tr['pnl']:>+8.2f} | {bn:>5d} {sn:>5d} | {rr['n_trades']:>4d} {rr['pnl']:>+7.2f}")
        shown += 1

print("\nBarriendo SIN calibrar...")
good_raw = sweep(b_te_raw, s_te_raw, b_re_raw, s_re_raw)
print_sweep(good_raw, "SIN calibrar")

print("\nBarriendo CON temperatura...")
good_cal = sweep(b_te_cal, s_te_cal, b_re_cal, s_re_cal)
print_sweep(good_cal, "CON temperatura")

# ── resumen final ─────────────────────────────────────────────────────────────

print("\n" + "=" * 72)
print(f"RESULTADO FINAL  {RUN_NAME}")
print("=" * 72)
print(f"  Checkpoint: {CKPT_NAME}  |  T_buy={T_buy:.4f}  T_sell={T_sell:.4f}")
print(f"  Baseline: TEST 131 WR=62.6% PnL=+18.14 | RECENT 7")
for label, good in [("SIN calibrar", good_raw), ("CON temperatura", good_cal)]:
    if good:
        bt, st, tr, rr, _ = good[0]
        print(f"  {label}: B≥{bt:.3f} S≥{st:.3f} → "
              f"n={tr['n_trades']}, WR={tr['win_rate']:.1f}%, PnL={tr['pnl']:+.2f}, RECENT={rr['n_trades']}")
    else:
        print(f"  {label}: sin punto válido")

with open(OUT_DIR / "summary.json", "w") as f:
    json.dump({
        "version": RUN_NAME, "ckpt": CKPT_NAME,
        "T_buy": T_buy, "T_sell": T_sell,
        "top_raw": [(bt, st, tr, rr) for bt, st, tr, rr, _ in good_raw[:5]],
        "top_cal": [(bt, st, tr, rr) for bt, st, tr, rr, _ in good_cal[:5]],
    }, f, indent=2, default=str)
print(f"\nGuardado en {OUT_DIR}")
