"""
Iteracion 7b: fine-tune de v6b sobre datos recientes con gates relajados.

Motivación:
  - v6b entrenó con datos 2022-2025: el régimen reciente de mercado es distinto
  - v7a con gates relajados tiene más candidatos pero el modelo aprende desde 0 con ruido
  - Solución: partir de los pesos aprendidos de v6b + fine-tune sobre ventana reciente

Estrategia:
  - PRETRAIN: inicializar desde v6b_side_bal_full8 (pesos + scalers re-ajustados)
  - DATA_START = 2024-01-01  (foco en régimen reciente ~16 meses de train)
  - TRAIN_END  = 2025-07-31  (incluye parte del VAL viejo de v6b para más señal reciente)
  - VAL_END    = 2025-10-31
  - TEST       = 2025-11-01 en adelante (igual que siempre)
  - Gates v7a  (WEAK_BUY=0.20, WEAK_SELL=0.22) para suficientes candidatos
  - LR=1e-4   (fine-tune, no scratch)
  - RECENCY_LAMBDA=3.0 (énfasis en lo más reciente dentro de la ventana)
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from iteracion6a_eval import DEVICE, MetaMLP, load_prod_margin_full, rolling_mean, rolling_std
from v5_family_eval import build_features_17, simulate_pnl


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"

RUN_NAME    = os.getenv("RUN_NAME",    "v7b_ft_smoke")
OUT_DIR     = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Checkpoint de partida para fine-tune
PRETRAIN_CKPT = os.getenv(
    "PRETRAIN_CKPT",
    str(BASE_DIR / "imitation_results" / "v6b_side_bal_full8" / "model_final.pt"),
)

# Ventana de datos recientes
DATA_START  = os.getenv("DATA_START",  "2024-01-01")
TRAIN_END   = os.getenv("TRAIN_END",   "2025-07-31")
VAL_END     = os.getenv("VAL_END",     "2025-10-31")
RECENT_DAYS = int(os.getenv("RECENT_DAYS", "14"))

# Gates relajados (v7a)
STRONG_BUY  = float(os.getenv("STRONG_BUY",  "0.54"))
STRONG_SELL = float(os.getenv("STRONG_SELL", "0.46"))
WEAK_BUY    = float(os.getenv("WEAK_BUY",    "0.20"))
WEAK_SELL   = float(os.getenv("WEAK_SELL",   "0.22"))
MID_THR     = float(os.getenv("MID_THR",     "0.05"))
LONG_THR    = float(os.getenv("LONG_THR",    "0.05"))
MID_WIN     = int(os.getenv("MID_WIN",       "6"))
LONG_WIN    = int(os.getenv("LONG_WIN",      "12"))

# Labels (igual que v6b)
SHORT_FORWARD  = int(os.getenv("SHORT_FORWARD",  "12"))
SHORT_X        = float(os.getenv("SHORT_X",       "0.005"))
LONG_FORWARD   = int(os.getenv("LONG_FORWARD",   "24"))
LONG_X         = float(os.getenv("LONG_X",        "0.009"))
SHORT_POS_MIN  = float(os.getenv("SHORT_POS_MIN", "0.30"))
LONG_POS_MIN   = float(os.getenv("LONG_POS_MIN",  "0.50"))
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "3.0"))

# Fine-tune hyper
EPOCHS           = int(os.getenv("EPOCHS",           "20"))
BS               = int(os.getenv("BS",               "512"))
LR               = float(os.getenv("LR",             "1e-4"))   # fino
WD               = float(os.getenv("WD",             "1e-5"))
POS_WEIGHT_SCALE = float(os.getenv("POS_WEIGHT_SCALE", "1.0"))
NEG_HARD_MULT    = float(os.getenv("NEG_HARD_MULT",    "1.5"))
PRINT_EVERY      = int(os.getenv("PRINT_EVERY",       "1"))

THR_FROM = float(os.getenv("THR_FROM", "0.55"))
THR_TO   = float(os.getenv("THR_TO",   "0.92"))
THR_STEP = float(os.getenv("THR_STEP", "0.03"))

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE}")
print(f"Pretrain: {Path(PRETRAIN_CKPT).parent.name}")
print(f"Ventana train: {DATA_START} → {TRAIN_END}  |  val: → {VAL_END}")
print(f"Gates: WEAK_BUY={WEAK_BUY} WEAK_SELL={WEAK_SELL} MID={MID_THR} LONG={LONG_THR}")
print(f"LR={LR}  EPOCHS={EPOCHS}  RECENCY_LAMBDA={RECENCY_LAMBDA}")


# ── helpers ────────────────────────────────────────────────────────────────

class SimpleStandardScaler:
    def __init__(self): self.mean_ = self.scale_ = None

    def fit(self, x: np.ndarray):
        self.mean_  = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, x):  return (x - self.mean_) / self.scale_
    def fit_transform(self, x): self.fit(x); return self.transform(x)


class SideDataset(Dataset):
    def __init__(self, x, y, w):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.w = torch.tensor(w, dtype=torch.float32)
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i], self.w[i]


def compute_signed_edge(df: pd.DataFrame, n_forward: int, x_thr: float) -> np.ndarray:
    close = df["close"].to_numpy(); high = df["high"].to_numpy(); low = df["low"].to_numpy()
    n = len(df); out = np.zeros(n, dtype=np.float32)
    for t in range(n - n_forward):
        c = close[t]; upper = c * (1 + x_thr); lower = c * (1 - x_thr)
        fu = np.where(high[t+1:t+1+n_forward] >= upper)[0]
        fd = np.where(low [t+1:t+1+n_forward] <= lower)[0]
        fu = fu[0] if len(fu) else n_forward + 1
        fd = fd[0] if len(fd) else n_forward + 1
        if   fu < fd: out[t] =  max(0., 1. - fu / max(n_forward, 1))
        elif fd < fu: out[t] = -max(0., 1. - fd / max(n_forward, 1))
    return out


def selection_value(res: dict) -> float:
    if res["n_trades"] < 20: return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def make_actions(frame, prob_buy, prob_sell, thr_buy, thr_sell):
    buy  = frame["strong_buy"].to_numpy()  | (frame["weak_buy"].to_numpy()  & (prob_buy  >= thr_buy))
    sell = frame["strong_sell"].to_numpy() | (frame["weak_sell"].to_numpy() & (prob_sell >= thr_sell))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def predict_prob(model, x_np):
    out = []; model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), 2048):
            xb = torch.tensor(x_np[i:i+2048], dtype=torch.float32, device=DEVICE)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.array([], dtype=np.float32)


# ── build_frame ─────────────────────────────────────────────────────────────

def build_frame() -> tuple[pd.DataFrame, list[str]]:
    raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    raw_df = raw_df[raw_df["timestamp"] >= DATA_START].reset_index(drop=True)
    feat17 = build_features_17(raw_df)
    fv = feat17.notna().all(axis=1).idxmax()
    df = pd.concat([raw_df[["timestamp","open","high","low","close","volume","delta"]], feat17], axis=1)
    df = df.iloc[fv:].reset_index(drop=True)
    margin_df = load_prod_margin_full(DATA_START)
    df = df.merge(margin_df, on=["timestamp","close"], how="inner").reset_index(drop=True)

    score = df["v3m_score"].to_numpy()
    df["edge_short"] = compute_signed_edge(df, SHORT_FORWARD, SHORT_X)
    df["edge_long"]  = compute_signed_edge(df, LONG_FORWARD,  LONG_X)
    df["m3"]  = rolling_mean(score, 3);   df["m6"]  = rolling_mean(score, MID_WIN)
    df["m12"] = rolling_mean(score, LONG_WIN); df["m24"] = rolling_mean(score, 24)
    df["s6"]  = rolling_std(score, MID_WIN);   df["s12"] = rolling_std(score, LONG_WIN)

    df["strong_buy"]  = score >= STRONG_BUY
    df["strong_sell"] = score <= -STRONG_SELL
    df["weak_buy"]  = (~df["strong_buy"])  & (score >= WEAK_BUY)  & (df["m6"] >= MID_THR)  & (df["m12"] >= LONG_THR)
    df["weak_sell"] = (~df["strong_sell"]) & (score <= -WEAK_SELL) & (df["m6"] <= -MID_THR) & (df["m12"] <= -LONG_THR)

    bq = np.maximum(np.maximum(df["edge_short"].to_numpy(), 0.), np.maximum(df["edge_long"].to_numpy(), 0.))
    sq = np.maximum(np.maximum(-df["edge_short"].to_numpy(), 0.), np.maximum(-df["edge_long"].to_numpy(), 0.))
    bp = df["weak_buy"].to_numpy()  & ((df["edge_short"].to_numpy() >= SHORT_POS_MIN) | (df["edge_long"].to_numpy() >= LONG_POS_MIN))
    sp = df["weak_sell"].to_numpy() & ((-df["edge_short"].to_numpy() >= SHORT_POS_MIN) | (-df["edge_long"].to_numpy() >= LONG_POS_MIN))
    bn = df["weak_buy"].to_numpy()  & ((df["edge_short"].to_numpy() <= -SHORT_POS_MIN) | (df["edge_long"].to_numpy() <= -LONG_POS_MIN))
    sn = df["weak_sell"].to_numpy() & ((df["edge_short"].to_numpy() >= SHORT_POS_MIN) | (df["edge_long"].to_numpy() >= LONG_POS_MIN))

    df["buy_y"]  = bp.astype(np.float32); df["sell_y"] = sp.astype(np.float32)
    bw = np.where(df["weak_buy"],  1. + POS_WEIGHT_SCALE * bq, 0.)
    sw = np.where(df["weak_sell"], 1. + POS_WEIGHT_SCALE * sq, 0.)
    bw = np.where(bp, bw, 1.); sw = np.where(sp, sw, 1.)
    df["buy_w"]  = np.where(bn, bw * NEG_HARD_MULT, bw).astype(np.float32)
    df["sell_w"] = np.where(sn, sw * NEG_HARD_MULT, sw).astype(np.float32)

    df["score_abs"]       = np.abs(score)
    df["slope_3_12"]      = df["m3"] - df["m12"]
    df["slope_6_24"]      = df["m6"] - df["m24"]
    df["gap_buy_strong"]  = STRONG_BUY  - score
    df["gap_sell_strong"] = STRONG_SELL - np.abs(score)
    df["close_pos_score"] = df["v3m_score"].clip(lower=0.)
    df["close_neg_score"] = (-df["v3m_score"]).clip(lower=0.)

    feature_cols = [
        "v3m_score","score_abs","m3","m6","m12","m24",
        "slope_3_12","slope_6_24","s6","s12",
        "gap_buy_strong","gap_sell_strong",
        "bb_pos","price_pos_288","rsi_14",
        "ret_1","ret_6","ret_12","ret_24","ret_48",
        "vol_12","vol_48","vol_z50","delta_ratio",
        "close_pos_score","close_neg_score",
    ]
    df = df[["timestamp","close","strong_buy","strong_sell","weak_buy","weak_sell",
             "buy_y","sell_y","buy_w","sell_w",*feature_cols]].copy()
    return df[df.notna().all(axis=1)].reset_index(drop=True), feature_cols


def train_side(xtr, ytr, wtr, xva, val_df, side, init_state):
    ds = SideDataset(xtr, ytr, wtr)
    dl = DataLoader(ds, batch_size=BS, shuffle=True, num_workers=0)
    model = MetaMLP(xtr.shape[1]).to(DEVICE)
    model.load_state_dict(init_state)            # ← partir de v6b
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

    thresholds  = [round(x, 3) for x in np.arange(THR_FROM, THR_TO + 1e-9, THR_STEP)]
    best_state  = None; best_metric = -1e18; best_thr = thresholds[0]

    for ep in range(1, EPOCHS + 1):
        model.train(); total = 0.; n = 0
        for xb, yb, wb in dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE); wb = wb.to(DEVICE)
            loss = (F.binary_cross_entropy_with_logits(model(xb), yb, reduction="none") * wb).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item() * len(xb); n += len(xb)

        pv = predict_prob(model, xva)
        best_ep = -1e18; best_ep_thr = thresholds[0]
        for thr in thresholds:
            if side == "buy":
                acts = np.where(val_df["strong_buy"].to_numpy() | (val_df["weak_buy"].to_numpy() & (pv >= thr)), "BUY",
                                np.where(val_df["strong_sell"].to_numpy(), "SELL", "HOLD"))
            else:
                acts = np.where(val_df["strong_buy"].to_numpy(), "BUY",
                                np.where(val_df["strong_sell"].to_numpy() | (val_df["weak_sell"].to_numpy() & (pv >= thr)), "SELL", "HOLD"))
            m = selection_value(simulate_pnl(acts, val_df["close"].to_numpy()))
            if m > best_ep: best_ep = m; best_ep_thr = thr
        if best_ep > best_metric:
            best_metric = best_ep; best_thr = best_ep_thr
            best_state  = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
            print(f"  {side} ep{ep:03d} loss={total/max(n,1):.4f} val_metric={best_ep:.4f} thr={best_ep_thr:.3f}")

    return best_state, float(best_thr), float(best_metric)


# ── main ────────────────────────────────────────────────────────────────────

print(f"\nCargando frame desde {DATA_START}...")
frame, FEATURE_COLS = build_frame()
ts = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_frame  = frame[ts <= TRAIN_END].reset_index(drop=True)
val_frame    = frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_frame   = frame[ts > VAL_END].reset_index(drop=True)
recent_frame = frame[ts >= recent_start].reset_index(drop=True)

buy_train  = train_frame[train_frame["weak_buy"]].reset_index(drop=True)
sell_train = train_frame[train_frame["weak_sell"]].reset_index(drop=True)

print(
    f"Split: Train={len(train_frame):,} Val={len(val_frame):,} Test={len(test_frame):,} Recent={len(recent_frame):,}\n"
    f"  weak_buy={len(buy_train):,}  (pos={int(buy_train['buy_y'].sum()):,})\n"
    f"  weak_sell={len(sell_train):,} (pos={int(sell_train['sell_y'].sum()):,})"
)

# Cargar v6b como punto de partida
print(f"\nCargando pretrain desde {Path(PRETRAIN_CKPT).parent.name}...")
ckpt_pretrain = torch.load(PRETRAIN_CKPT, map_location=DEVICE, weights_only=False)
buy_init  = ckpt_pretrain["buy_state_dict"]
sell_init = ckpt_pretrain["sell_state_dict"]

# Scalers: re-ajustar sobre datos recientes o reutilizar los del pretrain
KEEP_PRETRAIN_SCALERS = os.getenv("KEEP_PRETRAIN_SCALERS", "1") == "1"

buy_scaler  = SimpleStandardScaler()
sell_scaler = SimpleStandardScaler()

if KEEP_PRETRAIN_SCALERS:
    # Mantener scalers del pretrain para preservar la representación interna
    buy_scaler.mean_  = np.array(ckpt_pretrain["buy_scaler_mean"],  dtype=np.float32)
    buy_scaler.scale_ = np.array(ckpt_pretrain["buy_scaler_scale"], dtype=np.float32)
    sell_scaler.mean_  = np.array(ckpt_pretrain["sell_scaler_mean"],  dtype=np.float32)
    sell_scaler.scale_ = np.array(ckpt_pretrain["sell_scaler_scale"], dtype=np.float32)
    X_buy_tr  = buy_scaler.transform( buy_train[FEATURE_COLS].to_numpy(dtype=np.float32))
    X_sell_tr = sell_scaler.transform(sell_train[FEATURE_COLS].to_numpy(dtype=np.float32))
    print("Scalers: reutilizando pretrain (representación interna preservada)")
else:
    X_buy_tr  = buy_scaler.fit_transform( buy_train[FEATURE_COLS].to_numpy(dtype=np.float32))
    X_sell_tr = sell_scaler.fit_transform(sell_train[FEATURE_COLS].to_numpy(dtype=np.float32))
    print("Scalers: re-ajustados sobre datos recientes")

X_buy_val    = buy_scaler.transform( val_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_buy_test   = buy_scaler.transform( test_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_buy_recent = buy_scaler.transform( recent_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_sell_val    = sell_scaler.transform(val_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_sell_test   = sell_scaler.transform(test_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_sell_recent = sell_scaler.transform(recent_frame[FEATURE_COLS].to_numpy(dtype=np.float32))

y_buy_tr = buy_train["buy_y"].to_numpy(dtype=np.float32)
y_sell_tr= sell_train["sell_y"].to_numpy(dtype=np.float32)
w_buy_tr = buy_train["buy_w"].to_numpy(dtype=np.float32)
w_sell_tr= sell_train["sell_w"].to_numpy(dtype=np.float32)

if RECENCY_LAMBDA > 0 and len(buy_train)  > 1:
    w_buy_tr  = w_buy_tr  * (1. + RECENCY_LAMBDA * np.linspace(0., 1., len(buy_train),  dtype=np.float32))
if RECENCY_LAMBDA > 0 and len(sell_train) > 1:
    w_sell_tr = w_sell_tr * (1. + RECENCY_LAMBDA * np.linspace(0., 1., len(sell_train), dtype=np.float32))

print("\nFine-tune BUY (desde v6b)...")
buy_state,  buy_thr,  _ = train_side(X_buy_tr,  y_buy_tr,  w_buy_tr,  X_buy_val,  val_frame, "buy",  buy_init)
print("\nFine-tune SELL (desde v6b)...")
sell_state, sell_thr, _ = train_side(X_sell_tr, y_sell_tr, w_sell_tr, X_sell_val, val_frame, "sell", sell_init)

buy_model  = MetaMLP(len(FEATURE_COLS)).to(DEVICE); buy_model.load_state_dict(buy_state)
sell_model = MetaMLP(len(FEATURE_COLS)).to(DEVICE); sell_model.load_state_dict(sell_state)

pb_val = predict_prob(buy_model,  X_buy_val);    ps_val = predict_prob(sell_model, X_sell_val)
pb_test= predict_prob(buy_model,  X_buy_test);   ps_test= predict_prob(sell_model, X_sell_test)
pb_rec = predict_prob(buy_model,  X_buy_recent); ps_rec = predict_prob(sell_model, X_sell_recent)

thresholds = [round(x, 3) for x in np.arange(THR_FROM, THR_TO + 1e-9, THR_STEP)]
best_buy_thr = buy_thr; best_sell_thr = sell_thr; best_metric = -1e18
best_val = best_test = best_recent = None
for tb in thresholds:
    for ts_ in thresholds:
        vr  = simulate_pnl(make_actions(val_frame, pb_val, ps_val, tb, ts_), val_frame["close"].to_numpy())
        m   = selection_value(vr)
        if m > best_metric:
            best_metric = m; best_buy_thr = tb; best_sell_thr = ts_; best_val = vr
            best_test   = simulate_pnl(make_actions(test_frame,   pb_test, ps_test, tb, ts_), test_frame["close"].to_numpy())
            best_recent = simulate_pnl(make_actions(recent_frame, pb_rec,  ps_rec,  tb, ts_), recent_frame["close"].to_numpy())

so_test   = simulate_pnl(make_actions(test_frame,   np.zeros(len(test_frame),   dtype=np.float32), np.zeros(len(test_frame),   dtype=np.float32), 1.1, 1.1), test_frame["close"].to_numpy())
so_recent = simulate_pnl(make_actions(recent_frame, np.zeros(len(recent_frame), dtype=np.float32), np.zeros(len(recent_frame), dtype=np.float32), 1.1, 1.1), recent_frame["close"].to_numpy())
wr_test   = simulate_pnl(make_actions(test_frame,   np.ones(len(test_frame),    dtype=np.float32), np.ones(len(test_frame),    dtype=np.float32), 0.0, 0.0),  test_frame["close"].to_numpy())
wr_recent = simulate_pnl(make_actions(recent_frame, np.ones(len(recent_frame),  dtype=np.float32), np.ones(len(recent_frame),  dtype=np.float32), 0.0, 0.0),  recent_frame["close"].to_numpy())

print("\n" + "=" * 72)
print(f"EVALUACION FINAL {RUN_NAME}")
print("=" * 72)
print(f"{'Modelo':<22} {'ThrB':>6} {'ThrS':>6} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
print("-" * 96)
for name, tb, ts_, rt, rr in [
    ("strong_only",      1.10, 1.10, so_test,   so_recent),
    ("weak_raw",         0.00, 0.00, wr_test,   wr_recent),
    (RUN_NAME, best_buy_thr, best_sell_thr, best_test, best_recent),
]:
    print(f"{name:<22} {tb:>6.3f} {ts_:>6.3f} ${rt['pnl']:>+8.2f} {rt['n_trades']:>6} {rt['win_rate']:>7.1f}% ${rr['pnl']:>+8.2f} {rr['n_trades']:>6}")

summary = {
    "version": RUN_NAME, "pretrain": PRETRAIN_CKPT,
    "best_buy_thr": float(best_buy_thr), "best_sell_thr": float(best_sell_thr),
    "val": best_val, "test": best_test, "recent": best_recent,
    "config": {
        "strong_buy": STRONG_BUY, "strong_sell": STRONG_SELL,
        "weak_buy": WEAK_BUY, "weak_sell": WEAK_SELL,
        "mid_thr": MID_THR, "long_thr": LONG_THR,
        "mid_win": MID_WIN, "long_win": LONG_WIN,
        "short_forward": SHORT_FORWARD, "short_x": SHORT_X,
        "long_forward": LONG_FORWARD, "long_x": LONG_X,
        "short_pos_min": SHORT_POS_MIN, "long_pos_min": LONG_POS_MIN,
        "recency_lambda": RECENCY_LAMBDA, "feature_cols": FEATURE_COLS,
    },
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save({
    "buy_state_dict": buy_state, "sell_state_dict": sell_state,
    "feature_cols": FEATURE_COLS,
    "buy_scaler_mean":  buy_scaler.mean_.tolist(),
    "buy_scaler_scale": buy_scaler.scale_.tolist(),
    "sell_scaler_mean": sell_scaler.mean_.tolist(),
    "sell_scaler_scale":sell_scaler.scale_.tolist(),
    "best_buy_thr": best_buy_thr, "best_sell_thr": best_sell_thr,
    "config": summary["config"],
}, OUT_DIR / "model_final.pt")

print(f"\nMejor BUY thr={best_buy_thr:.3f} SELL thr={best_sell_thr:.3f} "
      f"| TEST ${best_test['pnl']:+.2f} N={best_test['n_trades']} WR={best_test['win_rate']:.1f}% "
      f"| RECENT ${best_recent['pnl']:+.2f} N={best_recent['n_trades']}")
print(f"Guardado en {OUT_DIR}")
