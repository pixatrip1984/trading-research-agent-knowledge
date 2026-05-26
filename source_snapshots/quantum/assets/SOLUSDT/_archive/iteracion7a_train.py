"""
Iteracion 7a: gates relajados para mayor cobertura de candidatos.

Diagnóstico (Apr-2026):
  - v6b usa WEAK_BUY=0.30, MID_THR=0.10 → solo 15 weak_buy en últimos 14 días
  - Con WEAK_BUY=0.20, MID_THR=0.05 → 198 weak_buy en mismos 14 días (13x más)
  - El meta-modelo aprende a filtrar calidad dentro del pool ampliado

Cambios vs v6b:
  - WEAK_BUY  0.30 → 0.20
  - WEAK_SELL 0.34 → 0.22
  - MID_THR   0.10 → 0.05
  - LONG_THR  0.10 → 0.05
  - Todo lo demás igual (arquitectura, labels, feature_cols)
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


# --- copiadas de iteracion6b_train para evitar ejecutar su código de módulo ---

class SimpleStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, x: np.ndarray):
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.fit(x)
        return self.transform(x)


class SideDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.w = torch.tensor(w, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.w[idx]


def compute_signed_edge(df: pd.DataFrame, n_forward: int, x_threshold: float) -> np.ndarray:
    close = df["close"].to_numpy()
    high  = df["high"].to_numpy()
    low   = df["low"].to_numpy()
    n = len(df)
    signed_edge = np.zeros(n, dtype=np.float32)
    for t in range(n - n_forward):
        c     = close[t]
        upper = c * (1 + x_threshold)
        lower = c * (1 - x_threshold)
        fu = np.where(high[t + 1:t + 1 + n_forward] >= upper)[0]
        fd = np.where(low[t + 1:t + 1 + n_forward]  <= lower)[0]
        fu = fu[0] if len(fu) else n_forward + 1
        fd = fd[0] if len(fd) else n_forward + 1
        if fu < fd:
            signed_edge[t] = max(0.0, 1.0 - fu / max(n_forward, 1))
        elif fd < fu:
            signed_edge[t] = -max(0.0, 1.0 - fd / max(n_forward, 1))
    return signed_edge


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"

RUN_NAME = os.getenv("RUN_NAME", "v7a_smoke")
OUT_DIR = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START   = os.getenv("DATA_START", "2022-01-01")
TRAIN_END    = os.getenv("TRAIN_END",  "2025-04-30")
VAL_END      = os.getenv("VAL_END",    "2025-10-31")
RECENT_DAYS  = int(os.getenv("RECENT_DAYS", "14"))

# --- gates relajados (cambio principal respecto a v6b) ---
STRONG_BUY  = float(os.getenv("STRONG_BUY",  "0.54"))
STRONG_SELL = float(os.getenv("STRONG_SELL", "0.46"))
WEAK_BUY    = float(os.getenv("WEAK_BUY",    "0.20"))   # v6b=0.30
WEAK_SELL   = float(os.getenv("WEAK_SELL",   "0.22"))   # v6b=0.34
MID_THR     = float(os.getenv("MID_THR",     "0.05"))   # v6b=0.10
LONG_THR    = float(os.getenv("LONG_THR",    "0.05"))   # v6b=0.10
MID_WIN     = int(os.getenv("MID_WIN",       "6"))
LONG_WIN    = int(os.getenv("LONG_WIN",      "12"))

SHORT_FORWARD = int(os.getenv("SHORT_FORWARD", "12"))
SHORT_X       = float(os.getenv("SHORT_X",     "0.005"))
LONG_FORWARD  = int(os.getenv("LONG_FORWARD",  "24"))
LONG_X        = float(os.getenv("LONG_X",      "0.009"))
SHORT_POS_MIN = float(os.getenv("SHORT_POS_MIN", "0.30"))
LONG_POS_MIN  = float(os.getenv("LONG_POS_MIN",  "0.50"))
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "1.0"))

EPOCHS          = int(os.getenv("EPOCHS",          "25"))
BS              = int(os.getenv("BS",              "512"))
LR              = float(os.getenv("LR",            "1e-3"))
WD              = float(os.getenv("WD",            "1e-5"))
POS_WEIGHT_SCALE = float(os.getenv("POS_WEIGHT_SCALE", "1.0"))
NEG_HARD_MULT   = float(os.getenv("NEG_HARD_MULT", "1.5"))
PRINT_EVERY     = int(os.getenv("PRINT_EVERY",     "1"))

THR_FROM  = float(os.getenv("THR_FROM",  "0.55"))
THR_TO    = float(os.getenv("THR_TO",    "0.90"))
THR_STEP  = float(os.getenv("THR_STEP",  "0.04"))

LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL   = int(os.getenv("LIMIT_VAL",   "0"))
LIMIT_TEST  = int(os.getenv("LIMIT_TEST",  "0"))

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE}")
print(f"Gates: WEAK_BUY={WEAK_BUY} WEAK_SELL={WEAK_SELL} MID_THR={MID_THR} LONG_THR={LONG_THR}")


def selection_value(res: dict) -> float:
    if res["n_trades"] < 20:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def build_frame() -> tuple[pd.DataFrame, list[str]]:
    raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    raw_df = raw_df[raw_df["timestamp"] >= DATA_START].reset_index(drop=True)
    feat17 = build_features_17(raw_df)
    first_valid = feat17.notna().all(axis=1).idxmax()
    df = pd.concat([raw_df[["timestamp", "open", "high", "low", "close", "volume", "delta"]], feat17], axis=1)
    df = df.iloc[first_valid:].reset_index(drop=True)
    margin_df = load_prod_margin_full(DATA_START)
    df = df.merge(margin_df, on=["timestamp", "close"], how="inner").reset_index(drop=True)

    score = df["v3m_score"].to_numpy()
    df["edge_short"] = compute_signed_edge(df, SHORT_FORWARD, SHORT_X)
    df["edge_long"]  = compute_signed_edge(df, LONG_FORWARD,  LONG_X)
    df["m3"]  = rolling_mean(score, 3)
    df["m6"]  = rolling_mean(score, MID_WIN)
    df["m12"] = rolling_mean(score, LONG_WIN)
    df["m24"] = rolling_mean(score, 24)
    df["s6"]  = rolling_std(score, MID_WIN)
    df["s12"] = rolling_std(score, LONG_WIN)

    df["strong_buy"]  = score >= STRONG_BUY
    df["strong_sell"] = score <= -STRONG_SELL
    df["weak_buy"] = (
        (~df["strong_buy"])
        & (score >= WEAK_BUY)
        & (df["m6"]  >= MID_THR)
        & (df["m12"] >= LONG_THR)
    )
    df["weak_sell"] = (
        (~df["strong_sell"])
        & (score <= -WEAK_SELL)
        & (df["m6"]  <= -MID_THR)
        & (df["m12"] <= -LONG_THR)
    )

    buy_quality  = np.maximum(np.maximum(df["edge_short"].to_numpy(), 0.0), np.maximum(df["edge_long"].to_numpy(), 0.0))
    sell_quality = np.maximum(np.maximum(-df["edge_short"].to_numpy(), 0.0), np.maximum(-df["edge_long"].to_numpy(), 0.0))

    buy_positive  = df["weak_buy"].to_numpy()  & ((df["edge_short"].to_numpy() >= SHORT_POS_MIN) | (df["edge_long"].to_numpy() >= LONG_POS_MIN))
    sell_positive = df["weak_sell"].to_numpy() & ((-df["edge_short"].to_numpy() >= SHORT_POS_MIN) | (-df["edge_long"].to_numpy() >= LONG_POS_MIN))
    buy_hard_neg  = df["weak_buy"].to_numpy()  & ((df["edge_short"].to_numpy() <= -SHORT_POS_MIN) | (df["edge_long"].to_numpy() <= -LONG_POS_MIN))
    sell_hard_neg = df["weak_sell"].to_numpy() & ((df["edge_short"].to_numpy() >= SHORT_POS_MIN) | (df["edge_long"].to_numpy() >= LONG_POS_MIN))

    df["buy_y"]  = buy_positive.astype(np.float32)
    df["sell_y"] = sell_positive.astype(np.float32)
    buy_w  = np.where(df["weak_buy"],  1.0 + POS_WEIGHT_SCALE * buy_quality,  0.0)
    sell_w = np.where(df["weak_sell"], 1.0 + POS_WEIGHT_SCALE * sell_quality, 0.0)
    buy_w  = np.where(buy_positive,  buy_w,  1.0)
    sell_w = np.where(sell_positive, sell_w, 1.0)
    df["buy_w"]  = np.where(buy_hard_neg,  buy_w  * NEG_HARD_MULT, buy_w).astype(np.float32)
    df["sell_w"] = np.where(sell_hard_neg, sell_w * NEG_HARD_MULT, sell_w).astype(np.float32)

    df["score_abs"]      = np.abs(score)
    df["slope_3_12"]     = df["m3"] - df["m12"]
    df["slope_6_24"]     = df["m6"] - df["m24"]
    df["gap_buy_strong"] = STRONG_BUY  - score
    df["gap_sell_strong"]= STRONG_SELL - np.abs(score)
    df["close_pos_score"]= df["v3m_score"].clip(lower=0.0)
    df["close_neg_score"]= (-df["v3m_score"]).clip(lower=0.0)

    feature_cols = [
        "v3m_score", "score_abs", "m3", "m6", "m12", "m24",
        "slope_3_12", "slope_6_24", "s6", "s12",
        "gap_buy_strong", "gap_sell_strong",
        "bb_pos", "price_pos_288", "rsi_14",
        "ret_1", "ret_6", "ret_12", "ret_24", "ret_48",
        "vol_12", "vol_48", "vol_z50", "delta_ratio",
        "close_pos_score", "close_neg_score",
    ]
    df = df[["timestamp", "close", "strong_buy", "strong_sell", "weak_buy", "weak_sell",
             "buy_y", "sell_y", "buy_w", "sell_w", *feature_cols]].copy()
    df = df[df.notna().all(axis=1)].reset_index(drop=True)
    return df, feature_cols


def maybe_limit(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit > 0:
        return df.iloc[-limit:].reset_index(drop=True)
    return df.reset_index(drop=True)


def make_actions(frame: pd.DataFrame, buy_prob: np.ndarray, sell_prob: np.ndarray, thr_buy: float, thr_sell: float) -> np.ndarray:
    buy  = frame["strong_buy"].to_numpy()  | (frame["weak_buy"].to_numpy()  & (buy_prob  >= thr_buy))
    sell = frame["strong_sell"].to_numpy() | (frame["weak_sell"].to_numpy() & (sell_prob >= thr_sell))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def predict_prob(model: nn.Module, x_np: np.ndarray) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), 2048):
            xb = torch.tensor(x_np[i:i + 2048], dtype=torch.float32, device=DEVICE)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.array([], dtype=np.float32)


def train_side_model(xtr, ytr, wtr, xva, val_df, side):
    ds = SideDataset(xtr, ytr, wtr)
    dl = DataLoader(ds, batch_size=BS, shuffle=True, num_workers=0)
    model = MetaMLP(xtr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

    best_state  = None
    best_metric = -1e18
    best_thr    = None
    thresholds  = [round(x, 3) for x in np.arange(THR_FROM, THR_TO + 1e-9, THR_STEP)]

    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0; n = 0
        for xb, yb, wb in dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE); wb = wb.to(DEVICE)
            logits   = model(xb)
            loss_raw = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            loss     = (loss_raw * wb).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb); n += len(xb)

        prob_val        = predict_prob(model, xva)
        best_ep_metric  = -1e18
        best_ep_thr     = thresholds[0]
        for thr in thresholds:
            if side == "buy":
                acts = np.where(val_df["strong_buy"].to_numpy() | (val_df["weak_buy"].to_numpy() & (prob_val >= thr)), "BUY",
                                np.where(val_df["strong_sell"].to_numpy(), "SELL", "HOLD"))
            else:
                acts = np.where(val_df["strong_buy"].to_numpy(), "BUY",
                                np.where(val_df["strong_sell"].to_numpy() | (val_df["weak_sell"].to_numpy() & (prob_val >= thr)), "SELL", "HOLD"))
            res    = simulate_pnl(acts, val_df["close"].to_numpy())
            metric = selection_value(res)
            if metric > best_ep_metric:
                best_ep_metric = metric; best_ep_thr = thr

        if best_ep_metric > best_metric:
            best_metric = best_ep_metric; best_thr = best_ep_thr
            best_state  = copy.deepcopy(model.state_dict())

        if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
            print(f"  {side} ep{ep:03d} loss={total/max(n,1):.4f} val_metric={best_ep_metric:.4f} thr={best_ep_thr:.3f}")

    if best_state is None:
        raise RuntimeError(f"Sin best_state en side={side}")
    return best_state, float(best_thr), float(best_metric)


# ── main ────────────────────────────────────────────────────────────────────
print(f"\nCargando frame base desde {DATA_START}...")
frame, FEATURE_COLS = build_frame()
ts = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_frame  = frame[ts <= TRAIN_END].reset_index(drop=True)
val_frame    = frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_frame   = frame[ts > VAL_END].reset_index(drop=True)
recent_frame = frame[ts >= recent_start].reset_index(drop=True)

train_frame  = maybe_limit(train_frame,  LIMIT_TRAIN)
val_frame    = maybe_limit(val_frame,    LIMIT_VAL)
test_frame   = maybe_limit(test_frame,   LIMIT_TEST)

buy_train  = train_frame[train_frame["weak_buy"]].reset_index(drop=True)
sell_train = train_frame[train_frame["weak_sell"]].reset_index(drop=True)

print(
    f"Split v7a: Train={len(train_frame):,} Val={len(val_frame):,} Test={len(test_frame):,} Recent={len(recent_frame):,}\n"
    f"  weak_buy={len(buy_train):,} (pos={int(buy_train['buy_y'].sum()):,} neg={int((1-buy_train['buy_y']).sum()):,})\n"
    f"  weak_sell={len(sell_train):,} (pos={int(sell_train['sell_y'].sum()):,} neg={int((1-sell_train['sell_y']).sum()):,})"
)

buy_scaler  = SimpleStandardScaler()
sell_scaler = SimpleStandardScaler()

X_buy_tr  = buy_scaler.fit_transform( buy_train[FEATURE_COLS].to_numpy(dtype=np.float32))
X_sell_tr = sell_scaler.fit_transform(sell_train[FEATURE_COLS].to_numpy(dtype=np.float32))

X_buy_val    = buy_scaler.transform( val_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_buy_test   = buy_scaler.transform( test_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_buy_recent = buy_scaler.transform( recent_frame[FEATURE_COLS].to_numpy(dtype=np.float32))

X_sell_val    = sell_scaler.transform(val_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_sell_test   = sell_scaler.transform(test_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_sell_recent = sell_scaler.transform(recent_frame[FEATURE_COLS].to_numpy(dtype=np.float32))

y_buy_tr  = buy_train["buy_y"].to_numpy(dtype=np.float32)
y_sell_tr = sell_train["sell_y"].to_numpy(dtype=np.float32)
w_buy_tr  = buy_train["buy_w"].to_numpy(dtype=np.float32)
w_sell_tr = sell_train["sell_w"].to_numpy(dtype=np.float32)

if RECENCY_LAMBDA > 0 and len(buy_train)  > 1:
    w_buy_tr  = w_buy_tr  * (1.0 + RECENCY_LAMBDA * np.linspace(0.0, 1.0, len(buy_train),  dtype=np.float32))
if RECENCY_LAMBDA > 0 and len(sell_train) > 1:
    w_sell_tr = w_sell_tr * (1.0 + RECENCY_LAMBDA * np.linspace(0.0, 1.0, len(sell_train), dtype=np.float32))

print("\nEntrenando modelo BUY...")
buy_state,  buy_thr_seed,  buy_metric  = train_side_model(X_buy_tr,  y_buy_tr,  w_buy_tr,  X_buy_val,  val_frame, "buy")
print("\nEntrenando modelo SELL...")
sell_state, sell_thr_seed, sell_metric = train_side_model(X_sell_tr, y_sell_tr, w_sell_tr, X_sell_val, val_frame, "sell")

buy_model  = MetaMLP(len(FEATURE_COLS)).to(DEVICE)
sell_model = MetaMLP(len(FEATURE_COLS)).to(DEVICE)
buy_model.load_state_dict(buy_state)
sell_model.load_state_dict(sell_state)

prob_buy_val    = predict_prob(buy_model,  X_buy_val)
prob_sell_val   = predict_prob(sell_model, X_sell_val)
prob_buy_test   = predict_prob(buy_model,  X_buy_test)
prob_sell_test  = predict_prob(sell_model, X_sell_test)
prob_buy_recent = predict_prob(buy_model,  X_buy_recent)
prob_sell_recent= predict_prob(sell_model, X_sell_recent)

thresholds    = [round(x, 3) for x in np.arange(THR_FROM, THR_TO + 1e-9, THR_STEP)]
best_buy_thr  = buy_thr_seed
best_sell_thr = sell_thr_seed
best_metric   = -1e18
best_val = best_test = best_recent = None

for thr_buy in thresholds:
    for thr_sell in thresholds:
        val_res = simulate_pnl(make_actions(val_frame, prob_buy_val, prob_sell_val, thr_buy, thr_sell), val_frame["close"].to_numpy())
        metric  = selection_value(val_res)
        if metric > best_metric:
            best_metric   = metric
            best_buy_thr  = thr_buy
            best_sell_thr = thr_sell
            best_val      = val_res
            best_test     = simulate_pnl(make_actions(test_frame,   prob_buy_test,   prob_sell_test,   thr_buy, thr_sell), test_frame["close"].to_numpy())
            best_recent   = simulate_pnl(make_actions(recent_frame,  prob_buy_recent, prob_sell_recent, thr_buy, thr_sell), recent_frame["close"].to_numpy())

strong_only_test   = simulate_pnl(make_actions(test_frame,   np.zeros(len(test_frame),   dtype=np.float32), np.zeros(len(test_frame),   dtype=np.float32), 1.1, 1.1), test_frame["close"].to_numpy())
strong_only_recent = simulate_pnl(make_actions(recent_frame, np.zeros(len(recent_frame), dtype=np.float32), np.zeros(len(recent_frame), dtype=np.float32), 1.1, 1.1), recent_frame["close"].to_numpy())
weak_raw_test      = simulate_pnl(make_actions(test_frame,   np.ones(len(test_frame),    dtype=np.float32), np.ones(len(test_frame),    dtype=np.float32), 0.0, 0.0),  test_frame["close"].to_numpy())
weak_raw_recent    = simulate_pnl(make_actions(recent_frame, np.ones(len(recent_frame),  dtype=np.float32), np.ones(len(recent_frame),  dtype=np.float32), 0.0, 0.0),  recent_frame["close"].to_numpy())

print("\n" + "=" * 72)
print(f"EVALUACION FINAL {RUN_NAME}")
print("=" * 72)
print(f"{'Modelo':<22} {'ThrB':>6} {'ThrS':>6} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
print("-" * 96)
for name, thr_buy, thr_sell, rt, rr in [
    ("strong_only",  1.10, 1.10, strong_only_test,  strong_only_recent),
    ("weak_raw",     0.00, 0.00, weak_raw_test,      weak_raw_recent),
    (RUN_NAME, best_buy_thr, best_sell_thr, best_test, best_recent),
]:
    print(f"{name:<22} {thr_buy:>6.3f} {thr_sell:>6.3f} "
          f"${rt['pnl']:>+8.2f} {rt['n_trades']:>6} {rt['win_rate']:>7.1f}% "
          f"${rr['pnl']:>+8.2f} {rr['n_trades']:>6}")

summary = {
    "version": RUN_NAME,
    "best_buy_thr":  float(best_buy_thr),
    "best_sell_thr": float(best_sell_thr),
    "val": best_val, "test": best_test, "recent": best_recent,
    "strong_only_test": strong_only_test,
    "weak_raw_test":    weak_raw_test,
    "config": {
        "strong_buy": STRONG_BUY, "strong_sell": STRONG_SELL,
        "weak_buy":   WEAK_BUY,   "weak_sell":   WEAK_SELL,
        "mid_thr":    MID_THR,    "long_thr":    LONG_THR,
        "mid_win":    MID_WIN,    "long_win":    LONG_WIN,
        "short_forward": SHORT_FORWARD, "short_x": SHORT_X,
        "long_forward":  LONG_FORWARD,  "long_x":  LONG_X,
        "short_pos_min": SHORT_POS_MIN, "long_pos_min": LONG_POS_MIN,
        "recency_lambda": RECENCY_LAMBDA,
        "feature_cols": FEATURE_COLS,
    },
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save({
    "buy_state_dict":   buy_state,
    "sell_state_dict":  sell_state,
    "feature_cols":     FEATURE_COLS,
    "buy_scaler_mean":  buy_scaler.mean_.tolist(),
    "buy_scaler_scale": buy_scaler.scale_.tolist(),
    "sell_scaler_mean": sell_scaler.mean_.tolist(),
    "sell_scaler_scale":sell_scaler.scale_.tolist(),
    "best_buy_thr":  best_buy_thr,
    "best_sell_thr": best_sell_thr,
    "config": summary["config"],
}, OUT_DIR / "model_final.pt")

print(f"\nMejor BUY thr={best_buy_thr:.3f} SELL thr={best_sell_thr:.3f} "
      f"| TEST ${best_test['pnl']:+.2f} N={best_test['n_trades']} WR={best_test['win_rate']:.1f}% "
      f"| RECENT ${best_recent['pnl']:+.2f} N={best_recent['n_trades']}")
print(f"Guardado en {OUT_DIR}")
