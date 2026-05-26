"""
Iteracion 6a: meta-filtro tabular sobre `prod_dir_margin`.

Idea:
  - no reemplaza la señal base
  - deja pasar señales fuertes de `prod_dir_margin`
  - aprende a aceptar/rechazar solo señales debiles pero convergentes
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

from v5_family_eval import build_features_17, simulate_pnl


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"
V3P_PATH = BASE_DIR / "imitation_results" / "v3p" / "model_final.pt"
V3I_PATH = BASE_DIR / "imitation_results" / "v3i" / "model_final.pt"
V3L_PATH = BASE_DIR / "imitation_results" / "v3l" / "model_final.pt"

RUN_NAME = os.getenv("RUN_NAME", "v6a_meta")
OUT_DIR = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START = os.getenv("DATA_START", "2022-01-01")
TRAIN_END = os.getenv("TRAIN_END", "2025-04-30")
VAL_END = os.getenv("VAL_END", "2025-10-31")
RECENT_DAYS = int(os.getenv("RECENT_DAYS", "14"))

STRONG_BUY = float(os.getenv("STRONG_BUY", "0.54"))
STRONG_SELL = float(os.getenv("STRONG_SELL", "0.46"))
WEAK_BUY = float(os.getenv("WEAK_BUY", "0.34"))
WEAK_SELL = float(os.getenv("WEAK_SELL", "0.38"))
MID_THR = float(os.getenv("MID_THR", "0.14"))
LONG_THR = float(os.getenv("LONG_THR", "0.14"))
MID_WIN = int(os.getenv("MID_WIN", "6"))
LONG_WIN = int(os.getenv("LONG_WIN", "12"))

SHORT_FORWARD = int(os.getenv("SHORT_FORWARD", "12"))
SHORT_X = float(os.getenv("SHORT_X", "0.005"))
LONG_FORWARD = int(os.getenv("LONG_FORWARD", "24"))
LONG_X = float(os.getenv("LONG_X", "0.009"))
SHORT_POS_MIN = float(os.getenv("SHORT_POS_MIN", "0.35"))
LONG_POS_MIN = float(os.getenv("LONG_POS_MIN", "0.55"))
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "0.5"))

H1 = int(os.getenv("H1", "64"))
H2 = int(os.getenv("H2", "32"))
DROPOUT = float(os.getenv("DROPOUT", "0.10"))
EPOCHS = int(os.getenv("EPOCHS", "12"))
BS = int(os.getenv("BS", "512"))
LR = float(os.getenv("LR", "1e-3"))
WD = float(os.getenv("WD", "1e-5"))
POS_WEIGHT_SCALE = float(os.getenv("POS_WEIGHT_SCALE", "1.0"))
NEG_HARD_MULT = float(os.getenv("NEG_HARD_MULT", "1.5"))
PRINT_EVERY = int(os.getenv("PRINT_EVERY", "1"))

LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL = int(os.getenv("LIMIT_VAL", "0"))
LIMIT_TEST = int(os.getenv("LIMIT_TEST", "0"))

THRESHOLDS = [round(x, 3) for x in np.arange(0.35, 0.951, 0.05)]

FEE_TAKER = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


class PolicyMLP_2L(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class PolicyMLP_3L(nn.Module):
    def __init__(self, i, h1, h2, h3, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
            nn.Linear(h2, h3), nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class SimpleStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, x):
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, x):
        return (x - self.mean_) / self.scale_

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)


class MetaMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, H1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(H1, H2),
            nn.ReLU(),
            nn.Dropout(DROPOUT / 2),
            nn.Linear(H2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class MetaDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.w = torch.tensor(w, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.w[idx]


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).mean().to_numpy()


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).std().to_numpy()


def compute_signed_edge(df: pd.DataFrame, n_forward: int, x_threshold: float) -> np.ndarray:
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)
    signed_edge = np.zeros(n, dtype=np.float32)
    for t in range(n - n_forward):
        c = close[t]
        upper = c * (1 + x_threshold)
        lower = c * (1 - x_threshold)
        fu = np.where(high[t + 1:t + 1 + n_forward] >= upper)[0]
        fd = np.where(low[t + 1:t + 1 + n_forward] <= lower)[0]
        fu = fu[0] if len(fu) else n_forward + 1
        fd = fd[0] if len(fd) else n_forward + 1
        if fu < fd:
            signed_edge[t] = max(0.0, 1.0 - fu / max(n_forward, 1))
        elif fd < fu:
            signed_edge[t] = -max(0.0, 1.0 - fd / max(n_forward, 1))
    return signed_edge


def load_prod_margin_full() -> pd.DataFrame:
    ck_i = torch.load(V3I_PATH, map_location=DEVICE)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE)
    ck_p = torch.load(V3P_PATH, map_location=DEVICE)

    model_i = PolicyMLP_2L(17, ck_i["config"]["h1"], ck_i["config"]["h2"], ck_i["config"]["dropout"]).to(DEVICE)
    model_l = PolicyMLP_3L(len(ck_l["feature_cols"]), ck_l["config"]["h1"], ck_l["config"]["h2"], ck_l["config"]["h3"], ck_l["config"]["dropout"]).to(DEVICE)
    if "h3" in ck_p["config"]:
        model_p = PolicyMLP_3L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["h3"], ck_p["config"]["dropout"]).to(DEVICE)
    else:
        model_p = PolicyMLP_2L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["dropout"]).to(DEVICE)
    model_i.load_state_dict(ck_i["state_dict"])
    model_l.load_state_dict(ck_l["state_dict"])
    model_p.load_state_dict(ck_p["state_dict"])
    model_i.eval()
    model_l.eval()
    model_p.eval()

    base_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    base_df = base_df.sort_values("timestamp").reset_index(drop=True)
    base_df = base_df[base_df["timestamp"] >= DATA_START].reset_index(drop=True)

    feats17 = build_features_17(base_df)
    full17 = pd.concat([base_df[["timestamp", "close"]], feats17], axis=1)
    full17 = full17.iloc[feats17.notna().all(axis=1).idxmax():].reset_index(drop=True)

    def build_features_20(df: pd.DataFrame) -> pd.DataFrame:
        feats = build_features_17(df)
        s_c = pd.Series(df["close"].values)
        s_h = pd.Series(df["high"].values)
        s_l = pd.Series(df["low"].values)
        log_c = np.log(df["close"].values)
        extra = {
            "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
            "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
            "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
        }
        return pd.concat([feats, pd.DataFrame(extra)], axis=1)

    feats20 = build_features_20(base_df)
    full20 = pd.concat([base_df[["timestamp", "close"]], feats20], axis=1)
    full20 = full20.iloc[feats20.notna().all(axis=1).idxmax():].reset_index(drop=True)

    def transform(df_in, feature_cols, ckpt):
        x = df_in[feature_cols].values.astype(np.float64)
        x[np.isinf(x)] = np.nan
        med = np.array(ckpt["medians"])
        lo = np.array(ckpt["clip_lo"])
        hi = np.array(ckpt["clip_hi"])
        mean = np.array(ckpt["scaler_mean"])
        scale = np.array(ckpt["scaler_scale"])
        nan_idx = np.where(np.isnan(x))
        x[nan_idx] = np.take(med, nan_idx[1])
        np.clip(x, lo, hi, out=x)
        return ((x - mean) / scale).astype(np.float32)

    def probs(model_, x):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 1024):
                xb = torch.tensor(x[i:i + 1024], device=DEVICE)
                out.append(torch.softmax(model_(xb), dim=1).cpu())
        return torch.cat(out).numpy()

    x17 = transform(full17, list(feats17.columns), ck_i)
    x20 = transform(full20, ck_l["feature_cols"], ck_l)
    if len(ck_p["feature_cols"]) == len(feats20.columns):
        p_src = full20
    else:
        p_src = full17
    xp = transform(p_src, ck_p["feature_cols"], ck_p)

    pi = probs(model_i, x17)
    pl = probs(model_l, x20)
    pp = probs(model_p, xp)

    fi = pd.DataFrame({"timestamp": pd.to_datetime(full17["timestamp"]), "close": full17["close"], "i_sell": pi[:, 0], "i_hold": pi[:, 1], "i_buy": pi[:, 2]})
    fl = pd.DataFrame({"timestamp": pd.to_datetime(full20["timestamp"]), "close": full20["close"], "l_sell": pl[:, 0], "l_hold": pl[:, 1], "l_buy": pl[:, 2]})
    fp = pd.DataFrame({"timestamp": pd.to_datetime(p_src["timestamp"]), "close": p_src["close"], "p_sell": pp[:, 0], "p_hold": pp[:, 1], "p_buy": pp[:, 2]})

    merged = fp.merge(fi, on=["timestamp", "close"], how="inner").merge(fl, on=["timestamp", "close"], how="inner")
    merged["base_sell"] = 0.70 * merged["p_sell"] + 0.24 * merged["i_sell"] + 0.06 * merged["l_sell"]
    merged["base_hold"] = 0.70 * merged["p_hold"] + 0.24 * merged["i_hold"] + 0.06 * merged["l_hold"]
    merged["base_buy"] = 0.70 * merged["p_buy"] + 0.24 * merged["i_buy"] + 0.06 * merged["l_buy"]
    merged["v3m_score"] = merged["base_buy"] - merged["base_sell"]
    merged["v3m_abs"] = merged["v3m_score"].abs()
    return merged[["timestamp", "close", "v3m_score", "v3m_abs", "base_sell", "base_hold", "base_buy"]].reset_index(drop=True)


def make_actions(mask_strong_buy, mask_strong_sell, mask_weak_buy, mask_weak_sell, probs, thr):
    accept = probs >= thr
    buy = mask_strong_buy | (mask_weak_buy & accept)
    sell = mask_strong_sell | (mask_weak_sell & accept)
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def evaluate_policy(frame: pd.DataFrame, prob_accept: np.ndarray, thr: float) -> dict:
    actions = make_actions(
        frame["strong_buy"].to_numpy(),
        frame["strong_sell"].to_numpy(),
        frame["weak_buy"].to_numpy(),
        frame["weak_sell"].to_numpy(),
        prob_accept,
        thr,
    )
    return simulate_pnl(actions, frame["close"].to_numpy())


def selection_value(res: dict) -> float:
    if res["n_trades"] < 20:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


print(f"\nCargando datos desde {DATA_START}...")
raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
raw_df = raw_df[raw_df["timestamp"] >= DATA_START].reset_index(drop=True)
feat17 = build_features_17(raw_df)
first_valid = feat17.notna().all(axis=1).idxmax()
df_full = pd.concat([raw_df[["timestamp", "open", "high", "low", "close", "volume", "delta"]], feat17], axis=1)
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
margin_df = load_prod_margin_full()
df_full = df_full.merge(margin_df, on=["timestamp", "close"], how="inner").reset_index(drop=True)

df_full["edge_short"] = compute_signed_edge(df_full, SHORT_FORWARD, SHORT_X)
df_full["edge_long"] = compute_signed_edge(df_full, LONG_FORWARD, LONG_X)
df_full["m3"] = rolling_mean(df_full["v3m_score"].to_numpy(), 3)
df_full["m6"] = rolling_mean(df_full["v3m_score"].to_numpy(), MID_WIN)
df_full["m12"] = rolling_mean(df_full["v3m_score"].to_numpy(), LONG_WIN)
df_full["m24"] = rolling_mean(df_full["v3m_score"].to_numpy(), 24)
df_full["s6"] = rolling_std(df_full["v3m_score"].to_numpy(), MID_WIN)
df_full["s12"] = rolling_std(df_full["v3m_score"].to_numpy(), LONG_WIN)

score = df_full["v3m_score"].to_numpy()
strong_buy = score >= STRONG_BUY
strong_sell = score <= -STRONG_SELL
weak_buy = (~strong_buy) & (score >= WEAK_BUY) & (df_full["m6"].to_numpy() >= MID_THR) & (df_full["m12"].to_numpy() >= LONG_THR)
weak_sell = (~strong_sell) & (score <= -WEAK_SELL) & (df_full["m6"].to_numpy() <= -MID_THR) & (df_full["m12"].to_numpy() <= -LONG_THR)
candidate = weak_buy | weak_sell
direction = np.where(score >= 0, 1.0, -1.0)

edge_short = df_full["edge_short"].to_numpy()
edge_long = df_full["edge_long"].to_numpy()
pos_short = direction * edge_short >= SHORT_POS_MIN
pos_long = direction * edge_long >= LONG_POS_MIN
positive = candidate & (pos_short | pos_long)
hard_neg = candidate & ((direction * edge_short <= -SHORT_POS_MIN) | (direction * edge_long <= -LONG_POS_MIN))

quality = np.maximum(np.maximum(direction * edge_short, 0.0), np.maximum(direction * edge_long, 0.0))
sample_w = np.where(candidate, 1.0 + POS_WEIGHT_SCALE * quality, 0.0).astype(np.float32)
sample_w = np.where(positive, sample_w, 1.0)
sample_w = np.where(hard_neg, sample_w * NEG_HARD_MULT, sample_w)

df_full["strong_buy"] = strong_buy
df_full["strong_sell"] = strong_sell
df_full["weak_buy"] = weak_buy
df_full["weak_sell"] = weak_sell
df_full["candidate"] = candidate
df_full["accept_y"] = positive.astype(np.float32)
df_full["sample_w"] = sample_w

signed_centered_rsi = direction * (df_full["rsi_14"].to_numpy() - 0.5)
signed_bb = direction * df_full["bb_pos"].to_numpy()
signed_price_pos = direction * (df_full["price_pos_288"].to_numpy() - 0.5)
signed_ret1 = direction * df_full["ret_1"].to_numpy()
signed_ret6 = direction * df_full["ret_6"].to_numpy()
signed_ret12 = direction * df_full["ret_12"].to_numpy()
signed_ret24 = direction * df_full["ret_24"].to_numpy()
signed_ret48 = direction * df_full["ret_48"].to_numpy()
signed_delta = direction * df_full["delta_ratio"].to_numpy()

strong_gap = np.where(direction > 0, STRONG_BUY - score, STRONG_SELL - np.abs(score))

feature_map = {
    "margin_abs": np.abs(score),
    "m3_dir": direction * df_full["m3"].to_numpy(),
    "m6_dir": direction * df_full["m6"].to_numpy(),
    "m12_dir": direction * df_full["m12"].to_numpy(),
    "m24_dir": direction * df_full["m24"].to_numpy(),
    "slope_3_12": direction * (df_full["m3"].to_numpy() - df_full["m12"].to_numpy()),
    "slope_6_24": direction * (df_full["m6"].to_numpy() - df_full["m24"].to_numpy()),
    "std_6": df_full["s6"].to_numpy(),
    "std_12": df_full["s12"].to_numpy(),
    "gap_to_strong": strong_gap,
    "bb_pos_dir": signed_bb,
    "price_pos_dir": signed_price_pos,
    "rsi_dir": signed_centered_rsi,
    "ret1_dir": signed_ret1,
    "ret6_dir": signed_ret6,
    "ret12_dir": signed_ret12,
    "ret24_dir": signed_ret24,
    "ret48_dir": signed_ret48,
    "vol12": df_full["vol_12"].to_numpy(),
    "vol48": df_full["vol_48"].to_numpy(),
    "vol_z50": df_full["vol_z50"].to_numpy(),
    "delta_dir": signed_delta,
}
meta_df = pd.DataFrame(feature_map)
meta_df["timestamp"] = df_full["timestamp"]
meta_df["close"] = df_full["close"]
meta_df["candidate"] = df_full["candidate"]
meta_df["strong_buy"] = df_full["strong_buy"]
meta_df["strong_sell"] = df_full["strong_sell"]
meta_df["weak_buy"] = df_full["weak_buy"]
meta_df["weak_sell"] = df_full["weak_sell"]
meta_df["accept_y"] = df_full["accept_y"]
meta_df["sample_w"] = df_full["sample_w"]

meta_df = meta_df[meta_df.notna().all(axis=1)].reset_index(drop=True)
ts = pd.to_datetime(meta_df["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_df = meta_df[(ts <= TRAIN_END) & meta_df["candidate"]].reset_index(drop=True)
val_df = meta_df[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_df = meta_df[ts > VAL_END].reset_index(drop=True)
recent_df = meta_df[ts >= recent_start].reset_index(drop=True)

if LIMIT_TRAIN > 0:
    train_df = train_df.iloc[-LIMIT_TRAIN:].reset_index(drop=True)
if LIMIT_VAL > 0:
    val_df = val_df.iloc[-LIMIT_VAL:].reset_index(drop=True)
if LIMIT_TEST > 0:
    test_df = test_df.iloc[-LIMIT_TEST:].reset_index(drop=True)

FEATURE_COLS = list(feature_map.keys())

print(
    f"Split meta: Train={len(train_df):,} cand Val={len(val_df):,} Test={len(test_df):,} Recent={len(recent_df):,} "
    f"| train_pos={int(train_df['accept_y'].sum()):,}"
)

scaler = SimpleStandardScaler()
Xtr = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
Xva = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
Xte = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
Xre = recent_df[FEATURE_COLS].to_numpy(dtype=np.float32)

Xtr = scaler.fit_transform(Xtr)
Xva = scaler.transform(Xva)
Xte = scaler.transform(Xte)
Xre = scaler.transform(Xre)

ytr = train_df["accept_y"].to_numpy(dtype=np.float32)
yva = val_df["accept_y"].to_numpy(dtype=np.float32)
yte = test_df["accept_y"].to_numpy(dtype=np.float32)
yre = recent_df["accept_y"].to_numpy(dtype=np.float32)

wtr = train_df["sample_w"].to_numpy(dtype=np.float32)
wva = np.where(val_df["candidate"], 1.0, 0.0).astype(np.float32)
wte = np.where(test_df["candidate"], 1.0, 0.0).astype(np.float32)
wre = np.where(recent_df["candidate"], 1.0, 0.0).astype(np.float32)

if RECENCY_LAMBDA > 0 and len(train_df) > 1:
    rec = np.linspace(0.0, 1.0, len(train_df), dtype=np.float32)
    wtr = wtr * (1.0 + RECENCY_LAMBDA * rec)

train_ds = MetaDataset(Xtr, ytr, wtr)
dl_tr = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=0)

model = MetaMLP(len(FEATURE_COLS)).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)


def predict_prob(x_np: np.ndarray) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), 2048):
            xb = torch.tensor(x_np[i:i + 2048], dtype=torch.float32, device=DEVICE)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.array([], dtype=np.float32)


def selection_on_val(prob_val: np.ndarray) -> tuple[float, float, dict]:
    best_thr, best_metric, best_res = None, -1e18, None
    for thr in THRESHOLDS:
        res = evaluate_policy(val_df, prob_val, thr)
        metric = selection_value(res)
        if metric > best_metric:
            best_thr, best_metric, best_res = thr, metric, res
    return best_thr, best_metric, best_res


best_state = None
best_metric = -1e18
best_thr = None

for ep in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    n = 0
    for xb, yb, wb in dl_tr:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        wb = wb.to(DEVICE)
        logits = model(xb)
        loss_raw = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
        loss = (loss_raw * wb).sum() / wb.sum().clamp_min(1e-6)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(xb)
        n += len(xb)

    prob_val = predict_prob(Xva)
    thr, metric, res = selection_on_val(prob_val)
    if metric > best_metric:
        best_metric = metric
        best_thr = thr
        best_state = copy.deepcopy(model.state_dict())

    if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
        print(
            f"  ep{ep:03d} loss={total / max(n,1):.4f} "
            f"val_metric={metric:.4f} thr={thr:.3f} "
            f"trades={res['n_trades']} pnl={res['pnl']:+.2f} wr={res['win_rate']:.1f}%"
        )

if best_state is None:
    raise RuntimeError("No best_state")

model.load_state_dict(best_state)
torch.save(best_state, OUT_DIR / "model_meta.pt")

prob_val = predict_prob(Xva)
prob_test = predict_prob(Xte)
prob_recent = predict_prob(Xre)

val_res = evaluate_policy(val_df, prob_val, best_thr)
test_res = evaluate_policy(test_df, prob_test, best_thr)
recent_res = evaluate_policy(recent_df, prob_recent, best_thr)

strong_only_val = evaluate_policy(val_df, np.zeros(len(val_df), dtype=np.float32), 1.1)
strong_only_test = evaluate_policy(test_df, np.zeros(len(test_df), dtype=np.float32), 1.1)
strong_only_recent = evaluate_policy(recent_df, np.zeros(len(recent_df), dtype=np.float32), 1.1)

weak_raw_val = evaluate_policy(val_df, np.ones(len(val_df), dtype=np.float32), 0.0)
weak_raw_test = evaluate_policy(test_df, np.ones(len(test_df), dtype=np.float32), 0.0)
weak_raw_recent = evaluate_policy(recent_df, np.ones(len(recent_df), dtype=np.float32), 0.0)

print("\n" + "=" * 60)
print(f"EVALUACION FINAL {RUN_NAME}")
print("=" * 60)
print(
    f"{'Modelo':<20} {'Thr':>6} {'VAL PnL':>10} {'VAL N':>6} "
    f"{'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} "
    f"{'REC PnL':>10} {'REC N':>6}"
)
print("-" * 92)
rows = [
    ("strong_only", 1.10, strong_only_val, strong_only_test, strong_only_recent),
    ("weak_raw", 0.00, weak_raw_val, weak_raw_test, weak_raw_recent),
    (RUN_NAME, best_thr, val_res, test_res, recent_res),
]
for name, thr, rv, rt, rr in rows:
    print(
        f"{name:<20} {thr:>6.3f} ${rv['pnl']:>+8.2f} {rv['n_trades']:>6} "
        f"${rt['pnl']:>+8.2f} {rt['n_trades']:>6} {rt['win_rate']:>7.1f}% "
        f"${rr['pnl']:>+8.2f} {rr['n_trades']:>6}"
    )

summary = {
    "version": RUN_NAME,
    "best_thr": float(best_thr),
    "val": val_res,
    "test": test_res,
    "recent": recent_res,
    "strong_only_test": strong_only_test,
    "weak_raw_test": weak_raw_test,
    "config": {
        "strong_buy": STRONG_BUY,
        "strong_sell": STRONG_SELL,
        "weak_buy": WEAK_BUY,
        "weak_sell": WEAK_SELL,
        "mid_thr": MID_THR,
        "long_thr": LONG_THR,
        "mid_win": MID_WIN,
        "long_win": LONG_WIN,
        "short_forward": SHORT_FORWARD,
        "short_x": SHORT_X,
        "long_forward": LONG_FORWARD,
        "long_x": LONG_X,
        "short_pos_min": SHORT_POS_MIN,
        "long_pos_min": LONG_POS_MIN,
        "recency_lambda": RECENCY_LAMBDA,
        "feature_cols": FEATURE_COLS,
    },
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save(
    {
        "state_dict": best_state,
        "feature_cols": FEATURE_COLS,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "best_thr": best_thr,
        "config": summary["config"],
    },
    OUT_DIR / "model_final.pt",
)

print(
    f"\nMejor thr={best_thr:.3f} "
    f"TEST ${test_res['pnl']:+.2f} N={test_res['n_trades']} WR={test_res['win_rate']:.1f}% "
    f"| RECENT ${recent_res['pnl']:+.2f} N={recent_res['n_trades']}"
)
