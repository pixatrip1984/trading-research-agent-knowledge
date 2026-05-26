"""
Low-timeframe branch for SOLUSDT.

This is intentionally separate from v4f/v4g:
  - no dependency on shared/utils/expert_augmenter.py
  - outputs under /home/dell/space/imitation_results_ltf
  - Binance 1m CSV input by default

Default first probe:
  1m bars, 2h triple-barrier horizon (N_FORWARD=120), radius=4 minutes,
  time-scaled v3p features, Bayesian gate, and frozen-backbone RL.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


# ============================================================
# 0. CONFIG
# ============================================================

CSV_PATH = Path(
    os.getenv(
        "CSV_PATH",
        "/home/dell/space/quantum/assets/SOLUSDT/data/lowtf/SOLUSDT_1m_20240701_20260420_binance.csv",
    )
)
RUN_NAME = os.getenv("RUN_NAME", "ltf_1m_n120_r4_scaled")
OUT_DIR = Path(os.getenv("OUT_DIR", f"/home/dell/space/imitation_results_ltf/{RUN_NAME}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BAR_MIN = int(os.getenv("BAR_MIN", "1"))
FEATURE_MODE = os.getenv("FEATURE_MODE", "scaled").strip().lower()

DATA_START = os.getenv("DATA_START", "2024-07-01")
TRAIN_END = os.getenv("TRAIN_END", "2025-04-30")
VAL_END = os.getenv("VAL_END", "2025-10-31")
RECENT_START = os.getenv("RECENT_START", "2026-03-01")

N_FORWARD = int(os.getenv("N_FORWARD", "120"))
X_THRESHOLD = float(os.getenv("X_THRESHOLD", "0.0090"))
AUG_RADIUS = int(os.getenv("AUG_RADIUS", "4"))
AUG_MIN_PNL = float(os.getenv("AUG_MIN_PNL", "0.20"))
LEVER_AUG = env_bool("LEVER_AUG", True)
LEVER_BAY = env_bool("LEVER_BAY", True)
LEVER_RL = env_bool("LEVER_RL", True)

HIDDEN_1 = int(os.getenv("HIDDEN_1", "256"))
HIDDEN_2 = int(os.getenv("HIDDEN_2", "128"))
DROPOUT = float(os.getenv("DROPOUT", "0.25"))

IL_LR_MAX = float(os.getenv("IL_LR_MAX", "3e-4"))
IL_LR_MIN = float(os.getenv("IL_LR_MIN", "5e-5"))
IL_EPOCHS = int(os.getenv("IL_EPOCHS", "30"))
IL_BS = int(os.getenv("IL_BS", "512"))
LABEL_SMOOTH = float(os.getenv("LABEL_SMOOTH", "0.1"))

RL_LR_MAX = float(os.getenv("RL_LR_MAX", "2e-4"))
RL_LR_MIN = float(os.getenv("RL_LR_MIN", "1e-5"))
RL_EPOCHS = int(os.getenv("RL_EPOCHS", "40"))
KL_START = float(os.getenv("KL_START", "0.001"))
KL_END = float(os.getenv("KL_END", "0.01"))
WARMUP_EPOCHS = int(os.getenv("WARMUP_EPOCHS", "5"))
CKPT_EVERY = int(os.getenv("CKPT_EVERY", "10"))
BASELINE_ALPHA = float(os.getenv("BASELINE_ALPHA", "0.05"))
ENTROPY_BETA = float(os.getenv("ENTROPY_BETA", "0.015"))
RL_EPISODE_LEN = int(os.getenv("RL_EPISODE_LEN", "2048"))
GAMMA = float(os.getenv("GAMMA", "0.99"))
GRAD_CLIP = float(os.getenv("GRAD_CLIP", "0.5"))
REWARD_SCALE = float(os.getenv("REWARD_SCALE", "50.0"))

FEE_TAKER = float(os.getenv("FEE_TAKER", "0.00055"))
INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", "400.0"))
POSITION_SIZE = float(os.getenv("POSITION_SIZE", "120.0"))
MIN_TRADES_PF = int(os.getenv("MIN_TRADES_PF", "20"))

CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.60, 0.905, 0.005).tolist()]
)

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}

SEED = int(os.getenv("SEED", "42"))
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Run: {RUN_NAME}")
print(f"Device: {DEVICE}")
print(f"CSV: {CSV_PATH}")
print(f"LowTF config: bar={BAR_MIN}m feature_mode={FEATURE_MODE} N_FORWARD={N_FORWARD} radius={AUG_RADIUS}")
print(f"Levers: aug={LEVER_AUG} bay={LEVER_BAY} rl={LEVER_RL}")
print(f"Output: {OUT_DIR}")


# ============================================================
# 1. EXPERT + AUGMENTATION (LOCAL, ISOLATED)
# ============================================================


def compute_expert_labels(close: np.ndarray, high: np.ndarray, low: np.ndarray, n_forward: int, x_threshold: float) -> np.ndarray:
    n = len(close)
    action = np.full(n, "HOLD", dtype=object)
    for t in range(n - n_forward):
        c = close[t]
        upper = c * (1 + x_threshold)
        lower = c * (1 - x_threshold)
        fh = high[t + 1 : t + 1 + n_forward]
        fl = low[t + 1 : t + 1 + n_forward]
        fu = np.where(fh >= upper)[0]
        fd = np.where(fl <= lower)[0]
        first_u = fu[0] if len(fu) > 0 else n_forward + 1
        first_d = fd[0] if len(fd) > 0 else n_forward + 1
        if first_u < first_d:
            action[t] = "BUY"
        elif first_d < first_u:
            action[t] = "SELL"
    return action


def augment_expert_strict_local(
    df: pd.DataFrame,
    action_orig: np.ndarray,
    n_forward: int,
    x_threshold: float,
    fee_taker: float,
    position_size: float,
    radius: int,
    min_pnl_usd: float,
) -> tuple[np.ndarray, dict]:
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)
    fee_per_trade = 2.0 * fee_taker * position_size

    expert_ts = np.where(action_orig != "HOLD")[0]
    buy_set = set(int(t) for t in expert_ts if action_orig[t] == "BUY")
    sell_set = set(int(t) for t in expert_ts if action_orig[t] == "SELL")
    augmented = action_orig.copy()

    n_added_buy = 0
    n_added_sell = 0
    n_conflict = 0

    for t_alt in np.where(action_orig == "HOLD")[0]:
        if t_alt + n_forward >= n:
            continue
        t_lo = max(0, t_alt - radius)
        t_hi = min(n - 1, t_alt + radius)
        buy_neighbors = [t for t in range(t_lo, t_hi + 1) if t in buy_set]
        sell_neighbors = [t for t in range(t_lo, t_hi + 1) if t in sell_set]
        has_buy = len(buy_neighbors) > 0
        has_sell = len(sell_neighbors) > 0
        if has_buy and has_sell:
            n_conflict += 1
            continue
        if not has_buy and not has_sell:
            continue

        if has_buy:
            t_exp = min(buy_neighbors, key=lambda t: abs(t - t_alt))
            target = close[t_exp] * (1 + x_threshold)
            if not np.any(high[t_alt + 1 : t_alt + n_forward + 1] >= target):
                continue
            pnl = (target - close[t_alt]) / close[t_alt] * position_size - fee_per_trade
            side = "BUY"
        else:
            t_exp = min(sell_neighbors, key=lambda t: abs(t - t_alt))
            target = close[t_exp] * (1 - x_threshold)
            if not np.any(low[t_alt + 1 : t_alt + n_forward + 1] <= target):
                continue
            pnl = (close[t_alt] - target) / close[t_alt] * position_size - fee_per_trade
            side = "SELL"

        if pnl < min_pnl_usd:
            continue
        augmented[t_alt] = side
        if side == "BUY":
            n_added_buy += 1
        else:
            n_added_sell += 1

    n_orig = int(len(expert_ts))
    n_added = int(n_added_buy + n_added_sell)
    stats = {
        "n_orig": n_orig,
        "n_added": n_added,
        "n_added_buy": int(n_added_buy),
        "n_added_sell": int(n_added_sell),
        "n_conflict": int(n_conflict),
        "enrichment_pct": float(100 * n_added / max(1, n_orig)),
    }
    return augmented, stats


# ============================================================
# 2. FEATURES
# ============================================================


def bars(minutes: int) -> int:
    return max(1, int(round(minutes / BAR_MIN)))


def lag_ret(log_c: np.ndarray, window: int) -> pd.Series:
    return pd.Series(np.concatenate([[np.nan] * window, log_c[window:] - log_c[:-window]]))


def rolling_z(s: pd.Series, window: int) -> pd.Series:
    mu = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std()
    return (s - mu) / sd.replace(0, np.nan)


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    ts_dt = pd.to_datetime(df["timestamp"], utc=True)
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    log_c = np.log(df["close"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))

    feat: dict[str, pd.Series] = {}

    if FEATURE_MODE == "native":
        ret_minutes = [1, 6, 12, 24, 48, 288]
        vol_minutes = [12, 48]
        rsi_minutes = 14
        bb_minutes = 20
        vol_z_minutes = 50
        pos_minutes = 288
    elif FEATURE_MODE == "hybrid":
        ret_minutes = [1, 3, 5, 15, 30, 60, 120, 240, 1440]
        vol_minutes = [15, 60, 240]
        rsi_minutes = 70
        bb_minutes = 100
        vol_z_minutes = 250
        pos_minutes = 1440
    else:
        ret_minutes = [5, 30, 60, 120, 240, 1440]
        vol_minutes = [60, 240]
        rsi_minutes = 70
        bb_minutes = 100
        vol_z_minutes = 250
        pos_minutes = 1440

    for minutes in ret_minutes:
        feat[f"ret_{minutes}m"] = lag_ret(log_c, bars(minutes))
    for minutes in vol_minutes:
        feat[f"vol_{minutes}m"] = ret_1s.rolling(bars(minutes), min_periods=bars(minutes)).std()

    rsi_w = bars(rsi_minutes)
    dp = s_c.diff()
    g = dp.where(dp > 0, 0.0)
    lo = (-dp).where(dp < 0, 0.0)
    ag = g.ewm(alpha=1 / rsi_w, adjust=False, min_periods=rsi_w).mean()
    al = lo.ewm(alpha=1 / rsi_w, adjust=False, min_periods=rsi_w).mean()
    feat[f"rsi_{rsi_minutes}m"] = (100 - 100 / (1 + ag / al.replace(0, np.nan))) / 100.0

    bb_w = bars(bb_minutes)
    sma = s_c.rolling(bb_w, min_periods=bb_w).mean()
    std = s_c.rolling(bb_w, min_periods=bb_w).std()
    feat[f"bb_pos_{bb_minutes}m"] = (s_c - sma) / (2 * std.replace(0, np.nan))
    feat[f"vol_z{vol_z_minutes}m"] = rolling_z(s_vol, bars(vol_z_minutes))

    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(len(df)))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

    pos_w = bars(pos_minutes)
    rm = s_h.rolling(pos_w, min_periods=pos_w).max()
    rmi = s_l.rolling(pos_w, min_periods=pos_w).min()
    feat[f"price_pos_{pos_minutes}m"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)

    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))

    feats_df = pd.DataFrame(feat)
    return feats_df, list(feat.keys())


# ============================================================
# 3. MODEL
# ============================================================


class BayesianFeatureGate(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        return x * torch.sigmoid(self.log_alpha)

    def weights(self):
        return torch.sigmoid(self.log_alpha).detach().cpu().numpy()


class PolicyMLP(nn.Module):
    def __init__(self, i: int, h1: int, h2: int, d: float, bay: bool):
        super().__init__()
        self.gate = BayesianFeatureGate(i) if bay else None
        self.backbone = nn.Sequential(
            nn.Linear(i, h1),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(d / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        if self.gate is not None:
            x = self.gate(x)
        return self.policy_head(self.backbone(x))


def build_model(input_dim: int) -> PolicyMLP:
    return PolicyMLP(input_dim, HIDDEN_1, HIDDEN_2, DROPOUT, LEVER_BAY).to(DEVICE)


# ============================================================
# 4. BACKTEST UTILS
# ============================================================


def smooth_ce_loss(logits, targets, eps):
    log_prob = F.log_softmax(logits, dim=1)
    nll = F.nll_loss(log_prob, targets)
    smooth = -log_prob.mean()
    return (1 - eps) * nll + eps * smooth


def make_split(dfs: pd.DataFrame, feature_cols: list[str], scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    x = dfs[feature_cols].values.astype(np.float64)
    x[np.isinf(x)] = np.nan
    if meds is None:
        meds = np.nanmedian(x, axis=0)
    nans = np.where(np.isnan(x))
    x[nans] = np.take(meds, nans[1])
    if lo_c is None:
        lo_c = np.percentile(x, 0.5, axis=0)
    if hi_c is None:
        hi_c = np.percentile(x, 99.5, axis=0)
    np.clip(x, lo_c, hi_c, out=x)
    if scaler is None:
        scaler = StandardScaler()
    x = (scaler.fit_transform(x) if fit else scaler.transform(x)).astype(np.float32)
    y = dfs["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    return x, y, scaler, meds, lo_c, hi_c


def get_probs(model: nn.Module, x: np.ndarray, bs=4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.softmax(model(torch.tensor(x[i : i + bs], device=DEVICE)), dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 3), dtype=np.float32)


def simulate_pnl(acts: np.ndarray, prices: np.ndarray) -> dict:
    if len(prices) == 0:
        return {"pnl": 0.0, "n_trades": 0, "win_rate": 0.0, "max_dd": 0.0, "curve": np.array([]), "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0}
    eq = INITIAL_CAPITAL
    pos = 0
    ep_p = 0.0
    nt = nw = 0
    wins = []
    losses = []
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    for t, (a, price) in enumerate(zip(acts, prices)):
        des = 1 if a == "BUY" else (-1 if a == "SELL" else 0)
        if des != pos:
            if pos != 0:
                net = pos * (price - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                nt += 1
                (wins if net > 0 else losses).append(net if net > 0 else -net)
                if net > 0:
                    nw += 1
            if des != 0:
                ep_p = price
            pos = des
        curve[t] = eq
    if pos != 0:
        net = pos * (prices[-1] - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net
        nt += 1
        (wins if net > 0 else losses).append(net if net > 0 else -net)
        if net > 0:
            nw += 1
        curve[-1] = eq
    peak = np.maximum.accumulate(curve)
    aw = float(np.mean(wins)) if wins else 0.0
    al = float(np.mean(losses)) if losses else 0.0
    pf = aw * len(wins) / (al * len(losses)) if losses and al > 0 else 0.0
    return {
        "pnl": float(eq - INITIAL_CAPITAL),
        "n_trades": int(nt),
        "win_rate": float(nw / nt * 100 if nt > 0 else 0.0),
        "max_dd": float(((curve - peak) / (peak + 1e-9)).min() * 100),
        "curve": curve,
        "avg_win": aw,
        "avg_loss": -al,
        "profit_factor": float(pf),
    }


def sweep_thresholds(probs: np.ndarray, prices: np.ndarray) -> dict:
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        acts = np.array([INV_MAP[p] for p in preds])
        res[thr] = simulate_pnl(acts, prices)
    return res


def select_threshold(results: dict, criterion="pf") -> tuple[float, float]:
    best_thr = None
    best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0:
            continue
        if criterion == "pf":
            val = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr":
            val = r["win_rate"] if (r["n_trades"] >= MIN_TRADES_PF and r["pnl"] > 0) else -1e9
        else:
            val = r["pnl"]
        if val > best_val:
            best_val = val
            best_thr = thr
    return float(best_thr), float(best_val)


def metrics_no_curve(r: dict) -> dict:
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in r.items() if k != "curve"}


def eval_recent(probs_test: np.ndarray, test_frame: pd.DataFrame, thr: float) -> dict:
    mask = pd.to_datetime(test_frame["timestamp"], utc=True) >= pd.Timestamp(RECENT_START, tz="UTC")
    prices = test_frame.loc[mask, "close"].values.astype(np.float64)
    probs = probs_test[mask.values]
    preds = probs.argmax(1) if len(probs) else np.array([], dtype=np.int64)
    if thr > 0 and len(probs):
        preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
    acts = np.array([INV_MAP[p] for p in preds])
    return simulate_pnl(acts, prices)


# ============================================================
# 5. DATA PIPELINE
# ============================================================

print("\nLoading data...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= pd.Timestamp(DATA_START, tz="UTC")].reset_index(drop=True)
print(f"  rows={len(df):,} range={df['timestamp'].min()} -> {df['timestamp'].max()}")

close = df["close"].to_numpy()
high = df["high"].to_numpy()
low = df["low"].to_numpy()

print(f"\nExpert labels: N_FORWARD={N_FORWARD}, X={X_THRESHOLD*100:.2f}%")
action_orig = compute_expert_labels(close, high, low, N_FORWARD, X_THRESHOLD)
print(f"  original active={np.sum(action_orig!='HOLD'):,} BUY={np.sum(action_orig=='BUY'):,} SELL={np.sum(action_orig=='SELL'):,}")

aug_stats = {"n_orig": int(np.sum(action_orig != "HOLD")), "n_added": 0, "n_conflict": 0, "enrichment_pct": 0.0}
if LEVER_AUG:
    action, aug_stats = augment_expert_strict_local(df, action_orig, N_FORWARD, X_THRESHOLD, FEE_TAKER, POSITION_SIZE, AUG_RADIUS, AUG_MIN_PNL)
    print(
        f"  augmented added={aug_stats['n_added']:,} "
        f"BUY={aug_stats['n_added_buy']:,} SELL={aug_stats['n_added_sell']:,} "
        f"conflicts={aug_stats['n_conflict']:,} enrich={aug_stats['enrichment_pct']:.1f}%"
    )
else:
    action = action_orig.copy()
    print("  no augmentation")

df["action_expert"] = action
df["action_original"] = action_orig

print("\nBuilding features...")
feats_df, feature_cols = make_features(df)
df_full = pd.concat([df[["timestamp", "close", "action_expert", "action_original"]], feats_df], axis=1)
first_valid = feats_df.notna().all(axis=1).idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  valid_rows={len(df_full):,} features={len(feature_cols)} first_valid={first_valid}")

ts = pd.to_datetime(df_full["timestamp"], utc=True)
train_df = df_full[ts <= pd.Timestamp(TRAIN_END, tz="UTC")].reset_index(drop=True)
val_df = df_full[(ts > pd.Timestamp(TRAIN_END, tz="UTC")) & (ts <= pd.Timestamp(VAL_END, tz="UTC"))].reset_index(drop=True)
test_df = df_full[ts > pd.Timestamp(VAL_END, tz="UTC")].reset_index(drop=True)
print(f"Split: train={len(train_df):,} val={len(val_df):,} test={len(test_df):,}")

Xtr, ytr, scaler, med, clip_lo, clip_hi = make_split(train_df, feature_cols, fit=True)
Xva, yva, _, _, _, _ = make_split(val_df, feature_cols, scaler, meds=med, lo_c=clip_lo, hi_c=clip_hi)
Xte, yte, _, _, _, _ = make_split(test_df, feature_cols, scaler, meds=med, lo_c=clip_lo, hi_c=clip_hi)
counts = np.bincount(ytr, minlength=3)
print(f"Train labels: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}")


# ============================================================
# 6. IL
# ============================================================

model = build_model(len(feature_cols))
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: input={len(feature_cols)} h={HIDDEN_1}->{HIDDEN_2} bay={LEVER_BAY} params={n_params:,}")
print(f"\n{'='*60}\nIL: epochs={IL_EPOCHS} bs={IL_BS} label_smooth={LABEL_SMOOTH}\n{'='*60}")

dl_tr = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=IL_BS, shuffle=True, num_workers=0)
dl_val = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)), batch_size=IL_BS, shuffle=False, num_workers=0)
optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, IL_EPOCHS, eta_min=IL_LR_MIN)

best_il_f1 = 0.0
best_il_state = None
il_hist = {"loss": [], "val_f1": [], "gate_mean": [], "gate_std": []}

for ep in range(1, IL_EPOCHS + 1):
    model.train()
    total_loss = 0.0
    n_samp = 0
    for xb, yb in dl_tr:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        loss = smooth_ce_loss(model(xb), yb, LABEL_SMOOTH)
        optim.zero_grad()
        loss.backward()
        optim.step()
        total_loss += loss.item() * len(xb)
        n_samp += len(xb)
    sched.step()

    model.eval()
    ap = []
    ay = []
    with torch.no_grad():
        for xb, yb in dl_val:
            ap.append(model(xb.to(DEVICE)).argmax(1).cpu())
            ay.append(yb)
    preds = torch.cat(ap).numpy()
    true = torch.cat(ay).numpy()
    vf1 = f1_score(true, preds, average="macro", zero_division=0)
    il_hist["loss"].append(float(total_loss / n_samp))
    il_hist["val_f1"].append(float(vf1))
    if model.gate is not None:
        gw = model.gate.weights()
        il_hist["gate_mean"].append(float(gw.mean()))
        il_hist["gate_std"].append(float(gw.std()))
    else:
        gw = None
        il_hist["gate_mean"].append(None)
        il_hist["gate_std"].append(None)
    if vf1 > best_il_f1:
        best_il_f1 = float(vf1)
        best_il_state = copy.deepcopy(model.state_dict())
    if ep == 1 or ep % 5 == 0 or ep == IL_EPOCHS:
        if gw is not None:
            print(f"  ep{ep:3d} loss={total_loss/n_samp:.4f} val_f1={vf1:.4f} gate=[{gw.min():.3f},{gw.max():.3f}]")
        else:
            print(f"  ep{ep:3d} loss={total_loss/n_samp:.4f} val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR / "model_il.pt")
print(f"\nBest IL val_f1={best_il_f1:.4f}")
with torch.no_grad():
    ap = []
    ay = []
    for xb, yb in dl_val:
        ap.append(model(xb.to(DEVICE)).argmax(1).cpu())
        ay.append(yb)
print(classification_report(torch.cat(ay).numpy(), torch.cat(ap).numpy(), target_names=["SELL", "HOLD", "BUY"], zero_division=0))

model_ref = build_model(len(feature_cols))
model_ref.load_state_dict(best_il_state)
model_ref.eval()
for p in model_ref.parameters():
    p.requires_grad = False


# ============================================================
# 7. RL
# ============================================================

prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values.astype(np.float64)
prices_test = test_df["close"].values.astype(np.float64)

rl_hist = {"return": [], "entropy": [], "hold_pct": [], "kl": [], "val_ckpts": []}
best_ckpt_state = copy.deepcopy(best_il_state)
best_ckpt_epoch = 0
best_val_pf = None

if LEVER_RL:
    for p in model.backbone.parameters():
        p.requires_grad = False
    if model.gate is not None:
        for p in model.gate.parameters():
            p.requires_grad = False
    rl_params = [p for p in model.parameters() if p.requires_grad]
    print(f"\n{'='*60}\nRL: epochs={RL_EPOCHS} trainable={sum(p.numel() for p in rl_params):,}\n{'='*60}")

    X_train_t = torch.tensor(Xtr, dtype=torch.float32)
    n_train = len(X_train_t)
    fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
    for t in range(n_train - N_FORWARD):
        fwd_ret_tr[t] = (prices_trn[t + N_FORWARD] - prices_trn[t]) / (prices_trn[t] + 1e-9)
    ep_starts = list(range(0, n_train - RL_EPISODE_LEN - N_FORWARD, RL_EPISODE_LEN))
    rl_optim = torch.optim.Adam(rl_params, lr=RL_LR_MAX)

    def get_lr(ep: int) -> float:
        if ep <= WARMUP_EPOCHS:
            return 1e-5 + (RL_LR_MAX - 1e-5) * ep / WARMUP_EPOCHS
        denom = max(1, RL_EPOCHS - WARMUP_EPOCHS)
        t = (ep - WARMUP_EPOCHS) / denom
        return RL_LR_MIN + 0.5 * (RL_LR_MAX - RL_LR_MIN) * (1 + math.cos(math.pi * t))

    def get_kl(ep: int) -> float:
        return KL_START + (KL_END - KL_START) * min(1.0, (ep - 1) / max(1, RL_EPOCHS * 0.6))

    baseline = 0.0
    best_val_pf = -1e9

    for ep in range(1, RL_EPOCHS + 1):
        for pg in rl_optim.param_groups:
            pg["lr"] = get_lr(ep)
        kl_ep = get_kl(ep)
        model.train()
        ep_ret = []
        ep_ent = []
        ep_h = []
        ep_kl = []
        starts = ep_starts.copy()
        np.random.shuffle(starts)

        for ep_s in starts:
            xb = X_train_t[ep_s : ep_s + RL_EPISODE_LEN].to(DEVICE)
            fwd_rets = fwd_ret_tr[ep_s : ep_s + RL_EPISODE_LEN]
            logits = model(xb)
            dist = torch.distributions.Categorical(logits=logits)
            actions_t = dist.sample()
            log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy()
            with torch.no_grad():
                il_probs = F.softmax(model_ref(xb), dim=1)
            kl = F.kl_div(F.log_softmax(logits, dim=1), il_probs, reduction="batchmean")

            acts_np = actions_t.detach().cpu().numpy()
            rewards = np.zeros(RL_EPISODE_LEN, dtype=np.float32)
            position = 0
            for t in range(RL_EPISODE_LEN):
                desired = 1 if acts_np[t] == 2 else (-1 if acts_np[t] == 0 else 0)
                if desired != position:
                    position = desired
                rewards[t] = position * fwd_rets[t] * REWARD_SCALE
            ep_h.append(float((acts_np == LABEL_MAP["HOLD"]).sum() / RL_EPISODE_LEN))

            G = np.zeros(RL_EPISODE_LEN, dtype=np.float32)
            running = 0.0
            for t in reversed(range(RL_EPISODE_LEN)):
                running = rewards[t] + GAMMA * running
                G[t] = running
            baseline = (1 - BASELINE_ALPHA) * baseline + BASELINE_ALPHA * float(G.mean())
            G_t = torch.tensor(G, dtype=torch.float32, device=DEVICE)
            adv = G_t - baseline
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            loss = -(log_probs * adv).mean() - ENTROPY_BETA * entropy.mean() + kl_ep * kl
            rl_optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(rl_params, GRAD_CLIP)
            rl_optim.step()

            ep_ret.append(float(G.mean()))
            ep_ent.append(float(entropy.mean().item()))
            ep_kl.append(float(kl.item()))

        mr = float(np.mean(ep_ret)) if ep_ret else 0.0
        me = float(np.mean(ep_ent)) if ep_ent else 0.0
        mh = float(np.mean(ep_h)) if ep_h else 0.0
        mk = float(np.mean(ep_kl)) if ep_kl else 0.0
        rl_hist["return"].append(mr)
        rl_hist["entropy"].append(me)
        rl_hist["hold_pct"].append(mh)
        rl_hist["kl"].append(mk)

        if ep % CKPT_EVERY == 0 or ep == RL_EPOCHS:
            pv = get_probs(model, Xva)
            rv = sweep_thresholds(pv, prices_val)
            vthr, vpf = select_threshold(rv, "pf")
            vr = rv[vthr]
            rl_hist["val_ckpts"].append((int(ep), float(vpf), float(vthr), float(vr["pnl"])))
            if vpf > best_val_pf:
                best_val_pf = float(vpf)
                best_ckpt_epoch = int(ep)
                best_ckpt_state = copy.deepcopy(model.state_dict())
                torch.save(best_ckpt_state, OUT_DIR / "model_rl_best.pt")
            print(f"  ep{ep:3d} ret={mr:+.4f} ent={me:.3f} hold={mh*100:.1f}% KL={mk:.5f} || VAL thr={vthr:.3f} PF={vpf:.2f} PnL=${vr['pnl']:+.2f} WR={vr['win_rate']:.1f}%")
        else:
            print(f"  ep{ep:3d} ret={mr:+.4f} ent={me:.3f} hold={mh*100:.1f}% KL={mk:.5f}")

    torch.save(model.state_dict(), OUT_DIR / "model_rl_last.pt")
else:
    torch.save(best_ckpt_state, OUT_DIR / "model_rl_best.pt")
    torch.save(best_ckpt_state, OUT_DIR / "model_rl_last.pt")


# ============================================================
# 8. EVALUATION + SAVE
# ============================================================

final_model = build_model(len(feature_cols))
final_model.load_state_dict(best_ckpt_state)
final_model.eval()
probs_va = get_probs(final_model, Xva)
probs_te = get_probs(final_model, Xte)
res_va = sweep_thresholds(probs_va, prices_val)
res_te = sweep_thresholds(probs_te, prices_test)
thr_pf, pf_score = select_threshold(res_va, "pf")
val_metrics = res_va[thr_pf]
test_metrics = res_te[thr_pf]
recent_metrics = eval_recent(probs_te, test_df, thr_pf)

exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
exp_orig_test = simulate_pnl(test_df["action_original"].values, prices_test)

print(f"\n{'='*60}\nFINAL {RUN_NAME}\n{'='*60}")
print(f"VAL : thr={thr_pf:.3f} n={val_metrics['n_trades']} WR={val_metrics['win_rate']:.1f}% PnL=${val_metrics['pnl']:+.2f} PF={val_metrics['profit_factor']:.2f}")
print(f"TEST: thr={thr_pf:.3f} n={test_metrics['n_trades']} WR={test_metrics['win_rate']:.1f}% PnL=${test_metrics['pnl']:+.2f} PF={test_metrics['profit_factor']:.2f}")
print(f"RECENT: n={recent_metrics['n_trades']} WR={recent_metrics['win_rate']:.1f}% PnL=${recent_metrics['pnl']:+.2f}")

gate_weights = {}
gate_range = None
if final_model.gate is not None:
    gw = final_model.gate.weights()
    gate_weights = {feature_cols[i]: float(gw[i]) for i in range(len(feature_cols))}
    gate_range = [float(gw.min()), float(gw.max())]

threshold_rows = []
for thr in CONF_THRESHOLDS:
    vr = res_va[thr]
    tr = res_te[thr]
    threshold_rows.append({
        "thr": thr,
        "val_n": vr["n_trades"],
        "val_wr": vr["win_rate"],
        "val_pf": vr["profit_factor"],
        "val_pnl": vr["pnl"],
        "test_n": tr["n_trades"],
        "test_wr": tr["win_rate"],
        "test_pf": tr["profit_factor"],
        "test_pnl": tr["pnl"],
    })
pd.DataFrame(threshold_rows).to_csv(OUT_DIR / "threshold_sweep_final.csv", index=False)

fig, axes = plt.subplots(2, 3, figsize=(18, 8))
axes[0, 0].plot(il_hist["val_f1"], color="royalblue")
axes[0, 0].set_title("IL val_f1")
axes[0, 0].grid(alpha=0.3)
axes[0, 1].plot(rl_hist["return"], color="darkorange")
axes[0, 1].set_title("RL return")
axes[0, 1].grid(alpha=0.3)
if rl_hist["val_ckpts"]:
    axes[0, 2].plot([x[0] for x in rl_hist["val_ckpts"]], [x[3] for x in rl_hist["val_ckpts"]], marker="s")
    axes[0, 2].axvline(best_ckpt_epoch, color="red", ls="--")
axes[0, 2].set_title("VAL PnL checkpoints")
axes[0, 2].grid(alpha=0.3)
axes[1, 0].plot(test_df["timestamp"], test_metrics["curve"], label="model")
axes[1, 0].plot(test_df["timestamp"], exp_test["curve"], alpha=0.5, label="expert")
axes[1, 0].axhline(INITIAL_CAPITAL, color="black", ls="--", alpha=0.3)
axes[1, 0].legend(fontsize=8)
axes[1, 0].set_title("TEST equity")
thrs = [t for t in CONF_THRESHOLDS if t > 0]
axes[1, 1].plot(thrs, [res_va[t]["win_rate"] for t in thrs], label="VAL")
axes[1, 1].plot(thrs, [res_te[t]["win_rate"] for t in thrs], label="TEST")
axes[1, 1].set_title("WR vs thr")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)
if gate_weights:
    sorted_gate = sorted(gate_weights.items(), key=lambda kv: kv[1])
    axes[1, 2].barh([k for k, _ in sorted_gate], [v for _, v in sorted_gate])
    axes[1, 2].axvline(0.5, color="gray", ls="--")
    axes[1, 2].set_title("Gate weights")
else:
    axes[1, 2].plot(thrs, [res_te[t]["pnl"] for t in thrs])
    axes[1, 2].set_title("TEST PnL vs thr")
plt.suptitle(f"{RUN_NAME} | TEST WR={test_metrics['win_rate']:.1f}% PnL=${test_metrics['pnl']:+.2f} n={test_metrics['n_trades']}")
plt.tight_layout()
plt.savefig(OUT_DIR / "curves.png", dpi=110)

summary = {
    "version": RUN_NAME,
    "branch": "lowtf_1m",
    "bar_min": BAR_MIN,
    "feature_mode": FEATURE_MODE,
    "lever_aug": bool(LEVER_AUG),
    "lever_bay": bool(LEVER_BAY),
    "lever_rl": bool(LEVER_RL),
    "n_forward": int(N_FORWARD),
    "x_threshold": float(X_THRESHOLD),
    "aug_radius": int(AUG_RADIUS),
    "aug_min_pnl": float(AUG_MIN_PNL),
    "aug_stats": aug_stats,
    "il_best_val_f1": float(best_il_f1),
    "rl_best_ckpt_epoch": int(best_ckpt_epoch),
    "best_thr_pf_val": float(thr_pf),
    "val": metrics_no_curve(val_metrics),
    "test": metrics_no_curve(test_metrics),
    "recent": metrics_no_curve(recent_metrics),
    "expert_test_pnl": float(exp_test["pnl"]),
    "expert_original_test_pnl": float(exp_orig_test["pnl"]),
    "gate_range": gate_range,
    "gate_weights": gate_weights,
    "feature_cols": feature_cols,
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save(
    {
        "state_dict": best_ckpt_state,
        "feature_cols": feature_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "clip_lo": clip_lo.tolist(),
        "clip_hi": clip_hi.tolist(),
        "medians": med.tolist(),
        "label_map": LABEL_MAP,
        "version": RUN_NAME,
        "config": summary,
        "il_hist": il_hist,
        "rl_hist": rl_hist,
    },
    OUT_DIR / "model_final.pt",
)

if gate_weights:
    sorted_desc = sorted(gate_weights.items(), key=lambda kv: kv[1], reverse=True)
    print("\nTop gate:")
    for name, value in sorted_desc[:8]:
        print(f"  {name:<20} {value:.4f}")
    print("Bottom gate:")
    for name, value in sorted_desc[-5:]:
        print(f"  {name:<20} {value:.4f}")

print(f"\nSaved -> {OUT_DIR}")
