"""
Iteracion 4f: v3p + strict expert augmentation + optional Bayesian feature gate.

One parametrized script for the four clean ablations:

  LEVER_AUG=1 LEVER_BAY=0 LEVER_RL=1 RUN_NAME=v4f_base_aug python3 iteracion4f_bayes_aug_train.py
  LEVER_AUG=0 LEVER_BAY=1 LEVER_RL=1 RUN_NAME=v4f_bay      python3 iteracion4f_bayes_aug_train.py
  LEVER_AUG=1 LEVER_BAY=1 LEVER_RL=1 RUN_NAME=v4f_full     python3 iteracion4f_bayes_aug_train.py
  LEVER_AUG=1 LEVER_BAY=1 LEVER_RL=0 RUN_NAME=v4f_full_il_only python3 iteracion4f_bayes_aug_train.py

The base recipe is iteracion3p_train.py:
  - 17 scalar features
  - PolicyMLP_2L 256->128
  - IL with label smoothing
  - optional RL with frozen backbone and KL to the IL model
  - threshold selected on VAL by profit factor, with min trades
"""

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 0. CONFIG
# ============================================================

REPO_DIR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_DIR))

from shared.utils.expert_augmenter import augment_expert_strict, compute_expert_labels


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


ASSET_DIR = REPO_DIR / "assets" / "SOLUSDT"
CSV_PATH = Path(os.getenv("CSV_PATH", str(ASSET_DIR / "data" / "SOLUSDT_5min_full.csv")))

LEVER_AUG = env_bool("LEVER_AUG", True)
LEVER_BAY = env_bool("LEVER_BAY", True)
LEVER_RL = env_bool("LEVER_RL", True)
RUN_NAME = os.getenv(
    "RUN_NAME",
    f"v4f_aug{int(LEVER_AUG)}_bay{int(LEVER_BAY)}_rl{int(LEVER_RL)}",
)
OUT_DIR = Path(os.getenv("OUT_DIR", f"/home/dell/space/imitation_results/{RUN_NAME}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

V3I_PATH = Path(os.getenv("V3I_PATH", str(ASSET_DIR / "checkpoints" / "archive" / "v3i" / "model_final.pt")))
V3L_PATH = Path(os.getenv("V3L_PATH", str(ASSET_DIR / "checkpoints" / "archive" / "v3l" / "model_final.pt")))

N_FORWARD = int(os.getenv("N_FORWARD", "24"))
X_THRESHOLD = float(os.getenv("X_THRESHOLD", "0.0090"))
DATA_START = os.getenv("DATA_START", "2022-01-01")
TRAIN_END = os.getenv("TRAIN_END", "2025-04-30")
VAL_END = os.getenv("VAL_END", "2025-10-31")
RECENT_START = os.getenv("RECENT_START", "2026-03-01")

HIDDEN_1 = int(os.getenv("HIDDEN_1", "256"))
HIDDEN_2 = int(os.getenv("HIDDEN_2", "128"))
DROPOUT = float(os.getenv("DROPOUT", "0.25"))

ENS_W = float(os.getenv("ENS_W", "0.8"))

IL_LR_MAX = float(os.getenv("IL_LR_MAX", "3e-4"))
IL_LR_MIN = float(os.getenv("IL_LR_MIN", "5e-5"))
IL_EPOCHS = int(os.getenv("IL_EPOCHS", "60"))
IL_BS = int(os.getenv("IL_BS", "512"))
LABEL_SMOOTH = float(os.getenv("LABEL_SMOOTH", "0.1"))

RL_LR_MAX = float(os.getenv("RL_LR_MAX", "2e-4"))
RL_LR_MIN = float(os.getenv("RL_LR_MIN", "1e-5"))
RL_EPOCHS = int(os.getenv("RL_EPOCHS", "80"))
KL_START = float(os.getenv("KL_START", "0.001"))
KL_END = float(os.getenv("KL_END", "0.01"))
WARMUP_EPOCHS = int(os.getenv("WARMUP_EPOCHS", "5"))
CKPT_EVERY = int(os.getenv("CKPT_EVERY", "10"))
BASELINE_ALPHA = float(os.getenv("BASELINE_ALPHA", "0.05"))
ENTROPY_BETA = float(os.getenv("ENTROPY_BETA", "0.015"))

RL_EPISODE_LEN = int(os.getenv("RL_EPISODE_LEN", "512"))
GAMMA = float(os.getenv("GAMMA", "0.99"))
GRAD_CLIP = float(os.getenv("GRAD_CLIP", "0.5"))
REWARD_SCALE = float(os.getenv("REWARD_SCALE", "50.0"))

FEE_TAKER = float(os.getenv("FEE_TAKER", "0.00055"))
INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", "400.0"))
POSITION_SIZE = float(os.getenv("POSITION_SIZE", "120.0"))
MIN_TRADES_PF = int(os.getenv("MIN_TRADES_PF", "20"))

AUG_RADIUS = int(os.getenv("AUG_RADIUS", "4"))
AUG_MIN_PNL = float(os.getenv("AUG_MIN_PNL", "0.20"))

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
print(f"Levers: aug={LEVER_AUG} bay={LEVER_BAY} rl={LEVER_RL}")
print(f"Output: {OUT_DIR}")


# ============================================================
# 1. DATA + EXPERT LABELS
# ============================================================

print(f"\nCargando CSV (desde {DATA_START})...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
N = len(df)
print(f"  {N:,} filas  |  {df['timestamp'].min()} -> {df['timestamp'].max()}")

print(f"\nExperto original (N={N_FORWARD}, X={X_THRESHOLD*100:.2f}%)...")
close = df["close"].to_numpy()
high = df["high"].to_numpy()
low = df["low"].to_numpy()
action_orig = compute_expert_labels(close, high, low, N_FORWARD, X_THRESHOLD)
print(
    f"  Original: {np.sum(action_orig!='HOLD'):,} "
    f"(BUY={np.sum(action_orig=='BUY'):,} SELL={np.sum(action_orig=='SELL'):,})"
)


def count_strict_conflicts(action: np.ndarray, radius: int, n_forward: int) -> int:
    expert_ts = np.where(action != "HOLD")[0]
    buy_set = set(int(t) for t in expert_ts if action[t] == "BUY")
    sell_set = set(int(t) for t in expert_ts if action[t] == "SELL")
    n_conflict = 0
    n = len(action)
    for t_alt in np.where(action == "HOLD")[0]:
        if t_alt + n_forward >= n:
            continue
        t_lo = max(0, t_alt - radius)
        t_hi = min(n - 1, t_alt + radius)
        has_buy = any(t in buy_set for t in range(t_lo, t_hi + 1))
        has_sell = any(t in sell_set for t in range(t_lo, t_hi + 1))
        if has_buy and has_sell:
            n_conflict += 1
    return n_conflict


if LEVER_AUG:
    print(f"\nAugmentacion estricta (radius={AUG_RADIUS}, min_pnl=${AUG_MIN_PNL:.2f})...")
    action = augment_expert_strict(
        df,
        N_FORWARD=N_FORWARD,
        X_THRESHOLD=X_THRESHOLD,
        FEE_TAKER=FEE_TAKER,
        POSITION_SIZE=POSITION_SIZE,
        radius=AUG_RADIUS,
        min_pnl_usd=AUG_MIN_PNL,
    )
    n_aug_added = int(np.sum((action_orig == "HOLD") & (action != "HOLD")))
    n_aug_conflicts = int(count_strict_conflicts(action_orig, AUG_RADIUS, N_FORWARD))
else:
    action = action_orig.copy()
    n_aug_added = 0
    n_aug_conflicts = 0
    print("  Sin augmentacion: se usan etiquetas originales.")

df["action_expert"] = action
print(
    f"  Dataset etiquetas: {np.sum(action!='HOLD'):,} "
    f"(BUY={np.sum(action=='BUY'):,} SELL={np.sum(action=='SELL'):,})"
)


# ============================================================
# 2. FEATURES (17 - mismas que v3p/v3i)
# ============================================================

print("\nConstruyendo 17 features...")
ts_dt = pd.to_datetime(df["timestamp"])
s_c = pd.Series(df["close"].values)
log_c = np.log(df["close"].values)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
s_h = pd.Series(df["high"].values)
s_l = pd.Series(df["low"].values)
s_vol = pd.Series(df["volume"].values)

feat = {}
for k in [1, 6, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]]))
feat["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]]))
feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()
dp = s_c.diff()
g = dp.where(dp > 0, 0.0)
lo = (-dp).where(dp < 0, 0.0)
ag = g.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
al_ = lo.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
feat["rsi_14"] = (100 - 100 / (1 + ag / al_.replace(0, np.nan))) / 100.0
sma20 = s_c.rolling(20, min_periods=20).mean()
std20 = s_c.rolling(20, min_periods=20).std()
feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))


def cz(s, w):
    mu = s.rolling(w, min_periods=w).mean()
    sd = s.rolling(w, min_periods=w).std()
    return (s - mu) / sd.replace(0, np.nan)


feat["vol_z50"] = cz(s_vol, 50)
s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)
rm = s_h.rolling(288, min_periods=288).max()
rmi = s_l.rolling(288, min_periods=288).min()
feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)
hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
dow = ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))

FEATURE_COLS_17 = list(feat.keys())
assert len(FEATURE_COLS_17) == 17, f"Esperadas 17 features, got {len(FEATURE_COLS_17)}"
feats_df = pd.DataFrame(feat)
df_full = pd.concat([df[["timestamp", "close", "action_expert"]], feats_df], axis=1)
df_full["action_original"] = action_orig
first_valid = feats_df.notna().all(axis=1).idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(df_full):,} filas validas")


# ============================================================
# 3. SPLIT + PREPROCESS
# ============================================================

ts = pd.to_datetime(df_full["timestamp"])
train_df = df_full[ts <= TRAIN_END].reset_index(drop=True)
val_df = df_full[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_df = df_full[ts > VAL_END].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")


def make_split(dfs, scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    X = dfs[FEATURE_COLS_17].values.astype(np.float64)
    X[np.isinf(X)] = np.nan
    if meds is None:
        meds = np.nanmedian(X, axis=0)
    X[np.where(np.isnan(X))] = np.take(meds, np.where(np.isnan(X))[1])
    if lo_c is None:
        lo_c = np.percentile(X, 0.5, axis=0)
    if hi_c is None:
        hi_c = np.percentile(X, 99.5, axis=0)
    np.clip(X, lo_c, hi_c, out=X)
    if scaler is None:
        scaler = StandardScaler()
    X = (scaler.fit_transform(X) if fit else scaler.transform(X)).astype(np.float32)
    y = dfs["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    return X, y, scaler, meds, lo_c, hi_c


Xtr, ytr, sc, med, clip_lo, clip_hi = make_split(train_df, fit=True)
Xva, yva, _, _, _, _ = make_split(val_df, sc, meds=med, lo_c=clip_lo, hi_c=clip_hi)
Xte, yte, _, _, _, _ = make_split(test_df, sc, meds=med, lo_c=clip_lo, hi_c=clip_hi)

counts = np.bincount(ytr, minlength=3)
print(f"Class counts TRAIN: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}")


# ============================================================
# 4. ENSEMBLE v3m (v3i + v3l) PARA COMPARACION POST-HOC
# ============================================================


class PolicyMLP_2L(nn.Module):
    """Identico a v3p. Sin gate."""

    def __init__(self, i, h1, h2, d):
        super().__init__()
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
        return self.policy_head(self.backbone(x))


class PolicyMLP_3L(nn.Module):
    def __init__(self, i, h1, h2, h3, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(d / 2),
            nn.Linear(h2, h3),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class BayesianFeatureGate(nn.Module):
    """Capa multiplicativa sigma(alpha_i), inicializada en prior uniforme 0.5."""

    def __init__(self, n: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        return x * torch.sigmoid(self.log_alpha)

    def weights(self):
        return torch.sigmoid(self.log_alpha).detach().cpu().numpy()


class PolicyMLP_2L_Bay(nn.Module):
    """v3p + BayesianFeatureGate al inicio."""

    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.gate = BayesianFeatureGate(i)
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
        return self.policy_head(self.backbone(self.gate(x)))


def build_model():
    if LEVER_BAY:
        return PolicyMLP_2L_Bay(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
    return PolicyMLP_2L(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)


print("\nCargando ensemble v3m para comparacion...")
ck_i = torch.load(V3I_PATH, map_location=DEVICE, weights_only=False)
ck_l = torch.load(V3L_PATH, map_location=DEVICE, weights_only=False)
ci = ck_i["config"]
cl = ck_l["config"]
m_vi = PolicyMLP_2L(17, ci["h1"], ci["h2"], ci["dropout"]).to(DEVICE)
m_vl = PolicyMLP_3L(20, cl["h1"], cl["h2"], cl["h3"], cl["dropout"]).to(DEVICE)
m_vi.load_state_dict(ck_i["state_dict"])
m_vl.load_state_dict(ck_l["state_dict"])
m_vi.eval()
m_vl.eval()

# Rebuild v3i/v3l feature frames from 2023+, matching iteracion3p.
df_2023 = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df_2023 = df_2023.sort_values("timestamp").reset_index(drop=True)
df_2023 = df_2023[df_2023["timestamp"] >= "2023-01-01"].reset_index(drop=True)
N23 = len(df_2023)
close23 = df_2023["close"].to_numpy()
high23 = df_2023["high"].to_numpy()
low23 = df_2023["low"].to_numpy()
log_c23 = np.log(close23)
ret_1s23 = pd.Series(np.diff(log_c23, prepend=np.nan))
s_c23 = pd.Series(close23)
s_h23 = pd.Series(high23)
s_l23 = pd.Series(low23)
s_vol23 = pd.Series(df_2023["volume"].values)
ts_dt23 = pd.to_datetime(df_2023["timestamp"])
feat23 = {}
for k in [1, 6, 12, 24, 48]:
    feat23[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c23[k:] - log_c23[:-k]]))
feat23["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c23[288:] - log_c23[:-288]]))
feat23["vol_12"] = ret_1s23.rolling(12, min_periods=12).std()
feat23["vol_48"] = ret_1s23.rolling(48, min_periods=48).std()
dp23 = s_c23.diff()
g23 = dp23.where(dp23 > 0, 0.0)
lo23_s = (-dp23).where(dp23 < 0, 0.0)
ag23 = g23.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
al23_ = lo23_s.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
feat23["rsi_14"] = (100 - 100 / (1 + ag23 / al23_.replace(0, np.nan))) / 100.0
sma20_23 = s_c23.rolling(20, min_periods=20).mean()
std20_23 = s_c23.rolling(20, min_periods=20).std()
feat23["bb_pos"] = (s_c23 - sma20_23) / (2 * std20_23.replace(0, np.nan))


def cz23(s, w):
    mu = s.rolling(w, min_periods=w).mean()
    sd = s.rolling(w, min_periods=w).std()
    return (s - mu) / sd.replace(0, np.nan)


feat23["vol_z50"] = cz23(s_vol23, 50)
s_delta23 = pd.Series(df_2023["delta"].values) if "delta" in df_2023.columns else pd.Series(np.zeros(N23))
feat23["delta_ratio"] = s_delta23 / s_vol23.replace(0, np.nan)
rm23 = s_h23.rolling(288, min_periods=288).max()
rmi23 = s_l23.rolling(288, min_periods=288).min()
feat23["price_pos_288"] = (s_c23 - rmi23) / (rm23 - rmi23).replace(0, np.nan)
hour23 = ts_dt23.dt.hour + ts_dt23.dt.minute / 60.0
dow23 = ts_dt23.dt.dayofweek.astype(float)
feat23["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour23 / 24))
feat23["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour23 / 24))
feat23["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow23 / 7))
feat23["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow23 / 7))
FC17 = list(feat23.keys())
feats23_df = pd.DataFrame(feat23)
df_full23 = pd.concat([df_2023[["timestamp", "close"]], feats23_df], axis=1)
fv23 = feats23_df.notna().all(axis=1).idxmax()
df_full23 = df_full23.iloc[fv23:].reset_index(drop=True)
ts23 = pd.to_datetime(df_full23["timestamp"])
val23_df = df_full23[(ts23 > TRAIN_END) & (ts23 <= VAL_END)].reset_index(drop=True)
test23_df = df_full23[ts23 > VAL_END].reset_index(drop=True)

sc_v3i_mean = np.array(ck_i["scaler_mean"])
sc_v3i_scale = np.array(ck_i["scaler_scale"])
lo_v3i = np.array(ck_i["clip_lo"])
hi_v3i = np.array(ck_i["clip_hi"])
med_v3i = np.array(ck_i["medians"])


def transform_v3i(dfs_df):
    X = dfs_df[FC17].values.astype(np.float64)
    X[np.isinf(X)] = np.nan
    nans = np.where(np.isnan(X))
    X[nans] = np.take(med_v3i, nans[1])
    np.clip(X, lo_v3i, hi_v3i, out=X)
    return ((X - sc_v3i_mean) / sc_v3i_scale).astype(np.float32)


sc_v3l_mean = np.array(ck_l["scaler_mean"])
sc_v3l_scale = np.array(ck_l["scaler_scale"])
lo_v3l = np.array(ck_l["clip_lo"])
hi_v3l = np.array(ck_l["clip_hi"])
med_v3l = np.array(ck_l["medians"])
FC20 = ck_l["feature_cols"]

feat23_20 = dict(feat23)
feat23_20["hl_range"] = (s_h23 - s_l23) / s_c23.replace(0, np.nan)
feat23_20["ret_96"] = pd.Series(np.concatenate([[np.nan] * 96, log_c23[96:] - log_c23[:-96]]))
feat23_20["ret_144"] = pd.Series(np.concatenate([[np.nan] * 144, log_c23[144:] - log_c23[:-144]]))
feats23_20_df = pd.DataFrame(feat23_20)
df_full23_20 = pd.concat([df_2023[["timestamp", "close"]], feats23_20_df], axis=1)
fv23_20 = feats23_20_df.notna().all(axis=1).idxmax()
df_full23_20 = df_full23_20.iloc[fv23_20:].reset_index(drop=True)
ts23_20 = pd.to_datetime(df_full23_20["timestamp"])
val23_20 = df_full23_20[(ts23_20 > TRAIN_END) & (ts23_20 <= VAL_END)].reset_index(drop=True)
test23_20 = df_full23_20[ts23_20 > VAL_END].reset_index(drop=True)


def transform_v3l(dfs_df):
    X = dfs_df[FC20].values.astype(np.float64)
    X[np.isinf(X)] = np.nan
    nans = np.where(np.isnan(X))
    X[nans] = np.take(med_v3l, nans[1])
    np.clip(X, lo_v3l, hi_v3l, out=X)
    return ((X - sc_v3l_mean) / sc_v3l_scale).astype(np.float32)


Xva17_v3i = transform_v3i(val23_df)
Xte17_v3i = transform_v3i(test23_df)
Xva20_v3l = transform_v3l(val23_20)
Xte20_v3l = transform_v3l(test23_20)


def ensemble_probs_v3m(X17, X20, bs=1024):
    def fwd(m, X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                out.append(torch.softmax(m(torch.tensor(X[i : i + bs], device=DEVICE)), dim=1).cpu())
        return torch.cat(out).numpy()

    return ENS_W * fwd(m_vi, X17) + (1 - ENS_W) * fwd(m_vl, X20)


ens_va = ensemble_probs_v3m(Xva17_v3i, Xva20_v3l)
ens_te = ensemble_probs_v3m(Xte17_v3i, Xte20_v3l)
assert len(ens_va) == len(val_df), (len(ens_va), len(val_df))
assert len(ens_te) == len(test_df), (len(ens_te), len(test_df))
print(f"  Ensemble v3m cargado: val={ens_va.shape}, test={ens_te.shape}")


# ============================================================
# 5. MODEL + IL
# ============================================================

model = build_model()
n_params = sum(p.numel() for p in model.parameters())
arch_name = "PolicyMLP_2L_Bay" if LEVER_BAY else "PolicyMLP_2L"
print(f"\nModelo {RUN_NAME}: {arch_name} 17->{HIDDEN_1}->{HIDDEN_2}->3 ({n_params:,} params)")

print(f"\n{'=' * 60}")
print(f"FASE IL: {IL_EPOCHS} epocas, label_smooth={LABEL_SMOOTH}")
print(f"{'=' * 60}")

ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
dl_tr = DataLoader(ds_tr, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_val = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)), batch_size=IL_BS, shuffle=False, num_workers=0)

il_optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
il_sched = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=IL_LR_MIN)


def smooth_ce_loss(logits, targets, eps):
    log_prob = F.log_softmax(logits, dim=1)
    nll = F.nll_loss(log_prob, targets)
    smooth = -log_prob.mean()
    return (1 - eps) * nll + eps * smooth


best_il_f1 = 0.0
best_il_state = None
il_hist = {"loss": [], "val_f1": [], "gate_mean": [], "gate_std": []}

for ep in range(1, IL_EPOCHS + 1):
    model.train()
    tl = 0.0
    n_samp = 0
    for xb, yb in dl_tr:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        logits = model(xb)
        loss = smooth_ce_loss(logits, yb, LABEL_SMOOTH)
        il_optim.zero_grad()
        loss.backward()
        il_optim.step()
        tl += loss.item() * len(xb)
        n_samp += len(xb)
    il_sched.step()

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

    if LEVER_BAY:
        gw_ep = model.gate.weights()
        il_hist["gate_mean"].append(float(gw_ep.mean()))
        il_hist["gate_std"].append(float(gw_ep.std()))
    else:
        il_hist["gate_mean"].append(None)
        il_hist["gate_std"].append(None)
    il_hist["loss"].append(float(tl / n_samp))
    il_hist["val_f1"].append(float(vf1))

    if vf1 > best_il_f1:
        best_il_f1 = float(vf1)
        best_il_state = copy.deepcopy(model.state_dict())

    if ep % 10 == 0 or ep == 1 or ep == IL_EPOCHS:
        if LEVER_BAY:
            print(
                f"  IL ep{ep:3d}  loss={tl/n_samp:.4f}  val_f1={vf1:.4f}  "
                f"gate=[{gw_ep.min():.3f},{gw_ep.max():.3f}] mean={gw_ep.mean():.3f}"
            )
        else:
            print(f"  IL ep{ep:3d}  loss={tl/n_samp:.4f}  val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR / "model_il.pt")
print(f"\nMejor IL val_f1={best_il_f1:.4f}")

model.eval()
ap = []
ay = []
with torch.no_grad():
    for xb, yb in dl_val:
        ap.append(model(xb.to(DEVICE)).argmax(1).cpu())
        ay.append(yb)
print(classification_report(torch.cat(ay).numpy(), torch.cat(ap).numpy(), target_names=["SELL", "HOLD", "BUY"], zero_division=0))

model_ref = build_model()
model_ref.load_state_dict(best_il_state)
model_ref.eval()
for p in model_ref.parameters():
    p.requires_grad = False


# ============================================================
# 6. BACKTEST UTILS
# ============================================================


def get_probs(m, X, bs=1024):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(m(torch.tensor(X[i : i + bs], device=DEVICE)), dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 3), dtype=np.float32)


def simulate_pnl(acts, prices):
    if len(prices) == 0:
        return {
            "pnl": 0.0,
            "n_trades": 0,
            "win_rate": 0.0,
            "max_dd": 0.0,
            "curve": np.array([], dtype=np.float64),
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
        }
    eq = INITIAL_CAPITAL
    pos = 0
    ep_p = 0.0
    nt = nw = 0
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    wins = []
    losses = []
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
    aw = np.mean(wins) if wins else 0.0
    al = np.mean(losses) if losses else 0.0
    pf = aw * len(wins) / (al * len(losses)) if losses and al > 0 else 0.0
    return {
        "pnl": eq - INITIAL_CAPITAL,
        "n_trades": nt,
        "win_rate": nw / nt * 100 if nt > 0 else 0,
        "max_dd": ((curve - peak) / (peak + 1e-9)).min() * 100,
        "curve": curve,
        "avg_win": aw,
        "avg_loss": -al,
        "profit_factor": pf,
    }


def sweep_thresholds(probs, prices):
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        res[thr] = simulate_pnl(np.array([INV_MAP[p] for p in preds]), prices)
    return res


def select_threshold(results, criterion="pf"):
    best_thr = None
    best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0:
            continue
        if criterion == "pnl":
            v = r["pnl"]
        elif criterion == "pf":
            v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr":
            v = r["win_rate"] if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        else:
            v = (
                r["pnl"] * (r["win_rate"] / 100) * (r["n_trades"] ** 0.3)
                - max(0, -r["max_dd"] - 5) * 0.5
                if r["n_trades"] >= 10
                else -1e9
            )
        if v > best_val:
            best_val = v
            best_thr = thr
    return best_thr, best_val


def metrics_no_curve(r):
    out = {}
    for k, v in r.items():
        if k == "curve":
            continue
        if isinstance(v, (np.integer, int)):
            out[k] = int(v)
        else:
            out[k] = float(v)
    return out


def evaluate_recent(probs_test, test_frame, thr):
    recent_mask = pd.to_datetime(test_frame["timestamp"]) >= RECENT_START
    prices = test_frame.loc[recent_mask, "close"].values.astype(np.float64)
    probs_recent = probs_test[recent_mask.values]
    preds = probs_recent.argmax(1) if len(probs_recent) else np.array([], dtype=np.int64)
    if thr > 0 and len(probs_recent):
        preds = np.where(probs_recent.max(1) < thr, LABEL_MAP["HOLD"], preds)
    acts = np.array([INV_MAP[p] for p in preds])
    return simulate_pnl(acts, prices)


prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values.astype(np.float64)
prices_test = test_df["close"].values.astype(np.float64)


# ============================================================
# 7. OPTIONAL RL
# ============================================================

X_train_t = torch.tensor(Xtr, dtype=torch.float32)
n_train = len(X_train_t)
fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train - N_FORWARD):
    fwd_ret_tr[t] = (prices_trn[t + N_FORWARD] - prices_trn[t]) / (prices_trn[t] + 1e-9)
ep_starts = list(range(0, n_train - RL_EPISODE_LEN - N_FORWARD, RL_EPISODE_LEN))

rl_hist = {"return": [], "entropy": [], "hold_pct": [], "kl": [], "val_ckpts": []}
best_ckpt_state = copy.deepcopy(best_il_state)
best_ckpt_epoch = 0
best_val_pf = None

if LEVER_RL:
    for p in model.backbone.parameters():
        p.requires_grad = False
    if hasattr(model, "gate"):
        for p in model.gate.parameters():
            p.requires_grad = False
    rl_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in rl_params)

    print(f"\n{'=' * 60}")
    print(f"FASE RL: {n_trainable} params (solo policy_head), {RL_EPOCHS} epocas")
    print(f"{'=' * 60}")

    rl_optim = torch.optim.Adam(rl_params, lr=RL_LR_MAX)

    def get_lr(ep):
        if ep <= WARMUP_EPOCHS:
            return 1e-5 + (RL_LR_MAX - 1e-5) * ep / WARMUP_EPOCHS
        denom = max(1, RL_EPOCHS - WARMUP_EPOCHS)
        t = (ep - WARMUP_EPOCHS) / denom
        return RL_LR_MIN + 0.5 * (RL_LR_MAX - RL_LR_MIN) * (1 + math.cos(math.pi * t))

    def get_kl(ep):
        return KL_START + (KL_END - KL_START) * min(1.0, (ep - 1) / max(1, RL_EPOCHS * 0.6))

    baseline = 0.0
    best_val_pf = -1e9

    for ep in range(1, RL_EPOCHS + 1):
        lr_ep = get_lr(ep)
        kl_ep = get_kl(ep)
        for pg in rl_optim.param_groups:
            pg["lr"] = lr_ep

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
                a = acts_np[t]
                desired = 1 if a == 2 else (-1 if a == 0 else 0)
                if desired != position:
                    position = desired
                rewards[t] = position * fwd_rets[t] * REWARD_SCALE
            ep_h.append((acts_np == LABEL_MAP["HOLD"]).sum() / RL_EPISODE_LEN)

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

        mr = np.mean(ep_ret) if ep_ret else 0.0
        me = np.mean(ep_ent) if ep_ent else 0.0
        mh = np.mean(ep_h) if ep_h else 0.0
        mk = np.mean(ep_kl) if ep_kl else 0.0
        rl_hist["return"].append(float(mr))
        rl_hist["entropy"].append(float(me))
        rl_hist["hold_pct"].append(float(mh))
        rl_hist["kl"].append(float(mk))

        if ep % CKPT_EVERY == 0 or ep == RL_EPOCHS:
            pv = get_probs(model, Xva)
            rv = sweep_thresholds(pv, prices_val)
            vthr, vpf = select_threshold(rv, "pf")
            vr = rv[vthr] if vthr else {}
            vpnl = float(vr.get("pnl", 0.0))
            rl_hist["val_ckpts"].append((int(ep), float(vpf), float(vthr), vpnl))
            if vpf > best_val_pf:
                best_val_pf = float(vpf)
                best_ckpt_state = copy.deepcopy(model.state_dict())
                best_ckpt_epoch = int(ep)
                torch.save(best_ckpt_state, OUT_DIR / "model_rl_best.pt")
            print(
                f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}"
                f"  || VAL PF: thr={vthr} PF={vpf:.2f} PnL=${vpnl:+.2f} WR={vr.get('win_rate',0):.0f}%"
            )
        else:
            print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")

    print(f"\nMejor checkpoint VAL (PF): ep{best_ckpt_epoch}, PF={best_val_pf:.4f}")
    torch.save(model.state_dict(), OUT_DIR / "model_rl_last.pt")
else:
    print("\nFASE RL omitida por LEVER_RL=0. Se usa el mejor IL como final.")
    best_val_pf = None
    torch.save(best_ckpt_state, OUT_DIR / "model_rl_best.pt")
    torch.save(best_ckpt_state, OUT_DIR / "model_rl_last.pt")


# ============================================================
# 8. FINAL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("EVALUACION FINAL")
print("=" * 60)


def load_m(p_or_s):
    m = build_model()
    if isinstance(p_or_s, dict):
        m.load_state_dict(p_or_s)
    else:
        m.load_state_dict(torch.load(p_or_s, map_location=DEVICE, weights_only=False))
    return m


m_il = load_m(OUT_DIR / "model_il.pt")
m_best = load_m(best_ckpt_state)
m_last = load_m(OUT_DIR / "model_rl_last.pt")

exp_val = simulate_pnl(val_df["action_expert"].values, prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
exp_orig_test = simulate_pnl(test_df["action_original"].values, prices_test)
print(
    f"\n[EXPERTO] VAL ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}%  "
    f"TEST ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}%"
)
if LEVER_AUG:
    print(f"[EXPERTO ORIGINAL] TEST ${exp_orig_test['pnl']:+,.2f} WR={exp_orig_test['win_rate']:.1f}%")

all_res = {}
print(f"\n{'Modelo':<28} {'Crit':>4} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-" * 88)

models_eval = [
    ("IL", m_il),
    (f"BestVal(ep{best_ckpt_epoch})" if LEVER_RL else "ILOnly", m_best),
]
if LEVER_RL:
    models_eval.append(("LastEp", m_last))

for mname, m in models_eval:
    pv = get_probs(m, Xva)
    pt = get_probs(m, Xte)
    rv = sweep_thresholds(pv, prices_val)
    rt = sweep_thresholds(pt, prices_test)
    all_res[mname] = {"val": rv, "test": rt, "pv": pv, "pt": pt}
    for crit in ["pf", "wr"]:
        vthr, _ = select_threshold(rv, crit)
        vr_ = rv[vthr]
        tr_ = rt[vthr]
        print(
            f"  {mname:<26} {crit:>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
            f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}"
        )

final_name = f"BestVal(ep{best_ckpt_epoch})" if LEVER_RL else "ILOnly"

ensemble_summary = {}
for ew in [0.3, 0.5, 0.7]:
    p_ens_va = ew * all_res[final_name]["pv"] + (1 - ew) * ens_va
    p_ens_te = ew * all_res[final_name]["pt"] + (1 - ew) * ens_te
    rv_e = sweep_thresholds(p_ens_va, prices_val)
    rt_e = sweep_thresholds(p_ens_te, prices_test)
    mname = f"Ens v4f({ew})+v3m"
    all_res[mname] = {"val": rv_e, "test": rt_e, "pv": p_ens_va, "pt": p_ens_te}
    vthr, vpf = select_threshold(rv_e, "pf")
    vr_ = rv_e[vthr]
    tr_ = rt_e[vthr]
    recent_e = evaluate_recent(p_ens_te, test_df, vthr)
    ensemble_summary[f"{ew:.1f}"] = {
        "test": metrics_no_curve(tr_),
        "val": metrics_no_curve(vr_),
        "recent": metrics_no_curve(recent_e),
        "thr_pf": float(vthr),
        "val_pf_score": float(vpf),
    }
    print(
        f"  {mname:<26} {'pf':>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
        f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}"
    )

print("\n--- Upper bound (thr en TEST, solo diagnostico) ---")
for mname, d in all_res.items():
    bt, _ = select_threshold(d["test"], "pf")
    tr = d["test"][bt]
    print(f"  {mname:<28} thr={bt:.3f}  ${tr['pnl']:>+8,.2f}  N={tr['n_trades']:,}  WR={tr['win_rate']:.1f}%  PF={tr['profit_factor']:.2f}")

final_val_results = all_res[final_name]["val"]
final_test_results = all_res[final_name]["test"]
best_thr_pf_val, best_pf_val = select_threshold(final_val_results, "pf")
final_val = final_val_results[best_thr_pf_val]
final_test = final_test_results[best_thr_pf_val]
final_recent = evaluate_recent(all_res[final_name]["pt"], test_df, best_thr_pf_val)

rows = []
for mname, d in all_res.items():
    vthr, _ = select_threshold(d["val"], "pf")
    tr = d["test"][vthr]
    rows.append((mname, vthr, d["val"][vthr]["pnl"], tr["pnl"], tr["n_trades"], tr["win_rate"], tr["profit_factor"], tr["curve"]))

valid_rows = [r for r in rows if r[3] > 0 and r[4] > 0]
if not valid_rows:
    valid_rows = rows
best_wr_row = max(valid_rows, key=lambda r: r[5])
d_best = all_res[best_wr_row[0]]

print(f"\n{'=' * 60}")
print(f"DETALLE: {final_name} (thr por PF en VAL)")
print(f"{'=' * 60}")
print(
    f"VAL : thr={best_thr_pf_val:.3f} n={final_val['n_trades']} WR={final_val['win_rate']:.1f}% "
    f"PnL=${final_val['pnl']:+.2f} PF={final_val['profit_factor']:.2f}"
)
print(
    f"TEST: thr={best_thr_pf_val:.3f} n={final_test['n_trades']} WR={final_test['win_rate']:.1f}% "
    f"PnL=${final_test['pnl']:+.2f} PF={final_test['profit_factor']:.2f}"
)
print(
    f"RECENT({RECENT_START}+): n={final_recent['n_trades']} WR={final_recent['win_rate']:.1f}% "
    f"PnL=${final_recent['pnl']:+.2f}"
)

threshold_rows = []
for thr in CONF_THRESHOLDS:
    vr = final_val_results[thr]
    tr = final_test_results[thr]
    threshold_rows.append(
        {
            "thr": thr,
            "val_n": vr["n_trades"],
            "val_wr": vr["win_rate"],
            "val_pf": vr["profit_factor"],
            "val_pnl": vr["pnl"],
            "test_n": tr["n_trades"],
            "test_wr": tr["win_rate"],
            "test_pf": tr["profit_factor"],
            "test_pnl": tr["pnl"],
        }
    )
pd.DataFrame(threshold_rows).to_csv(OUT_DIR / "threshold_sweep_final.csv", index=False)


# ============================================================
# 9. PLOTS
# ============================================================

if LEVER_BAY:
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    ax_flat = axes.ravel()
else:
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    ax_flat = axes.ravel()

ax_flat[0].plot(il_hist["val_f1"], color="royalblue", label="IL f1")
ax_flat[0].set_title("IL: val_f1")
ax_flat[0].legend()
ax_flat[0].grid(alpha=0.3)

if rl_hist["return"]:
    ax_flat[1].plot(rl_hist["return"], color="darkorange", marker="o", markersize=2)
else:
    ax_flat[1].text(0.5, 0.5, "RL omitida", ha="center", va="center")
ax_flat[1].set_title("RL: Return")
ax_flat[1].grid(alpha=0.3)

if rl_hist["val_ckpts"]:
    ckpt_ep = [x[0] for x in rl_hist["val_ckpts"]]
    ckpt_pnl = [x[3] for x in rl_hist["val_ckpts"]]
    ax_flat[2].plot(ckpt_ep, ckpt_pnl, color="royalblue", marker="s", markersize=5)
    ax_flat[2].axvline(best_ckpt_epoch, color="red", ls="--", alpha=0.7, label=f"ep{best_ckpt_epoch}")
    ax_flat[2].legend()
else:
    ax_flat[2].text(0.5, 0.5, "Sin checkpoints RL", ha="center", va="center")
ax_flat[2].axhline(0, color="black", ls="--", alpha=0.3)
ax_flat[2].set_title("Val PnL por checkpoint")
ax_flat[2].grid(alpha=0.3)

ax_flat[3].plot(test_df["timestamp"], exp_test["curve"], label=f"Experto ${exp_test['pnl']:+,.0f}", color="green", lw=1, alpha=0.6)
colors_list = ["gray", "darkorange", "royalblue", "purple", "red", "brown"]
for i, r in enumerate(rows[:5]):
    ax_flat[3].plot(
        test_df["timestamp"],
        r[7],
        label=f"{r[0]} ${r[3]:+,.0f}(WR={r[5]:.0f}%)",
        lw=1,
        color=colors_list[i % len(colors_list)],
    )
ax_flat[3].axhline(INITIAL_CAPITAL, color="black", ls="--", alpha=0.3)
ax_flat[3].set_title("Equity TEST")
ax_flat[3].legend(fontsize=6)
ax_flat[3].grid(alpha=0.3)

thrs_p = [t for t in CONF_THRESHOLDS if t > 0]
rt_best = final_test_results
rv_best = final_val_results
ax_flat[4].plot(thrs_p, [rv_best[t]["win_rate"] for t in thrs_p], color="royalblue", label="VAL", marker="o", markersize=2)
ax_flat[4].plot(thrs_p, [rt_best[t]["win_rate"] for t in thrs_p], color="darkorange", label="TEST", marker="o", markersize=2)
ax_flat[4].axhline(50, color="red", ls="--", alpha=0.4)
ax_flat[4].set_title("WinRate VAL vs TEST")
ax_flat[4].legend()
ax_flat[4].grid(alpha=0.3)

ax_flat[5].plot(thrs_p, [rv_best[t]["pnl"] for t in thrs_p], color="royalblue", label="VAL", marker="o", markersize=2)
ax_flat[5].plot(thrs_p, [rt_best[t]["pnl"] for t in thrs_p], color="darkorange", label="TEST", marker="o", markersize=2)
ax_flat[5].axhline(0, color="black")
ax_flat[5].set_title("PnL VAL vs TEST")
ax_flat[5].legend()
ax_flat[5].grid(alpha=0.3)

gate_weights = {}
gate_range = None
if LEVER_BAY:
    tmp = build_model()
    tmp.load_state_dict(best_ckpt_state)
    gw_final = tmp.gate.weights()
    gate_weights = {FEATURE_COLS_17[i]: float(gw_final[i]) for i in range(len(FEATURE_COLS_17))}
    gate_range = [float(gw_final.min()), float(gw_final.max())]
    idx_sorted = np.argsort(gw_final)[::-1]
    colors = ["steelblue" if gw_final[i] >= 0.5 else "salmon" for i in idx_sorted]
    ax_flat[6].barh([FEATURE_COLS_17[i] for i in idx_sorted], [gw_final[i] for i in idx_sorted], color=colors)
    ax_flat[6].axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="prior 0.5")
    ax_flat[6].set_xlabel("sigma(alpha_i)")
    ax_flat[6].set_title("Bayesian gate weights")
    ax_flat[6].legend(fontsize=8)
    if il_hist["gate_mean"][0] is not None:
        gm = np.array(il_hist["gate_mean"], dtype=np.float64)
        gs = np.array(il_hist["gate_std"], dtype=np.float64)
        ax_flat[7].plot(gm, color="purple", linewidth=1.2, label="mean")
        ax_flat[7].fill_between(range(len(gm)), gm - gs, gm + gs, alpha=0.2, color="purple")
        ax_flat[7].axhline(0.5, color="gray", linestyle="--", alpha=0.6)
        ax_flat[7].set_title("Gate mean +/- std")
        ax_flat[7].legend(fontsize=8)
    ax_flat[8].axis("off")

plt.suptitle(
    f"{RUN_NAME} | aug={LEVER_AUG} bay={LEVER_BAY} rl={LEVER_RL} | "
    f"TEST WR={final_test['win_rate']:.1f}% PnL=${final_test['pnl']:+.2f} n={final_test['n_trades']}"
)
plt.tight_layout()
plt.savefig(OUT_DIR / "curves.png", dpi=110)

if not LEVER_BAY:
    gate_weights = {}
    gate_range = None


# ============================================================
# 10. SAVE SUMMARY + FINAL CHECKPOINT
# ============================================================

summary = {
    "version": RUN_NAME,
    "lever_aug": bool(LEVER_AUG),
    "lever_bay": bool(LEVER_BAY),
    "lever_rl": bool(LEVER_RL),
    "n_aug_added": int(n_aug_added),
    "n_aug_conflicts": int(n_aug_conflicts),
    "il_best_val_f1": float(best_il_f1),
    "rl_best_ckpt_epoch": int(best_ckpt_epoch),
    "rl_best_val_pf": None if best_val_pf is None else float(best_val_pf),
    "best_thr_pf_val": float(best_thr_pf_val),
    "test": metrics_no_curve(final_test),
    "val": metrics_no_curve(final_val),
    "recent": metrics_no_curve(final_recent),
    "ensemble_v3m": ensemble_summary,
    "gate_weights": gate_weights,
    "gate_range": gate_range,
    "expert_test_pnl": float(exp_test["pnl"]),
    "expert_original_test_pnl": float(exp_orig_test["pnl"]),
}

with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save(
    {
        "state_dict": best_ckpt_state,
        "feature_cols": FEATURE_COLS_17,
        "scaler_mean": sc.mean_.tolist(),
        "scaler_scale": sc.scale_.tolist(),
        "clip_lo": clip_lo.tolist(),
        "clip_hi": clip_hi.tolist(),
        "medians": med.tolist(),
        "label_map": LABEL_MAP,
        "version": RUN_NAME,
        "config": {
            "h1": HIDDEN_1,
            "h2": HIDDEN_2,
            "dropout": DROPOUT,
            "arch": arch_name,
            "lever_aug": bool(LEVER_AUG),
            "lever_bay": bool(LEVER_BAY),
            "lever_rl": bool(LEVER_RL),
            "n_forward": N_FORWARD,
            "x_threshold": X_THRESHOLD,
            "aug_radius": AUG_RADIUS,
            "aug_min_pnl": AUG_MIN_PNL,
        },
        "metrics": summary,
        "gate_weights": gate_weights,
        "il_hist": il_hist,
        "rl_hist": rl_hist,
    },
    OUT_DIR / "model_final.pt",
)

print(f"\nGuardado: {OUT_DIR}")
print(f"  model_il.pt")
print(f"  model_rl_best.pt")
print(f"  model_final.pt")
print(f"  summary.json")
print(f"  curves.png")

if LEVER_BAY:
    sorted_gate = sorted(gate_weights.items(), key=lambda kv: kv[1], reverse=True)
    print("\nTop-6 gate weights:")
    for name, weight in sorted_gate[:6]:
        print(f"  {name:<18} {weight:.4f}")
    print("Bottom-3 gate weights:")
    for name, weight in sorted_gate[-3:]:
        print(f"  {name:<18} {weight:.4f}")

print("\nListo.")
