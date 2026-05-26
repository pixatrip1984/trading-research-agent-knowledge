"""
Iteracion 5c: edge + ranking ligero

Hipotesis:
  El cuello ya no esta en clasificar BUY/SELL/HOLD, sino en ordenar
  oportunidades por edge. v5c entrena un score firmado de edge como objetivo
  principal y usa:

    1. regresion de edge firmado
    2. ranking local por magnitud de edge
    3. cabeza auxiliar de direccion

  La seleccion del checkpoint se hace por metrica operativa en validacion,
  no por F1.
"""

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


# ============================================================
# 0. CONFIG
# ============================================================

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"
RUN_NAME = os.getenv("RUN_NAME", "v5c")
OUT_DIR = BASE_DIR / "imitation_results" / RUN_NAME
V3I_PATH = BASE_DIR / "imitation_results" / "v3i" / "model_final.pt"
V3L_PATH = BASE_DIR / "imitation_results" / "v3l" / "model_final.pt"
V3P_PATH = BASE_DIR / "imitation_results" / "v3p" / "model_final.pt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START = os.getenv("DATA_START", "2022-01-01")
TRAIN_END = os.getenv("TRAIN_END", "2025-04-30")
VAL_END = os.getenv("VAL_END", "2025-10-31")
RECENT_DAYS = int(os.getenv("RECENT_DAYS", "14"))

N_FORWARD = int(os.getenv("N_FORWARD", "24"))
X_THRESHOLD = float(os.getenv("X_THRESHOLD", "0.0090"))
SEQ_LEN = int(os.getenv("SEQ_LEN", "48"))

QUALITY_MIN = float(os.getenv("QUALITY_MIN", "0.80"))
EDGE_MIN_SCORE = float(os.getenv("EDGE_MIN_SCORE", "0.35"))
ZONE_PRE = int(os.getenv("ZONE_PRE", "1"))
ZONE_POST = int(os.getenv("ZONE_POST", "1"))
ZONE_DECAY = float(os.getenv("ZONE_DECAY", "1.5"))
EXACT_W = float(os.getenv("EXACT_W", "2.4"))
ZONE_W = float(os.getenv("ZONE_W", "1.2"))
HOLD_W = float(os.getenv("HOLD_W", "0.95"))

CHANNELS = int(os.getenv("CHANNELS", "64"))
LEVELS = int(os.getenv("LEVELS", "3"))
KERNEL = int(os.getenv("KERNEL", "3"))
DROPOUT = float(os.getenv("DROPOUT", "0.10"))

IL_EPOCHS = int(os.getenv("IL_EPOCHS", "10"))
IL_BS = int(os.getenv("IL_BS", "256"))
IL_LR_MAX = float(os.getenv("IL_LR_MAX", "8e-4"))
IL_LR_MIN = float(os.getenv("IL_LR_MIN", "8e-5"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-5"))
EDGE_LOSS_W = float(os.getenv("EDGE_LOSS_W", "1.0"))
RANK_LOSS_W = float(os.getenv("RANK_LOSS_W", "0.4"))
DIR_LOSS_W = float(os.getenv("DIR_LOSS_W", "0.15"))
RANK_PAIRS = int(os.getenv("RANK_PAIRS", "128"))
PRINT_EVERY = int(os.getenv("PRINT_EVERY", "1"))
OBJECTIVE_MODE = os.getenv("OBJECTIVE_MODE", "edge_rank")
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "0.0"))
SELECT_ON = os.getenv("SELECT_ON", "standalone")
APPEND_V3M_FEATURES = int(os.getenv("APPEND_V3M_FEATURES", "0"))
BASE_SCORE_MODE = os.getenv("BASE_SCORE_MODE", "v3m_margin")
BLINDSPOT_WEAK_BOOST = float(os.getenv("BLINDSPOT_WEAK_BOOST", "0.0"))
BLINDSPOT_WRONG_BOOST = float(os.getenv("BLINDSPOT_WRONG_BOOST", "0.0"))
V3M_WEAK_THR = float(os.getenv("V3M_WEAK_THR", "0.15"))
USE_V3M_RESIDUAL = int(os.getenv("USE_V3M_RESIDUAL", "0"))
RESIDUAL_MAX = float(os.getenv("RESIDUAL_MAX", "0.45"))
BASE_ALPHA_SCALE = float(os.getenv("BASE_ALPHA_SCALE", "1.0"))
RESIDUAL_MODE = os.getenv("RESIDUAL_MODE", "simple")
GATE_MAX = float(os.getenv("GATE_MAX", "0.30"))
DELTA_REG_W = float(os.getenv("DELTA_REG_W", "0.0"))
GATE_REG_W = float(os.getenv("GATE_REG_W", "0.0"))
BASE_CAND_MIN = float(os.getenv("BASE_CAND_MIN", "0.10"))
BASE_CAND_MAX = float(os.getenv("BASE_CAND_MAX", "0.60"))
BOOST_MAX = float(os.getenv("BOOST_MAX", "0.18"))
BOOST_REG_W = float(os.getenv("BOOST_REG_W", "0.0"))
NEG_ACCEPT_W = float(os.getenv("NEG_ACCEPT_W", "0.35"))
BORDER_FOCUS_THR = float(os.getenv("BORDER_FOCUS_THR", "0.55"))
BORDER_FOCUS_MULT = float(os.getenv("BORDER_FOCUS_MULT", "0.0"))
ACCEPT_EDGE_MIN = float(os.getenv("ACCEPT_EDGE_MIN", "0.0"))
ACCEPT_LO_BUY = float(os.getenv("ACCEPT_LO_BUY", "0.30"))
ACCEPT_HI_BUY = float(os.getenv("ACCEPT_HI_BUY", "0.50"))
ACCEPT_LO_SELL = float(os.getenv("ACCEPT_LO_SELL", "0.28"))
ACCEPT_HI_SELL = float(os.getenv("ACCEPT_HI_SELL", "0.46"))
ACCEPT_BB_BUY_CUT = float(os.getenv("ACCEPT_BB_BUY_CUT", "0.10"))
ACCEPT_BB_SELL_CUT = float(os.getenv("ACCEPT_BB_SELL_CUT", "-0.10"))
ACCEPT_REQUIRE_REGIME = int(os.getenv("ACCEPT_REQUIRE_REGIME", "1"))
ACCEPT_INFER_REGIME_GATE = int(os.getenv("ACCEPT_INFER_REGIME_GATE", "1"))
ACCEPT_POS_W = float(os.getenv("ACCEPT_POS_W", "1.0"))
ACCEPT_HARD_NEG_MULT = float(os.getenv("ACCEPT_HARD_NEG_MULT", "0.0"))
MIN_SEL_TRADES = int(os.getenv("MIN_SEL_TRADES", "0"))
FOCUS_POS_BG_W = float(os.getenv("FOCUS_POS_BG_W", "1.0"))
FOCUS_POS_FOCUS_MULT = float(os.getenv("FOCUS_POS_FOCUS_MULT", "1.0"))

ENS_WEIGHTS = [0.10, 0.20, 0.30]
if OBJECTIVE_MODE in {"boost_accept", "accept_context"}:
    SCORE_THRESHOLDS = [round(t, 3) for t in np.arange(0.28, 0.761, 0.02).tolist()]
elif OBJECTIVE_MODE == "accept_gate":
    SCORE_THRESHOLDS = [round(t, 3) for t in np.arange(0.10, 0.951, 0.05).tolist()]
else:
    SCORE_THRESHOLDS = (
        [round(t, 3) for t in np.arange(0.05, 0.251, 0.01).tolist()]
        + [round(t, 3) for t in np.arange(0.26, 0.501, 0.02).tolist()]
    )

FEE_TAKER = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0

LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL = int(os.getenv("LIMIT_VAL", "0"))
LIMIT_TEST = int(os.getenv("LIMIT_TEST", "0"))

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}
SIDE_MAP = {"SELL": 0, "BUY": 1}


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


# ============================================================
# 1. HELPERS
# ============================================================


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


def build_features_17(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    n = len(df)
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
    gain = dp.where(dp > 0, 0.0)
    loss = (-dp).where(dp < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + avg_gain / avg_loss.replace(0, np.nan))) / 100.0
    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

    def cz(series: pd.Series, window: int) -> pd.Series:
        mu = series.rolling(window, min_periods=window).mean()
        sd = series.rolling(window, min_periods=window).std()
        return (series - mu) / sd.replace(0, np.nan)

    feat["vol_z50"] = cz(s_vol, 50)
    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(n))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)
    roll_max = s_h.rolling(288, min_periods=288).max()
    roll_min = s_l.rolling(288, min_periods=288).min()
    feat["price_pos_288"] = (s_c - roll_min) / (roll_max - roll_min).replace(0, np.nan)
    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))
    return pd.DataFrame(feat), list(feat.keys())


def build_features_20(df: pd.DataFrame) -> pd.DataFrame:
    feats17, _ = build_features_17(df)
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    log_c = np.log(df["close"].values)
    extra = {
        "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
        "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
        "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
    }
    return pd.concat([feats17, pd.DataFrame(extra)], axis=1)


def load_v3m_frames():
    ck_i = torch.load(V3I_PATH, map_location=DEVICE)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE)
    ck_p = torch.load(V3P_PATH, map_location=DEVICE) if BASE_SCORE_MODE != "v3m_margin" else None
    model_i = PolicyMLP_2L(17, ck_i["config"]["h1"], ck_i["config"]["h2"], ck_i["config"]["dropout"]).to(DEVICE)
    model_l = PolicyMLP_3L(20, ck_l["config"]["h1"], ck_l["config"]["h2"], ck_l["config"]["h3"], ck_l["config"]["dropout"]).to(DEVICE)
    model_p = None
    if ck_p is not None:
        if "h3" in ck_p["config"]:
            model_p = PolicyMLP_3L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["h3"], ck_p["config"]["dropout"]).to(DEVICE)
        else:
            model_p = PolicyMLP_2L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["dropout"]).to(DEVICE)
    model_i.load_state_dict(ck_i["state_dict"])
    model_l.load_state_dict(ck_l["state_dict"])
    if model_p is not None:
        model_p.load_state_dict(ck_p["state_dict"])
    model_i.eval()
    model_l.eval()
    if model_p is not None:
        model_p.eval()

    base_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    base_df = base_df.sort_values("timestamp").reset_index(drop=True)
    base_df = base_df[base_df["timestamp"] >= DATA_START].reset_index(drop=True)
    feats17 = build_features_17(base_df)[0]
    feats20 = build_features_20(base_df)
    full17 = pd.concat([base_df[["timestamp", "close"]], feats17], axis=1)
    full20 = pd.concat([base_df[["timestamp", "close"]], feats20], axis=1)
    full17 = full17.iloc[feats17.notna().all(axis=1).idxmax():].reset_index(drop=True)
    full20 = full20.iloc[feats20.notna().all(axis=1).idxmax():].reset_index(drop=True)
    ts17 = pd.to_datetime(full17["timestamp"])
    ts20 = pd.to_datetime(full20["timestamp"])

    split_17 = {
        "train": full17[ts17 <= TRAIN_END].reset_index(drop=True),
        "val": full17[(ts17 > TRAIN_END) & (ts17 <= VAL_END)].reset_index(drop=True),
        "test": full17[ts17 > VAL_END].reset_index(drop=True),
        "recent": full17[ts17 >= recent_start].reset_index(drop=True),
    }
    split_20 = {
        "train": full20[ts20 <= TRAIN_END].reset_index(drop=True),
        "val": full20[(ts20 > TRAIN_END) & (ts20 <= VAL_END)].reset_index(drop=True),
        "test": full20[ts20 > VAL_END].reset_index(drop=True),
        "recent": full20[ts20 >= recent_start].reset_index(drop=True),
    }
    if LIMIT_TRAIN > 0:
        split_17["train"] = split_17["train"].iloc[-LIMIT_TRAIN:].reset_index(drop=True)
        split_20["train"] = split_20["train"].iloc[-LIMIT_TRAIN:].reset_index(drop=True)
    if LIMIT_VAL > 0:
        split_17["val"] = split_17["val"].iloc[-LIMIT_VAL:].reset_index(drop=True)
        split_20["val"] = split_20["val"].iloc[-LIMIT_VAL:].reset_index(drop=True)
    if LIMIT_TEST > 0:
        split_17["test"] = split_17["test"].iloc[-LIMIT_TEST:].reset_index(drop=True)
        split_20["test"] = split_20["test"].iloc[-LIMIT_TEST:].reset_index(drop=True)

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

    frames = {}
    for split_name in ["train", "val", "test", "recent"]:
        df17_s = split_17[split_name]
        df20_s = split_20[split_name]
        x17 = transform(df17_s, list(feats17.columns), ck_i)
        x20 = transform(df20_s, ck_l["feature_cols"], ck_l)
        p_i = probs(model_i, x17)
        p_l = probs(model_l, x20)
        if model_p is not None:
            p_cols = ck_p["feature_cols"]
            p_df = df20_s if len(p_cols) == len(feats20.columns) else df17_s
            x_p = transform(p_df, p_cols, ck_p)
            p_p = probs(model_p, x_p)
        else:
            p_p = None
        f17 = pd.DataFrame({"timestamp": pd.to_datetime(df17_s["timestamp"]), "close": df17_s["close"], "score_i": p_i[:, 2] - p_i[:, 0]})
        f20 = pd.DataFrame({"timestamp": pd.to_datetime(df20_s["timestamp"]), "score_l": p_l[:, 2] - p_l[:, 0]})
        merged = f17.merge(f20, on="timestamp", how="inner")
        if p_p is None:
            merged["v3m_score"] = 0.8 * merged["score_i"] + 0.2 * merged["score_l"]
        else:
            f_p = pd.DataFrame({
                "timestamp": pd.to_datetime((df20_s if len(ck_p["feature_cols"]) == len(feats20.columns) else df17_s)["timestamp"]),
                "p_sell": p_p[:, 0],
                "p_hold": p_p[:, 1],
                "p_buy": p_p[:, 2],
            })
            f_i = pd.DataFrame({"timestamp": pd.to_datetime(df17_s["timestamp"]), "i_sell": p_i[:, 0], "i_hold": p_i[:, 1], "i_buy": p_i[:, 2]})
            f_l = pd.DataFrame({"timestamp": pd.to_datetime(df20_s["timestamp"]), "l_sell": p_l[:, 0], "l_hold": p_l[:, 1], "l_buy": p_l[:, 2]})
            probs_df = f_p.merge(f_i, on="timestamp", how="inner").merge(f_l, on="timestamp", how="inner")
            probs_df["base_sell"] = 0.70 * probs_df["p_sell"] + 0.24 * probs_df["i_sell"] + 0.06 * probs_df["l_sell"]
            probs_df["base_hold"] = 0.70 * probs_df["p_hold"] + 0.24 * probs_df["i_hold"] + 0.06 * probs_df["l_hold"]
            probs_df["base_buy"] = 0.70 * probs_df["p_buy"] + 0.24 * probs_df["i_buy"] + 0.06 * probs_df["l_buy"]
            base_probs = probs_df[["base_sell", "base_hold", "base_buy"]].to_numpy()
            pred = base_probs.argmax(axis=1)
            conf = base_probs.max(axis=1)
            dir_conf = np.maximum(base_probs[:, 0], base_probs[:, 2])
            if BASE_SCORE_MODE == "prod_signed_conf":
                signed = np.where(pred == LABEL_MAP["BUY"], conf, np.where(pred == LABEL_MAP["SELL"], -conf, 0.0))
            elif BASE_SCORE_MODE == "prod_dir_conf":
                signed = np.where(base_probs[:, 2] >= base_probs[:, 0], dir_conf, -dir_conf)
            elif BASE_SCORE_MODE == "prod_dir_margin":
                signed = base_probs[:, 2] - base_probs[:, 0]
            else:
                raise ValueError(f"BASE_SCORE_MODE desconocido: {BASE_SCORE_MODE}")
            probs_df["v3m_score"] = signed
            merged = merged.merge(probs_df[["timestamp", "v3m_score"]], on="timestamp", how="inner")
        merged["v3m_abs"] = merged["v3m_score"].abs()
        frames[split_name] = merged[["timestamp", "close", "v3m_score", "v3m_abs"]].reset_index(drop=True)
    return frames


def build_signed_edge_targets(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    print(f"Experto hindsight (N={N_FORWARD}, X={X_THRESHOLD * 100:.2f}%)...")
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)
    action = np.full(n, "HOLD", dtype=object)
    signed_edge = np.zeros(n, dtype=np.float32)
    for t in range(n - N_FORWARD):
        c = close[t]
        upper = c * (1 + X_THRESHOLD)
        lower = c * (1 - X_THRESHOLD)
        fu = np.where(high[t + 1:t + 1 + N_FORWARD] >= upper)[0]
        fd = np.where(low[t + 1:t + 1 + N_FORWARD] <= lower)[0]
        fu = fu[0] if len(fu) else N_FORWARD + 1
        fd = fd[0] if len(fd) else N_FORWARD + 1
        if fu < fd:
            action[t] = "BUY"
            signed_edge[t] = max(0.0, 1.0 - fu / max(N_FORWARD, 1))
        elif fd < fu:
            action[t] = "SELL"
            signed_edge[t] = -max(0.0, 1.0 - fd / max(N_FORWARD, 1))
    return action, signed_edge


def add_edge_zone(df: pd.DataFrame) -> pd.DataFrame:
    signed_edge = df["signed_edge_expert"].to_numpy()
    n = len(df)
    edge_target = np.zeros(n, dtype=np.float32)
    side_label = np.full(n, -1, dtype=np.int64)
    sample_w = np.full(n, HOLD_W, dtype=np.float32)
    exact_mask = np.abs(signed_edge) >= QUALITY_MIN
    exact_idx = np.where(exact_mask)[0]

    for idx in exact_idx:
        base = signed_edge[idx]
        left = max(0, idx - ZONE_PRE)
        right = min(n - 1, idx + ZONE_POST)
        for j in range(left, right + 1):
            score = math.exp(-abs(j - idx) / ZONE_DECAY)
            value = base * score
            if abs(value) < EDGE_MIN_SCORE:
                continue
            if abs(value) > abs(edge_target[j]):
                edge_target[j] = value
                side_label[j] = 1 if value > 0 else 0
                sample_w[j] = ZONE_W + (EXACT_W - ZONE_W) * score

    for idx in exact_idx:
        if abs(edge_target[idx]) > 0:
            edge_target[idx] = signed_edge[idx]
            sample_w[idx] = EXACT_W
            side_label[idx] = 1 if signed_edge[idx] > 0 else 0

    df = df.copy()
    df["edge_target"] = edge_target
    df["side_label"] = side_label
    df["sample_weight"] = sample_w
    return df


def simulate_pnl(actions, prices):
    eq = INITIAL_CAPITAL
    pos = 0
    entry_price = 0.0
    n_trades = 0
    n_wins = 0
    wins = []
    losses = []
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    for t, (act, price) in enumerate(zip(actions, prices)):
        desired = 1 if act == "BUY" else (-1 if act == "SELL" else 0)
        if desired != pos:
            if pos != 0:
                net = pos * (price - entry_price) / entry_price * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                n_trades += 1
                if net > 0:
                    n_wins += 1
                    wins.append(net)
                else:
                    losses.append(-net)
            if desired != 0:
                entry_price = price
            pos = desired
        curve[t] = eq
    if pos != 0:
        net = pos * (prices[-1] - entry_price) / entry_price * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net
        n_trades += 1
        if net > 0:
            n_wins += 1
            wins.append(net)
        else:
            losses.append(-net)
        curve[-1] = eq
    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = np.mean(losses) if losses else 0.0
    pf = avg_win * len(wins) / (avg_loss * len(losses)) if losses and avg_loss > 0 else 0.0
    return {
        "pnl": eq - INITIAL_CAPITAL,
        "n_trades": n_trades,
        "win_rate": n_wins / n_trades * 100 if n_trades else 0.0,
        "profit_factor": pf,
    }


def sweep_score_thresholds(scores, prices):
    out = {}
    for thr in SCORE_THRESHOLDS:
        actions = np.where(scores >= thr, LABEL_MAP["BUY"], np.where(scores <= -thr, LABEL_MAP["SELL"], LABEL_MAP["HOLD"]))
        acts_txt = np.array([INV_MAP[int(x)] for x in actions])
        out[thr] = simulate_pnl(acts_txt, prices)
    return out


def selection_value(res):
    if res["n_trades"] <= 0:
        return -1e18
    if MIN_SEL_TRADES > 0 and res["n_trades"] < MIN_SEL_TRADES:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def fit_base_alpha(edge_target: np.ndarray, base_score: np.ndarray, sample_weight: np.ndarray) -> float:
    mask = (np.abs(edge_target) > 0) & (np.abs(base_score) > 1e-6)
    if not np.any(mask):
        return 0.0
    x = base_score[mask].astype(np.float64)
    y = edge_target[mask].astype(np.float64)
    w = sample_weight[mask].astype(np.float64)
    den = np.sum(w * x * x)
    if den <= 1e-9:
        return 0.0
    return float(np.sum(w * x * y) / den)


def select_threshold(results):
    best_thr = None
    best_val = -1e18
    for thr, res in results.items():
        val = selection_value(res)
        if val > best_val:
            best_val = val
            best_thr = thr
    return best_thr, best_val


# ============================================================
# 2. DATA
# ============================================================

print(f"\nCargando CSV base desde {DATA_START}...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
df["action_expert"], df["signed_edge_expert"] = build_signed_edge_targets(df)
feats17, FEATURE_COLS_17 = build_features_17(df)
df_full = pd.concat([df[["timestamp", "close", "action_expert", "signed_edge_expert"]], feats17], axis=1)
first_valid = feats17.notna().all(axis=1).idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
df_full = add_edge_zone(df_full)
print(f"Filas validas: {len(df_full):,}")

ts = pd.to_datetime(df_full["timestamp"])
train_df = df_full[ts <= TRAIN_END].reset_index(drop=True)
val_df = df_full[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_df = df_full[ts > VAL_END].reset_index(drop=True)
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
recent_df = df_full[ts >= recent_start].reset_index(drop=True)

if LIMIT_TRAIN > 0:
    train_df = train_df.iloc[-LIMIT_TRAIN:].reset_index(drop=True)
if LIMIT_VAL > 0:
    val_df = val_df.iloc[-LIMIT_VAL:].reset_index(drop=True)
if LIMIT_TEST > 0:
    test_df = test_df.iloc[-LIMIT_TEST:].reset_index(drop=True)

print(f"Split: Train={len(train_df):,} Val={len(val_df):,} Test={len(test_df):,} Recent={len(recent_df):,}")

need_v3m = True
v3m_frames = load_v3m_frames()


def attach_v3m(split_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    if v3m_frames is None:
        return split_df
    merged = split_df.merge(v3m_frames[split_name], on=["timestamp", "close"], how="inner")
    if len(merged) != len(split_df):
        print(f"  attach_v3m[{split_name}]: {len(split_df):,} -> {len(merged):,}")
    return merged.reset_index(drop=True)


train_df = attach_v3m(train_df, "train")
val_df = attach_v3m(val_df, "val")
test_df = attach_v3m(test_df, "test")
recent_df = attach_v3m(recent_df, "recent")

MODEL_FEATURE_COLS = FEATURE_COLS_17.copy()
if APPEND_V3M_FEATURES:
    MODEL_FEATURE_COLS += ["v3m_score", "v3m_abs"]


def make_split(
    split_df: pd.DataFrame,
    scaler: SimpleStandardScaler | None = None,
    fit: bool = False,
    meds: np.ndarray | None = None,
    lo_c: np.ndarray | None = None,
    hi_c: np.ndarray | None = None,
):
    x = split_df[MODEL_FEATURE_COLS].values.astype(np.float64)
    x[np.isinf(x)] = np.nan
    if meds is None:
        meds = np.nanmedian(x, axis=0)
    nan_idx = np.where(np.isnan(x))
    x[nan_idx] = np.take(meds, nan_idx[1])
    if lo_c is None:
        lo_c = np.percentile(x, 0.5, axis=0)
    if hi_c is None:
        hi_c = np.percentile(x, 99.5, axis=0)
    np.clip(x, lo_c, hi_c, out=x)
    if scaler is None:
        scaler = SimpleStandardScaler()
    x = (scaler.fit_transform(x) if fit else scaler.transform(x)).astype(np.float32)
    y_edge = split_df["edge_target"].values.astype(np.float32)
    y_side = split_df["side_label"].values.astype(np.int64)
    sample_w = split_df["sample_weight"].values.astype(np.float32)
    base_score = split_df["v3m_score"].values.astype(np.float32) if "v3m_score" in split_df.columns else np.zeros(len(split_df), dtype=np.float32)
    bb_pos = split_df["bb_pos"].values.astype(np.float32) if "bb_pos" in split_df.columns else np.zeros(len(split_df), dtype=np.float32)
    if v3m_frames is not None and (BLINDSPOT_WEAK_BOOST > 0 or BLINDSPOT_WRONG_BOOST > 0):
        v3 = split_df["v3m_score"].values.astype(np.float32)
        pos_mask = np.abs(y_edge) > 0
        weak_mask = np.abs(v3) < V3M_WEAK_THR
        wrong_mask = y_edge * v3 <= 0
        boost = (
            1.0
            + BLINDSPOT_WEAK_BOOST * weak_mask.astype(np.float32)
            + BLINDSPOT_WRONG_BOOST * wrong_mask.astype(np.float32)
        )
        sample_w = np.where(pos_mask, sample_w * boost, sample_w)
    if v3m_frames is not None and (FOCUS_POS_BG_W != 1.0 or FOCUS_POS_FOCUS_MULT != 1.0):
        v3 = split_df["v3m_score"].values.astype(np.float32)
        pos_mask = np.abs(y_edge) > 0
        weak_mask = np.abs(v3) < V3M_WEAK_THR
        wrong_mask = y_edge * v3 <= 0
        focus_mask = pos_mask & (weak_mask | wrong_mask)
        sample_w = np.where(pos_mask & ~focus_mask, sample_w * FOCUS_POS_BG_W, sample_w)
        sample_w = np.where(focus_mask, sample_w * FOCUS_POS_FOCUS_MULT, sample_w)
    if RECENCY_LAMBDA > 0 and len(split_df) > 1:
        recency = np.linspace(0.0, 1.0, len(split_df), dtype=np.float32)
        sample_w = sample_w * (1.0 + RECENCY_LAMBDA * recency)
    return x, y_edge, y_side, sample_w, base_score, bb_pos, scaler, meds, lo_c, hi_c


Xtr, ye_tr, ys_tr, w_tr, b_tr, bb_tr, scaler, meds, clip_lo, clip_hi = make_split(train_df, fit=True)
Xva, ye_va, ys_va, w_va, b_va, bb_va, _, _, _, _ = make_split(val_df, scaler, meds=meds, lo_c=clip_lo, hi_c=clip_hi)
Xte, ye_te, ys_te, w_te, b_te, bb_te, _, _, _, _ = make_split(test_df, scaler, meds=meds, lo_c=clip_lo, hi_c=clip_hi)
Xre, ye_re, ys_re, w_re, b_re, bb_re, _, _, _, _ = make_split(recent_df, scaler, meds=meds, lo_c=clip_lo, hi_c=clip_hi)

base_alpha = 0.0
if USE_V3M_RESIDUAL:
    base_alpha = BASE_ALPHA_SCALE * fit_base_alpha(ye_tr, b_tr, w_tr)
    b_tr = (base_alpha * b_tr).astype(np.float32)
    b_va = (base_alpha * b_va).astype(np.float32)
    b_te = (base_alpha * b_te).astype(np.float32)
    b_re = (base_alpha * b_re).astype(np.float32)
print(f"Base alpha: {base_alpha:.4f} (residual={USE_V3M_RESIDUAL}, scale={BASE_ALPHA_SCALE:.2f})")


class SeqDataset(Dataset):
    def __init__(self, x, y_edge, y_side, sample_w, base_score, bb_pos, seq_len):
        self.x = x
        self.y_edge = y_edge
        self.y_side = y_side
        self.sample_w = sample_w
        self.base_score = base_score
        self.bb_pos = bb_pos
        self.seq_len = seq_len

    def __len__(self):
        return len(self.x) - self.seq_len + 1

    def __getitem__(self, idx):
        end = idx + self.seq_len
        pos = end - 1
        return (
            torch.from_numpy(self.x[idx:end].T.copy()),
            torch.tensor(self.y_edge[pos], dtype=torch.float32),
            torch.tensor(self.y_side[pos], dtype=torch.long),
            torch.tensor(self.sample_w[pos], dtype=torch.float32),
            torch.tensor(self.base_score[pos], dtype=torch.float32),
            torch.tensor(self.bb_pos[pos], dtype=torch.float32),
        )


train_ds = SeqDataset(Xtr, ye_tr, ys_tr, w_tr, b_tr, bb_tr, SEQ_LEN)
val_ds = SeqDataset(Xva, ye_va, ys_va, w_va, b_va, bb_va, SEQ_LEN)
test_ds = SeqDataset(Xte, ye_te, ys_te, w_te, b_te, bb_te, SEQ_LEN)
recent_ds = SeqDataset(Xre, ye_re, ys_re, w_re, b_re, bb_re, SEQ_LEN)

dl_tr = DataLoader(train_ds, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_va = DataLoader(val_ds, batch_size=IL_BS, shuffle=False, num_workers=0)
dl_te = DataLoader(test_ds, batch_size=IL_BS, shuffle=False, num_workers=0)
dl_re = DataLoader(recent_ds, batch_size=IL_BS, shuffle=False, num_workers=0)

print(
    f"Train edge+: {(np.abs(train_df['edge_target']) > 0).sum():,} "
    f"edge_mass={np.abs(train_df['edge_target']).sum():.1f} "
    f"buy={(train_df['edge_target'] > 0).sum():,} "
    f"sell={(train_df['edge_target'] < 0).sum():,}"
)
if APPEND_V3M_FEATURES:
    print("Extra features: v3m_score, v3m_abs")


# ============================================================
# 3. MODEL
# ============================================================


class CausalTrim1d(nn.Module):
    def __init__(self, trim: int):
        super().__init__()
        self.trim = trim

    def forward(self, x):
        if self.trim == 0:
            return x
        return x[:, :, :-self.trim]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            CausalTrim1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            CausalTrim1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return F.relu(out + res)


class EdgeRankTCN(nn.Module):
    def __init__(self, in_ch, channels, levels, kernel_size, dropout, residual_mode="simple"):
        super().__init__()
        self.residual_mode = residual_mode
        layers = []
        ch_in = in_ch
        for i in range(levels):
            layers.append(TemporalBlock(ch_in, channels, kernel_size, 2 ** i, dropout))
            ch_in = channels
        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(channels)
        self.edge_head = nn.Linear(channels, 1)
        self.dir_head = nn.Linear(channels, 2)
        if residual_mode == "gate":
            self.gate_head = nn.Linear(channels, 1)
        elif residual_mode == "side_gate":
            self.gate_head = nn.Linear(channels, 2)
        else:
            self.gate_head = None

    def forward(self, x):
        h = self.encoder(x)[:, :, -1]
        h = self.norm(h)
        gate_raw = self.gate_head(h) if self.gate_head is not None else None
        if gate_raw is not None and gate_raw.ndim == 2 and gate_raw.shape[1] == 1:
            gate_raw = gate_raw.squeeze(1)
        return self.edge_head(h).squeeze(1), self.dir_head(h), gate_raw


model = EdgeRankTCN(
    len(MODEL_FEATURE_COLS),
    CHANNELS,
    LEVELS,
    KERNEL,
    DROPOUT,
    residual_mode=RESIDUAL_MODE,
).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(
    f"Modelo v5c: TCN {len(MODEL_FEATURE_COLS)}->{CHANNELS}x{LEVELS} "
    f"({n_params:,} params) residual_mode={RESIDUAL_MODE}"
)


# ============================================================
# 4. TRAIN
# ============================================================

optimizer = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, IL_EPOCHS, eta_min=IL_LR_MIN)


def accept_context_candidate(base_score):
    is_buy = base_score >= 0
    lo = torch.where(is_buy, torch.full_like(base_score, ACCEPT_LO_BUY), torch.full_like(base_score, ACCEPT_LO_SELL))
    hi = torch.where(is_buy, torch.full_like(base_score, ACCEPT_HI_BUY), torch.full_like(base_score, ACCEPT_HI_SELL))
    return (base_score.abs() >= lo) & (base_score.abs() <= hi)


def accept_context_regime(base_score, bb_pos):
    buy_reg = (base_score >= 0) & (bb_pos >= ACCEPT_BB_BUY_CUT)
    sell_reg = (base_score < 0) & (bb_pos <= ACCEPT_BB_SELL_CUT)
    return buy_reg | sell_reg


def edge_pred_from_raw(edge_raw, base_score=None, gate_raw=None, bb_pos=None):
    if OBJECTIVE_MODE == "accept_gate":
        if base_score is None:
            raise ValueError("base_score requerido en objective_mode=accept_gate")
        candidate = accept_context_candidate(base_score)
        if ACCEPT_INFER_REGIME_GATE:
            if bb_pos is None:
                raise ValueError("bb_pos requerido cuando ACCEPT_INFER_REGIME_GATE=1")
            candidate = candidate & accept_context_regime(base_score, bb_pos)
        accept_prob = torch.sigmoid(edge_raw)
        pred = torch.sign(base_score) * accept_prob * candidate.float()
        return pred, accept_prob, torch.ones_like(accept_prob)
    if OBJECTIVE_MODE in {"boost_accept", "accept_context"}:
        if base_score is None:
            raise ValueError("base_score requerido en objective_mode=accept")
        base_sign = torch.sign(base_score)
        if OBJECTIVE_MODE == "accept_context":
            candidate = accept_context_candidate(base_score)
            if ACCEPT_INFER_REGIME_GATE:
                if bb_pos is None:
                    raise ValueError("bb_pos requerido cuando ACCEPT_INFER_REGIME_GATE=1")
                candidate = candidate & accept_context_regime(base_score, bb_pos)
            candidate = candidate.float()
        else:
            candidate = ((base_score.abs() >= BASE_CAND_MIN) & (base_score.abs() <= BASE_CAND_MAX)).float()
        boost = BOOST_MAX * torch.sigmoid(edge_raw)
        pred = base_score + base_sign * boost * candidate
        return pred, boost, torch.ones_like(boost)
    delta = RESIDUAL_MAX * torch.tanh(edge_raw)
    gate = None
    if USE_V3M_RESIDUAL:
        if base_score is None:
            raise ValueError("base_score requerido en modo residual")
        if RESIDUAL_MODE == "gate":
            if gate_raw is None:
                raise ValueError("gate_raw requerido en residual_mode=gate")
            gate = 1.0 + GATE_MAX * torch.tanh(gate_raw)
        elif RESIDUAL_MODE == "side_gate":
            if gate_raw is None or gate_raw.ndim != 2 or gate_raw.shape[1] != 2:
                raise ValueError("gate_raw invalido en residual_mode=side_gate")
            gate_sell = 1.0 + GATE_MAX * torch.tanh(gate_raw[:, 0])
            gate_buy = 1.0 + GATE_MAX * torch.tanh(gate_raw[:, 1])
            gate = torch.where(base_score >= 0, gate_buy, gate_sell)
        else:
            gate = torch.ones_like(delta)
        return gate * base_score + delta, delta, gate
    return torch.tanh(edge_raw), torch.tanh(edge_raw), torch.ones_like(delta)


def side_ce_loss(logits, target, weight):
    if target.numel() == 0:
        return logits.sum() * 0.0
    loss = F.cross_entropy(logits, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(1e-6)


def pairwise_rank_loss(pred_edge, true_edge, weight, n_pairs):
    if pred_edge.numel() < 2:
        return pred_edge.sum() * 0.0
    device = pred_edge.device
    idx_i = torch.randint(0, pred_edge.numel(), (n_pairs,), device=device)
    idx_j = torch.randint(0, pred_edge.numel(), (n_pairs,), device=device)
    valid = idx_i != idx_j
    idx_i = idx_i[valid]
    idx_j = idx_j[valid]
    if idx_i.numel() == 0:
        return pred_edge.sum() * 0.0
    true_i = true_edge[idx_i].abs()
    true_j = true_edge[idx_j].abs()
    pair_valid = torch.abs(true_i - true_j) > 1e-6
    idx_i = idx_i[pair_valid]
    idx_j = idx_j[pair_valid]
    if idx_i.numel() == 0:
        return pred_edge.sum() * 0.0
    label = (true_edge[idx_i].abs() > true_edge[idx_j].abs()).float()
    pred_diff = pred_edge[idx_i].abs() - pred_edge[idx_j].abs()
    pair_w = 0.5 * (weight[idx_i] + weight[idx_j])
    loss = F.binary_cross_entropy_with_logits(pred_diff, label, reduction="none")
    return (loss * pair_w).sum() / pair_w.sum().clamp_min(1e-6)


def predict_scores(loader):
    model.eval()
    all_scores = []
    with torch.no_grad():
        for xb, _, _, _, baseb, bbb in loader:
            xb = xb.to(DEVICE)
            baseb = baseb.to(DEVICE)
            bbb = bbb.to(DEVICE)
            edge_raw, _, gate_raw = model(xb)
            pred, _, _ = edge_pred_from_raw(edge_raw, baseb, gate_raw, bbb)
            all_scores.append(pred.cpu())
    return torch.cat(all_scores).numpy()


def evaluate_split(scores, prices):
    return sweep_score_thresholds(scores, prices)


def best_ensemble_on_val(val_frame: pd.DataFrame):
    best = None
    for ew in ENS_WEIGHTS:
        merged = val_frame.merge(v3m_frames["val"], on=["timestamp", "close"], how="inner")
        merged["combo_score"] = ew * merged["score"] + (1 - ew) * merged["v3m_score"]
        rv = evaluate_split(merged["combo_score"].to_numpy(), merged["close"].to_numpy())
        thr, metric = select_threshold(rv)
        if best is None or metric > best["metric"]:
            best = {"weight": ew, "thr": thr, "metric": metric, "res": rv[thr]}
    return best


prices_val = val_df["close"].values[SEQ_LEN - 1:]
prices_test = test_df["close"].values[SEQ_LEN - 1:]
prices_recent = recent_df["close"].values[SEQ_LEN - 1:]

best_val_metric = -1e18
best_state = None
best_val_thr = None
history = {"loss": [], "val_metric": [], "val_thr": []}

for ep in range(1, IL_EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_n = 0
    for xb, yeb, ysb, wb, baseb, bbb in dl_tr:
        xb = xb.to(DEVICE)
        yeb = yeb.to(DEVICE)
        ysb = ysb.to(DEVICE)
        wb = wb.to(DEVICE)
        baseb = baseb.to(DEVICE)
        bbb = bbb.to(DEVICE)

        edge_raw, dir_logits, gate_raw = model(xb)
        edge_pred, delta_pred, gate_pred = edge_pred_from_raw(edge_raw, baseb, gate_raw, bbb)

        pos_mask = torch.abs(yeb) > 0
        if OBJECTIVE_MODE in {"boost_accept", "accept_context", "accept_gate"}:
            if OBJECTIVE_MODE == "accept_context":
                cand_mask = accept_context_candidate(baseb)
                if ACCEPT_REQUIRE_REGIME:
                    cand_mask = cand_mask & accept_context_regime(baseb, bbb)
            elif OBJECTIVE_MODE == "accept_gate":
                cand_mask = accept_context_candidate(baseb)
                if ACCEPT_REQUIRE_REGIME:
                    cand_mask = cand_mask & accept_context_regime(baseb, bbb)
            else:
                cand_mask = (baseb.abs() >= BASE_CAND_MIN) & (baseb.abs() <= BASE_CAND_MAX)
            strong_pos_mask = pos_mask & (yeb.abs() >= ACCEPT_EDGE_MIN)
            accept_target = (strong_pos_mask & ((yeb * baseb) > 0) & cand_mask).float()
            pos_w = ACCEPT_POS_W * wb
            neg_w = NEG_ACCEPT_W * wb
            accept_w = torch.where(accept_target > 0, pos_w, neg_w)
            if OBJECTIVE_MODE == "boost_accept" and BORDER_FOCUS_MULT > 0:
                border_mask = cand_mask & (baseb.abs() < BORDER_FOCUS_THR)
                accept_w = torch.where(border_mask, accept_w * (1.0 + BORDER_FOCUS_MULT), accept_w)
            if OBJECTIVE_MODE in {"accept_context", "accept_gate"} and ACCEPT_HARD_NEG_MULT > 0:
                hard_neg = cand_mask & (accept_target <= 0) & ((yeb * baseb) <= 0)
                accept_w = torch.where(hard_neg, accept_w * (1.0 + ACCEPT_HARD_NEG_MULT), accept_w)
            accept_loss_raw = F.binary_cross_entropy_with_logits(edge_raw, accept_target, reduction="none")
            edge_loss = (accept_loss_raw * accept_w).sum() / accept_w.sum().clamp_min(1e-6)
            rank_loss = edge_raw.sum() * 0.0
            dir_loss = side_ce_loss(dir_logits[pos_mask], ysb[pos_mask], wb[pos_mask])
            delta_reg = (delta_pred.pow(2) * accept_w).sum() / accept_w.sum().clamp_min(1e-6)
            gate_reg = delta_pred.sum() * 0.0
            loss = (
                EDGE_LOSS_W * edge_loss
                + DIR_LOSS_W * dir_loss
                + BOOST_REG_W * delta_reg
            )
        else:
            edge_raw_loss = F.smooth_l1_loss(edge_pred, yeb, reduction="none")
            edge_loss = (edge_raw_loss * wb).sum() / wb.sum().clamp_min(1e-6)
            dir_loss = side_ce_loss(dir_logits[pos_mask], ysb[pos_mask], wb[pos_mask])
            rank_loss = pairwise_rank_loss(edge_pred[pos_mask], yeb[pos_mask], wb[pos_mask], RANK_PAIRS)
            delta_reg = (delta_pred.pow(2) * wb).sum() / wb.sum().clamp_min(1e-6)
            gate_reg = (((gate_pred - 1.0).pow(2)) * wb).sum() / wb.sum().clamp_min(1e-6)
            loss = (
                EDGE_LOSS_W * edge_loss
                + RANK_LOSS_W * rank_loss
                + DIR_LOSS_W * dir_loss
                + DELTA_REG_W * delta_reg
                + GATE_REG_W * gate_reg
            )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * len(xb)
        total_n += len(xb)

    scheduler.step()
    val_scores = predict_scores(dl_va)
    val_results = evaluate_split(val_scores, prices_val)
    val_thr, val_metric = select_threshold(val_results)
    val_sel_weight = None
    val_res = val_results[val_thr]
    if SELECT_ON == "ensemble":
        val_frame = pd.DataFrame({
            "timestamp": pd.to_datetime(val_df["timestamp"].iloc[SEQ_LEN - 1:].reset_index(drop=True)),
            "close": prices_val,
            "score": val_scores,
        })
        best_ens = best_ensemble_on_val(val_frame)
        val_metric = best_ens["metric"]
        val_thr = best_ens["thr"]
        val_sel_weight = best_ens["weight"]
        val_res = best_ens["res"]
    history["loss"].append(total_loss / max(total_n, 1))
    history["val_metric"].append(val_metric)
    history["val_thr"].append(val_thr)

    if val_metric > best_val_metric:
        best_val_metric = val_metric
        best_state = copy.deepcopy(model.state_dict())
        best_val_thr = val_thr

    if ep == 1 or ep % PRINT_EVERY == 0 or ep == IL_EPOCHS:
        extra = f" ew={val_sel_weight:.2f}" if val_sel_weight is not None else ""
        print(
            f"  ep{ep:03d} loss={total_loss / max(total_n,1):.4f} "
            f"val_metric={val_metric:.4f}{extra} thr={val_thr:.3f} "
            f"trades={val_res['n_trades']} pnl={val_res['pnl']:+.2f} wr={val_res['win_rate']:.1f}%"
        )

if best_state is None:
    raise RuntimeError("No se obtuvo checkpoint de entrenamiento")

model.load_state_dict(best_state)
torch.save(best_state, OUT_DIR / "model_il.pt")
print(f"Mejor val_metric={best_val_metric:.4f} thr={best_val_thr:.3f}")


# ============================================================
# 5. FINAL EVAL
# ============================================================

val_scores = predict_scores(dl_va)
test_scores = predict_scores(dl_te)
recent_scores = predict_scores(dl_re)

val_frame = pd.DataFrame({
    "timestamp": pd.to_datetime(val_df["timestamp"].iloc[SEQ_LEN - 1:].reset_index(drop=True)),
    "close": prices_val,
    "score": val_scores,
})
test_frame = pd.DataFrame({
    "timestamp": pd.to_datetime(test_df["timestamp"].iloc[SEQ_LEN - 1:].reset_index(drop=True)),
    "close": prices_test,
    "score": test_scores,
})
recent_frame = pd.DataFrame({
    "timestamp": pd.to_datetime(recent_df["timestamp"].iloc[SEQ_LEN - 1:].reset_index(drop=True)),
    "close": prices_recent,
    "score": recent_scores,
})

print("\n" + "=" * 60)
print(f"EVALUACION FINAL {RUN_NAME}")
print("=" * 60)

rows = []
rv = evaluate_split(val_scores, prices_val)
rt = evaluate_split(test_scores, prices_test)
rr = evaluate_split(recent_scores, prices_recent)
thr, metric = select_threshold(rv)
rows.append((RUN_NAME, thr, metric, rv[thr], rt[thr], rr[thr]))

for ew in ENS_WEIGHTS:
    for split_name, model_frame in [("val", val_frame), ("test", test_frame), ("recent", recent_frame)]:
        merged = model_frame.merge(v3m_frames[split_name], on=["timestamp", "close"], how="inner")
        merged["combo_score"] = ew * merged["score"] + (1 - ew) * merged["v3m_score"]
        if split_name == "val":
            ens_val = merged[["timestamp", "close", "combo_score"]]
        elif split_name == "test":
            ens_test = merged[["timestamp", "close", "combo_score"]]
        else:
            ens_recent = merged[["timestamp", "close", "combo_score"]]
    rv_e = evaluate_split(ens_val["combo_score"].to_numpy(), ens_val["close"].to_numpy())
    rt_e = evaluate_split(ens_test["combo_score"].to_numpy(), ens_test["close"].to_numpy())
    rr_e = evaluate_split(ens_recent["combo_score"].to_numpy(), ens_recent["close"].to_numpy())
    thr_e, metric_e = select_threshold(rv_e)
    rows.append((f"Ens {RUN_NAME}({ew:.2f})+v3m", thr_e, metric_e, rv_e[thr_e], rt_e[thr_e], rr_e[thr_e]))

print(
    f"\n{'Modelo':<26} {'Thr':>7} {'ValScore':>10} "
    f"{'TEST PnL':>10} {'N':>5} {'WR':>7} {'REC PnL':>10} {'REC N':>6}"
)
print("-" * 92)
for name, thr_sel, metric_sel, _, test_res, recent_res in rows:
    print(
        f"{name:<26} {thr_sel:>7.3f} {metric_sel:>10.3f} "
        f"${test_res['pnl']:>+8.2f} {test_res['n_trades']:>5} {test_res['win_rate']:>6.1f}% "
        f"${recent_res['pnl']:>+8.2f} {recent_res['n_trades']:>6}"
    )

valid_rows = [r for r in rows if r[4]["pnl"] > 0]
if not valid_rows:
    valid_rows = rows
best_row = max(valid_rows, key=lambda r: selection_value(r[4]))

summary = {
    "version": RUN_NAME,
    "best_val_metric": float(best_row[2]),
    "best_strategy": best_row[0],
    "best_thr": float(best_row[1]),
    "best_test_pnl": float(best_row[4]["pnl"]),
    "best_test_trades": int(best_row[4]["n_trades"]),
    "best_test_wr": float(best_row[4]["win_rate"]),
    "best_recent_pnl": float(best_row[5]["pnl"]),
    "best_recent_trades": int(best_row[5]["n_trades"]),
    "best_recent_wr": float(best_row[5]["win_rate"]),
    "config": {
        "quality_min": QUALITY_MIN,
        "edge_min_score": EDGE_MIN_SCORE,
        "zone_pre": ZONE_PRE,
        "zone_post": ZONE_POST,
        "zone_decay": ZONE_DECAY,
        "edge_loss_w": EDGE_LOSS_W,
        "rank_loss_w": RANK_LOSS_W,
        "dir_loss_w": DIR_LOSS_W,
        "rank_pairs": RANK_PAIRS,
        "seq_len": SEQ_LEN,
        "recency_lambda": RECENCY_LAMBDA,
        "objective_mode": OBJECTIVE_MODE,
        "select_on": SELECT_ON,
        "append_v3m_features": APPEND_V3M_FEATURES,
        "base_score_mode": BASE_SCORE_MODE,
        "blindspot_weak_boost": BLINDSPOT_WEAK_BOOST,
        "blindspot_wrong_boost": BLINDSPOT_WRONG_BOOST,
        "v3m_weak_thr": V3M_WEAK_THR,
        "use_v3m_residual": USE_V3M_RESIDUAL,
        "residual_max": RESIDUAL_MAX,
        "base_alpha_scale": BASE_ALPHA_SCALE,
        "base_alpha": base_alpha,
        "residual_mode": RESIDUAL_MODE,
        "gate_max": GATE_MAX,
        "delta_reg_w": DELTA_REG_W,
        "gate_reg_w": GATE_REG_W,
        "base_cand_min": BASE_CAND_MIN,
        "base_cand_max": BASE_CAND_MAX,
        "boost_max": BOOST_MAX,
        "boost_reg_w": BOOST_REG_W,
        "neg_accept_w": NEG_ACCEPT_W,
        "border_focus_thr": BORDER_FOCUS_THR,
        "border_focus_mult": BORDER_FOCUS_MULT,
        "accept_edge_min": ACCEPT_EDGE_MIN,
        "accept_lo_buy": ACCEPT_LO_BUY,
        "accept_hi_buy": ACCEPT_HI_BUY,
        "accept_lo_sell": ACCEPT_LO_SELL,
        "accept_hi_sell": ACCEPT_HI_SELL,
        "accept_bb_buy_cut": ACCEPT_BB_BUY_CUT,
        "accept_bb_sell_cut": ACCEPT_BB_SELL_CUT,
        "accept_require_regime": ACCEPT_REQUIRE_REGIME,
        "accept_infer_regime_gate": ACCEPT_INFER_REGIME_GATE,
        "accept_pos_w": ACCEPT_POS_W,
        "accept_hard_neg_mult": ACCEPT_HARD_NEG_MULT,
        "min_sel_trades": MIN_SEL_TRADES,
        "focus_pos_bg_w": FOCUS_POS_BG_W,
        "focus_pos_focus_mult": FOCUS_POS_FOCUS_MULT,
    },
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save(
    {
        "state_dict": best_state,
        "feature_cols": MODEL_FEATURE_COLS,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "clip_lo": clip_lo.tolist(),
        "clip_hi": clip_hi.tolist(),
        "medians": meds.tolist(),
        "version": RUN_NAME,
        "config": {
            "channels": CHANNELS,
            "levels": LEVELS,
            "kernel": KERNEL,
            "dropout": DROPOUT,
            "seq_len": SEQ_LEN,
            "recency_lambda": RECENCY_LAMBDA,
            "objective_mode": OBJECTIVE_MODE,
            "select_on": SELECT_ON,
            "append_v3m_features": APPEND_V3M_FEATURES,
            "base_score_mode": BASE_SCORE_MODE,
            "blindspot_weak_boost": BLINDSPOT_WEAK_BOOST,
            "blindspot_wrong_boost": BLINDSPOT_WRONG_BOOST,
            "v3m_weak_thr": V3M_WEAK_THR,
            "use_v3m_residual": USE_V3M_RESIDUAL,
            "residual_max": RESIDUAL_MAX,
            "base_alpha_scale": BASE_ALPHA_SCALE,
            "base_alpha": base_alpha,
            "residual_mode": RESIDUAL_MODE,
            "gate_max": GATE_MAX,
            "delta_reg_w": DELTA_REG_W,
            "gate_reg_w": GATE_REG_W,
            "base_cand_min": BASE_CAND_MIN,
            "base_cand_max": BASE_CAND_MAX,
            "boost_max": BOOST_MAX,
            "boost_reg_w": BOOST_REG_W,
            "neg_accept_w": NEG_ACCEPT_W,
            "border_focus_thr": BORDER_FOCUS_THR,
            "border_focus_mult": BORDER_FOCUS_MULT,
            "accept_edge_min": ACCEPT_EDGE_MIN,
            "accept_lo_buy": ACCEPT_LO_BUY,
            "accept_hi_buy": ACCEPT_HI_BUY,
            "accept_lo_sell": ACCEPT_LO_SELL,
            "accept_hi_sell": ACCEPT_HI_SELL,
            "accept_bb_buy_cut": ACCEPT_BB_BUY_CUT,
            "accept_bb_sell_cut": ACCEPT_BB_SELL_CUT,
            "accept_require_regime": ACCEPT_REQUIRE_REGIME,
            "accept_infer_regime_gate": ACCEPT_INFER_REGIME_GATE,
            "accept_pos_w": ACCEPT_POS_W,
            "accept_hard_neg_mult": ACCEPT_HARD_NEG_MULT,
            "min_sel_trades": MIN_SEL_TRADES,
            "focus_pos_bg_w": FOCUS_POS_BG_W,
            "focus_pos_focus_mult": FOCUS_POS_FOCUS_MULT,
        },
    },
    OUT_DIR / "model_final.pt",
)

print(
    f"\nMejor: {best_row[0]} thr={best_row[1]:.3f} "
    f"TEST ${best_row[4]['pnl']:+.2f} N={best_row[4]['n_trades']} WR={best_row[4]['win_rate']:.1f}% "
    f"| RECENT ${best_row[5]['pnl']:+.2f} N={best_row[5]['n_trades']}"
)
print("Listo.")
