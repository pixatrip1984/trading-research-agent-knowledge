"""
Iteracion 5a: modelo jerarquico temporal

Hipotesis:
  Un clasificador 3-way BUY/SELL/HOLD comprime demasiado el objetivo del
  experto hindsight. v5a separa:

    1. tradeable_now  -> p_trade
    2. direction      -> p_side | trade

  y usa un encoder temporal causal pequeno (TCN) para dar memoria sin elevar
  mucho la latencia.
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
RUN_NAME = os.getenv("RUN_NAME", "v5a")
OUT_DIR = BASE_DIR / "imitation_results" / RUN_NAME
V3I_PATH = BASE_DIR / "imitation_results" / "v3i" / "model_final.pt"
V3L_PATH = BASE_DIR / "imitation_results" / "v3l" / "model_final.pt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START = os.getenv("DATA_START", "2022-01-01")
TRAIN_END = os.getenv("TRAIN_END", "2025-04-30")
VAL_END = os.getenv("VAL_END", "2025-10-31")

N_FORWARD = 24
X_THRESHOLD = 0.0090
SEQ_LEN = int(os.getenv("SEQ_LEN", "48"))

TRADE_PRE = int(os.getenv("TRADE_PRE", "4"))
TRADE_POST = int(os.getenv("TRADE_POST", "2"))
TRADE_DECAY = float(os.getenv("TRADE_DECAY", "3.0"))
TRADE_TARGET_MODE = os.getenv("TRADE_TARGET_MODE", "binary")
TRADE_MIN_QUALITY = float(os.getenv("TRADE_MIN_QUALITY", "0.0"))
TRADE_LABEL_MIN_SCORE = float(os.getenv("TRADE_LABEL_MIN_SCORE", "0.0"))
EXACT_W = float(os.getenv("EXACT_W", "2.4"))
ZONE_W = float(os.getenv("ZONE_W", "1.35"))
HOLD_W = float(os.getenv("HOLD_W", "0.95"))

CHANNELS = int(os.getenv("CHANNELS", "64"))
LEVELS = int(os.getenv("LEVELS", "3"))
KERNEL = int(os.getenv("KERNEL", "3"))
DROPOUT = float(os.getenv("DROPOUT", "0.10"))

IL_EPOCHS = int(os.getenv("IL_EPOCHS", "30"))
IL_BS = int(os.getenv("IL_BS", "256"))
IL_LR_MAX = float(os.getenv("IL_LR_MAX", "8e-4"))
IL_LR_MIN = float(os.getenv("IL_LR_MIN", "8e-5"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-5"))
TRADE_LOSS_W = float(os.getenv("TRADE_LOSS_W", "1.0"))
SIDE_LOSS_W = float(os.getenv("SIDE_LOSS_W", "1.15"))
SIDE_SMOOTH = float(os.getenv("SIDE_SMOOTH", "0.02"))
SIDE_MIN_ZONE_SCORE = float(os.getenv("SIDE_MIN_ZONE_SCORE", "0.0"))
QUALITY_LOSS_W = float(os.getenv("QUALITY_LOSS_W", "0.0"))
QUALITY_USE_IN_PROBS = int(os.getenv("QUALITY_USE_IN_PROBS", "0"))
QUALITY_POWER = float(os.getenv("QUALITY_POWER", "1.0"))
PRINT_EVERY = int(os.getenv("PRINT_EVERY", "2"))
TRADE_POS_WEIGHT_OVERRIDE = float(os.getenv("TRADE_POS_WEIGHT_OVERRIDE", "0"))

ENS_WEIGHTS = [0.10, 0.15, 0.20, 0.30]
CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.40, 0.61, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.61, 0.901, 0.005).tolist()]
)

FEE_TAKER = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0
MIN_TRADES_PF = 20

LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL = int(os.getenv("LIMIT_VAL", "0"))
LIMIT_TEST = int(os.getenv("LIMIT_TEST", "0"))

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ============================================================
# 1. FEATURES + EXPERTO BASE
# ============================================================

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}
SIDE_MAP = {"SELL": 0, "BUY": 1}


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


def macro_f1_score(y_true, y_pred, num_classes=3):
    f1s = []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1s.append(2 * precision * recall / (precision + recall + 1e-9))
    return float(np.mean(f1s))


def simple_classification_report(y_true, y_pred, target_names):
    lines = ["class      precision  recall  f1-score  support"]
    for cls, name in enumerate(target_names):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        support = int(np.sum(y_true == cls))
        lines.append(f"{name:<10} {precision:>9.4f} {recall:>7.4f} {f1:>9.4f} {support:>8d}")
    lines.append(f"macro_f1={macro_f1_score(y_true, y_pred, len(target_names)):.4f}")
    return "\n".join(lines)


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


def build_expert_actions(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    print(f"Experto hindsight (N={N_FORWARD}, X={X_THRESHOLD * 100:.2f}%)...")
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)
    action = np.full(n, "HOLD", dtype=object)
    quality = np.zeros(n, dtype=np.float32)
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
            quality[t] = max(0.0, 1.0 - fu / max(N_FORWARD, 1))
        elif fd < fu:
            action[t] = "SELL"
            quality[t] = max(0.0, 1.0 - fd / max(N_FORWARD, 1))
    return action, quality


def add_trade_zone(df: pd.DataFrame) -> pd.DataFrame:
    action = df["action_expert"].to_numpy()
    quality = df["quality_expert"].to_numpy()
    n = len(df)
    trade_label = np.zeros(n, dtype=np.float32)
    trade_target = np.zeros(n, dtype=np.float32)
    side_label = np.full(n, -1, dtype=np.int64)
    trade_weight = np.full(n, HOLD_W, dtype=np.float32)
    zone_score = np.zeros(n, dtype=np.float32)
    quality_label = np.zeros(n, dtype=np.float32)
    exact_mask = action != "HOLD"
    exact_idx = np.where(exact_mask)[0]

    for idx in exact_idx:
        if quality[idx] < TRADE_MIN_QUALITY:
            continue
        side = SIDE_MAP[action[idx]]
        left = max(0, idx - TRADE_PRE)
        right = min(n - 1, idx + TRADE_POST)
        for j in range(left, right + 1):
            dist = abs(j - idx)
            score = math.exp(-dist / TRADE_DECAY)
            assign_score = quality[idx] * score
            if assign_score < TRADE_LABEL_MIN_SCORE:
                continue
            if score > zone_score[j]:
                zone_score[j] = score
                trade_label[j] = 1.0
                trade_target[j] = assign_score if TRADE_TARGET_MODE == "quality_soft" else 1.0
                side_label[j] = side
                trade_weight[j] = ZONE_W + (EXACT_W - ZONE_W) * score
                quality_label[j] = quality[idx] * score

    for idx in exact_idx:
        if quality[idx] < TRADE_MIN_QUALITY:
            continue
        trade_weight[idx] = EXACT_W
        quality_label[idx] = quality[idx]
        if trade_label[idx] > 0:
            trade_target[idx] = quality[idx] if TRADE_TARGET_MODE == "quality_soft" else 1.0

    df = df.copy()
    df["trade_label"] = trade_label
    df["trade_target"] = trade_target
    df["side_label"] = side_label
    df["trade_weight"] = trade_weight
    df["zone_score"] = zone_score
    df["quality_label"] = quality_label
    return df


print(f"\nCargando CSV base desde {DATA_START}...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
df["action_expert"], df["quality_expert"] = build_expert_actions(df)
feats17, FEATURE_COLS_17 = build_features_17(df)
df_full = pd.concat([df[["timestamp", "close", "action_expert", "quality_expert"]], feats17], axis=1)
first_valid = feats17.notna().all(axis=1).idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
df_full = add_trade_zone(df_full)
print(f"Filas validas: {len(df_full):,}")


# ============================================================
# 2. SPLIT + PREP
# ============================================================

ts = pd.to_datetime(df_full["timestamp"])
train_df = df_full[ts <= TRAIN_END].reset_index(drop=True)
val_df = df_full[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_df = df_full[ts > VAL_END].reset_index(drop=True)

if LIMIT_TRAIN > 0:
    train_df = train_df.iloc[-LIMIT_TRAIN:].reset_index(drop=True)
if LIMIT_VAL > 0:
    val_df = val_df.iloc[-LIMIT_VAL:].reset_index(drop=True)
if LIMIT_TEST > 0:
    test_df = test_df.iloc[-LIMIT_TEST:].reset_index(drop=True)

print(f"Split: Train={len(train_df):,} Val={len(val_df):,} Test={len(test_df):,}")


def make_split(
    split_df: pd.DataFrame,
    scaler: SimpleStandardScaler | None = None,
    fit: bool = False,
    meds: np.ndarray | None = None,
    lo_c: np.ndarray | None = None,
    hi_c: np.ndarray | None = None,
):
    x = split_df[FEATURE_COLS_17].values.astype(np.float64)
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
    y3 = split_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    y_trade = split_df["trade_target"].values.astype(np.float32)
    y_side = split_df["side_label"].values.astype(np.int64)
    sample_w = split_df["trade_weight"].values.astype(np.float32)
    zone_score = split_df["zone_score"].values.astype(np.float32)
    y_quality = split_df["quality_label"].values.astype(np.float32)
    return x, y3, y_trade, y_side, sample_w, zone_score, y_quality, scaler, meds, lo_c, hi_c


Xtr, y3_tr, yt_tr, ys_tr, w_tr, z_tr, yq_tr, scaler, meds, clip_lo, clip_hi = make_split(train_df, fit=True)
Xva, y3_va, yt_va, ys_va, w_va, z_va, yq_va, _, _, _, _ = make_split(val_df, scaler, meds=meds, lo_c=clip_lo, hi_c=clip_hi)
Xte, y3_te, yt_te, ys_te, w_te, z_te, yq_te, _, _, _, _ = make_split(test_df, scaler, meds=meds, lo_c=clip_lo, hi_c=clip_hi)


class SeqDataset(Dataset):
    def __init__(self, x, y3, y_trade, y_side, sample_w, zone_score, y_quality, seq_len):
        self.x = x
        self.y3 = y3
        self.y_trade = y_trade
        self.y_side = y_side
        self.sample_w = sample_w
        self.zone_score = zone_score
        self.y_quality = y_quality
        self.seq_len = seq_len

    def __len__(self):
        return len(self.x) - self.seq_len + 1

    def __getitem__(self, idx):
        end = idx + self.seq_len
        seq = self.x[idx:end]
        pos = end - 1
        return (
            torch.from_numpy(seq.T.copy()),
            torch.tensor(self.y3[pos], dtype=torch.long),
            torch.tensor(self.y_trade[pos], dtype=torch.float32),
            torch.tensor(self.y_side[pos], dtype=torch.long),
            torch.tensor(self.sample_w[pos], dtype=torch.float32),
            torch.tensor(self.zone_score[pos], dtype=torch.float32),
            torch.tensor(self.y_quality[pos], dtype=torch.float32),
        )


train_ds = SeqDataset(Xtr, y3_tr, yt_tr, ys_tr, w_tr, z_tr, yq_tr, SEQ_LEN)
val_ds = SeqDataset(Xva, y3_va, yt_va, ys_va, w_va, z_va, yq_va, SEQ_LEN)
test_ds = SeqDataset(Xte, y3_te, yt_te, ys_te, w_te, z_te, yq_te, SEQ_LEN)

dl_tr = DataLoader(train_ds, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_va = DataLoader(val_ds, batch_size=IL_BS, shuffle=False, num_workers=0)
dl_te = DataLoader(test_ds, batch_size=IL_BS, shuffle=False, num_workers=0)

print(
    f"Train labels: exact={(train_df['action_expert'] != 'HOLD').sum():,} "
    f"zone+={int(train_df['trade_label'].sum()):,} "
    f"trade_mass={train_df['trade_target'].sum():.1f} "
    f"buy={(train_df['action_expert'] == 'BUY').sum():,} "
    f"sell={(train_df['action_expert'] == 'SELL').sum():,}"
)


# ============================================================
# 3. MODELO TCN JERARQUICO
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


class HierTCN(nn.Module):
    def __init__(self, in_ch, channels, levels, kernel_size, dropout):
        super().__init__()
        layers = []
        ch_in = in_ch
        for i in range(levels):
            dilation = 2 ** i
            layers.append(TemporalBlock(ch_in, channels, kernel_size, dilation, dropout))
            ch_in = channels
        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(channels)
        self.trade_head = nn.Linear(channels, 1)
        self.side_head = nn.Linear(channels, 2)
        self.quality_head = nn.Linear(channels, 1)

    def forward(self, x):
        h = self.encoder(x)[:, :, -1]
        h = self.norm(h)
        return self.trade_head(h).squeeze(1), self.side_head(h), self.quality_head(h).squeeze(1)


model = HierTCN(len(FEATURE_COLS_17), CHANNELS, LEVELS, KERNEL, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Modelo v5a: TCN {len(FEATURE_COLS_17)}->{CHANNELS}x{LEVELS} ({n_params:,} params)")


# ============================================================
# 4. TRAIN
# ============================================================

trade_pos = max(float(train_df["trade_label"].sum()), 1.0)
trade_neg = max(float(len(train_df) - trade_pos), 1.0)
trade_pos_weight_value = trade_neg / trade_pos
if TRADE_POS_WEIGHT_OVERRIDE > 0:
    trade_pos_weight_value = TRADE_POS_WEIGHT_OVERRIDE
trade_pos_weight = torch.tensor([trade_pos_weight_value], dtype=torch.float32, device=DEVICE)
print(f"Trade pos_weight={float(trade_pos_weight.item()):.2f}")

optimizer = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, IL_EPOCHS, eta_min=IL_LR_MIN)


def side_ce_loss(logits, target, weight):
    if target.numel() == 0:
        return logits.sum() * 0.0
    eps = SIDE_SMOOTH
    tgt = F.one_hot(target, num_classes=2).float()
    tgt = (1 - eps) * tgt + eps / 2.0
    loss = -(tgt * F.log_softmax(logits, dim=1)).sum(dim=1)
    return (loss * weight).sum() / weight.sum().clamp_min(1e-6)


def probs_from_outputs(trade_logits, side_logits, quality_logits):
    p_trade = torch.sigmoid(trade_logits)
    if QUALITY_USE_IN_PROBS:
        p_trade = p_trade * torch.sigmoid(quality_logits).pow(QUALITY_POWER)
    p_side = F.softmax(side_logits, dim=1)
    p_sell = p_trade * p_side[:, 0]
    p_buy = p_trade * p_side[:, 1]
    p_hold = 1.0 - p_trade
    probs = torch.stack([p_sell, p_hold, p_buy], dim=1)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return probs


def evaluate_loader(loader):
    model.eval()
    all_probs = []
    all_true = []
    with torch.no_grad():
        for xb, y3b, _, _, _, _, _ in loader:
            xb = xb.to(DEVICE)
            trade_logits, side_logits, quality_logits = model(xb)
            probs = probs_from_outputs(trade_logits, side_logits, quality_logits)
            all_probs.append(probs.cpu())
            all_true.append(y3b)
    probs = torch.cat(all_probs).numpy()
    true = torch.cat(all_true).numpy()
    pred = probs.argmax(1)
    f1 = macro_f1_score(true, pred, num_classes=3)
    return probs, true, pred, f1


best_f1 = -1.0
best_state = None
hist = {"loss": [], "val_f1": []}

for ep in range(1, IL_EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_n = 0
    for xb, _, ytb, ysb, wb, zb, yqb in dl_tr:
        xb = xb.to(DEVICE)
        ytb = ytb.to(DEVICE)
        ysb = ysb.to(DEVICE)
        wb = wb.to(DEVICE)
        zb = zb.to(DEVICE)
        yqb = yqb.to(DEVICE)
        trade_logits, side_logits, quality_logits = model(xb)
        bce_raw = F.binary_cross_entropy_with_logits(
            trade_logits,
            ytb,
            pos_weight=trade_pos_weight,
            reduction="none",
        )
        trade_loss = (bce_raw * wb).sum() / wb.sum().clamp_min(1e-6)
        pos_mask = (ytb > 0.5) & (zb >= SIDE_MIN_ZONE_SCORE)
        side_loss = side_ce_loss(side_logits[pos_mask], ysb[pos_mask], wb[pos_mask])
        quality_raw = F.binary_cross_entropy_with_logits(
            quality_logits,
            yqb,
            reduction="none",
        )
        quality_loss = (quality_raw * wb).sum() / wb.sum().clamp_min(1e-6)
        loss = TRADE_LOSS_W * trade_loss + SIDE_LOSS_W * side_loss + QUALITY_LOSS_W * quality_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(xb)
        total_n += len(xb)
    scheduler.step()
    _, _, _, val_f1 = evaluate_loader(dl_va)
    hist["loss"].append(total_loss / max(total_n, 1))
    hist["val_f1"].append(val_f1)
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = copy.deepcopy(model.state_dict())
    if ep == 1 or ep % PRINT_EVERY == 0 or ep == IL_EPOCHS:
        print(f"  ep{ep:03d} loss={total_loss / max(total_n,1):.4f} val_f1={val_f1:.4f}")

if best_state is None:
    raise RuntimeError("No se obtuvo checkpoint de entrenamiento")

model.load_state_dict(best_state)
torch.save(best_state, OUT_DIR / "model_il.pt")
print(f"Mejor val_f1={best_f1:.4f}")


# ============================================================
# 5. BACKTEST UTILS
# ============================================================


def simulate_pnl(acts, prices):
    eq = INITIAL_CAPITAL
    pos = 0
    entry_price = 0.0
    n_trades = 0
    n_wins = 0
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    wins = []
    losses = []
    for t, (act, price) in enumerate(zip(acts, prices)):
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
    peak = np.maximum.accumulate(curve)
    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = np.mean(losses) if losses else 0.0
    pf = avg_win * len(wins) / (avg_loss * len(losses)) if losses and avg_loss > 0 else 0.0
    return {
        "pnl": eq - INITIAL_CAPITAL,
        "n_trades": n_trades,
        "win_rate": n_wins / n_trades * 100 if n_trades > 0 else 0.0,
        "max_dd": ((curve - peak) / (peak + 1e-9)).min() * 100,
        "profit_factor": pf,
        "curve": curve,
    }


def sweep_thresholds(probs, prices):
    out = {}
    for thr in CONF_THRESHOLDS:
        pred = probs.argmax(1)
        if thr > 0:
            pred = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], pred)
        acts = np.array([INV_MAP[p] for p in pred])
        out[thr] = simulate_pnl(acts, prices)
    return out


def select_threshold(results, criterion="pf"):
    best_thr = None
    best_val = -1e18
    for thr, res in results.items():
        if thr == 0.0:
            continue
        if criterion == "pf":
            value = res["profit_factor"] if res["n_trades"] >= MIN_TRADES_PF else -1e12
        elif criterion == "wr":
            value = res["win_rate"] if (res["n_trades"] >= 15 and res["pnl"] > 0) else -1e12
        else:
            value = res["pnl"]
        if value > best_val:
            best_val = value
            best_thr = thr
    return best_thr, best_val


prices_val = val_df["close"].values[SEQ_LEN - 1:]
prices_test = test_df["close"].values[SEQ_LEN - 1:]
expert_val = val_df["action_expert"].values[SEQ_LEN - 1:]
expert_test = test_df["action_expert"].values[SEQ_LEN - 1:]

val_probs, val_true, val_pred, _ = evaluate_loader(dl_va)
test_probs, test_true, test_pred, _ = evaluate_loader(dl_te)
print(simple_classification_report(val_true, val_pred, target_names=["SELL", "HOLD", "BUY"]))


# ============================================================
# 6. ENSEMBLE v3m
# ============================================================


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


def load_v3m_probs():
    ck_i = torch.load(V3I_PATH, map_location=DEVICE)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE)
    model_i = PolicyMLP_2L(17, ck_i["config"]["h1"], ck_i["config"]["h2"], ck_i["config"]["dropout"]).to(DEVICE)
    model_l = PolicyMLP_3L(20, ck_l["config"]["h1"], ck_l["config"]["h2"], ck_l["config"]["h3"], ck_l["config"]["dropout"]).to(DEVICE)
    model_i.load_state_dict(ck_i["state_dict"])
    model_l.load_state_dict(ck_l["state_dict"])
    model_i.eval()
    model_l.eval()

    base_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    base_df = base_df.sort_values("timestamp").reset_index(drop=True)
    base_df = base_df[base_df["timestamp"] >= "2023-01-01"].reset_index(drop=True)
    feats17 = build_features_17(base_df)[0]
    feats20 = build_features_20(base_df)
    full17 = pd.concat([base_df[["timestamp", "close"]], feats17], axis=1)
    full20 = pd.concat([base_df[["timestamp", "close"]], feats20], axis=1)
    full17 = full17.iloc[feats17.notna().all(axis=1).idxmax():].reset_index(drop=True)
    full20 = full20.iloc[feats20.notna().all(axis=1).idxmax():].reset_index(drop=True)
    ts17 = pd.to_datetime(full17["timestamp"])
    ts20 = pd.to_datetime(full20["timestamp"])
    val17 = full17[(ts17 > TRAIN_END) & (ts17 <= VAL_END)].reset_index(drop=True)
    test17 = full17[ts17 > VAL_END].reset_index(drop=True)
    val20 = full20[(ts20 > TRAIN_END) & (ts20 <= VAL_END)].reset_index(drop=True)
    test20 = full20[ts20 > VAL_END].reset_index(drop=True)

    if LIMIT_VAL > 0:
        val17 = val17.iloc[-LIMIT_VAL:].reset_index(drop=True)
        val20 = val20.iloc[-LIMIT_VAL:].reset_index(drop=True)
    if LIMIT_TEST > 0:
        test17 = test17.iloc[-LIMIT_TEST:].reset_index(drop=True)
        test20 = test20.iloc[-LIMIT_TEST:].reset_index(drop=True)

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

    xva17 = transform(val17, list(feats17.columns), ck_i)
    xte17 = transform(test17, list(feats17.columns), ck_i)
    xva20 = transform(val20, ck_l["feature_cols"], ck_l)
    xte20 = transform(test20, ck_l["feature_cols"], ck_l)

    def probs(model_, x):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 1024):
                xb = torch.tensor(x[i:i + 1024], device=DEVICE)
                out.append(torch.softmax(model_(xb), dim=1).cpu())
        return torch.cat(out).numpy()

    p_i_val = probs(model_i, xva17)
    p_i_test = probs(model_i, xte17)
    p_l_val = probs(model_l, xva20)
    p_l_test = probs(model_l, xte20)
    return 0.8 * p_i_val + 0.2 * p_l_val, 0.8 * p_i_test + 0.2 * p_l_test


ens_val, ens_test = load_v3m_probs()
ens_val = ens_val[SEQ_LEN - 1:]
ens_test = ens_test[SEQ_LEN - 1:]


# ============================================================
# 7. EVALUACION FINAL
# ============================================================

print("\n" + "=" * 60)
print(f"EVALUACION FINAL {RUN_NAME}")
print("=" * 60)

res_val = sweep_thresholds(val_probs, prices_val)
res_test = sweep_thresholds(test_probs, prices_test)
exp_val = simulate_pnl(expert_val, prices_val)
exp_test = simulate_pnl(expert_test, prices_test)

print(
    f"Experto  VAL ${exp_val['pnl']:+.2f} WR={exp_val['win_rate']:.1f}% | "
    f"TEST ${exp_test['pnl']:+.2f} WR={exp_test['win_rate']:.1f}%"
)

rows = []
for crit in ["pf", "wr"]:
    thr, _ = select_threshold(res_val, crit)
    if thr is None:
        continue
    rows.append((RUN_NAME, crit, thr, res_val[thr], res_test[thr]))

for ew in ENS_WEIGHTS:
    pva = ew * val_probs + (1 - ew) * ens_val
    pte = ew * test_probs + (1 - ew) * ens_test
    rv = sweep_thresholds(pva, prices_val)
    rt = sweep_thresholds(pte, prices_test)
    for crit in ["pf", "wr"]:
        thr, _ = select_threshold(rv, crit)
        if thr is None:
            continue
        rows.append((f"Ens {RUN_NAME}({ew:.2f})+v3m", crit, thr, rv[thr], rt[thr]))

print(f"\n{'Modelo':<24} {'Crit':>4} {'Thr':>7} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-" * 86)
for name, crit, thr, rv, rt in rows:
    print(
        f"{name:<24} {crit:>4} {thr:>7.3f} "
        f"${rv['pnl']:>+8.2f} ${rt['pnl']:>+8.2f} "
        f"{rt['n_trades']:>6} {rt['win_rate']:>6.1f}% {rt['profit_factor']:>5.2f}"
    )

valid_rows = [r for r in rows if r[4]["n_trades"] > 0 and r[4]["pnl"] > 0]
if not valid_rows:
    valid_rows = rows
best_wr = max(valid_rows, key=lambda r: r[4]["win_rate"])
best_pnl = max(valid_rows, key=lambda r: r[4]["pnl"])

summary = {
    "version": RUN_NAME,
    "seq_len": SEQ_LEN,
    "trade_pre": TRADE_PRE,
    "trade_post": TRADE_POST,
    "best_val_f1": float(best_f1),
    "best_wr_strategy": best_wr[0],
    "best_wr_thr": float(best_wr[2]),
    "best_wr_test": float(best_wr[4]["win_rate"]),
    "best_wr_pnl": float(best_wr[4]["pnl"]),
    "best_pnl_strategy": best_pnl[0],
    "best_pnl_thr": float(best_pnl[2]),
    "best_pnl_test": float(best_pnl[4]["pnl"]),
    "best_pnl_wr": float(best_pnl[4]["win_rate"]),
    "expert_test_pnl": float(exp_test["pnl"]),
    "expert_test_wr": float(exp_test["win_rate"]),
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save(
    {
        "state_dict": best_state,
        "feature_cols": FEATURE_COLS_17,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "clip_lo": clip_lo.tolist(),
        "clip_hi": clip_hi.tolist(),
        "medians": meds.tolist(),
        "label_map": LABEL_MAP,
        "version": RUN_NAME,
        "run_name": RUN_NAME,
        "config": {
            "channels": CHANNELS,
            "levels": LEVELS,
            "kernel": KERNEL,
            "dropout": DROPOUT,
            "seq_len": SEQ_LEN,
            "trade_pre": TRADE_PRE,
            "trade_post": TRADE_POST,
            "trade_target_mode": TRADE_TARGET_MODE,
            "trade_min_quality": TRADE_MIN_QUALITY,
            "trade_label_min_score": TRADE_LABEL_MIN_SCORE,
            "trade_pos_weight": float(trade_pos_weight.item()),
            "side_min_zone_score": SIDE_MIN_ZONE_SCORE,
            "quality_loss_w": QUALITY_LOSS_W,
            "quality_use_in_probs": QUALITY_USE_IN_PROBS,
            "quality_power": QUALITY_POWER,
        },
    },
    OUT_DIR / "model_final.pt",
)

print(f"\nMejor WR:  {best_wr[0]} thr={best_wr[2]:.3f} WR={best_wr[4]['win_rate']:.1f}% PnL=${best_wr[4]['pnl']:+.2f}")
print(f"Mejor PnL: {best_pnl[0]} thr={best_pnl[2]:.3f} WR={best_pnl[4]['win_rate']:.1f}% PnL=${best_pnl[4]['pnl']:+.2f}")
print("Listo.")
