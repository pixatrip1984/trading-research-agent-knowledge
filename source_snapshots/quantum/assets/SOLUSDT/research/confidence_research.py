"""
confidence_research.py — Diagnóstico de confianza y calibración del ensemble actual.

Objetivo:
  1. Medir si el ensemble v3p(0.7)+v3m está mal calibrado.
  2. Ver si una temperatura escalar mejora cobertura útil.
  3. Separar "pocos trades por threshold" de "poca separación real de confianza".
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


CSV_PATH = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
V3P_PATH = Path("/home/dell/space/quantum/imitation_results/v3p/model_final.pt")
V3I_PATH = Path("/home/dell/space/quantum/imitation_results/v3i/model_final.pt")
V3L_PATH = Path("/home/dell/space/quantum/imitation_results/v3l/model_final.pt")

DATA_START_V3P = "2022-01-01"
DATA_START_V3I = "2023-01-01"
TRAIN_END = "2025-04-30"
VAL_END = "2025-10-31"

INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0
FEE_TAKER = 0.00055
MIN_TRADES_PF = 20
DEVICE = "cpu"

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}
CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.60, 0.905, 0.005).tolist()]
)
TEMP_GRID = [round(t, 2) for t in np.arange(0.60, 1.41, 0.05)]
N_FORWARD = 24
X_THRESHOLD = 0.0090


class PolicyMLP2L(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class PolicyMLP3L(nn.Module):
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


def build_features_17(df_in):
    df = df_in.copy().reset_index(drop=True)
    n = len(df)
    log_c = np.log(df["close"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    ts_dt = pd.to_datetime(df["timestamp"])

    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()

    dp = s_c.diff()
    gains = dp.where(dp > 0, 0.0)
    losses = (-dp).where(dp < 0, 0.0)
    avg_g = gains.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_l = losses.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))) / 100.0

    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

    mu = s_vol.rolling(50, min_periods=50).mean()
    sd = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu) / sd.replace(0, np.nan)

    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(n))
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

    fc = list(feat.keys())
    feats_df = pd.DataFrame(feat)
    out = pd.concat([df[["timestamp", "close"]], feats_df], axis=1)
    first_valid = feats_df.notna().all(axis=1).idxmax()
    return out.iloc[first_valid:].reset_index(drop=True), fc


def build_features_20(df_in):
    df = df_in.copy().reset_index(drop=True)
    base_df, fc17 = build_features_17(df)
    df = df.iloc[len(df) - len(base_df):].reset_index(drop=True)

    log_c = np.log(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_c = pd.Series(df["close"].values)

    extra = {
        "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
        "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
        "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
    }
    extra_df = pd.DataFrame(extra)
    first_valid = extra_df.notna().all(axis=1).idxmax()
    base_df = base_df.iloc[first_valid:].reset_index(drop=True)
    extra_df = extra_df.iloc[first_valid:].reset_index(drop=True)
    return pd.concat([base_df, extra_df], axis=1), fc17 + list(extra.keys())


def add_expert_labels(df):
    df = df.copy()
    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    action = np.full(n, "HOLD", dtype=object)
    for t in range(n - N_FORWARD):
        c = close[t]
        upper = c * (1 + X_THRESHOLD)
        lower = c * (1 - X_THRESHOLD)
        future_highs = high[t + 1:t + 1 + N_FORWARD]
        future_lows = low[t + 1:t + 1 + N_FORWARD]
        up = np.where(future_highs >= upper)[0]
        dn = np.where(future_lows <= lower)[0]
        fu = up[0] if len(up) else N_FORWARD + 1
        fd = dn[0] if len(dn) else N_FORWARD + 1
        if fu < fd:
            action[t] = "BUY"
        elif fd < fu:
            action[t] = "SELL"
    df["action_expert"] = action
    return df


def apply_norm(x, med, lo, hi, mean, scale):
    x = x.astype(np.float64).copy()
    x[np.isinf(x)] = np.nan
    nans = np.where(np.isnan(x))
    x[nans] = np.take(med, nans[1])
    np.clip(x, lo, hi, out=x)
    return ((x - mean) / scale).astype(np.float32)


def simulate_pnl(actions, prices):
    eq = INITIAL_CAPITAL
    pos = 0
    entry = 0.0
    n_trades = 0
    n_wins = 0
    wins = []
    losses = []

    for action, price in zip(actions, prices):
        desired = 1 if action == "BUY" else (-1 if action == "SELL" else 0)
        if desired != pos:
            if pos != 0:
                net = pos * (price - entry) / entry * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                n_trades += 1
                if net > 0:
                    n_wins += 1
                    wins.append(abs(net))
                else:
                    losses.append(abs(net))
            if desired != 0:
                entry = price
            pos = desired

    if pos != 0:
        net = pos * (prices[-1] - entry) / entry * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net
        n_trades += 1
        if net > 0:
            n_wins += 1
            wins.append(abs(net))
        else:
            losses.append(abs(net))

    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = np.mean(losses) if losses else 0.0
    pf = avg_win * len(wins) / (avg_loss * len(losses)) if losses and avg_loss > 0 else 0.0
    return {
        "pnl": eq - INITIAL_CAPITAL,
        "n_trades": n_trades,
        "win_rate": n_wins / n_trades * 100 if n_trades else 0.0,
        "profit_factor": pf,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
    }


def get_probs(model, x):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32))
        return F.softmax(logits, dim=1).numpy()


def sweep_thresholds(probs, prices):
    out = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        acts = [INV_MAP[p] for p in preds]
        out[thr] = simulate_pnl(acts, prices)
    return out


def select_threshold(results, criterion="pf"):
    best_thr = None
    best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0:
            continue
        if criterion == "pf":
            val = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        else:
            val = r["pnl"]
        if val > best_val:
            best_val = val
            best_thr = thr
    return best_thr, best_val


def select_tradeable_threshold(results, min_wr=70.0):
    best_thr = None
    best_n = -1
    for thr, r in results.items():
        if thr == 0.0:
            continue
        if r["win_rate"] >= min_wr and r["pnl"] > 0 and r["n_trades"] > best_n:
            best_n = r["n_trades"]
            best_thr = thr
    return best_thr


def nll_score(probs, y):
    p = np.clip(probs[np.arange(len(y)), y], 1e-9, 1.0)
    return float(-np.log(p).mean())


def ece_score(probs, y, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()
        ece += (mask.mean()) * abs(acc - avg_conf)
    return float(ece)


def temp_scale_probs(probs, temperature):
    if abs(temperature - 1.0) < 1e-9:
        return probs
    logits = np.log(np.clip(probs, 1e-9, 1.0))
    logits = logits / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def calibration_table(probs, y, title):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y)
    print("\n" + title)
    print(f"{'Bin':>11} {'N':>8} {'Acc':>8} {'Conf':>8} {'Gap':>8}")
    for lo, hi in [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80), (0.80, 0.90)]:
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean() * 100
        avg_conf = conf[mask].mean() * 100
        print(f"  [{lo:.2f},{hi:.2f}) {mask.sum():>8,} {acc:>7.1f}% {avg_conf:>7.1f}% {acc-avg_conf:>+7.1f}")


print("Cargando datos...")
df_raw = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

df_2022 = add_expert_labels(df_raw[df_raw["timestamp"] >= DATA_START_V3P].reset_index(drop=True))
feat22, fc17_22 = build_features_17(df_2022)
feat22["action_expert"] = df_2022.iloc[len(df_2022) - len(feat22):]["action_expert"].reset_index(drop=True)
ts22 = pd.to_datetime(feat22["timestamp"])
val22 = feat22[(ts22 > TRAIN_END) & (ts22 <= VAL_END)].reset_index(drop=True)
test22 = feat22[ts22 > VAL_END].reset_index(drop=True)

df_2023 = df_raw[df_raw["timestamp"] >= DATA_START_V3I].reset_index(drop=True)
feat23_17, _ = build_features_17(df_2023)
feat23_20, _ = build_features_20(df_2023)
ts23_17 = pd.to_datetime(feat23_17["timestamp"])
ts23_20 = pd.to_datetime(feat23_20["timestamp"])
val23_17 = feat23_17[(ts23_17 > TRAIN_END) & (ts23_17 <= VAL_END)].reset_index(drop=True)
test23_17 = feat23_17[ts23_17 > VAL_END].reset_index(drop=True)
val23_20 = feat23_20[(ts23_20 > TRAIN_END) & (ts23_20 <= VAL_END)].reset_index(drop=True)
test23_20 = feat23_20[ts23_20 > VAL_END].reset_index(drop=True)

prices_val = val22["close"].values
prices_test = test22["close"].values
print(f"  VAL: {len(prices_val):,} barras | TEST: {len(prices_test):,} barras")

print("Cargando modelos...")
ck_p = torch.load(V3P_PATH, map_location=DEVICE)
ck_i = torch.load(V3I_PATH, map_location=DEVICE)
ck_l = torch.load(V3L_PATH, map_location=DEVICE)

xva_p = apply_norm(val22[ck_p["feature_cols"]].values, np.array(ck_p["medians"]), np.array(ck_p["clip_lo"]), np.array(ck_p["clip_hi"]), np.array(ck_p["scaler_mean"]), np.array(ck_p["scaler_scale"]))
xte_p = apply_norm(test22[ck_p["feature_cols"]].values, np.array(ck_p["medians"]), np.array(ck_p["clip_lo"]), np.array(ck_p["clip_hi"]), np.array(ck_p["scaler_mean"]), np.array(ck_p["scaler_scale"]))
xva_i = apply_norm(val23_17[ck_i["feature_cols"]].values, np.array(ck_i["medians"]), np.array(ck_i["clip_lo"]), np.array(ck_i["clip_hi"]), np.array(ck_i["scaler_mean"]), np.array(ck_i["scaler_scale"]))
xte_i = apply_norm(test23_17[ck_i["feature_cols"]].values, np.array(ck_i["medians"]), np.array(ck_i["clip_lo"]), np.array(ck_i["clip_hi"]), np.array(ck_i["scaler_mean"]), np.array(ck_i["scaler_scale"]))
xva_l = apply_norm(val23_20[ck_l["feature_cols"]].values, np.array(ck_l["medians"]), np.array(ck_l["clip_lo"]), np.array(ck_l["clip_hi"]), np.array(ck_l["scaler_mean"]), np.array(ck_l["scaler_scale"]))
xte_l = apply_norm(test23_20[ck_l["feature_cols"]].values, np.array(ck_l["medians"]), np.array(ck_l["clip_lo"]), np.array(ck_l["clip_hi"]), np.array(ck_l["scaler_mean"]), np.array(ck_l["scaler_scale"]))

m_p = PolicyMLP2L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["dropout"])
m_i = PolicyMLP2L(len(ck_i["feature_cols"]), ck_i["config"]["h1"], ck_i["config"]["h2"], ck_i["config"]["dropout"])
m_l = PolicyMLP3L(len(ck_l["feature_cols"]), ck_l["config"]["h1"], ck_l["config"]["h2"], ck_l["config"]["h3"], ck_l["config"]["dropout"])
m_p.load_state_dict(ck_p["state_dict"])
m_i.load_state_dict(ck_i["state_dict"])
m_l.load_state_dict(ck_l["state_dict"])

pv_ens = 0.70 * get_probs(m_p, xva_p) + 0.24 * get_probs(m_i, xva_i) + 0.06 * get_probs(m_l, xva_l)
pt_ens = 0.70 * get_probs(m_p, xte_p) + 0.24 * get_probs(m_i, xte_i) + 0.06 * get_probs(m_l, xte_l)

y_val = val22["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_test = test22["action_expert"].map(LABEL_MAP).values.astype(np.int64)

print("\n" + "=" * 72)
print("PARTE 1: Calibracion base del ensemble")
print("=" * 72)
print(f"VAL  NLL={nll_score(pv_ens, y_val):.4f}  ECE={ece_score(pv_ens, y_val):.4f}")
print(f"TEST NLL={nll_score(pt_ens, y_test):.4f}  ECE={ece_score(pt_ens, y_test):.4f}")
calibration_table(pt_ens, y_test, "Bins de calibracion en TEST (contra etiquetas del experto)")

print("\n" + "=" * 72)
print("PARTE 2: Temperatura escalar sobre probabilidades del ensemble")
print("=" * 72)
print(f"{'Temp':>6} {'VAL NLL':>9} {'VAL ECE':>9} {'thr*':>7} {'TEST N':>7} {'TEST WR':>8} {'TEST PnL':>10}")

best_nll = None
best_tradeable = None
for temp in TEMP_GRID:
    pv_t = temp_scale_probs(pv_ens, temp)
    pt_t = temp_scale_probs(pt_ens, temp)
    nll = nll_score(pv_t, y_val)
    ece = ece_score(pv_t, y_val)
    rv = sweep_thresholds(pv_t, prices_val)
    rt = sweep_thresholds(pt_t, prices_test)
    thr = select_tradeable_threshold(rv, min_wr=70.0)
    test_row = rt[thr] if thr else {"n_trades": 0, "win_rate": 0.0, "pnl": 0.0}
    print(f"{temp:>6.2f} {nll:>9.4f} {ece:>9.4f} {str(thr):>7} {test_row['n_trades']:>7,} {test_row['win_rate']:>7.1f}% {test_row['pnl']:>+10.2f}")
    if best_nll is None or nll < best_nll[1]:
        best_nll = (temp, nll)
    if thr is not None:
        candidate = (test_row["n_trades"], temp, thr, test_row["win_rate"], test_row["pnl"])
        if best_tradeable is None or candidate > best_tradeable:
            best_tradeable = candidate

print("\n" + "=" * 72)
print("PARTE 3: Comparativa baseline vs mejor temperatura tradeable")
print("=" * 72)
rv_base = sweep_thresholds(pv_ens, prices_val)
rt_base = sweep_thresholds(pt_ens, prices_test)
thr_pf, _ = select_threshold(rv_base, "pf")
base = rt_base[thr_pf]
print(f"Baseline PF:      thr={thr_pf:.3f}  N={base['n_trades']}  WR={base['win_rate']:.1f}%  PnL={base['pnl']:+.2f}")
if best_tradeable is not None:
    _, best_temp, best_thr, best_wr, best_pnl = best_tradeable
    pt_best = temp_scale_probs(pt_ens, best_temp)
    best_rt = sweep_thresholds(pt_best, prices_test)[best_thr]
    print(f"Tradeable temp:   T={best_temp:.2f}  thr={best_thr:.3f}  N={best_rt['n_trades']}  WR={best_rt['win_rate']:.1f}%  PnL={best_rt['pnl']:+.2f}")
else:
    print("Tradeable temp:   ninguna temperatura aumentó cobertura manteniendo WR>=70 en VAL.")
print(f"Best NLL temp:    T={best_nll[0]:.2f}")

print("\nDone.")
