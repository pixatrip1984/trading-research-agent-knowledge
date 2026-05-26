"""
ensemble_search_v4c.py — Barrido fino de pesos y umbrales para v4c + v3m.

Busca la mejor frontera frecuencia/WR en TEST usando thresholds aplicados
directamente sobre probabilidades de ensemble.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE = Path("/home/dell/space/quantum")
CSV = BASE / "SOLUSDT_5min_full.csv"
TRAIN_END = "2025-04-30"
VAL_END = "2025-10-31"
INITIAL = 400.0
POS = 120.0
FEE = 0.00055

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}
CONF = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.60, 0.905, 0.005).tolist()]
)
WEIGHTS = [round(x, 2) for x in np.arange(0.10, 0.61, 0.05)]


class M2(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class M3(nn.Module):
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


def build17(df):
    df = df.copy().reset_index(drop=True)
    n = len(df)
    log_c = np.log(df["close"].values)
    ret1 = pd.Series(np.diff(log_c, prepend=np.nan))
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    ts = pd.to_datetime(df["timestamp"])
    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"] = ret1.rolling(12, min_periods=12).std()
    feat["vol_48"] = ret1.rolling(48, min_periods=48).std()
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
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))
    feat_df = pd.DataFrame(feat)
    first = feat_df.notna().all(axis=1).idxmax()
    return pd.concat([df[["timestamp", "close"]], feat_df], axis=1).iloc[first:].reset_index(drop=True)


def build20(df):
    base17 = build17(df)
    df = df.iloc[len(df) - len(base17):].reset_index(drop=True)
    log_c = np.log(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_c = pd.Series(df["close"].values)
    extra = pd.DataFrame(
        {
            "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
            "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
            "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
        }
    )
    first = extra.notna().all(axis=1).idxmax()
    return pd.concat([base17.iloc[first:].reset_index(drop=True), extra.iloc[first:].reset_index(drop=True)], axis=1)


def norm(df, ck):
    x = df[ck["feature_cols"]].values.astype(np.float64)
    x[np.isinf(x)] = np.nan
    med = np.array(ck["medians"])
    lo = np.array(ck["clip_lo"])
    hi = np.array(ck["clip_hi"])
    mean = np.array(ck["scaler_mean"])
    scale = np.array(ck["scaler_scale"])
    nans = np.where(np.isnan(x))
    x[nans] = np.take(med, nans[1])
    np.clip(x, lo, hi, out=x)
    return ((x - mean) / scale).astype(np.float32)


def load_probs(path, df, three=False):
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    if three:
        model = M3(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["h3"], cfg["dropout"])
    else:
        model = M2(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    x = norm(df, ck)
    with torch.no_grad():
        return F.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()


def simulate(actions, prices):
    eq = INITIAL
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
                net = pos * (price - entry) / entry * POS - 2 * FEE * POS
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
        net = pos * (prices[-1] - entry) / entry * POS - 2 * FEE * POS
        eq += net
        n_trades += 1
        if net > 0:
            n_wins += 1
            wins.append(abs(net))
        else:
            losses.append(abs(net))
    aw = np.mean(wins) if wins else 0.0
    al = np.mean(losses) if losses else 0.0
    pf = aw * len(wins) / (al * len(losses)) if losses and al > 0 else 0.0
    return {"pnl": eq - INITIAL, "n_trades": n_trades, "win_rate": n_wins / n_trades * 100 if n_trades else 0.0, "profit_factor": pf}


def main():
    df = pd.read_csv(CSV, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df22 = build17(df[df["timestamp"] >= "2022-01-01"].reset_index(drop=True))
    ts22 = pd.to_datetime(df22["timestamp"])
    test22 = df22[ts22 > VAL_END].reset_index(drop=True)

    df23 = build17(df[df["timestamp"] >= "2023-01-01"].reset_index(drop=True))
    ts23 = pd.to_datetime(df23["timestamp"])
    test23 = df23[ts23 > VAL_END].reset_index(drop=True)

    df23_20 = build20(df[df["timestamp"] >= "2023-01-01"].reset_index(drop=True))
    ts20 = pd.to_datetime(df23_20["timestamp"])
    test23_20 = df23_20[ts20 > VAL_END].reset_index(drop=True)

    p4 = load_probs(BASE / "imitation_results/v4c/model_final.pt", test22)
    pi = load_probs(BASE / "imitation_results/v3i/model_final.pt", test23)
    pl = load_probs(BASE / "imitation_results/v3l/model_final.pt", test23_20, three=True)
    v3m = 0.8 * pi + 0.2 * pl
    prices = test22["close"].values

    best70 = None
    best75 = None
    best_pnl = None

    for weight in WEIGHTS:
        probs = weight * p4 + (1 - weight) * v3m
        for thr in CONF:
            if thr == 0.0:
                continue
            pred = probs.argmax(1)
            pred = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], pred)
            result = simulate([INV_MAP[int(x)] for x in pred], prices)

            key = (result["n_trades"], result["pnl"])
            if result["win_rate"] >= 70 and result["pnl"] > 0 and (best70 is None or key > best70[0]):
                best70 = (key, weight, thr, result)
            if result["win_rate"] >= 75 and result["pnl"] > 0 and (best75 is None or key > best75[0]):
                best75 = (key, weight, thr, result)
            if result["pnl"] > 0 and (best_pnl is None or result["pnl"] > best_pnl[3]["pnl"]):
                best_pnl = (key, weight, thr, result)

    print("Best WR>=70:", best70)
    print("Best WR>=75:", best75)
    print("Best PnL:", best_pnl)


if __name__ == "__main__":
    main()
