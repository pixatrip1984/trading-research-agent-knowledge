"""
recent_window_eval.py — compara candidatos sobre una ventana reciente del CSV.

Por defecto evalua:
  - baseline_v3p_v3m: v3p(0.70)+v3i(0.24)+v3l(0.06), thr=0.740
  - candidate_v4c_w10: v4c(0.10)+v3m(0.90), thr=0.635

La ventana por defecto son los ultimos 14 dias disponibles en el CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE = Path("/home/dell/space/quantum")
CSV_PATH = BASE / "SOLUSDT_5min_full.csv"
MODELS_DIR = BASE / "imitation_results"
LOOKBACK = 400
INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0
FEE_TAKER = 0.00055
LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}

CANDIDATES = {
    "baseline_v3p_v3m": {
        "weights": {"v3p": 0.70, "v3i": 0.24, "v3l": 0.06},
        "threshold": 0.740,
    },
    "candidate_v4c_w10": {
        "weights": {"v4c": 0.10, "v3i": 0.72, "v3l": 0.18},
        "threshold": 0.635,
    },
    "candidate_v4c_w15": {
        "weights": {"v4c": 0.15, "v3i": 0.68, "v3l": 0.17},
        "threshold": 0.630,
    },
}


class PolicyMLP2L(nn.Module):
    def __init__(self, n_in: int, h1: int, h2: int, dropout: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class PolicyMLP3L(nn.Module):
    def __init__(self, n_in: int, h1: int, h2: int, h3: int, dropout: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(h2, h3),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.sort_values("timestamp").reset_index(drop=True)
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

    mu_v = s_vol.rolling(50, min_periods=50).mean()
    sd_v = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu_v) / sd_v.replace(0, np.nan)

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

    feat["hl_range"] = (s_h - s_l) / s_c.replace(0, np.nan)
    feat["ret_96"] = pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]]))
    feat["ret_144"] = pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]]))

    feature_names = list(feat.keys())
    feats_df = pd.DataFrame(feat)
    first_valid = feats_df.notna().all(axis=1).idxmax()
    df_out = pd.concat([df[["timestamp", "close"]], feats_df], axis=1)
    return df_out.iloc[first_valid:].reset_index(drop=True), feature_names


def load_checkpoint(version: str) -> tuple[nn.Module, dict]:
    path = MODELS_DIR / version / "model_final.pt"
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    if "h3" in cfg:
        model = PolicyMLP3L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["h3"], cfg["dropout"])
    else:
        model = PolicyMLP2L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def apply_scaler(x_raw: np.ndarray, feat_names: list[str], ck: dict) -> np.ndarray:
    cols = ck["feature_cols"]
    idx = [feat_names.index(c) for c in cols]
    x = x_raw[:, idx].copy().astype(np.float64)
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


def model_probs(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return F.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()


def simulate(actions: list[str], prices: np.ndarray) -> dict:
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
    }


def evaluate_candidate(df_window: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    actions = np.where(conf >= threshold, pred, LABEL_MAP["HOLD"])
    actions_txt = [INV_MAP[int(x)] for x in actions]
    signals_txt = [INV_MAP[int(x)] for x in pred]
    result = simulate(actions_txt, df_window["close"].values)
    return {
        "bars": len(df_window),
        "signals_buy": int(sum(s == "BUY" for s in signals_txt)),
        "signals_sell": int(sum(s == "SELL" for s in signals_txt)),
        "actions_buy": int(sum(a == "BUY" for a in actions_txt)),
        "actions_sell": int(sum(a == "SELL" for a in actions_txt)),
        "actions_hold": int(sum(a == "HOLD" for a in actions_txt)),
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=14, help="Ventana reciente en dias")
    args = parser.parse_args()

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    max_ts = pd.to_datetime(df["timestamp"]).max()
    start_ts = max_ts - pd.Timedelta(days=args.days)
    # Incluye LOOKBACK extra para calcular features correctamente.
    hist_start = start_ts - pd.Timedelta(days=2)
    df_hist = df[df["timestamp"] >= hist_start].reset_index(drop=True)

    feat_df, feat_names = build_features(df_hist)
    x_raw = feat_df[feat_names].values.astype(np.float64)
    valid_window = feat_df[feat_df["timestamp"] >= start_ts].reset_index(drop=True)

    loaded = {}
    for version in {"v3p", "v3i", "v3l", "v4c"}:
        model, ck = load_checkpoint(version)
        loaded[version] = (model, ck)

    all_probs = {}
    for version, (model, ck) in loaded.items():
        x = apply_scaler(x_raw, feat_names, ck)
        all_probs[version] = model_probs(model, x)

    print(f"Ventana reciente: {start_ts} -> {max_ts}")
    print(f"Barras evaluadas: {len(valid_window)}")
    print()

    mask = feat_df["timestamp"] >= start_ts
    for name, cfg in CANDIDATES.items():
        probs = None
        for version, weight in cfg["weights"].items():
            p = all_probs[version]
            probs = p * weight if probs is None else probs + p * weight
        result = evaluate_candidate(valid_window, probs[mask.values], cfg["threshold"])
        print(name)
        print(f"  thr={cfg['threshold']:.3f} weights={cfg['weights']}")
        print(
            f"  trades={result['n_trades']} WR={result['win_rate']:.1f}% PnL={result['pnl']:+.2f} PF={result['profit_factor']:.2f}"
        )
        print(
            f"  actions BUY={result['actions_buy']} SELL={result['actions_sell']} HOLD={result['actions_hold']}"
        )
        print(
            f"  raw signals BUY={result['signals_buy']} SELL={result['signals_sell']}"
        )
        print()


if __name__ == "__main__":
    main()
