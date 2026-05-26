from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from iteracion6a_eval import DEVICE, load_prod_margin_full
from v5_family_eval import build_features_20, simulate_pnl


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"
TRAIN_END = "2025-04-30"
VAL_END = "2025-10-31"
RECENT_DAYS = 14

LABEL_SELL = 0
LABEL_HOLD = 1
LABEL_BUY = 2
LABEL_NAMES = {LABEL_SELL: "SELL", LABEL_HOLD: "HOLD", LABEL_BUY: "BUY"}


class SimpleStandardScaler:
    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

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


class TripleBarrierMLP(nn.Module):
    def __init__(self, n_in: int, h1: int, h2: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(h2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def maybe_limit(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit > 0:
        return df.iloc[-limit:].reset_index(drop=True)
    return df.reset_index(drop=True)


def selection_value(res: dict, min_trades: int) -> float:
    if res["n_trades"] <= 0:
        return -1e18
    if min_trades > 0 and res["n_trades"] < min_trades:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def macro_f1_from_preds(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for cls in (LABEL_SELL, LABEL_HOLD, LABEL_BUY):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        if tp == 0 and (fp > 0 or fn > 0):
            scores.append(0.0)
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        if prec + rec == 0:
            scores.append(0.0)
        else:
            scores.append(2.0 * prec * rec / (prec + rec))
    return float(np.mean(scores))


def predict_probs(model: nn.Module, x_np: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.tensor(x_np[i:i + batch_size], dtype=torch.float32, device=DEVICE)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 3), dtype=np.float32)


def make_actions_from_probs(probs: np.ndarray, buy_thr: float, sell_thr: float) -> np.ndarray:
    p_sell = probs[:, LABEL_SELL]
    p_hold = probs[:, LABEL_HOLD]
    p_buy = probs[:, LABEL_BUY]
    buy = (p_buy >= buy_thr) & (p_buy >= p_hold) & (p_buy > p_sell)
    sell = (p_sell >= sell_thr) & (p_sell >= p_hold) & (p_sell > p_buy)
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def sweep_thresholds(probs: np.ndarray, prices: np.ndarray, thresholds: list[float]) -> list[tuple[float, float, dict]]:
    rows = []
    for buy_thr in thresholds:
        for sell_thr in thresholds:
            actions = make_actions_from_probs(probs, buy_thr, sell_thr)
            rows.append((buy_thr, sell_thr, simulate_pnl(actions, prices)))
    return rows


def compute_triple_barrier_targets(
    df: pd.DataFrame,
    vol_lookback: int,
    timeout_bars: int,
    tp_mult: float,
    sl_mult: float,
    sigma_floor: float,
    sigma_cap: float,
) -> pd.DataFrame:
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    log_close = np.log(close)
    ret_1 = np.diff(log_close, prepend=np.nan)

    sigma_step = pd.Series(ret_1).rolling(vol_lookback, min_periods=vol_lookback).std().to_numpy()
    sigma_horizon = sigma_step * np.sqrt(timeout_bars)
    sigma_horizon = np.clip(sigma_horizon, sigma_floor, sigma_cap)

    n = len(df)
    signed_label = np.zeros(n, dtype=np.int8)
    label_idx = np.full(n, LABEL_HOLD, dtype=np.int64)
    t_resolution = np.full(n, timeout_bars, dtype=np.int16)
    mfe_up = np.full(n, np.nan, dtype=np.float32)
    mfe_down = np.full(n, np.nan, dtype=np.float32)
    valid = np.isfinite(sigma_horizon)

    for t in range(0, max(0, n - timeout_bars)):
        sigma = sigma_horizon[t]
        if not np.isfinite(sigma):
            continue
        entry = close[t]
        up_barrier = entry * math.exp(tp_mult * sigma)
        down_barrier = entry * math.exp(-sl_mult * sigma)

        future_high = high[t + 1:t + 1 + timeout_bars]
        future_low = low[t + 1:t + 1 + timeout_bars]
        future_close = close[t + 1:t + 1 + timeout_bars]
        if len(future_high) == 0:
            continue

        mfe_up[t] = float(np.nanmax(np.log(future_high / entry)) / max(sigma, 1e-12))
        mfe_down[t] = float(np.nanmax(np.log(entry / future_low)) / max(sigma, 1e-12))

        up_hits = np.where(future_high >= up_barrier)[0]
        dn_hits = np.where(future_low <= down_barrier)[0]
        up_idx = int(up_hits[0]) if len(up_hits) else timeout_bars + 1
        dn_idx = int(dn_hits[0]) if len(dn_hits) else timeout_bars + 1

        if up_idx < dn_idx:
            signed_label[t] = 1
            label_idx[t] = LABEL_BUY
            t_resolution[t] = up_idx + 1
        elif dn_idx < up_idx:
            signed_label[t] = -1
            label_idx[t] = LABEL_SELL
            t_resolution[t] = dn_idx + 1
        elif up_idx <= timeout_bars:
            close_move = math.log(future_close[up_idx] / entry)
            if close_move > 0:
                signed_label[t] = 1
                label_idx[t] = LABEL_BUY
            elif close_move < 0:
                signed_label[t] = -1
                label_idx[t] = LABEL_SELL
            else:
                up_pen = math.log(max(future_high[up_idx], up_barrier) / up_barrier)
                dn_pen = math.log(down_barrier / min(future_low[dn_idx], down_barrier))
                if up_pen >= dn_pen:
                    signed_label[t] = 1
                    label_idx[t] = LABEL_BUY
                else:
                    signed_label[t] = -1
                    label_idx[t] = LABEL_SELL
            t_resolution[t] = up_idx + 1
        else:
            signed_label[t] = 0
            label_idx[t] = LABEL_HOLD
            t_resolution[t] = timeout_bars

    valid[-timeout_bars:] = False
    sigma_pct = np.expm1(sigma_horizon).astype(np.float32)
    tb_df = pd.DataFrame({
        "tb_signed_label": signed_label.astype(np.int8),
        "tb_label": label_idx.astype(np.int64),
        "tb_resolution": t_resolution.astype(np.int16),
        "tb_sigma_h": sigma_horizon.astype(np.float32),
        "tb_sigma_pct": sigma_pct,
        "tb_tp_pct": np.expm1(tp_mult * sigma_horizon).astype(np.float32),
        "tb_sl_pct": np.expm1(sl_mult * sigma_horizon).astype(np.float32),
        "tb_mfe_up": mfe_up,
        "tb_mfe_down": mfe_down,
        "tb_valid": valid.astype(bool),
    })
    return tb_df


def build_f1_frame(data_start: str, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    raw_df = raw_df[raw_df["timestamp"] >= data_start].reset_index(drop=True)

    feat20 = build_features_20(raw_df)
    first_valid = feat20.notna().all(axis=1).idxmax()
    df = pd.concat([raw_df[["timestamp", "open", "high", "low", "close", "volume", "delta"]], feat20], axis=1)
    df = df.iloc[first_valid:].reset_index(drop=True)

    margin_df = load_prod_margin_full(data_start)
    df = df.merge(margin_df, on=["timestamp", "close"], how="inner").reset_index(drop=True)
    df["v3m_abs"] = df["v3m_score"].abs()

    tb = compute_triple_barrier_targets(
        df,
        vol_lookback=int(cfg["vol_lookback"]),
        timeout_bars=int(cfg["timeout_bars"]),
        tp_mult=float(cfg["tp_mult"]),
        sl_mult=float(cfg["sl_mult"]),
        sigma_floor=float(cfg["sigma_floor"]),
        sigma_cap=float(cfg["sigma_cap"]),
    )
    df = pd.concat([df, tb], axis=1)

    feature_cols = list(feat20.columns) + ["v3m_score", "v3m_abs", "tb_sigma_h"]
    keep_cols = [
        "timestamp", "close", "tb_signed_label", "tb_label", "tb_resolution",
        "tb_sigma_h", "tb_sigma_pct", "tb_tp_pct", "tb_sl_pct",
        "tb_mfe_up", "tb_mfe_down", "tb_valid", *feature_cols,
    ]
    keep_cols = list(dict.fromkeys(keep_cols))
    df = df[keep_cols].copy()
    df = df[df["tb_valid"]].reset_index(drop=True)
    df = df[df[feature_cols].notna().all(axis=1)].reset_index(drop=True)
    return df, feature_cols
