from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion6a_eval import DEVICE, MetaMLP, load_prod_margin_full, rolling_mean, rolling_std
from v5_family_eval import build_features_17, simulate_pnl


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"


def build_frame(cfg: dict, data_start: str, feature_cols: list[str]) -> pd.DataFrame:
    raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    raw_df = raw_df[raw_df["timestamp"] >= data_start].reset_index(drop=True)
    feat17 = build_features_17(raw_df)
    first_valid = feat17.notna().all(axis=1).idxmax()
    df = pd.concat([raw_df[["timestamp", "close"]], feat17], axis=1)
    df = df.iloc[first_valid:].reset_index(drop=True)
    margin_df = load_prod_margin_full(data_start)
    df = df.merge(margin_df, on=["timestamp", "close"], how="inner").reset_index(drop=True)

    score = df["v3m_score"].to_numpy()
    df["m3"] = rolling_mean(score, 3)
    df["m6"] = rolling_mean(score, int(cfg["mid_win"]))
    df["m12"] = rolling_mean(score, int(cfg["long_win"]))
    df["m24"] = rolling_mean(score, 24)
    df["s6"] = rolling_std(score, int(cfg["mid_win"]))
    df["s12"] = rolling_std(score, int(cfg["long_win"]))
    df["strong_buy"] = score >= cfg["strong_buy"]
    df["strong_sell"] = score <= -cfg["strong_sell"]
    df["weak_buy"] = (
        (~df["strong_buy"])
        & (score >= cfg["weak_buy"])
        & (df["m6"] >= cfg["mid_thr"])
        & (df["m12"] >= cfg["long_thr"])
    )
    df["weak_sell"] = (
        (~df["strong_sell"])
        & (score <= -cfg["weak_sell"])
        & (df["m6"] <= -cfg["mid_thr"])
        & (df["m12"] <= -cfg["long_thr"])
    )
    df["score_abs"] = np.abs(score)
    df["slope_3_12"] = df["m3"] - df["m12"]
    df["slope_6_24"] = df["m6"] - df["m24"]
    df["gap_buy_strong"] = cfg["strong_buy"] - score
    df["gap_sell_strong"] = cfg["strong_sell"] - np.abs(score)
    df["close_pos_score"] = df["v3m_score"].clip(lower=0.0)
    df["close_neg_score"] = (-df["v3m_score"]).clip(lower=0.0)
    df = df[["timestamp", "close", "strong_buy", "strong_sell", "weak_buy", "weak_sell", *feature_cols]].copy()
    df = df[df.notna().all(axis=1)].reset_index(drop=True)
    return df


def make_actions(frame: pd.DataFrame, buy_prob: np.ndarray, sell_prob: np.ndarray, thr_buy: float, thr_sell: float) -> np.ndarray:
    buy = frame["strong_buy"].to_numpy() | (frame["weak_buy"].to_numpy() & (buy_prob >= thr_buy))
    sell = frame["strong_sell"].to_numpy() | (frame["weak_sell"].to_numpy() & (sell_prob >= thr_sell))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def selection_value(res: dict, min_trades: int) -> float:
    if res["n_trades"] < min_trades:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def predict_prob(model: MetaMLP, x_np: np.ndarray) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), 4096):
            xb = torch.tensor(x_np[i:i + 4096], dtype=torch.float32, device=DEVICE)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=20)
    ap.add_argument("--thr-from", type=float, default=0.55)
    ap.add_argument("--thr-to", type=float, default=0.90)
    ap.add_argument("--thr-step", type=float, default=0.02)
    args = ap.parse_args()

    ckpt = torch.load(Path(args.run_dir) / "model_final.pt", map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    feature_cols = ckpt["feature_cols"]
    frame = build_frame(cfg, args.data_start, feature_cols)

    buy_model = MetaMLP(len(feature_cols)).to(DEVICE)
    sell_model = MetaMLP(len(feature_cols)).to(DEVICE)
    buy_model.load_state_dict(ckpt["buy_state_dict"])
    sell_model.load_state_dict(ckpt["sell_state_dict"])

    x_buy = frame[feature_cols].to_numpy(dtype=np.float32)
    x_sell = frame[feature_cols].to_numpy(dtype=np.float32)
    x_buy = (x_buy - np.array(ckpt["buy_scaler_mean"], dtype=np.float32)) / np.array(ckpt["buy_scaler_scale"], dtype=np.float32)
    x_sell = (x_sell - np.array(ckpt["sell_scaler_mean"], dtype=np.float32)) / np.array(ckpt["sell_scaler_scale"], dtype=np.float32)
    prob_buy = predict_prob(buy_model, x_buy)
    prob_sell = predict_prob(sell_model, x_sell)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    splits = {
        "val": frame[(ts > "2025-04-30") & (ts <= "2025-10-31")].reset_index(drop=True),
        "test": frame[ts > "2025-10-31"].reset_index(drop=True),
        "recent": frame[ts >= recent_start].reset_index(drop=True),
    }
    split_buy = {
        "val": prob_buy[((ts > "2025-04-30") & (ts <= "2025-10-31")).to_numpy()],
        "test": prob_buy[(ts > "2025-10-31").to_numpy()],
        "recent": prob_buy[(ts >= recent_start).to_numpy()],
    }
    split_sell = {
        "val": prob_sell[((ts > "2025-04-30") & (ts <= "2025-10-31")).to_numpy()],
        "test": prob_sell[(ts > "2025-10-31").to_numpy()],
        "recent": prob_sell[(ts >= recent_start).to_numpy()],
    }

    thresholds = [round(x, 3) for x in np.arange(args.thr_from, args.thr_to + 1e-9, args.thr_step)]
    rows = []
    for thr_buy in thresholds:
        for thr_sell in thresholds:
            val = simulate_pnl(make_actions(splits["val"], split_buy["val"], split_sell["val"], thr_buy, thr_sell), splits["val"]["close"].to_numpy())
            test = simulate_pnl(make_actions(splits["test"], split_buy["test"], split_sell["test"], thr_buy, thr_sell), splits["test"]["close"].to_numpy())
            recent = simulate_pnl(make_actions(splits["recent"], split_buy["recent"], split_sell["recent"], thr_buy, thr_sell), splits["recent"]["close"].to_numpy())
            rows.append((thr_buy, thr_sell, selection_value(val, args.min_val_trades), val, test, recent))
    rows.sort(key=lambda row: row[2], reverse=True)

    print(f"\nEval {Path(args.run_dir).name}")
    print(f"{'BuyThr':>7} {'SellThr':>7} {'ValScore':>10} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 92)
    for thr_buy, thr_sell, score, _, test, recent in rows[:25]:
        print(
            f"{thr_buy:>7.3f} {thr_sell:>7.3f} {score:>10.3f} "
            f"${test['pnl']:>+8.2f} {test['n_trades']:>6} {test['win_rate']:>7.1f}% "
            f"${recent['pnl']:>+8.2f} {recent['n_trades']:>6}"
        )


if __name__ == "__main__":
    main()
