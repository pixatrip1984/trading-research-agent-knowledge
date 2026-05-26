from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion6a_eval import MetaMLP, build_eval_frame, DEVICE
from v5_family_eval import simulate_pnl


def make_actions(frame: pd.DataFrame, prob: np.ndarray, thr_buy: float, thr_sell: float) -> np.ndarray:
    weak_buy = frame["weak_buy"].to_numpy() & (prob >= thr_buy)
    weak_sell = frame["weak_sell"].to_numpy() & (prob >= thr_sell)
    buy = frame["strong_buy"].to_numpy() | weak_buy
    sell = frame["strong_sell"].to_numpy() | weak_sell
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def score_val(res: dict) -> float:
    if res["n_trades"] < 20:
        return -1e18
    return res["pnl"] * np.sqrt(res["n_trades"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--thr-from", type=float, default=0.60)
    ap.add_argument("--thr-to", type=float, default=0.90)
    ap.add_argument("--thr-step", type=float, default=0.05)
    ap.add_argument("--data-start", default="2022-01-01")
    args = ap.parse_args()

    ckpt = torch.load(Path(args.run_dir) / "model_final.pt", map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    frame = build_eval_frame(cfg, args.data_start)
    feature_cols = ckpt["feature_cols"]

    x = frame[feature_cols].to_numpy(dtype=np.float32)
    x = (x - np.array(ckpt["scaler_mean"], dtype=np.float32)) / np.array(ckpt["scaler_scale"], dtype=np.float32)
    model = MetaMLP(len(feature_cols)).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 4096):
            xb = torch.tensor(x[i:i + 4096], dtype=torch.float32, device=DEVICE)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    prob = np.concatenate(probs, axis=0)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    splits = {
        "val": frame[(ts > "2025-04-30") & (ts <= "2025-10-31")].reset_index(drop=True),
        "test": frame[ts > "2025-10-31"].reset_index(drop=True),
        "recent": frame[ts >= recent_start].reset_index(drop=True),
    }
    split_prob = {
        "val": prob[((ts > "2025-04-30") & (ts <= "2025-10-31")).to_numpy()],
        "test": prob[(ts > "2025-10-31").to_numpy()],
        "recent": prob[(ts >= recent_start).to_numpy()],
    }

    thresholds = [round(x, 3) for x in np.arange(args.thr_from, args.thr_to + 1e-9, args.thr_step)]
    rows = []
    for thr_buy in thresholds:
        for thr_sell in thresholds:
            val = simulate_pnl(make_actions(splits["val"], split_prob["val"], thr_buy, thr_sell), splits["val"]["close"].to_numpy())
            test = simulate_pnl(make_actions(splits["test"], split_prob["test"], thr_buy, thr_sell), splits["test"]["close"].to_numpy())
            recent = simulate_pnl(make_actions(splits["recent"], split_prob["recent"], thr_buy, thr_sell), splits["recent"]["close"].to_numpy())
            rows.append((thr_buy, thr_sell, score_val(val), val, test, recent))
    rows.sort(key=lambda row: row[2], reverse=True)

    print(f"\nSide eval {Path(args.run_dir).name}")
    print(f"{'BuyThr':>7} {'SellThr':>7} {'ValScore':>10} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 90)
    for thr_buy, thr_sell, score, _, test, recent in rows[:25]:
        print(
            f"{thr_buy:>7.3f} {thr_sell:>7.3f} {score:>10.3f} "
            f"${test['pnl']:>+8.2f} {test['n_trades']:>6} {test['win_rate']:>7.1f}% "
            f"${recent['pnl']:>+8.2f} {recent['n_trades']:>6}"
        )


if __name__ == "__main__":
    main()
