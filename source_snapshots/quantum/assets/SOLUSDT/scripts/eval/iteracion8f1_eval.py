from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion8f1_common import (
    DEVICE,
    RECENT_DAYS,
    TRAIN_END,
    VAL_END,
    TripleBarrierMLP,
    build_f1_frame,
    make_actions_from_probs,
    predict_probs,
    selection_value,
    simulate_pnl,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=20)
    ap.add_argument("--thr-from", type=float, default=0.40)
    ap.add_argument("--thr-to", type=float, default=0.85)
    ap.add_argument("--thr-step", type=float, default=0.02)
    args = ap.parse_args()

    ckpt = torch.load(Path(args.run_dir) / "model_final.pt", map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    feature_cols = ckpt["feature_cols"]
    frame, _ = build_f1_frame(args.data_start, cfg)

    model = TripleBarrierMLP(len(feature_cols), cfg["h1"], cfg["h2"], cfg["dropout"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])

    x = frame[feature_cols].to_numpy(dtype=np.float32)
    x = (x - np.array(ckpt["scaler_mean"], dtype=np.float32)) / np.array(ckpt["scaler_scale"], dtype=np.float32)
    probs = predict_probs(model, x)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    splits = {
        "val": frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True),
        "test": frame[ts > VAL_END].reset_index(drop=True),
        "recent": frame[ts >= recent_start].reset_index(drop=True),
    }
    split_probs = {
        "val": probs[((ts > TRAIN_END) & (ts <= VAL_END)).to_numpy()],
        "test": probs[(ts > VAL_END).to_numpy()],
        "recent": probs[(ts >= recent_start).to_numpy()],
    }

    thresholds = [round(x, 3) for x in np.arange(args.thr_from, args.thr_to + 1e-9, args.thr_step)]
    rows = []
    for buy_thr in thresholds:
        for sell_thr in thresholds:
            val_res = simulate_pnl(
                make_actions_from_probs(split_probs["val"], buy_thr, sell_thr),
                splits["val"]["close"].to_numpy(),
            )
            test_res = simulate_pnl(
                make_actions_from_probs(split_probs["test"], buy_thr, sell_thr),
                splits["test"]["close"].to_numpy(),
            )
            recent_res = simulate_pnl(
                make_actions_from_probs(split_probs["recent"], buy_thr, sell_thr),
                splits["recent"]["close"].to_numpy(),
            )
            rows.append((buy_thr, sell_thr, selection_value(val_res, args.min_val_trades), val_res, test_res, recent_res))

    rows.sort(key=lambda row: row[2], reverse=True)
    print(f"\nEval {Path(args.run_dir).name}")
    print(f"{'BuyThr':>7} {'SellThr':>7} {'ValScore':>10} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 92)
    for buy_thr, sell_thr, score, _, test, recent in rows[:25]:
        print(
            f"{buy_thr:>7.3f} {sell_thr:>7.3f} {score:>10.3f} "
            f"${test['pnl']:>+8.2f} {test['n_trades']:>6} {test['win_rate']:>7.1f}% "
            f"${recent['pnl']:>+8.2f} {recent['n_trades']:>6}"
        )


if __name__ == "__main__":
    main()
