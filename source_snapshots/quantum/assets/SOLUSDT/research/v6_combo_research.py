from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion6b_eval import build_frame as build_frame_v6b
from iteracion6d_eval import build_frame as build_frame_v6d, predict_prob, DEVICE, MetaMLP
from v5_family_eval import simulate_pnl


def load_side_probs(run_dir: Path, build_fn):
    ckpt = torch.load(run_dir / "model_final.pt", map_location=DEVICE, weights_only=False)
    frame = build_fn(ckpt["config"], "2022-01-01", ckpt["feature_cols"])
    buy_model = MetaMLP(len(ckpt["feature_cols"])).to(DEVICE)
    sell_model = MetaMLP(len(ckpt["feature_cols"])).to(DEVICE)
    buy_model.load_state_dict(ckpt["buy_state_dict"])
    sell_model.load_state_dict(ckpt["sell_state_dict"])

    x = frame[ckpt["feature_cols"]].to_numpy(dtype=np.float32)
    x_buy = (x - np.array(ckpt["buy_scaler_mean"], dtype=np.float32)) / np.array(ckpt["buy_scaler_scale"], dtype=np.float32)
    x_sell = (x - np.array(ckpt["sell_scaler_mean"], dtype=np.float32)) / np.array(ckpt["sell_scaler_scale"], dtype=np.float32)
    return ckpt, frame, predict_prob(buy_model, x_buy), predict_prob(sell_model, x_sell)


def make_actions(frame: pd.DataFrame, d_sell_thr: float, base_buy_thr: float, base_sell_thr: float) -> np.ndarray:
    weak_buy = frame["weak_buy"].to_numpy()
    weak_sell = frame["weak_sell"].to_numpy()
    strong_buy = frame["strong_buy"].to_numpy()
    strong_sell = frame["strong_sell"].to_numpy()
    buy = strong_buy | (weak_buy & (frame["b_buy"].to_numpy() >= base_buy_thr))
    sell = strong_sell | (weak_sell & (frame["b_sell"].to_numpy() >= base_sell_thr)) | (weak_sell & (frame["d_sell"].to_numpy() >= d_sell_thr))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-v6b", default="/home/dell/space/quantum/imitation_results/v6b_side_bal_full8")
    ap.add_argument("--run-v6d", default="/home/dell/space/quantum/imitation_results/v6d_round_macro_recent8")
    ap.add_argument("--buy-thr", type=float, default=0.71)
    ap.add_argument("--sell-thr", type=float, default=0.63)
    ap.add_argument("--d-sell-from", type=float, default=0.60)
    ap.add_argument("--d-sell-to", type=float, default=0.81)
    ap.add_argument("--d-sell-step", type=float, default=0.01)
    args = ap.parse_args()

    _, frame_b, prob_b_buy, prob_b_sell = load_side_probs(Path(args.run_v6b), build_frame_v6b)
    _, frame_d, _, prob_d_sell = load_side_probs(Path(args.run_v6d), build_frame_v6d)

    fb = frame_b[["timestamp", "close", "strong_buy", "strong_sell", "weak_buy", "weak_sell"]].copy()
    fb["b_buy"] = prob_b_buy
    fb["b_sell"] = prob_b_sell
    fd = frame_d[["timestamp", "close"]].copy()
    fd["d_sell"] = prob_d_sell
    frame = fb.merge(fd, on=["timestamp", "close"], how="inner").reset_index(drop=True)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    test_mask = (ts > "2025-10-31").to_numpy()
    recent_mask = (ts >= recent_start).to_numpy()

    rows = []
    thresholds = np.arange(args.d_sell_from, args.d_sell_to + 1e-9, args.d_sell_step)
    for d_sell_thr in thresholds:
        actions = make_actions(frame, float(round(d_sell_thr, 3)), args.buy_thr, args.sell_thr)
        test = simulate_pnl(actions[test_mask], frame.loc[test_mask, "close"].to_numpy())
        recent = simulate_pnl(actions[recent_mask], frame.loc[recent_mask, "close"].to_numpy())
        if test["pnl"] > 0 and recent["pnl"] >= 0:
            rows.append((float(round(d_sell_thr, 3)), test, recent))

    print("TOP_RECENT")
    for d_sell_thr, test, recent in sorted(rows, key=lambda r: (r[2]["n_trades"], r[1]["pnl"], r[1]["win_rate"]), reverse=True)[:15]:
        print(
            f"d_sell={d_sell_thr:.2f} | TEST pnl={test['pnl']:+.2f} n={test['n_trades']} wr={test['win_rate']:.1f}% "
            f"| REC pnl={recent['pnl']:+.2f} n={recent['n_trades']}"
        )

    print("\nTOP_TEST")
    for d_sell_thr, test, recent in sorted(rows, key=lambda r: (r[1]["pnl"], r[2]["n_trades"]), reverse=True)[:15]:
        print(
            f"d_sell={d_sell_thr:.2f} | TEST pnl={test['pnl']:+.2f} n={test['n_trades']} wr={test['win_rate']:.1f}% "
            f"| REC pnl={recent['pnl']:+.2f} n={recent['n_trades']}"
        )


if __name__ == "__main__":
    main()
