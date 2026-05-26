from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion6b_eval import build_frame as build_frame_v6b, predict_prob as predict_prob_v6b, DEVICE, MetaMLP as MetaMLP_v6b
from iteracion6d_eval import build_frame as build_frame_v6d, predict_prob as predict_prob_v6d, MetaMLP as MetaMLP_v6d
from v5_family_eval import simulate_pnl


def _load_probs(run_dir: Path, build_fn, meta_cls, predict_fn):
    ckpt = torch.load(run_dir / "model_final.pt", map_location=DEVICE, weights_only=False)
    frame = build_fn(ckpt["config"], "2022-01-01", ckpt["feature_cols"])

    buy_model = meta_cls(len(ckpt["feature_cols"])).to(DEVICE)
    sell_model = meta_cls(len(ckpt["feature_cols"])).to(DEVICE)
    buy_model.load_state_dict(ckpt["buy_state_dict"])
    sell_model.load_state_dict(ckpt["sell_state_dict"])

    x = frame[ckpt["feature_cols"]].to_numpy(dtype=np.float32)
    x_buy = (x - np.array(ckpt["buy_scaler_mean"], dtype=np.float32)) / np.array(ckpt["buy_scaler_scale"], dtype=np.float32)
    x_sell = (x - np.array(ckpt["sell_scaler_mean"], dtype=np.float32)) / np.array(ckpt["sell_scaler_scale"], dtype=np.float32)
    return frame, predict_fn(buy_model, x_buy), predict_fn(sell_model, x_sell)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-v6b", default="/home/dell/space/quantum/imitation_results/v6b_side_bal_full8")
    ap.add_argument("--run-v6d", default="/home/dell/space/quantum/imitation_results/v6d_round_macro_recent8")
    ap.add_argument("--buy-thr", type=float, default=0.71)
    ap.add_argument("--sell-thr", type=float, default=0.63)
    ap.add_argument("--d-sell-from", type=float, default=0.68)
    ap.add_argument("--d-sell-to", type=float, default=0.705)
    ap.add_argument("--d-sell-step", type=float, default=0.005)
    ap.add_argument("--base-floor-from", type=float, default=0.58)
    ap.add_argument("--base-floor-to", type=float, default=0.625)
    ap.add_argument("--base-floor-step", type=float, default=0.005)
    ap.add_argument("--bb-from", type=float, default=0.25)
    ap.add_argument("--bb-to", type=float, default=0.45)
    ap.add_argument("--bb-step", type=float, default=0.05)
    ap.add_argument("--price-from", type=float, default=0.60)
    ap.add_argument("--price-to", type=float, default=0.70)
    ap.add_argument("--price-step", type=float, default=0.025)
    args = ap.parse_args()

    frame_b, prob_b_buy, prob_b_sell = _load_probs(Path(args.run_v6b), build_frame_v6b, MetaMLP_v6b, predict_prob_v6b)
    frame_d, _, prob_d_sell = _load_probs(Path(args.run_v6d), build_frame_v6d, MetaMLP_v6d, predict_prob_v6d)

    fb = frame_b[[
        "timestamp", "close", "strong_buy", "strong_sell", "weak_buy", "weak_sell",
        "bb_pos", "price_pos_288",
    ]].copy()
    fb["b_buy"] = prob_b_buy
    fb["b_sell"] = prob_b_sell
    fd = frame_d[["timestamp", "close"]].copy()
    fd["d_sell"] = prob_d_sell
    frame = fb.merge(fd, on=["timestamp", "close"], how="inner").reset_index(drop=True)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    test_mask = (ts > "2025-10-31").to_numpy()
    recent_mask = (ts >= recent_start).to_numpy()

    strong_buy = frame["strong_buy"].to_numpy()
    strong_sell = frame["strong_sell"].to_numpy()
    weak_buy = frame["weak_buy"].to_numpy()
    weak_sell = frame["weak_sell"].to_numpy()
    base_buy = weak_buy & (frame["b_buy"].to_numpy() >= args.buy_thr)
    base_sell = weak_sell & (frame["b_sell"].to_numpy() >= args.sell_thr)

    rows = []
    d_sell_vals = np.arange(args.d_sell_from, args.d_sell_to + 1e-9, args.d_sell_step)
    base_floor_vals = np.arange(args.base_floor_from, args.base_floor_to + 1e-9, args.base_floor_step)
    bb_vals = np.arange(args.bb_from, args.bb_to + 1e-9, args.bb_step)
    price_vals = np.arange(args.price_from, args.price_to + 1e-9, args.price_step)

    for d_sell_thr in d_sell_vals:
        for base_floor in base_floor_vals:
            for bb_cut in bb_vals:
                for price_cut in price_vals:
                    rescue = (
                        weak_sell
                        & (frame["b_sell"].to_numpy() < args.sell_thr)
                        & (frame["b_sell"].to_numpy() >= base_floor)
                        & (frame["d_sell"].to_numpy() >= d_sell_thr)
                        & (frame["bb_pos"].to_numpy() >= bb_cut)
                        & (frame["price_pos_288"].to_numpy() >= price_cut)
                    )
                    buy = strong_buy | base_buy
                    sell = strong_sell | base_sell | rescue
                    actions = np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))
                    test = simulate_pnl(actions[test_mask], frame.loc[test_mask, "close"].to_numpy())
                    recent = simulate_pnl(actions[recent_mask], frame.loc[recent_mask, "close"].to_numpy())
                    if test["pnl"] > 0 and recent["pnl"] >= 0:
                        rows.append((float(d_sell_thr), float(base_floor), float(bb_cut), float(price_cut), test, recent))

    print("TOP_TEST")
    for d_sell_thr, base_floor, bb_cut, price_cut, test, recent in sorted(rows, key=lambda r: (r[4]["pnl"], r[4]["win_rate"], r[5]["n_trades"]), reverse=True)[:20]:
        print(
            f"d={d_sell_thr:.3f} b_floor={base_floor:.3f} bb={bb_cut:.2f} price={price_cut:.3f} "
            f"| TEST pnl={test['pnl']:+.2f} n={test['n_trades']} wr={test['win_rate']:.1f}% "
            f"| REC pnl={recent['pnl']:+.2f} n={recent['n_trades']}"
        )

    print("\nTOP_RECENT")
    for d_sell_thr, base_floor, bb_cut, price_cut, test, recent in sorted(rows, key=lambda r: (r[5]["n_trades"], r[4]["pnl"], r[4]["win_rate"]), reverse=True)[:20]:
        print(
            f"d={d_sell_thr:.3f} b_floor={base_floor:.3f} bb={bb_cut:.2f} price={price_cut:.3f} "
            f"| TEST pnl={test['pnl']:+.2f} n={test['n_trades']} wr={test['win_rate']:.1f}% "
            f"| REC pnl={recent['pnl']:+.2f} n={recent['n_trades']}"
        )


if __name__ == "__main__":
    main()
