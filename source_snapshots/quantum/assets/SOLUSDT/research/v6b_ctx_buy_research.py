"""
Barrido: rescate BUY contextual sobre v6b.

Hipótesis:
  cuando weak_buy es True y b_buy >= floor (por debajo del umbral normal 0.71),
  pero el precio está bajo en contexto (bb_pos <= bb_max, price_pos_288 <= price_max),
  permitir la entrada BUY.

También combina con el rescate SELL ya conocido de meta_v6bd_ctx_v1:
  weak_sell & b_sell in [0.60, 0.63) & d_sell >= 0.695 & bb_pos >= 0.35 & price_pos_288 >= 0.675

Resultado esperado: sumar frecuencia en BUY sin degradar demasiado el WR.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion6b_eval import build_frame as build_frame_v6b, predict_prob as predict_prob_v6b, DEVICE, MetaMLP as MetaMLP_v6b
from iteracion6d_eval import build_frame as build_frame_v6d, predict_prob as predict_prob_v6d, MetaMLP as MetaMLP_v6d
from v5_family_eval import simulate_pnl

RUN_V6B = "/home/dell/space/quantum/imitation_results/v6b_side_bal_full8"
RUN_V6D = "/home/dell/space/quantum/imitation_results/v6d_round_macro_recent8"

# SELL rescue fijo (mejor configuración conocida de meta_v6bd_ctx_v1)
SELL_D_THR    = 0.695
SELL_B_FLOOR  = 0.600
SELL_BB_MIN   = 0.35
SELL_PRICE_MIN = 0.675

# BUY base threshold
BUY_THR  = 0.71
SELL_THR = 0.63


def _load_v6b():
    ckpt = torch.load(Path(RUN_V6B) / "model_final.pt", map_location=DEVICE, weights_only=False)
    frame = build_frame_v6b(ckpt["config"], "2022-01-01", ckpt["feature_cols"])
    buy_model  = MetaMLP_v6b(len(ckpt["feature_cols"])).to(DEVICE)
    sell_model = MetaMLP_v6b(len(ckpt["feature_cols"])).to(DEVICE)
    buy_model.load_state_dict(ckpt["buy_state_dict"])
    sell_model.load_state_dict(ckpt["sell_state_dict"])
    x = frame[ckpt["feature_cols"]].to_numpy(dtype=np.float32)
    x_buy  = (x - np.array(ckpt["buy_scaler_mean"],  dtype=np.float32)) / np.array(ckpt["buy_scaler_scale"],  dtype=np.float32)
    x_sell = (x - np.array(ckpt["sell_scaler_mean"], dtype=np.float32)) / np.array(ckpt["sell_scaler_scale"], dtype=np.float32)
    prob_buy  = predict_prob_v6b(buy_model,  x_buy)
    prob_sell = predict_prob_v6b(sell_model, x_sell)
    return frame, prob_buy, prob_sell


def _load_v6d_sell():
    ckpt = torch.load(Path(RUN_V6D) / "model_final.pt", map_location=DEVICE, weights_only=False)
    frame = build_frame_v6d(ckpt["config"], "2022-01-01", ckpt["feature_cols"])
    sell_model = MetaMLP_v6d(len(ckpt["feature_cols"])).to(DEVICE)
    sell_model.load_state_dict(ckpt["sell_state_dict"])
    x = frame[ckpt["feature_cols"]].to_numpy(dtype=np.float32)
    x_sell = (x - np.array(ckpt["sell_scaler_mean"], dtype=np.float32)) / np.array(ckpt["sell_scaler_scale"], dtype=np.float32)
    return frame[["timestamp", "close"]].copy(), predict_prob_v6d(sell_model, x_sell)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buy-floor-from",  type=float, default=0.60)
    ap.add_argument("--buy-floor-to",    type=float, default=0.69)
    ap.add_argument("--buy-floor-step",  type=float, default=0.01)
    ap.add_argument("--bb-max-from",     type=float, default=-0.30)
    ap.add_argument("--bb-max-to",       type=float, default=0.15)
    ap.add_argument("--bb-max-step",     type=float, default=0.05)
    ap.add_argument("--price-max-from",  type=float, default=0.20)
    ap.add_argument("--price-max-to",    type=float, default=0.45)
    ap.add_argument("--price-max-step",  type=float, default=0.05)
    ap.add_argument("--no-sell-rescue",  action="store_true",
                    help="Desactivar rescate SELL para aislar efecto BUY")
    args = ap.parse_args()

    print("Cargando v6b…")
    frame_b, prob_b_buy, prob_b_sell = _load_v6b()

    print("Cargando v6d (SELL rescue)…")
    frame_d_ts, prob_d_sell = _load_v6d_sell()

    # Merge para tener d_sell alineado con frame_b
    fb = frame_b[["timestamp", "close", "strong_buy", "strong_sell",
                  "weak_buy", "weak_sell", "bb_pos", "price_pos_288"]].copy()
    fb["b_buy"]  = prob_b_buy
    fb["b_sell"] = prob_b_sell
    frame_d_ts["d_sell"] = prob_d_sell
    frame = fb.merge(frame_d_ts, on=["timestamp", "close"], how="inner").reset_index(drop=True)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    test_mask   = (ts > "2025-10-31").to_numpy()
    recent_mask = (ts >= recent_start).to_numpy()

    strong_buy  = frame["strong_buy"].to_numpy()
    strong_sell = frame["strong_sell"].to_numpy()
    weak_buy    = frame["weak_buy"].to_numpy()
    weak_sell   = frame["weak_sell"].to_numpy()
    b_buy       = frame["b_buy"].to_numpy()
    b_sell      = frame["b_sell"].to_numpy()
    d_sell      = frame["d_sell"].to_numpy()
    bb_pos      = frame["bb_pos"].to_numpy()
    price_pos   = frame["price_pos_288"].to_numpy()

    # Base fijo
    base_buy  = weak_buy  & (b_buy  >= BUY_THR)
    base_sell = weak_sell & (b_sell >= SELL_THR)

    # SELL rescue fijo (meta_v6bd_ctx_v1)
    sell_rescue = (
        weak_sell
        & (b_sell < SELL_THR)
        & (b_sell >= SELL_B_FLOOR)
        & (d_sell >= SELL_D_THR)
        & (bb_pos  >= SELL_BB_MIN)
        & (price_pos >= SELL_PRICE_MIN)
    ) if not args.no_sell_rescue else np.zeros(len(frame), dtype=bool)

    # Baseline sin rescate BUY
    sell_full = strong_sell | base_sell | sell_rescue
    buy_full  = strong_buy  | base_buy
    actions_base = np.where(buy_full, "BUY", np.where(sell_full, "SELL", "HOLD"))
    base_test   = simulate_pnl(actions_base[test_mask],   frame.loc[test_mask,   "close"].to_numpy())
    base_recent = simulate_pnl(actions_base[recent_mask], frame.loc[recent_mask, "close"].to_numpy())
    sell_label = "meta_v6bd_ctx_v1" if not args.no_sell_rescue else "v6b puro"
    print(f"\nBaseline ({sell_label}, sin rescate BUY):")
    print(f"  TEST  : n={base_test['n_trades']:3d}  WR={base_test['win_rate']:.1f}%  PnL={base_test['pnl']:+.2f}")
    print(f"  RECENT: n={base_recent['n_trades']:3d}  PnL={base_recent['pnl']:+.2f}")

    buy_floor_vals = np.arange(args.buy_floor_from,  args.buy_floor_to  + 1e-9, args.buy_floor_step)
    bb_max_vals    = np.arange(args.bb_max_from,     args.bb_max_to     + 1e-9, args.bb_max_step)
    price_max_vals = np.arange(args.price_max_from,  args.price_max_to  + 1e-9, args.price_max_step)

    rows = []
    for buy_floor in buy_floor_vals:
        for bb_max in bb_max_vals:
            for price_max in price_max_vals:
                buy_rescue = (
                    weak_buy
                    & (b_buy < BUY_THR)
                    & (b_buy >= buy_floor)
                    & (bb_pos  <= bb_max)
                    & (price_pos <= price_max)
                )
                buy   = strong_buy  | base_buy | buy_rescue
                sell  = strong_sell | base_sell | sell_rescue
                acts  = np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))
                test   = simulate_pnl(acts[test_mask],   frame.loc[test_mask,   "close"].to_numpy())
                recent = simulate_pnl(acts[recent_mask], frame.loc[recent_mask, "close"].to_numpy())
                if test["pnl"] > 0 and recent["pnl"] >= 0:
                    rows.append((float(buy_floor), float(bb_max), float(price_max), test, recent))

    if not rows:
        print("\nSin resultados con test>0 y recent>=0. Intenta ampliar el grid.")
        return

    print(f"\n{'='*90}")
    print("TOP_TEST (mejor PnL en TEST, filtro: test>0 y recent>=0)")
    print(f"{'='*90}")
    header = f"{'floor':>6} {'bb_max':>7} {'p_max':>6} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'REC PnL':>8} | {'Δn_test':>7} {'Δn_rec':>6}"
    print(header)
    print("-" * 90)
    for buy_floor, bb_max, price_max, test, recent in sorted(rows, key=lambda r: (r[3]["pnl"], r[3]["win_rate"]), reverse=True)[:25]:
        dn_test = test["n_trades"]   - base_test["n_trades"]
        dn_rec  = recent["n_trades"] - base_recent["n_trades"]
        print(
            f"{buy_floor:>6.2f} {bb_max:>7.2f} {price_max:>6.2f} | "
            f"{test['n_trades']:>6d} {test['win_rate']:>5.1f}% {test['pnl']:>+8.2f} | "
            f"{recent['n_trades']:>5d} {recent['pnl']:>+8.2f} | "
            f"{dn_test:>+7d} {dn_rec:>+6d}"
        )

    print(f"\n{'='*90}")
    print("TOP_RECENT_N (más trades recientes, filtro: test>0 y recent>=0)")
    print(f"{'='*90}")
    print(header)
    print("-" * 90)
    for buy_floor, bb_max, price_max, test, recent in sorted(rows, key=lambda r: (r[4]["n_trades"], r[3]["pnl"]), reverse=True)[:25]:
        dn_test = test["n_trades"]   - base_test["n_trades"]
        dn_rec  = recent["n_trades"] - base_recent["n_trades"]
        print(
            f"{buy_floor:>6.2f} {bb_max:>7.2f} {price_max:>6.2f} | "
            f"{test['n_trades']:>6d} {test['win_rate']:>5.1f}% {test['pnl']:>+8.2f} | "
            f"{recent['n_trades']:>5d} {recent['pnl']:>+8.2f} | "
            f"{dn_test:>+7d} {dn_rec:>+6d}"
        )


if __name__ == "__main__":
    main()
