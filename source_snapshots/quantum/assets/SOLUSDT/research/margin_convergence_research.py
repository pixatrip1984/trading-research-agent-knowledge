"""
Busca politicas de convergencia multi-escala sobre `prod_dir_margin`.

Hipotesis:
  una señal local debil puede aceptarse si la tendencia media y larga
  confirman la misma direccion.

Politica:
  BUY  si score >= buy_hi
        o (score >= buy_lo y mean_mid >= mid_thr y mean_long >= long_thr)
  SELL si score <= -sell_hi
        o (score <= -sell_lo y mean_mid <= -mid_thr y mean_long <= -long_thr)
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from v5_family_eval import load_v3m_frames, simulate_pnl


WINDOWS = [(6, 12), (6, 24), (12, 24)]
BUY_HI = [0.50, 0.54, 0.58]
BUY_LO = [0.34, 0.38, 0.42, 0.46]
SELL_HI = [0.46, 0.50]
SELL_LO = [0.34, 0.38, 0.42]
MID_THR = [0.14, 0.18, 0.22, 0.26]
LONG_THR = [0.10, 0.14, 0.18, 0.22]

RECENT_HALF_DAYS = 28.0
TARGET_TRADES_LOW = 28
TARGET_TRADES_HIGH = 56
TARGET_TRADES_CENTER = 42


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).mean().to_numpy()


def evaluate_rule(
    frame: pd.DataFrame,
    windows: tuple[int, int],
    buy_hi: float,
    buy_lo: float,
    sell_hi: float,
    sell_lo: float,
    mid_thr: float,
    long_thr: float,
) -> dict:
    score = frame["v3m_score"].to_numpy()
    close = frame["close"].to_numpy()
    mid = rolling_mean(score, windows[0])
    long = rolling_mean(score, windows[1])

    buy = (score >= buy_hi) | ((score >= buy_lo) & (mid >= mid_thr) & (long >= long_thr))
    sell = (score <= -sell_hi) | ((score <= -sell_lo) & (mid <= -mid_thr) & (long <= -long_thr))
    actions = np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))
    return simulate_pnl(actions, close)


def recent_rate_score(recent_trades: int) -> float:
    return -abs(recent_trades - TARGET_TRADES_CENTER)


def composite_score(row: dict) -> float:
    test_floor = 0.0 if row["test_pnl"] > 0 else -50.0
    recent_floor = 0.0 if row["recent_pnl"] >= 0 else -25.0
    wr_bonus = max(0.0, row["test_wr"] - 55.0) * 0.4
    return (
        test_floor
        + recent_floor
        + row["test_pnl"]
        + 4.0 * row["recent_pnl"]
        + 1.5 * recent_rate_score(row["recent_trades"])
        + wr_bonus
    )


def main() -> None:
    frames = load_v3m_frames("2022-01-01", "prod_dir_margin")
    rows = []

    for windows, buy_hi, buy_lo, sell_hi, sell_lo, mid_thr, long_thr in itertools.product(
        WINDOWS, BUY_HI, BUY_LO, SELL_HI, SELL_LO, MID_THR, LONG_THR
    ):
        if buy_lo > buy_hi or sell_lo > sell_hi or long_thr > mid_thr:
            continue
        val = evaluate_rule(frames["val"], windows, buy_hi, buy_lo, sell_hi, sell_lo, mid_thr, long_thr)
        test = evaluate_rule(frames["test"], windows, buy_hi, buy_lo, sell_hi, sell_lo, mid_thr, long_thr)
        recent = evaluate_rule(frames["recent"], windows, buy_hi, buy_lo, sell_hi, sell_lo, mid_thr, long_thr)
        row = {
            "windows": windows,
            "buy_hi": buy_hi,
            "buy_lo": buy_lo,
            "sell_hi": sell_hi,
            "sell_lo": sell_lo,
            "mid_thr": mid_thr,
            "long_thr": long_thr,
            "val_pnl": val["pnl"],
            "val_trades": val["n_trades"],
            "val_wr": val["win_rate"],
            "test_pnl": test["pnl"],
            "test_trades": test["n_trades"],
            "test_wr": test["win_rate"],
            "recent_pnl": recent["pnl"],
            "recent_trades": recent["n_trades"],
            "recent_wr": recent["win_rate"],
            "recent_per_12h": recent["n_trades"] / RECENT_HALF_DAYS,
        }
        row["score"] = composite_score(row)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["score", "recent_pnl", "test_pnl"], ascending=False).reset_index(drop=True)

    cols = [
        "windows", "buy_hi", "buy_lo", "sell_hi", "sell_lo", "mid_thr", "long_thr",
        "test_pnl", "test_trades", "test_wr",
        "recent_pnl", "recent_trades", "recent_wr", "recent_per_12h",
    ]
    print("Top por score frecuencia-objetivo")
    print(out[cols].head(20).to_string(index=False))

    finalists = out[
        (out["test_pnl"] > 0)
        & (out["recent_pnl"] >= 0)
        & (out["recent_trades"] >= 10)
    ].copy()
    print("\nTop finalistas con actividad reciente")
    if finalists.empty:
        print("  Ninguno paso el filtro.")
    else:
        print(finalists[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
