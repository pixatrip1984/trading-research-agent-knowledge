"""
Investiga convergencia multi-escala sobre la misma serie de 5m usando
`prod_dir_margin = P(BUY) - P(SELL)` del ensemble de produccion.

Idea:
  - señal local: margen actual
  - confirmaciones: medias moviles causales del mismo margen en ventanas
    corta/media/larga
  - solo operar cuando las tres escalas coinciden en signo y superan umbrales
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from v5_family_eval import load_v3m_frames, simulate_pnl


WINDOW_TRIPLETS = [
    (1, 2, 6),
    (1, 3, 6),
    (1, 3, 9),
    (1, 4, 8),
    (1, 6, 12),
    (2, 4, 8),
    (2, 6, 12),
    (3, 6, 12),
]

RAW_THR = [0.40, 0.44, 0.46, 0.48, 0.50]
MID_THR = [0.18, 0.22, 0.26, 0.30]
LONG_THR = [0.10, 0.14, 0.18, 0.22]


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).mean().to_numpy()


def evaluate_rule(frame: pd.DataFrame, windows: tuple[int, int, int], raw_thr: float, mid_thr: float, long_thr: float) -> dict:
    score = frame["v3m_score"].to_numpy()
    close = frame["close"].to_numpy()

    short_m = rolling_mean(score, windows[0])
    mid_m = rolling_mean(score, windows[1])
    long_m = rolling_mean(score, windows[2])

    buy = (
        (score >= raw_thr)
        & (short_m >= raw_thr)
        & (mid_m >= mid_thr)
        & (long_m >= long_thr)
    )
    sell = (
        (score <= -raw_thr)
        & (short_m <= -raw_thr)
        & (mid_m <= -mid_thr)
        & (long_m <= -long_thr)
    )

    actions = np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))
    return simulate_pnl(actions, close)


def selection_value(res: dict) -> float:
    if res["n_trades"] < 20:
        return -1e18
    return res["pnl"] * np.sqrt(res["n_trades"])


def main() -> None:
    frames = load_v3m_frames("2022-01-01", "prod_dir_margin")
    rows = []

    for windows, raw_thr, mid_thr, long_thr in itertools.product(WINDOW_TRIPLETS, RAW_THR, MID_THR, LONG_THR):
        if not (long_thr <= mid_thr <= raw_thr):
            continue
        val = evaluate_rule(frames["val"], windows, raw_thr, mid_thr, long_thr)
        test = evaluate_rule(frames["test"], windows, raw_thr, mid_thr, long_thr)
        recent = evaluate_rule(frames["recent"], windows, raw_thr, mid_thr, long_thr)
        rows.append({
            "windows": windows,
            "raw_thr": raw_thr,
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
            "score": selection_value(val),
        })

    out = pd.DataFrame(rows).sort_values(["score", "val_pnl", "val_wr"], ascending=False).reset_index(drop=True)

    print("Top por VAL")
    cols = [
        "windows", "raw_thr", "mid_thr", "long_thr",
        "val_pnl", "val_trades", "val_wr",
        "test_pnl", "test_trades", "test_wr",
        "recent_pnl", "recent_trades", "recent_wr",
    ]
    print(out[cols].head(20).to_string(index=False))

    finalists = out[
        (out["test_pnl"] > 0)
        & (out["test_trades"] >= 30)
        & (out["recent_trades"] >= 1)
    ].copy()

    print("\nTop con vida reciente")
    if finalists.empty:
        print("  Ninguno paso el filtro.")
    else:
        print(
            finalists.sort_values(
                ["recent_pnl", "recent_trades", "test_pnl"],
                ascending=[False, False, False],
            )[cols].head(20).to_string(index=False)
        )


if __name__ == "__main__":
    main()
