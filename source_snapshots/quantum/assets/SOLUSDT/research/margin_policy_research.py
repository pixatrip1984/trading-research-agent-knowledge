"""
Barrido rapido de politicas basadas en margen direccional del ensemble
de produccion:

    prod_dir_margin = P(BUY) - P(SELL)

Esta linea nacio de v5h: los acceptors neuronales todavia no separan bien,
pero el margen direccional del ensemble completo abre una frontera mas
frecuente que la politica por confidence argmax.
"""

from __future__ import annotations

import numpy as np

from v5_family_eval import load_v3m_frames, simulate_pnl


def evaluate_threshold(frames, buy_thr: float, sell_thr: float) -> dict[str, dict]:
    out = {}
    for split, frame in frames.items():
        score = frame["v3m_score"].to_numpy()
        close = frame["close"].to_numpy()
        actions = np.where(score >= buy_thr, "BUY", np.where(score <= -sell_thr, "SELL", "HOLD"))
        out[split] = simulate_pnl(actions, close)
    return out


def main() -> None:
    frames = load_v3m_frames("2022-01-01", "prod_dir_margin")

    print("Single threshold prod_dir_margin")
    for thr in [0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58]:
        res = evaluate_threshold(frames, thr, thr)
        print(
            f"thr={thr:.2f} | "
            f"VAL {res['val']['pnl']:+.2f}/{res['val']['n_trades']}/{res['val']['win_rate']:.1f}% | "
            f"TEST {res['test']['pnl']:+.2f}/{res['test']['n_trades']}/{res['test']['win_rate']:.1f}% | "
            f"REC {res['recent']['pnl']:+.2f}/{res['recent']['n_trades']}/{res['recent']['win_rate']:.1f}%"
        )

    rows = []
    for buy_thr in [0.42, 0.46, 0.50, 0.54, 0.58]:
        for sell_thr in [0.42, 0.46, 0.50, 0.54, 0.58]:
            res = evaluate_threshold(frames, buy_thr, sell_thr)
            val = res["val"]
            score = val["pnl"] * np.sqrt(val["n_trades"]) if val["n_trades"] else -1e18
            rows.append((score, buy_thr, sell_thr, res))
    rows.sort(key=lambda row: row[0], reverse=True)

    print("\nPer-side compact")
    for _, buy_thr, sell_thr, res in rows[:12]:
        print(
            f"buy={buy_thr:.2f} sell={sell_thr:.2f} | "
            f"VAL {res['val']['pnl']:+.2f}/{res['val']['n_trades']}/{res['val']['win_rate']:.1f}% | "
            f"TEST {res['test']['pnl']:+.2f}/{res['test']['n_trades']}/{res['test']['win_rate']:.1f}% | "
            f"REC {res['recent']['pnl']:+.2f}/{res['recent']['n_trades']}/{res['recent']['win_rate']:.1f}%"
        )


if __name__ == "__main__":
    main()
