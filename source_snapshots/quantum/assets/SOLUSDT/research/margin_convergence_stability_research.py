"""
Busca estabilizar politicas de convergencia multi-escala que ya abren
frecuencia alta, usando persistencia causal corta y cooldown.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from v5_family_eval import load_v3m_frames, simulate_pnl


BASE_RULES = [
    {"windows": (6, 12), "buy_hi": 0.50, "buy_lo": 0.34, "sell_hi": 0.46, "sell_lo": 0.38, "mid_thr": 0.14, "long_thr": 0.14},
    {"windows": (6, 12), "buy_hi": 0.54, "buy_lo": 0.34, "sell_hi": 0.46, "sell_lo": 0.38, "mid_thr": 0.14, "long_thr": 0.14},
    {"windows": (6, 12), "buy_hi": 0.50, "buy_lo": 0.42, "sell_hi": 0.46, "sell_lo": 0.42, "mid_thr": 0.14, "long_thr": 0.14},
    {"windows": (6, 12), "buy_hi": 0.50, "buy_lo": 0.34, "sell_hi": 0.46, "sell_lo": 0.38, "mid_thr": 0.18, "long_thr": 0.14},
]
PERSIST_BARS = [1, 2, 3]
COOLDOWN_BARS = [0, 1, 2, 3, 6]


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).mean().to_numpy()


def persist_mask(mask: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return mask.copy()
    out = np.zeros_like(mask, dtype=bool)
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if v else 0
        out[i] = run >= n
    return out


def apply_cooldown(raw_actions: np.ndarray, cooldown_bars: int) -> np.ndarray:
    if cooldown_bars <= 0:
        return raw_actions
    actions = raw_actions.copy()
    pos = 0
    cooldown = 0
    for i, act in enumerate(raw_actions):
        desired = 1 if act == "BUY" else (-1 if act == "SELL" else 0)
        if cooldown > 0 and desired != pos:
            actions[i] = "HOLD"
            cooldown -= 1
            continue
        if desired != pos:
            if desired != 0:
                cooldown = cooldown_bars
            pos = desired
        elif cooldown > 0:
            cooldown -= 1
    return actions


def evaluate_rule(frame: pd.DataFrame, cfg: dict, persist_bars: int, cooldown_bars: int) -> dict:
    score = frame["v3m_score"].to_numpy()
    close = frame["close"].to_numpy()
    mid = rolling_mean(score, cfg["windows"][0])
    long = rolling_mean(score, cfg["windows"][1])

    buy_raw = (score >= cfg["buy_hi"]) | ((score >= cfg["buy_lo"]) & (mid >= cfg["mid_thr"]) & (long >= cfg["long_thr"]))
    sell_raw = (score <= -cfg["sell_hi"]) | ((score <= -cfg["sell_lo"]) & (mid <= -cfg["mid_thr"]) & (long <= -cfg["long_thr"]))

    buy = persist_mask(buy_raw, persist_bars)
    sell = persist_mask(sell_raw, persist_bars)
    actions = np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))
    actions = apply_cooldown(actions, cooldown_bars)
    return simulate_pnl(actions, close)


def score_row(row: dict) -> float:
    if row["recent_trades"] < 10:
        return -1e18
    return row["test_pnl"] + 4.0 * row["recent_pnl"] - 0.8 * abs(row["recent_trades"] - 42)


def main() -> None:
    frames = load_v3m_frames("2022-01-01", "prod_dir_margin")
    rows = []

    for cfg, persist_bars, cooldown_bars in itertools.product(BASE_RULES, PERSIST_BARS, COOLDOWN_BARS):
        val = evaluate_rule(frames["val"], cfg, persist_bars, cooldown_bars)
        test = evaluate_rule(frames["test"], cfg, persist_bars, cooldown_bars)
        recent = evaluate_rule(frames["recent"], cfg, persist_bars, cooldown_bars)
        row = {
            **cfg,
            "persist_bars": persist_bars,
            "cooldown_bars": cooldown_bars,
            "val_pnl": val["pnl"],
            "val_trades": val["n_trades"],
            "val_wr": val["win_rate"],
            "test_pnl": test["pnl"],
            "test_trades": test["n_trades"],
            "test_wr": test["win_rate"],
            "recent_pnl": recent["pnl"],
            "recent_trades": recent["n_trades"],
            "recent_wr": recent["win_rate"],
            "recent_per_12h": recent["n_trades"] / 28.0,
        }
        row["score"] = score_row(row)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["score", "test_pnl", "recent_pnl"], ascending=False).reset_index(drop=True)
    cols = [
        "windows", "buy_hi", "buy_lo", "sell_hi", "sell_lo", "mid_thr", "long_thr",
        "persist_bars", "cooldown_bars",
        "test_pnl", "test_trades", "test_wr",
        "recent_pnl", "recent_trades", "recent_wr", "recent_per_12h",
    ]
    print("Top estabilidad")
    print(out[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
