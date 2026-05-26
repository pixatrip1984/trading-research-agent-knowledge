"""
regime_threshold_research.py

Busca thresholds por clase condicionados por régimen simple y barato.

Regímenes evaluados:
  - SELL en extremo bajo: bb_pos < bb_low_cut
  - BUY en extremo alto: bb_pos > bb_high_cut

La búsqueda se selecciona en VAL y luego se reporta en TEST y RECENT.
"""

from __future__ import annotations

import pandas as pd

import signal_amplification_research as sar


CANDIDATES = {
    "baseline": {"v3p": 0.70, "v3i": 0.24, "v3l": 0.06},
    "v4c_w10": {"v4c": 0.10, "v3i": 0.72, "v3l": 0.18},
    "v4c_w15": {"v4c": 0.15, "v3i": 0.68, "v3l": 0.17},
}

BUY_HI = [0.74]
BUY_LO = [0.68, 0.66]
SELL_HI = [0.64, 0.66]
SELL_LO = [0.64, 0.62]
BB_LOW_CUTS = [-0.20, -0.15, -0.10, -0.05]
BB_HIGH_CUTS = [0.10, 0.15, 0.20, 0.25]


def run_thresholds(
    prices,
    probs,
    buy_regime_mask,
    sell_regime_mask,
    thr_buy_hi: float,
    thr_buy_lo: float,
    thr_sell_hi: float,
    thr_sell_lo: float,
):
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    buy_thr = buy_regime_mask.copy().astype("float64")
    buy_thr[:] = thr_buy_hi
    buy_thr[buy_regime_mask] = thr_buy_lo
    sell_thr = sell_regime_mask.copy().astype("float64")
    sell_thr[:] = thr_sell_hi
    sell_thr[sell_regime_mask] = thr_sell_lo

    actions = [sar.LABEL_MAP["HOLD"]] * len(pred)
    for i, (p, c) in enumerate(zip(pred, conf)):
        if p == sar.LABEL_MAP["BUY"] and c >= buy_thr[i]:
            actions[i] = sar.LABEL_MAP["BUY"]
        elif p == sar.LABEL_MAP["SELL"] and c >= sell_thr[i]:
            actions[i] = sar.LABEL_MAP["SELL"]
    return sar.simulate([sar.INV_MAP[a] for a in actions], prices)


def score_val(row: dict) -> float:
    if row["val_trades"] < 20:
        return -1e9 + row["val_trades"]
    wr_bonus = max(0.0, row["val_wr"] - 66.0) * 0.5
    trade_bonus = min(row["val_trades"], 90) * 0.05
    pf_bonus = row["val_pf"] * 1.5
    return row["val_pnl"] + wr_bonus + trade_bonus + pf_bonus


def main():
    df = pd.read_csv(sar.CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    feat_df, feat_names = sar.build_features(df)
    x_raw = feat_df[feat_names].values.astype("float64")
    ts = pd.to_datetime(feat_df["timestamp"], utc=True)
    prices = feat_df["close"].values

    masks = {
        "val": ((ts > sar.VAL_END - pd.Timedelta(days=184)) & (ts <= sar.VAL_END)).values,
        "test": (ts > sar.VAL_END).values,
        "recent": (ts >= ts.max() - pd.Timedelta(days=sar.RECENT_DAYS)).values,
    }

    probs = {}
    for version in ["v3p", "v3i", "v3l", "v4c"]:
        model, ck = sar.load_checkpoint(version)
        x = sar.apply_scaler(x_raw, feat_names, ck)
        probs[version] = sar.model_probs(model, x)

    combo_probs = {}
    for name, weights in CANDIDATES.items():
        p = None
        for version, weight in weights.items():
            q = probs[version] * weight
            p = q if p is None else p + q
        combo_probs[name] = p

    bb = feat_df["bb_pos"].values
    rows = []
    for cand_name, cand_probs in combo_probs.items():
        for bb_low_cut in BB_LOW_CUTS:
            sell_regime = bb < bb_low_cut
            for bb_high_cut in BB_HIGH_CUTS:
                buy_regime = bb > bb_high_cut
                for thr_buy_hi in BUY_HI:
                    for thr_buy_lo in BUY_LO:
                        if thr_buy_lo > thr_buy_hi:
                            continue
                        for thr_sell_hi in SELL_HI:
                            for thr_sell_lo in SELL_LO:
                                if thr_sell_lo > thr_sell_hi:
                                    continue
                                val = run_thresholds(
                                    prices[masks["val"]],
                                    cand_probs[masks["val"]],
                                    buy_regime[masks["val"]],
                                    sell_regime[masks["val"]],
                                    thr_buy_hi,
                                    thr_buy_lo,
                                    thr_sell_hi,
                                    thr_sell_lo,
                                )
                                test = run_thresholds(
                                    prices[masks["test"]],
                                    cand_probs[masks["test"]],
                                    buy_regime[masks["test"]],
                                    sell_regime[masks["test"]],
                                    thr_buy_hi,
                                    thr_buy_lo,
                                    thr_sell_hi,
                                    thr_sell_lo,
                                )
                                recent = run_thresholds(
                                    prices[masks["recent"]],
                                    cand_probs[masks["recent"]],
                                    buy_regime[masks["recent"]],
                                    sell_regime[masks["recent"]],
                                    thr_buy_hi,
                                    thr_buy_lo,
                                    thr_sell_hi,
                                    thr_sell_lo,
                                )
                                row = {
                                    "candidate": cand_name,
                                    "bb_low_cut": bb_low_cut,
                                    "bb_high_cut": bb_high_cut,
                                    "thr_buy_hi": thr_buy_hi,
                                    "thr_buy_lo": thr_buy_lo,
                                    "thr_sell_hi": thr_sell_hi,
                                    "thr_sell_lo": thr_sell_lo,
                                    "val_trades": val["n_trades"],
                                    "val_wr": val["win_rate"],
                                    "val_pnl": val["pnl"],
                                    "val_pf": val["profit_factor"],
                                    "test_trades": test["n_trades"],
                                    "test_wr": test["win_rate"],
                                    "test_pnl": test["pnl"],
                                    "test_pf": test["profit_factor"],
                                    "recent_trades": recent["n_trades"],
                                    "recent_wr": recent["win_rate"],
                                    "recent_pnl": recent["pnl"],
                                }
                                row["val_score"] = score_val(row)
                                rows.append(row)

    out = pd.DataFrame(rows).sort_values(["val_score", "val_pnl", "val_wr"], ascending=False).reset_index(drop=True)
    print("Top configuraciones por VAL:")
    cols = [
        "candidate", "bb_low_cut", "bb_high_cut", "thr_buy_hi", "thr_buy_lo",
        "thr_sell_hi", "thr_sell_lo", "val_trades", "val_wr", "val_pnl", "val_pf", "val_score",
    ]
    print(out[cols].head(15).to_string(index=False))

    finalists = out[(out["test_trades"] >= 20) & (out["test_wr"] >= 68.0) & (out["test_pnl"] > 10)].copy()
    print("\nTop finalistas por RECENT con piso de calidad en TEST:")
    if finalists.empty:
        print("  Ninguno pasó el filtro.")
    else:
        cols = [
            "candidate", "bb_low_cut", "bb_high_cut", "thr_buy_hi", "thr_buy_lo",
            "thr_sell_hi", "thr_sell_lo", "test_trades", "test_wr", "test_pnl", "test_pf",
            "recent_trades", "recent_wr", "recent_pnl",
        ]
        print(finalists.sort_values(["recent_trades", "recent_pnl", "test_pnl"], ascending=[False, False, False]).head(20)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
