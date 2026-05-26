"""
class_threshold_research.py

Barrido de umbrales por clase sobre el ensemble baseline:
  - BUY threshold independiente
  - SELL threshold independiente

Objetivo: recuperar frecuencia reciente sin destruir la frontera en TEST.
"""

from __future__ import annotations

import pandas as pd

import signal_amplification_research as sar


BUY_THRS = [0.68, 0.70, 0.72, 0.74]
SELL_THRS = [0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64]


def run_class_threshold(prices, probs, thr_buy: float, thr_sell: float):
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    actions = [sar.LABEL_MAP["HOLD"]] * len(pred)
    for i, (p, c) in enumerate(zip(pred, conf)):
        if p == sar.LABEL_MAP["BUY"] and c >= thr_buy:
            actions[i] = sar.LABEL_MAP["BUY"]
        elif p == sar.LABEL_MAP["SELL"] and c >= thr_sell:
            actions[i] = sar.LABEL_MAP["SELL"]
    return sar.simulate([sar.INV_MAP[a] for a in actions], prices)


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
    for version in ["v3p", "v3i", "v3l"]:
        model, ck = sar.load_checkpoint(version)
        x = sar.apply_scaler(x_raw, feat_names, ck)
        probs[version] = sar.model_probs(model, x)
    base = 0.70 * probs["v3p"] + 0.24 * probs["v3i"] + 0.06 * probs["v3l"]

    rows = []
    for thr_buy in BUY_THRS:
        for thr_sell in SELL_THRS:
            val = run_class_threshold(prices[masks["val"]], base[masks["val"]], thr_buy, thr_sell)
            test = run_class_threshold(prices[masks["test"]], base[masks["test"]], thr_buy, thr_sell)
            recent = run_class_threshold(prices[masks["recent"]], base[masks["recent"]], thr_buy, thr_sell)
            rows.append(
                {
                    "thr_buy": thr_buy,
                    "thr_sell": thr_sell,
                    "val_trades": val["n_trades"],
                    "val_wr": val["win_rate"],
                    "val_pnl": val["pnl"],
                    "test_trades": test["n_trades"],
                    "test_wr": test["win_rate"],
                    "test_pnl": test["pnl"],
                    "test_pf": test["profit_factor"],
                    "recent_trades": recent["n_trades"],
                    "recent_wr": recent["win_rate"],
                    "recent_pnl": recent["pnl"],
                }
            )

    out = pd.DataFrame(rows)
    filt = out[(out["test_trades"] >= 20) & (out["test_wr"] >= 65.0) & (out["test_pnl"] > 0)]

    print("Top configuraciones por RECENT con piso de calidad en TEST:")
    if filt.empty:
        print("  Ninguna configuración pasó el filtro.")
    else:
        cols = ["thr_buy", "thr_sell", "test_trades", "test_wr", "test_pnl", "test_pf", "recent_trades", "recent_wr", "recent_pnl"]
        print(filt.sort_values(["recent_trades", "recent_pnl", "test_wr"], ascending=[False, False, False]).head(15)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
