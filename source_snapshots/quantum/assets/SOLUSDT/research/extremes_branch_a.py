"""
extremes_branch_a.py

Rama A de investigacion sobre la politica `extremes_v1`.

Explora tres familias de configuraciones:
  1. Grid fino de cortes `bb_low_cut` y `bb_high_cut`.
  2. Thresholds asimetricos refinados para BUY/SELL.
  3. Seleccion explicita de una variante conservadora y una variante frecuencia.

La seleccion se hace de forma limpia en VAL. El script imprime:
  - top configuraciones por score en VAL
  - top configuraciones por familia en VAL
  - finalistas en TEST/RECENT
  - mejor variante conservadora
  - mejor variante frecuencia
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import signal_amplification_research as sar


CANDIDATES = {
    "baseline": {"v3p": 0.70, "v3i": 0.24, "v3l": 0.06},
    "v4c_w10": {"v4c": 0.10, "v3i": 0.72, "v3l": 0.18},
}


@dataclass(frozen=True)
class Config:
    family: str
    candidate: str
    bb_low_cut: float
    bb_high_cut: float
    thr_buy_hi: float
    thr_buy_lo: float
    thr_sell_hi: float
    thr_sell_lo: float

    def label(self) -> str:
        return (
            f"{self.candidate} | {self.family} | "
            f"bb=({self.bb_low_cut:.3f},{self.bb_high_cut:.3f}) | "
            f"buy=({self.thr_buy_hi:.3f}->{self.thr_buy_lo:.3f}) | "
            f"sell=({self.thr_sell_hi:.3f}->{self.thr_sell_lo:.3f})"
        )


def build_masks(ts: pd.Series) -> dict[str, np.ndarray]:
    return {
        "val": ((ts > sar.VAL_END - pd.Timedelta(days=184)) & (ts <= sar.VAL_END)).values,
        "test": (ts > sar.VAL_END).values,
        "recent": (ts >= ts.max() - pd.Timedelta(days=sar.RECENT_DAYS)).values,
    }


def combine_probs(all_probs: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = None
    for version, weight in weights.items():
        weighted = all_probs[version] * weight
        total = weighted if total is None else total + weighted
    return total


def run_thresholds(
    prices: np.ndarray,
    probs: np.ndarray,
    bb_pos: np.ndarray,
    cfg: Config,
) -> dict:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    buy_regime = bb_pos > cfg.bb_high_cut
    sell_regime = bb_pos < cfg.bb_low_cut

    buy_thr = np.full(len(pred), cfg.thr_buy_hi, dtype=np.float64)
    sell_thr = np.full(len(pred), cfg.thr_sell_hi, dtype=np.float64)
    buy_thr[buy_regime] = cfg.thr_buy_lo
    sell_thr[sell_regime] = cfg.thr_sell_lo

    actions = np.full(len(pred), sar.LABEL_MAP["HOLD"], dtype=np.int64)
    buy_mask = (pred == sar.LABEL_MAP["BUY"]) & (conf >= buy_thr)
    sell_mask = (pred == sar.LABEL_MAP["SELL"]) & (conf >= sell_thr)
    actions[buy_mask] = sar.LABEL_MAP["BUY"]
    actions[sell_mask] = sar.LABEL_MAP["SELL"]
    return sar.simulate([sar.INV_MAP[int(a)] for a in actions], prices)


def enrich_split(prefix: str, metrics: dict) -> dict:
    return {
        f"{prefix}_trades": metrics["n_trades"],
        f"{prefix}_wr": metrics["win_rate"],
        f"{prefix}_pnl": metrics["pnl"],
        f"{prefix}_pf": metrics["profit_factor"],
    }


def score_val(row: dict) -> float:
    trades = row["val_trades"]
    wr = row["val_wr"]
    pnl = row["val_pnl"]
    pf = row["val_pf"]
    if trades < 16:
        return -1e9 + trades
    wr_term = max(0.0, wr - 67.0) * 0.55
    trade_term = min(trades, 80) * 0.06
    pf_term = pf * 1.6
    return pnl + wr_term + trade_term + pf_term


def family_configs() -> list[Config]:
    configs: list[Config] = []

    fine_bb_low = [-0.24, -0.20, -0.18, -0.16, -0.15, -0.14, -0.12, -0.10]
    fine_bb_high = [0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20, 0.24]
    for candidate in CANDIDATES:
        for bb_low_cut in fine_bb_low:
            for bb_high_cut in fine_bb_high:
                configs.append(
                    Config(
                        family="bb_grid_fine",
                        candidate=candidate,
                        bb_low_cut=bb_low_cut,
                        bb_high_cut=bb_high_cut,
                        thr_buy_hi=0.74,
                        thr_buy_lo=0.66,
                        thr_sell_hi=0.64,
                        thr_sell_lo=0.62,
                    )
                )

    buy_hi_vals = [0.74, 0.73]
    buy_lo_vals = [0.68, 0.67, 0.66, 0.65]
    sell_hi_vals = [0.65, 0.64, 0.63]
    sell_lo_vals = [0.63, 0.62, 0.61, 0.60]
    for candidate in CANDIDATES:
        for thr_buy_hi in buy_hi_vals:
            for thr_buy_lo in buy_lo_vals:
                if thr_buy_lo > thr_buy_hi:
                    continue
                for thr_sell_hi in sell_hi_vals:
                    for thr_sell_lo in sell_lo_vals:
                        if thr_sell_lo > thr_sell_hi:
                            continue
                        configs.append(
                            Config(
                                family="asym_thresholds",
                                candidate=candidate,
                                bb_low_cut=-0.15,
                                bb_high_cut=0.15,
                                thr_buy_hi=thr_buy_hi,
                                thr_buy_lo=thr_buy_lo,
                                thr_sell_hi=thr_sell_hi,
                                thr_sell_lo=thr_sell_lo,
                            )
                        )

    for candidate in CANDIDATES:
        for bb_low_cut in [-0.18, -0.16, -0.15, -0.14, -0.12]:
            for bb_high_cut in [0.12, 0.14, 0.15, 0.16, 0.18]:
                configs.append(
                    Config(
                        family="conservative",
                        candidate=candidate,
                        bb_low_cut=bb_low_cut,
                        bb_high_cut=bb_high_cut,
                        thr_buy_hi=0.74,
                        thr_buy_lo=0.68,
                        thr_sell_hi=0.65,
                        thr_sell_lo=0.63,
                    )
                )
                configs.append(
                    Config(
                        family="frequency",
                        candidate=candidate,
                        bb_low_cut=bb_low_cut,
                        bb_high_cut=bb_high_cut,
                        thr_buy_hi=0.73,
                        thr_buy_lo=0.64,
                        thr_sell_hi=0.63,
                        thr_sell_lo=0.60,
                    )
                )

    deduped = list(dict.fromkeys(configs))
    return deduped


def rank_family(df: pd.DataFrame, family: str) -> pd.DataFrame:
    fam = df[df["family"] == family].copy()
    return fam.sort_values(["val_score", "val_pnl", "val_wr"], ascending=False)


def print_table(title: str, df: pd.DataFrame, cols: list[str], n: int = 12) -> None:
    print(f"\n{title}")
    if df.empty:
        print("  Sin resultados.")
        return
    print(df.head(n)[cols].to_string(index=False))


def main() -> None:
    df = pd.read_csv(sar.CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    feat_df, feat_names = sar.build_features(df)
    x_raw = feat_df[feat_names].values.astype("float64")
    ts = pd.to_datetime(feat_df["timestamp"], utc=True)
    prices = feat_df["close"].values
    bb_pos = feat_df["bb_pos"].values
    masks = build_masks(ts)

    versions = sorted({version for weights in CANDIDATES.values() for version in weights})
    all_probs: dict[str, np.ndarray] = {}
    for version in versions:
        model, ck = sar.load_checkpoint(version)
        x = sar.apply_scaler(x_raw, feat_names, ck)
        all_probs[version] = sar.model_probs(model, x)

    combo_probs = {
        name: combine_probs(all_probs, weights)
        for name, weights in CANDIDATES.items()
    }

    rows = []
    for cfg in family_configs():
        cand_probs = combo_probs[cfg.candidate]
        val = run_thresholds(prices[masks["val"]], cand_probs[masks["val"]], bb_pos[masks["val"]], cfg)
        test = run_thresholds(prices[masks["test"]], cand_probs[masks["test"]], bb_pos[masks["test"]], cfg)
        recent = run_thresholds(prices[masks["recent"]], cand_probs[masks["recent"]], bb_pos[masks["recent"]], cfg)
        row = {
            "family": cfg.family,
            "candidate": cfg.candidate,
            "bb_low_cut": cfg.bb_low_cut,
            "bb_high_cut": cfg.bb_high_cut,
            "thr_buy_hi": cfg.thr_buy_hi,
            "thr_buy_lo": cfg.thr_buy_lo,
            "thr_sell_hi": cfg.thr_sell_hi,
            "thr_sell_lo": cfg.thr_sell_lo,
            "config_label": cfg.label(),
        }
        row.update(enrich_split("val", val))
        row.update(enrich_split("test", test))
        row.update(enrich_split("recent", recent))
        row["val_score"] = score_val(row)
        row["test_score"] = row["test_pnl"] + row["test_pf"] * 1.2 + max(0.0, row["test_wr"] - 68.0) * 0.4
        row["recent_score"] = row["recent_pnl"] + row["recent_trades"] * 0.75
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["val_score", "val_pnl", "val_wr"], ascending=False).reset_index(drop=True)

    common_cols = [
        "candidate", "family", "bb_low_cut", "bb_high_cut",
        "thr_buy_hi", "thr_buy_lo", "thr_sell_hi", "thr_sell_lo",
        "val_trades", "val_wr", "val_pnl", "val_pf", "val_score",
        "test_trades", "test_wr", "test_pnl",
        "recent_trades", "recent_wr", "recent_pnl",
    ]

    print(f"RECENT window: {ts.max() - pd.Timedelta(days=sar.RECENT_DAYS)} -> {ts.max()}")
    print(
        "Barras: "
        f"VAL={int(masks['val'].sum())} "
        f"TEST={int(masks['test'].sum())} "
        f"RECENT={int(masks['recent'].sum())}"
    )

    print_table("Top configuraciones por VAL", out, common_cols, n=15)

    for family in ["bb_grid_fine", "asym_thresholds", "conservative", "frequency"]:
        fam = rank_family(out, family)
        print_table(f"Top {family} por VAL", fam, common_cols, n=8)

    finalists = out[
        (out["test_trades"] >= 20)
        & (out["test_wr"] >= 68.0)
        & (out["test_pnl"] > 10.0)
    ].copy()
    finalists = finalists.sort_values(
        ["recent_trades", "recent_pnl", "test_score", "val_score"],
        ascending=[False, False, False, False],
    )
    print_table("Top finalistas por TEST/RECENT", finalists, common_cols, n=20)

    conservative = out[
        (out["family"] == "conservative")
        & (out["test_trades"] >= 20)
        & (out["test_wr"] >= 72.0)
    ].sort_values(["test_wr", "test_pnl", "recent_pnl"], ascending=False)
    print_table("Mejor variante conservadora", conservative, common_cols, n=5)

    frequency = out[
        (out["family"] == "frequency")
        & (out["test_trades"] >= 30)
        & (out["test_wr"] >= 66.0)
    ].sort_values(["recent_trades", "test_trades", "test_pnl"], ascending=False)
    print_table("Mejor variante frecuencia", frequency, common_cols, n=5)


if __name__ == "__main__":
    main()
