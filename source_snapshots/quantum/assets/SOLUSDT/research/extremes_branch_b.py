"""
extremes_branch_b.py

Rama B de investigacion para politicas ligeras derivadas de extremes_v1.

Explora tres familias:
  1. Mezcla baseline/v4c por regimen.
  2. Thresholds distintos por senal y extremidad.
  3. Gates ligeros opcionales con price_pos_288, vol_z50 o delta_ratio.

La seleccion se hace en VAL. Luego se reportan:
  - top configuraciones por VAL
  - top por familia
  - finalistas con piso de calidad en TEST y ranking por TEST/RECENT
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

import signal_amplification_research as sar


VAL_LOOKBACK_DAYS = 184
TOP_K_VAL = 20
TOP_K_FAMILY = 5
TOP_K_FINAL = 20

BASELINE_WEIGHTS = {"v3p": 0.70, "v3i": 0.24, "v3l": 0.06}
V4C_W10_WEIGHTS = {"v4c": 0.10, "v3i": 0.72, "v3l": 0.18}


@dataclass(frozen=True)
class PolicySpec:
    family: str
    name: str
    use_regime_mix: bool = False
    mix_weight: float = 0.0
    bb_low_cut: float = -0.15
    bb_high_cut: float = 0.15
    thr_buy_hi: float = 0.74
    thr_buy_lo: float = 0.66
    thr_sell_hi: float = 0.64
    thr_sell_lo: float = 0.62
    gate_feature: str | None = None
    gate_buy_min: float | None = None
    gate_sell_max: float | None = None
    gate_scope: str = "relaxed"


def blend_probs(prob_map: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    out = None
    for version, weight in weights.items():
        chunk = prob_map[version] * weight
        out = chunk if out is None else out + chunk
    return out


def build_masks(ts: pd.Series) -> dict[str, np.ndarray]:
    recent_start = ts.max() - pd.Timedelta(days=sar.RECENT_DAYS)
    return {
        "val": ((ts > sar.VAL_END - pd.Timedelta(days=VAL_LOOKBACK_DAYS)) & (ts <= sar.VAL_END)).values,
        "test": (ts > sar.VAL_END).values,
        "recent": (ts >= recent_start).values,
    }


def gates_ok(
    spec: PolicySpec,
    pred: np.ndarray,
    relaxed_buy: np.ndarray,
    relaxed_sell: np.ndarray,
    feature_values: np.ndarray,
) -> np.ndarray:
    ok = np.ones(len(pred), dtype=bool)
    if spec.gate_feature is None:
        return ok

    if spec.gate_scope == "relaxed":
        if spec.gate_buy_min is not None:
            ok[relaxed_buy] &= feature_values[relaxed_buy] >= spec.gate_buy_min
        if spec.gate_sell_max is not None:
            ok[relaxed_sell] &= feature_values[relaxed_sell] <= spec.gate_sell_max
        return ok

    buy_mask = pred == sar.LABEL_MAP["BUY"]
    sell_mask = pred == sar.LABEL_MAP["SELL"]
    if spec.gate_buy_min is not None:
        ok[buy_mask] &= feature_values[buy_mask] >= spec.gate_buy_min
    if spec.gate_sell_max is not None:
        ok[sell_mask] &= feature_values[sell_mask] <= spec.gate_sell_max
    return ok


def evaluate_policy(
    prices: np.ndarray,
    bb_pos: np.ndarray,
    feature_map: dict[str, np.ndarray],
    baseline_probs: np.ndarray,
    v4c_probs: np.ndarray,
    spec: PolicySpec,
) -> dict[str, float]:
    buy_regime = bb_pos > spec.bb_high_cut
    sell_regime = bb_pos < spec.bb_low_cut

    probs = baseline_probs.copy()
    if spec.use_regime_mix:
        mixed = (1.0 - spec.mix_weight) * baseline_probs + spec.mix_weight * v4c_probs
        use_mixed = buy_regime | sell_regime
        probs[use_mixed] = mixed[use_mixed]

    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    buy_thr = np.full(len(pred), spec.thr_buy_hi, dtype=np.float64)
    sell_thr = np.full(len(pred), spec.thr_sell_hi, dtype=np.float64)
    buy_thr[buy_regime] = spec.thr_buy_lo
    sell_thr[sell_regime] = spec.thr_sell_lo

    relaxed_buy = (pred == sar.LABEL_MAP["BUY"]) & buy_regime & (buy_thr < spec.thr_buy_hi)
    relaxed_sell = (pred == sar.LABEL_MAP["SELL"]) & sell_regime & (sell_thr < spec.thr_sell_hi)

    accept = np.zeros(len(pred), dtype=bool)
    buy_pred = pred == sar.LABEL_MAP["BUY"]
    sell_pred = pred == sar.LABEL_MAP["SELL"]
    accept[buy_pred] = conf[buy_pred] >= buy_thr[buy_pred]
    accept[sell_pred] = conf[sell_pred] >= sell_thr[sell_pred]

    if spec.gate_feature:
        gate_values = feature_map[spec.gate_feature]
        accept &= gates_ok(spec, pred, relaxed_buy, relaxed_sell, gate_values)

    actions = np.full(len(pred), sar.LABEL_MAP["HOLD"], dtype=np.int64)
    actions[accept] = pred[accept]

    out = sar.simulate([sar.INV_MAP[int(x)] for x in actions], prices)
    out["signals_buy"] = int(np.sum(pred == sar.LABEL_MAP["BUY"]))
    out["signals_sell"] = int(np.sum(pred == sar.LABEL_MAP["SELL"]))
    out["actions_buy"] = int(np.sum(actions == sar.LABEL_MAP["BUY"]))
    out["actions_sell"] = int(np.sum(actions == sar.LABEL_MAP["SELL"]))
    out["actions_hold"] = int(np.sum(actions == sar.LABEL_MAP["HOLD"]))
    out["max_conf"] = float(conf.max())
    out["mean_conf"] = float(conf.mean())
    return out


def score_val(row: dict[str, float]) -> float:
    if row["val_trades"] < 18:
        return -1e9 + row["val_trades"]
    wr_bonus = max(0.0, row["val_wr"] - 68.0) * 0.7
    trade_bonus = min(row["val_trades"], 90) * 0.05
    pf_bonus = row["val_pf"] * 1.8
    return row["val_pnl"] + wr_bonus + trade_bonus + pf_bonus


def build_specs() -> list[PolicySpec]:
    specs: list[PolicySpec] = []

    for bb_low_cut in [-0.20, -0.15, -0.10]:
        for bb_high_cut in [0.10, 0.15, 0.20]:
            for mix_weight in [0.10, 0.15, 0.20, 0.25]:
                for thr_buy_lo in [0.68, 0.66]:
                    for thr_sell_lo in [0.62, 0.60]:
                        specs.append(
                            PolicySpec(
                                family="mix_regime",
                                name=f"mix_w{mix_weight:.2f}_bb{bb_low_cut:.2f}_{bb_high_cut:.2f}",
                                use_regime_mix=True,
                                mix_weight=mix_weight,
                                bb_low_cut=bb_low_cut,
                                bb_high_cut=bb_high_cut,
                                thr_buy_hi=0.74,
                                thr_buy_lo=thr_buy_lo,
                                thr_sell_hi=0.64,
                                thr_sell_lo=thr_sell_lo,
                            )
                        )

    for bb_low_cut in [-0.20, -0.15, -0.10, -0.05]:
        for bb_high_cut in [0.10, 0.15, 0.20, 0.25]:
            for thr_buy_lo in [0.68, 0.66, 0.64]:
                for thr_sell_hi in [0.66, 0.64]:
                    for thr_sell_lo in [0.64, 0.62, 0.60]:
                        if thr_sell_lo > thr_sell_hi:
                            continue
                        specs.append(
                            PolicySpec(
                                family="threshold_extremes",
                                name=f"thr_bb{bb_low_cut:.2f}_{bb_high_cut:.2f}_b{thr_buy_lo:.2f}_s{thr_sell_hi:.2f}_{thr_sell_lo:.2f}",
                                bb_low_cut=bb_low_cut,
                                bb_high_cut=bb_high_cut,
                                thr_buy_hi=0.74,
                                thr_buy_lo=thr_buy_lo,
                                thr_sell_hi=thr_sell_hi,
                                thr_sell_lo=thr_sell_lo,
                            )
                        )

    for bb_low_cut in [-0.15, -0.10]:
        for bb_high_cut in [0.15, 0.20]:
            for gate_feature, gate_buy_min, gate_sell_max in [
                ("price_pos_288", 0.55, 0.45),
                ("price_pos_288", 0.60, 0.40),
                ("vol_z50", -0.25, -0.25),
                ("vol_z50", 0.00, 0.00),
                ("delta_ratio", -0.01, 0.01),
                ("delta_ratio", -0.02, 0.02),
            ]:
                for thr_buy_lo, thr_sell_lo in [(0.66, 0.62), (0.66, 0.60), (0.64, 0.60)]:
                    specs.append(
                        PolicySpec(
                            family="gated_extremes",
                            name=(
                                f"gate_{gate_feature}_bb{bb_low_cut:.2f}_{bb_high_cut:.2f}"
                                f"_b{thr_buy_lo:.2f}_s{thr_sell_lo:.2f}"
                                f"_gb{gate_buy_min:.2f}_gs{gate_sell_max:.2f}"
                            ),
                            bb_low_cut=bb_low_cut,
                            bb_high_cut=bb_high_cut,
                            thr_buy_hi=0.74,
                            thr_buy_lo=thr_buy_lo,
                            thr_sell_hi=0.64,
                            thr_sell_lo=thr_sell_lo,
                            gate_feature=gate_feature,
                            gate_buy_min=gate_buy_min,
                            gate_sell_max=gate_sell_max,
                            gate_scope="relaxed",
                        )
                    )
    return specs


def evaluate_split(
    split_name: str,
    split_mask: np.ndarray,
    prices: np.ndarray,
    bb_pos: np.ndarray,
    feature_map: dict[str, np.ndarray],
    baseline_probs: np.ndarray,
    v4c_probs: np.ndarray,
    spec: PolicySpec,
) -> dict[str, float]:
    return evaluate_policy(
        prices=prices[split_mask],
        bb_pos=bb_pos[split_mask],
        feature_map={name: values[split_mask] for name, values in feature_map.items()},
        baseline_probs=baseline_probs[split_mask],
        v4c_probs=v4c_probs[split_mask],
        spec=spec,
    )


def format_table(df: pd.DataFrame, cols: list[str], n: int) -> str:
    if df.empty:
        return "  Ninguno."
    return df[cols].head(n).to_string(index=False)


def main():
    df = pd.read_csv(sar.CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    feat_df, feat_names = sar.build_features(df)
    x_raw = feat_df[feat_names].values.astype("float64")
    ts = pd.to_datetime(feat_df["timestamp"], utc=True)
    prices = feat_df["close"].values
    masks = build_masks(ts)

    loaded_probs: dict[str, np.ndarray] = {}
    for version in ["v3p", "v3i", "v3l", "v4c"]:
        model, ck = sar.load_checkpoint(version)
        x = sar.apply_scaler(x_raw, feat_names, ck)
        loaded_probs[version] = sar.model_probs(model, x)

    baseline_probs = blend_probs(loaded_probs, BASELINE_WEIGHTS)
    v4c_probs = blend_probs(loaded_probs, V4C_W10_WEIGHTS)
    feature_map = {
        "price_pos_288": feat_df["price_pos_288"].values,
        "vol_z50": feat_df["vol_z50"].values,
        "delta_ratio": feat_df["delta_ratio"].values,
    }
    bb_pos = feat_df["bb_pos"].values

    rows: list[dict[str, float | str | None]] = []
    for spec in build_specs():
        row: dict[str, float | str | None] = asdict(spec)
        for split_name in ["val", "test", "recent"]:
            metrics = evaluate_split(
                split_name=split_name,
                split_mask=masks[split_name],
                prices=prices,
                bb_pos=bb_pos,
                feature_map=feature_map,
                baseline_probs=baseline_probs,
                v4c_probs=v4c_probs,
                spec=spec,
            )
            row[f"{split_name}_trades"] = metrics["n_trades"]
            row[f"{split_name}_wr"] = metrics["win_rate"]
            row[f"{split_name}_pnl"] = metrics["pnl"]
            row[f"{split_name}_pf"] = metrics["profit_factor"]
            row[f"{split_name}_buy"] = metrics["actions_buy"]
            row[f"{split_name}_sell"] = metrics["actions_sell"]
        row["val_score"] = score_val(row)  # type: ignore[arg-type]
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(
        ["val_score", "val_pnl", "val_wr", "val_trades"],
        ascending=False,
    ).reset_index(drop=True)

    top_cols = [
        "family", "name", "mix_weight", "bb_low_cut", "bb_high_cut",
        "thr_buy_hi", "thr_buy_lo", "thr_sell_hi", "thr_sell_lo",
        "gate_feature", "gate_buy_min", "gate_sell_max",
        "val_trades", "val_wr", "val_pnl", "val_pf", "val_score",
    ]
    print("Top configuraciones por VAL:")
    print(format_table(out, top_cols, TOP_K_VAL))

    print("\nTop por familia en VAL:")
    family_cols = [
        "family", "name", "bb_low_cut", "bb_high_cut",
        "thr_buy_lo", "thr_sell_hi", "thr_sell_lo",
        "gate_feature", "val_trades", "val_wr", "val_pnl", "val_pf", "val_score",
    ]
    for family in ["mix_regime", "threshold_extremes", "gated_extremes"]:
        subset = out[out["family"] == family].head(TOP_K_FAMILY).reset_index(drop=True)
        print(f"\n[{family}]")
        print(format_table(subset, family_cols, TOP_K_FAMILY))

    finalists = out[
        (out["test_trades"] >= 20)
        & (out["test_wr"] >= 68.0)
        & (out["test_pnl"] > 10.0)
    ].copy()
    finalists = finalists.sort_values(
        ["recent_trades", "recent_pnl", "test_pnl", "test_wr"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    final_cols = [
        "family", "name", "mix_weight", "bb_low_cut", "bb_high_cut",
        "thr_buy_lo", "thr_sell_hi", "thr_sell_lo", "gate_feature",
        "test_trades", "test_wr", "test_pnl", "test_pf",
        "recent_trades", "recent_wr", "recent_pnl",
    ]
    print("\nTop finalistas por TEST/RECENT:")
    print(format_table(finalists, final_cols, TOP_K_FINAL))


if __name__ == "__main__":
    main()
