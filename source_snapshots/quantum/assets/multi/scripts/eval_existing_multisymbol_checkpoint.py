#!/usr/bin/env python3
"""
Read-only threshold evaluator for an existing multi-symbol checkpoint.

This script reconstructs the v9/v10 feature matrix, loads a saved checkpoint on
CPU, scores TEST and RECENT, then writes a threshold-sweep CSV and markdown
report. It does not edit live runner code or checkpoint files.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
DEFAULT_CHECKPOINT = (
    LAB_DIR
    / "checkpoints"
    / "v10_forward_quality_fixed6050_ep2_seed42_COLAB"
    / "model_final.pt"
)
DEFAULT_DATA = LAB_DIR / "data" / "BTCETHSOL_5min_2024_2026.csv"
DEFAULT_OUT_CSV = LAB_DIR / "research" / "2026-05-20-fixed6050-threshold-sweep.csv"
DEFAULT_REPORT = LAB_DIR / "research" / "2026-05-20-fixed6050-threshold-sweep.md"


def _import_v9_module():
    os.environ.setdefault("RUN_NAME", "ramirez_eval_existing_checkpoint_import")
    os.environ.setdefault("OUT_DIR", "/tmp/ramirez_eval_existing_checkpoint_import")
    os.environ.setdefault("CACHE_DIR", "/tmp/ramirez_eval_existing_checkpoint_cache")
    os.environ.setdefault("NUM_WORKERS", "0")
    os.environ.setdefault("ARCH", "v10")
    os.environ.setdefault("THRESHOLD_MODE", "absolute")
    os.environ.setdefault("SIM_MODE", "position")
    os.environ.setdefault("QUALITY_INFER", "1")
    os.environ.setdefault("EV_INFER", "0")
    os.environ.setdefault("SIGMA_MODE", "horizon")
    os.environ.setdefault("TB_LABEL_MODE", "barrier_first")
    with contextlib.redirect_stdout(io.StringIO()):
        import v9_multisymbol_train as v9
    return v9


v9 = _import_v9_module()


def threshold_grid(start: float, end: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("threshold step must be positive")
    vals = []
    x = start
    while x <= end + step / 2:
        vals.append(round(float(x), 6))
        x += step
    return vals


def _to_float(value) -> float:
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    return float(value)


def _prepare(feat_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    missing = [col for col in cols if col not in feat_df.columns]
    if missing:
        raise KeyError(f"Missing checkpoint feature columns: {missing[:10]}")
    arr = feat_df[cols].to_numpy(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _scale(raw: np.ndarray, mean: list[float], scale: list[float]) -> np.ndarray:
    mu = np.asarray(mean, dtype=np.float32)
    sig = np.asarray(scale, dtype=np.float32)
    sig = np.where(sig < 1e-8, 1.0, sig)
    if raw.shape[1] != len(mu) or raw.shape[1] != len(sig):
        raise ValueError(
            f"Scaler width mismatch: raw={raw.shape[1]} mean={len(mu)} scale={len(sig)}"
        )
    return ((raw - mu) / sig).astype(np.float32)


def build_eval_arrays(data_path: Path, ckpt: dict, max_eval_bars: int):
    per_sym, _ = v9.load_long_csv(data_path)
    sol = per_sym["SOLUSDT"]
    btc = per_sym["BTCUSDT"]
    eth = per_sym["ETHUSDT"]

    sol_feats = v9.build_symbol_features(sol, include_temporal=True)
    btc_feats = v9.build_symbol_features(btc, include_temporal=False)
    eth_feats = v9.build_symbol_features(eth, include_temporal=False)
    cross_feats = v9.build_cross_features(sol_feats, btc_feats, eth_feats)
    sol_all_feats = pd.concat([sol_feats, cross_feats], axis=1)

    sol_cols = list(ckpt["sol_cols"])
    btc_cols = list(ckpt["btc_cols"])
    eth_cols = list(ckpt["eth_cols"])

    raw_sol = _prepare(sol_all_feats, sol_cols)
    raw_btc = _prepare(btc_feats, btc_cols)
    raw_eth = _prepare(eth_feats, eth_cols)

    x_sol_all = _scale(raw_sol, ckpt["sc_sol_mean"], ckpt["sc_sol_scale"])
    x_btc_all = _scale(raw_btc, ckpt["sc_btc_mean"], ckpt["sc_btc_scale"])
    x_eth_all = _scale(raw_eth, ckpt["sc_eth_mean"], ckpt["sc_eth_scale"])

    ts_dt = pd.to_datetime(sol["timestamp"], utc=True, format="mixed")
    recent_days = int(getattr(v9, "RECENT_DAYS", 60))
    recent_start = ts_dt.max() - pd.Timedelta(days=recent_days)

    mask_test = ((ts_dt > v9.VAL_END) & (ts_dt <= v9.TEST_END)).to_numpy()
    mask_recent = (ts_dt >= recent_start).to_numpy()
    close = sol["close"].to_numpy(np.float64)

    arrays = {
        "TEST": {
            "x": (x_sol_all[mask_test], x_btc_all[mask_test], x_eth_all[mask_test]),
            "prices": close[mask_test],
            "start": str(ts_dt[mask_test].min()),
            "end": str(ts_dt[mask_test].max()),
        },
        "RECENT": {
            "x": (x_sol_all[mask_recent], x_btc_all[mask_recent], x_eth_all[mask_recent]),
            "prices": close[mask_recent],
            "start": str(ts_dt[mask_recent].min()),
            "end": str(ts_dt[mask_recent].max()),
        },
    }

    if max_eval_bars > 0:
        for split, data in arrays.items():
            n = min(max_eval_bars, len(data["prices"]))
            if n <= int(ckpt["seq_len"]):
                raise ValueError(
                    f"max_eval_bars for {split} must exceed seq_len={ckpt['seq_len']}"
                )
            data["x"] = tuple(x[-n:] for x in data["x"])
            data["prices"] = data["prices"][-n:]
            data["start"] = f"tail_{n}_bars"
            data["end"] = f"tail_{n}_bars"

    return arrays, {
        "n_sol": len(sol_cols),
        "n_btc": len(btc_cols),
        "n_eth": len(eth_cols),
        "bars_total": len(sol),
        "data_start": str(ts_dt.min()),
        "data_end": str(ts_dt.max()),
    }


def build_model(ckpt: dict, device: torch.device):
    arch = ckpt.get("arch", {})
    name = str(arch.get("name", ckpt.get("arch_name", "v10"))).lower()
    seq_len = int(ckpt["seq_len"])
    gru_h = int(arch.get("gru_h", 32))
    n_heads = int(arch.get("n_heads", 4))
    head_h = int(arch.get("head_h", 64))
    dropout = float(arch.get("dropout", 0.10))

    sol_cols = list(ckpt["sol_cols"])
    btc_cols = list(ckpt["btc_cols"])
    eth_cols = list(ckpt["eth_cols"])

    if name == "v9":
        model = v9.V9MultiSymbol(
            n_sol=len(sol_cols),
            n_btc=len(btc_cols),
            n_eth=len(eth_cols),
            seq_len=seq_len,
            gru_h=gru_h,
            n_heads=n_heads,
            head_h=head_h,
            dropout=dropout,
        )
    elif name == "v10":
        group_indices = arch.get("group_indices") or v9.build_sol_feature_groups(sol_cols)
        model = v9.V10QualityBase(
            n_sol=len(sol_cols),
            n_btc=len(btc_cols),
            n_eth=len(eth_cols),
            seq_len=seq_len,
            gru_h=gru_h,
            n_heads=n_heads,
            head_h=head_h,
            dropout=dropout,
            group_indices=group_indices,
        )
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {name}")

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, name


def score_split(model, split_arrays: dict, seq_len: int, batch_size: int):
    buy_score, sell_score = v9.predict(
        model,
        split_arrays["x"][0],
        split_arrays["x"][1],
        split_arrays["x"][2],
        seq_len,
        bs=batch_size,
    )
    prices = split_arrays["prices"][seq_len - 1 :]
    return buy_score, sell_score, prices


def summarize_scores(buy_score: np.ndarray, sell_score: np.ndarray) -> dict[str, float]:
    out = {}
    for name, arr in (("buy", buy_score), ("sell", sell_score)):
        out[f"{name}_max"] = float(np.max(arr))
        out[f"{name}_p99"] = float(np.quantile(arr, 0.99))
        out[f"{name}_p95"] = float(np.quantile(arr, 0.95))
        out[f"{name}_p90"] = float(np.quantile(arr, 0.90))
        out[f"{name}_median"] = float(np.median(arr))
    return out


def _sim_row(prefix: str, actions: np.ndarray, prices: np.ndarray) -> dict:
    res = v9.simulate_pnl(actions, prices)
    buy_entries, sell_entries = v9._position_side_entries(actions)
    buy_actions, sell_actions = v9._action_side_counts(actions)
    return {
        f"{prefix}_trades": int(res["n_trades"]),
        f"{prefix}_win_rate": float(res["win_rate"]),
        f"{prefix}_pnl": float(res["pnl"]),
        f"{prefix}_profit_factor": float(res["profit_factor"]),
        f"{prefix}_buy_entries": int(buy_entries),
        f"{prefix}_sell_entries": int(sell_entries),
        f"{prefix}_buy_actions": int(buy_actions),
        f"{prefix}_sell_actions": int(sell_actions),
    }


def run_sweep(scores: dict, buy_thrs: list[float], sell_thrs: list[float], gates: dict) -> pd.DataFrame:
    rows = []
    for buy_thr in buy_thrs:
        for sell_thr in sell_thrs:
            test_actions = v9.make_actions(
                scores["TEST"]["buy"], scores["TEST"]["sell"], buy_thr, sell_thr
            )
            recent_actions = v9.make_actions(
                scores["RECENT"]["buy"], scores["RECENT"]["sell"], buy_thr, sell_thr
            )
            row = {"buy_thr": buy_thr, "sell_thr": sell_thr}
            row.update(_sim_row("test", test_actions, scores["TEST"]["prices"]))
            row.update(_sim_row("recent", recent_actions, scores["RECENT"]["prices"]))
            row["gate_pass"] = bool(
                row["test_trades"] >= gates["min_test_trades"]
                and row["recent_trades"] >= gates["min_recent_trades"]
                and row["test_pnl"] >= gates["min_test_pnl"]
                and row["recent_pnl"] >= gates["min_recent_pnl"]
            )
            row["score"] = (
                row["test_pnl"]
                + 0.5 * row["recent_pnl"]
                + 0.02 * row["test_trades"]
                + 0.05 * row["recent_trades"]
            )
            rows.append(row)

    df = pd.DataFrame(rows)
    return df.sort_values(
        ["gate_pass", "test_pnl", "recent_pnl", "recent_trades"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)


def write_report(
    path: Path,
    csv_path: Path,
    args,
    ckpt: dict,
    meta: dict,
    splits: dict,
    score_summaries: dict,
    sweep_df: pd.DataFrame,
    runtime_s: float,
    model_name: str,
):
    best = sweep_df.iloc[0].to_dict()
    fixed = sweep_df[
        (np.isclose(sweep_df["buy_thr"], float(ckpt["best_buy_thr"])))
        & (np.isclose(sweep_df["sell_thr"], float(ckpt["best_sell_thr"])))
    ]
    fixed_row = fixed.iloc[0].to_dict() if not fixed.empty else None
    pass_count = int(sweep_df["gate_pass"].sum())
    decision = "continue" if pass_count == 0 else "handoff_candidate"

    def fmt_row(row: dict) -> str:
        return (
            f"B>={row['buy_thr']:.3f} S>={row['sell_thr']:.3f} | "
            f"TEST n={int(row['test_trades'])} WR={row['test_win_rate']:.2f}% "
            f"PnL={row['test_pnl']:+.2f} PF={row['test_profit_factor']:.2f} | "
            f"RECENT n={int(row['recent_trades'])} WR={row['recent_win_rate']:.2f}% "
            f"PnL={row['recent_pnl']:+.2f} PF={row['recent_profit_factor']:.2f}"
        )

    top_lines = []
    for _, row in sweep_df.head(10).iterrows():
        top_lines.append(
            "| {buy_thr:.3f} | {sell_thr:.3f} | {test_trades:d} | {test_win_rate:.2f} | "
            "{test_pnl:+.2f} | {test_profit_factor:.2f} | {recent_trades:d} | "
            "{recent_win_rate:.2f} | {recent_pnl:+.2f} | {recent_profit_factor:.2f} | {gate_pass} |".format(
                buy_thr=float(row["buy_thr"]),
                sell_thr=float(row["sell_thr"]),
                test_trades=int(row["test_trades"]),
                test_win_rate=float(row["test_win_rate"]),
                test_pnl=float(row["test_pnl"]),
                test_profit_factor=float(row["test_profit_factor"]),
                recent_trades=int(row["recent_trades"]),
                recent_win_rate=float(row["recent_win_rate"]),
                recent_pnl=float(row["recent_pnl"]),
                recent_profit_factor=float(row["recent_profit_factor"]),
                gate_pass=bool(row["gate_pass"]),
            )
        )

    lines = [
        "# fixed6050 threshold evaluator",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- Data: `{args.data}`",
        f"- Output CSV: `{csv_path}`",
        f"- Architecture: `{model_name}`",
        f"- CPU runtime: {runtime_s:.1f}s",
        f"- Data span: {meta['data_start']} -> {meta['data_end']} ({meta['bars_total']:,} bars per symbol)",
        f"- Features: SOL={meta['n_sol']} BTC={meta['n_btc']} ETH={meta['n_eth']}",
        f"- TEST split: {splits['TEST']['start']} -> {splits['TEST']['end']} ({len(splits['TEST']['prices']):,} bars)",
        f"- RECENT split: {splits['RECENT']['start']} -> {splits['RECENT']['end']} ({len(splits['RECENT']['prices']):,} bars)",
        "",
        "## Gate",
        "",
        f"- Gate: TEST trades >= {args.min_test_trades}, RECENT trades >= {args.min_recent_trades}, TEST PnL >= {args.min_test_pnl}, RECENT PnL >= {args.min_recent_pnl}",
        f"- Passing thresholds: {pass_count}/{len(sweep_df)}",
        f"- Decision: {decision}",
        "",
        "## Checkpoint fixed threshold",
        "",
        f"- Saved threshold: B>={_to_float(ckpt['best_buy_thr']):.3f} S>={_to_float(ckpt['best_sell_thr']):.3f}",
        f"- Saved best_test: {ckpt.get('best_test')}",
        f"- Saved best_recent: {ckpt.get('best_recent')}",
        f"- Recomputed: {fmt_row(fixed_row) if fixed_row else 'not in sweep grid'}",
        "",
        "## Best sweep row",
        "",
        f"- {fmt_row(best)}",
        "",
        "## Score Distributions",
        "",
    ]

    for split in ("TEST", "RECENT"):
        ss = score_summaries[split]
        lines.extend(
            [
                f"### {split}",
                "",
                f"- BUY max={ss['buy_max']:.4f} p99={ss['buy_p99']:.4f} p95={ss['buy_p95']:.4f} p90={ss['buy_p90']:.4f} median={ss['buy_median']:.4f}",
                f"- SELL max={ss['sell_max']:.4f} p99={ss['sell_p99']:.4f} p95={ss['sell_p95']:.4f} p90={ss['sell_p90']:.4f} median={ss['sell_median']:.4f}",
                "",
            ]
        )

    lines.extend(
        [
            "## Top 10 Rows",
            "",
            "| buy_thr | sell_thr | test_n | test_wr | test_pnl | test_pf | recent_n | recent_wr | recent_pnl | recent_pf | gate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
            *top_lines,
            "",
            "## Repro Command",
            "",
            "```bash",
            "NUM_WORKERS=0 /home/dell/space/.venv/bin/python "
            "scripts/eval_existing_multisymbol_checkpoint.py",
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--buy-start", type=float, default=0.30)
    p.add_argument("--buy-end", type=float, default=0.70)
    p.add_argument("--buy-step", type=float, default=0.025)
    p.add_argument("--sell-start", type=float, default=0.30)
    p.add_argument("--sell-end", type=float, default=0.70)
    p.add_argument("--sell-step", type=float, default=0.025)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-eval-bars", type=int, default=0)
    p.add_argument("--sim-mode", choices=["position", "hold", "next_bar"], default=None)
    p.add_argument("--hold-bars", type=int, default=None)
    p.add_argument("--quality-infer", type=int, choices=[0, 1], default=None)
    p.add_argument("--ev-infer", type=int, choices=[0, 1], default=None)
    p.add_argument("--min-test-trades", type=int, default=100)
    p.add_argument("--min-recent-trades", type=int, default=10)
    p.add_argument("--min-test-pnl", type=float, default=0.0)
    p.add_argument("--min-recent-pnl", type=float, default=0.0)
    return p.parse_args()


def main():
    args = parse_args()
    start = time.perf_counter()

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if not args.data.exists():
        raise FileNotFoundError(args.data)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device("cpu")
    v9.DEVICE = device
    v9.THRESHOLD_MODE = "absolute"
    v9.SIM_MODE = args.sim_mode or str(ckpt.get("sim_mode", "position"))
    v9.HOLD_BARS = args.hold_bars if args.hold_bars is not None else int(ckpt.get("hold_bars", 12))
    arch = ckpt.get("arch", {})
    v9.QUALITY_INFER = args.quality_infer if args.quality_infer is not None else int(arch.get("quality_infer", 1))
    v9.EV_INFER = args.ev_infer if args.ev_infer is not None else int(arch.get("ev_infer", 0))

    arrays, meta = build_eval_arrays(args.data, ckpt, args.max_eval_bars)
    model, model_name = build_model(ckpt, device)
    seq_len = int(ckpt["seq_len"])

    scores = {}
    score_summaries = {}
    for split, data in arrays.items():
        buy_score, sell_score, prices = score_split(model, data, seq_len, args.batch_size)
        scores[split] = {"buy": buy_score, "sell": sell_score, "prices": prices}
        score_summaries[split] = summarize_scores(buy_score, sell_score)

    buy_thrs = threshold_grid(args.buy_start, args.buy_end, args.buy_step)
    sell_thrs = threshold_grid(args.sell_start, args.sell_end, args.sell_step)
    gates = {
        "min_test_trades": args.min_test_trades,
        "min_recent_trades": args.min_recent_trades,
        "min_test_pnl": args.min_test_pnl,
        "min_recent_pnl": args.min_recent_pnl,
    }
    sweep_df = run_sweep(scores, buy_thrs, sell_thrs, gates)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(args.out_csv, index=False)
    runtime_s = time.perf_counter() - start
    write_report(
        args.report,
        args.out_csv,
        args,
        ckpt,
        meta,
        arrays,
        score_summaries,
        sweep_df,
        runtime_s,
        model_name,
    )

    best = sweep_df.iloc[0]
    print(f"wrote_csv={args.out_csv}")
    print(f"wrote_report={args.report}")
    print(f"runtime_s={runtime_s:.1f}")
    print(f"rows={len(sweep_df)} gate_pass={int(sweep_df['gate_pass'].sum())}")
    print(
        "best="
        f"B>={best['buy_thr']:.3f} S>={best['sell_thr']:.3f} "
        f"TEST n={int(best['test_trades'])} pnl={best['test_pnl']:+.2f} "
        f"RECENT n={int(best['recent_trades'])} pnl={best['recent_pnl']:+.2f}"
    )


if __name__ == "__main__":
    main()
