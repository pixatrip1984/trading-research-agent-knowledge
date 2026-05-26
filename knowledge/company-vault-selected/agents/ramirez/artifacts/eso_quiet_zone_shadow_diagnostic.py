#!/usr/bin/env python3
"""
CPU-only diagnostic for ESO quiet-zone blocked funding candidates.

Reads local FundingRateLive logs and historical replay rows. It does not call
Bybit, place orders, edit live config, or require secrets.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_REPO = Path("/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order")
DEFAULT_OUT_DIR = Path("/home/dell/space/company-vault/agents/ramirez/artifacts")

TOP_FR_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .*?"
    r"Ciclo: 0 señales \| pos=(?P<pos>\d+/\d+) \| top-FR: (?P<items>.*)$"
)
ITEM_RE = re.compile(
    r"(?P<symbol>[A-Z0-9]+USDT)\((?P<fr>-?\d+\.\d+)/(?P<thr>\d+\.\d+)="
    r"(?P<ratio>\d+\.\d+)x (?P<reason>[a-zA-Z0-9_?]+)"
    r"(?: ema=(?P<ema>[+-]\d+\.\d+)%)?\)"
)
GATE_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .*?"
    r"ESO vol gate: (?P<state>ALLOW|BLOCK \(quiet zone\))"
)
BTC_HAM_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .*?"
    r"\[BTC-Ham\] Rechazo (?P<reason>[a-zA-Z0-9_]+) \| "
    r"z=(?P<z>[+-]?\d+\.\d+) al_skew=(?P<al>[+-]?\d+\.\d+) "
    r"curv=(?P<curv>[+-]?\d+\.\d+) eff=(?P<eff>[+-]?\d+\.\d+)"
)
SIGNAL_RE = re.compile(r"Ciclo: (?P<n>\d+) señal")


def parse_logs(
    repo: Path,
    log_glob: str,
    min_ratio: float,
    min_ema_gap: float,
    symbol_filter: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    gate_counts = Counter()
    btc_ham_reasons = Counter()
    signal_cycles = 0
    files = sorted((repo / "data" / "logs").glob(log_glob))

    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        for line in text.splitlines():
            gate = GATE_RE.search(line)
            if gate:
                gate_counts[gate.group("state")] += 1
            ham = BTC_HAM_RE.search(line)
            if ham:
                btc_ham_reasons[ham.group("reason")] += 1
            sig = SIGNAL_RE.search(line)
            if sig and int(sig.group("n")) > 0:
                signal_cycles += 1
            match = TOP_FR_RE.search(line)
            if not match:
                continue
            for item in ITEM_RE.finditer(match.group("items")):
                symbol = item.group("symbol")
                if symbol_filter and symbol != symbol_filter:
                    continue
                fr = float(item.group("fr"))
                thr = float(item.group("thr"))
                ratio = float(item.group("ratio"))
                ema_gap = float(item.group("ema")) if item.group("ema") is not None else None
                reason = item.group("reason")
                prelim_buy_ok = fr < -thr and ema_gap is not None and ema_gap >= min_ema_gap
                quiet_block = reason == "btc_vol_gate_quiet_zone"
                shadow_exception = prelim_buy_ok and quiet_block and ratio >= min_ratio
                rows.append(
                    {
                        "source_log": str(path),
                        "timestamp": match.group("ts"),
                        "pos": match.group("pos"),
                        "symbol": symbol,
                        "funding": fr,
                        "threshold": thr,
                        "ratio": ratio,
                        "ema_gap_pct": ema_gap,
                        "reason": reason,
                        "prelim_buy_ok": prelim_buy_ok,
                        "quiet_zone_block": quiet_block,
                        "shadow_exception_candidate": shadow_exception,
                    }
                )

    summary = {
        "files_read": [str(p) for p in files],
        "gate_counts": dict(gate_counts),
        "btc_ham_rejection_reasons": dict(btc_ham_reasons),
        "signal_cycles": signal_cycles,
        "top_fr_items": len(rows),
        "symbol_counts": dict(Counter(row["symbol"] for row in rows)),
        "reason_counts": dict(Counter(row["reason"] for row in rows)),
        "prelim_buy_ok": sum(1 for row in rows if row["prelim_buy_ok"]),
        "quiet_zone_blocks": sum(1 for row in rows if row["quiet_zone_block"]),
        "shadow_exception_candidates": sum(1 for row in rows if row["shadow_exception_candidate"]),
    }
    return rows, summary


def aggregate_replay(rows_path: Path) -> list[dict]:
    if not rows_path.exists():
        return []
    grouped: dict[str, list[dict]] = defaultdict(list)
    with rows_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped[row["label"]].append(row)

    out = []
    for label, rows in grouped.items():
        pnls = [float(r["net_pnl"]) for r in rows if r.get("net_pnl")]
        trades = [int(float(r["trades"])) for r in rows if r.get("trades")]
        tpd = [float(r["trades_per_day"]) for r in rows if r.get("trades_per_day")]
        dd = [float(r["max_dd_pct"]) for r in rows if r.get("max_dd_pct")]
        out.append(
            {
                "label": label,
                "windows": len(rows),
                "positive_windows": sum(1 for pnl in pnls if pnl > 0),
                "total_pnl": round(sum(pnls), 3),
                "total_trades": sum(trades),
                "avg_trades_per_day": round(sum(tpd) / len(tpd), 3) if tpd else 0.0,
                "max_dd_pct": round(max(dd), 2) if dd else 0.0,
            }
        )
    out.sort(key=lambda item: item["total_pnl"], reverse=True)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_log",
        "timestamp",
        "pos",
        "symbol",
        "funding",
        "threshold",
        "ratio",
        "ema_gap_pct",
        "reason",
        "prelim_buy_ok",
        "quiet_zone_block",
        "shadow_exception_candidate",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict], summary: dict, replay: list[dict], args) -> None:
    by_label = {row["label"]: row for row in replay}
    baseline = by_label.get("baseline_cd2") or by_label.get("baseline_long_only_p70")
    vol = by_label.get("vol_p30_ref") or by_label.get("N4_vol_p30_cd2")
    current_candidates = [row for row in rows if row["shadow_exception_candidate"]]

    if current_candidates:
        decision = "shadow-test parameterized exception; keep live quiet-zone gate unchanged"
    elif summary["quiet_zone_blocks"]:
        decision = "narrow; quiet-zone blocks top funding candidates but no ratio/EMA exception fired"
    else:
        decision = "keep gate; current top funding blockage is not quiet-zone exception material"

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "hypothesis": (
            "If an alt funding candidate is extreme and trend-aligned while BTC is in the ESO "
            "quiet zone, then a paper-only quiet-zone exception may recover operator frequency "
            "without paying the full no-gate drawdown cost."
        ),
        "gate_shadow_rule": {
            "side": "Buy",
            "symbol_scope": "funding alts only",
            "symbol_filter": args.symbol or "ALL_TOP_FR",
            "funding_ratio_min": args.min_ratio,
            "ema_gap_min_pct": args.min_ema_gap,
            "live_change": False,
        },
        "live_log_summary": summary,
        "historical_replay_reference": {
            "source": str(args.replay_rows),
            "baseline": baseline,
            "vol_p30_gate": vol,
            "note": "Replay rows are historical validation evidence for the gate mechanism; current live decision still requires paper/shadow validation.",
        },
        "current_shadow_candidates": current_candidates[-10:],
        "handoff": {
            "operator": "Gutierrez",
            "next_stage": "paper/shadow only",
            "stop_rule": [
                "Stop if shadow exceptions produce fewer than 5 closed candidates in 14 days.",
                "Stop if net after fee/slippage is negative over the first 5 closed shadow candidates.",
                "Stop if exception candidates cluster only in API-rate-limited or stale-data windows.",
            ],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--log-glob", default="funding_live_2026052*.log")
    parser.add_argument(
        "--replay-rows",
        type=Path,
        default=DEFAULT_REPO / "data" / "replay" / "param_sweep_eso_v2_rows.csv",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-ratio", type=float, default=2.0)
    parser.add_argument("--min-ema-gap", type=float, default=0.0)
    parser.add_argument("--symbol", default="", help="Optional symbol filter, e.g. SIGNUSDT")
    parser.add_argument("--output-stem", default="2026-05-21-eso-quiet-zone-shadow-diagnostic")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, summary = parse_logs(args.repo, args.log_glob, args.min_ratio, args.min_ema_gap, args.symbol)
    replay = aggregate_replay(args.replay_rows)
    csv_path = args.out_dir / f"{args.output_stem}.csv"
    json_path = args.out_dir / f"{args.output_stem}.json"
    write_csv(csv_path, rows)
    write_report(json_path, rows, summary, replay, args)
    print(f"rows={len(rows)} shadow_candidates={summary['shadow_exception_candidates']}")
    print(f"wrote_csv={csv_path}")
    print(f"wrote_json={json_path}")


if __name__ == "__main__":
    main()
