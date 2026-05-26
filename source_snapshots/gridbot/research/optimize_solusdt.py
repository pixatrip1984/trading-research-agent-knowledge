"""
Búsqueda de parámetros óptimos para DynamicGridStrategy sobre SOLUSDT 5m.

Split: TRAIN 70% | TEST 30%  (cronológico, sin shuffle)
Criterio primario: Sharpe en TRAIN
Criterio secundario: PnL en TEST

Resultados guardados en results/SOLUSDT/grid_search_{timestamp}.csv

Uso:
    cd /home/dell/space/gridbot
    python3 research/optimize_solusdt.py
"""
from __future__ import annotations
import sys, time, itertools
from pathlib import Path

ROOT = Path(__file__).parent.parent          # /home/dell/space/gridbot
sys.path.insert(0, str(ROOT))                # permite: from backtest.engine import ...

import pandas as pd
import numpy as np
from backtest.engine import GridParams, run_backtest

DATA_PATH   = ROOT.parent / "quantum" / "assets" / "SOLUSDT" / "data" / "SOLUSDT_5min_full.csv"
RESULTS_DIR = ROOT / "results" / "SOLUSDT"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── espacio de parámetros ──────────────────────────────────────────────────────
PARAM_GRID = {
    "n_levels":            [3, 5, 10],
    "atr_period":          [14, 48, 144],    # 1h, 4h, 12h en barras 5m
    "atr_mult":            [0.5, 1.0, 2.0],
    "rebalance_threshold": [0.3, 0.6, 1.0],
}
LOT_SIZE = 1.0   # fijo para todos los runs


def load_data() -> pd.DataFrame:
    print(f"Cargando datos: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"],
                     usecols=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.dropna(subset=["close"]).sort_values("timestamp").reset_index(drop=True)
    print(f"  {len(df):,} barras  "
          f"[{df['timestamp'].iloc[0].date()} → {df['timestamp'].iloc[-1].date()}]")
    return df


def main():
    df = load_data()

    # Split cronológico 70/30
    n_train = int(len(df) * 0.70)
    df_train = df.iloc[:n_train].reset_index(drop=True)
    df_test  = df.iloc[n_train:].reset_index(drop=True)
    print(f"  TRAIN {len(df_train):,} barras "
          f"({df_train['timestamp'].iloc[0].date()} → {df_train['timestamp'].iloc[-1].date()})")
    print(f"  TEST  {len(df_test):,} barras "
          f"({df_test['timestamp'].iloc[0].date()} → {df_test['timestamp'].iloc[-1].date()})\n")

    keys   = list(PARAM_GRID.keys())
    combos = list(itertools.product(*[PARAM_GRID[k] for k in keys]))
    total  = len(combos)
    print(f"Evaluando {total} combinaciones...\n")

    rows = []
    t0 = time.time()

    for idx, vals in enumerate(combos):
        p = dict(zip(keys, vals))
        params = GridParams(
            n_levels            = p["n_levels"],
            atr_period          = p["atr_period"],
            atr_mult            = p["atr_mult"],
            lot_size            = LOT_SIZE,
            max_inventory       = p["n_levels"] * LOT_SIZE * 2,   # 2× n_levels
            rebalance_threshold = p["rebalance_threshold"],
        )

        try:
            tr = run_backtest(df_train, params)
            te = run_backtest(df_test,  params)
        except Exception as exc:
            print(f"  [{idx+1}/{total}] ERROR {exc}")
            continue

        rows.append({
            "n_levels":            p["n_levels"],
            "atr_period":          p["atr_period"],
            "atr_mult":            p["atr_mult"],
            "rebalance_threshold": p["rebalance_threshold"],
            "max_inventory":       params.max_inventory,
            # train
            "train_sharpe":  tr["sharpe"],
            "train_pnl":     tr["total_pnl"],
            "train_cycles":  tr["n_cycles"],
            "train_dd":      tr["max_drawdown"],
            # test
            "test_sharpe":   te["sharpe"],
            "test_pnl":      te["total_pnl"],
            "test_cycles":   te["n_cycles"],
            "test_dd":       te["max_drawdown"],
        })

        elapsed = time.time() - t0
        eta     = elapsed / (idx + 1) * (total - idx - 1)
        print(f"  [{idx+1:3d}/{total}] "
              f"n={p['n_levels']:2d} atr={p['atr_period']:3d}×{p['atr_mult']:.1f} "
              f"reb={p['rebalance_threshold']:.1f}  │  "
              f"TR sharpe={tr['sharpe']:+.2f} pnl={tr['total_pnl']:+8.1f}  │  "
              f"TE pnl={te['total_pnl']:+8.1f}  ETA={eta:.0f}s")

    if not rows:
        print("Sin resultados.")
        return

    results = pd.DataFrame(rows).sort_values("train_sharpe", ascending=False).reset_index(drop=True)

    ts       = pd.Timestamp.now().strftime("%Y%m%d_%H%M")
    out_path = RESULTS_DIR / f"grid_search_{ts}.csv"
    results.to_csv(out_path, index=False)
    print(f"\nGuardado → {out_path}")

    cols_show = ["n_levels", "atr_period", "atr_mult", "rebalance_threshold",
                 "train_sharpe", "train_pnl", "test_pnl", "test_sharpe", "test_dd"]

    print("\n══ TOP 10 — Sharpe TRAIN ══")
    print(results[cols_show].head(10).to_string(index=False))

    print("\n══ TOP 10 — PnL TEST ══")
    print(results.sort_values("test_pnl", ascending=False)[cols_show].head(10).to_string(index=False))

    best = results.iloc[0]
    print(f"\n★  MEJOR (Sharpe TRAIN): "
          f"n_levels={int(best.n_levels)}  atr={int(best.atr_period)}×{best.atr_mult:.1f}  "
          f"reb={best.rebalance_threshold:.1f}  │  "
          f"train_sharpe={best.train_sharpe:+.2f}  train_pnl={best.train_pnl:+.1f}  "
          f"test_pnl={best.test_pnl:+.1f}")


if __name__ == "__main__":
    main()
