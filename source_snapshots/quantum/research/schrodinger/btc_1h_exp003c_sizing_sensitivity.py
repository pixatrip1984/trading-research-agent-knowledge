"""
EXP-003c — Sensitivity Analysis: Parámetros de Position Sizing (v5)
====================================================================
Pregunta: ¿El beneficio de v5 (+129 vs v4) es robusto al rango de
parámetros de sizing (prob_ref, max_mult, min_mult), o es un artefacto
puntual de los valores elegidos (0.6, 0.25, 2.0)?

Método:
    1. Cargar datos + features una sola vez.
    2. Extraer todas las entries (v4 signal) una sola vez.
    3. Por cada fold WF, entrenar un GB una sola vez → guardar (pnl, prob) test.
    4. Para cada config del grid, aplicar apply_prob_sizing sobre los pares
       (pnl, prob) ya calculados → sin re-entrenar, barrido eficiente.
    5. Reportar: total WF, n_folds_improved, n_folds_pos para cada config.

Grid:
    prob_ref:    [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    max_mult:    [1.5, 2.0, 2.5, 3.0]
    min_mult:    [0.0, 0.10, 0.25, 0.50]
    → 6 × 4 × 4 = 96 configs

Baseline v4: multiplier = 1.0 para todos (total = sum(pnl))

Resultado esperado:
    - ≥ 70% de configs superan el baseline v4 (+321)
    - El pico no es estrecho (± 0.1 en prob_ref sigue ganando)
    - min_mult tiene efecto menor que max_mult y prob_ref
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

HERE     = Path(__file__).parent
REPO     = HERE.parent.parent
DATA_BTC = Path(os.getenv("DATA_BTC",
    str(REPO / "assets/BTCUSDT/data/BTCUSDT_1h_20210101_20260425_binance.csv")))
OUT_DIR  = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)

FEE         = 0.0004
SLIPPAGE    = 0.0002
TOTAL_FEE   = FEE + SLIPPAGE
BASE_POS    = 1_000.0

DEFAULTS = {
    "w_equil"      : 168,
    "w_laplace"    : 48,
    "z_entry"      : 1.6,
    "z_exit"       : 0.3,
    "z_sl"         : 1.5,
    "vol_cap"      : 2.5,
    "tunnel_bars"  : 6,
    "tunnel_thr"   : 2.5,
    "drift_thr"    : 1.5,
    "w_trend"      : 720,
    "eq_vel_thr"   : 0.20,
    "eq_vel_win"   : 24,
    "short_mom_thr": 0.5,
    "w_mom"        : 48,
}

WF_FOLDS = [
    ("A", "2021-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("B", "2021-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("C", "2021-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("D", "2021-01-01", "2025-12-31", "2026-01-01", "2026-04-25"),
]

FEATURE_COLS = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168", "direction",
]

GRID_PROB_REF  = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
GRID_MAX_MULT  = [1.5, 2.0, 2.5, 3.0]
GRID_MIN_MULT  = [0.0, 0.10, 0.25, 0.50]

V5_DEFAULTS = (0.60, 2.0, 0.25)  # prob_ref, max_mult, min_mult


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def load_btc() -> pd.DataFrame:
    df = pd.read_csv(DATA_BTC, parse_dates=["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    return df


def compute_features(df: pd.DataFrame, p: dict = DEFAULTS) -> pd.DataFrame:
    c, r = df["close"].copy(), df["log_ret"].copy()
    we, wl = p["w_equil"], p["w_laplace"]

    x0       = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x  = c - x0
    b_price  = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-2)
    lz_price = delta_x / b_price

    b_ret    = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
    V_qho    = 0.5 * lz_price ** 2

    vol_curr  = r.abs().rolling(24,  min_periods=4).mean()
    vol_base  = r.abs().rolling(we,  min_periods=24).mean()
    vol_ratio = vol_curr / (vol_base + 1e-10)

    thr = p["tunnel_thr"]; tb = p["tunnel_bars"]
    in_tunnel = (lz_price.abs() > thr).rolling(tb, min_periods=1).max().astype(bool)

    quantum_drift = (np.log(c / c.shift(p["w_trend"])).fillna(0) /
                     (b_ret * np.sqrt(p["w_trend"]) + 1e-6))

    eq_velocity  = x0.diff(p["eq_vel_win"]) / (b_price + 1e-2)
    equil_static = eq_velocity.abs() < p["eq_vel_thr"]

    w_mom = p["w_mom"]
    qdrift_48  = (np.log(c / c.shift(w_mom)).fillna(0) /
                  (b_ret * np.sqrt(w_mom) + 1e-6))
    qdrift_168 = (np.log(c / c.shift(168)).fillna(0) /
                  (b_ret * np.sqrt(168) + 1e-6))
    qdrift_336 = (np.log(c / c.shift(336)).fillna(0) /
                  (b_ret * np.sqrt(336) + 1e-6))

    k_t_rel    = 1.0 / lz_price.rolling(24, min_periods=6).std().clip(lower=0.01)
    mom_24     = np.log(c / c.shift(24)).fillna(0)
    mom_168    = np.log(c / c.shift(168)).fillna(0)
    lz_min_24  = lz_price.rolling(24,  min_periods=1).min()
    lz_min_168 = lz_price.rolling(168, min_periods=1).min()

    out = df.copy()
    out["x0"]           = x0
    out["b_price"]      = b_price
    out["lz_price"]     = lz_price
    out["b_ret"]        = b_ret
    out["V_qho"]        = V_qho
    out["vol_ratio"]    = vol_ratio
    out["in_tunnel"]    = in_tunnel
    out["quantum_drift"]= quantum_drift
    out["eq_velocity"]  = eq_velocity
    out["equil_static"] = equil_static
    out["qdrift_48"]    = qdrift_48
    out["qdrift_168"]   = qdrift_168
    out["qdrift_336"]   = qdrift_336
    out["k_t_rel"]      = k_t_rel
    out["mom_24"]       = mom_24
    out["mom_168"]      = mom_168
    out["lz_min_24"]    = lz_min_24
    out["lz_min_168"]   = lz_min_168
    return out


def extract_all_entries(df: pd.DataFrame, p: dict = DEFAULTS) -> pd.DataFrame:
    z_en  = p["z_entry"]; z_ex = p["z_exit"]; z_sl = p["z_sl"]
    vc    = p["vol_cap"];  dt   = p["drift_thr"]; smt = p["short_mom_thr"]

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    eq_st = df["equil_static"].values
    qmom  = df["qdrift_48"].values
    close = df["close"].values
    ts    = df["timestamp"].values
    n     = len(lz)

    records = []; state = 0; entry_px = None; entry_idx = None

    for i in range(n):
        lz_i = lz[i]
        if not np.isfinite(lz_i): continue
        dr_i  = drift[i] if np.isfinite(drift[i]) else 0.0
        eq_i  = bool(eq_st[i]) if np.isfinite(eq_st[i]) else False
        qm_i  = qmom[i] if np.isfinite(qmom[i]) else 0.0
        bull  = dr_i > dt; bear = dr_i < -dt; eq = not (bull or bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc and eq_i:
                if lz_i < -z_en and (eq or bull):
                    state = 1; entry_px = close[i]; entry_idx = i
                elif lz_i > z_en and (eq or bear) and qm_i <= smt:
                    state = -1; entry_px = close[i]; entry_idx = i

        elif state == 1:
            if lz_i < -(z_en + z_sl) or lz_i > -z_ex or bool(tun[i]) or bear:
                gross = BASE_POS * (close[i] - entry_px) / entry_px
                pnl   = gross - 2 * TOTAL_FEE * BASE_POS
                row   = {"timestamp": ts[entry_idx], "direction": 1.0,
                         "entry_px": entry_px, "exit_px": close[i],
                         "pnl": pnl, "label": int(pnl > 0)}
                for col in FEATURE_COLS[:-1]:
                    if col in df.columns:
                        v = float(df[col].iloc[entry_idx])
                        row[col] = v if np.isfinite(v) else 0.0
                records.append(row); state = 0

        else:
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or bull:
                gross = BASE_POS * (entry_px - close[i]) / entry_px
                pnl   = gross - 2 * TOTAL_FEE * BASE_POS
                row   = {"timestamp": ts[entry_idx], "direction": -1.0,
                         "entry_px": entry_px, "exit_px": close[i],
                         "pnl": pnl, "label": int(pnl > 0)}
                for col in FEATURE_COLS[:-1]:
                    if col in df.columns:
                        v = float(df[col].iloc[entry_idx])
                        row[col] = v if np.isfinite(v) else 0.0
                records.append(row); state = 0

    df_e = pd.DataFrame(records)
    if not df_e.empty:
        df_e["timestamp"] = pd.to_datetime(df_e["timestamp"], utc=True)
    return df_e


def train_gb(df_train: pd.DataFrame) -> HistGradientBoostingClassifier:
    avail = [f for f in FEATURE_COLS if f in df_train.columns]
    X = df_train[avail].values.astype(float)
    y = df_train["label"].values
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3,
                                         min_samples_leaf=8, class_weight="balanced",
                                         random_state=42)
    gb.fit(X, y)
    return gb


def apply_prob_sizing(pnl_arr: np.ndarray, prob_arr: np.ndarray,
                      prob_ref: float, min_mult: float, max_mult: float) -> float:
    mult = np.clip(prob_arr / prob_ref, min_mult, max_mult)
    return float((pnl_arr * mult).sum())


def print_heatmap(df_grid: pd.DataFrame, fixed_min_mult: float = 0.25):
    """Imprime tabla (prob_ref × max_mult) para un min_mult fijo."""
    sub = df_grid[df_grid["min_mult"] == fixed_min_mult].copy()
    pivot = sub.pivot(index="prob_ref", columns="max_mult", values="total_wf")
    print(f"\n  Heatmap total_wf  [min_mult={fixed_min_mult}]")
    header = f"  {'prob_ref':>8}" + "".join(f"  max={m:<4}" for m in GRID_MAX_MULT)
    print(header)
    for idx in pivot.index:
        row_str = f"  {idx:>8.2f}"
        for col in GRID_MAX_MULT:
            val = pivot.loc[idx, col] if col in pivot.columns else float("nan")
            row_str += f"  {val:>8.1f}"
        print(row_str)


def run_exp003c():
    print("=" * 70)
    print("EXP-003c — Sensitivity Analysis: Position Sizing Parameters (v5)")
    print("=" * 70)
    print(f"\nGrid: prob_ref={GRID_PROB_REF}")
    print(f"      max_mult={GRID_MAX_MULT}")
    print(f"      min_mult={GRID_MIN_MULT}")
    print(f"      Total configs: {len(GRID_PROB_REF)*len(GRID_MAX_MULT)*len(GRID_MIN_MULT)}")

    print("\n[1/3] Cargando datos y computando features...")
    df_raw = load_btc()
    df     = compute_features(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    print("[2/3] Extrayendo entries (v4 signal)...")
    df_all = extract_all_entries(df)
    n_all  = len(df_all); n_pos = int(df_all["label"].sum())
    print(f"  Total entries: {n_all} | WR={n_pos/n_all:.1%}")

    print("[3/3] Walk-forward: entrenar GB por fold → barrer grid de sizing...")

    # Por fold, guardamos (pnl_arr, prob_arr, pnl_v4, auc)
    fold_data = []
    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_all["timestamp"]
        df_tr  = df_all[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_all[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()

        if len(df_tr) < 20 or len(df_te) < 3:
            print(f"  Fold {fold_name}: SKIP (datos insuficientes)")
            continue

        avail  = [f for f in FEATURE_COLS if f in df_tr.columns]
        gb     = train_gb(df_tr)
        X_te   = df_te[avail].values.astype(float)
        y_te   = df_te["label"].values
        gb_prob = gb.predict_proba(X_te)[:, 1]
        auc    = roc_auc_score(y_te, gb_prob) if len(np.unique(y_te)) > 1 else 0.5

        pnl_v4 = float(df_te["pnl"].sum())
        pnl_arr = df_te["pnl"].values.copy()

        print(f"  Fold {fold_name}: n_te={len(df_te)} AUC={auc:.4f} pnl_v4={pnl_v4:+.2f}")
        fold_data.append({
            "fold"  : fold_name,
            "pnl_v4": pnl_v4,
            "pnl_arr": pnl_arr,
            "prob_arr": gb_prob,
            "auc"   : auc,
        })

    total_v4 = sum(fd["pnl_v4"] for fd in fold_data)
    print(f"\n  v4 baseline total: {total_v4:+.2f}  ({sum(1 for fd in fold_data if fd['pnl_v4']>0)}/4 folds+)")

    # Barrer grid
    grid_results = []
    for pr in GRID_PROB_REF:
        for mxm in GRID_MAX_MULT:
            for mnm in GRID_MIN_MULT:
                fold_pnls = []
                for fd in fold_data:
                    pnl_v5 = apply_prob_sizing(fd["pnl_arr"], fd["prob_arr"], pr, mnm, mxm)
                    fold_pnls.append(pnl_v5)

                total_v5   = sum(fold_pnls)
                n_pos      = sum(1 for p in fold_pnls if p > 0)
                n_improved = sum(1 for fd, pv5 in zip(fold_data, fold_pnls)
                                 if pv5 > fd["pnl_v4"])
                grid_results.append({
                    "prob_ref"   : pr,
                    "max_mult"   : mxm,
                    "min_mult"   : mnm,
                    "total_wf"   : round(total_v5, 2),
                    "delta_v4"   : round(total_v5 - total_v4, 2),
                    "folds_pos"  : n_pos,
                    "folds_improved": n_improved,
                    "fold_pnls"  : [round(p, 2) for p in fold_pnls],
                })

    df_grid = pd.DataFrame(grid_results)

    # Estadísticas globales
    n_beat_v4    = (df_grid["total_wf"] > total_v4).sum()
    n_4folds_imp = (df_grid["folds_improved"] == len(fold_data)).sum()
    n_3folds_pos = (df_grid["folds_pos"] >= 3).sum()
    pct_beat     = n_beat_v4 / len(df_grid) * 100

    print(f"\n{'='*70}")
    print("RESULTADOS SENSITIVITY ANALYSIS")
    print(f"{'='*70}")
    print(f"\n  Total configs evaluadas: {len(df_grid)}")
    print(f"  Configs que superan v4 ({total_v4:+.0f}): {n_beat_v4}/{len(df_grid)} ({pct_beat:.0f}%)")
    print(f"  Configs con 4/4 folds mejorados:    {n_4folds_imp}/{len(df_grid)}")
    print(f"  Configs con ≥3/4 folds positivos:   {n_3folds_pos}/{len(df_grid)}")

    # Top 10 configs
    top10 = df_grid.nlargest(10, "total_wf")
    print("\n  TOP 10 configs (por total WF):")
    print(f"  {'rank':>4}  {'prob_ref':>8}  {'max_mult':>8}  {'min_mult':>8}  "
          f"{'total_wf':>10}  {'delta_v4':>10}  {'folds_imp':>9}  {'folds_pos':>9}")
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        print(f"  {rank:>4}  {row.prob_ref:>8.2f}  {row.max_mult:>8.1f}  {row.min_mult:>8.2f}  "
              f"  {row.total_wf:>10.1f}  {row.delta_v4:>+10.1f}  "
              f"{row.folds_improved:>9}  {row.folds_pos:>9}")

    # V5-default en el grid
    v5_row = df_grid[
        (df_grid["prob_ref"] == 0.60) &
        (df_grid["max_mult"] == 2.0) &
        (df_grid["min_mult"] == 0.25)
    ]
    if not v5_row.empty:
        r = v5_row.iloc[0]
        print(f"\n  Config v5 actual (0.60, 2.0, 0.25):")
        print(f"    total_wf={r.total_wf:+.2f}  delta_v4={r.delta_v4:+.2f}  "
              f"folds_improved={r.folds_improved}  fold_pnls={r.fold_pnls}")

    # Heatmap para min_mult=0.25 (default)
    print_heatmap(df_grid, fixed_min_mult=0.25)
    print_heatmap(df_grid, fixed_min_mult=0.10)

    # Análisis de sensibilidad por dimensión (marginalizar las otras dos)
    print("\n  Sensibilidad marginal por parámetro (media de total_wf sobre los otros dos):")
    for param, vals in [("prob_ref", GRID_PROB_REF), ("max_mult", GRID_MAX_MULT), ("min_mult", GRID_MIN_MULT)]:
        means = []
        for v in vals:
            sub = df_grid[df_grid[param] == v]["total_wf"]
            means.append((v, sub.mean(), sub.std()))
        print(f"\n    {param}:")
        for v, m, s in means:
            bar = "█" * max(0, int((m - total_v4) / 5))
            print(f"      {v:>6.2f}:  mean={m:>7.1f}  std={s:>6.1f}  Δv4={m-total_v4:>+7.1f}  {bar}")

    # Decisión
    print(f"\n{'='*70}")
    if pct_beat >= 70:
        decision = (f"ROBUSTO — {pct_beat:.0f}% de configs ({n_beat_v4}/{len(df_grid)}) "
                    f"superan v4. El beneficio es estructural, no artefacto de parámetros.")
    elif pct_beat >= 40:
        decision = (f"MODERADO — {pct_beat:.0f}% de configs superan v4. El beneficio existe "
                    f"pero requiere selección cuidadosa de parámetros.")
    else:
        decision = (f"FRÁGIL — solo {pct_beat:.0f}% de configs superan v4. El resultado v5 "
                    f"es sensible a los parámetros elegidos.")

    print(f"Decisión: {decision}")
    print(f"{'='*70}")

    out = {
        "experiment"  : "EXP-003c",
        "v4_baseline" : round(total_v4, 2),
        "n_configs"   : len(df_grid),
        "n_beat_v4"   : int(n_beat_v4),
        "pct_beat_v4" : round(pct_beat, 1),
        "n_4folds_imp": int(n_4folds_imp),
        "n_3folds_pos": int(n_3folds_pos),
        "top10"       : top10[["prob_ref","max_mult","min_mult","total_wf",
                                "delta_v4","folds_improved","folds_pos"]
                              ].to_dict(orient="records"),
        "decision"    : decision,
        "fold_aucs"   : {fd["fold"]: round(fd["auc"], 4) for fd in fold_data},
        "grid_full"   : df_grid[["prob_ref","max_mult","min_mult","total_wf",
                                  "delta_v4","folds_improved","folds_pos"]
                                ].to_dict(orient="records"),
    }

    out_path = OUT_DIR / "exp003c_sizing_sensitivity.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResultados guardados: {out_path}")
    return out


if __name__ == "__main__":
    run_exp003c()
