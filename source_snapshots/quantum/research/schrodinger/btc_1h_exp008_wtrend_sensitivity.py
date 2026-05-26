"""
EXP-008 — w_trend Sensitivity: ¿Un lookback más largo mejora Fold D?
======================================================================
Diagnóstico EXP-006b: Los LONGs perdedores de 2026 entran con quantum_drift
positivo (0.8-1.1) porque el lookback de 30 días (w_trend=720h) aún muestra
momentum positivo al inicio del bear. Un lookback más largo (60d o 90d)
habría detectado antes la tendencia bajista.

Hipótesis:
  quantum_drift con w_trend=1440h (60d) o w_trend=2160h (90d) clasifica
  correctamente los LONGs de 2026 como "bear" en el momento de entrada,
  sin reclasificar incorrectamente los LONGs buenos de 2025 como "bear".

Predicción:
  - w_trend=2160h: Fold D mejora (LONGs bloqueados), sin daño significativo en A/B/C
  - Si el daño en A/B/C es < mejora en D → considerar cambio de parámetro

Método:
  Evaluar walk-forward con w_trend ∈ [360, 720, 1080, 1440, 2160, 4320]
  (15d, 30d, 45d, 60d, 90d, 180d). Todas las otras condiciones = v5b defaults.
  Reportar por fold: entries, PnL, n_LONGs_blocked, n_SHORTs_blocked.

Importante: No re-entrenar GB (usar sizing uniforme = v4 baseline).
Comparación limpia: solo el filtro de drift cambia.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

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
    "w_trend"      : 720,     # ← variado en este experimento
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

W_TREND_CANDIDATES = [360, 720, 1080, 1440, 2160, 4320]  # 15d, 30d, 45d, 60d, 90d, 180d


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def load_btc() -> pd.DataFrame:
    df = pd.read_csv(DATA_BTC, parse_dates=["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    return df


def compute_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    c, r = df["close"].copy(), df["log_ret"].copy()
    we, wl = p["w_equil"], p["w_laplace"]

    x0       = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x  = c - x0
    b_price  = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-2)
    lz_price = delta_x / b_price
    b_ret    = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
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

    out = df.copy()
    out["lz_price"]     = lz_price
    out["b_ret"]        = b_ret
    out["b_price"]      = b_price
    out["vol_ratio"]    = vol_ratio
    out["in_tunnel"]    = in_tunnel
    out["quantum_drift"]= quantum_drift
    out["eq_velocity"]  = eq_velocity
    out["equil_static"] = equil_static
    out["qdrift_48"]    = qdrift_48
    return out


def run_signal(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """
    Simula v4 signal con los parámetros dados. Retorna DataFrame de entries/exits con PnL.
    """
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
                records.append({"timestamp": ts[entry_idx], "direction": 1,
                                 "pnl": pnl, "entry_px": entry_px, "exit_px": close[i]})
                state = 0

        else:
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or bull:
                gross = BASE_POS * (entry_px - close[i]) / entry_px
                pnl   = gross - 2 * TOTAL_FEE * BASE_POS
                records.append({"timestamp": ts[entry_idx], "direction": -1,
                                 "pnl": pnl, "entry_px": entry_px, "exit_px": close[i]})
                state = 0

    df_e = pd.DataFrame(records)
    if not df_e.empty:
        df_e["timestamp"] = pd.to_datetime(df_e["timestamp"], utc=True)
    return df_e


def fold_stats(df_entries: pd.DataFrame) -> dict:
    if len(df_entries) == 0:
        return {"n": 0, "pnl": 0.0, "wr": 0.0, "n_long": 0, "n_short": 0,
                "pnl_long": 0.0, "pnl_short": 0.0}
    n_long  = (df_entries["direction"] == 1).sum()
    n_short = (df_entries["direction"] == -1).sum()
    return {
        "n"        : len(df_entries),
        "pnl"      : round(float(df_entries["pnl"].sum()), 2),
        "wr"       : round(float((df_entries["pnl"] > 0).mean()), 3),
        "n_long"   : int(n_long),
        "n_short"  : int(n_short),
        "pnl_long" : round(float(df_entries[df_entries["direction"] == 1]["pnl"].sum()), 2),
        "pnl_short": round(float(df_entries[df_entries["direction"] == -1]["pnl"].sum()), 2),
    }


def run_exp008():
    print("=" * 70)
    print("EXP-008 — w_trend Sensitivity: Detección Macro Bear en Fold D")
    print("=" * 70)
    print(f"\nCandidatos w_trend: {W_TREND_CANDIDATES} horas")
    print(f"  (15d, 30d, 45d, 60d, 90d, 180d)")

    print("\n[1/2] Cargando datos...")
    df_raw = load_btc()
    print(f"  {len(df_raw):,} barras | {df_raw['timestamp'].min()} → {df_raw['timestamp'].max()}")

    print("\n[2/2] Evaluando walk-forward por w_trend...")
    all_results = {}

    header = f"  {'w_trend':>8}  {'days':>5}  " + \
             "  ".join(f"{'F'+f+'-n':>7} {'F'+f+'-pnl':>9}" for f,*_ in WF_FOLDS) + \
             f"  {'TOTAL':>10}  {'folds+':>7}"
    print(f"\n{header}")
    print("  " + "-" * (len(header) - 2))

    for wt in W_TREND_CANDIDATES:
        p = dict(DEFAULTS); p["w_trend"] = wt
        df = compute_features(df_raw, p)
        df_entries = run_signal(df, p)

        fold_pnls = []
        fold_info = {}
        for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
            if df_entries.empty:
                fs = fold_stats(pd.DataFrame())
            else:
                mask = ((df_entries["timestamp"] >= _ts(te_start)) &
                        (df_entries["timestamp"] <= _ts(te_end)))
                fs = fold_stats(df_entries[mask])
            fold_pnls.append(fs["pnl"])
            fold_info[fold_name] = fs

        total   = sum(fold_pnls)
        n_pos   = sum(1 for p_ in fold_pnls if p_ > 0)
        all_results[wt] = {"fold_info": fold_info, "total": total, "n_pos": n_pos}

        row = f"  {wt:>8}  {wt//24:>5d}  "
        for fn, *_ in WF_FOLDS:
            row += f"  {fold_info[fn]['n']:>7}  {fold_info[fn]['pnl']:>+9.1f}"
        row += f"  {total:>+10.1f}  {n_pos:>7}"
        marker = " ← BEST" if total == max(r["total"] for r in all_results.values()) else ""
        print(row + marker)

    # Desglose LONG/SHORT para cada w_trend en Fold D
    print(f"\n  Fold D — Desglose LONG/SHORT por w_trend:")
    print(f"  {'w_trend':>8}  {'n_long':>8}  {'pnl_long':>10}  {'n_short':>8}  {'pnl_short':>10}  {'pnl_total':>10}")
    for wt in W_TREND_CANDIDATES:
        fd = all_results[wt]["fold_info"]["D"]
        print(f"  {wt:>8}  {fd['n_long']:>8}  {fd['pnl_long']:>+10.2f}  "
              f"{fd['n_short']:>8}  {fd['pnl_short']:>+10.2f}  {fd['pnl']:>+10.2f}")

    # Resumen de ganancia/pérdida vs v4 baseline (w_trend=720)
    baseline = all_results[720]
    print(f"\n  Delta vs baseline (w_trend=720):")
    print(f"  {'w_trend':>8}  {'ΔA':>8}  {'ΔB':>8}  {'ΔC':>8}  {'ΔD':>8}  {'ΔTotal':>10}  {'n_blocked_D':>12}")
    for wt in W_TREND_CANDIDATES:
        res = all_results[wt]
        da = res["fold_info"]["A"]["pnl"] - baseline["fold_info"]["A"]["pnl"]
        db = res["fold_info"]["B"]["pnl"] - baseline["fold_info"]["B"]["pnl"]
        dc = res["fold_info"]["C"]["pnl"] - baseline["fold_info"]["C"]["pnl"]
        dd = res["fold_info"]["D"]["pnl"] - baseline["fold_info"]["D"]["pnl"]
        dt = res["total"] - baseline["total"]
        n_blocked = baseline["fold_info"]["D"]["n"] - res["fold_info"]["D"]["n"]
        marker = ""
        if dd > 5 and da > -15 and db > -15 and dc > -15:
            marker = " ← CANDIDATO"
        elif dt > 0:
            marker = " ← net+"
        print(f"  {wt:>8}  {da:>+8.1f}  {db:>+8.1f}  {dc:>+8.1f}  {dd:>+8.1f}  {dt:>+10.1f}  "
              f"{n_blocked:>12}{marker}")

    # Decisión
    print(f"\n{'='*70}")
    # Encontrar el mejor w_trend que mejora Fold D sin degradar otros ≥ 15
    best_wt = None; best_dt = -9999
    for wt in W_TREND_CANDIDATES:
        if wt == 720: continue
        res = all_results[wt]
        da = res["fold_info"]["A"]["pnl"] - baseline["fold_info"]["A"]["pnl"]
        db = res["fold_info"]["B"]["pnl"] - baseline["fold_info"]["B"]["pnl"]
        dc = res["fold_info"]["C"]["pnl"] - baseline["fold_info"]["C"]["pnl"]
        dd = res["fold_info"]["D"]["pnl"] - baseline["fold_info"]["D"]["pnl"]
        dt = res["total"] - baseline["total"]
        if dd > 5 and da > -15 and db > -15 and dc > -15 and dt > best_dt:
            best_dt = dt; best_wt = wt

    if best_wt:
        res = all_results[best_wt]
        print(f"CANDIDATO: w_trend={best_wt}h ({best_wt//24}d)")
        print(f"  Total: {res['total']:+.2f} vs baseline {baseline['total']:+.2f} (Δ={best_dt:+.2f})")
        print(f"  Folds: {[res['fold_info'][f]['pnl'] for f,*_ in WF_FOLDS]}")
        decision = f"MEJORABLE — w_trend={best_wt}h mejora Fold D sin dañar otros significativamente. Evaluar v6."
    else:
        print("No se encontró w_trend que mejore Fold D sin dañar otros folds.")
        print("→ Fold D permanece como modo de fallo residual.")
        decision = "RESIDUAL — w_trend más largo no mejora consistentemente el WF total."

    print(f"\nDecisión: {decision}")

    out = {
        "experiment"     : "EXP-008",
        "w_trend_tested" : W_TREND_CANDIDATES,
        "baseline_wt"    : 720,
        "baseline_total" : baseline["total"],
        "results"        : {
            wt: {
                "total"  : all_results[wt]["total"],
                "n_pos"  : all_results[wt]["n_pos"],
                "folds"  : {fn: all_results[wt]["fold_info"][fn]
                            for fn, *_ in WF_FOLDS},
            }
            for wt in W_TREND_CANDIDATES
        },
        "best_candidate" : best_wt,
        "decision"       : decision,
    }

    out_path = OUT_DIR / "exp008_wtrend_sensitivity.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResultados guardados: {out_path}")
    return out


if __name__ == "__main__":
    run_exp008()
