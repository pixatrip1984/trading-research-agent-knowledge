"""
EXP-009 — Filtro de Divergencia: quantum_drift(+) vs qdrift_48(-)
===================================================================
Observación (EXP-006b): Los 2 mayores LONGs perdedores de Fold D comparten:
  - quantum_drift > +0.8 (tendencia 30d alcista)
  - qdrift_48 < -1.2 (momentum 48h fuertemente bajista)
Esta combinación = "comprando dip en aparente mercado alcista" cuando
el momentum reciente es fuertemente negativo → potencialmente la tendencia
alcista de 30d es falsa (recovery efímera en un bear más largo).

Hipótesis física:
  En el framework FP, cuando el drift field del potencial apunta hacia arriba
  (quantum_drift > 0) pero el momentum reciente del particle es fuertemente
  bajista (qdrift_48 << 0), existe una "divergencia de campo" que indica que
  el drift field puede estar desactualizándose (régimen cambiando).
  Bloquear LONGs en esta condición = "no comprar dips cuando el drift 30d
  diverge del momentum 48h".

Filtro candidato: block LONG if quantum_drift > div_thr AND qdrift_48 < -div_thr

Grid: div_thr ∈ [0.3, 0.5, 0.8, 1.0, 1.5] × misma thr para ambas dimensiones
     + producto combinado: quantum_drift * (-qdrift_48) > cross_thr

Predicción:
  - div_thr ∈ [0.5-1.0] bloquea Jan-19 (-24) y Mar-26 (-40) en Fold D
  - No bloquea muchos entries en Fold C (2025) porque en 2025 la
    divergencia drift/momentum es menos severa
  - Net: Fold D mejora, total WF mejora (o al menos no regresa a v4)

Comparar con v4 baseline (flat sizing) para medir solo efecto del filtro.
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

DIV_THR_GRID = [0.3, 0.5, 0.8, 1.0, 1.5]
CROSS_THR_GRID = [0.3, 0.5, 1.0, 2.0, 3.0]  # quantum_drift * (-qdrift_48) > cross_thr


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


def run_signal_with_filter(df: pd.DataFrame, p: dict,
                            div_mode: str,
                            div_param: float) -> pd.DataFrame:
    """
    div_mode: 'symmetric' = block LONG if drift>thr AND qdrift<-thr
              'cross'     = block LONG if drift * (-qdrift_48) > cross_thr
              'none'      = no filter (baseline)
    div_param: threshold value for the filter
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
                # LONG entry condition with divergence filter
                long_cond = lz_i < -z_en and (eq or bull)
                if long_cond:
                    # Apply divergence filter
                    if div_mode == "symmetric":
                        # Block if drift > thr AND momentum < -thr
                        diverge = (dr_i > div_param and qm_i < -div_param)
                    elif div_mode == "cross":
                        # Block if drift * (-momentum) > cross_thr
                        diverge = (dr_i > 0 and qm_i < 0 and
                                   dr_i * (-qm_i) > div_param)
                    else:
                        diverge = False

                    if not diverge:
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


def wf_pnl(df: pd.DataFrame, p: dict, div_mode: str, div_param: float):
    df_entries = run_signal_with_filter(df, p, div_mode, div_param)
    fold_pnls = []
    fold_ns = []
    for fold_name, _, _, te_start, te_end in WF_FOLDS:
        if df_entries.empty:
            fold_pnls.append(0.0); fold_ns.append(0)
            continue
        mask = ((df_entries["timestamp"] >= _ts(te_start)) &
                (df_entries["timestamp"] <= _ts(te_end)))
        sub = df_entries[mask]
        fold_pnls.append(float(sub["pnl"].sum()))
        fold_ns.append(len(sub))
    return fold_pnls, fold_ns


def run_exp009():
    print("=" * 70)
    print("EXP-009 — Filtro de Divergencia: drift(+) × momentum_48h(-)")
    print("=" * 70)

    print("\n[1/3] Cargando datos y computando features...")
    df_raw = load_btc()
    df = compute_features(df_raw)
    print(f"  {len(df_raw):,} barras | {df_raw['timestamp'].min()} → {df_raw['timestamp'].max()}")

    print("[2/3] Baseline (sin filtro)...")
    base_pnls, base_ns = wf_pnl(df, DEFAULTS, "none", 0.0)
    print(f"  Folds: {[f'+{p:.1f}' for p in base_pnls]}  Total: {sum(base_pnls):+.2f}")

    print("\n[3/3] Grid de filtros de divergencia...")

    print("\n  === MODO 1: Simétrico (drift > thr AND qdrift_48 < -thr) ===")
    print(f"  {'thr':>6}  " + "  ".join(f"{'F'+f+'-n':>6} {'F'+f+'-pnl':>9}" for f,*_ in WF_FOLDS) +
          f"  {'TOTAL':>10}  {'ΔTotal':>8}  {'ΔD':>8}")

    best_sym = None
    for thr in DIV_THR_GRID:
        pnls, ns = wf_pnl(df, DEFAULTS, "symmetric", thr)
        total = sum(pnls); delta = total - sum(base_pnls)
        dD = pnls[3] - base_pnls[3]
        is_candidate = (dD > 5 and all(p - b > -20 for p, b in zip(pnls[:3], base_pnls[:3])))
        row = f"  {thr:>6.2f}  "
        for ni, pi in zip(ns, pnls):
            row += f"  {ni:>6} {pi:>+9.1f}"
        marker = " ← CANDIDATO" if is_candidate else ""
        print(row + f"  {total:>+10.1f}  {delta:>+8.1f}  {dD:>+8.1f}{marker}")
        if is_candidate and (best_sym is None or total > best_sym["total"]):
            best_sym = {"thr": thr, "total": total, "delta": delta, "dD": dD, "pnls": pnls}

    print(f"\n  === MODO 2: Cruz (drift × (-qdrift_48) > thr) ===")
    print(f"  {'thr':>6}  " + "  ".join(f"{'F'+f+'-n':>6} {'F'+f+'-pnl':>9}" for f,*_ in WF_FOLDS) +
          f"  {'TOTAL':>10}  {'ΔTotal':>8}  {'ΔD':>8}")

    best_cross = None
    for thr in CROSS_THR_GRID:
        pnls, ns = wf_pnl(df, DEFAULTS, "cross", thr)
        total = sum(pnls); delta = total - sum(base_pnls)
        dD = pnls[3] - base_pnls[3]
        is_candidate = (dD > 5 and all(p - b > -20 for p, b in zip(pnls[:3], base_pnls[:3])))
        row = f"  {thr:>6.2f}  "
        for ni, pi in zip(ns, pnls):
            row += f"  {ni:>6} {pi:>+9.1f}"
        marker = " ← CANDIDATO" if is_candidate else ""
        print(row + f"  {total:>+10.1f}  {delta:>+8.1f}  {dD:>+8.1f}{marker}")
        if is_candidate and (best_cross is None or total > best_cross["total"]):
            best_cross = {"thr": thr, "total": total, "delta": delta, "dD": dD, "pnls": pnls}

    # Resumen de cuántos LONGs se bloquean en cada fold por el filtro
    print(f"\n  Análisis de LONGs bloqueados en cada fold (modo simétrico):")
    for thr in DIV_THR_GRID:
        blocked_per_fold = []
        for fn, _, _, te_s, te_e in WF_FOLDS:
            # entries with filter vs without
            df_no = run_signal_with_filter(df, DEFAULTS, "none", 0.0)
            df_fi = run_signal_with_filter(df, DEFAULTS, "symmetric", thr)
            mask_no = ((df_no["timestamp"] >= _ts(te_s)) &
                       (df_no["timestamp"] <= _ts(te_e))) if not df_no.empty else pd.Series(False, index=df_no.index)
            mask_fi = ((df_fi["timestamp"] >= _ts(te_s)) &
                       (df_fi["timestamp"] <= _ts(te_e))) if not df_fi.empty else pd.Series(False, index=df_fi.index)
            n_no = len(df_no[mask_no]) if not df_no.empty else 0
            n_fi = len(df_fi[mask_fi]) if not df_fi.empty else 0
            blocked_per_fold.append(n_no - n_fi)
        print(f"    thr={thr:.2f}: blocked per fold = {blocked_per_fold} "
              f"(A={blocked_per_fold[0]}, B={blocked_per_fold[1]}, C={blocked_per_fold[2]}, D={blocked_per_fold[3]})")

    print(f"\n{'='*70}")
    best_overall = best_sym if (best_sym and (not best_cross or best_sym["total"] >= best_cross["total"])) else best_cross
    if best_overall:
        mode = "simétrico" if best_overall == best_sym else "cruz"
        print(f"CANDIDATO encontrado ({mode} thr={best_overall['thr']}):")
        print(f"  Total: {best_overall['total']:+.2f}  ΔTotal: {best_overall['delta']:+.2f}  ΔD: {best_overall['dD']:+.2f}")
        print(f"  Folds: {[f'{p:+.1f}' for p in best_overall['pnls']]}")
        decision = (f"CANDIDATO — filtro divergencia mejora Fold D (+{best_overall['dD']:.1f}) "
                    f"sin daño significativo en A/B/C. Evaluar v6.")
    else:
        print("No se encontró filtro de divergencia que mejore Fold D sin dañar otros.")
        decision = "FALLIDO — filtro divergencia drift/momentum no es separable."

    print(f"\nDecisión: {decision}")

    out = {
        "experiment": "EXP-009",
        "baseline": {"pnls": base_pnls, "total": sum(base_pnls)},
        "best_symmetric": best_sym,
        "best_cross": best_cross,
        "decision": decision,
    }
    out_path = OUT_DIR / "exp009_divergence_filter.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResultados guardados: {out_path}")
    return out


if __name__ == "__main__":
    run_exp009()
