"""
EXP-006b — Fold D Forensics: ¿Por qué falla 2026?
===================================================
Objetivo: Entender las 9 entries de Fold D (2026 Jan-Apr) y determinar si hay
un filtro adicional que pueda reducir o eliminar las pérdidas, sin dañar los
otros 3 folds.

Preguntas:
1. ¿Son los perdedores LONGs o SHORTs?
2. ¿Qué features tienen en el momento de entrada?
3. ¿Se distinguen de entries similares en folds buenos (2024, 2025)?
4. ¿Existe algún threshold en alguna feature que separe 2026 de otros años?
5. ¿Cuál es el régimen de mercado en esas fechas?

Método:
    - Extraer todas las entries del dataset completo con v4 signal
    - Separar Fold D (2026) vs otros folds (2021-2025)
    - Comparar distribución de features: média, percentiles, KS-test
    - Buscar features con alta separación 2026-winners vs 2026-losers
    - Comparar 2026-losers vs 2024/2025-winners: ¿son distinguibles a priori?
    - Probar candidatos de filtro: si un threshold en feature X elimina solo 2026-losers
      → calcular impacto en folds A/B/C
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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

FEATURE_COLS = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168", "direction",
]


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


def sep_score(a: np.ndarray, b: np.ndarray) -> float:
    """KS-statistic as separability score."""
    if len(a) < 2 or len(b) < 2: return 0.0
    return float(stats.ks_2samp(a, b).statistic)


def test_filter_candidate(df_all: pd.DataFrame, feat: str,
                          direction: str, thr: float) -> dict:
    """
    Prueba si feature `feat` (direction='<' o '>') + threshold elimina entries
    de 2026 (Fold D) sin eliminar demasiados de otras folds.
    Retorna impacto por fold.
    """
    fold_periods = {
        "A": ("2023-01-01", "2023-12-31"),
        "B": ("2024-01-01", "2024-12-31"),
        "C": ("2025-01-01", "2025-12-31"),
        "D": ("2026-01-01", "2026-04-25"),
    }

    results = {}
    for fold, (ts_s, ts_e) in fold_periods.items():
        mask_fold = ((df_all.timestamp >= _ts(ts_s)) &
                     (df_all.timestamp <= _ts(ts_e)))
        sub = df_all[mask_fold].copy()
        if len(sub) == 0:
            results[fold] = {"n_total": 0, "n_kept": 0, "pnl_base": 0.0, "pnl_filtered": 0.0}
            continue

        if direction == "<":
            kept = sub[sub[feat] < thr]
        else:
            kept = sub[sub[feat] > thr]

        results[fold] = {
            "n_total"      : len(sub),
            "n_kept"       : len(kept),
            "pnl_base"     : round(float(sub["pnl"].sum()), 2),
            "pnl_filtered" : round(float(kept["pnl"].sum()), 2),
        }
    return results


def run_exp006b():
    print("=" * 70)
    print("EXP-006b — Fold D Forensics: ¿Por qué falla 2026?")
    print("=" * 70)

    print("\n[1/4] Cargando datos y computando features...")
    df_raw = load_btc()
    df     = compute_features(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    # BTC price in Fold D period
    df_D = df[(df["timestamp"] >= _ts("2026-01-01")) &
              (df["timestamp"] <= _ts("2026-04-25"))].copy()
    btc_ret = (df_D["close"].iloc[-1] / df_D["close"].iloc[0] - 1) * 100 if len(df_D) > 0 else 0
    print(f"  BTC en Fold D (2026): {btc_ret:+.1f}%")

    print("[2/4] Extrayendo entries (v4 signal)...")
    df_all = extract_all_entries(df)
    df_all["year"] = df_all["timestamp"].dt.year
    print(f"  Total entries: {len(df_all)} | WR={df_all['label'].mean():.1%}")

    # Separar Fold D
    df_D_entries = df_all[df_all["year"] == 2026].copy()
    df_other     = df_all[df_all["year"] < 2026].copy()

    print(f"\n  Fold D (2026): {len(df_D_entries)} entries | WR={df_D_entries['label'].mean():.1%} | PnL={df_D_entries['pnl'].sum():+.2f}")
    print(f"  Other folds:  {len(df_other)} entries | WR={df_other['label'].mean():.1%} | PnL={df_other['pnl'].sum():+.2f}")

    # Desglose LONG/SHORT en Fold D
    print("\n  Fold D por dirección:")
    for d, label in [(1.0, "LONG"), (-1.0, "SHORT")]:
        sub = df_D_entries[df_D_entries["direction"] == d]
        if len(sub) > 0:
            print(f"    {label}: n={len(sub)} WR={sub['label'].mean():.1%} PnL={sub['pnl'].sum():+.2f}")
        else:
            print(f"    {label}: n=0")

    # Entries individuales de Fold D
    print("\n  Entries individuales Fold D:")
    print(f"  {'fecha':>12}  {'dir':>6}  {'pnl':>10}  {'win':>5}  {'lz_entry':>10}  {'q_drift':>10}  {'qdrift48':>10}  {'vol_r':>8}")
    for _, row in df_D_entries.sort_values("timestamp").iterrows():
        d_str = "LONG" if row["direction"] > 0 else "SHORT"
        print(f"  {str(row['timestamp'])[:10]:>12}  {d_str:>6}  {row['pnl']:>+10.2f}  "
              f"{'✅' if row['label']==1 else '❌':>5}  "
              f"{row['lz_price']:>10.3f}  {row['quantum_drift']:>10.3f}  "
              f"{row['qdrift_48']:>10.3f}  {row['vol_ratio']:>8.3f}")

    print("\n[3/4] Comparación de features: Fold D vs otros folds...")
    feat_analysis = {}
    print(f"\n  {'Feature':>12}  {'D_mean':>10}  {'D_std':>8}  {'Other_mean':>10}  {'Other_std':>8}  {'KS':>6}  {'p-val':>8}")
    print(f"  {'-'*12}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*8}  {'-'*6}  {'-'*8}")

    scalar_feats = [f for f in FEATURE_COLS if f != "direction"]
    ks_results = {}
    for feat in scalar_feats:
        d_vals = df_D_entries[feat].dropna().values
        o_vals = df_other[feat].dropna().values
        if len(d_vals) < 3 or len(o_vals) < 3:
            continue
        ks_stat, ks_p = stats.ks_2samp(d_vals, o_vals)
        ks_results[feat] = (ks_stat, ks_p)
        marker = " ← SEPARABLE" if ks_stat > 0.4 else (" ← notable" if ks_stat > 0.25 else "")
        print(f"  {feat:>12}  {d_vals.mean():>10.3f}  {d_vals.std():>8.3f}  "
              f"{o_vals.mean():>10.3f}  {o_vals.std():>8.3f}  "
              f"{ks_stat:>6.3f}  {ks_p:>8.4f}{marker}")
        feat_analysis[feat] = {
            "D_mean": round(float(d_vals.mean()), 4),
            "D_std" : round(float(d_vals.std()),  4),
            "other_mean": round(float(o_vals.mean()), 4),
            "other_std" : round(float(o_vals.std()),  4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_p"   : round(float(ks_p),    4),
        }

    # Top features por KS
    top_feats = sorted(ks_results.items(), key=lambda x: -x[1][0])[:5]
    print(f"\n  Top 5 features por separabilidad KS:")
    for feat, (ks, pv) in top_feats:
        d_m = df_D_entries[feat].mean(); o_m = df_other[feat].mean()
        direction = "<" if d_m < o_m else ">"
        print(f"    {feat}: KS={ks:.3f} | D_mean={d_m:.3f} vs other_mean={o_m:.3f} | direction={direction}")

    print("\n[4/4] Testing candidatos de filtro sobre walk-forward...")
    # Para las top-3 features, probar si existe un umbral que mejore sin dañar
    filter_tests = []

    for feat, (ks, pv) in top_feats[:5]:
        d_m = float(df_D_entries[feat].mean())
        o_m = float(df_other[feat].mean())
        direction = "<" if d_m < o_m else ">"

        # Candidatos de threshold: entre percentiles de Fold D
        d_vals = df_D_entries[feat].dropna().values
        thrs = np.percentile(d_vals, [25, 50, 75]) if direction == ">" else np.percentile(d_vals, [25, 50, 75])

        print(f"\n  [{feat}] D_mean={d_m:.3f} vs other_mean={o_m:.3f} | filter: {feat} {direction} thr")
        print(f"  {'thr':>10}  {'D: kept/total':>15}  {'A_Δpnl':>8}  {'B_Δpnl':>8}  {'C_Δpnl':>8}  {'D_Δpnl':>8}  {'net_Δ':>8}")

        # Also add other_percentiles to get a broader range
        o_vals = df_other[feat].dropna().values
        candidate_thrs = sorted(set(np.percentile(np.concatenate([d_vals, o_vals]),
                                                   [10, 20, 30, 40, 50, 60, 70, 80, 90])))

        best_for_feat = None
        for thr in candidate_thrs:
            res = test_filter_candidate(df_all, feat, direction, thr)
            pnl_base  = sum(v["pnl_base"]     for v in res.values())
            pnl_filt  = sum(v["pnl_filtered"] for v in res.values())
            delta_net = pnl_filt - pnl_base
            delta_A   = res["A"]["pnl_filtered"] - res["A"]["pnl_base"]
            delta_B   = res["B"]["pnl_filtered"] - res["B"]["pnl_base"]
            delta_C   = res["C"]["pnl_filtered"] - res["C"]["pnl_base"]
            delta_D   = res["D"]["pnl_filtered"] - res["D"]["pnl_base"]
            d_kept = res["D"]["n_kept"]; d_tot = res["D"]["n_total"]

            is_good = (delta_D > 5 and delta_A > -10 and delta_B > -10 and delta_C > -10)
            marker = " ← CANDIDATO" if is_good else ""
            print(f"  {thr:>10.3f}  {d_kept:>5}/{d_tot:<9}  "
                  f"{delta_A:>+8.1f}  {delta_B:>+8.1f}  {delta_C:>+8.1f}  "
                  f"{delta_D:>+8.1f}  {delta_net:>+8.1f}{marker}")

            if is_good and (best_for_feat is None or delta_net > best_for_feat["delta_net"]):
                best_for_feat = {
                    "feat": feat, "direction": direction, "thr": thr,
                    "delta_D": round(delta_D, 2), "delta_A": round(delta_A, 2),
                    "delta_B": round(delta_B, 2), "delta_C": round(delta_C, 2),
                    "delta_net": round(delta_net, 2),
                    "D_kept": d_kept, "D_total": d_tot,
                }

        if best_for_feat:
            filter_tests.append(best_for_feat)

    print(f"\n{'='*70}")
    print("RESUMEN FOLD D FORENSICS")
    print(f"{'='*70}")

    d_long  = df_D_entries[df_D_entries["direction"] ==  1]
    d_short = df_D_entries[df_D_entries["direction"] == -1]
    print(f"\nEntries Fold D: {len(df_D_entries)} total")
    print(f"  LONG:  n={len(d_long)}  PnL={d_long['pnl'].sum():+.2f}  WR={d_long['label'].mean():.1%}")
    print(f"  SHORT: n={len(d_short)}  PnL={d_short['pnl'].sum():+.2f}  WR={d_short['label'].mean():.1%}")

    if filter_tests:
        print(f"\nFiltros candidatos encontrados: {len(filter_tests)}")
        for ft in filter_tests:
            print(f"  {ft['feat']} {ft['direction']} {ft['thr']:.3f}:")
            print(f"    Fold D: {ft['D_kept']}/{ft['D_total']} entries kept | ΔD={ft['delta_D']:+.2f}")
            print(f"    ΔA={ft['delta_A']:+.2f}  ΔB={ft['delta_B']:+.2f}  ΔC={ft['delta_C']:+.2f}  Δnet={ft['delta_net']:+.2f}")
    else:
        print("\nNo se encontraron filtros candidatos que mejoren Fold D sin dañar otros.")
        print("→ Fold D es un modo de fallo residual no discriminable con features actuales.")

    out = {
        "experiment"    : "EXP-006b",
        "fold_D_entries": len(df_D_entries),
        "fold_D_pnl"    : round(float(df_D_entries["pnl"].sum()), 2),
        "fold_D_wr"     : round(float(df_D_entries["label"].mean()), 4),
        "fold_D_long_pnl" : round(float(d_long["pnl"].sum()),  2) if len(d_long)  > 0 else 0.0,
        "fold_D_short_pnl": round(float(d_short["pnl"].sum()), 2) if len(d_short) > 0 else 0.0,
        "feature_analysis": feat_analysis,
        "filter_candidates": filter_tests,
        "decision"      : (f"{len(filter_tests)} filtros candidatos encontrados" if filter_tests
                          else "Fold D no discriminable con features actuales — aceptar como residual"),
    }

    out_path = OUT_DIR / "exp006b_foldd_forensics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nResultados guardados: {out_path}")
    return out


if __name__ == "__main__":
    run_exp006b()
