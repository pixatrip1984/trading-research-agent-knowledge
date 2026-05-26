"""
EXP-011 — Directional Classifiers: GB_LONG + GB_SHORT separados
================================================================
Motivación: el GB v5b usa `direction` como feature en un modelo unificado
(LONG+SHORT juntos). Con 119 LONGs y 41 SHORTs, los patrones se mezclan.

Hipótesis: entrenar GB_LONG y GB_SHORT por separado (sin el feature `direction`)
permite a cada modelo especializar en los patrones propios de su dirección,
mejorando AUC y WF total vs v5b (+492.29).

Diseño:
  - Features: v5b features SIN `direction` (14 features) — mismas para ambos
  - GB_LONG: entrena solo con LONG train entries
  - GB_SHORT: entrena solo con SHORT train entries
  - Test: LONGs → GB_LONG, SHORTs → GB_SHORT
  - Sizing: prob_ref=0.55 (igual que v5b)
  - Para SHORT con pocos datos: min_samples_leaf=4 (vs 8 en LONG)

Análisis adicional:
  - AUC por dirección y fold
  - Feature importance per-direction (qué features importan en LONG vs SHORT)
  - Contribución WF por dirección

Predicción:
  - Total WF > 492.29 → confirmar
  - Si WF > 492 y ≥3/4 folds mejoran → promover a v6_dir
  - Si no → EXP-012 o aceptar v5b como ceiling actual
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

FEE       = 0.0004
SLIPPAGE  = 0.0002
TOTAL_FEE = FEE + SLIPPAGE
BASE_POS  = 1_000.0

PROB_REF     = 0.55
POS_MIN_MULT = 0.25
POS_MAX_MULT = 2.0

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

# Features sin `direction` (el GB ya no necesita ese feature porque cada modelo es por dirección)
FEATURES_DIR = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168",
]

# Baseline v5b (14 + direction)
FEATURES_V5B = FEATURES_DIR + ["direction"]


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

    vol_curr  = r.abs().rolling(24, min_periods=4).mean()
    vol_base  = r.abs().rolling(we, min_periods=24).mean()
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
        qm_i  = qmom[i]  if np.isfinite(qmom[i])  else 0.0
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
                for col in FEATURES_DIR:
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
                for col in FEATURES_DIR:
                    if col in df.columns:
                        v = float(df[col].iloc[entry_idx])
                        row[col] = v if np.isfinite(v) else 0.0
                records.append(row); state = 0

    df_e = pd.DataFrame(records)
    if not df_e.empty:
        df_e["timestamp"] = pd.to_datetime(df_e["timestamp"], utc=True)
    return df_e


def apply_prob_sizing(pnl_array: np.ndarray, prob_array: np.ndarray) -> float:
    multiplier = np.clip(prob_array / PROB_REF, POS_MIN_MULT, POS_MAX_MULT)
    return float((pnl_array * multiplier).sum())


def make_gb(min_samples_leaf: int = 8) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3,
        min_samples_leaf=min_samples_leaf, class_weight="balanced", random_state=42)


def train_gb_unified(df_tr: pd.DataFrame) -> HistGradientBoostingClassifier:
    avail = [f for f in FEATURES_V5B if f in df_tr.columns]
    gb = make_gb(8); gb.fit(df_tr[avail].values.astype(float), df_tr["label"].values)
    return gb


def run_exp011() -> dict:
    print("=" * 70)
    print("EXP-011 — Directional Classifiers: GB_LONG + GB_SHORT separados")
    print("=" * 70)
    print("\nConfig:")
    print(f"  v5b (baseline):   1 GB con 14 features + direction (unified)")
    print(f"  v11 (directional): 2 GBs con 14 features, sin direction")
    print(f"  LONG:  min_samples_leaf=8 | SHORT: min_samples_leaf=4 (menos datos)")
    print(f"  Sizing: prob_ref={PROB_REF}, min_mult={POS_MIN_MULT}, max_mult={POS_MAX_MULT}")

    print("\n[1/3] Cargando y computando features...")
    df_raw = load_btc()
    df = compute_features(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    print("[2/3] Extrayendo entries...")
    df_entries = extract_all_entries(df)
    n_all = len(df_entries); n_pos = int(df_entries["label"].sum())
    n_long  = int((df_entries["direction"] == 1).sum())
    n_short = int((df_entries["direction"] == -1).sum())
    wr_long  = df_entries[df_entries["direction"] == 1]["label"].mean()
    wr_short = df_entries[df_entries["direction"] == -1]["label"].mean()
    print(f"  Total: {n_all} | WR={n_pos/n_all:.1%}")
    print(f"  LONG:  n={n_long}  WR={wr_long:.1%}")
    print(f"  SHORT: n={n_short}  WR={wr_short:.1%}")

    print("\n[3/3] Walk-forward comparativo: v5b (unified) vs v11 (directional)...")

    results = {"folds": [], "features": FEATURES_DIR, "sizing": {
        "prob_ref": PROB_REF, "min_mult": POS_MIN_MULT, "max_mult": POS_MAX_MULT}}

    fold_v5b_pnl, fold_v11_pnl = [], []
    fold_auc_v5b, fold_auc_long, fold_auc_short = [], [], []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_entries["timestamp"]
        df_tr  = df_entries[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_entries[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()

        tr_long  = df_tr[df_tr["direction"] ==  1]
        tr_short = df_tr[df_tr["direction"] == -1]
        te_long  = df_te[df_te["direction"] ==  1]
        te_short = df_te[df_te["direction"] == -1]

        print(f"\n{'─'*65}")
        print(f"Fold {fold_name}: train {tr_start}→{tr_end} | test {te_start}→{te_end}")
        print(f"  Train: {len(df_tr)} total — LONG={len(tr_long)} SHORT={len(tr_short)}")
        print(f"  Test:  {len(df_te)} total — LONG={len(te_long)} SHORT={len(te_short)}")

        if len(df_tr) < 20 or len(df_te) < 3:
            print("  SKIP: datos insuficientes"); continue

        # ─── v5b: unified GB ────────────────────────────────────────────────
        gb_uni   = train_gb_unified(df_tr)
        avail_v5 = [f for f in FEATURES_V5B if f in df_te.columns]
        prob_v5b = gb_uni.predict_proba(df_te[avail_v5].values.astype(float))[:, 1]
        auc_v5b  = (roc_auc_score(df_te["label"].values, prob_v5b)
                    if len(np.unique(df_te["label"].values)) > 1 else 0.5)
        pnl_v5b  = apply_prob_sizing(df_te["pnl"].values, prob_v5b)

        # ─── v11: directional GBs ───────────────────────────────────────────
        avail_dir = [f for f in FEATURES_DIR if f in df_tr.columns]

        # GB_LONG
        auc_long = 0.5; pnl_long = 0.0; imp_long = {}
        if len(tr_long) >= 8 and len(te_long) >= 2:
            gb_long = make_gb(8)
            gb_long.fit(tr_long[avail_dir].values.astype(float), tr_long["label"].values)
            prob_long = gb_long.predict_proba(te_long[avail_dir].values.astype(float))[:, 1]
            auc_long = (roc_auc_score(te_long["label"].values, prob_long)
                        if len(np.unique(te_long["label"].values)) > 1 else 0.5)
            pnl_long = apply_prob_sizing(te_long["pnl"].values, prob_long)
            if hasattr(gb_long, "feature_importances_"):
                imp_long = dict(zip(avail_dir, gb_long.feature_importances_))
        elif len(te_long) > 0:
            pnl_long = float(te_long["pnl"].sum())  # fallback: uniform sizing

        # GB_SHORT
        auc_short = 0.5; pnl_short = 0.0; imp_short = {}
        if len(tr_short) >= 4 and len(te_short) >= 1:
            gb_short = make_gb(4)  # min_samples_leaf=4 para SHORT (menos datos)
            gb_short.fit(tr_short[avail_dir].values.astype(float), tr_short["label"].values)
            if len(te_short) > 0:
                prob_short = gb_short.predict_proba(te_short[avail_dir].values.astype(float))[:, 1]
                auc_short = (roc_auc_score(te_short["label"].values, prob_short)
                             if len(np.unique(te_short["label"].values)) > 1 else 0.5)
                pnl_short = apply_prob_sizing(te_short["pnl"].values, prob_short)
                if hasattr(gb_short, "feature_importances_"):
                    imp_short = dict(zip(avail_dir, gb_short.feature_importances_))
        elif len(te_short) > 0:
            pnl_short = float(te_short["pnl"].sum())

        pnl_v11 = pnl_long + pnl_short

        da = pnl_v11 - pnl_v5b
        print(f"\n  v5b unified:    AUC={auc_v5b:.4f}  PnL={pnl_v5b:+.2f}")
        print(f"  v11 directional: AUC_L={auc_long:.4f}  AUC_S={auc_short:.4f}")
        print(f"    LONG:  {pnl_long:+.2f}  SHORT: {pnl_short:+.2f}  Total={pnl_v11:+.2f}  Δ={da:+.2f}")

        # Feature importance LONG vs SHORT (top 3 diferencias)
        if imp_long and imp_short:
            common = set(imp_long) & set(imp_short)
            diffs = {f: imp_long.get(f, 0) - imp_short.get(f, 0) for f in common}
            top_long  = sorted(diffs.items(), key=lambda x: -x[1])[:3]
            top_short = sorted(diffs.items(), key=lambda x:  x[1])[:3]
            print(f"  Más importante en LONG vs SHORT: {', '.join(f'{f}' for f,v in top_long)}")
            print(f"  Más importante en SHORT vs LONG: {', '.join(f'{f}' for f,v in top_short)}")

        fold_v5b_pnl.append(pnl_v5b); fold_v11_pnl.append(pnl_v11)
        fold_auc_v5b.append(auc_v5b); fold_auc_long.append(auc_long); fold_auc_short.append(auc_short)

        results["folds"].append({
            "fold"     : fold_name,
            "n_train"  : len(df_tr), "n_test": len(df_te),
            "n_tr_long": len(tr_long), "n_tr_short": len(tr_short),
            "n_te_long": len(te_long), "n_te_short": len(te_short),
            "auc_unified": round(float(auc_v5b), 4),
            "auc_long"   : round(float(auc_long), 4),
            "auc_short"  : round(float(auc_short), 4),
            "pnl_v5b"    : round(pnl_v5b, 2),
            "pnl_long"   : round(pnl_long, 2),
            "pnl_short"  : round(pnl_short, 2),
            "pnl_v11"    : round(pnl_v11, 2),
            "delta_pnl"  : round(pnl_v11 - pnl_v5b, 2),
            "imp_long"   : {k: round(v, 4) for k, v in sorted(imp_long.items(),
                                                                key=lambda x: -x[1])[:5]},
            "imp_short"  : {k: round(v, 4) for k, v in sorted(imp_short.items(),
                                                                key=lambda x: -x[1])[:5]},
        })

    # ─── Resultados globales ───────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS EXP-011")
    print(f"{'='*70}")

    if not fold_v5b_pnl:
        print("ERROR: sin resultados"); return results

    total_v5b = sum(fold_v5b_pnl); total_v11 = sum(fold_v11_pnl)
    n_pnl_imp = sum(1 for p5, p11 in zip(fold_v5b_pnl, fold_v11_pnl) if p11 > p5)

    fold_labels = [f[0] for f in WF_FOLDS]
    print(f"\nPnL por fold:")
    for lbl, p5, p11 in zip(fold_labels, fold_v5b_pnl, fold_v11_pnl):
        m = "✅" if p11 > p5 else "❌"
        print(f"  Fold {lbl}: v5b={p5:+.2f}  v11={p11:+.2f}  Δ={p11-p5:+.2f}  {m}")
    print(f"  TOTAL:  v5b={total_v5b:+.2f}  v11={total_v11:+.2f}  Δ={total_v11-total_v5b:+.2f}")
    print(f"\nAUC unified:  {[f'{a:.4f}' for a in fold_auc_v5b]}  mean={np.mean(fold_auc_v5b):.4f}")
    print(f"AUC LONG:     {[f'{a:.4f}' for a in fold_auc_long]}  mean={np.mean(fold_auc_long):.4f}")
    print(f"AUC SHORT:    {[f'{a:.4f}' for a in fold_auc_short]}  mean={np.mean(fold_auc_short):.4f}")
    print(f"\nPnL mejorado en {n_pnl_imp}/4 folds")

    delta = total_v11 - total_v5b
    if delta > 10 and n_pnl_imp >= 3:
        decision = (f"CONFIRMADO ✅ — directional classifiers mejoran WF en +{delta:.2f} "
                    f"({n_pnl_imp}/4 folds). Promover a v6_dir.")
    elif delta > 0:
        decision = (f"MARGINAL — directional mejora +{delta:.2f} total pero solo {n_pnl_imp}/4 folds. "
                    f"Considerar si es ruido estadístico con n pequeño.")
    else:
        decision = (f"FALLIDO ❌ — directional classifiers no mejoran v5b (Δ={delta:+.2f}). "
                    f"El modelo unificado con `direction` feature ya es óptimo. "
                    f"Siguiente: aceptar v5b como ceiling o explorar arquitecturas no-GB.")

    print(f"\nDecisión: {decision}")

    results["global"] = {
        "total_v5b"     : round(total_v5b, 2),
        "total_v11"     : round(total_v11, 2),
        "delta"         : round(delta, 2),
        "pnl_imp_folds" : n_pnl_imp,
        "mean_auc_unified": round(float(np.mean(fold_auc_v5b)), 4),
        "mean_auc_long"   : round(float(np.mean(fold_auc_long)), 4),
        "mean_auc_short"  : round(float(np.mean(fold_auc_short)), 4),
        "decision"      : decision,
    }

    out_path = OUT_DIR / "exp011_directional_classifiers.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados: {out_path}")
    return results


if __name__ == "__main__":
    run_exp011()
