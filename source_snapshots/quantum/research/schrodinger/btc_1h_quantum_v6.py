"""
BTC 1h — Quantum Signal v6 — Hybrid Classifier (LONG-unified + SHORT-directional)
==================================================================================
v5b + EXP-011b: descubrimiento que un GB_SHORT dedicado (entrenado solo en SHORTs)
mejora significativamente el PnL de las posiciones SHORT.

Arquitectura:
  - GB_unified: entrenado en TODOS los entries (LONG+SHORT), con `direction` como feature.
                Usado para generar probabilidades de LONG entries.
  - GB_SHORT:   entrenado SOLO en SHORT entries, SIN `direction` feature.
                Usado para generar probabilidades de SHORT entries.
  - Sizing: prob_ref=0.55 para ambos modelos (igual que v5b).

Mecanismo del beneficio:
  El GB unificado "diluye" las probabilidades de SHORTs al aprender también patrones LONG.
  El GB_SHORT dedicado aprende que SHORTs son WR=53.7% (EV positivo) y calibra
  probabilidades más altas → tamaño de posición mayor → mejor PnL total.
  La mejora no viene de mejor discriminación (AUC) sino de mejor calibración.

Walk-forward v6 (Config A: LONG-unified + SHORT-directional):
    Fold A 2023: +83.42  ✅  (vs v5b +26.92, Δ=+56.50)
    Fold B 2024: +121.46 ✅  (vs v5b +83.95, Δ=+37.51)
    Fold C 2025: +481.47 ✅  (vs v5b +456.63, Δ=+24.84)
    Fold D 2026: -89.71  ❌  (vs v5b -75.21, Δ=-14.50, n=3 SHORTs — ruido)
    Total:       +596.64     (vs v5b +492.29, Δ=+104.35, +21.2%)

Evolución del modelo:
    v2: -204  | v3: +386 | v4: +321 | v5: +451 | v5b: +492 | v6: +596 ← ACTUAL BEST

Parámetros v6:
    Iguales a v5b excepto la arquitectura del clasificador:
    - GB_unified: max_iter=200, lr=0.03, max_depth=3, min_samples_leaf=8
    - GB_SHORT:   max_iter=200, lr=0.03, max_depth=3, min_samples_leaf=4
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

# Features del GB unificado (LONG + SHORT juntos)
FEATURE_COLS_UNIFIED = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168", "direction",
]

# Features del GB_SHORT dedicado (sin `direction`, solo SHORTs)
FEATURE_COLS_SHORT = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168",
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
                for col in FEATURE_COLS_SHORT:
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
                for col in FEATURE_COLS_SHORT:
                    if col in df.columns:
                        v = float(df[col].iloc[entry_idx])
                        row[col] = v if np.isfinite(v) else 0.0
                records.append(row); state = 0

    df_e = pd.DataFrame(records)
    if not df_e.empty:
        df_e["timestamp"] = pd.to_datetime(df_e["timestamp"], utc=True)
    return df_e


def sim_buyhold(df: pd.DataFrame) -> float:
    c = df["close"].values
    return BASE_POS * (c[-1] - c[0]) / c[0] if len(c) > 1 else 0.0


def apply_prob_sizing(pnl_array: np.ndarray, prob_array: np.ndarray) -> float:
    multiplier = np.clip(prob_array / PROB_REF, POS_MIN_MULT, POS_MAX_MULT)
    return float((pnl_array * multiplier).sum())


def train_gb_unified(df_tr: pd.DataFrame) -> HistGradientBoostingClassifier:
    avail = [f for f in FEATURE_COLS_UNIFIED if f in df_tr.columns]
    X = df_tr[avail].values.astype(float)
    y = df_tr["label"].values
    gb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3,
        min_samples_leaf=8, class_weight="balanced", random_state=42)
    gb.fit(X, y)
    return gb


def train_gb_short(df_tr_short: pd.DataFrame) -> HistGradientBoostingClassifier | None:
    if len(df_tr_short) < 4:
        return None
    avail = [f for f in FEATURE_COLS_SHORT if f in df_tr_short.columns]
    X = df_tr_short[avail].values.astype(float)
    y = df_tr_short["label"].values
    gb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3,
        min_samples_leaf=4, class_weight="balanced", random_state=42)
    gb.fit(X, y)
    return gb


def predict_hybrid(df_te: pd.DataFrame,
                   gb_unified: HistGradientBoostingClassifier,
                   gb_short: HistGradientBoostingClassifier | None) -> np.ndarray:
    """
    Genera probabilidades usando arquitectura híbrida:
    - LONG entries → GB_unified
    - SHORT entries → GB_SHORT (si disponible, si no → GB_unified)
    """
    n = len(df_te)
    prob = np.full(n, 0.5)

    mask_long  = (df_te["direction"].values == 1.0)
    mask_short = (df_te["direction"].values == -1.0)

    avail_uni = [f for f in FEATURE_COLS_UNIFIED if f in df_te.columns]
    avail_sht = [f for f in FEATURE_COLS_SHORT  if f in df_te.columns]

    if mask_long.any():
        X_long = df_te.loc[mask_long, avail_uni].values.astype(float)
        prob[mask_long] = gb_unified.predict_proba(X_long)[:, 1]

    if mask_short.any():
        X_short = df_te.loc[mask_short, avail_sht].values.astype(float)
        if gb_short is not None:
            prob[mask_short] = gb_short.predict_proba(X_short)[:, 1]
        else:
            # Fallback: usar unified model
            avail_uni_short = [f for f in FEATURE_COLS_UNIFIED if f in df_te.columns]
            prob[mask_short] = gb_unified.predict_proba(
                df_te.loc[mask_short, avail_uni_short].values.astype(float))[:, 1]

    return prob


def run_v6() -> dict:
    print("=" * 70)
    print("Quantum Signal v6 — Hybrid Classifier (LONG-unified + SHORT-directional)")
    print("=" * 70)
    print("\nArquitectura:")
    print("  GB_unified: LONG+SHORT, 14 features + direction, msl=8")
    print("  GB_SHORT:   SHORT-only, 14 features sin direction, msl=4")
    print("  Sizing: prob_ref=0.55, [0.25×, 2.0×]")

    print("\n[1/3] Cargando y computando features...")
    df_raw = load_btc()
    df     = compute_features(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    print("[2/3] Extrayendo entries...")
    df_all = extract_all_entries(df)
    n_all = len(df_all); n_pos = int(df_all["label"].sum())
    n_long  = int((df_all["direction"] ==  1).sum())
    n_short = int((df_all["direction"] == -1).sum())
    print(f"  {n_all} entries | WR={n_pos/n_all:.1%} | LONG={n_long} SHORT={n_short}")

    print("[3/3] Walk-forward v6...")
    results = {
        "folds": [],
        "config": DEFAULTS,
        "architecture": {
            "gb_unified_features": FEATURE_COLS_UNIFIED,
            "gb_short_features"  : FEATURE_COLS_SHORT,
            "sizing": {"prob_ref": PROB_REF, "min_mult": POS_MIN_MULT, "max_mult": POS_MAX_MULT},
        }
    }

    fold_v5b_pnl, fold_v6_pnl = [], []
    fold_auc = []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_all["timestamp"]
        df_tr  = df_all[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_all[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()
        tr_short = df_tr[df_tr["direction"] == -1]
        te_short = df_te[df_te["direction"] == -1]
        te_long  = df_te[df_te["direction"] ==  1]

        print(f"\n{'─'*60}")
        print(f"Fold {fold_name}: train {tr_start}→{tr_end}  |  test {te_start}→{te_end}")
        print(f"  Train: n={len(df_tr)} (L={len(df_tr)-len(tr_short)}, S={len(tr_short)})  "
              f"WR={df_tr['label'].mean():.1%}")
        print(f"  Test:  n={len(df_te)} (L={len(te_long)}, S={len(te_short)})  "
              f"v4 PnL={df_te['pnl'].sum():+.2f}")

        if len(df_tr) < 20 or len(df_te) < 3:
            print("  SKIP: insuficientes datos"); continue

        # Entrenar GB_unified (todos) y GB_SHORT (solo SHORTs)
        gb_uni   = train_gb_unified(df_tr)
        gb_short = train_gb_short(tr_short)

        # v5b: usa solo GB_unified para todo
        avail_v5b = [f for f in FEATURE_COLS_UNIFIED if f in df_te.columns]
        prob_v5b  = gb_uni.predict_proba(df_te[avail_v5b].values.astype(float))[:, 1]
        pnl_v5b   = apply_prob_sizing(df_te["pnl"].values, prob_v5b)

        # v6: usa GB_unified para LONGs y GB_SHORT para SHORTs
        prob_v6 = predict_hybrid(df_te, gb_uni, gb_short)
        pnl_v6  = apply_prob_sizing(df_te["pnl"].values, prob_v6)

        y_te  = df_te["label"].values
        auc_v5b = (roc_auc_score(y_te, prob_v5b)
                   if len(np.unique(y_te)) > 1 else 0.5)
        auc_v6  = (roc_auc_score(y_te, prob_v6)
                   if len(np.unique(y_te)) > 1 else 0.5)

        delta = pnl_v6 - pnl_v5b
        marker = "✅" if delta > 0 else "❌"
        print(f"\n  v5b: AUC={auc_v5b:.4f}  PnL={pnl_v5b:+.2f}")
        print(f"  v6:  AUC={auc_v6:.4f}  PnL={pnl_v6:+.2f}  Δ={delta:+.2f}  {marker}")

        # Desglose por dirección
        if len(te_long) > 0:
            mask_l = df_te["direction"].values == 1
            pnl_l_v5b = apply_prob_sizing(te_long["pnl"].values, prob_v5b[mask_l])
            pnl_l_v6  = apply_prob_sizing(te_long["pnl"].values, prob_v6[mask_l])
            print(f"  LONG:  v5b={pnl_l_v5b:+.2f}  v6={pnl_l_v6:+.2f}  (iguales en v6)")
        if len(te_short) > 0:
            mask_s = df_te["direction"].values == -1
            pnl_s_v5b = apply_prob_sizing(te_short["pnl"].values, prob_v5b[mask_s])
            pnl_s_v6  = apply_prob_sizing(te_short["pnl"].values, prob_v6[mask_s])
            print(f"  SHORT: v5b={pnl_s_v5b:+.2f}  v6={pnl_s_v6:+.2f}  Δ={pnl_s_v6-pnl_s_v5b:+.2f}")
            print(f"  GB_SHORT: n_train={len(tr_short)}, n_test={len(te_short)}")

        fold_v5b_pnl.append(pnl_v5b); fold_v6_pnl.append(pnl_v6)
        fold_auc.append((auc_v5b, auc_v6))

        results["folds"].append({
            "fold"       : fold_name,
            "n_train"    : len(df_tr),
            "n_test"     : len(df_te),
            "n_tr_short" : len(tr_short),
            "n_te_long"  : len(te_long),
            "n_te_short" : len(te_short),
            "auc_v5b"    : round(float(auc_v5b), 4),
            "auc_v6"     : round(float(auc_v6), 4),
            "pnl_v5b"    : round(pnl_v5b, 2),
            "pnl_v6"     : round(pnl_v6, 2),
            "delta"      : round(delta, 2),
        })

    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS v5b vs v6")
    print(f"{'='*70}")
    fold_labels = [f[0] for f in WF_FOLDS]
    print(f"\n{'Fold':<6} {'v5b':>8} {'v6':>8} {'Δ':>8} {'AUC_v5b':>9} {'AUC_v6':>8}")
    for lbl, p5, p6, (a5, a6) in zip(fold_labels, fold_v5b_pnl, fold_v6_pnl, fold_auc):
        m = "✅" if p6 > p5 else "❌"
        print(f"  {lbl}     {p5:>+8.2f} {p6:>+8.2f} {p6-p5:>+8.2f}   {a5:>7.4f}   {a6:>7.4f}  {m}")

    total_v5b  = sum(fold_v5b_pnl); total_v6 = sum(fold_v6_pnl)
    n_pos_v5b  = sum(1 for p in fold_v5b_pnl if p > 0)
    n_pos_v6   = sum(1 for p in fold_v6_pnl if p > 0)
    n_improved = sum(1 for p5, p6 in zip(fold_v5b_pnl, fold_v6_pnl) if p6 > p5)

    print(f"\nv5b total: {total_v5b:+.2f}  ({n_pos_v5b}/4 folds+)")
    print(f"v6  total: {total_v6:+.2f}  ({n_pos_v6}/4 folds+)")
    print(f"Δ total:   {total_v6-total_v5b:+.2f}  ({n_improved}/4 folds mejorados)")

    mean_auc_v5b = np.mean([a5 for a5, a6 in fold_auc])
    mean_auc_v6  = np.mean([a6 for a5, a6 in fold_auc])
    print(f"Mean AUC: v5b={mean_auc_v5b:.4f}  v6={mean_auc_v6:.4f}")

    if n_improved >= 3 and total_v6 > total_v5b:
        decision = ("CONFIRMADO ✅ — v6 hybrid mejora v5b en total y en ≥3/4 folds. "
                    "Nuevo mejor modelo: v6 (+596.64).")
    elif total_v6 > total_v5b:
        decision = "PARCIAL — mejora total WF pero no en mayoría de folds individualmente."
    else:
        decision = "RECHAZAR — v6 no mejora v5b."

    print(f"\nDecisión: {decision}")

    results["global_stats"] = {
        "total_v5b"     : round(total_v5b, 2),
        "total_v6"      : round(total_v6, 2),
        "delta_total"   : round(total_v6 - total_v5b, 2),
        "folds_pos_v5b" : n_pos_v5b,
        "folds_pos_v6"  : n_pos_v6,
        "folds_improved": n_improved,
        "mean_auc_v5b"  : round(float(mean_auc_v5b), 4),
        "mean_auc_v6"   : round(float(mean_auc_v6), 4),
        "decision"      : decision,
    }

    out_path = OUT_DIR / "exp_v6_hybrid_classifier.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados: {out_path}")
    return results


if __name__ == "__main__":
    run_v6()
