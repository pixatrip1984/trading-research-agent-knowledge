"""
EXP-011b — Hybrid Classifier: LONG-unified + SHORT-directional
==============================================================
EXP-011 mostró que los clasificadores direccionales mejoran A/B +115
pero dañan C/D -64, net +51.46. El problema: GB_LONG overfitea a 2024
(AUC_LONG Fold C = 0.42). GB_SHORT sí funciona bien (B: 0.73, D: 1.00).

Hipótesis: mantener LONG en el GB unificado (v5b) y usar solo GB_SHORT
para SHORTs captura la mejora SHORT sin la regresión LONG.

Configuraciones a probar:
  Config A: LONG → unified GB  |  SHORT → GB_SHORT dedicado
  Config B: LONG → GB_LONG    |  SHORT → unified GB
  Config C: ambas usan unified (= v5b baseline, para verificación)

Predicción:
  Config A (LONG-uni + SHORT-dir) > v5b (+492.29) → SHORT model es la clave
  Config B (LONG-dir + SHORT-uni) < v5b → LONG model el problema
  Si A > v5b Y A > C → confirmar como v6_hybrid

Decisión:
  Si Config A total > 510 y ≥3/4 folds mejor → promover a v6_hybrid
  Si ningún config mejora → concluir que unified v5b es el ceiling con GB
    y evaluar siguiente arquitectura (XGBoost, LightGBM, NN pequeña)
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

FEATURES_DIR = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168",
]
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


def _make_gb(msl: int = 8) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3,
        min_samples_leaf=msl, class_weight="balanced", random_state=42)


def run_exp011b() -> dict:
    print("=" * 70)
    print("EXP-011b — Hybrid Classifier: LONG-unified + SHORT-directional")
    print("=" * 70)

    print("\n[1/3] Cargando features y entries...")
    df_raw = load_btc()
    df = compute_features(df_raw)
    df_entries = extract_all_entries(df)
    n_all = len(df_entries)
    print(f"  {n_all} entries | LONG={int((df_entries['direction']==1).sum())} "
          f"SHORT={int((df_entries['direction']==-1).sum())}")

    print("\n[2/3] Walk-forward — 3 configs...")

    # Almacenamos resultados por config
    configs = {
        "v5b"      : {"label": "v5b (unified)",         "fold_pnl": []},
        "hybrid_A" : {"label": "ConfigA (L-uni, S-dir)", "fold_pnl": []},
        "hybrid_B" : {"label": "ConfigB (L-dir, S-uni)", "fold_pnl": []},
    }
    fold_detail = []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_entries["timestamp"]
        df_tr  = df_entries[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_entries[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()

        tr_long  = df_tr[df_tr["direction"] ==  1]
        tr_short = df_tr[df_tr["direction"] == -1]
        te_long  = df_te[df_te["direction"] ==  1]
        te_short = df_te[df_te["direction"] == -1]

        print(f"\n{'─'*65}")
        print(f"Fold {fold_name}: "
              f"train n={len(df_tr)} (L={len(tr_long)},S={len(tr_short)})  "
              f"test n={len(df_te)} (L={len(te_long)},S={len(te_short)})")

        if len(df_tr) < 20 or len(df_te) < 3:
            for cfg in configs.values(): cfg["fold_pnl"].append(0.0)
            continue

        avail_v5b = [f for f in FEATURES_V5B if f in df_tr.columns]
        avail_dir = [f for f in FEATURES_DIR if f in df_tr.columns]

        # ─── Unified GB (used in v5b and Config B SHORT) ─────────────────
        gb_uni = _make_gb(8)
        gb_uni.fit(df_tr[avail_v5b].values.astype(float), df_tr["label"].values)
        prob_uni_all = gb_uni.predict_proba(df_te[avail_v5b].values.astype(float))[:, 1]
        pnl_v5b = apply_prob_sizing(df_te["pnl"].values, prob_uni_all)

        auc_uni = (roc_auc_score(df_te["label"].values, prob_uni_all)
                   if len(np.unique(df_te["label"].values)) > 1 else 0.5)

        # Extrae contribuciones por dirección del modelo unificado
        if len(te_long) > 0:
            idx_long = df_te["direction"] == 1
            prob_uni_long = prob_uni_all[idx_long.values]
            pnl_uni_long  = apply_prob_sizing(te_long["pnl"].values, prob_uni_long)
        else:
            pnl_uni_long = 0.0

        if len(te_short) > 0:
            idx_short = df_te["direction"] == -1
            prob_uni_short = prob_uni_all[idx_short.values]
            pnl_uni_short  = apply_prob_sizing(te_short["pnl"].values, prob_uni_short)
        else:
            pnl_uni_short = 0.0

        # ─── GB_LONG dedicado ────────────────────────────────────────────
        pnl_dir_long = pnl_uni_long  # fallback
        auc_dir_long = 0.5
        if len(tr_long) >= 8 and len(te_long) >= 1:
            gb_long = _make_gb(8)
            gb_long.fit(tr_long[avail_dir].values.astype(float), tr_long["label"].values)
            prob_dir_long = gb_long.predict_proba(te_long[avail_dir].values.astype(float))[:, 1]
            auc_dir_long = (roc_auc_score(te_long["label"].values, prob_dir_long)
                            if len(np.unique(te_long["label"].values)) > 1 else 0.5)
            pnl_dir_long = apply_prob_sizing(te_long["pnl"].values, prob_dir_long)

        # ─── GB_SHORT dedicado ───────────────────────────────────────────
        pnl_dir_short = pnl_uni_short  # fallback
        auc_dir_short = 0.5
        if len(tr_short) >= 4 and len(te_short) >= 1:
            gb_short = _make_gb(4)
            gb_short.fit(tr_short[avail_dir].values.astype(float), tr_short["label"].values)
            prob_dir_short = gb_short.predict_proba(te_short[avail_dir].values.astype(float))[:, 1]
            auc_dir_short = (roc_auc_score(te_short["label"].values, prob_dir_short)
                             if len(np.unique(te_short["label"].values)) > 1 else 0.5)
            pnl_dir_short = apply_prob_sizing(te_short["pnl"].values, prob_dir_short)

        # ─── Totales por config ──────────────────────────────────────────
        pnl_A = pnl_uni_long  + pnl_dir_short   # LONG unified + SHORT dir
        pnl_B = pnl_dir_long  + pnl_uni_short   # LONG dir     + SHORT unified

        configs["v5b"     ]["fold_pnl"].append(pnl_v5b)
        configs["hybrid_A"]["fold_pnl"].append(pnl_A)
        configs["hybrid_B"]["fold_pnl"].append(pnl_B)

        print(f"  AUC: unified={auc_uni:.4f}  LONG_dir={auc_dir_long:.4f}  SHORT_dir={auc_dir_short:.4f}")
        print(f"  v5b:      {pnl_v5b:+.2f}  "
              f"(LONG_uni={pnl_uni_long:+.2f}, SHORT_uni={pnl_uni_short:+.2f})")
        print(f"  ConfigA:  {pnl_A:+.2f}  "
              f"(LONG_uni={pnl_uni_long:+.2f}, SHORT_dir={pnl_dir_short:+.2f})  "
              f"Δ={pnl_A-pnl_v5b:+.2f}")
        print(f"  ConfigB:  {pnl_B:+.2f}  "
              f"(LONG_dir={pnl_dir_long:+.2f}, SHORT_uni={pnl_uni_short:+.2f})  "
              f"Δ={pnl_B-pnl_v5b:+.2f}")

        fold_detail.append({
            "fold": fold_name,
            "pnl_v5b"       : round(pnl_v5b, 2),
            "pnl_uni_long"  : round(pnl_uni_long, 2),
            "pnl_uni_short" : round(pnl_uni_short, 2),
            "pnl_dir_long"  : round(pnl_dir_long, 2),
            "pnl_dir_short" : round(pnl_dir_short, 2),
            "pnl_configA"   : round(pnl_A, 2),
            "pnl_configB"   : round(pnl_B, 2),
            "auc_unified"   : round(float(auc_uni), 4),
            "auc_long_dir"  : round(float(auc_dir_long), 4),
            "auc_short_dir" : round(float(auc_dir_short), 4),
        })

    # ─── Resumen global ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS EXP-011b")
    print(f"{'='*70}")

    fold_labels = [f[0] for f in WF_FOLDS]
    totals = {k: sum(v["fold_pnl"]) for k, v in configs.items()}

    for cfg_name, cfg in configs.items():
        fp = cfg["fold_pnl"]
        base = totals["v5b"]
        delta = totals[cfg_name] - base
        marker = "" if cfg_name == "v5b" else (f"  Δ={delta:+.2f}" +
                 (" ✅" if delta > 0 else " ❌"))
        fp_str = "  ".join(f"{p:+.1f}" for p in fp)
        print(f"{cfg['label']:<30}: {fp_str}  → {totals[cfg_name]:+.2f}{marker}")

    print()
    best_cfg = max(["v5b", "hybrid_A", "hybrid_B"], key=lambda k: totals[k])
    best_total = totals[best_cfg]
    delta_best = best_total - totals["v5b"]

    n_imp_A = sum(1 for p5, pA in zip(configs["v5b"]["fold_pnl"], configs["hybrid_A"]["fold_pnl"])
                  if pA > p5)
    n_imp_B = sum(1 for p5, pB in zip(configs["v5b"]["fold_pnl"], configs["hybrid_B"]["fold_pnl"])
                  if pB > p5)

    print(f"ConfigA mejora: {n_imp_A}/4 folds  | Total Δ={totals['hybrid_A']-totals['v5b']:+.2f}")
    print(f"ConfigB mejora: {n_imp_B}/4 folds  | Total Δ={totals['hybrid_B']-totals['v5b']:+.2f}")

    # Decisión
    best_A = totals["hybrid_A"]; base = totals["v5b"]
    delta_A = best_A - base
    if delta_A > 10 and n_imp_A >= 3:
        decision = (f"CONFIRMADO ✅ — Config A (LONG-uni + SHORT-dir) mejora v5b en "
                    f"+{delta_A:.2f} ({n_imp_A}/4 folds). Promover a v6_hybrid.")
    elif delta_A > 5:
        decision = (f"MARGINAL — Config A mejora +{delta_A:.2f} pero {n_imp_A}/4 folds. "
                    f"Mejoría pequeña, no justifica complejidad adicional.")
    elif best_cfg != "v5b" and delta_best > 10:
        decision = (f"PARCIAL — Mejor config es {best_cfg} (+{delta_best:.2f}) pero "
                    f"requiere validación adicional.")
    else:
        decision = ("FALLIDO ❌ — ningún config híbrido mejora v5b de forma robusta. "
                    "El modelo unificado GB es el ceiling para esta arquitectura. "
                    "Opciones: (1) aceptar v5b +492 y pasar a paper trading, "
                    "(2) explorar LightGBM o XGBoost con early stopping, "
                    "(3) ensemble de GBs con diferentes semillas.")

    print(f"\nDecisión: {decision}")

    results = {
        "fold_detail": fold_detail,
        "totals"     : {k: round(v, 2) for k, v in totals.items()},
        "n_imp_A"    : n_imp_A,
        "n_imp_B"    : n_imp_B,
        "decision"   : decision,
    }

    out_path = OUT_DIR / "exp011b_hybrid_classifier.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados: {out_path}")
    return results


if __name__ == "__main__":
    run_exp011b()
