"""
EXP-010 — Enhanced Features para GB Classifier
===============================================
Hipótesis: Features adicionales que capturan contexto de régimen a 30d
(lz_min_720, lz_max_720, drawdown_720, vol_trend_24, lz_mean_168, equil_accel)
mejoran GB AUC desde mean=0.681 hacia ≥0.70, traduciendo en mejor
total WF vs v5b baseline (+492.29).

Predicción:
  - AUC media mejora ≥ 0.02 (de 0.681 a ≥ 0.70)
  - AUC mejora en ≥ 3/4 folds
  - Total WF mejora vs v5b (+492.29)
  - Si WF > 492 AND AUC_mean > 0.70 → promover a v6

Features nuevas (6):
  lz_min_720   — mínimo lz en 720h (contexto de qué tan extendido ha sido el drawdown)
  lz_max_720   — máximo lz en 720h (contexto de cuánto ha subido el precio relativo)
  drawdown_720 — (close - max_720) / b_price: distancia al máximo 30d en unidades de b_price
  vol_trend_24 — b_ret.diff(24) / b_ret: ¿volatilidad expandiendo o contrayendo en 24h?
  lz_mean_168  — media de lz en 7d: desplazamiento sostenido del equilibrio
  equil_accel  — x0.diff(24).diff(24) / b_price: aceleración del equilibrio

Diseño:
  - Mismas entradas (señal v4 idéntica para v5b y v6)
  - Mismo sizing (prob_ref=0.55, min_mult=0.25, max_mult=2.0)
  - WF folds idénticos
  - Comparación limpia: solo cambia el feature set del GB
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

# Sizing fijo = v5b (comparación limpia)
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

# Features v5b (baseline)
FEATURES_V5B = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168", "direction",
]

# Nuevas features de contexto 30d
FEATURES_NEW = [
    "lz_min_720", "lz_max_720", "drawdown_720",
    "vol_trend_24", "lz_mean_168", "equil_accel",
]

# v6: v5b features + nuevas + direction al final
FEATURES_V6 = FEATURES_V5B[:-1] + FEATURES_NEW + ["direction"]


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

    # --- Nuevas features EXP-010 ---
    lz_min_720   = lz_price.rolling(720, min_periods=1).min()
    lz_max_720   = lz_price.rolling(720, min_periods=1).max()
    drawdown_720 = (c - c.rolling(720, min_periods=1).max()) / (b_price + 1e-2)
    vol_trend_24 = b_ret.diff(24) / (b_ret + 1e-7)
    lz_mean_168  = lz_price.rolling(168, min_periods=24).mean()
    equil_accel  = x0.diff(24).diff(24) / (b_price + 1e-2)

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
    # nuevas
    out["lz_min_720"]   = lz_min_720
    out["lz_max_720"]   = lz_max_720
    out["drawdown_720"] = drawdown_720
    out["vol_trend_24"] = vol_trend_24
    out["lz_mean_168"]  = lz_mean_168
    out["equil_accel"]  = equil_accel
    return out


def extract_all_entries(df: pd.DataFrame, feat_cols_no_dir: list,
                        p: dict = DEFAULTS) -> pd.DataFrame:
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
                for col in feat_cols_no_dir:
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
                for col in feat_cols_no_dir:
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


def train_gb(df_tr: pd.DataFrame, feat_cols: list) -> HistGradientBoostingClassifier:
    avail = [f for f in feat_cols if f in df_tr.columns]
    X = df_tr[avail].values.astype(float)
    y = df_tr["label"].values
    gb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3,
        min_samples_leaf=8, class_weight="balanced", random_state=42)
    gb.fit(X, y)
    return gb


def _feat_importance_str(gb, feat_cols: list, df: pd.DataFrame, top_n: int = 5) -> str:
    avail = [f for f in feat_cols if f in df.columns]
    if not hasattr(gb, "feature_importances_"):
        return ""
    pairs = sorted(zip(avail, gb.feature_importances_), key=lambda x: -x[1])
    return "  ".join(f"{f}={v:.3f}" for f, v in pairs[:top_n])


def run_exp010() -> dict:
    print("=" * 70)
    print("EXP-010 — Enhanced Features para GB Classifier")
    print("=" * 70)
    print(f"\nFeatures baseline (v5b): {len(FEATURES_V5B)-1} + direction")
    print(f"Features expandidas (v6): {len(FEATURES_V6)-1} + direction")
    print("\nNuevas features:")
    descs = {
        "lz_min_720"  : "mínimo lz en 720h (contexto drawdown 30d)",
        "lz_max_720"  : "máximo lz en 720h (contexto upside 30d)",
        "drawdown_720": "(close - max_720) / b_price — distancia al máx 30d",
        "vol_trend_24": "b_ret.diff(24)/b_ret — ¿vol expandiendo o contrayendo?",
        "lz_mean_168" : "media lz 7d — desplazamiento sostenido del equilibrio",
        "equil_accel" : "x0.diff(24).diff(24)/b_price — aceleración del equilibrio",
    }
    for f in FEATURES_NEW:
        print(f"  + {f:16s}: {descs[f]}")

    print("\n[1/3] Cargando y computando features...")
    df_raw = load_btc()
    df     = compute_features(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    # Verificar que nuevas features no tienen NaN excesivo
    for f in FEATURES_NEW:
        nan_pct = df[f].isna().mean()
        print(f"  {f}: NaN={nan_pct:.1%}")

    print("\n[2/3] Extrayendo entries con features completas...")
    all_feats_no_dir = list(dict.fromkeys(
        [f for f in FEATURES_V6 if f != "direction"]
    ))
    df_entries = extract_all_entries(df, all_feats_no_dir)
    n_all = len(df_entries); n_pos = int(df_entries["label"].sum())
    print(f"  Total: {n_all} | WR={n_pos/n_all:.1%} | "
          f"LONG={int((df_entries['direction']==1).sum())} | "
          f"SHORT={int((df_entries['direction']==-1).sum())}")

    print("\n[3/3] Walk-forward comparativo: v5b vs v6...")

    results = {
        "folds": [],
        "features_v5b": FEATURES_V5B,
        "features_new": FEATURES_NEW,
        "features_v6":  FEATURES_V6,
        "sizing": {"prob_ref": PROB_REF, "min_mult": POS_MIN_MULT, "max_mult": POS_MAX_MULT},
    }
    fold_v5b_pnl, fold_v6_pnl = [], []
    fold_auc_v5b, fold_auc_v6  = [], []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_entries["timestamp"]
        df_tr  = df_entries[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_entries[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()

        print(f"\n{'─'*60}")
        print(f"Fold {fold_name}: train {tr_start}→{tr_end} (n={len(df_tr)}) | "
              f"test {te_start}→{te_end} (n={len(df_te)})")

        if len(df_tr) < 20 or len(df_te) < 3:
            print("  SKIP: datos insuficientes"); continue

        # Entrenar ambos GBs con los mismos datos
        gb_v5b = train_gb(df_tr, FEATURES_V5B)
        gb_v6  = train_gb(df_tr, FEATURES_V6)

        avail_v5b = [f for f in FEATURES_V5B if f in df_te.columns]
        avail_v6  = [f for f in FEATURES_V6  if f in df_te.columns]

        prob_v5b = gb_v5b.predict_proba(df_te[avail_v5b].values.astype(float))[:, 1]
        prob_v6  = gb_v6.predict_proba(df_te[avail_v6].values.astype(float))[:, 1]
        y_te = df_te["label"].values

        auc_v5b = roc_auc_score(y_te, prob_v5b) if len(np.unique(y_te)) > 1 else 0.5
        auc_v6  = roc_auc_score(y_te, prob_v6)  if len(np.unique(y_te)) > 1 else 0.5

        pnl_v5b = apply_prob_sizing(df_te["pnl"].values, prob_v5b)
        pnl_v6  = apply_prob_sizing(df_te["pnl"].values, prob_v6)

        da = auc_v6 - auc_v5b; dp = pnl_v6 - pnl_v5b
        print(f"  AUC: v5b={auc_v5b:.4f}  v6={auc_v6:.4f}  Δ={da:+.4f}")
        print(f"  PnL: v5b={pnl_v5b:+.2f}  v6={pnl_v6:+.2f}  Δ={dp:+.2f}")

        # Importancia de features nuevas en v6
        if hasattr(gb_v6, "feature_importances_"):
            all_imp = sorted(zip(avail_v6, gb_v6.feature_importances_), key=lambda x: -x[1])
            new_imp = [(f, v) for f, v in all_imp if f in FEATURES_NEW]
            top5    = all_imp[:5]
            print(f"  Top-5 v6: {', '.join(f'{f}={v:.3f}' for f,v in top5)}")
            print(f"  Nuevas:   {', '.join(f'{f}={v:.3f}' for f,v in new_imp)}")

        fold_v5b_pnl.append(pnl_v5b); fold_v6_pnl.append(pnl_v6)
        fold_auc_v5b.append(auc_v5b); fold_auc_v6.append(auc_v6)

        results["folds"].append({
            "fold"       : fold_name,
            "n_train"    : len(df_tr),
            "n_test"     : len(df_te),
            "auc_v5b"    : round(float(auc_v5b), 4),
            "auc_v6"     : round(float(auc_v6), 4),
            "delta_auc"  : round(float(da), 4),
            "pnl_v5b"    : round(pnl_v5b, 2),
            "pnl_v6"     : round(pnl_v6, 2),
            "delta_pnl"  : round(dp, 2),
        })

    # ─── Resultados globales ───────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS EXP-010")
    print(f"{'='*70}")

    if not fold_v5b_pnl:
        print("ERROR: sin resultados"); return results

    mean_auc_v5b = np.mean(fold_auc_v5b)
    mean_auc_v6  = np.mean(fold_auc_v6)
    total_v5b    = sum(fold_v5b_pnl)
    total_v6     = sum(fold_v6_pnl)
    n_auc_imp    = sum(1 for a5, a6 in zip(fold_auc_v5b, fold_auc_v6) if a6 > a5)
    n_pnl_imp    = sum(1 for p5, p6 in zip(fold_v5b_pnl, fold_v6_pnl) if p6 > p5)

    fold_labels = [f[0] for f in WF_FOLDS]
    print(f"\nAUC por fold:")
    for lbl, a5, a6 in zip(fold_labels, fold_auc_v5b, fold_auc_v6):
        marker = "✅" if a6 > a5 else "❌"
        print(f"  Fold {lbl}: v5b={a5:.4f}  v6={a6:.4f}  Δ={a6-a5:+.4f}  {marker}")
    print(f"  MEAN:   v5b={mean_auc_v5b:.4f}  v6={mean_auc_v6:.4f}  Δ={mean_auc_v6-mean_auc_v5b:+.4f}")

    print(f"\nWF PnL por fold:")
    for lbl, p5, p6 in zip(fold_labels, fold_v5b_pnl, fold_v6_pnl):
        marker = "✅" if p6 > p5 else "❌"
        print(f"  Fold {lbl}: v5b={p5:+.2f}  v6={p6:+.2f}  Δ={p6-p5:+.2f}  {marker}")
    print(f"  TOTAL:  v5b={total_v5b:+.2f}  v6={total_v6:+.2f}  Δ={total_v6-total_v5b:+.2f}")

    print(f"\nAUC mejorado en {n_auc_imp}/4 folds | PnL mejorado en {n_pnl_imp}/4 folds")

    # Decisión
    if mean_auc_v6 > 0.70 and total_v6 > 492 and n_pnl_imp >= 3:
        decision = ("CONFIRMADO ✅ — features adicionales mejoran AUC y WF de forma robusta. "
                    "Promover a v6 con prob_ref=0.55 y feature set expandido.")
    elif total_v6 > 492 and n_pnl_imp >= 3:
        decision = ("PARCIAL (WF) — mejora WF total y ≥3/4 folds pero AUC medio < 0.70. "
                    "Promover de todas formas como v6 (WF es la métrica primaria).")
    elif mean_auc_v6 > mean_auc_v5b + 0.02 and n_auc_imp >= 3:
        decision = ("PARCIAL (AUC) — AUC mejora pero WF no. Features informativas pero "
                    "el sizing prob-weighted no captura el beneficio. Revisar calibración.")
    else:
        decision = ("FALLIDO ❌ — features adicionales no mejoran AUC ni WF de forma robusta. "
                    "El feature set v5b ya es casi completo con la información disponible.")

    print(f"\nDecisión: {decision}")

    results["global"] = {
        "mean_auc_v5b"      : round(float(mean_auc_v5b), 4),
        "mean_auc_v6"       : round(float(mean_auc_v6), 4),
        "delta_mean_auc"    : round(float(mean_auc_v6 - mean_auc_v5b), 4),
        "total_v5b"         : round(total_v5b, 2),
        "total_v6"          : round(total_v6, 2),
        "delta_total"       : round(total_v6 - total_v5b, 2),
        "auc_improved_folds": n_auc_imp,
        "pnl_improved_folds": n_pnl_imp,
        "decision"          : decision,
    }

    out_path = OUT_DIR / "exp010_enhanced_features.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados: {out_path}")
    return results


if __name__ == "__main__":
    run_exp010()
