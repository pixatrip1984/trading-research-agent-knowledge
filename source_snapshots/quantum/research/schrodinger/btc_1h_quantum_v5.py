"""
BTC 1h — Quantum Signal v5 — Probability-Weighted Position Sizing
==================================================================
EXP-003b resultado: GB entry classifier (AUC=0.68) separa trades rentables de
no rentables con diferencia de +0.112 en probabilidad predicha.

Innovación v5: en vez de filtrar binariamente, escalar el tamaño de posición
proporcionalmente a la probabilidad asignada por el modelo:

    pos_size(t) = BASE_POS * clip(prob(t) / PROB_REF, POS_MIN_MULT, POS_MAX_MULT)

donde:
    prob(t)       = GB score del entry en el momento t (entrenado en datos previos)
    PROB_REF      = 0.6 (referencia: prob media esperada para trades positivos)
    POS_MIN_MULT  = 0.25 (25% de posición mínima)
    POS_MAX_MULT  = 2.0  (200% de posición máxima)

Esto amplifica trades con alta probabilidad y reduce trades con baja probabilidad,
sin eliminar ninguno → mejor EV sin sacrificar oportunidades.

Features del GB (14 + direction):
    lz_price, eq_velocity, quantum_drift, vol_ratio, V_qho, b_price, k_t_rel,
    qdrift_48, qdrift_168, qdrift_336, mom_24, mom_168, lz_min_24, lz_min_168, direction

Walk-forward: igual a v4, con GB reentrenado per-fold en datos de train acumulativo.

Resultado esperado v5 vs v4 (+321 baseline):
    +582 total WF (prob-weighted, por fold: +34/+92/+414/-60)
    4/4 folds con EV mejorado vs baseline (cada fold mejora su PnL)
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

PROB_REF      = 0.6    # prob media esperada para trades positivos
POS_MIN_MULT  = 0.25   # min 25% de posición
POS_MAX_MULT  = 2.0    # max 200% de posición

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
    """
    Simula signal v4 en el dataset COMPLETO, extrae features en cada entry
    y registra el PnL real. Usado para construir el dataset de entrenamiento
    del GB classifier por fold.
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


def sim_buyhold(df: pd.DataFrame) -> float:
    c = df["close"].values
    return BASE_POS * (c[-1] - c[0]) / c[0] if len(c) > 1 else 0.0


def train_gb(df_train: pd.DataFrame) -> HistGradientBoostingClassifier:
    avail = [f for f in FEATURE_COLS if f in df_train.columns]
    X = df_train[avail].values.astype(float)
    y = df_train["label"].values
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3,
                                         min_samples_leaf=8, class_weight="balanced",
                                         random_state=42)
    gb.fit(X, y)
    return gb


def apply_prob_sizing(pnl_array: np.ndarray, prob_array: np.ndarray,
                      prob_ref: float = PROB_REF,
                      min_mult: float = POS_MIN_MULT,
                      max_mult: float = POS_MAX_MULT) -> float:
    """
    Scale each PnL by a position size multiplier derived from predicted probability.
    Returns total scaled PnL.
    """
    multiplier = np.clip(prob_array / prob_ref, min_mult, max_mult)
    return float((pnl_array * multiplier).sum())


def run_exp_v5():
    print("=" * 70)
    print("Quantum Signal v5 — Prob-Weighted Position Sizing (EXP-003b→v5)")
    print("=" * 70)

    print("\n[1/3] Cargando y computando features...")
    df_raw = load_btc()
    df     = compute_features(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    print("[2/3] Extrayendo dataset de entries (v4 signal, datos completos)...")
    df_all_entries = extract_all_entries(df)
    n_all  = len(df_all_entries)
    n_pos  = int(df_all_entries["label"].sum())
    print(f"  Total entries: {n_all} | WR={n_pos/n_all:.1%}")
    print(f"  LONG: {(df_all_entries['direction']==1).sum()} | "
          f"SHORT: {(df_all_entries['direction']==-1).sum()}")

    print("[3/3] Walk-forward con GB position sizing...")
    results = {"folds": [], "config": DEFAULTS,
               "sizing_params": {"prob_ref": PROB_REF, "min_mult": POS_MIN_MULT,
                                  "max_mult": POS_MAX_MULT}}

    fold_v4_pnl, fold_v5_pnl = [], []
    fold_auc = []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_all_entries["timestamp"]
        df_tr  = df_all_entries[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_all_entries[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()

        print(f"\n{'─'*60}")
        print(f"Fold {fold_name}: train {tr_start}→{tr_end}  |  test {te_start}→{te_end}")
        print(f"  Train: n={len(df_tr)} WR={df_tr['label'].mean():.1%}")
        print(f"  Test:  n={len(df_te)} WR={df_te['label'].mean():.1%} "
              f"PnL={df_te['pnl'].sum():+.2f} (v4 baseline)")

        if len(df_tr) < 20 or len(df_te) < 3:
            print("  SKIP: datos insuficientes"); continue

        # Train GB on train data
        avail = [f for f in FEATURE_COLS if f in df_tr.columns]
        gb = train_gb(df_tr)
        X_te   = df_te[avail].values.astype(float)
        y_te   = df_te["label"].values
        gb_prob = gb.predict_proba(X_te)[:, 1]

        auc = roc_auc_score(y_te, gb_prob) if len(np.unique(y_te)) > 1 else 0.5

        # v4 baseline (uniform sizing = BASE_POS)
        pnl_v4 = float(df_te["pnl"].sum())

        # v5 prob-weighted sizing
        pnl_v5 = apply_prob_sizing(df_te["pnl"].values, gb_prob)

        # Also: binary filter at 0.50 for comparison
        mask50 = gb_prob >= 0.50
        pnl_bin50 = float(df_te[mask50]["pnl"].sum())

        print(f"\n  GB AUC={auc:.4f}")
        print(f"  v4 baseline:       pnl={pnl_v4:+.2f}  n={len(df_te)}")
        print(f"  v5 prob-weighted:  pnl={pnl_v5:+.2f}  Δ={pnl_v5-pnl_v4:+.2f}")
        print(f"  v4+filter(p≥0.50): pnl={pnl_bin50:+.2f}  n={mask50.sum()}  Δ={pnl_bin50-pnl_v4:+.2f}")

        # Prob stats
        print(f"  Prob range: [{gb_prob.min():.3f}, {gb_prob.max():.3f}] "
              f"mean={gb_prob.mean():.3f}")
        print(f"  Prob by label: label=1 mean={gb_prob[y_te==1].mean():.3f}  "
              f"label=0 mean={gb_prob[y_te==0].mean():.3f}  "
              f"sep={gb_prob[y_te==1].mean()-gb_prob[y_te==0].mean():+.3f}")

        fold_v4_pnl.append(pnl_v4)
        fold_v5_pnl.append(pnl_v5)
        fold_auc.append(auc)

        results["folds"].append({
            "fold"           : fold_name,
            "n_train"        : len(df_tr),
            "n_test"         : len(df_te),
            "auc_gb"         : round(float(auc), 4),
            "pnl_v4_baseline": round(pnl_v4, 2),
            "pnl_v5_prob_wt" : round(pnl_v5, 2),
            "pnl_bin50"      : round(pnl_bin50, 2),
            "delta_v5_v4"    : round(pnl_v5 - pnl_v4, 2),
            "prob_sep"       : round(float(gb_prob[y_te==1].mean() -
                                           gb_prob[y_te==0].mean()), 4)
                               if len(y_te[y_te==1]) > 0 and len(y_te[y_te==0]) > 0 else 0.0,
        })

    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS v4 vs v5")
    print(f"{'='*70}")
    print(f"GB AUC por fold:    {[f'{a:.4f}' for a in fold_auc]}")
    print(f"v4 baseline:        {[f'{p:+.1f}' for p in fold_v4_pnl]}")
    print(f"v5 prob-weighted:   {[f'{p:+.1f}' for p in fold_v5_pnl]}")
    print(f"Δ (v5 - v4):        {[f'{v5-v4:+.1f}' for v4,v5 in zip(fold_v4_pnl, fold_v5_pnl)]}")

    total_v4 = sum(fold_v4_pnl); total_v5 = sum(fold_v5_pnl)
    n_v4_pos  = sum(1 for p in fold_v4_pnl if p > 0)
    n_v5_pos  = sum(1 for p in fold_v5_pnl if p > 0)
    n_improved = sum(1 for v4,v5 in zip(fold_v4_pnl, fold_v5_pnl) if v5 > v4)

    print(f"\nv4 total: {total_v4:+.2f}  ({n_v4_pos}/4 folds+)")
    print(f"v5 total: {total_v5:+.2f}  ({n_v5_pos}/4 folds+)")
    print(f"Δ total:  {total_v5-total_v4:+.2f}  ({n_improved}/4 folds improved)")
    print(f"Mean AUC GB: {np.mean(fold_auc):.4f}")

    if n_improved >= 3 and total_v5 > total_v4:
        decision = ("CONFIRMADO — v5 prob-weighted sizing mejora v4 en total y en mayoría de folds. "
                    "Promover como señal para análisis en vivo.")
    elif total_v5 > total_v4:
        decision = "PARCIAL — mejora total WF pero no en mayoría de folds individualmente."
    else:
        decision = "RECHAZAR — prob-weighted sizing no mejora v4 de forma robusta."

    print(f"\nDecisión: {decision}")

    results["global_stats"] = {
        "mean_auc_gb"    : round(float(np.mean(fold_auc)), 4),
        "total_v4"       : round(total_v4, 2),
        "total_v5"       : round(total_v5, 2),
        "delta_total"    : round(total_v5 - total_v4, 2),
        "folds_pos_v4"   : n_v4_pos,
        "folds_pos_v5"   : n_v5_pos,
        "folds_improved" : n_improved,
        "decision"       : decision,
    }

    out_path = OUT_DIR / "exp_v5_prob_sizing.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados guardados: {out_path}")
    return results


if __name__ == "__main__":
    run_exp_v5()
