"""
EXP-003b: Entry Classifier — LONG + SHORT, target PnL > 0
==========================================================
Mejora sobre EXP-003:
  1. Incluye LONG y SHORT entries (v4 signal)
  2. Target correcto: pnl_actual > 0 (no solo "recovery before stop")
  3. Aplica el modelo como filtro adicional en WF real → mide PnL impacto

Hipótesis: features operator-derived en el momento de entrada distinguen trades
rentables de no-rentables mejor que un threshold fijo de qdrift_48.

Walk-forward (acumulativo, evalúa en TEST, aplica modelo en signal):
  Fold A: train=2021-2022 test=2023
  Fold B: train=2021-2023 test=2024
  Fold C: train=2021-2024 test=2025
  Fold D: train=2021-2025 test=2026

Modelos: LogisticRegression (C=0.1), HistGradientBoosting (depth=3)

Métricas:
  - AUC en TEST por fold
  - WF PnL si solo se operan entries con score >= thr (top 50%, top 25%, etc.)
  - Comparación contra v4 baseline (todos los trades)

Decisión:
  PROMOVER si: WF PnL con model filter > v4 baseline en >= 3/4 folds
  INVESTIGAR si: AUC > 0.55 pero PnL improvement marginal
  RECHAZAR si: model PnL < v4 en mayoría de folds
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE     = Path(__file__).parent
REPO     = HERE.parent.parent
DATA_BTC = Path(os.getenv("DATA_BTC",
    str(REPO / "assets/BTCUSDT/data/BTCUSDT_1h_20210101_20260425_binance.csv")))
OUT_DIR  = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)

FEE         = 0.0004
SLIPPAGE    = 0.0002
TOTAL_FEE   = FEE + SLIPPAGE
POSITION_SZ = 1_000.0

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
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio",
    "V_qho", "b_price", "k_t_rel",
    "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168",
    "direction",   # +1 for LONG, -1 for SHORT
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


def quantum_features_full(df: pd.DataFrame, p: dict = DEFAULTS) -> pd.DataFrame:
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

    thr = p.get("tunnel_thr",  DEFAULTS["tunnel_thr"])
    tb  = p.get("tunnel_bars", DEFAULTS["tunnel_bars"])
    in_tunnel = (lz_price.abs() > thr).rolling(tb, min_periods=1).max().astype(bool)

    W_TREND       = int(p.get("w_trend", DEFAULTS["w_trend"]))
    quantum_drift = (np.log(c / c.shift(W_TREND)).fillna(0) /
                     (b_ret * np.sqrt(W_TREND) + 1e-6))

    eq_vel_win  = int(p.get("eq_vel_win", DEFAULTS["eq_vel_win"]))
    eq_velocity = x0.diff(eq_vel_win) / (b_price + 1e-2)
    equil_static = eq_velocity.abs() < float(p.get("eq_vel_thr", DEFAULTS["eq_vel_thr"]))

    w_mom    = int(p.get("w_mom", DEFAULTS["w_mom"]))
    qdrift_mom = (np.log(c / c.shift(w_mom)).fillna(0) /
                  (b_ret * np.sqrt(w_mom) + 1e-6))

    k_t_rel    = 1.0 / lz_price.rolling(24, min_periods=6).std().clip(lower=0.01)
    qdrift_168 = np.log(c / c.shift(168)).fillna(0) / (b_ret * np.sqrt(168) + 1e-6)
    qdrift_336 = np.log(c / c.shift(336)).fillna(0) / (b_ret * np.sqrt(336) + 1e-6)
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
    out["qdrift_mom"]   = qdrift_mom
    out["k_t_rel"]      = k_t_rel
    out["qdrift_48"]    = qdrift_mom      # alias (same window)
    out["qdrift_168"]   = qdrift_168
    out["qdrift_336"]   = qdrift_336
    out["mom_24"]       = mom_24
    out["mom_168"]      = mom_168
    out["lz_min_24"]    = lz_min_24
    out["lz_min_168"]   = lz_min_168
    return out


def build_entry_dataset(df: pd.DataFrame, p: dict = DEFAULTS) -> pd.DataFrame:
    """
    Simula signal v4, registra features en cada entry, y el PnL real de la trade.
    Target: label = 1 si pnl > 0 (después de fees), 0 si pnl <= 0.
    """
    z_en  = p["z_entry"];  z_ex = p["z_exit"]; z_sl = p["z_sl"]
    vc    = p.get("vol_cap",       DEFAULTS["vol_cap"])
    dt    = p.get("drift_thr",     DEFAULTS["drift_thr"])
    smt   = p.get("short_mom_thr", DEFAULTS["short_mom_thr"])

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    eq_st = df["equil_static"].values
    qmom  = df["qdrift_mom"].values
    close = df["close"].values
    ts    = df["timestamp"].values
    n     = len(lz)

    records    = []
    state      = 0
    entry_px   = None
    entry_idx  = None
    entry_dir  = None  # +1 LONG, -1 SHORT

    for i in range(n):
        lz_i = lz[i]
        if not np.isfinite(lz_i): continue
        dr_i = drift[i] if np.isfinite(drift[i]) else 0.0
        eq_i = bool(eq_st[i]) if np.isfinite(eq_st[i]) else False
        qm_i = qmom[i]  if np.isfinite(qmom[i])  else 0.0
        bull = dr_i > dt; bear = dr_i < -dt; eq = not (bull or bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc and eq_i:
                if lz_i < -z_en and (eq or bull):
                    state = 1; entry_px = close[i]; entry_idx = i; entry_dir = 1
                elif lz_i > z_en and (eq or bear) and qm_i <= smt:
                    state = -1; entry_px = close[i]; entry_idx = i; entry_dir = -1

        elif state == 1:
            if lz_i < -(z_en + z_sl) or lz_i > -z_ex or bool(tun[i]) or bear:
                gross = POSITION_SZ * (close[i] - entry_px) / entry_px
                pnl   = gross - 2 * TOTAL_FEE * POSITION_SZ
                row   = {"timestamp": ts[entry_idx], "direction": 1,
                         "entry_close": entry_px, "exit_close": close[i],
                         "pnl": pnl, "label": int(pnl > 0)}
                for col in FEATURE_COLS[:-1]:   # skip "direction", added separately
                    if col in df.columns:
                        v = float(df[col].iloc[entry_idx])
                        row[col] = v if np.isfinite(v) else 0.0
                records.append(row); state = 0

        else:  # SHORT
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or bull:
                gross = POSITION_SZ * (entry_px - close[i]) / entry_px
                pnl   = gross - 2 * TOTAL_FEE * POSITION_SZ
                row   = {"timestamp": ts[entry_idx], "direction": -1,
                         "entry_close": entry_px, "exit_close": close[i],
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


def sim_filtered(df_entries: pd.DataFrame, df_feat: pd.DataFrame,
                 prob: np.ndarray, prob_thr: float) -> float:
    """
    Suma PnL de entries con prob >= prob_thr (usando pnl precomputado del dataset).
    """
    mask = prob >= prob_thr
    return float(df_entries[mask]["pnl"].sum())


def run_exp003b():
    print("=" * 70)
    print("EXP-003b: Entry Classifier (LONG+SHORT, target=PnL>0)")
    print("=" * 70)

    print("\n[1/3] Cargando y computando features...")
    df_raw = load_btc()
    df     = quantum_features_full(df_raw)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    print("[2/3] Construyendo dataset de entries (v4 signal)...")
    df_entries = build_entry_dataset(df)
    n_all  = len(df_entries)
    n_lab1 = int(df_entries["label"].sum())

    print(f"  Total entries: {n_all}")
    print(f"  label=1 (pnl>0): {n_lab1} ({100*n_lab1/n_all:.1f}%)")
    print(f"  label=0 (pnl<=0): {n_all-n_lab1} ({100*(n_all-n_lab1)/n_all:.1f}%)")
    print(f"  LONG: {(df_entries['direction']==1).sum()}  "
          f"SHORT: {(df_entries['direction']==-1).sum()}")

    by_year = df_entries.groupby(df_entries["timestamp"].dt.year).agg(
        n=("pnl","count"), pnl=("pnl","sum"), wr=("label","mean"))
    print("\n  Per-year summary:")
    for yr, row in by_year.iterrows():
        print(f"    {yr}: n={int(row['n'])} pnl={row['pnl']:+.1f} WR={row['wr']:.1%}")

    results = {"dataset_stats": {"n": n_all, "pct_pos": round(n_lab1/n_all,4)},
               "folds": []}

    print("\n[3/3] Walk-forward...")
    avail_feats = [f for f in FEATURE_COLS if f in df_entries.columns]

    fold_auc_lr, fold_auc_gb = [], []
    fold_pnl_v4, fold_pnl_gb50, fold_pnl_gb75 = [], [], []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col     = df_entries["timestamp"]
        mask_train = (ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))
        mask_test  = (ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))
        df_tr = df_entries[mask_train].copy()
        df_te = df_entries[mask_test].copy()

        print(f"\n{'─'*60}")
        print(f"Fold {fold_name}: train {tr_start}→{tr_end}  |  test {te_start}→{te_end}")
        print(f"  Train: n={len(df_tr)}  WR={df_tr['label'].mean():.1%}  "
              f"PnL={df_tr['pnl'].sum():+.1f}")
        print(f"  Test:  n={len(df_te)}  WR={df_te['label'].mean():.1%}  "
              f"PnL={df_te['pnl'].sum():+.1f}  (v4 baseline)")

        if len(df_tr) < 20 or len(df_te) < 5 or len(df_te["label"].unique()) < 2:
            print("  SKIP: datos insuficientes o clase degenerada")
            continue

        X_tr = df_tr[avail_feats].values.astype(float)
        y_tr = df_tr["label"].values
        X_te = df_te[avail_feats].values.astype(float)
        y_te = df_te["label"].values

        # Logistic Regression
        lr = Pipeline([("sc", StandardScaler()),
                       ("clf", LogisticRegression(C=0.1, max_iter=1000,
                                                   class_weight="balanced", random_state=42))])
        lr.fit(X_tr, y_tr)
        lr_prob = lr.predict_proba(X_te)[:, 1]
        auc_lr  = roc_auc_score(y_te, lr_prob)

        # HistGradientBoosting
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03,
                                             max_depth=3, min_samples_leaf=8,
                                             class_weight="balanced", random_state=42)
        gb.fit(X_tr, y_tr)
        gb_prob = gb.predict_proba(X_te)[:, 1]
        auc_gb  = roc_auc_score(y_te, gb_prob)

        # PnL con diferentes filtros
        pnl_v4_base = float(df_te["pnl"].sum())
        pnl_gb50    = sim_filtered(df_te, None, gb_prob, np.percentile(gb_prob, 50))
        pnl_gb75    = sim_filtered(df_te, None, gb_prob, np.percentile(gb_prob, 75))
        pnl_lr50    = sim_filtered(df_te, None, lr_prob, np.percentile(lr_prob, 50))

        n_gb50 = int((gb_prob >= np.percentile(gb_prob, 50)).sum())
        n_gb75 = int((gb_prob >= np.percentile(gb_prob, 75)).sum())

        print(f"\n  LR AUC={auc_lr:.4f}  |  GB AUC={auc_gb:.4f}")
        print(f"  v4 baseline: pnl={pnl_v4_base:+.2f}  n={len(df_te)}")
        print(f"  GB top-50%:  pnl={pnl_gb50:+.2f}  n={n_gb50}  Δ={pnl_gb50-pnl_v4_base:+.2f}")
        print(f"  GB top-25%:  pnl={pnl_gb75:+.2f}  n={n_gb75}  Δ={pnl_gb75-pnl_v4_base:+.2f}")
        print(f"  LR top-50%:  pnl={pnl_lr50:+.2f}  "
              f"n={int((lr_prob >= np.percentile(lr_prob, 50)).sum())}")

        # Feature importance via permutation
        from sklearn.inspection import permutation_importance as _pi
        pi = _pi(gb, X_te, y_te, n_repeats=5, random_state=42, scoring="roc_auc")
        fi = dict(zip(avail_feats, pi.importances_mean))
        top5 = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"  Top features: {', '.join(f'{k}={v:.3f}' for k,v in top5)}")

        fold_auc_lr.append(auc_lr);  fold_auc_gb.append(auc_gb)
        fold_pnl_v4.append(pnl_v4_base)
        fold_pnl_gb50.append(pnl_gb50); fold_pnl_gb75.append(pnl_gb75)

        results["folds"].append({
            "fold"              : fold_name,
            "n_train"           : len(df_tr),
            "n_test"            : len(df_te),
            "auc_lr"            : round(float(auc_lr),4),
            "auc_gb"            : round(float(auc_gb),4),
            "pnl_v4_baseline"   : round(pnl_v4_base,2),
            "pnl_gb_top50pct"   : round(pnl_gb50,2),
            "pnl_gb_top25pct"   : round(pnl_gb75,2),
            "pnl_lr_top50pct"   : round(pnl_lr50,2),
            "top_features_gb"   : {k:round(v,4) for k,v in top5},
        })

    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS EXP-003b")
    print(f"{'='*70}")
    print(f"GB  AUC por fold:  {[f'{a:.4f}' for a in fold_auc_gb]}")
    print(f"LR  AUC por fold:  {[f'{a:.4f}' for a in fold_auc_lr]}")
    if fold_auc_gb:
        print(f"Mean AUC GB: {np.mean(fold_auc_gb):.4f}  |  LR: {np.mean(fold_auc_lr):.4f}")
    print(f"\nv4 baseline PnL:   {[f'{p:+.1f}' for p in fold_pnl_v4]}")
    print(f"GB top-50% PnL:    {[f'{p:+.1f}' for p in fold_pnl_gb50]}")
    print(f"GB top-25% PnL:    {[f'{p:+.1f}' for p in fold_pnl_gb75]}")

    print(f"\nTotales:")
    print(f"  v4 baseline:   {sum(fold_pnl_v4):+.2f}  "
          f"({sum(1 for p in fold_pnl_v4 if p>0)}/{len(fold_pnl_v4)} folds+)")
    print(f"  GB top-50%:    {sum(fold_pnl_gb50):+.2f}  "
          f"({sum(1 for p in fold_pnl_gb50 if p>0)}/{len(fold_pnl_gb50)} folds+)")
    print(f"  GB top-25%:    {sum(fold_pnl_gb75):+.2f}  "
          f"({sum(1 for p in fold_pnl_gb75 if p>0)}/{len(fold_pnl_gb75)} folds+)")

    n_improved_50 = sum(1 for b,f in zip(fold_pnl_v4, fold_pnl_gb50) if f > b)
    n_improved_75 = sum(1 for b,f in zip(fold_pnl_v4, fold_pnl_gb75) if f > b)
    print(f"\nFolds donde GB top-50% > v4 baseline: {n_improved_50}/{len(fold_pnl_v4)}")
    print(f"Folds donde GB top-25% > v4 baseline: {n_improved_75}/{len(fold_pnl_v4)}")

    if n_improved_50 >= 3 and sum(fold_pnl_gb50) > sum(fold_pnl_v4):
        decision = "PROMOVER → usar GB score >= p50 como filtro adicional en v4 (v5 = v4 + GB entry filter)"
    elif n_improved_50 >= 2 or np.mean(fold_auc_gb) >= 0.55:
        decision = "INVESTIGAR → señal débil; probar con más datos (cross-asset) o ventanas distintas"
    else:
        decision = "RECHAZAR → el modelo no mejora v4; los filtros lineales ya capturan el edge"

    print(f"\nDecisión: {decision}")

    results["global_stats"] = {
        "mean_auc_gb"      : round(float(np.mean(fold_auc_gb)), 4) if fold_auc_gb else None,
        "total_v4_baseline": round(sum(fold_pnl_v4), 2),
        "total_gb_top50"   : round(sum(fold_pnl_gb50), 2),
        "total_gb_top25"   : round(sum(fold_pnl_gb75), 2),
        "folds_improved_50": n_improved_50,
        "folds_improved_75": n_improved_75,
        "decision"         : decision,
    }

    out_path = OUT_DIR / "exp003b_entry_classifier.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados guardados: {out_path}")
    return results


if __name__ == "__main__":
    run_exp003b()
