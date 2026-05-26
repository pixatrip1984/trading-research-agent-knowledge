"""
EXP-003: First-Passage / Recovery Time Prediction
====================================================
Hipótesis: La probabilidad de recuperación al equilibrio (antes de tocar stop-loss)
es predecible desde features del operador Fokker-Planck evaluados en el momento
de entrada (equil_static=True, lz_price < -z_entry).

Target binario:
  label=1: lz_price > -z_exit  ANTES de lz_price < -(z_entry + z_sl)
  label=0: stop tocado, o horizonte MAX_HORIZON agotado (conservative)

Features en el momento de entrada:
  - lz_price       : desplazamiento normalizado (profundidad del dip)
  - eq_velocity    : velocidad de x0 justo antes de la entrada
  - quantum_drift  : tendencia secular (30d)
  - vol_ratio      : volatilidad actual vs baseline
  - V_qho          : energía potencial QHO = 0.5 * lz^2
  - b_price        : escala Laplace del precio (volatilidad local)
  - k_t_rel        : rigidez local (proxy spring constant, 1/std(lz,24h))
  - qdrift_48      : drift a 48h (tendencia corta)
  - qdrift_336     : drift a 336h = 14d (tendencia media)
  - mom_24         : momentum 24h (retorno log acumulado)
  - mom_168        : momentum 168h = 1 semana
  - lz_min_24      : mínimo de lz en las últimas 24h (profundidad reciente)
  - lz_min_168     : mínimo de lz en las últimas 168h (dip histórico reciente)
  - equil_age      : barras desde el último cambio de equil_static (estabilidad)

Walk-forward (acumulativo, sin leakage):
  Fold A: train=2021-2022, test=2023
  Fold B: train=2021-2023, test=2024
  Fold C: train=2021-2024, test=2025
  Fold D: train=2021-2025, test=2026

Modelos CPU: LogisticRegression (C=0.1), HistGradientBoosting (depth=3)

Métricas:
  - AUC en TEST por fold
  - Top-decile EV: PnL si solo operamos el 10% con mayor prob predicha
  - Baseline: todos los trades (sin filtro de modelo)

Decisión:
  PROMOVER si: AUC_GB >= 0.55 en >= 3/4 folds O top-decile EV > 0 en >= 3/4 folds
  RECHAZAR si: AUC_GB < 0.52 en todos los folds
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
MAX_HORIZON = 168   # barras máx para resolver el label (1 semana)

DEFAULTS = {
    "w_equil"    : 168,
    "w_laplace"  : 48,
    "z_entry"    : 1.6,
    "z_exit"     : 0.3,
    "z_sl"       : 1.5,
    "vol_cap"    : 2.5,
    "tunnel_bars": 6,
    "tunnel_thr" : 2.5,
    "drift_thr"  : 1.5,
    "w_trend"    : 720,
    "eq_vel_thr" : 0.20,
    "eq_vel_win" : 24,
}

# Walk-forward: train acumulativo hasta el start del test
WF_FOLDS = [
    ("A", "2021-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("B", "2021-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("C", "2021-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("D", "2021-01-01", "2025-12-31", "2026-01-01", "2026-04-25"),
]

FEATURE_COLS = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio",
    "V_qho", "b_price", "k_t_rel",
    "qdrift_48", "qdrift_336", "mom_24", "mom_168",
    "lz_min_24", "lz_min_168", "equil_age",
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


def quantum_features(df: pd.DataFrame, p: dict = DEFAULTS) -> pd.DataFrame:
    """Compute all quantum features (v3 + EXP-003 additions)."""
    c   = df["close"].copy()
    r   = df["log_ret"].copy()
    we  = p["w_equil"]
    wl  = p["w_laplace"]
    tb  = p.get("tunnel_bars", DEFAULTS["tunnel_bars"])
    thr = p.get("tunnel_thr",  DEFAULTS["tunnel_thr"])

    x0       = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x  = c - x0
    b_price  = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-2)
    lz_price = delta_x / b_price

    b_ret    = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
    lz_ret   = r / b_ret
    V_qho    = 0.5 * lz_price ** 2

    vol_curr  = r.abs().rolling(24,  min_periods=4).mean()
    vol_base  = r.abs().rolling(we,  min_periods=24).mean()
    vol_ratio = vol_curr / (vol_base + 1e-10)

    tunnel_event = lz_price.abs() > thr
    in_tunnel    = tunnel_event.rolling(tb, min_periods=1).max().astype(bool)

    W_TREND       = int(p.get("w_trend", DEFAULTS["w_trend"]))
    long_cum_ret  = np.log(c / c.shift(W_TREND)).fillna(0)
    trend_vol_exp = b_ret * np.sqrt(W_TREND)
    quantum_drift = long_cum_ret / (trend_vol_exp + 1e-6)

    eq_vel_win    = int(p.get("eq_vel_win", DEFAULTS["eq_vel_win"]))
    eq_velocity   = x0.diff(eq_vel_win) / (b_price + 1e-2)
    eq_vel_thr    = float(p.get("eq_vel_thr", DEFAULTS["eq_vel_thr"]))
    equil_static  = eq_velocity.abs() < eq_vel_thr

    # ── EXP-003 features adicionales ──────────────────────────────────────────
    # Local spring constant proxy: inverse of lz variance in short window
    lz_std_24 = lz_price.rolling(24, min_periods=6).std().clip(lower=0.01)
    k_t_rel   = 1.0 / lz_std_24

    # Multi-scale drift
    qdrift_48  = np.log(c / c.shift(48)).fillna(0)  / (b_ret * np.sqrt(48)  + 1e-6)
    qdrift_336 = np.log(c / c.shift(336)).fillna(0) / (b_ret * np.sqrt(336) + 1e-6)

    # Momentum (log-returns sobre ventanas fijas)
    mom_24  = np.log(c / c.shift(24)).fillna(0)
    mom_168 = np.log(c / c.shift(168)).fillna(0)

    # Profundidad mínima reciente del dip
    lz_min_24  = lz_price.rolling(24,  min_periods=1).min()
    lz_min_168 = lz_price.rolling(168, min_periods=1).min()

    # Edad del régimen equil_static (barras desde el último cambio de estado)
    eq_change    = equil_static.astype(int).diff().abs().fillna(0)
    eq_change_idx = eq_change[eq_change > 0].index
    equil_age = pd.Series(np.nan, index=df.index)
    if len(eq_change_idx) > 0:
        prev_change = pd.Series(0, index=df.index)
        for i, idx in enumerate(df.index):
            changes_before = eq_change_idx[eq_change_idx <= idx]
            if len(changes_before) > 0:
                prev_change.iloc[i] = changes_before[-1]
        equil_age = pd.Series(df.index, index=df.index) - prev_change
        equil_age = equil_age.clip(lower=0)

    out = df.copy()
    out["x0"]            = x0
    out["b_price"]       = b_price
    out["lz_price"]      = lz_price
    out["b_ret"]         = b_ret
    out["lz_ret"]        = lz_ret
    out["V_qho"]         = V_qho
    out["vol_ratio"]     = vol_ratio
    out["in_tunnel"]     = in_tunnel
    out["quantum_drift"] = quantum_drift
    out["eq_velocity"]   = eq_velocity
    out["equil_static"]  = equil_static
    out["k_t_rel"]       = k_t_rel
    out["qdrift_48"]     = qdrift_48
    out["qdrift_336"]    = qdrift_336
    out["mom_24"]        = mom_24
    out["mom_168"]       = mom_168
    out["lz_min_24"]     = lz_min_24
    out["lz_min_168"]    = lz_min_168
    out["equil_age"]     = equil_age
    return out


def signal_v3(df: pd.DataFrame, p: dict = DEFAULTS) -> np.ndarray:
    """Señal cuántica v3 con equil_static filter (estado machine FLAT/LONG/SHORT)."""
    z_en  = p["z_entry"]
    z_ex  = p["z_exit"]
    z_sl  = p["z_sl"]
    vc    = p.get("vol_cap",   DEFAULTS["vol_cap"])
    dt    = p.get("drift_thr", DEFAULTS["drift_thr"])

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    eq_st = df["equil_static"].values
    n     = len(lz)
    sigs  = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        lz_i = lz[i]
        dr_i = drift[i] if np.isfinite(drift[i]) else 0.0
        eq_i = bool(eq_st[i]) if np.isfinite(eq_st[i]) else False
        if not np.isfinite(lz_i):
            sigs[i] = state; continue

        bull = dr_i >  dt
        bear = dr_i < -dt
        eq   = not (bull or bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc and eq_i:
                if lz_i < -z_en and (eq or bull):
                    state = 1
                elif lz_i > z_en and (eq or bear):
                    state = -1
        elif state == 1:
            if lz_i < -(z_en + z_sl) or lz_i > -z_ex or bool(tun[i]) or bear:
                state = 0
        else:
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or bull:
                state = 0
        sigs[i] = state
    return sigs


def build_entry_dataset(df: pd.DataFrame, p: dict = DEFAULTS) -> pd.DataFrame:
    """
    Construye dataset de LONG entries con labels de first-passage.

    Para cada entrada LONG (signal 0→1):
      label=1 si lz_price > -z_exit antes de lz_price < -(z_entry + z_sl)
      label=0 si toca stop-loss, o si no se resuelve en MAX_HORIZON barras

    Features tomadas en la barra de entrada (sin lookahead).
    """
    z_en = p["z_entry"]
    z_ex = p["z_exit"]
    z_sl = p["z_sl"]

    stop_level   = -(z_en + z_sl)   # -3.1
    target_level = -z_ex            # -0.3

    sigs  = signal_v3(df, p)
    lz    = df["lz_price"].values
    close = df["close"].values
    ts    = df["timestamp"].values
    n     = len(df)

    records = []
    for i in range(1, n):
        # LONG entry: transición de 0 a 1
        if sigs[i] == 1 and sigs[i - 1] != 1:
            # Forward-look: ¿recuperación o stop?
            recovered        = False
            bars_to_exit     = MAX_HORIZON
            horizon_exceeded = True

            for j in range(i + 1, min(i + MAX_HORIZON + 1, n)):
                lz_j = lz[j]
                if not np.isfinite(lz_j):
                    continue
                if lz_j > target_level:
                    recovered        = True
                    bars_to_exit     = j - i
                    horizon_exceeded = False
                    break
                if lz_j < stop_level:
                    recovered        = False
                    bars_to_exit     = j - i
                    horizon_exceeded = False
                    break

            row = {
                "timestamp"       : ts[i],
                "entry_close"     : float(close[i]),
                "label"           : int(recovered),
                "bars_to_exit"    : bars_to_exit,
                "horizon_exceeded": horizon_exceeded,
            }
            for col in FEATURE_COLS:
                if col in df.columns:
                    row[col] = float(df[col].iloc[i]) if np.isfinite(float(df[col].iloc[i])) else 0.0

            records.append(row)

    return pd.DataFrame(records)


def approx_pnl_per_trade(row: pd.Series) -> float:
    """
    PnL aproximado por trade usando la salida del label.
    Fórmula: pos_sz * Δlz * b_price / close - 2*fee*pos_sz
    """
    b_p   = float(row.get("b_price",    200.0))
    close = float(row.get("entry_close", 50000.0))
    z_en  = DEFAULTS["z_entry"]
    z_ex  = DEFAULTS["z_exit"]
    z_sl  = DEFAULTS["z_sl"]

    if row["label"] == 1:
        delta_lz = z_en - z_ex          # +1.3 (precio sube)
    else:
        delta_lz = -(z_sl)              # -1.5 (stop)

    gross = POSITION_SZ * delta_lz * b_p / (close + 1e-6)
    return gross - 2.0 * TOTAL_FEE * POSITION_SZ


def eval_subset(df_subset: pd.DataFrame) -> dict:
    pnl_list = [approx_pnl_per_trade(row) for _, row in df_subset.iterrows()]
    if not pnl_list:
        return {"n": 0, "pnl": 0.0, "wr": 0.0, "ev": 0.0}
    total = float(sum(pnl_list))
    wr    = float(sum(1 for p in pnl_list if p > 0)) / len(pnl_list)
    return {"n": len(pnl_list), "pnl": total, "wr": wr, "ev": total / len(pnl_list)}


def eval_top_decile(df_test: pd.DataFrame, y_prob: np.ndarray) -> dict:
    """Top 10% de entradas según probabilidad predicha."""
    if len(df_test) < 10:
        return {"n": 0, "pnl": 0.0, "wr": 0.0, "ev": 0.0}
    thr = np.percentile(y_prob, 90)
    mask = y_prob >= thr
    return eval_subset(df_test[mask])


def eval_top_quartile(df_test: pd.DataFrame, y_prob: np.ndarray) -> dict:
    """Top 25% de entradas."""
    if len(df_test) < 4:
        return {"n": 0, "pnl": 0.0, "wr": 0.0, "ev": 0.0}
    thr = np.percentile(y_prob, 75)
    mask = y_prob >= thr
    return eval_subset(df_test[mask])


def run_exp003():
    print("=" * 70)
    print("EXP-003: First-Passage / Recovery Time Prediction")
    print("=" * 70)

    print("\n[1/4] Cargando datos BTC 1h...")
    df_raw = load_btc()
    print(f"  {len(df_raw):,} barras | {df_raw['timestamp'].min()} → {df_raw['timestamp'].max()}")

    print("[2/4] Computando features cuánticas (v3 + EXP-003)...")
    df = quantum_features(df_raw)

    print("[3/4] Construyendo dataset de entries con labels first-passage...")
    df_entries = build_entry_dataset(df)
    df_entries["timestamp"] = pd.to_datetime(df_entries["timestamp"], utc=True)

    n_total   = len(df_entries)
    n_label1  = int(df_entries["label"].sum())
    n_label0  = n_total - n_label1
    n_censored = int(df_entries["horizon_exceeded"].sum())
    mean_bars = float(df_entries["bars_to_exit"].mean())

    print(f"  Total LONG entries: {n_total}")
    print(f"  label=1 (recovery):   {n_label1}  ({100*n_label1/n_total:.1f}%)")
    print(f"  label=0 (stop/timeout): {n_label0} ({100*n_label0/n_total:.1f}%)")
    print(f"  horizon_exceeded:       {n_censored} ({100*n_censored/n_total:.1f}%)")
    print(f"  Avg bars to exit:       {mean_bars:.1f}")

    print("[4/4] Walk-forward por fold...\n")

    results = {
        "config": DEFAULTS,
        "max_horizon": MAX_HORIZON,
        "dataset_stats": {
            "n_total": n_total, "n_label1": n_label1, "n_label0": n_label0,
            "n_censored": n_censored, "pct_recovery": round(n_label1/n_total, 4),
        },
        "folds": [],
    }

    fold_auc_lr, fold_auc_gb = [], []
    fold_decile_ev_gb, fold_quartile_ev_gb = [], []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col     = df_entries["timestamp"]
        mask_train = (ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))
        mask_test  = (ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))
        df_tr = df_entries[mask_train].copy()
        df_te = df_entries[mask_test].copy()

        print(f"{'─'*60}")
        print(f"Fold {fold_name}: train {tr_start}→{tr_end} | test {te_start}→{te_end}")
        print(f"  Train: n={len(df_tr)} | label=1: {df_tr['label'].sum()} ({100*df_tr['label'].mean():.1f}%)")
        print(f"  Test:  n={len(df_te)} | label=1: {df_te['label'].sum()} ({100*df_te['label'].mean():.1f}%)")

        if len(df_tr) < 15 or len(df_te) < 5 or len(df_te["label"].unique()) < 2:
            print("  SKIP: datos insuficientes o clase degenerada en test")
            continue

        avail_feats = [f for f in FEATURE_COLS if f in df_tr.columns]
        X_tr = df_tr[avail_feats].values.astype(float)
        y_tr = df_tr["label"].values
        X_te = df_te[avail_feats].values.astype(float)
        y_te = df_te["label"].values

        # Baseline (todos los trades, sin modelo)
        baseline = eval_subset(df_te)

        # ── Logistic Regression ──────────────────────────────────────────────
        lr = Pipeline([
            ("sc",  StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000,
                                       class_weight="balanced", random_state=42)),
        ])
        lr.fit(X_tr, y_tr)
        lr_prob = lr.predict_proba(X_te)[:, 1]
        auc_lr  = roc_auc_score(y_te, lr_prob)

        top_decile_lr  = eval_top_decile(df_te, lr_prob)
        top_quartile_lr = eval_top_quartile(df_te, lr_prob)

        # ── HistGradientBoosting ─────────────────────────────────────────────
        gb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_depth=3,
            min_samples_leaf=8, class_weight="balanced", random_state=42,
        )
        gb.fit(X_tr, y_tr)
        gb_prob = gb.predict_proba(X_te)[:, 1]
        auc_gb  = roc_auc_score(y_te, gb_prob)

        top_decile_gb  = eval_top_decile(df_te, gb_prob)
        top_quartile_gb = eval_top_quartile(df_te, gb_prob)

        # ── Feature importance (GB) ──────────────────────────────────────────
        from sklearn.inspection import permutation_importance as _pi
        pi_res = _pi(gb, X_te, y_te, n_repeats=5, random_state=42, scoring="roc_auc")
        fi = dict(zip(avail_feats, pi_res.importances_mean))
        top5 = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]

        print(f"\n  LR  AUC={auc_lr:.4f} | decile n={top_decile_lr['n']} "
              f"pnl={top_decile_lr['pnl']:+.2f} WR={top_decile_lr['wr']:.1%} "
              f"EV={top_decile_lr['ev']:+.3f}")
        print(f"  GB  AUC={auc_gb:.4f} | decile n={top_decile_gb['n']} "
              f"pnl={top_decile_gb['pnl']:+.2f} WR={top_decile_gb['wr']:.1%} "
              f"EV={top_decile_gb['ev']:+.3f}")
        print(f"  Baseline (sin filtro): n={baseline['n']} pnl={baseline['pnl']:+.2f} "
              f"WR={baseline['wr']:.1%} EV={baseline['ev']:+.3f}")
        print(f"  GB top-quartile: n={top_quartile_gb['n']} pnl={top_quartile_gb['pnl']:+.2f} "
              f"EV={top_quartile_gb['ev']:+.3f}")
        print(f"  Top features (GB): {', '.join(f'{k}={v:.3f}' for k,v in top5)}")

        fold_auc_lr.append(auc_lr)
        fold_auc_gb.append(auc_gb)
        fold_decile_ev_gb.append(top_decile_gb["ev"])
        fold_quartile_ev_gb.append(top_quartile_gb["ev"])

        results["folds"].append({
            "fold"                : fold_name,
            "train_period"        : f"{tr_start}→{tr_end}",
            "test_period"         : f"{te_start}→{te_end}",
            "n_train"             : len(df_tr),
            "n_test"              : len(df_te),
            "label1_rate_train"   : round(float(df_tr["label"].mean()), 4),
            "label1_rate_test"    : round(float(df_te["label"].mean()), 4),
            "auc_lr"              : round(float(auc_lr), 4),
            "auc_gb"              : round(float(auc_gb), 4),
            "baseline"            : {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in baseline.items()},
            "top_decile_lr"       : {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in top_decile_lr.items()},
            "top_decile_gb"       : {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in top_decile_gb.items()},
            "top_quartile_gb"     : {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in top_quartile_gb.items()},
            "feature_importance_gb": {k: round(v, 4) for k, v in top5},
        })

    # ── Consolidated Results ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS EXP-003")
    print(f"{'='*70}")
    print(f"LR  AUC por fold:  {[f'{a:.4f}' for a in fold_auc_lr]}")
    print(f"GB  AUC por fold:  {[f'{a:.4f}' for a in fold_auc_gb]}")
    if fold_auc_lr:
        print(f"Mean AUC LR: {np.mean(fold_auc_lr):.4f}  |  GB: {np.mean(fold_auc_gb):.4f}")
    print(f"GB decile  EV/trade: {[f'{e:+.3f}' for e in fold_decile_ev_gb]}")
    print(f"GB quartile EV/trade: {[f'{e:+.3f}' for e in fold_quartile_ev_gb]}")

    n_auc_good    = sum(1 for a in fold_auc_gb if a >= 0.55)
    n_decile_pos  = sum(1 for e in fold_decile_ev_gb if e > 0)
    n_quartile_pos = sum(1 for e in fold_quartile_ev_gb if e > 0)

    print(f"\nFolds AUC_GB >= 0.55:        {n_auc_good}/{len(fold_auc_gb)}")
    print(f"Folds decile EV > 0 (GB):    {n_decile_pos}/{len(fold_decile_ev_gb)}")
    print(f"Folds quartile EV > 0 (GB):  {n_quartile_pos}/{len(fold_quartile_ev_gb)}")

    if n_auc_good >= 3 or n_decile_pos >= 3:
        decision = "PROMOVER → EXP-004 ML pipeline con estas features; G-001/G-002 desbloqueados"
        promoted = True
    elif n_auc_good >= 2 or n_decile_pos >= 2:
        decision = "PARCIAL → Features tienen señal débil; explorar ablación de features y ventanas"
        promoted = False
    else:
        decision = "RECHAZAR → AUC ~0.5 en todos los folds; el modelo no mejora el filtro equil_static"
        promoted = False

    print(f"\nDecisión: {decision}")

    results["global_stats"] = {
        "n_folds_evaluated"   : len(fold_auc_gb),
        "mean_auc_lr"         : round(float(np.mean(fold_auc_lr)), 4) if fold_auc_lr else None,
        "mean_auc_gb"         : round(float(np.mean(fold_auc_gb)), 4) if fold_auc_gb else None,
        "fold_auc_lr"         : [round(a, 4) for a in fold_auc_lr],
        "fold_auc_gb"         : [round(a, 4) for a in fold_auc_gb],
        "fold_decile_ev_gb"   : [round(e, 4) for e in fold_decile_ev_gb],
        "fold_quartile_ev_gb" : [round(e, 4) for e in fold_quartile_ev_gb],
        "n_auc_good"          : n_auc_good,
        "n_decile_pos"        : n_decile_pos,
        "n_quartile_pos"      : n_quartile_pos,
        "promoted"            : promoted,
        "decision"            : decision,
    }

    out_path = OUT_DIR / "exp003_firstpassage.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados guardados: {out_path}")

    return results


if __name__ == "__main__":
    run_exp003()
