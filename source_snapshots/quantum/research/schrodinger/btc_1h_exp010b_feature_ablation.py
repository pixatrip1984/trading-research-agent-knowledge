"""
EXP-010b — Feature Ablation: test cada nueva feature en aislamiento
====================================================================
EXP-010 añadió 6 features a la vez → total WF -7.98 (regresión pequeña)
con Fold D AUC 0.78→0.94 pero Fold C -33.

EXP-010b: testear cada feature individualmente para identificar cuáles
ayudan vs cuáles dañan el WF total.

Para cada config: v5b_features + {una nueva feature}
  → AUC y WF por fold
  → Δ vs v5b baseline

Luego: combinación "best subset" con las features que mejoran ≥ 2/4 folds.

Decisión: si alguna combinación supera v5b (+492.29) con ≥3/4 folds mejorados
→ promover como v6. Si ninguna ayuda → EXP-011 (directional classifiers).
"""
from __future__ import annotations

import json
import os
from itertools import combinations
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

FEATURES_V5B = [
    "lz_price", "eq_velocity", "quantum_drift", "vol_ratio", "V_qho", "b_price",
    "k_t_rel", "qdrift_48", "qdrift_168", "qdrift_336",
    "mom_24", "mom_168", "lz_min_24", "lz_min_168", "direction",
]

FEATURES_NEW = [
    "lz_min_720", "lz_max_720", "drawdown_720",
    "vol_trend_24", "lz_mean_168", "equil_accel",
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

    # Nuevas features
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
    out["lz_min_720"]   = lz_min_720
    out["lz_max_720"]   = lz_max_720
    out["drawdown_720"] = drawdown_720
    out["vol_trend_24"] = vol_trend_24
    out["lz_mean_168"]  = lz_mean_168
    out["equil_accel"]  = equil_accel
    return out


def extract_all_entries(df: pd.DataFrame, feat_no_dir: list,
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
                for col in feat_no_dir:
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
                for col in feat_no_dir:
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


def run_wf(df_entries: pd.DataFrame, feat_cols: list) -> dict:
    """Walk-forward con GB usando feat_cols. Devuelve {fold→pnl, total, auc_list, pnl_list}."""
    fold_pnl, fold_auc = [], []

    for fold_name, tr_start, tr_end, te_start, te_end in WF_FOLDS:
        ts_col = df_entries["timestamp"]
        df_tr  = df_entries[(ts_col >= _ts(tr_start)) & (ts_col <= _ts(tr_end))].copy()
        df_te  = df_entries[(ts_col >= _ts(te_start)) & (ts_col <= _ts(te_end))].copy()

        if len(df_tr) < 20 or len(df_te) < 3:
            fold_pnl.append(0.0); fold_auc.append(0.5); continue

        avail = [f for f in feat_cols if f in df_tr.columns]
        X_tr = df_tr[avail].values.astype(float)
        y_tr = df_tr["label"].values
        gb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_depth=3,
            min_samples_leaf=8, class_weight="balanced", random_state=42)
        gb.fit(X_tr, y_tr)

        X_te = df_te[avail].values.astype(float)
        y_te = df_te["label"].values
        prob = gb.predict_proba(X_te)[:, 1]

        auc = roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else 0.5
        pnl = apply_prob_sizing(df_te["pnl"].values, prob)
        fold_pnl.append(pnl); fold_auc.append(auc)

    return {
        "fold_pnl" : fold_pnl,
        "fold_auc" : fold_auc,
        "total"    : sum(fold_pnl),
        "mean_auc" : float(np.mean(fold_auc)),
    }


def run_exp010b() -> dict:
    print("=" * 70)
    print("EXP-010b — Feature Ablation: test individual de cada nueva feature")
    print("=" * 70)

    print("\n[1/2] Cargando features y entries...")
    df_raw = load_btc()
    df = compute_features(df_raw)
    all_feat_no_dir = list(dict.fromkeys(
        [f for f in FEATURES_V5B if f != "direction"] + FEATURES_NEW
    ))
    df_entries = extract_all_entries(df, all_feat_no_dir)
    print(f"  {len(df_entries)} entries | WR={df_entries['label'].mean():.1%}")

    print("\n[2/2] Ablación...")

    # ─── Baseline v5b ──────────────────────────────────────────────────────
    base = run_wf(df_entries, FEATURES_V5B)
    print(f"\n{'─'*65}")
    print(f"{'CONFIG':<22} {'A':>7} {'B':>7} {'C':>7} {'D':>7} {'TOTAL':>8} {'ΔTOTAL':>8} {'DAUC':>6}")
    print(f"{'─'*65}")
    fp = base["fold_pnl"]
    print(f"{'baseline (v5b)':<22} {fp[0]:>+7.1f} {fp[1]:>+7.1f} {fp[2]:>+7.1f} {fp[3]:>+7.1f}"
          f" {base['total']:>+8.2f} {'(base)':>8} {base['mean_auc']:>+6.4f}")

    results = {
        "baseline": {"total": round(base["total"], 2), "mean_auc": round(base["mean_auc"], 4),
                     "fold_pnl": [round(p, 2) for p in base["fold_pnl"]],
                     "fold_auc": [round(a, 4) for a in base["fold_auc"]]},
        "ablations": [],
        "combos": [],
    }

    # ─── Ablación individual ────────────────────────────────────────────────
    positives = []  # features que mejoran total WF
    for new_f in FEATURES_NEW:
        feat_set = FEATURES_V5B[:-1] + [new_f, "direction"]
        r = run_wf(df_entries, feat_set)
        fp = r["fold_pnl"]
        delta = r["total"] - base["total"]
        d_auc = r["mean_auc"] - base["mean_auc"]
        n_imp  = sum(1 for p1, p0 in zip(r["fold_pnl"], base["fold_pnl"]) if p1 > p0)
        marker = "✅" if delta > 0 else "❌"
        print(f"{new_f:<22} {fp[0]:>+7.1f} {fp[1]:>+7.1f} {fp[2]:>+7.1f} {fp[3]:>+7.1f}"
              f" {r['total']:>+8.2f} {delta:>+8.2f} {d_auc:>+6.4f}  {marker}")
        if delta > 0:
            positives.append(new_f)
        results["ablations"].append({
            "feature"   : new_f,
            "total"     : round(r["total"], 2),
            "delta"     : round(delta, 2),
            "mean_auc"  : round(r["mean_auc"], 4),
            "delta_auc" : round(d_auc, 4),
            "fold_pnl"  : [round(p, 2) for p in r["fold_pnl"]],
            "fold_auc"  : [round(a, 4) for a in r["fold_auc"]],
            "n_folds_improved": n_imp,
        })

    print(f"{'─'*65}")
    print(f"Features que mejoran total WF: {positives if positives else 'ninguna'}")

    # ─── Combinaciones de los positivos ────────────────────────────────────
    if len(positives) >= 2:
        print(f"\nProbando combinaciones de features positivas ({len(positives)} features)...")
        combo_results = []
        # Probar todos los subconjuntos no vacíos de positives
        for r_size in range(2, len(positives) + 1):
            for combo in combinations(positives, r_size):
                feat_set = FEATURES_V5B[:-1] + list(combo) + ["direction"]
                r = run_wf(df_entries, feat_set)
                fp = r["fold_pnl"]
                delta = r["total"] - base["total"]
                d_auc = r["mean_auc"] - base["mean_auc"]
                combo_results.append((combo, r, delta, d_auc))
        combo_results.sort(key=lambda x: -x[2])
        print(f"\n{'COMBO':<38} {'TOTAL':>8} {'ΔTOTAL':>8} {'DAUC':>6}")
        for combo, r, delta, d_auc in combo_results[:10]:
            marker = "✅" if delta > 0 else "❌"
            combo_str = "+".join(combo)
            print(f"{combo_str:<38} {r['total']:>+8.2f} {delta:>+8.2f} {d_auc:>+6.4f}  {marker}")
            results["combos"].append({
                "features"  : list(combo),
                "total"     : round(r["total"], 2),
                "delta"     : round(delta, 2),
                "mean_auc"  : round(r["mean_auc"], 4),
                "fold_pnl"  : [round(p, 2) for p in r["fold_pnl"]],
            })
    elif len(positives) == 1:
        f = positives[0]
        feat_set = FEATURES_V5B[:-1] + [f, "direction"]
        r = run_wf(df_entries, feat_set)
        delta = r["total"] - base["total"]
        n_imp  = sum(1 for p1, p0 in zip(r["fold_pnl"], base["fold_pnl"]) if p1 > p0)
        print(f"\nMejor config = v5b + {f}: total={r['total']:+.2f} Δ={delta:+.2f} n_imp={n_imp}/4")

    # ─── Decisión ──────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    best_single = max(results["ablations"], key=lambda x: x["total"]) if results["ablations"] else None
    best_combo  = max(results["combos"],    key=lambda x: x["total"]) if results["combos"]    else None

    candidates = []
    if best_single and best_single["total"] > base["total"]:
        candidates.append(("single", best_single["feature"], best_single))
    if best_combo and best_combo["total"] > base["total"]:
        candidates.append(("combo",  "+".join(best_combo["features"]), best_combo))

    if candidates:
        _, feat_str, best = max(candidates, key=lambda x: x[2]["total"])
        delta = best["total"] - base["total"]
        n_imp = sum(1 for p1, p0 in zip(best["fold_pnl"], base["fold_pnl"]) if p1 > p0)
        if delta > 5 and n_imp >= 3:
            decision = (f"CONFIRMADO ✅ — {feat_str} mejora WF total en +{delta:.2f} "
                        f"({n_imp}/4 folds). Promover a v6.")
        elif delta > 0:
            decision = (f"MARGINAL — {feat_str} mejora en +{delta:.2f} "
                        f"pero solo {n_imp}/4 folds. No suficiente para v6.")
        else:
            decision = "FALLIDO ❌ — ninguna feature o combinación mejora v5b de forma robusta."
    else:
        decision = ("FALLIDO ❌ — ninguna feature individual mejora el WF total. "
                    "El feature set v5b está saturado con la información disponible. "
                    "Siguiente paso: EXP-011 directional classifiers (GB_LONG + GB_SHORT separados).")

    print(f"Decisión: {decision}")
    results["decision"] = decision

    out_path = OUT_DIR / "exp010b_feature_ablation.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados: {out_path}")
    return results


if __name__ == "__main__":
    run_exp010b()
