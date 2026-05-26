"""
BTC 1h — Quantum Signal v4 — SHORT Momentum Filter
====================================================
EXP-005b: Filtro de momentum de corto plazo para entradas SHORT.

Hipótesis: El QHO mean reversion desde lz > z_entry es válido en equilibrio SOLO
si el momentum reciente (48h) no es alcista. Si qdrift_48 > thr → la sobrecompra
es dentro de un upswing y el precio puede seguir subiendo → no operar SHORT.

Cambio v3→v4:
  - LONG: sin cambios (equil_static=True, lz < -z_entry, eq or bull)
  - SHORT: requiere equil_static=True, lz > z_entry, (eq or bear), Y qdrift_48 <= short_mom_thr

Nuevo parámetro: short_mom_thr (default=0.5, unidades de qdrift_48 normalizado)

Resultado esperado:
  - 2023 (BTC +156%): mejora de -121 a positivo (SHORTs eran bull-trend entries)
  - 2024/2025: pequeña regresión (algunos SHORTs válidos rechazados)
  - Total WF: mejora sobre v3 (+386 → ~+440)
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
    # v4: new parameter
    "short_mom_thr": 0.5,   # block SHORTs when qdrift_48 > this threshold
    "w_mom"        : 48,    # window for short-term momentum filter (hours)
}

WF_FOLDS = [
    ("A", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("B", "2023-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("C", "2024-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("D", "2025-01-01", "2025-12-31", "2026-01-01", "2026-04-25"),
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


def quantum_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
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
    survival = np.exp(-lz_ret.abs())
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

    eq_vel_win   = int(p.get("eq_vel_win", DEFAULTS["eq_vel_win"]))
    eq_velocity  = x0.diff(eq_vel_win) / (b_price + 1e-2)
    eq_vel_thr   = float(p.get("eq_vel_thr", DEFAULTS["eq_vel_thr"]))
    equil_static = eq_velocity.abs() < eq_vel_thr

    # v4: short-term momentum for SHORT filter
    w_mom      = int(p.get("w_mom", DEFAULTS["w_mom"]))
    mom_ret    = np.log(c / c.shift(w_mom)).fillna(0)
    mom_vol    = b_ret * np.sqrt(w_mom)
    qdrift_mom = mom_ret / (mom_vol + 1e-6)   # normalized 48h drift

    out = df.copy()
    out["x0"]           = x0
    out["b_price"]      = b_price
    out["lz_price"]     = lz_price
    out["b_ret"]        = b_ret
    out["lz_ret"]       = lz_ret
    out["survival"]     = survival
    out["V_qho"]        = V_qho
    out["vol_ratio"]    = vol_ratio
    out["in_tunnel"]    = in_tunnel
    out["quantum_drift"]= quantum_drift
    out["eq_velocity"]  = eq_velocity
    out["equil_static"] = equil_static
    out["qdrift_mom"]   = qdrift_mom
    return out


def signal_v4(df: pd.DataFrame, p: dict) -> np.ndarray:
    """
    Señal v4: equil_static filter (v3) + SHORT momentum filter.
    SHORTs bloqueados cuando qdrift_mom > short_mom_thr.
    """
    z_en  = p["z_entry"]
    z_ex  = p["z_exit"]
    z_sl  = p["z_sl"]
    vc    = p.get("vol_cap",       DEFAULTS["vol_cap"])
    dt    = p.get("drift_thr",     DEFAULTS["drift_thr"])
    smt   = p.get("short_mom_thr", DEFAULTS["short_mom_thr"])

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    eq_st = df["equil_static"].values
    qmom  = df["qdrift_mom"].values
    n     = len(lz)
    sigs  = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        lz_i = lz[i]
        if not np.isfinite(lz_i):
            sigs[i] = state; continue
        dr_i  = drift[i] if np.isfinite(drift[i]) else 0.0
        eq_i  = bool(eq_st[i]) if np.isfinite(eq_st[i]) else False
        qm_i  = qmom[i] if np.isfinite(qmom[i]) else 0.0
        bull  = dr_i >  dt
        bear  = dr_i < -dt
        eq    = not (bull or bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc and eq_i:
                if lz_i < -z_en and (eq or bull):
                    state = 1                      # LONG: unchanged from v3
                elif lz_i > z_en and (eq or bear) and (qm_i <= smt):
                    state = -1                     # SHORT: blocked if mom too bullish
        elif state == 1:
            if lz_i < -(z_en + z_sl) or lz_i > -z_ex or bool(tun[i]) or bear:
                state = 0
        else:
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or bull:
                state = 0
        sigs[i] = state

    return sigs


def signal_v3(df: pd.DataFrame, p: dict) -> np.ndarray:
    """v3 signal (no SHORT momentum filter) — para comparación."""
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
        if not np.isfinite(lz_i):
            sigs[i] = state; continue
        dr_i = drift[i] if np.isfinite(drift[i]) else 0.0
        eq_i = bool(eq_st[i]) if np.isfinite(eq_st[i]) else False
        bull = dr_i > dt; bear = dr_i < -dt; eq = not (bull or bear)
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


def sim_flat_aware(df: pd.DataFrame, sigs: np.ndarray,
                   position_sz: float = POSITION_SZ) -> dict:
    """Simulate PnL from signal array. Returns dict with trades, pnl, etc."""
    close  = df["close"].values
    ts     = df["timestamp"].values
    n      = len(close)
    pnl    = 0.0
    trades = []
    prev   = 0; entry_px = None; entry_ts = None; entry_type = None

    for i in range(n):
        sig = int(sigs[i])
        if prev == 0 and sig == 1:
            entry_px = close[i]; entry_ts = ts[i]; entry_type = 'L'
        elif prev == 0 and sig == -1:
            entry_px = close[i]; entry_ts = ts[i]; entry_type = 'S'
        elif prev == 1 and sig != 1:
            gross = position_sz * (close[i] - entry_px) / entry_px
            net   = gross - 2 * TOTAL_FEE * position_sz
            pnl  += net
            trades.append({"entry_ts": entry_ts, "exit_ts": ts[i],
                           "type": "L", "pnl": net, "win": int(net > 0)})
            entry_px = None; entry_type = None
        elif prev == -1 and sig != -1:
            gross = position_sz * (entry_px - close[i]) / entry_px
            net   = gross - 2 * TOTAL_FEE * position_sz
            pnl  += net
            trades.append({"entry_ts": entry_ts, "exit_ts": ts[i],
                           "type": "S", "pnl": net, "win": int(net > 0)})
            entry_px = None; entry_type = None
        prev = sig

    tdf = pd.DataFrame(trades)
    n_t = len(tdf)
    wr  = float(tdf["win"].mean()) if n_t else 0.0
    return {"pnl": pnl, "n": n_t, "wr": wr, "trades": tdf}


def sim_buyhold(df: pd.DataFrame, position_sz: float = POSITION_SZ) -> float:
    c = df["close"].values
    if len(c) < 2: return 0.0
    return position_sz * (c[-1] - c[0]) / c[0]


def grid_short_mom(df_all: pd.DataFrame, val_start: str, val_end: str,
                   p_base: dict) -> dict:
    """Grid search on short_mom_thr using VAL period."""
    val_mask = (df_all["timestamp"] >= _ts(val_start)) & \
               (df_all["timestamp"] <= _ts(val_end))
    df_val   = df_all[val_mask].reset_index(drop=True)

    thresholds = [0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 999.0]  # 999=v3 (no filter)
    best_pnl = -1e9; best_thr = DEFAULTS["short_mom_thr"]

    for thr in thresholds:
        p = dict(p_base); p["short_mom_thr"] = thr
        sigs = signal_v4(df_val, p)
        res  = sim_flat_aware(df_val, sigs)
        if res["pnl"] > best_pnl:
            best_pnl = res["pnl"]; best_thr = thr

    return {"short_mom_thr": best_thr, "val_pnl": best_pnl}


def run_exp005b():
    print("=" * 70)
    print("EXP-005b: SHORT Momentum Filter (v4)")
    print("=" * 70)

    print("\n[1/3] Cargando y computando features...")
    df_raw = load_btc()
    df     = quantum_features(df_raw, DEFAULTS)
    print(f"  {len(df):,} barras | {df['timestamp'].min()} → {df['timestamp'].max()}")

    print("\n[2/3] Walk-forward (per-fold grid de short_mom_thr en VAL)...")
    results = {"folds": [], "config_base": DEFAULTS}

    fold_v3_pnl, fold_v4_pnl = [], []

    for fold_name, val_start, val_end, test_start, test_end in WF_FOLDS:
        print(f"\n{'─'*60}")
        print(f"Fold {fold_name}: val={val_start}→{val_end}, test={test_start}→{test_end}")

        # Per-fold grid on VAL
        best = grid_short_mom(df, val_start, val_end, DEFAULTS)
        best_thr = best["short_mom_thr"]
        print(f"  Best short_mom_thr (VAL): {best_thr}")

        # Test evaluation
        test_mask = (df["timestamp"] >= _ts(test_start)) & \
                    (df["timestamp"] <= _ts(test_end))
        df_te = df[test_mask].reset_index(drop=True)

        p_v3 = dict(DEFAULTS)
        p_v4 = dict(DEFAULTS); p_v4["short_mom_thr"] = best_thr

        sigs_v3 = signal_v3(df_te, p_v3)
        sigs_v4 = signal_v4(df_te, p_v4)

        res_v3 = sim_flat_aware(df_te, sigs_v3)
        res_v4 = sim_flat_aware(df_te, sigs_v4)
        bh     = sim_buyhold(df_te)

        # Also eval with defaults (no per-fold selection)
        p_v4d = dict(DEFAULTS)
        sigs_v4d = signal_v4(df_te, p_v4d)
        res_v4d  = sim_flat_aware(df_te, sigs_v4d)

        # SHORT breakdown
        def short_stats(res):
            tdf = res["trades"]
            if tdf.empty: return (0, 0.0)
            s = tdf[tdf["type"]=="S"]
            return (len(s), float(s["pnl"].sum()))

        ns3, ps3 = short_stats(res_v3)
        ns4, ps4 = short_stats(res_v4)

        print(f"  v3: n={res_v3['n']} pnl={res_v3['pnl']:+.2f} WR={res_v3['wr']:.1%} "
              f"| SHORTs: n={ns3} pnl={ps3:+.1f}")
        print(f"  v4 (thr={best_thr}): n={res_v4['n']} pnl={res_v4['pnl']:+.2f} "
              f"WR={res_v4['wr']:.1%} | SHORTs: n={ns4} pnl={ps4:+.1f}")
        print(f"  v4 (default thr=0.5): n={res_v4d['n']} pnl={res_v4d['pnl']:+.2f}")
        print(f"  B&H: {bh:+.2f}")

        fold_v3_pnl.append(res_v3["pnl"])
        fold_v4_pnl.append(res_v4["pnl"])

        results["folds"].append({
            "fold"           : fold_name,
            "val_period"     : f"{val_start}→{val_end}",
            "test_period"    : f"{test_start}→{test_end}",
            "best_short_mom_thr": best_thr,
            "val_pnl"        : round(best["val_pnl"], 2),
            "v3_pnl"         : round(res_v3["pnl"], 2),
            "v3_n"           : res_v3["n"],
            "v3_wr"          : round(res_v3["wr"], 4),
            "v4_pnl"         : round(res_v4["pnl"], 2),
            "v4_n"           : res_v4["n"],
            "v4_wr"          : round(res_v4["wr"], 4),
            "v4_default_pnl" : round(res_v4d["pnl"], 2),
            "bh_pnl"         : round(bh, 2),
            "v3_shorts_n"    : ns3,
            "v3_shorts_pnl"  : round(ps3, 2),
            "v4_shorts_n"    : ns4,
            "v4_shorts_pnl"  : round(ps4, 2),
        })

    print(f"\n{'='*70}")
    print("RESULTADOS CONSOLIDADOS EXP-005b (v3 vs v4, per-fold thr)")
    print(f"{'='*70}")
    print(f"v3 por fold:  {[f'{p:+.2f}' for p in fold_v3_pnl]}")
    print(f"v4 por fold:  {[f'{p:+.2f}' for p in fold_v4_pnl]}")
    print(f"v3 total: {sum(fold_v3_pnl):+.2f}  ({sum(1 for p in fold_v3_pnl if p>0)}/4 folds positivos)")
    print(f"v4 total: {sum(fold_v4_pnl):+.2f}  ({sum(1 for p in fold_v4_pnl if p>0)}/4 folds positivos)")
    print(f"Δ(v4-v3):    {sum(fold_v4_pnl)-sum(fold_v3_pnl):+.2f}")

    # Also eval v4 with fixed default short_mom_thr=0.5 (no per-fold selection)
    print("\n[3/3] Evaluación global con default short_mom_thr=0.5...")
    fold_v4d_pnl = []
    for fold_name, val_start, val_end, test_start, test_end in WF_FOLDS:
        test_mask = (df["timestamp"] >= _ts(test_start)) & \
                    (df["timestamp"] <= _ts(test_end))
        df_te = df[test_mask].reset_index(drop=True)
        p_v4d = dict(DEFAULTS)  # short_mom_thr=0.5 is already default
        sigs  = signal_v4(df_te, p_v4d)
        res   = sim_flat_aware(df_te, sigs)
        fold_v4d_pnl.append(res["pnl"])

    print(f"v4 (default thr=0.5) por fold: {[f'{p:+.2f}' for p in fold_v4d_pnl]}")
    print(f"v4 (default) total:  {sum(fold_v4d_pnl):+.2f}  "
          f"({sum(1 for p in fold_v4d_pnl if p>0)}/4 folds positivos)")

    n_v3_pos  = sum(1 for p in fold_v3_pnl if p > 0)
    n_v4_pos  = sum(1 for p in fold_v4_pnl if p > 0)
    n_v4d_pos = sum(1 for p in fold_v4d_pnl if p > 0)

    if sum(fold_v4_pnl) > sum(fold_v3_pnl) and n_v4_pos > n_v3_pos:
        decision = "CONFIRMADO — v4 (SHORT mom filter) supera v3 en total Y en folds positivos"
    elif sum(fold_v4_pnl) > sum(fold_v3_pnl):
        decision = "PARCIAL — v4 mejora total WF pero no aumenta folds positivos"
    else:
        decision = "RECHAZAR — v4 no mejora sobre v3"

    print(f"\nDecisión: {decision}")

    results["global_stats"] = {
        "v3_total"        : round(sum(fold_v3_pnl), 2),
        "v3_folds_pos"    : n_v3_pos,
        "v4_pf_total"     : round(sum(fold_v4_pnl), 2),
        "v4_pf_folds_pos" : n_v4_pos,
        "v4_default_total": round(sum(fold_v4d_pnl), 2),
        "v4_default_folds_pos": n_v4d_pos,
        "improvement_pf"  : round(sum(fold_v4_pnl) - sum(fold_v3_pnl), 2),
        "decision"        : decision,
    }

    out_path = OUT_DIR / "exp005b_short_mom_filter.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResultados guardados: {out_path}")

    return results


if __name__ == "__main__":
    run_exp005b()
