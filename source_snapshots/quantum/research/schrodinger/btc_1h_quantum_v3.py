"""
BTC 1h — Quantum Signal v3 — Moving Equilibrium Filter
========================================================
EXP-005: Filtro de tasa de cambio de equilibrio.

Hipótesis: el EWM equilibrio x0 se mueve cuando el mercado está en tendencia.
Si |Δx0/Δt| es grande → el potencial V(x) está inclinado → QHO no aplica.

Nuevos parámetros:
  eq_vel_thr  : umbral de velocidad de x0 en unidades de b_price/hora
  eq_vel_win  : ventana para medir la velocidad de x0 (horas)

Diagnóstico adicional:
  - Separar pnl_equil_static (Δx0/Δt ≈ 0) vs pnl_equil_moving
  - Medir si el filtro captura los años de bull run (2021/2023/2024)
"""
from __future__ import annotations

import json
import math
import os
import random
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
    # v3: new params
    "eq_vel_thr" : 0.20,   # umbral de velocidad de x0 (en unidades de b_price)
    "eq_vel_win" : 24,     # ventana de medición de velocidad (horas)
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
    thr = p.get("tunnel_thr", DEFAULTS["tunnel_thr"])

    x0      = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x = c - x0
    b_price = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-2)
    lz_price = delta_x / b_price

    b_ret    = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
    lz_ret   = r / b_ret
    survival = np.exp(-lz_ret.abs())
    V_qho    = 0.5 * lz_price ** 2

    vol_curr  = r.abs().rolling(24, min_periods=4).mean()
    vol_base  = r.abs().rolling(we, min_periods=24).mean()
    vol_ratio = vol_curr / (vol_base + 1e-10)

    tunnel_event = lz_price.abs() > thr
    in_tunnel    = tunnel_event.rolling(tb, min_periods=1).max().astype(bool)

    W_TREND       = int(p.get("w_trend", DEFAULTS["w_trend"]))
    long_cum_ret  = np.log(c / c.shift(W_TREND)).fillna(0)
    trend_vol_exp = b_ret * np.sqrt(W_TREND)
    quantum_drift = long_cum_ret / (trend_vol_exp + 1e-6)

    # ── v3: Moving Equilibrium Velocity ──────────────────────────────────────
    # Velocidad de x0 en unidades de b_price (normalizada por volatilidad local)
    # Si |eq_velocity| > eq_vel_thr → equilibrio se está moviendo → potencial inclinado
    eq_vel_win = int(p.get("eq_vel_win", DEFAULTS["eq_vel_win"]))
    x0_change  = x0.diff(eq_vel_win)           # cambio absoluto de x0 en eq_vel_win horas
    eq_velocity = x0_change / (b_price + 1e-2) # normalizado por escala Laplace

    # Flag: equilibrio verdadero (x0 estático) vs equilibrio en movimiento
    eq_vel_thr   = float(p.get("eq_vel_thr", DEFAULTS["eq_vel_thr"]))
    equil_static = eq_velocity.abs() < eq_vel_thr   # True = x0 casi estático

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
    return out


def signal_v3(df: pd.DataFrame, p: dict) -> np.ndarray:
    """
    Señal cuántica v3: agrega filtro equil_static.
    No abre posiciones si el equilibrio x0 se está moviendo.
    """
    z_en  = p["z_entry"]
    z_ex  = p["z_exit"]
    z_sl  = p["z_sl"]
    vc    = p.get("vol_cap", DEFAULTS["vol_cap"])
    dt    = p.get("drift_thr", DEFAULTS["drift_thr"])

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    eq_st = df["equil_static"].values   # v3: nuevo filtro
    n     = len(lz)
    sigs  = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        lz_i  = lz[i]
        dr_i  = drift[i] if np.isfinite(drift[i]) else 0.0
        eq_i  = bool(eq_st[i]) if np.isfinite(eq_st[i]) else False
        if not np.isfinite(lz_i):
            sigs[i] = state; continue

        bull = dr_i >  dt
        bear = dr_i < -dt
        eq   = not (bull or bear)

        if state == 0:
            # v3: solo entrar si equil_static = True (x0 no se está moviendo)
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


def signal_v2(df: pd.DataFrame, p: dict) -> np.ndarray:
    """Señal v2 (sin equil_static) para comparación."""
    z_en  = p["z_entry"]
    z_ex  = p["z_exit"]
    z_sl  = p["z_sl"]
    vc    = p.get("vol_cap", DEFAULTS["vol_cap"])
    dt    = p.get("drift_thr", DEFAULTS["drift_thr"])

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    n     = len(lz)
    sigs  = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        lz_i = lz[i]
        dr_i = drift[i] if np.isfinite(drift[i]) else 0.0
        if not np.isfinite(lz_i):
            sigs[i] = state; continue
        bull = dr_i > dt; bear = dr_i < -dt; eq = not (bull or bear)
        if state == 0:
            if not bool(tun[i]) and vr[i] < vc:
                if lz_i < -z_en and (eq or bull): state = 1
                elif lz_i > z_en and (eq or bear): state = -1
        elif state == 1:
            if lz_i < -(z_en + z_sl) or lz_i > -z_ex or bool(tun[i]) or bear: state = 0
        else:
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or bull: state = 0
        sigs[i] = state
    return sigs


def sim(prices: np.ndarray, states: np.ndarray, fee: float = TOTAL_FEE) -> dict:
    pnl = wins = n_trades = 0
    in_pos = 0; entry = 0.0
    for i in range(len(prices)):
        ns = int(states[i]); px = float(prices[i])
        if in_pos == ns: continue
        if in_pos != 0:
            ep = px * (1 - fee) if in_pos == 1 else px * (1 + fee)
            tp = in_pos * (ep - entry) / entry * POSITION_SZ
            pnl += tp; n_trades += 1; wins += int(tp > 0); in_pos = 0
        if ns != 0:
            in_pos = ns
            entry = px * (1 + fee) if ns == 1 else px * (1 - fee)
    if in_pos != 0:
        ep = prices[-1] * (1 - TOTAL_FEE if in_pos == 1 else 1 + TOTAL_FEE)
        tp = in_pos * (ep - entry) / entry * POSITION_SZ
        pnl += tp; n_trades += 1; wins += int(tp > 0)
    return {"pnl": round(pnl, 2), "n": n_trades, "wr": round(wins/n_trades*100, 1) if n_trades > 0 else 0}


# ══════════════════════════════════════════════════════════════════════════════
# Grid search: eq_vel_thr × eq_vel_win
# ══════════════════════════════════════════════════════════════════════════════

EQ_VEL_GRID = {
    "eq_vel_thr": [0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
    "eq_vel_win": [12, 24, 48, 72, 168],
}


def yearly_analysis(df: pd.DataFrame, p: dict) -> list[dict]:
    """Evalúa señal v2 y v3 por año con diagnóstico de equil_static."""
    results = []
    for year in range(2021, 2027):
        mask = df["timestamp"].dt.year == year
        df_y = df[mask].copy()
        if len(df_y) < 100:
            continue

        df_f  = quantum_features(df_y, p)
        st_v2 = signal_v2(df_f, p)
        st_v3 = signal_v3(df_f, p)
        px    = df_y["close"].values

        res_v2 = sim(px, st_v2)
        res_v3 = sim(px, st_v3)
        btc_pct = round((px[-1]/px[0] - 1)*100, 1)

        dr    = df_f["quantum_drift"].values
        dt    = p.get("drift_thr", 1.5)
        eq_st = df_f["equil_static"].values.astype(bool)

        # PnL desglosado por régimen v3
        def sub_pnl(mask_):
            p_ = px[mask_]; s_ = st_v3[mask_]
            return sim(p_, s_)["pnl"] if len(p_) > 2 else 0.0

        bull_m  = dr >  dt
        bear_m  = dr < -dt
        eq_m    = ~(bull_m | bear_m)
        eq_stat = eq_m & eq_st          # equilibrio verdadero (x0 estático + no drift)
        eq_mov  = eq_m & ~eq_st         # "equilibrio" drift pero x0 se mueve

        pct_eq_stat = float(eq_stat.mean() * 100)
        pct_eq_mov  = float(eq_mov.mean() * 100)
        pct_equil   = float(eq_m.mean() * 100)
        pct_eq_stf  = float(eq_st.mean() * 100)

        results.append({
            "year"        : year,
            "btc_pct"     : btc_pct,
            "v2_pnl"      : res_v2["pnl"],
            "v2_n"        : res_v2["n"],
            "v3_pnl"      : res_v3["pnl"],
            "v3_n"        : res_v3["n"],
            "pct_equil"   : round(pct_equil, 1),
            "pct_eq_static": round(pct_eq_stat, 1),
            "pct_eq_moving": round(pct_eq_mov, 1),
            "pct_eq_st_filter": round(pct_eq_stf, 1),
            "pnl_eq_static": round(sub_pnl(eq_stat), 2),
            "pnl_eq_moving": round(sub_pnl(eq_mov), 2),
        })

    return results


def grid_eq_vel(df: pd.DataFrame) -> list[dict]:
    """
    Grid sobre eq_vel_thr y eq_vel_win.
    Evaluación en VAL=2024 (Fold C val), reporte en TEST=2025.
    Objetivo: maximizar WF sum negativo → menor pérdida total en los 4 folds.
    """
    df_val  = df[(df["timestamp"] >= _ts("2024-01-01")) &
                 (df["timestamp"] <= _ts("2024-12-31"))].copy()
    df_test = df[(df["timestamp"] >= _ts("2025-01-01")) &
                 (df["timestamp"] <= _ts("2025-12-31"))].copy()

    rows = []
    from itertools import product as iprod
    combos = list(iprod(EQ_VEL_GRID["eq_vel_thr"], EQ_VEL_GRID["eq_vel_win"]))

    for thr, win in combos:
        p = {**DEFAULTS, "eq_vel_thr": thr, "eq_vel_win": win}
        df_fv = quantum_features(df_val, p)
        sv    = signal_v3(df_fv, p)
        rv    = sim(df_val["close"].values, sv)

        df_ft = quantum_features(df_test, p)
        st    = signal_v3(df_ft, p)
        rt    = sim(df_test["close"].values, st)

        pct_static = float(df_fv["equil_static"].mean() * 100)

        rows.append({
            "eq_vel_thr": thr,
            "eq_vel_win": win,
            "val_pnl": rv["pnl"], "val_n": rv["n"], "val_wr": rv["wr"],
            "test_pnl": rt["pnl"], "test_n": rt["n"], "test_wr": rt["wr"],
            "pct_static_val": round(pct_static, 1),
        })

    rows.sort(key=lambda x: x["val_pnl"], reverse=True)
    return rows


def walk_forward_v3(df: pd.DataFrame, p: dict) -> list[dict]:
    results = []
    for fold_id, vs, ve, ts, te in WF_FOLDS:
        df_val  = df[(df["timestamp"] >= _ts(vs)) & (df["timestamp"] <= _ts(ve))].copy()
        df_test = df[(df["timestamp"] >= _ts(ts)) & (df["timestamp"] <= _ts(te))].copy()
        if len(df_test) < 100:
            continue

        df_f2 = quantum_features(df_test, p)
        st_v2 = signal_v2(df_f2, p)
        st_v3 = signal_v3(df_f2, p)
        res_v2 = sim(df_test["close"].values, st_v2)
        res_v3 = sim(df_test["close"].values, st_v3)
        btc_pct = round((df_test["close"].iloc[-1]/df_test["close"].iloc[0] - 1)*100, 1)

        pct_static = float(df_f2["equil_static"].mean() * 100)

        results.append({
            "fold"      : fold_id,
            "period"    : f"{ts}→{te}",
            "btc_pct"   : btc_pct,
            "v2"        : res_v2,
            "v3"        : res_v3,
            "delta"     : round(res_v3["pnl"] - res_v2["pnl"], 2),
            "pct_static": round(pct_static, 1),
        })
    return results


def print_wf_v3(results: list[dict]):
    hdr = (f"{'Fold':>5}  {'Period':>23}  {'BTC%':>6}  "
           f"{'v2 PnL':>8}  {'v3 PnL':>8}  {'Δ(v3-v2)':>9}  "
           f"{'v3 n':>5}  {'v3 WR':>6}  {'%static':>8}")
    print(hdr)
    print("-"*100)
    for r in results:
        print(f"{r['fold']:>5}  {r['period']:>23}  {r['btc_pct']:>+6.1f}%  "
              f"{r['v2']['pnl']:>+8.2f}  {r['v3']['pnl']:>+8.2f}  "
              f"{r['delta']:>+9.2f}  "
              f"{r['v3']['n']:>5}  {r['v3']['wr']:>5.1f}%  {r['pct_static']:>8.1f}%")
    print("-"*100)
    v2s = sum(r["v2"]["pnl"] for r in results)
    v3s = sum(r["v3"]["pnl"] for r in results)
    v3_pos = sum(1 for r in results if r["v3"]["pnl"] > 0)
    print(f"  v2 sum={v2s:+.2f}  v3 sum={v3s:+.2f}  Δ={v3s-v2s:+.2f}  "
          f"v3 folds_pos={v3_pos}/{len(results)}")


def main():
    print("="*70)
    print("BTC 1h — Quantum Signal v3 — Moving Equilibrium Filter (EXP-005)")
    print("="*70)

    df = load_btc()
    print(f"  Barras: {len(df):,}  |  {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    # ── 1. Análisis por año: efecto del filtro eq_velocity ───────────────────
    print("\n[1/4] Análisis por año (defaults v2 vs v3)...")
    p0 = {**DEFAULTS}
    yearly = yearly_analysis(df, p0)

    print(f"\n  {'Año':>5}  {'BTC%':>7}  {'v2_PnL':>8}  {'v3_PnL':>8}  {'Δ':>7}  "
          f"{'%eq':>5}  {'%eq_static':>10}  {'%eq_moving':>10}  "
          f"{'pnl_eq_stat':>12}  {'pnl_eq_mov':>11}")
    print("  " + "-"*110)
    for y in yearly:
        delta = y["v3_pnl"] - y["v2_pnl"]
        print(f"  {y['year']:>5}  {y['btc_pct']:>+7.1f}%  "
              f"{y['v2_pnl']:>+8.2f}  {y['v3_pnl']:>+8.2f}  {delta:>+7.2f}  "
              f"{y['pct_equil']:>5.1f}%  {y['pct_eq_static']:>10.1f}%  "
              f"{y['pct_eq_moving']:>10.1f}%  "
              f"{y['pnl_eq_static']:>+12.2f}  {y['pnl_eq_moving']:>+11.2f}")

    # ── 2. Grid sobre eq_vel_thr y eq_vel_win (selección en VAL 2024) ────────
    print("\n[2/4] Grid eq_vel_thr × eq_vel_win...")
    grid_rows = grid_eq_vel(df)
    print(f"\n  {'thr':>5}  {'win':>4}  {'VAL_PnL':>9}  {'VAL_n':>6}  "
          f"{'TEST_PnL':>10}  {'TEST_n':>7}  {'%static':>8}")
    print("  " + "-"*65)
    for r in grid_rows:
        print(f"  {r['eq_vel_thr']:>5.2f}  {r['eq_vel_win']:>4}  "
              f"{r['val_pnl']:>+9.2f}  {r['val_n']:>6}  "
              f"{r['test_pnl']:>+10.2f}  {r['test_n']:>7}  "
              f"{r['pct_static_val']:>8.1f}%")

    # ── 3. Walk-forward con defaults v3 ──────────────────────────────────────
    print("\n[3/4] Walk-forward con DEFAULTS v3 (eq_vel_thr=0.20, eq_vel_win=24)...")
    wf_def = walk_forward_v3(df, p0)
    print_wf_v3(wf_def)

    # ── 4. Walk-forward con mejor eq_vel config ───────────────────────────────
    # Seleccionamos el mejor config por VAL PnL + mínimo n (queremos trades reales)
    valid_grid = [r for r in grid_rows if r["val_n"] >= 20]
    if valid_grid:
        best_ev = valid_grid[0]
        p_best = {**DEFAULTS, "eq_vel_thr": best_ev["eq_vel_thr"],
                  "eq_vel_win": best_ev["eq_vel_win"]}
        print(f"\n[4/4] Walk-forward con MEJOR eq_vel "
              f"(thr={p_best['eq_vel_thr']}, win={p_best['eq_vel_win']})...")
        wf_best = walk_forward_v3(df, p_best)
        print_wf_v3(wf_best)
    else:
        wf_best = wf_def

    # ── Diagnóstico de equil_static por año ──────────────────────────────────
    print("\n  Porcentaje de barras en 'equilibrio estático' (v3 filter activo) por año:")
    for year in range(2021, 2027):
        mask = df["timestamp"].dt.year == year
        df_y = df[mask].copy()
        if len(df_y) < 100: continue
        df_f = quantum_features(df_y, p0)
        pct  = float(df_f["equil_static"].mean() * 100)
        btc_pct = (df_y["close"].iloc[-1]/df_y["close"].iloc[0] - 1)*100
        print(f"  {year}: BTC={btc_pct:>+7.1f}%  equil_static={pct:>5.1f}%")

    # ── Guardar ───────────────────────────────────────────────────────────────
    def _ser(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        return obj

    out = {
        "yearly": yearly,
        "grid_eq_vel": grid_rows,
        "wf_defaults": wf_def,
        "wf_best": wf_best,
    }
    op = OUT_DIR / "exp005_moving_equil_filter.json"
    with open(op, "w") as f:
        json.dump(out, f, indent=2, default=_ser)
    print(f"\n  [Guardado: {op}]")

    # ── Veredicto ──────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("VEREDICTO EXP-005")
    print("="*70)
    v2_sum_def = sum(r["v2"]["pnl"] for r in wf_def)
    v3_sum_def = sum(r["v3"]["pnl"] for r in wf_def)
    v3_pos     = sum(1 for r in wf_def if r["v3"]["pnl"] > 0)

    print(f"  v2 sum (sin filtro) : {v2_sum_def:+.2f}")
    print(f"  v3 sum (con filtro) : {v3_sum_def:+.2f}  folds_pos={v3_pos}/{len(wf_def)}")
    print(f"  Mejora por filtro   : {v3_sum_def - v2_sum_def:+.2f}")

    if v3_sum_def > v2_sum_def and v3_pos >= 2:
        print("\n  → CONFIRMAR: el filtro de equilibrio estático mejora la señal")
    elif v3_sum_def > v2_sum_def:
        print("\n  → PROMISORIO: mejora sum pero no folds; ajustar umbral")
    else:
        print("\n  → RECHAZAR filtro actual; explorar eq_vel alternativo")

    print(f"\n  Laplace advantage (v3 vs BB no implementado aquí)")
    print(f"  Próximo paso: EXP-003 first-passage sobre períodos equil_static=True")


if __name__ == "__main__":
    main()
