"""
BTC 1h — Quantum Signal v2 — Walk-forward correcto
====================================================
EXP-002b: Walk-forward con selección independiente per-fold.

Correcciones vs v1:
1. DATA LEAKAGE: cada fold selecciona su mejor config en su propio VAL period
2. TUNNEL%: reducir `tunnel_bars` a 6 o aumentar threshold a |lz|>2.5
3. k_t/alpha_t: normalizar como ratio (k_t / k_t_baseline)
4. Análisis de régimen: entender por qué 2023/2024 bull run falla

Folds walk-forward (sin contaminación):
  Fold A: train=2021, val=2022, test=2023       → selección en 2022
  Fold B: train=2021-2022, val=2023, test=2024  → selección en 2023
  Fold C: train=2021-2023, val=2024, test=2025  → selección en 2024
  Fold D: train=2021-2024, val=2025, test=2026  → selección en 2025
"""
from __future__ import annotations

import json
import math
import os
import random
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# ── Rutas ─────────────────────────────────────────────────────────────────────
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

# Walk-forward folds con VAL period separado
# (fold_id, val_start, val_end, test_start, test_end)
WF_FOLDS = [
    ("A", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("B", "2023-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("C", "2024-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("D", "2025-01-01", "2025-12-31", "2026-01-01", "2026-04-25"),
]

# Grid compacto — explorar espacio relevante
GRID = {
    "w_equil"    : [72, 168, 336, 720],
    "w_laplace"  : [48, 168, 336],
    "z_entry"    : [1.2, 1.6, 2.0],
    "z_exit"     : [0.0, 0.3],
    "z_sl"       : [1.0, 2.0],
    "drift_thr"  : [1.0, 1.5, 2.0],
    "w_trend"    : [720, 2160, 4320],
}

DEFAULTS = {
    "w_equil"    : 168,
    "w_laplace"  : 48,
    "z_entry"    : 1.6,
    "z_exit"     : 0.3,
    "z_sl"       : 1.5,
    "vol_cap"    : 2.5,
    "tunnel_bars": 6,      # v2: reducido de 24 → 6 para no bloquear demasiado
    "tunnel_thr" : 2.5,    # v2: nuevo parámetro, threshold de tunnel (antes hardcodeado=2.0)
    "drift_thr"  : 1.5,
    "w_trend"    : 720,
}


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def load_btc() -> pd.DataFrame:
    df = pd.read_csv(DATA_BTC, parse_dates=["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Features cuánticas v2
# ══════════════════════════════════════════════════════════════════════════════

def quantum_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    c   = df["close"].copy()
    r   = df["log_ret"].copy()
    we  = p["w_equil"]
    wl  = p["w_laplace"]
    tb  = p.get("tunnel_bars", DEFAULTS["tunnel_bars"])
    thr = p.get("tunnel_thr", DEFAULTS["tunnel_thr"])   # v2: parametrizado

    x0      = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x = c - x0
    b_price = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-2)
    lz_price = delta_x / b_price

    b_ret    = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
    lz_ret   = r / b_ret
    survival = np.exp(-lz_ret.abs())

    V_qho     = 0.5 * lz_price ** 2
    n_quantum = (V_qho - 0.5).clip(lower=0).round().fillna(0).astype(int)

    vol_curr  = r.abs().rolling(24, min_periods=4).mean()
    vol_base  = r.abs().rolling(we, min_periods=24).mean()
    vol_ratio = vol_curr / (vol_base + 1e-10)

    # v2: tunnel threshold parametrizado
    tunnel_event = lz_price.abs() > thr
    in_tunnel    = tunnel_event.rolling(tb, min_periods=1).max().astype(bool)

    W_TREND       = int(p.get("w_trend", DEFAULTS["w_trend"]))
    long_cum_ret  = np.log(c / c.shift(W_TREND)).fillna(0)
    trend_vol_exp = b_ret * np.sqrt(W_TREND)
    quantum_drift = long_cum_ret / (trend_vol_exp + 1e-6)

    # Operator-derived features (v2: normalizados)
    # k_t relativa: ratio vs ventana de largo plazo (interpretable)
    k_raw    = 1.0 / (2.0 * b_price)
    k_base   = k_raw.rolling(W_TREND, min_periods=W_TREND // 4).mean()
    k_t_rel  = k_raw / (k_base + 1e-10)   # k_t normalizado ≈ 1 en promedio

    D_t       = r.rolling(wl, min_periods=wl//4).var().clip(lower=1e-10)
    alpha_t   = 2.0 * D_t * k_raw         # fuerza restauradora efectiva (real scale)
    # Temperatura analógica: T ∝ b_price² (escala de fluctuación)
    T_t_rel   = (b_price / b_price.rolling(W_TREND, min_periods=W_TREND//4).mean()).clip(lower=0.1, upper=10)

    out = df.copy()
    out["x0"]           = x0
    out["b_price"]      = b_price
    out["lz_price"]     = lz_price
    out["b_ret"]        = b_ret
    out["lz_ret"]       = lz_ret
    out["survival"]     = survival
    out["V_qho"]        = V_qho
    out["n_quantum"]    = n_quantum
    out["vol_ratio"]    = vol_ratio
    out["in_tunnel"]    = in_tunnel
    out["quantum_drift"]= quantum_drift
    out["k_t_rel"]      = k_t_rel
    out["T_t_rel"]      = T_t_rel
    out["alpha_t"]      = alpha_t
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Autómata de señal
# ══════════════════════════════════════════════════════════════════════════════

def signal(df: pd.DataFrame, p: dict) -> np.ndarray:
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

        bull = dr_i >  dt
        bear = dr_i < -dt
        eq   = not (bull or bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc:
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


def signal_bb(df: pd.DataFrame, p: dict) -> np.ndarray:
    """Bollinger Bands (Gaussian) con mismos filtros de drift y vol que la señal cuántica."""
    z_en  = p["z_entry"]
    z_ex  = p["z_exit"]
    z_sl  = p["z_sl"]
    we    = p["w_equil"]
    vc    = p.get("vol_cap", DEFAULTS["vol_cap"])
    dt    = p.get("drift_thr", DEFAULTS["drift_thr"])

    c       = df["close"].values
    x0      = pd.Series(c).ewm(span=we, min_periods=we//4).mean().values
    sig_std = pd.Series(c).rolling(we, min_periods=we//4).std().values
    gz      = np.where(sig_std > 1e-6, (c - x0) / sig_std, 0.0)

    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    n     = len(gz)
    sigs  = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        lz_i = gz[i]
        dr_i = drift[i] if np.isfinite(drift[i]) else 0.0
        if not np.isfinite(lz_i):
            sigs[i] = state; continue

        bull = dr_i >  dt
        bear = dr_i < -dt
        eq   = not (bull or bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc:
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


# ══════════════════════════════════════════════════════════════════════════════
# Simuladores
# ══════════════════════════════════════════════════════════════════════════════

def sim(prices: np.ndarray, states: np.ndarray, fee: float = TOTAL_FEE) -> dict:
    pnl = wins = n_trades = 0
    in_pos = 0; entry = 0.0

    for i in range(len(prices)):
        ns = int(states[i]); px = float(prices[i])
        if in_pos == ns:
            continue
        if in_pos != 0:
            ep    = px * (1 - fee) if in_pos == 1 else px * (1 + fee)
            tp    = in_pos * (ep - entry) / entry * POSITION_SZ
            pnl  += tp; n_trades += 1; wins += int(tp > 0)
            in_pos = 0
        if ns != 0:
            in_pos = ns
            entry  = px * (1 + fee) if ns == 1 else px * (1 - fee)

    if in_pos != 0:
        ep    = prices[-1] * (1 - TOTAL_FEE if in_pos == 1 else 1 + TOTAL_FEE)
        tp    = in_pos * (ep - entry) / entry * POSITION_SZ
        pnl  += tp; n_trades += 1; wins += int(tp > 0)

    return {"pnl": round(pnl, 2), "n": n_trades, "wr": round(wins/n_trades*100, 1) if n_trades > 0 else 0}


def sim_bh(prices: np.ndarray) -> float:
    return round((prices[-1] / prices[0] - 1) * POSITION_SZ, 2)


# ══════════════════════════════════════════════════════════════════════════════
# Grid search por fold (selección independiente)
# ══════════════════════════════════════════════════════════════════════════════

def _score(res: dict) -> float:
    if res["n"] < 5:
        return -9999.0
    base = res["pnl"] * math.sqrt(max(res["n"], 1))
    if res["pnl"] < 0:
        base -= abs(res["pnl"]) * 2
    return base


def best_config_for_fold(df_val: pd.DataFrame, max_combos: int = 648) -> dict:
    """Selecciona la mejor config usando solo df_val (sin ver test)."""
    keys   = list(GRID.keys())
    values = list(GRID.values())
    total  = math.prod(len(v) for v in values)
    combos = list(product(*values))
    if len(combos) > max_combos:
        random.seed(13)
        random.shuffle(combos)
        combos = combos[:max_combos]

    best_s = -1e9
    best_p = None
    for combo in combos:
        p = dict(zip(keys, combo))
        p.update({k: DEFAULTS[k] for k in ("tunnel_bars", "tunnel_thr", "vol_cap")})
        df_f  = quantum_features(df_val, p)
        st    = signal(df_f, p)
        res   = sim(df_val["close"].values, st)
        s     = _score(res)
        if s > best_s:
            best_s = s; best_p = {**p}

    return best_p, best_s


# ══════════════════════════════════════════════════════════════════════════════
# Diagnóstico de régimen detallado
# ══════════════════════════════════════════════════════════════════════════════

def regime_diagnostics(df_f: pd.DataFrame, p: dict) -> dict:
    dt  = p.get("drift_thr", 1.5)
    lz  = df_f["lz_price"].dropna()
    dr  = df_f["quantum_drift"].dropna()
    tun = df_f["in_tunnel"]
    return {
        "pct_tunnel"   : round(float(tun.mean() * 100), 1),
        "pct_bull"     : round(float((dr >  dt).mean() * 100), 1),
        "pct_bear"     : round(float((dr < -dt).mean() * 100), 1),
        "pct_equil"    : round(float(((dr.abs() <= dt)).mean() * 100), 1),
        "lz_mean"      : round(float(lz.mean()), 3),
        "lz_std"       : round(float(lz.std()), 3),
        "dr_mean"      : round(float(dr.mean()), 3),
        "dr_std"       : round(float(dr.std()), 3),
        "lz_gauss_corr": round(float(
            ((df_f["close"] - df_f["x0"]) /
             (df_f["close"].rolling(p["w_equil"]).std() + 1e-10)).corr(df_f["lz_price"])
        ), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Walk-forward correcto (selección per-fold)
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward(df: pd.DataFrame, use_defaults: bool = False) -> list[dict]:
    results = []
    for fold_id, vs, ve, ts, te in WF_FOLDS:
        df_val  = df[(df["timestamp"] >= _ts(vs)) & (df["timestamp"] <= _ts(ve))].copy()
        df_test = df[(df["timestamp"] >= _ts(ts)) & (df["timestamp"] <= _ts(te))].copy()
        if len(df_val) < 100 or len(df_test) < 100:
            continue

        if use_defaults:
            p = {**DEFAULTS}
            score_val = None
        else:
            p, score_val = best_config_for_fold(df_val)

        # Eval test
        df_feat_t = quantum_features(df_test, p)
        st_q      = signal(df_feat_t, p)
        st_bb     = signal_bb(df_feat_t, p)
        res_q     = sim(df_test["close"].values, st_q)
        res_bb    = sim(df_test["close"].values, st_bb)
        bh_pnl    = sim_bh(df_test["close"].values)
        btc_pct   = round((df_test["close"].iloc[-1]/df_test["close"].iloc[0] - 1)*100, 1)

        # También eval val con la config elegida (para verificar selección)
        df_feat_v = quantum_features(df_val, p)
        st_v      = signal(df_feat_v, p)
        res_v     = sim(df_val["close"].values, st_v)

        reg = regime_diagnostics(df_feat_t, p)

        results.append({
            "fold"        : fold_id,
            "val_period"  : f"{vs}→{ve}",
            "test_period" : f"{ts}→{te}",
            "btc_pct"     : btc_pct,
            "val_score"   : round(score_val, 1) if score_val is not None else None,
            "val_pnl"     : res_v["pnl"],
            "val_n"       : res_v["n"],
            "quantum"     : res_q,
            "bollinger"   : res_bb,
            "buyhold_pnl" : bh_pnl,
            "regime"      : reg,
            "config"      : {k: v for k, v in p.items() if k in GRID},
        })

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Análisis de por qué falla en bull runs
# ══════════════════════════════════════════════════════════════════════════════

def bull_run_analysis(df: pd.DataFrame, p: dict, year: int) -> dict:
    """Descompone el PnL por régimen de drift en un año dado."""
    mask   = df["timestamp"].dt.year == year
    df_y   = df[mask].copy()
    df_f   = quantum_features(df_y, p)
    st     = signal(df_f, p)
    prices = df_y["close"].values

    dr    = df_f["quantum_drift"].values
    dt    = p.get("drift_thr", 1.5)
    sigs  = st

    bull_mask = dr >  dt
    bear_mask = dr < -dt
    eq_mask   = ~(bull_mask | bear_mask)

    def pnl_submask(mask_: np.ndarray) -> float:
        p_sub = prices[mask_]; s_sub = sigs[mask_]
        if len(p_sub) < 2:
            return 0.0
        return sim(p_sub, s_sub)["pnl"]

    total_res = sim(prices, sigs)
    return {
        "year": year,
        "btc_pct": round((prices[-1]/prices[0] - 1)*100, 1),
        "total_pnl": total_res["pnl"],
        "n_trades": total_res["n"],
        "pct_bull": round(float(bull_mask.mean()*100), 1),
        "pct_bear": round(float(bear_mask.mean()*100), 1),
        "pct_equil": round(float(eq_mask.mean()*100), 1),
        "pnl_in_bull_bars"  : pnl_submask(bull_mask),
        "pnl_in_bear_bars"  : pnl_submask(bear_mask),
        "pnl_in_equil_bars" : pnl_submask(eq_mask),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def print_wf(results: list[dict], title: str = ""):
    if title:
        print(f"\n{'─'*60}\n{title}\n{'─'*60}")
    hdr = (f"{'Fold':>5}  {'Test Period':>23}  {'BTC%':>6}  "
           f"{'Q PnL':>8}  {'Q n':>5}  {'Q WR':>6}  "
           f"{'BB PnL':>8}  {'Δ(Q-BB)':>8}  "
           f"{'B&H':>8}  "
           f"{'%eq':>5}  {'%tun':>5}")
    print(hdr)
    print("-"*115)
    for r in results:
        q  = r["quantum"]
        bb = r["bollinger"]
        re = r["regime"]
        delta = q["pnl"] - bb["pnl"]
        print(f"{r['fold']:>5}  {r['test_period']:>23}  {r['btc_pct']:>+6.1f}%  "
              f"{q['pnl']:>+8.2f}  {q['n']:>5}  {q['wr']:>5.1f}%  "
              f"{bb['pnl']:>+8.2f}  {delta:>+8.2f}  "
              f"{r['buyhold_pnl']:>+8.2f}  "
              f"{re['pct_equil']:>5.1f}%  {re['pct_tunnel']:>5.1f}%")
    print("-"*115)
    q_pnls = [r["quantum"]["pnl"] for r in results]
    bb_pnls = [r["bollinger"]["pnl"] for r in results]
    print(f"  Q folds positivos: {sum(1 for p in q_pnls if p>0)}/{len(q_pnls)}  "
          f"sum={sum(q_pnls):+.2f}  mean={np.mean(q_pnls):+.2f}")
    print(f"  BB folds positivos: {sum(1 for p in bb_pnls if p>0)}/{len(bb_pnls)}  "
          f"sum={sum(bb_pnls):+.2f}")
    print(f"  Δ total (Q-BB): {sum(q_pnls)-sum(bb_pnls):+.2f}")


def main():
    print("="*70)
    print("BTC 1h — Quantum Signal v2 — Walk-forward correcto (EXP-002b)")
    print("="*70)

    df = load_btc()
    print(f"  Barras: {len(df):,}  |  {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    # ── 1. Walk-forward con DEFAULTS (sin selección) ─────────────────────────
    print("\n[1/4] Walk-forward con DEFAULTS (tunnel_bars=6, tunnel_thr=2.5)...")
    wf_def = walk_forward(df, use_defaults=True)
    print_wf(wf_def, "WF con DEFAULTS (v2: tunnel_bars=6)")

    # ── 2. Walk-forward con selección per-fold ────────────────────────────────
    print("\n[2/4] Walk-forward con selección per-fold (648 combos / fold)...")
    wf_sel = walk_forward(df, use_defaults=False)
    print_wf(wf_sel, "WF con selección per-fold (sin leakage)")

    # Mostrar configuraciones elegidas por fold
    print("\n  Configuraciones elegidas por fold:")
    for r in wf_sel:
        cfg = r["config"]
        print(f"  Fold {r['fold']}: VAL_PnL={r['val_pnl']:+.2f}  "
              f"weq={cfg['w_equil']} wlap={cfg['w_laplace']} "
              f"zen={cfg['z_entry']} zex={cfg['z_exit']} zsl={cfg['z_sl']} "
              f"dr={cfg['drift_thr']} wtr={cfg['w_trend']//24}d")

    # ── 3. Análisis de bull run: por qué falla en 2023 y 2024 ────────────────
    print("\n[3/4] Análisis bull run 2023 y 2024...")
    p_def = {**DEFAULTS}
    for year in [2021, 2022, 2023, 2024, 2025, 2026]:
        mask = df["timestamp"].dt.year == year
        if mask.sum() < 100:
            continue
        ba = bull_run_analysis(df, p_def, year)
        print(f"  {year}: BTC={ba['btc_pct']:>+7.1f}%  Q_PnL={ba['total_pnl']:>+7.2f}  "
              f"n={ba['n_trades']:>3}  "
              f"bull={ba['pct_bull']:>5.1f}%  bear={ba['pct_bear']:>5.1f}%  "
              f"eq={ba['pct_equil']:>5.1f}%  "
              f"pnl_eq={ba['pnl_in_equil_bars']:>+7.2f}  "
              f"pnl_bull={ba['pnl_in_bull_bars']:>+7.2f}  "
              f"pnl_bear={ba['pnl_in_bear_bars']:>+7.2f}")

    # ── 4. Resumen diagnóstico de régimen ─────────────────────────────────────
    print("\n[4/4] Diagnóstico de features (TEST 2025, mejor período)...")
    df_2025 = df[(df["timestamp"] >= _ts("2025-01-01")) &
                 (df["timestamp"] <= _ts("2025-12-31"))].copy()
    df_f25  = quantum_features(df_2025, p_def)
    print(f"  Período: 2025  BTC: {df_2025['close'].iloc[0]:.0f} → {df_2025['close'].iloc[-1]:.0f}")
    for col in ["lz_price", "quantum_drift", "k_t_rel", "T_t_rel", "vol_ratio"]:
        if col not in df_f25.columns:
            continue
        s = df_f25[col].dropna()
        print(f"  {col:14s}: mean={s.mean():+.3f}  std={s.std():.3f}"
              f"  p5={s.quantile(0.05):+.3f}  p95={s.quantile(0.95):+.3f}")

    reg25 = regime_diagnostics(df_f25, p_def)
    print(f"  Régimen 2025: eq={reg25['pct_equil']}%  bull={reg25['pct_bull']}%  "
          f"bear={reg25['pct_bear']}%  tunnel={reg25['pct_tunnel']}%")

    # ── Guardar ───────────────────────────────────────────────────────────────
    def _serializable(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        return obj

    out = {
        "wf_defaults" : wf_def,
        "wf_per_fold" : wf_sel,
    }
    out_path = OUT_DIR / "exp002b_btc_1h_signal_v2.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=_serializable)
    print(f"\n  [Guardado: {out_path}]")

    # ── Veredicto ──────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("VEREDICTO EXP-002b")
    print("="*70)
    q_def_sum  = sum(r["quantum"]["pnl"] for r in wf_def)
    q_sel_sum  = sum(r["quantum"]["pnl"] for r in wf_sel)
    bb_def_sum = sum(r["bollinger"]["pnl"] for r in wf_def)
    bb_sel_sum = sum(r["bollinger"]["pnl"] for r in wf_sel)
    q_def_pos  = sum(1 for r in wf_def if r["quantum"]["pnl"] > 0)
    q_sel_pos  = sum(1 for r in wf_sel if r["quantum"]["pnl"] > 0)
    n = len(wf_def)

    print(f"  Defaults: Q_sum={q_def_sum:+.2f}  BB_sum={bb_def_sum:+.2f}  "
          f"Δ={q_def_sum-bb_def_sum:+.2f}  folds_pos={q_def_pos}/{n}")
    print(f"  Per-fold: Q_sum={q_sel_sum:+.2f}  BB_sum={bb_sel_sum:+.2f}  "
          f"Δ={q_sel_sum-bb_sel_sum:+.2f}  folds_pos={q_sel_pos}/{n}")

    if q_def_sum > 0 and q_def_pos >= 3:
        print("\n  → PROMOVER: walk-forward positivo en ≥3/4 folds con defaults")
    elif q_def_sum > 0 or q_def_pos >= 2:
        print("\n  → ITERAR: señal marginalmente positiva, necesita mejora de filtros")
    else:
        print("\n  → ITERAR: señal negativa standalone; confirmar valor como features ML")

    print(f"  Laplace advantage (defaults): {q_def_sum-bb_def_sum:+.2f} total WF")

    return out


if __name__ == "__main__":
    main()
