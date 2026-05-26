"""
BTC 1h — Quantum Schrödinger Research
======================================
EXP-001: Distribución de retornos BTC 1h — Gaussian vs Laplace vs Student-t
EXP-002: Señal cuántica (Laplace mean reversion) en BTC 1h con walk-forward 4 folds

Framework teórico: Fokker-Planck con potencial delta → distribución Laplace estacionaria.
Referencia: Jeong et al. 2025 (https://link.springer.com/article/10.1186/s40854-025-00869-7)
           Yi et al. 2023 - QHO en Bitcoin (Nature Scientific Reports)

Dataset: BTCUSDT_1h_20210101_20260425_binance.csv (46,570 barras)

Splits primarios:
  TRAIN : 2021-01-01 → 2023-12-31
  VAL   : 2024-01-01 → 2024-12-31
  TEST  : 2025-01-01 → 2025-12-31
  RECENT: 2026-01-01 → 2026-04-25

Walk-forward folds (obligatorio para validación):
  Fold A: train=2021,       val=2022, test=2023
  Fold B: train=2021-2022,  val=2023, test=2024
  Fold C: train=2021-2023,  val=2024, test=2025
  Fold D: train=2021-2024,  val=2025, test=2026(parcial)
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

# ── Splits primarios ──────────────────────────────────────────────────────────
SPLITS = {
    "train_end" : pd.Timestamp("2024-01-01", tz="UTC"),
    "val_end"   : pd.Timestamp("2024-12-31 23:59:59", tz="UTC"),
    "test_end"  : pd.Timestamp("2025-12-31 23:59:59", tz="UTC"),
    "recent_start": pd.Timestamp("2026-01-01", tz="UTC"),
}

# Walk-forward folds: (train_start, train_end, val_start, val_end, test_start, test_end)
WF_FOLDS = [
    ("A", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("B", "2021-01-01", "2022-12-31", "2023-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("C", "2021-01-01", "2023-12-31", "2024-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("D", "2021-01-01", "2024-12-31", "2025-01-01", "2025-12-31", "2026-01-01", "2026-04-25"),
]

# ── Simulación ────────────────────────────────────────────────────────────────
FEE         = 0.0004
SLIPPAGE    = 0.0002
TOTAL_FEE   = FEE + SLIPPAGE   # aplicar como costo adicional por lado
POSITION_SZ = 1_000.0

# ── Grid BTC 1h ───────────────────────────────────────────────────────────────
# Parámetros adaptados a 1h timeframe (1 barra = 1 hora)
GRID_BTC = {
    "w_equil"   : [72, 168, 336, 720],     # 3d / 7d / 14d / 30d
    "w_laplace" : [48, 168, 336],          # 2d / 7d / 14d
    "z_entry"   : [1.2, 1.6, 2.0],
    "z_exit"    : [0.0, 0.3],
    "z_sl"      : [1.0, 2.0],
    "drift_thr" : [1.0, 1.5, 2.0],
    "w_trend"   : [720, 2160, 4320],       # 30d / 90d / 180d
}

DEFAULTS_BTC = {
    "w_equil"    : 168,    # 1 semana
    "w_laplace"  : 48,     # 2 días
    "z_entry"    : 1.6,
    "z_exit"     : 0.3,
    "z_sl"       : 1.5,
    "vol_cap"    : 2.5,
    "tunnel_bars": 24,     # 1 día
    "drift_thr"  : 1.5,
    "w_trend"    : 720,    # 30 días
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. Datos
# ══════════════════════════════════════════════════════════════════════════════

def load_btc() -> pd.DataFrame:
    df = pd.read_csv(DATA_BTC, parse_dates=["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. EXP-001: Ajuste de distribuciones (Gaussian / Laplace / Student-t)
# ══════════════════════════════════════════════════════════════════════════════

def fit_gaussian(r: np.ndarray) -> dict:
    """MLE Gaussian: μ=mean, σ=std."""
    mu  = float(np.mean(r))
    sig = float(np.std(r, ddof=1))
    if sig < 1e-10:
        return {"mu": mu, "sig": sig, "ll": -np.inf, "aic": np.inf}
    ll  = float(-len(r) * 0.5 * np.log(2 * np.pi * sig**2)
                - np.sum((r - mu)**2) / (2 * sig**2))
    return {"mu": mu, "sig": sig, "ll": ll, "aic": -2*ll + 2*2, "k": 2}


def fit_laplace(r: np.ndarray) -> dict:
    """MLE Laplace: μ=median, b=mean(|r-μ|)."""
    mu = float(np.median(r))
    b  = float(np.mean(np.abs(r - mu)))
    if b < 1e-10:
        return {"mu": mu, "b": b, "ll": -np.inf, "aic": np.inf}
    ll = float(-len(r) * np.log(2 * b) - np.sum(np.abs(r - mu)) / b)
    return {"mu": mu, "b": b, "ll": ll, "aic": -2*ll + 2*2, "k": 2}


def fit_student_t(r: np.ndarray) -> dict:
    """
    Estimación de Student-t via método de momentos.
    Curtosis excess = 6/(ν-4) para ν>4.
    Si no hay curtosis suficiente, df→∞ (Gaussian).
    """
    mu   = float(np.mean(r))
    sig  = float(np.std(r, ddof=1))
    ex_kurt = float(pd.Series(r).kurt())   # pandas usa exceso de curtosis
    if ex_kurt <= 0 or not np.isfinite(ex_kurt):
        # No hay colas pesadas detectables: df → grande (Gaussian limit)
        df = 100.0
    else:
        df = max(4.5, 6.0 / ex_kurt + 4.0)

    # Escala: Var(T_df) = df/(df-2)*scale² = sig² → scale = sig*sqrt((df-2)/df)
    if df > 2:
        scale = sig * np.sqrt((df - 2) / df)
    else:
        scale = sig

    # Log-likelihood aproximada con Student-t(μ, scale, df)
    from math import lgamma
    c   = lgamma((df+1)/2) - lgamma(df/2) - 0.5*np.log(df*np.pi) - np.log(max(scale, 1e-10))
    ll  = float(len(r) * c - (df+1)/2 * np.sum(np.log(1 + ((r - mu)/scale)**2 / df)))
    return {"mu": mu, "scale": scale, "df": round(df, 2), "ll": ll, "aic": -2*ll + 2*3, "k": 3}


def tail_exceedance(r: np.ndarray, scale: float, dist: str, k: float) -> float:
    """P_empirica(|r| > k*scale) vs P_teorica."""
    empirical = float(np.mean(np.abs(r) > k * scale))
    if dist == "gauss":
        theoretical = 2 * (1 - _norm_cdf(k))
    elif dist == "laplace":
        theoretical = float(np.exp(-k))
    else:
        theoretical = np.nan
    return round(empirical, 5), round(theoretical, 5)


def _norm_cdf(x: float) -> float:
    """CDF Gaussian estándar (aproximación)."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def exp001_distribution_fit(df: pd.DataFrame) -> dict:
    """
    EXP-001: Ajuste distribucional de retornos BTC 1h.

    Estrategia:
    1. Por año (2021-2026 parcial)
    2. Rolling 30d / 90d / 180d / 365d (spot-check ventanas medias)
    3. Reporte: log-likelihood, AIC, tail exceedance a 1σ/2σ/3σ

    Predicción: Laplace ≤ AIC Gaussian en mayoría de años y ventanas.
    """
    print("\n" + "="*70)
    print("EXP-001: DISTRIBUCIÓN DE RETORNOS BTC 1h")
    print("="*70)

    r_all  = df["log_ret"].dropna().values

    # ── 2a. Análisis por año ──────────────────────────────────────────────────
    print("\n--- Por año ---")
    print(f"{'Año':>6}  {'N':>5}  {'Gauss LL':>10}  {'Laplace LL':>11}  "
          f"{'StudT LL':>10}  {'ν':>6}  {'Winner':>8}  {'P(|r|>2σ) emp':>14}")
    print("-"*90)

    by_year = {}
    for year in range(2021, 2027):
        mask = df["timestamp"].dt.year == year
        r    = df.loc[mask, "log_ret"].dropna().values
        if len(r) < 100:
            continue
        g = fit_gaussian(r)
        l = fit_laplace(r)
        t = fit_student_t(r)

        # Tail exceedance a 2σ
        emp_g, th_g = tail_exceedance(r, g["sig"], "gauss", 2.0)
        emp_l, th_l = tail_exceedance(r, l["b"], "laplace", 2.0)

        winner = "Gauss" if g["aic"] < l["aic"] else "Laplace"
        if t["aic"] < min(g["aic"], l["aic"]):
            winner = f"StudT(ν={t['df']:.0f})"

        by_year[year] = {
            "n": len(r), "gauss": g, "laplace": l, "student_t": t,
            "tail_2sig_empirical": emp_g, "winner": winner,
        }
        print(f"{year:>6}  {len(r):>5}  {g['ll']:>10.1f}  {l['ll']:>11.1f}  "
              f"{t['ll']:>10.1f}  {t['df']:>6.1f}  {winner:>8}  "
              f"emp={emp_g:.4f}(Gth={th_g:.4f},Lth={th_l:.4f})")

    # ── 2b. Rolling windows (spot-check): 30d / 90d / 180d ───────────────────
    print("\n--- Rolling windows (spot-check cada 365 barras) ---")
    windows_h = {"30d": 30*24, "90d": 90*24, "180d": 180*24}
    rolling_results = {}

    for wname, wlen in windows_h.items():
        r_series    = df["log_ret"].dropna()
        laplace_wins = 0
        total        = 0
        ll_diff_list = []

        step = 365   # muestrea cada 365 barras para no tomar demasiado tiempo
        for start in range(wlen, len(r_series), step):
            window = r_series.iloc[start - wlen: start].values
            if len(window) < wlen * 0.8:
                continue
            g = fit_gaussian(window)
            l = fit_laplace(window)
            if not np.isfinite(g["ll"]) or not np.isfinite(l["ll"]):
                continue
            ll_diff_list.append(l["ll"] - g["ll"])
            if l["aic"] < g["aic"]:
                laplace_wins += 1
            total += 1

        pct_laplace = 100 * laplace_wins / total if total > 0 else 0
        mean_ll_diff = float(np.mean(ll_diff_list)) if ll_diff_list else 0.0
        rolling_results[wname] = {
            "pct_laplace_wins": round(pct_laplace, 1),
            "n_windows": total,
            "mean_ll_diff_laplace_minus_gauss": round(mean_ll_diff, 1),
        }
        print(f"  {wname:>5}: {total:>4} ventanas  Laplace wins={pct_laplace:.1f}%  "
              f"mean(LL_lap-LL_gauss)={mean_ll_diff:+.1f}")

    # ── 2c. Tail exceedance por umbral en datos completos ─────────────────────
    print("\n--- Tail exceedance (datos completos) ---")
    r_clean = df["log_ret"].dropna().values
    g_all   = fit_gaussian(r_clean)
    l_all   = fit_laplace(r_clean)
    print(f"  σ_gauss={g_all['sig']*100:.4f}%  b_laplace={l_all['b']*100:.4f}%")
    print(f"  {'Umbral':>8}  {'P_emp':>8}  {'Gauss_th':>10}  {'Laplace_th':>11}")
    for k in [1.0, 1.5, 2.0, 2.5, 3.0]:
        emp_g, th_g = tail_exceedance(r_clean, g_all["sig"], "gauss", k)
        emp_l, th_l = tail_exceedance(r_clean, l_all["b"], "laplace", k)
        print(f"  {k:>8.1f}  {emp_g:>8.4f}  {th_g:>10.4f}  {th_l:>11.4f}")

    # ── 2d. Resumen ───────────────────────────────────────────────────────────
    laplace_wins_yearly = sum(1 for v in by_year.values() if "Laplace" in v["winner"])
    print(f"\n  RESUMEN:")
    print(f"  Laplace wins (por año): {laplace_wins_yearly}/{len(by_year)} años")
    for wn, rv in rolling_results.items():
        print(f"  Laplace wins rolling {wn}: {rv['pct_laplace_wins']}%  "
              f"(mean LL diff = {rv['mean_ll_diff_laplace_minus_gauss']:+.1f})")

    result = {
        "by_year": {str(k): {
            "n": v["n"],
            "gauss_ll": round(v["gauss"]["ll"], 2),
            "laplace_ll": round(v["laplace"]["ll"], 2),
            "student_t_ll": round(v["student_t"]["ll"], 2),
            "student_t_df": v["student_t"]["df"],
            "gauss_aic": round(v["gauss"]["aic"], 2),
            "laplace_aic": round(v["laplace"]["aic"], 2),
            "student_t_aic": round(v["student_t"]["aic"], 2),
            "winner": v["winner"],
        } for k, v in by_year.items()},
        "rolling": rolling_results,
        "global": {
            "gauss_sig": round(float(g_all["sig"]), 8),
            "laplace_b": round(float(l_all["b"]), 8),
        },
    }
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 3. Features cuánticas BTC 1h (adaptadas de quantum_signal.py)
# ══════════════════════════════════════════════════════════════════════════════

def quantum_features_btc(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """
    Features cuánticas para BTC 1h.
    Misma lógica que quantum_signal.py pero parámetros adaptados a 1h.
    """
    c   = df["close"].copy()
    r   = df["log_ret"].copy()
    we  = p["w_equil"]
    wl  = p["w_laplace"]
    tb  = p.get("tunnel_bars", DEFAULTS_BTC["tunnel_bars"])

    # Equilibrio cuántico (EWM del precio)
    x0      = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x = c - x0

    # Escala Laplace precio
    b_price  = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-2)
    lz_price = delta_x / b_price

    # Escala Laplace retornos
    b_ret    = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
    lz_ret   = r / b_ret
    survival = np.exp(-lz_ret.abs())

    # Energía potencial QHO
    V_qho     = 0.5 * lz_price ** 2
    n_quantum = (V_qho - 0.5).clip(lower=0).round().fillna(0).astype(int)

    # Volatilidad ratio: ventana 24h vs ventana base
    vol_curr  = r.abs().rolling(24, min_periods=4).mean()
    vol_base  = r.abs().rolling(we, min_periods=24).mean()
    vol_ratio = vol_curr / (vol_base + 1e-10)

    # Túnel cuántico
    tunnel_event = lz_price.abs() > 2.0
    in_tunnel    = tunnel_event.rolling(tb, min_periods=1).max().astype(bool)

    # Quantum drift: retorno acumulado normalizado por vol esperada
    W_TREND       = int(p.get("w_trend", DEFAULTS_BTC["w_trend"]))
    long_cum_ret  = np.log(c / c.shift(W_TREND)).fillna(0)
    trend_vol_exp = b_ret * np.sqrt(W_TREND)
    quantum_drift = long_cum_ret / (trend_vol_exp + 1e-6)

    # Features del operador Fokker-Planck (EXP-001 → EXP-003)
    # k_t = fuerza restauradora: 1/(2*b_price)  → mayor k = más anclado al equilibrio
    # D_t = coeficiente de difusión local (rolling var)
    k_t     = 1.0 / (2.0 * b_price)
    D_t     = r.rolling(wl, min_periods=wl//4).var().clip(lower=1e-10)
    alpha_t = 2.0 * D_t * k_t                              # fuerza restauradora efectiva
    T_t     = 1.0 / (2.0 * k_t)                            # temperatura analógica

    out = df.copy()
    out["x0"]            = x0
    out["b_price"]       = b_price
    out["lz_price"]      = lz_price
    out["b_ret"]         = b_ret
    out["lz_ret"]        = lz_ret
    out["survival"]      = survival
    out["V_qho"]         = V_qho
    out["n_quantum"]     = n_quantum
    out["vol_ratio"]     = vol_ratio
    out["in_tunnel"]     = in_tunnel
    out["quantum_drift"] = quantum_drift
    out["k_t"]           = k_t
    out["D_t"]           = D_t
    out["alpha_t"]       = alpha_t
    out["T_t"]           = T_t
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 4. Autómata de señal cuántica (idéntico a quantum_signal.py)
# ══════════════════════════════════════════════════════════════════════════════

def quantum_signal_btc(df: pd.DataFrame, p: dict) -> np.ndarray:
    z_en      = p["z_entry"]
    z_ex      = p["z_exit"]
    z_sl      = p["z_sl"]
    vc        = p.get("vol_cap", DEFAULTS_BTC["vol_cap"])
    drift_thr = p.get("drift_thr", DEFAULTS_BTC["drift_thr"])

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
            sigs[i] = state
            continue

        in_bull = dr_i >  drift_thr
        in_bear = dr_i < -drift_thr
        in_eq   = not (in_bull or in_bear)

        if state == 0:
            if not bool(tun[i]) and vr[i] < vc:
                if lz_i < -z_en and (in_eq or in_bull):
                    state = 1
                elif lz_i > z_en and (in_eq or in_bear):
                    state = -1
        elif state == 1:
            if lz_i < -(z_en + z_sl) or lz_i > -z_ex or bool(tun[i]) or in_bear:
                state = 0
        else:
            if lz_i > (z_en + z_sl) or lz_i < z_ex or bool(tun[i]) or in_bull:
                state = 0
        sigs[i] = state

    return sigs


# ══════════════════════════════════════════════════════════════════════════════
# 5. Simuladores
# ══════════════════════════════════════════════════════════════════════════════

def sim_flat_aware(prices: np.ndarray, states: np.ndarray,
                   fee: float = TOTAL_FEE) -> dict:
    """Simulador flat-aware con fee + slippage."""
    pnl = wins = losses = n_trades = 0
    in_pos = 0
    entry  = 0.0
    max_dd = 0.0
    peak   = 0.0
    equity = 0.0

    for i in range(len(prices)):
        new_state = int(states[i])
        px        = float(prices[i])

        if in_pos == new_state:
            continue

        if in_pos != 0:
            exit_px   = px * (1 - fee) if in_pos == 1 else px * (1 + fee)
            ret       = in_pos * (exit_px - entry) / entry
            trade_pnl = ret * POSITION_SZ
            pnl      += trade_pnl
            equity   += trade_pnl
            n_trades += 1
            wins     += int(trade_pnl > 0)
            losses   += int(trade_pnl <= 0)
            if equity > peak:
                peak = equity
            dd = peak - equity
            if dd > max_dd:
                max_dd = dd
            in_pos = 0

        if new_state != 0:
            in_pos = new_state
            entry  = px * (1 + fee) if new_state == 1 else px * (1 - fee)

    if in_pos != 0:
        exit_px   = prices[-1] * (1 - fee if in_pos == 1 else 1 + fee)
        ret       = in_pos * (exit_px - entry) / entry
        trade_pnl = ret * POSITION_SZ
        pnl      += trade_pnl
        n_trades += 1
        wins     += int(trade_pnl > 0)

    wr = wins / n_trades if n_trades > 0 else 0.0
    return {
        "pnl"      : round(pnl, 2),
        "n_trades" : n_trades,
        "win_rate" : round(wr * 100, 1),
        "max_dd"   : round(max_dd, 2),
    }


def sim_buyhold(prices: np.ndarray, fee: float = TOTAL_FEE) -> dict:
    """Buy and hold: entra en bar 0, sale en bar -1."""
    entry = prices[0] * (1 + fee)
    exit_ = prices[-1] * (1 - fee)
    pnl   = (exit_ - entry) / entry * POSITION_SZ
    return {"pnl": round(pnl, 2), "n_trades": 1, "win_rate": 100.0 if pnl > 0 else 0.0}


def sim_random(prices: np.ndarray, n_trades_ref: int, fee: float = TOTAL_FEE,
               seed: int = 42) -> dict:
    """
    Baseline aleatorio: misma frecuencia de trades que la señal cuántica.
    Abre y cierra cada posición durante un número de barras aleatorio.
    """
    rng    = random.Random(seed)
    n      = len(prices)
    states = np.zeros(n, dtype=int)
    if n_trades_ref < 1:
        return {"pnl": 0.0, "n_trades": 0, "win_rate": 0.0}

    # Intenta generar n_trades_ref trades uniformemente distribuidos
    intervals = sorted(rng.sample(range(n), min(n_trades_ref * 2, n - 1)))
    i = 0
    while i < len(intervals) - 1:
        start = intervals[i]
        end   = min(intervals[i+1], n-1)
        direction = rng.choice([1, -1])
        states[start:end] = direction
        i += 2

    return sim_flat_aware(prices, states, fee)


def sim_bollinger(df_sub: pd.DataFrame, window: int = 168,
                  z_entry: float = 1.6, z_exit: float = 0.3,
                  z_sl: float = 1.5, fee: float = TOTAL_FEE) -> dict:
    """Baseline Bollinger Bands (Gaussian)."""
    c    = df_sub["close"].values
    x0   = pd.Series(c).ewm(span=window, min_periods=window//4).mean().values
    sig  = pd.Series(c).rolling(window, min_periods=window//4).std().values
    gz   = np.where(sig > 1e-6, (c - x0) / sig, 0.0)

    n     = len(gz)
    sigs  = np.zeros(n, dtype=int)
    state = 0
    for i in range(n):
        lz_i = gz[i]
        if not np.isfinite(lz_i):
            sigs[i] = state; continue
        if state == 0:
            if lz_i < -z_entry: state = 1
            elif lz_i > z_entry: state = -1
        elif state == 1:
            if lz_i < -(z_entry + z_sl) or lz_i > -z_exit: state = 0
        else:
            if lz_i > (z_entry + z_sl) or lz_i < z_exit: state = 0
        sigs[i] = state

    return sim_flat_aware(c, sigs, fee)


def sim_momentum(prices: np.ndarray, window: int = 168,
                 fee: float = TOTAL_FEE) -> dict:
    """Baseline momentum: entra LONG si precio > EMA(window), SHORT si precio < EMA."""
    c    = pd.Series(prices).ewm(span=window, min_periods=window//4).mean().values
    sigs = np.where(prices > c, 1, -1).astype(int)
    return sim_flat_aware(prices, sigs, fee)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Evaluación de una submuestra (fold o split)
# ══════════════════════════════════════════════════════════════════════════════

def eval_on_subsample(df_sub: pd.DataFrame, p: dict) -> dict:
    """Evalúa señal cuántica + todos los baselines en df_sub."""
    df_feat = quantum_features_btc(df_sub, p)
    states  = quantum_signal_btc(df_feat, p)
    q_res   = sim_flat_aware(df_sub["close"].values, states)

    # Baselines
    bh_res  = sim_buyhold(df_sub["close"].values)
    rnd_res = sim_random(df_sub["close"].values, max(q_res["n_trades"], 1), seed=42)
    bb_res  = sim_bollinger(df_sub, window=p["w_equil"],
                            z_entry=p["z_entry"], z_exit=p["z_exit"], z_sl=p["z_sl"])
    mom_res = sim_momentum(df_sub["close"].values, window=p["w_equil"])

    # Diagnóstico de régimen
    drift   = df_feat["quantum_drift"].dropna()
    lz      = df_feat["lz_price"].dropna()
    tun     = df_feat["in_tunnel"]
    pct_bull  = float((drift > p.get("drift_thr", 1.5)).mean() * 100)
    pct_bear  = float((drift < -p.get("drift_thr", 1.5)).mean() * 100)
    pct_tun   = float(tun.mean() * 100)
    lz_corr   = None
    # Correlación Laplace-z vs Gaussian-z
    x0_col   = df_feat["x0"]
    sig_std  = df_feat["close"].rolling(p["w_equil"]).std()
    gauss_z  = (df_feat["close"] - x0_col) / (sig_std + 1e-10)
    lz_corr  = float(gauss_z.corr(df_feat["lz_price"]))

    return {
        "quantum"   : q_res,
        "buyhold"   : bh_res,
        "random"    : rnd_res,
        "bollinger" : bb_res,
        "momentum"  : mom_res,
        "regime"    : {
            "pct_bull_drift": round(pct_bull, 1),
            "pct_bear_drift": round(pct_bear, 1),
            "pct_tunnel"    : round(pct_tun, 1),
            "lz_gauss_corr" : round(lz_corr, 4) if lz_corr is not None else None,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. Walk-forward evaluation (4 folds)
# ══════════════════════════════════════════════════════════════════════════════

def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def walk_forward_eval(df: pd.DataFrame, p: dict) -> list[dict]:
    """
    Evalúa la señal cuántica en 4 folds walk-forward.
    Solo reporta TEST de cada fold (no val/train, que se usan para selección).
    """
    results = []
    for fold_id, tr_s, tr_e, va_s, va_e, te_s, te_e in WF_FOLDS:
        df_test = df[(df["timestamp"] >= _ts(te_s)) & (df["timestamp"] <= _ts(te_e))].copy()
        if len(df_test) < 100:
            continue

        res = eval_on_subsample(df_test, p)
        btc_pct = 100 * (df_test["close"].iloc[-1] / df_test["close"].iloc[0] - 1)

        results.append({
            "fold"   : fold_id,
            "period" : f"{te_s} → {te_e}",
            "n_bars" : len(df_test),
            "btc_pct": round(btc_pct, 1),
            **{k: v for k, v in res.items()},
        })
    return results


def print_wf_table(wf_results: list[dict]):
    print("\n--- Walk-forward TEST results ---")
    hdr = (f"{'Fold':>5}  {'Period':>22}  {'BTC%':>6}  "
           f"{'Q PnL':>8}  {'Q n':>5}  {'Q WR':>6}  "
           f"{'BH':>8}  {'BB':>8}  {'Mom':>8}  {'Rnd':>8}  "
           f"{'%bull':>6}  {'%bear':>6}  {'%tun':>5}")
    print(hdr)
    print("-"*130)
    for r in wf_results:
        q  = r["quantum"]
        bh = r["buyhold"]
        bb = r["bollinger"]
        mo = r["momentum"]
        rn = r["random"]
        re = r["regime"]
        print(f"{r['fold']:>5}  {r['period']:>22}  {r['btc_pct']:>+6.1f}%  "
              f"{q['pnl']:>+8.2f}  {q['n_trades']:>5}  {q['win_rate']:>5.1f}%  "
              f"{bh['pnl']:>+8.2f}  {bb['pnl']:>+8.2f}  {mo['pnl']:>+8.2f}  "
              f"{rn['pnl']:>+8.2f}  "
              f"{re['pct_bull_drift']:>6.1f}%  {re['pct_bear_drift']:>6.1f}%  "
              f"{re['pct_tunnel']:>5.1f}%")
    print("-"*130)

    q_pnls = [r["quantum"]["pnl"] for r in wf_results]
    q_wins = sum(1 for p in q_pnls if p > 0)
    print(f"  Quantum: {q_wins}/{len(q_pnls)} folds positivos  "
          f"mean PnL={np.mean(q_pnls):+.2f}  sum={sum(q_pnls):+.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. Grid search (solo VAL del fold C como proxy de selección)
# ══════════════════════════════════════════════════════════════════════════════

def _select_score_btc(splits: dict) -> float:
    """Score = VAL PnL * sqrt(n_trades), penaliza negativo."""
    v = splits["val"]
    if v["n_trades"] < 5:
        return -9999.0
    base = v["pnl"] * math.sqrt(max(v["n_trades"], 1))
    if v["pnl"] < 0:
        base -= abs(v["pnl"]) * 2
    return base


def grid_search_btc(df: pd.DataFrame, max_combos: int = 864) -> list[dict]:
    """
    Grid search en BTC 1h.
    Selección por VAL del Fold C (2024): train=2021-2023, val=2024.
    Reporta además TEST=2025 y RECENT=2026.

    Val period: 2024-01-01 → 2024-12-31 (Fold C val)
    Test: Fold C test = 2025-01-01 → 2025-12-31
    Recent: 2026-01-01 → fin datos
    """
    df_val    = df[(df["timestamp"] >= _ts("2024-01-01")) &
                   (df["timestamp"] <= _ts("2024-12-31"))].copy()
    df_test   = df[(df["timestamp"] >= _ts("2025-01-01")) &
                   (df["timestamp"] <= _ts("2025-12-31"))].copy()
    df_recent = df[df["timestamp"] >= _ts("2026-01-01")].copy()

    keys   = list(GRID_BTC.keys())
    values = list(GRID_BTC.values())
    total  = math.prod(len(v) for v in values)

    if total > max_combos:
        print(f"\nGrid total={total} > max_combos={max_combos}; muestreo aleatorio.")
        all_combos = list(product(*values))
        random.seed(7)
        random.shuffle(all_combos)
        combos = all_combos[:max_combos]
    else:
        combos = list(product(*values))
        print(f"\nGrid search: {total} combinaciones...")

    rows   = []
    best_s = -1e9

    for i, combo in enumerate(combos):
        p = dict(zip(keys, combo))
        p["tunnel_bars"] = DEFAULTS_BTC["tunnel_bars"]
        p["vol_cap"]     = DEFAULTS_BTC["vol_cap"]

        # Eval val (selección)
        df_feat_v = quantum_features_btc(df_val, p)
        st_v      = quantum_signal_btc(df_feat_v, p)
        val_res   = sim_flat_aware(df_val["close"].values, st_v)

        score = _select_score_btc({"val": val_res})

        # Eval test + recent (solo para registro)
        df_feat_t = quantum_features_btc(df_test, p)
        st_t      = quantum_signal_btc(df_feat_t, p)
        test_res  = sim_flat_aware(df_test["close"].values, st_t)

        rec_res   = {"pnl": 0.0, "n_trades": 0, "win_rate": 0.0}
        if len(df_recent) > 10:
            df_feat_r = quantum_features_btc(df_recent, p)
            st_r      = quantum_signal_btc(df_feat_r, p)
            rec_res   = sim_flat_aware(df_recent["close"].values, st_r)

        row = {
            "score"    : round(score, 2),
            **{k: p[k] for k in GRID_BTC.keys()},
            "val_n"    : val_res["n_trades"],
            "val_wr"   : val_res["win_rate"],
            "val_pnl"  : val_res["pnl"],
            "test_n"   : test_res["n_trades"],
            "test_wr"  : test_res["win_rate"],
            "test_pnl" : test_res["pnl"],
            "rec_n"    : rec_res["n_trades"],
            "rec_wr"   : rec_res["win_rate"],
            "rec_pnl"  : rec_res["pnl"],
        }
        rows.append(row)

        if score > best_s:
            best_s = score

        if (i + 1) % 100 == 0 or (i + 1) == len(combos):
            best_row = max(rows, key=lambda x: x["score"])
            print(f"  [{i+1:>4}/{len(combos)}]  best_score={best_s:.1f}  "
                  f"(VAL={best_row['val_pnl']:+.2f}  TEST={best_row['test_pnl']:+.2f}  "
                  f"RECENT={best_row['rec_pnl']:+.2f})")

    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def print_grid_table(rows: list[dict], n: int = 12):
    sep = "-"*125
    hdr = (f"{'#':>3}  {'weq':>5} {'wlap':>5} {'zen':>5} {'zex':>4} "
           f"{'zsl':>4} {'dth':>5} {'wtd':>5}  "
           f"{'VAL_n':>5} {'VAL_WR':>6} {'VAL_PnL':>8}  "
           f"{'TEST_n':>6} {'TEST_WR':>7} {'TEST_PnL':>9}  "
           f"{'REC_n':>5} {'REC_WR':>6} {'REC_PnL':>8}  score")
    print("\n" + hdr)
    print(sep)
    for i, r in enumerate(rows[:n]):
        print(f"{i+1:>3}  {r['w_equil']:>5} {r['w_laplace']:>5} "
              f"{r['z_entry']:>5.1f} {r['z_exit']:>4.1f} {r['z_sl']:>4.1f} "
              f"{r['drift_thr']:>5.2f} {r['w_trend']//24:>4}d  "
              f"{r['val_n']:>5} {r['val_wr']:>6.1f}% {r['val_pnl']:>+8.2f}  "
              f"{r['test_n']:>6} {r['test_wr']:>7.1f}% {r['test_pnl']:>+9.2f}  "
              f"{r['rec_n']:>5} {r['rec_wr']:>6.1f}% {r['rec_pnl']:>+8.2f}  "
              f"{r['score']:>+8.1f}")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# 9. Diagnóstico de features
# ══════════════════════════════════════════════════════════════════════════════

def print_feature_diagnostics(df_feat: pd.DataFrame, split_name: str,
                               mask: pd.Series, drift_thr: float = 1.5):
    sub = df_feat[mask]
    print(f"\n--- Diagnóstico de features ({split_name}) ---")
    for col in ["lz_price", "lz_ret", "survival", "V_qho",
                "vol_ratio", "quantum_drift", "k_t", "alpha_t"]:
        if col not in sub.columns:
            continue
        s = sub[col].dropna()
        if not len(s):
            continue
        print(f"  {col:14s}: mean={s.mean():+.3f}  std={s.std():.3f}"
              f"  p5={s.quantile(0.05):+.3f}  p95={s.quantile(0.95):+.3f}")

    buy   = (sub["lz_price"] < -DEFAULTS_BTC["z_entry"]).mean() * 100
    sell  = (sub["lz_price"] >  DEFAULTS_BTC["z_entry"]).mean() * 100
    tun   = sub["in_tunnel"].mean() * 100
    bull  = (sub["quantum_drift"] >  drift_thr).mean() * 100
    bear  = (sub["quantum_drift"] < -drift_thr).mean() * 100
    print(f"  Señales: buy={buy:.1f}%  sell={sell:.1f}%  "
          f"tunnel={tun:.1f}%  bull_drift={bull:.1f}%  bear_drift={bear:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# 10. Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*70)
    print("BTC 1h — Quantum Schrödinger Research")
    print("EXP-001: Distribuciones  |  EXP-002: Signal + Walk-forward")
    print("="*70)

    print(f"\nDatos: {DATA_BTC.name}")
    df = load_btc()
    print(f"  Barras: {len(df):,}  |  {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    # ── EXP-001: Distribuciones ───────────────────────────────────────────────
    dist_results = exp001_distribution_fit(df)
    dist_path = OUT_DIR / "exp001_btc_distribution_fit.json"
    with open(dist_path, "w") as f:
        json.dump(dist_results, f, indent=2)
    print(f"\n  [EXP-001 guardado: {dist_path}]")

    # ── EXP-002a: Defaults + diagnóstico ─────────────────────────────────────
    print("\n" + "="*70)
    print("EXP-002: SEÑAL CUÁNTICA BTC 1h")
    print("="*70)

    p0      = {**DEFAULTS_BTC}
    df0     = quantum_features_btc(df, p0)

    # Diagnóstico por split principal
    test_mask   = (df["timestamp"] >= _ts("2025-01-01")) & (df["timestamp"] <= _ts("2025-12-31"))
    recent_mask = df["timestamp"] >= _ts("2026-01-01")
    val_mask    = (df["timestamp"] >= _ts("2024-01-01")) & (df["timestamp"] <= _ts("2024-12-31"))

    print_feature_diagnostics(df0, "VAL 2024", val_mask, p0["drift_thr"])
    print_feature_diagnostics(df0, "TEST 2025", test_mask, p0["drift_thr"])
    print_feature_diagnostics(df0, "RECENT 2026", recent_mask, p0["drift_thr"])

    # ── EXP-002b: Walk-forward con defaults ───────────────────────────────────
    print("\n--- Walk-forward con DEFAULTS ---")
    wf_res_def = walk_forward_eval(df, p0)
    print_wf_table(wf_res_def)

    # ── EXP-002c: Grid search ─────────────────────────────────────────────────
    print("\n--- Grid search (selección por VAL 2024, Fold C) ---")
    grid_rows = grid_search_btc(df, max_combos=864)
    print_grid_table(grid_rows, n=12)

    # ── EXP-002d: Walk-forward con mejor config ───────────────────────────────
    best = grid_rows[0]
    best_p = {k: best[k] for k in GRID_BTC.keys()}
    best_p["tunnel_bars"] = DEFAULTS_BTC["tunnel_bars"]
    best_p["vol_cap"]     = DEFAULTS_BTC["vol_cap"]

    print(f"\n--- Walk-forward con MEJOR CONFIG (score={best['score']:.1f}) ---")
    print(f"  Config: " + "  ".join(f"{k}={v}" for k, v in best_p.items()))
    wf_res_best = walk_forward_eval(df, best_p)
    print_wf_table(wf_res_best)

    # ── EXP-002e: Ablación Laplace vs Gaussian en walk-forward ───────────────
    print("\n--- Ablación: Laplace vs Gaussian (en walk-forward con mejor config) ---")
    print(f"  {'Fold':>5}  {'Q_PnL (Laplace)':>17}  {'BB_PnL (Gauss)':>15}  {'Delta':>8}")
    for wf_r in wf_res_best:
        q_pnl  = wf_r["quantum"]["pnl"]
        bb_pnl = wf_r["bollinger"]["pnl"]
        delta  = q_pnl - bb_pnl
        print(f"  {wf_r['fold']:>5}  {q_pnl:>+17.2f}  {bb_pnl:>+15.2f}  {delta:>+8.2f}")

    total_q  = sum(r["quantum"]["pnl"] for r in wf_res_best)
    total_bb = sum(r["bollinger"]["pnl"] for r in wf_res_best)
    print(f"  {'TOTAL':>5}  {total_q:>+17.2f}  {total_bb:>+15.2f}  {total_q-total_bb:>+8.2f}")

    # ── Guardar resultados ────────────────────────────────────────────────────
    out = {
        "exp001": dist_results,
        "exp002": {
            "defaults_wf": [
                {k: v for k, v in r.items() if k not in ["regime"]}
                for r in wf_res_def
            ],
            "best_config": best_p,
            "best_score": best["score"],
            "best_wf": [
                {k: v for k, v in r.items() if k not in ["regime"]}
                for r in wf_res_best
            ],
            "grid_top10": grid_rows[:10],
        },
    }
    out_path = OUT_DIR / "exp002_btc_1h_signal.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  [EXP-002 guardado: {out_path}]")

    # ── Resumen final ─────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("RESUMEN FINAL")
    print("="*70)
    q_wins_def  = sum(1 for r in wf_res_def  if r["quantum"]["pnl"] > 0)
    q_wins_best = sum(1 for r in wf_res_best if r["quantum"]["pnl"] > 0)
    n_folds = len(wf_res_def)
    print(f"  Walk-forward folds: {n_folds}")
    print(f"  Quantum (defaults)  folds positivos: {q_wins_def}/{n_folds}")
    print(f"  Quantum (best cfg)  folds positivos: {q_wins_best}/{n_folds}")
    print(f"  Laplace vs BB total (best cfg): {total_q-total_bb:+.2f}")

    return out


if __name__ == "__main__":
    main()
