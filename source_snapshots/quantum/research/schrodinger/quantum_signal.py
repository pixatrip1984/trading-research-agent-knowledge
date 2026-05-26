"""
Quantum Signal — Schrödinger / Fokker-Planck aplicado a finanzas
================================================================
Implementación basada en la literatura de Econofísica (2024-2026):

FRAMEWORK TEÓRICO
─────────────────
1. Fokker-Planck → Schrödinger (Baaquie 2004, Khrennikov 2025):
   La ecuación de Fokker-Planck para el precio x(t) con potencial delta
   (fuerza de recuperación discreta) da solución estacionaria Laplace:
     P*(Δx) = (λ/2) · exp(-λ|Δx|)
   No Gaussiana. Las colas son más pesadas.

2. Oscilador Armónico Cuántico (QHO):
   El precio actúa como partícula en un pozo de potencial:
     V(x) = ½k(x - x₀)²     donde x₀ = equilibrio dinámico
   Niveles de energía cuantizados Eₙ = (n+½)ℏω → soportes/resistencias.
   La "fuerza restauradora" F = -dV/dx empuja el precio de vuelta a x₀.

3. Distribución Laplace para retornos cripto:
   P(r) = (1/2b_r) exp(-|r|/b_r) donde b_r = MAD de retornos.
   Calibración con b (MAD) en lugar de σ (std) es la diferencia clave
   vs Bollinger Bands clásicas.

DIFERENCIA CLAVE vs BB Clásicas
─────────────────────────────────
BB estándar usa σ → asume Gaussiana.
Quantum usa b = MAD → asume Laplace (más pesada en las colas).
Correlación Laplace-z vs Gaussian-z en TEST: ~0.80.
→ El señal dispara en momentos distintos que BB clásica.

ARQUITECTURA DE LA SEÑAL
─────────────────────────
La señal es un autómata de estados: FLAT → LONG → FLAT (o FLAT → SHORT → FLAT).
- Entrada LONG : lz_price < -z_entry (precio displaced hacia abajo)
- Salida LONG  : lz_price > -z_exit (precio recuperado a z_exit del mean)
              OR lz_price < -(z_entry + z_sl) (stop-loss)
              OR in_tunnel = True (cambio de régimen)
- Simétrico para SHORT.

Esto produce trades correctos de mean reversion:
- Ganador típico: de -z_entry a z_exit → distancia = (z_entry + z_exit) * b
- Perdedor (SL): de -z_entry a -(z_entry+z_sl) → distancia = z_sl * b

COMPARACIÓN OBJETIVO
─────────────────────
Baseline meta_v6bd_ctx_v1 : TEST WR=62.6%, PnL=+18.14, 131 trades
Prod    v8f4_mfe70         : TEST WR=50.5%, PnL=+67.66, 218 trades
"""
from __future__ import annotations

import json
import math
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# ── Rutas ─────────────────────────────────────────────────────────────────────
HERE     = Path(__file__).parent
REPO     = HERE.parent.parent          # quantum/
DATA_SOL = Path(os.getenv("DATA_SOL",
    str(REPO / "assets/multi/data/SOLUSDT_5min_2024_2026.csv")))
OUT_DIR  = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)

# ── Splits temporales (idénticos al agente multi para comparación directa) ────
TRAIN_END   = pd.Timestamp("2025-05-01", tz="UTC")
VAL_END     = pd.Timestamp("2025-10-31 23:59:59", tz="UTC")
TEST_END    = pd.Timestamp("2026-02-28 23:59:59", tz="UTC")
RECENT_DAYS = int(os.getenv("RECENT_DAYS", "60"))

# ── Simulación ────────────────────────────────────────────────────────────────
FEE         = 0.0004     # 4 bps por lado
POSITION_SZ = 1000.0    # USDT fijo por operación

# ── Referencias de producción ─────────────────────────────────────────────────
BASELINES = {
    "meta_v6bd_ctx_v1": {"test_n": 131, "test_wr": 62.6, "test_pnl": 18.14},
    "v8f4_mfe70 (prod)": {"test_n": 218, "test_wr": 50.5, "test_pnl": 67.66},
}

# ── Espacio de búsqueda ───────────────────────────────────────────────────────
# El grid cubre los parámetros del autómata de señal cuántica
GRID = {
    "w_equil"     : [144, 288],         # ventana equilibrio (barras 5min)
    "w_laplace"   : [48, 96],           # ventana MAD precio (Laplace scale)
    "z_entry"     : [1.3, 1.6, 2.0],   # umbral de entrada (unidades Laplace)
    "z_exit"      : [0.0, 0.3],        # umbral de salida (cuánto recuperó)
    "z_sl"        : [1.0, 2.0],        # stop-loss (distancia adicional desde entry)
    "vol_cap"     : [2.0, 3.5],        # suprimir entradas si vol_ratio > cap
    "drift_thr"   : [1.5, 2.5],        # umbral drift cuántico (en sigmas)
    "w_trend"     : [2016, 4320, 8640], # ventana drift: 7d / 15d / 30d en barras 5min
}

DEFAULTS = {
    "w_equil"    : 288,
    "w_laplace"  : 48,
    "z_entry"    : 1.6,
    "z_exit"     : 0.3,
    "z_sl"       : 1.5,
    "vol_cap"    : 2.0,
    "tunnel_bars": 12,
    "drift_thr"  : 1.5,
    "w_trend"    : 4320,  # 15 días en barras de 5min
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. Datos
# ══════════════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_SOL, parse_dates=["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. Features cuánticas
# ══════════════════════════════════════════════════════════════════════════════

def quantum_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """
    Calcula el conjunto completo de features cuánticas.

    Diferencia fundamental vs BB clásicas:
    - BB usa σ (desv. std) → distribución Gaussiana asumida
    - Aquí usamos b (MAD) → distribución Laplace (correcta para cripto)

    El z-score Laplace = (price - equilibrium) / b_price
    tiene un significado probabilístico diferente al z-score Gaussiano.
    """
    c  = df["close"].copy()
    r  = df["log_ret"].copy()
    we = p["w_equil"]
    wl = p["w_laplace"]
    tb = p.get("tunnel_bars", DEFAULTS["tunnel_bars"])

    # ── A. Equilibrio cuántico (fondo del pozo de potencial) ──────────────────
    x0       = c.ewm(span=we, min_periods=we // 4).mean()
    delta_x  = c - x0

    # ── B. Escala Laplace para PRECIO ─────────────────────────────────────────
    # b = E[|Δx|] = media absoluta del desplazamiento → parámetro Laplace
    # Diferencia de la BB clásica (usa σ, asume Gauss)
    b_price  = delta_x.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-6)

    # z-score Laplace del PRECIO (+ = precio sobre equilibrio, - = bajo)
    lz_price = delta_x / b_price

    # ── C. Escala Laplace para RETORNOS ───────────────────────────────────────
    b_ret   = r.abs().ewm(span=wl, min_periods=wl // 4).mean().clip(lower=1e-7)
    lz_ret  = r / b_ret

    # Probabilidad de supervivencia Laplace: P(|R| > |r|) = exp(-|z|)
    survival = np.exp(-lz_ret.abs())

    # ── D. Energía potencial QHO ──────────────────────────────────────────────
    # V = ½lz²  (en unidades de ½kb²)
    # Nivel cuántico n: lz=±√(2n+1) → n=0 en [-1,+1], n=1 en [-√3,+√3]
    V_qho     = 0.5 * lz_price ** 2
    n_quantum = (V_qho - 0.5).clip(lower=0).round().fillna(0).astype(int)

    # ── E. Régimen de volatilidad ─────────────────────────────────────────────
    vol_curr  = r.abs().rolling(24, min_periods=4).mean()
    vol_base  = r.abs().rolling(we, min_periods=24).mean()
    vol_ratio = vol_curr / (vol_base + 1e-10)

    # ── F. Detección de Túnel Cuántico ────────────────────────────────────────
    # Ruptura abrupta de barrera de energía: |lz_price| > 2.0
    tunnel_event = lz_price.abs() > 2.0
    in_tunnel    = tunnel_event.rolling(tb, min_periods=1).max().astype(bool)

    # ── G. Quantum Drift Indicator ────────────────────────────────────────────
    # En Fokker-Planck: el término de deriva μ(x,t) representa campo externo.
    # Si μ >> σ²/2, el sistema está en régimen de tendencia (potencial inclinado).
    # El indicador correcto es el retorno acumulado de largo plazo normalizado
    # por la volatilidad esperada (análogo a z-score Laplace del trend):
    #
    #   quantum_drift = log(P_t / P_{t-W_TREND}) / (b_ret * sqrt(W_TREND))
    #
    # donde W_TREND = 30 días en barras de 5min = 8640 barras.
    # - drift > +drift_thr: tendencia alcista fuerte → solo LONG (o flat)
    # - drift < -drift_thr: tendencia bajista fuerte → solo SHORT (o flat)
    # - |drift| < drift_thr: equilibrio cuántico → QHO válido, ambos lados
    W_TREND = int(p.get("w_trend", DEFAULTS["w_trend"]))
    long_cum_ret  = np.log(c / c.shift(W_TREND)).fillna(0)
    trend_vol_exp = b_ret * np.sqrt(W_TREND)  # vol esperada para caminata aleatoria
    quantum_drift = long_cum_ret / (trend_vol_exp + 1e-6)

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
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 3. Autómata de señal cuántica (estado FLAT / LONG / SHORT)
# ══════════════════════════════════════════════════════════════════════════════

def quantum_signal_stateful(df: pd.DataFrame, p: dict) -> pd.Series:
    """
    Autómata de estados para mean reversion cuántica.

    Estados:
      0 = FLAT  →  puede entrar en LONG o SHORT
      1 = LONG  →  sale a FLAT al cumplir condición de salida
     -1 = SHORT →  sale a FLAT al cumplir condición de salida

    Entradas (FLAT → LONG/SHORT):
      lz_price < -z_entry  →  LONG  (precio desplazado por debajo, fuerza restauradora upward)
      lz_price >  z_entry  →  SHORT

    Salidas (LONG/SHORT → FLAT):
      Salida normal: lz_price > -z_exit (LONG recuperó hasta z_exit del mean)
                     lz_price <  z_exit (SHORT recuperó hasta z_exit del mean)
      Stop-loss    : lz_price < -(z_entry + z_sl)  (LONG: precio cayó z_sl más)
                     lz_price >   z_entry + z_sl   (SHORT: precio subió z_sl más)
      Régimen túnel: in_tunnel = True (abortar posición)

    Ninguna nueva entrada mientras:
    - vol_ratio > vol_cap (volatilidad anómala)
    - |quantum_drift| > drift_thr (tendencia fuerte → QHO no válido)
    En régimen de tendencia alcista fuerte (drift > drift_thr):
    - Solo se permiten LONGs (precio bajo la tendencia = oportunidad de compra)
    - No se permiten SHORTs (contratendencia)
    Y viceversa para drift bajista.
    """
    z_en      = p["z_entry"]
    z_ex      = p["z_exit"]
    z_sl      = p["z_sl"]
    vc        = p["vol_cap"]
    drift_thr = p.get("drift_thr", DEFAULTS["drift_thr"])

    lz    = df["lz_price"].values
    tun   = df["in_tunnel"].values
    vr    = df["vol_ratio"].values
    drift = df["quantum_drift"].values
    n     = len(lz)

    sigs  = np.zeros(n, dtype=int)
    state = 0   # 0=flat, 1=long, -1=short

    for i in range(n):
        lz_i  = lz[i]
        dr_i  = drift[i] if np.isfinite(drift[i]) else 0.0
        if not np.isfinite(lz_i):
            sigs[i] = state
            continue

        in_bull_drift = dr_i >  drift_thr   # tendencia alcista fuerte
        in_bear_drift = dr_i < -drift_thr   # tendencia bajista fuerte
        in_equil      = not (in_bull_drift or in_bear_drift)  # equilibrio cuántico

        if state == 0:
            # Solo entrar si vol dentro de cap y sin túnel activo
            if not tun[i] and vr[i] < vc:
                can_long  = lz_i < -z_en and (in_equil or in_bull_drift)
                can_short = lz_i >  z_en and (in_equil or in_bear_drift)
                if can_long:
                    state = 1
                elif can_short:
                    state = -1
        elif state == 1:  # LONG
            sl_hit   = lz_i < -(z_en + z_sl)
            exit_hit = lz_i > -z_ex
            # Salir si: SL, recuperación, túnel, o drift cambió a bajista
            if sl_hit or exit_hit or tun[i] or in_bear_drift:
                state = 0
        else:             # SHORT
            sl_hit   = lz_i >  (z_en + z_sl)
            exit_hit = lz_i <   z_ex
            if sl_hit or exit_hit or tun[i] or in_bull_drift:
                state = 0

        sigs[i] = state

    return pd.Series(sigs, index=df.index)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Simulador de PnL consciente de FLAT (propio de mean reversion)
# ══════════════════════════════════════════════════════════════════════════════

def sim_flat_aware(prices: np.ndarray, states: np.ndarray, fee: float = FEE) -> dict:
    """
    Simulador que respeta el estado FLAT.

    Lógica:
    - Transición a→b donde a≠b y b≠0: abrir posición b, posiblemente cerrar a primero
    - Transición a→0: cerrar posición (exit a FLAT)
    - Estado continuo sin cambio: mantener posición (hold)

    Esto es correcto para mean reversion: entrada en extremo, salida en media o SL.
    """
    n        = len(prices)
    pnl      = 0.0
    wins     = 0
    losses   = 0
    n_trades = 0
    in_pos   = 0
    entry    = 0.0

    for i in range(n):
        new_state = int(states[i])
        px        = float(prices[i])

        if in_pos == new_state:
            continue  # hold sin cambio

        if in_pos != 0:
            # Cerrar posición actual
            exit_px   = px * (1 - fee) if in_pos == 1 else px * (1 + fee)
            ret       = in_pos * (exit_px - entry) / entry
            trade_pnl = ret * POSITION_SZ
            pnl      += trade_pnl
            n_trades += 1
            wins     += int(trade_pnl > 0)
            losses   += int(trade_pnl <= 0)
            in_pos    = 0

        if new_state != 0:
            # Abrir nueva posición
            in_pos = new_state
            entry  = px * (1 + fee) if new_state == 1 else px * (1 - fee)

    # Mark-to-market final
    if in_pos != 0:
        exit_px   = prices[-1] * (1 - fee if in_pos == 1 else 1 + fee)
        ret       = in_pos * (exit_px - entry) / entry
        trade_pnl = ret * POSITION_SZ
        pnl      += trade_pnl
        n_trades += 1
        wins     += int(trade_pnl > 0)
        losses   += int(trade_pnl <= 0)

    wr = wins / n_trades if n_trades > 0 else 0.0
    return {
        "pnl"     : round(pnl, 2),
        "n_trades": n_trades,
        "win_rate": round(wr * 100, 1),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. Evaluación por splits
# ══════════════════════════════════════════════════════════════════════════════

def eval_splits(df: pd.DataFrame, states: pd.Series) -> dict:
    """Evalúa PnL en VAL / TEST / RECENT con simulador flat-aware."""
    ts           = df["timestamp"]
    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    masks = {
        "val"   : (ts >= TRAIN_END) & (ts <= VAL_END),
        "test"  : (ts > VAL_END)   & (ts <= TEST_END),
        "recent": ts >= recent_start,
    }
    out = {}
    for name, mask in masks.items():
        sub_df  = df[mask]
        sub_st  = states[mask]
        if len(sub_df) < 10:
            out[name] = {"pnl": 0.0, "n_trades": 0, "win_rate": 0.0}
        else:
            out[name] = sim_flat_aware(sub_df["close"].values, sub_st.values)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 6. Ablación: Bollinger Bands clásico (Gaussiano)
# ══════════════════════════════════════════════════════════════════════════════

def bollinger_stateful(df: pd.DataFrame, window: int = 144,
                       z_entry: float = 1.3, z_exit: float = 0.3,
                       z_sl: float = 1.5) -> dict:
    """
    Señal BB clásica (Gaussiana) con mismo autómata de estados.
    Ablación: cuánto aporta la calibración Laplace vs Gaussiana.
    """
    c    = df["close"]
    x0   = c.ewm(span=window, min_periods=window // 4).mean()
    sig_std = c.rolling(window, min_periods=window // 4).std().clip(lower=1e-6)
    gz   = (c - x0) / sig_std   # Gaussian z-score

    lz  = gz.values
    n   = len(lz)
    sigs = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        lz_i = lz[i]
        if not np.isfinite(lz_i):
            sigs[i] = state; continue
        if state == 0:
            if lz_i < -z_entry: state = 1
            elif lz_i > z_entry: state = -1
        elif state == 1:
            if lz_i < -(z_entry + z_sl) or lz_i > -z_exit: state = 0
        else:
            if lz_i > (z_entry + z_sl) or lz_i < z_exit:  state = 0
        sigs[i] = state

    st_series = pd.Series(sigs, index=df.index)
    return eval_splits(df, st_series)


# ══════════════════════════════════════════════════════════════════════════════
# 7. Grid search
# ══════════════════════════════════════════════════════════════════════════════

def _select_score(splits: dict) -> float:
    """
    Criterio forward_prod: PnL * sqrt(n_trades) en VAL, penaliza negativo.
    Mismo criterio que el agente multi usa para selección.
    """
    v = splits["val"]
    if v["n_trades"] < 5:
        return -9999.0
    base = v["pnl"] * math.sqrt(max(v["n_trades"], 1))
    if v["pnl"] < 0:
        base -= abs(v["pnl"]) * 2
    return base


def grid_search(df_raw: pd.DataFrame) -> list[dict]:
    keys   = list(GRID.keys())
    values = list(GRID.values())
    total  = math.prod(len(v) for v in values)
    print(f"\nGrid search: {total} combinaciones...")

    rows   = []
    best_s = -1e9

    for i, combo in enumerate(product(*values)):
        p = dict(zip(keys, combo))
        p["tunnel_bars"] = DEFAULTS["tunnel_bars"]

        df_feat = quantum_features(df_raw, p)
        states  = quantum_signal_stateful(df_feat, p)
        splits  = eval_splits(df_feat, states)
        score   = _select_score(splits)

        row = {
            "score"      : round(score, 2),
            **{k: p[k] for k in GRID.keys()},
            "val_n"   : splits["val"]["n_trades"],
            "val_wr"  : splits["val"]["win_rate"],
            "val_pnl" : splits["val"]["pnl"],
            "test_n"  : splits["test"]["n_trades"],
            "test_wr" : splits["test"]["win_rate"],
            "test_pnl": splits["test"]["pnl"],
            "rec_n"   : splits["recent"]["n_trades"],
            "rec_wr"  : splits["recent"]["win_rate"],
            "rec_pnl" : splits["recent"]["pnl"],
        }
        rows.append(row)

        if score > best_s:
            best_s = score

        if (i + 1) % 50 == 0 or (i + 1) == total:
            best_row = max(rows, key=lambda x: x["score"])
            print(f"  [{i+1:>4}/{total}]  best_score={best_s:.1f}  "
                  f"(TEST={best_row['test_pnl']:+.2f}  RECENT={best_row['rec_pnl']:+.2f})")

    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# 8. Diagnóstico de features
# ══════════════════════════════════════════════════════════════════════════════

def print_diagnostics(df_feat: pd.DataFrame, states: pd.Series):
    ts           = df_feat["timestamp"]
    test_mask    = (ts > VAL_END) & (ts <= TEST_END)
    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    rec_mask     = ts >= recent_start

    print("\n--- DIAGNÓSTICO DE FEATURES (período TEST) ---")
    for col in ["lz_price", "lz_ret", "survival", "V_qho", "vol_ratio", "quantum_drift"]:
        sub = df_feat.loc[test_mask, col].dropna()
        if not len(sub): continue
        print(f"  {col:16s}: mean={sub.mean():+.3f}  std={sub.std():.3f}"
              f"  p5={sub.quantile(0.05):+.3f}  p95={sub.quantile(0.95):+.3f}")

    for mask, name in [(test_mask, "TEST"), (rec_mask, "RECENT")]:
        sub  = df_feat[mask]
        buy  = (sub["lz_price"] < -DEFAULTS["z_entry"]).mean() * 100
        sell = (sub["lz_price"] >  DEFAULTS["z_entry"]).mean() * 100
        tun  = sub["in_tunnel"].mean() * 100
        dr_b = (sub["quantum_drift"] > DEFAULTS["drift_thr"]).mean() * 100
        dr_s = (sub["quantum_drift"] < -DEFAULTS["drift_thr"]).mean() * 100
        print(f"  {name}: entry-buy={buy:.1f}%  entry-sell={sell:.1f}%  "
              f"in_tunnel={tun:.1f}%  drift_bull={dr_b:.1f}%  drift_bear={dr_s:.1f}%")

    # Correlación Laplace-z vs Gaussian-z (ablación)
    test_sub = df_feat[test_mask].dropna(subset=["lz_price"])
    x0_col   = test_sub["x0"]
    sig_std  = test_sub["close"].rolling(DEFAULTS["w_equil"]).std()
    gauss_z  = (test_sub["close"] - x0_col) / (sig_std.reindex(test_sub.index) + 1e-10)
    corr     = gauss_z.corr(test_sub["lz_price"])
    print(f"\n  Correlación Laplace-z vs Gaussian-z (TEST): {corr:.4f}")
    print(f"  (< 0.95 indica que los signals difieren en timing)")


# ══════════════════════════════════════════════════════════════════════════════
# 9. Tabla de resultados
# ══════════════════════════════════════════════════════════════════════════════

def print_table(rows: list[dict], n: int = 15):
    sep = "-" * 122
    hdr = (f"{'#':>3}  {'weq':>5} {'wlap':>5} "
           f"{'zen':>5} {'zex':>4} {'zsl':>4} {'vc':>4} {'dr':>4}  "
           f"{'VAL_n':>5} {'VAL_WR':>6} {'VAL_PnL':>8}  "
           f"{'TEST_n':>6} {'TEST_WR':>7} {'TEST_PnL':>9}  "
           f"{'REC_n':>5} {'REC_WR':>6} {'REC_PnL':>8}  score")
    print("\n" + hdr)
    print(sep)
    for i, r in enumerate(rows[:n]):
        print(f"{i+1:>3}  {r['w_equil']:>5} {r['w_laplace']:>5} "
              f"{r['z_entry']:>5.1f} {r['z_exit']:>4.1f} {r['z_sl']:>4.1f} "
              f"{r['vol_cap']:>4.1f} {r['drift_thr']:>4.1f}  "
              f"{r['val_n']:>5} {r['val_wr']:>6.1f}% {r['val_pnl']:>+8.2f}  "
              f"{r['test_n']:>6} {r['test_wr']:>7.1f}% {r['test_pnl']:>+9.2f}  "
              f"{r['rec_n']:>5} {r['rec_wr']:>6.1f}% {r['rec_pnl']:>+8.2f}  "
              f"{r['score']:>+8.1f}")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# 10. Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("QUANTUM SIGNAL — Fokker-Planck / Schrödinger")
    print("Calibración Laplace para mean reversion en SOLUSDT 5min")
    print("=" * 65)

    print(f"\nDatos: {DATA_SOL.name}")
    df_raw = load_data()
    print(f"  Filas: {len(df_raw):,}  |  "
          f"{df_raw['timestamp'].iloc[0]} → {df_raw['timestamp'].iloc[-1]}")

    # ── Evaluación con defaults ────────────────────────────────────────────────
    print("\n--- DEFAULTS ---")
    p0      = {**DEFAULTS}
    df0     = quantum_features(df_raw, p0)
    states0 = quantum_signal_stateful(df0, p0)
    s0      = eval_splits(df0, states0)

    print_diagnostics(df0, states0)

    print(f"\n  VAL   : n={s0['val']['n_trades']:4d}  "
          f"WR={s0['val']['win_rate']:5.1f}%  PnL={s0['val']['pnl']:+.2f}")
    print(f"  TEST  : n={s0['test']['n_trades']:4d}  "
          f"WR={s0['test']['win_rate']:5.1f}%  PnL={s0['test']['pnl']:+.2f}")
    print(f"  RECENT: n={s0['recent']['n_trades']:4d}  "
          f"WR={s0['recent']['win_rate']:5.1f}%  PnL={s0['recent']['pnl']:+.2f}")

    # ── Ablación: BB clásico vs Quantum (Laplace) ─────────────────────────────
    print("\n--- ABLACIÓN: Bollinger Bands Clásico (Gaussiano, misma lógica) ---")
    bb = bollinger_stateful(df_raw, window=DEFAULTS["w_equil"],
                            z_entry=DEFAULTS["z_entry"],
                            z_exit=DEFAULTS["z_exit"],
                            z_sl=DEFAULTS["z_sl"])
    print(f"  BB TEST  : n={bb['test']['n_trades']:4d}  "
          f"WR={bb['test']['win_rate']:5.1f}%  PnL={bb['test']['pnl']:+.2f}")
    print(f"  BB RECENT: n={bb['recent']['n_trades']:4d}  "
          f"WR={bb['recent']['win_rate']:5.1f}%  PnL={bb['recent']['pnl']:+.2f}")

    # ── Grid search ───────────────────────────────────────────────────────────
    results = grid_search(df_raw)
    print_table(results, n=15)

    # ── Comparación ───────────────────────────────────────────────────────────
    best = results[0]
    bb_best = bollinger_stateful(df_raw,
                                  window=best["w_equil"],
                                  z_entry=best["z_entry"],
                                  z_exit=best["z_exit"],
                                  z_sl=best["z_sl"])

    print("\n--- COMPARACIÓN CON BASELINES ---")
    for name, b in BASELINES.items():
        print(f"  {name:22s}: TEST n={b['test_n']:3d}  "
              f"WR={b['test_wr']:5.1f}%  PnL={b['test_pnl']:+.2f}")

    print(f"\n  quantum (best, Laplace) : TEST n={best['test_n']:3d}  "
          f"WR={best['test_wr']:5.1f}%  PnL={best['test_pnl']:+.2f}  "
          f"RECENT={best['rec_pnl']:+.2f}")
    print(f"  BB ablación (Gaussiana)  : TEST n={bb_best['test']['n_trades']:3d}  "
          f"WR={bb_best['test']['win_rate']:5.1f}%  PnL={bb_best['test']['pnl']:+.2f}  "
          f"RECENT={bb_best['recent']['pnl']:+.2f}")

    delta_bb   = best["test_pnl"] - bb_best["test"]["pnl"]
    delta_prod = best["test_pnl"] - BASELINES["v8f4_mfe70 (prod)"]["test_pnl"]
    print(f"\n  Δ PnL quantum vs BB   : {delta_bb:+.2f}  (ganancia por calibración Laplace)")
    print(f"  Δ PnL quantum vs prod : {delta_prod:+.2f}  (gap a superar con ML)")

    # ── Guardar ───────────────────────────────────────────────────────────────
    out_path = OUT_DIR / "grid_results.json"
    with open(out_path, "w") as f:
        json.dump(results[:100], f, indent=2)
    print(f"\nResultados guardados: {out_path}")

    # ── Top 5 ─────────────────────────────────────────────────────────────────
    print("\n--- TOP 5 PARA RESEARCH NOTES ---")
    for i, r in enumerate(results[:5]):
        w_trend_days = r.get("w_trend", DEFAULTS["w_trend"]) // 288
        print(f"  [{i+1}] w_equil={r['w_equil']}  w_laplace={r['w_laplace']}  "
              f"z_entry={r['z_entry']}  z_exit={r['z_exit']}  z_sl={r['z_sl']}  "
              f"vol_cap={r['vol_cap']}  drift_thr={r.get('drift_thr', DEFAULTS['drift_thr'])}  "
              f"w_trend={w_trend_days}d")
        print(f"      VAL : n={r['val_n']:3d}  WR={r['val_wr']:5.1f}%  PnL={r['val_pnl']:+.2f}")
        print(f"      TEST: n={r['test_n']:3d}  WR={r['test_wr']:5.1f}%  PnL={r['test_pnl']:+.2f}  "
              f"| RECENT: n={r['rec_n']:3d}  PnL={r['rec_pnl']:+.2f}")

    return results


if __name__ == "__main__":
    main()
