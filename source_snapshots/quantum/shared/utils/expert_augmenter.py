"""
Expert Augmenter — Augmentación estricta y determinista del experto.

PROBLEMA (v4d):
  Generar K versiones con muestreo aleatorio produce el mismo bar t con
  etiqueta SELL en versión 1 y HOLD en versión 3. Los gradientes se cancelan
  y el modelo no puede converger.

PRINCIPIO CORRECTO:
  Una barra vecina t' recibe la misma etiqueta que el experto en t_exp
  si y solo si las siguientes condiciones se cumplen TODAS:

    1. PRECIO OBJETIVO ALCANZABLE:
       El precio objetivo del experto — close[t_exp] × (1±X) — es
       alcanzable desde t' dentro de N_FORWARD barras (verificable
       directamente en el OHLCV histórico).

    2. RETORNO NETO POSITIVO:
       El retorno desde close[t'] hasta ese precio objetivo, descontadas
       las comisiones (2 × FEE_TAKER × POSITION_SIZE), es ≥ min_pnl_usd.

    3. SIN CONFLICTO:
       t' no está también dentro del radio de un experto en dirección contraria.
       Si hay señales BUY y SELL cercanas, t' queda como HOLD (ambiguo).

  Este criterio es DETERMINISTA: no depende de sorteos ni semillas.
  El resultado es UN solo array de etiquetas sin contradicciones.

RESULTADO:
  augment_expert_strict() → np.ndarray con etiquetas enriquecidas y consistentes.
  Puede llamarse también augment_expert() para compatibilidad con el pipeline
  anterior (devuelve lista de 1 elemento: el array aumentado).
"""

import numpy as np
import pandas as pd
from typing import List


# ============================================================
# Funciones base
# ============================================================

def compute_expert_labels(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    N_FORWARD: int,
    X_THRESHOLD: float,
) -> np.ndarray:
    """Etiquetas del experto original usando criterio triple-barrier."""
    N      = len(close)
    action = np.full(N, "HOLD", dtype=object)
    for t in range(N - N_FORWARD):
        c  = close[t]
        u  = c * (1 + X_THRESHOLD)
        l  = c * (1 - X_THRESHOLD)
        fh = high[t + 1 : t + 1 + N_FORWARD]
        fl = low[t + 1 : t + 1 + N_FORWARD]
        fu = np.where(fh >= u)[0]
        fd = np.where(fl <= l)[0]
        first_u = fu[0] if len(fu) > 0 else N_FORWARD + 1
        first_d = fd[0] if len(fd) > 0 else N_FORWARD + 1
        if first_u < first_d:
            action[t] = "BUY"
        elif first_d < first_u:
            action[t] = "SELL"
    return action


# ============================================================
# Augmentación estricta (API pública)
# ============================================================

def augment_expert_strict(
    df: pd.DataFrame,
    N_FORWARD: int      = 24,
    X_THRESHOLD: float  = 0.0090,
    FEE_TAKER: float    = 0.00055,
    POSITION_SIZE: float= 120.0,
    radius: int         = 4,
    min_pnl_usd: float  = 0.20,
    n_fast_verify: int  = 0,
) -> np.ndarray:
    """
    Genera UN array de etiquetas aumentado, estricto y sin contradicciones.

    Algoritmo determinista:
      Para cada bar HOLD en t', si existe un experto en t_exp ∈ [t'±radius]:
        - Calcula el precio objetivo de ese experto: price_target
        - Verifica que price_target sea alcanzable desde t' en N_FORWARD barras
          (o en n_fast_verify barras si n_fast_verify > 0, para entradas de timing rápido)
        - Verifica que el retorno neto (desde close[t'] a price_target) ≥ min_pnl_usd
        - Si hay dos expertos en dirección contraria cerca → mantiene HOLD (conflicto)
      De lo contrario: mantiene la etiqueta original.

    n_fast_verify=0: usar N_FORWARD completo para verificar alcanzabilidad.
    n_fast_verify>0: verificar solo en las primeras n_fast_verify barras (criterio de timing rápido).

    Sin aleatoriedad. Sin K versiones. Sin contradicciones.

    Returns:
        np.ndarray dtype=object ("BUY"/"SELL"/"HOLD"), mismo tamaño que df.
    """
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    N     = len(df)

    fee_per_trade = 2.0 * FEE_TAKER * POSITION_SIZE

    # ── 1. Etiquetas originales ──────────────────────────────────────────────
    action_orig = compute_expert_labels(close, high, low, N_FORWARD, X_THRESHOLD)
    expert_ts   = np.where(action_orig != "HOLD")[0]

    # Índice rápido: set de posiciones de expertos
    expert_set  = set(expert_ts.tolist())

    # ── 2. Para cada bar HOLD, decidir si es variante válida ─────────────────
    augmented = action_orig.copy()

    # Agrupar expertos en BUY/SELL para detectar conflictos rápido
    buy_set  = set(int(t) for t in expert_ts if action_orig[t] == "BUY")
    sell_set = set(int(t) for t in expert_ts if action_orig[t] == "SELL")

    n_added_buy = 0
    n_added_sell = 0
    n_conflict   = 0

    hold_ts = np.where(action_orig == "HOLD")[0]

    for t_alt in hold_ts:
        if t_alt + N_FORWARD >= N:
            continue

        t_lo = max(0, t_alt - radius)
        t_hi = min(N - 1, t_alt + radius)

        # Expertos vecinos en cada dirección
        buy_neighbors  = [t for t in range(t_lo, t_hi + 1) if t in buy_set]
        sell_neighbors = [t for t in range(t_lo, t_hi + 1) if t in sell_set]

        has_buy  = len(buy_neighbors) > 0
        has_sell = len(sell_neighbors) > 0

        if has_buy and has_sell:
            # Conflicto: expertos en ambas direcciones → HOLD
            n_conflict += 1
            continue

        if not has_buy and not has_sell:
            continue  # no hay experto cercano

        # ── Determinar dirección y precio objetivo ────────────────────────
        verify_window = n_fast_verify if n_fast_verify > 0 else N_FORWARD
        if has_buy:
            side = "BUY"
            # Precio objetivo del experto más cercano
            t_exp    = min(buy_neighbors, key=lambda t: abs(t - t_alt))
            price_target = close[t_exp] * (1.0 + X_THRESHOLD)
            # ¿Es alcanzable desde t_alt en verify_window barras?
            reachable = np.any(high[t_alt + 1 : t_alt + verify_window + 1] >= price_target)
            if not reachable:
                continue
            # Retorno neto
            pnl = (price_target - close[t_alt]) / close[t_alt] * POSITION_SIZE - fee_per_trade

        else:  # has_sell
            side = "SELL"
            t_exp    = min(sell_neighbors, key=lambda t: abs(t - t_alt))
            price_target = close[t_exp] * (1.0 - X_THRESHOLD)
            reachable = np.any(low[t_alt + 1 : t_alt + verify_window + 1] <= price_target)
            if not reachable:
                continue
            pnl = (close[t_alt] - price_target) / close[t_alt] * POSITION_SIZE - fee_per_trade

        if pnl < min_pnl_usd:
            continue

        # ── Asignar etiqueta ──────────────────────────────────────────────
        augmented[t_alt] = side
        if side == "BUY":
            n_added_buy  += 1
        else:
            n_added_sell += 1

    # ── 3. Resumen ───────────────────────────────────────────────────────────
    n_orig = len(expert_ts)
    n_added = n_added_buy + n_added_sell
    print(f"  Experto original : {n_orig:>6,}  "
          f"(BUY={np.sum(action_orig=='BUY'):,}  SELL={np.sum(action_orig=='SELL'):,})")
    print(f"  Variantes válidas: {n_added:>6,}  "
          f"(BUY={n_added_buy:,}  SELL={n_added_sell:,}  conflictos_excluidos={n_conflict:,})")
    print(f"  Enriquecimiento  : +{100*n_added/max(1,n_orig):.1f}% señales  "
          f"({100*(n_orig+n_added)/N:.1f}% del total de barras)")
    print(f"  Consistencia     : UN solo dataset determinista — sin contradicciones")

    return augmented


# ============================================================
# Alias de compatibilidad (devuelve lista con 1 elemento)
# ============================================================

def augment_expert(
    df: pd.DataFrame,
    N_FORWARD: int      = 24,
    X_THRESHOLD: float  = 0.0090,
    FEE_TAKER: float    = 0.00055,
    POSITION_SIZE: float= 120.0,
    radius: int         = 4,
    min_pnl_usd: float  = 0.20,
    # Parámetros de la API antigua ignorados (ya no tienen efecto):
    n_versions: int     = 1,
    seed: int           = 42,
) -> List[np.ndarray]:
    """
    Wrapper de compatibilidad. Devuelve lista de 1 elemento: el dataset aumentado.
    n_versions y seed se ignoran (la nueva lógica es determinista).
    """
    if n_versions > 1:
        print(f"  [AVISO] n_versions={n_versions} ignorado: "
              f"augmentación ahora es determinista (1 dataset sin contradicciones)")
    result = augment_expert_strict(
        df, N_FORWARD, X_THRESHOLD, FEE_TAKER, POSITION_SIZE, radius, min_pnl_usd
    )
    return [result]
