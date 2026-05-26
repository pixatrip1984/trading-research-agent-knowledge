"""
Motor de backtesting para estrategias de grid bot.

Simula fills de órdenes limit sobre barras OHLCV:
  - Buy limit en P → fill cuando low[t] <= P
  - Sell limit en P → fill cuando high[t] >= P
  - Fill al precio de la orden (sin slippage)

PnL = cash + inventory × close  (mark-to-market continuo)
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class GridParams:
    n_levels: int   = 5      # niveles de grid en cada lado
    atr_period: int = 48     # barras para ATR (48×5m = 4h)
    atr_mult: float = 1.0    # spacing = ATR × atr_mult
    lot_size: float = 1.0    # unidades por orden
    max_inventory: float = 5.0        # unidades máximas long/short
    rebalance_threshold: float = 0.5  # fracción del half-width


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int) -> np.ndarray:
    prev_close = np.concatenate([[close[0]], close[:-1]])
    tr  = np.maximum(high - low,
          np.maximum(np.abs(high - prev_close),
                     np.abs(low  - prev_close)))
    atr = np.zeros(len(tr), dtype=np.float64)
    atr[period - 1] = tr[:period].mean()
    alpha = 1.0 / period
    for i in range(period, len(tr)):
        atr[i] = atr[i - 1] * (1 - alpha) + tr[i] * alpha
    return atr


def _init_grid(center: float, spacing: float, n_levels: int) -> dict:
    orders = {}
    for k in range(1, n_levels + 1):
        orders[round(center - k * spacing, 8)] = "buy"
        orders[round(center + k * spacing, 8)] = "sell"
    return orders


def run_backtest(df: pd.DataFrame, params: GridParams) -> dict:
    """
    Ejecuta backtest sobre df con columnas: open, high, low, close.
    Retorna dict con equity, PnL, Sharpe, max_drawdown, n_trades.
    """
    n = len(df)
    if n < params.atr_period + 10:
        return _empty_result(n)

    close = df["close"].values.astype(np.float64)
    high  = df["high"].values.astype(np.float64)
    low   = df["low"].values.astype(np.float64)

    atr = compute_atr(high, low, close, params.atr_period)

    cash      = 0.0
    inventory = 0.0
    equity    = np.zeros(n, dtype=np.float64)
    n_buy     = 0
    n_sell    = 0

    start = params.atr_period
    grid_center = close[start]
    spacing = max(atr[start] * params.atr_mult, close[start] * 0.001)
    orders  = _init_grid(grid_center, spacing, params.n_levels)

    for i in range(start + 1, n):
        bar_low   = low[i]
        bar_high  = high[i]
        bar_close = close[i]

        # Detectar fills (iterar sobre copia para poder modificar)
        to_fill = [(p, s) for p, s in orders.items()
                   if (s == "buy"  and bar_low  <= p) or
                      (s == "sell" and bar_high >= p)]

        for price, side in to_fill:
            if price not in orders:
                continue
            del orders[price]

            if side == "buy" and inventory < params.max_inventory:
                cash      -= price * params.lot_size
                inventory += params.lot_size
                n_buy     += 1
                counter    = round(price + spacing, 8)
                if counter not in orders:
                    orders[counter] = "sell"

            elif side == "sell" and inventory > -params.max_inventory:
                cash      += price * params.lot_size
                inventory -= params.lot_size
                n_sell    += 1
                counter    = round(price - spacing, 8)
                if counter not in orders:
                    orders[counter] = "buy"

        # Rebalanceo si precio se aleja del centro
        half_width = params.n_levels * spacing
        if half_width > 0 and abs(bar_close - grid_center) > params.rebalance_threshold * half_width:
            grid_center = bar_close
            spacing     = max(atr[i] * params.atr_mult, bar_close * 0.001)
            orders      = _init_grid(grid_center, spacing, params.n_levels)

        equity[i] = cash + inventory * bar_close

    # Métricas
    eq   = equity[start:]
    pnl  = float(eq[-1])
    bars_per_day = 288
    daily_eq = eq[::bars_per_day]
    daily_ret = np.diff(daily_eq)

    sharpe = 0.0
    if len(daily_ret) > 1 and daily_ret.std() > 1e-9:
        sharpe = daily_ret.mean() / daily_ret.std() * math.sqrt(365)

    peak   = np.maximum.accumulate(eq)
    max_dd = float((eq - peak).min())

    return {
        "total_pnl":    round(pnl, 4),
        "n_trades":     n_buy + n_sell,
        "n_buy":        n_buy,
        "n_sell":       n_sell,
        "n_cycles":     min(n_buy, n_sell),
        "sharpe":       round(sharpe, 3),
        "max_drawdown": round(max_dd, 4),
        "equity":       equity,
    }


def _empty_result(n):
    return {"total_pnl": 0.0, "n_trades": 0, "n_buy": 0, "n_sell": 0,
            "n_cycles": 0, "sharpe": 0.0, "max_drawdown": 0.0,
            "equity": np.zeros(n)}
