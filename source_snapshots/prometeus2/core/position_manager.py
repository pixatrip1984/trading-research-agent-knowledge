"""
DeterministicPositionManager — Gestión de posición abierta sin LLM.

Acciones por orden de prioridad:
  1. EMA reversal  — salida si EMA8 cruza EMA21 contra la posición
  2. ATR Trailing Stop — sube/baja el SL mecánicamente (nunca al revés)
  3. HOLD
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class PositionAction:
    action: str       # "HOLD" | "TRAIL_SL" | "CLOSE"
    new_sl: float = 0.0
    reason: str  = ""
    source: str  = "hold"


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """ATR de Wilder sobre las últimas `period` velas."""
    if len(df) < period + 1:
        return 0.0
    high  = df["high"]
    low   = df["low"]
    close = df["close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - close).abs(),
        (low  - close).abs(),
    ], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])


def _ema_crossed_against(df: pd.DataFrame, side: str, lookback: int = 3) -> bool:
    """True si EMA8 cruzó EMA21 contra la posición en las últimas `lookback` velas."""
    if len(df) < 30:
        return False
    diff = _ema(df["close"], 8) - _ema(df["close"], 21)
    recent = diff.iloc[-(lookback + 1):]
    for i in range(len(recent) - 1):
        prev, curr = recent.iloc[i], recent.iloc[i + 1]
        if side == "Buy"  and prev >= 0 and curr < 0:
            return True
        if side == "Sell" and prev <= 0 and curr > 0:
            return True
    return False


class DeterministicPositionManager:
    """
    Evalúa una posición abierta en cada vela y decide la acción.

    Args:
        atr_period      ATR period (default 14)
        atr_multiplier  Multiplicador ATR para el trailing stop (default 1.2)
        trail_min_roi   ROI % sobre margen para activar trailing (default 0.5)
        ema_min_roi     ROI % para activar salida EMA (default 0.3)
    """

    def __init__(
        self,
        atr_period:     int   = 14,
        atr_multiplier: float = 1.2,
        trail_min_roi:  float = 0.5,
        ema_min_roi:    float = 0.3,
    ):
        self.atr_period     = atr_period
        self.atr_multiplier = atr_multiplier
        self.trail_min_roi  = trail_min_roi
        self.ema_min_roi    = ema_min_roi

    def evaluate(
        self,
        df:            pd.DataFrame,   # OHLCV ordenado, ≥ 50 velas
        side:          str,            # "Buy" | "Sell"
        current_price: float,
        current_sl:    float,
        pnl_pct:       float,          # ROI % sobre margen (p.ej. 2.5 = 2.5%)
    ) -> PositionAction:
        if df is None or len(df) < 20:
            return PositionAction(action="HOLD", reason="Datos insuficientes")

        # ── 1. EMA Reversal ───────────────────────────────────────────────────
        if pnl_pct >= self.ema_min_roi:
            try:
                if _ema_crossed_against(df, side):
                    return PositionAction(
                        action="CLOSE",
                        reason=f"EMA8 cruzó EMA21 contra {side} · ROI {pnl_pct:+.2f}%",
                        source="ema_reversal",
                    )
            except Exception as e:
                log.warning(f"[PosManager] EMA error: {e}")

        # ── 2. ATR Trailing Stop ──────────────────────────────────────────────
        if pnl_pct >= self.trail_min_roi and current_sl > 0:
            try:
                atr_val = _compute_atr(df, self.atr_period)
                if atr_val > 0:
                    if side == "Buy":
                        new_sl = round(current_price - self.atr_multiplier * atr_val, 6)
                        if new_sl > current_sl:
                            return PositionAction(
                                action="TRAIL_SL",
                                new_sl=new_sl,
                                reason=(
                                    f"Trailing LONG: {current_sl:.4f} → {new_sl:.4f} "
                                    f"(price={current_price:.4f} - {self.atr_multiplier}×ATR={atr_val:.4f}) "
                                    f"· ROI {pnl_pct:+.2f}%"
                                ),
                                source="atr_trail",
                            )
                    else:
                        new_sl = round(current_price + self.atr_multiplier * atr_val, 6)
                        if new_sl < current_sl:
                            return PositionAction(
                                action="TRAIL_SL",
                                new_sl=new_sl,
                                reason=(
                                    f"Trailing SHORT: {current_sl:.4f} → {new_sl:.4f} "
                                    f"(price={current_price:.4f} + {self.atr_multiplier}×ATR={atr_val:.4f}) "
                                    f"· ROI {pnl_pct:+.2f}%"
                                ),
                                source="atr_trail",
                            )
            except Exception as e:
                log.warning(f"[PosManager] ATR trail error: {e}")

        # ── 3. HOLD ───────────────────────────────────────────────────────────
        return PositionAction(action="HOLD", reason=f"Sin cambio · ROI {pnl_pct:+.2f}%")
