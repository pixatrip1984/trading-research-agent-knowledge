"""
profit_engine.py — Progressive Profit Lock (PPL) con tarifas Bybit reales.

El PPL gestiona el SL dinámicamente en cuatro fases irreversibles:

  Fase 0 · Inicial        SL = entry - ATR×SL_MULT  (sin protección extra)
  Fase 1 · Break-even     SL sube al precio exacto que cubre las tarifas
  Fase 2 · Micro-ganancia SL garantiza un mínimo neto positivo configurable
  Fase 3 · Crecimiento    ATR trailing activo (multiplicador amplio)
  Fase 4 · Extensión      ATR trailing ajustado (multiplicador estrecho)

Las transiciones son inmediatas y el SL nunca retrocede.

Tarifas Bybit perpetuos USDT (2025):
  Maker (limit order):  0.0550%
  Taker (market order): 0.0200%
  Round-trip conservador (maker-in / taker-out): 0.0750% del nocional
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# ── Tarifas ───────────────────────────────────────────────────────────────────

MAKER_RATE: float = 0.000550   # 0.0550%
TAKER_RATE: float = 0.000200   # 0.0200%


@dataclass
class FeeModel:
    """
    Modelo de tarifas configurable por tipo de orden.

    Por defecto usa la combinación más conservadora (y más común en producción):
      · Entrada con orden límite → Maker
      · Salida con orden mercado → Taker
    """
    entry_type: Literal["maker", "taker"] = "maker"
    exit_type:  Literal["maker", "taker"] = "taker"

    @property
    def entry_rate(self) -> float:
        return MAKER_RATE if self.entry_type == "maker" else TAKER_RATE

    @property
    def exit_rate(self) -> float:
        return MAKER_RATE if self.exit_type == "maker" else TAKER_RATE

    @property
    def round_trip_rate(self) -> float:
        """Fracción del nocional consumida en un round-trip completo."""
        return self.entry_rate + self.exit_rate

    def breakeven_roi_pct(self, leverage: int) -> float:
        """
        ROI mínimo sobre margen (%) para cubrir exactamente las tarifas.
        Con 5x leverage y round-trip 0.075%: break-even = 0.375% ROI margen.
        """
        return self.round_trip_rate * leverage * 100.0

    def fees_usdt(self, notional: float) -> float:
        """Tarifas totales en USDT para un round-trip dado el nocional."""
        return notional * self.round_trip_rate

    def net_pnl(
        self,
        entry:      float,
        exit_price: float,
        qty:        float,
        side:       Literal["Buy", "Sell"],
    ) -> float:
        """PnL neto en USDT descontando tarifas (sin apalancamiento implícito)."""
        gross = (
            (exit_price - entry) * qty if side == "Buy"
            else (entry - exit_price) * qty
        )
        fees = entry * qty * self.entry_rate + exit_price * qty * self.exit_rate
        return gross - fees


# ── Configuración del PPL ─────────────────────────────────────────────────────

@dataclass
class PPLConfig:
    """
    Umbrales de ROI adicionales sobre el break-even para cada fase del PPL.

    Ejemplo con break-even = 0.375%, leverage=5:
      · Fase 1 activa a 0.375%  → SL a break-even
      · Fase 2 activa a 0.575%  → SL garantiza +0.15% neto
      · Fase 3 activa a 1.375%  → trailing ATR×1.2
      · Fase 4 activa a 3.875%  → trailing ATR×0.5
    """
    # ROI extra sobre break-even para activar cada fase (% margen)
    phase2_extra: float = 0.20   # micro-profit lock
    phase3_extra: float = 1.00   # trailing amplio
    phase4_extra: float = 3.50   # trailing ajustado

    # Ganancia neta mínima asegurada en fase 2 (% ROI sobre margen)
    phase2_lock_roi: float = 0.15

    # Multiplicadores ATR para TP y SL iniciales
    tp_atr:   float = 1.5
    sl_atr:   float = 0.8

    # Multiplicadores ATR para trailing (fases 3 y 4)
    trail3_atr: float = 1.2
    trail4_atr: float = 0.5


# ── Acción de salida ──────────────────────────────────────────────────────────

@dataclass
class ProfitAction:
    action:    str               # "HOLD" | "TRAIL_SL"
    new_sl:    float | None = None
    new_phase: int          = 0
    reason:    str          = ""
    source:    str          = "ppl"


# ── Motor PPL ─────────────────────────────────────────────────────────────────

class ProfitEngine:
    """
    Gestiona el SL dinámicamente con Progressive Profit Lock.

    Diseñado para ser llamado en cada tick o cierre de vela:
        action = engine.evaluate(price, atr, entry, side, current_sl, phase, roi)
        if action.action == "TRAIL_SL":
            update_stop_loss(action.new_sl)
            phase = action.new_phase
    """

    def __init__(
        self,
        fee_model:  FeeModel  | None = None,
        leverage:   int              = 5,
        ppl_config: PPLConfig | None = None,
    ):
        self.fees      = fee_model or FeeModel()
        self.leverage  = leverage
        self.cfg       = ppl_config or PPLConfig()

    # ── API pública ───────────────────────────────────────────────────────────

    def breakeven_roi(self) -> float:
        """ROI % sobre margen necesario para cubrir las tarifas."""
        return self.fees.breakeven_roi_pct(self.leverage)

    def entry_levels(
        self,
        entry: float,
        atr:   float,
        side:  Literal["Buy", "Sell"],
    ) -> tuple[float, float]:
        """
        Calcula (tp, sl) iniciales basados en ATR.
        Retorna (take_profit, stop_loss).
        """
        if side == "Buy":
            return (entry + self.cfg.tp_atr * atr,
                    entry - self.cfg.sl_atr * atr)
        return (entry - self.cfg.tp_atr * atr,
                entry + self.cfg.sl_atr * atr)

    def evaluate(
        self,
        current_price: float,
        atr:           float,
        entry:         float,
        side:          Literal["Buy", "Sell"],
        current_sl:    float,
        current_phase: int,
        roi_pct:       float,
    ) -> ProfitAction:
        """
        Evalúa la posición y decide si mover el SL.

        Args:
            current_price: Precio actual (mark price o close de vela anterior).
            atr:           ATR actual.
            entry:         Precio de entrada.
            side:          "Buy" | "Sell".
            current_sl:    Stop-loss actual.
            current_phase: Fase PPL actual (0–4, solo sube).
            roi_pct:       ROI % sobre margen (positivo = en beneficio).

        Returns:
            ProfitAction con la acción recomendada.
        """
        be = self.breakeven_roi()

        # Determinar fase objetivo basada en ROI actual
        if roi_pct >= be + self.cfg.phase4_extra:
            target = 4
        elif roi_pct >= be + self.cfg.phase3_extra:
            target = 3
        elif roi_pct >= be + self.cfg.phase2_extra:
            target = 2
        elif roi_pct >= be:
            target = 1
        else:
            target = 0

        phase = max(current_phase, target)   # las fases nunca retroceden

        # ── Transición a fase 1: SL al break-even exacto ──────────────────────
        if phase >= 1 and current_phase < 1:
            new_sl = self._sl_for_net_roi(entry, 0.0, side)
            if self._sl_is_better(new_sl, current_sl, side):
                return ProfitAction(
                    "TRAIL_SL", new_sl, 1,
                    f"PPL fase 1 — break-even (fees cubiertas, "
                    f"ROI≥{be:.3f}%)",
                )

        # ── Transición a fase 2: SL garantiza micro-ganancia ──────────────────
        if phase >= 2 and current_phase < 2:
            new_sl = self._sl_for_net_roi(entry, self.cfg.phase2_lock_roi, side)
            if self._sl_is_better(new_sl, current_sl, side):
                return ProfitAction(
                    "TRAIL_SL", new_sl, 2,
                    f"PPL fase 2 — micro-ganancia ≥{self.cfg.phase2_lock_roi:.2f}% ROI",
                )

        # ── Fases 3 y 4: ATR trailing ─────────────────────────────────────────
        if phase >= 3:
            mult   = self.cfg.trail3_atr if phase == 3 else self.cfg.trail4_atr
            new_sl = (
                current_price - mult * atr if side == "Buy"
                else current_price + mult * atr
            )
            if self._sl_is_better(new_sl, current_sl, side):
                return ProfitAction(
                    "TRAIL_SL", new_sl, phase,
                    f"PPL fase {phase} — ATR trailing "
                    f"({mult}×{atr:.4f} = {mult*atr:.4f})",
                )

        return ProfitAction("HOLD", None, phase, "")

    def phase_thresholds(self) -> dict:
        """Retorna los disparadores de ROI (% margen) de cada fase."""
        be = self.breakeven_roi()
        return {
            "breakeven_roi":  round(be, 4),
            "phase1_trigger": round(be, 4),
            "phase2_trigger": round(be + self.cfg.phase2_extra, 4),
            "phase3_trigger": round(be + self.cfg.phase3_extra, 4),
            "phase4_trigger": round(be + self.cfg.phase4_extra, 4),
            "phase2_sl_roi":  self.cfg.phase2_lock_roi,
            "round_trip_pct": round(self.fees.round_trip_rate * 100, 4),
        }

    def sl_levels(self, entry: float, side: Literal["Buy", "Sell"]) -> dict:
        """Retorna los precios de SL de cada fase para una entrada dada."""
        return {
            "phase1_sl": round(self._sl_for_net_roi(entry, 0.0, side), 6),
            "phase2_sl": round(self._sl_for_net_roi(entry, self.cfg.phase2_lock_roi, side), 6),
        }

    # ── Utilidades ────────────────────────────────────────────────────────────

    def _sl_for_net_roi(
        self,
        entry:       float,
        net_roi_pct: float,
        side:        Literal["Buy", "Sell"],
    ) -> float:
        """
        Calcula el precio de salida que produce exactamente net_roi_pct%
        de ROI sobre margen después de descontar tarifas.

        Derivación (Buy):
          ROI% = [(exit/entry - 1) - RT] × leverage × 100
          exit = entry × (1 + RT + ROI% / (leverage × 100))

        Derivación (Sell):
          exit = entry × (1 - RT - ROI% / (leverage × 100))
        """
        rt   = self.fees.round_trip_rate
        move = rt + net_roi_pct / (self.leverage * 100.0)
        if side == "Buy":
            return entry * (1.0 + move)
        return entry * (1.0 - move)

    @staticmethod
    def _sl_is_better(new_sl: float, current_sl: float, side: str) -> bool:
        """True si el nuevo SL protege mejor la ganancia que el actual."""
        return new_sl > current_sl if side == "Buy" else new_sl < current_sl
