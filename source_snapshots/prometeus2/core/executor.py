"""
executor.py — Ejecución de órdenes y monitoreo de posición para un activo.

Flujo por vela:
  1. Recibe señal del modelo (via bridge.get_quantum_signal)
  2. Si actionable → reserva capital → coloca orden límite con TP/SL ATR
  3. Monitorea fill del orden (timeout configurable)
  4. Con posición abierta: trailing stop, breakeven y auto-profit cada 30s
  5. Al cerrar → libera capital y registra PnL
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field

import pandas as pd

from core.bybit_client    import BybitClient
from core.capital_manager  import CapitalManager
from core.position_manager import DeterministicPositionManager
from core.profit_engine    import FeeModel, ProfitEngine
import display
import log.session_log as slog
import config

log = logging.getLogger(__name__)

_ORDER_FILL_TIMEOUT = 10.0   # segundos esperando fill de la orden límite


@dataclass
class ActivePosition:
    symbol:      str
    side:        str            # "Buy" | "Sell"
    entry_price: float
    qty:         float
    tp_price:    float
    sl_price:    float
    order_id:    str
    slot_id:     str
    entry_time:  float = field(default_factory=time.time)
    trigger_signal: dict | None = None
    ppl_phase:   int = 0       # fase PPL actual (0–4)


class AssetExecutor:
    """
    Un ejecutor por activo (símbolo). Se lanza desde main.py como tarea asyncio.

    Args:
        symbol_bybit   Símbolo en Bybit (ej. "SOLUSDT")
        symbol_quantum Símbolo para el modelo (ej. "SOL")
        interval       Timeframe de velas (ej. "5m")
        client         BybitClient ya instanciado
        capital_mgr    CapitalManager compartido
    """

    def __init__(
        self,
        symbol_bybit:   str,
        symbol_quantum: str,
        interval:       str,
        client:         BybitClient,
        capital_mgr:    CapitalManager,
    ):
        self.symbol      = symbol_bybit
        self.sym_q       = symbol_quantum
        self.interval    = interval
        self._client     = client
        self._capital    = capital_mgr
        self._pos_mgr    = DeterministicPositionManager(
            atr_multiplier = config.TRAIL_ATR_MULT,
            trail_min_roi  = config.TRAIL_MIN_ROI,
            ema_min_roi    = config.EMA_MIN_ROI,
        )
        self._ppl = ProfitEngine(fee_model=FeeModel(), leverage=config.LEVERAGE)
        self._position: ActivePosition | None = None
        self._running   = False
        self._cooldown_candles = 0  # velas restantes de cooldown

        # Stats de sesión
        self.trades_placed = 0
        self.trades_filled = 0
        self.total_pnl     = 0.0

    # ── API pública ───────────────────────────────────────────────────────────

    async def run_on_signal(self, signal: dict) -> None:
        """
        Llamar una vez por cierre de vela.
        `signal` = dict de bridge.get_quantum_signal()
        """
        slog.log_signal(signal, self.symbol)

        if self._cooldown_candles > 0:
            self._cooldown_candles -= 1
            log.debug(f"[{self.symbol}] Cooldown: {self._cooldown_candles} velas restantes")
            return

        if self._position:
            await self._manage_open_position()
            return

        if not signal.get("above_thr"):
            return

        await self._open_trade(signal)

    async def check_position(self) -> None:
        """
        Llamar periódicamente (cada POSITION_POLL_S segundos) para
        detectar cierres por TP/SL y gestionar trailing.
        """
        if not self._position:
            return
        await self._manage_open_position()

    # ── Apertura de trade ─────────────────────────────────────────────────────

    async def _open_trade(self, signal: dict) -> None:
        from model_signal.bridge import signal_to_bybit_side
        side = signal_to_bybit_side(signal["action"])
        if not side:
            return

        # Sync balance
        equity, avail_bybit = self._client.get_balance()
        self._capital.sync_balance(equity, avail_bybit)

        # Reservar capital
        slot_id = f"{self.symbol}-{int(time.time())}"
        slot = self._capital.reserve(
            slot_id, self.symbol, side,
            config.POSITION_USDT, config.LEVERAGE,
        )
        if not slot:
            log.warning(f"[{self.symbol}] Sin capital disponible")
            return

        # Calcular TP / SL
        close_price = signal["close"]
        atr = await asyncio.get_event_loop().run_in_executor(
            None, self._compute_atr_bybit
        )
        if atr <= 0:
            atr = close_price * 0.005   # fallback 0.5%

        if config.USE_PPL:
            tp, sl = self._ppl.entry_levels(close_price, atr, side)
        elif side == "Buy":
            tp = close_price + config.TP_ATR_MULT * atr
            sl = close_price - config.SL_ATR_MULT * atr
        else:
            tp = close_price - config.TP_ATR_MULT * atr
            sl = close_price + config.SL_ATR_MULT * atr

        # Calcular qty
        notional = config.POSITION_USDT * config.LEVERAGE
        tick  = self._client.get_tick_size(self.symbol)
        step  = self._client.get_qty_step(self.symbol)
        min_q = self._client.get_min_qty(self.symbol)
        qty   = self._round_qty(notional / close_price, step, min_q, close_price)
        if qty <= 0:
            self._capital.release(slot_id)
            return

        # Configurar leverage
        self._client.set_leverage(self.symbol, config.LEVERAGE)

        if config.DRY_RUN:
            log.info(
                f"[{self.symbol}] DRY_RUN: {side} qty={qty:.4f} "
                f"@ {close_price:.4f} TP={tp:.4f} SL={sl:.4f}"
            )
            slog.log_order(
                self.symbol, side, qty, close_price, tp, sl,
                order_id=None, trigger_signal=signal, dry_run=True
            )
            self._capital.release(slot_id)
            return

        # Colocar orden límite
        result = self._client.place_limit_order(
            self.symbol, side, qty, close_price, tp, sl
        )
        if not result:
            self._capital.release(slot_id)
            return

        order_id = result["orderId"]
        self._capital.confirm(slot_id, order_id)
        self.trades_placed += 1

        slog.log_order(
            self.symbol, side, qty, close_price, tp, sl,
            order_id=order_id, trigger_signal=signal
        )

        # Esperar fill
        filled, avg_price = await self._wait_fill(order_id)
        if not filled:
            self._client.cancel_order(self.symbol, order_id)
            self._capital.release(slot_id)
            log.info(f"[{self.symbol}] Orden {order_id} no llenada — cancelada")
            return

        entry_price = avg_price or close_price
        self.trades_filled += 1
        self._position = ActivePosition(
            symbol=self.symbol, side=side, entry_price=entry_price,
            qty=qty, tp_price=tp, sl_price=sl,
            order_id=order_id, slot_id=slot_id,
            trigger_signal=signal,
        )
        display.update_position(
            self.symbol,
            side=side, entry_price=entry_price,
            sl=sl, tp=tp, pnl=0.0, roi=0.0,
        )
        log.info(
            f"[{self.symbol}] POSICIÓN ABIERTA: {side} @ {entry_price:.4f} "
            f"TP={tp:.4f} SL={sl:.4f}"
        )

    # ── Gestión de posición abierta ───────────────────────────────────────────

    async def _manage_open_position(self) -> None:
        pos = self._position
        if not pos:
            return

        # Verificar si Bybit cerró la posición (TP/SL hit)
        bybit_pos = await asyncio.get_event_loop().run_in_executor(
            None, lambda: self._client.get_position(self.symbol)
        )
        if not bybit_pos:
            pnl = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._client.get_closed_pnl(self.symbol)
            )
            self._on_position_closed(pnl, reason="TP/SL hit")
            return

        current_price = bybit_pos["mark_price"]
        current_sl    = bybit_pos["sl"]
        roi = self._calc_roi(pos.side, current_price, pos.entry_price)

        display.update_position(
            self.symbol,
            current_price=current_price,
            roi=roi,
            pnl=bybit_pos.get("unrealised_pnl", 0.0),
            sl=current_sl,
            tp=pos.tp_price,
        )

        # Breakeven
        if roi >= config.BREAKEVEN_ROI and current_sl != pos.entry_price and pos.entry_price > 0:
            await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._client.update_stop_loss(self.symbol, pos.entry_price)
            )
            pos.sl_price = pos.entry_price
            slog.log_position_update(
                self.symbol, "TRAIL_SL", "Breakeven activado", "breakeven",
                new_sl=pos.entry_price, pnl_pct=roi
            )
            log.info(f"[{self.symbol}] SL movido a breakeven {pos.entry_price:.4f}")
            return

        # Auto-profit
        if roi >= config.AUTO_PROFIT_ROI:
            await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._client.close_position(self.symbol, pos.side, pos.qty)
            )
            pnl = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._client.get_closed_pnl(self.symbol)
            )
            self._on_position_closed(pnl, reason=f"Auto-profit ROI={roi:.1f}%")
            return

        # Gestión de posición: PPL o DeterministicPositionManager
        df = self._get_klines_df()
        if df is not None:
            if config.USE_PPL:
                from core.position_manager import _compute_atr
                atr = _compute_atr(df, config.ATR_PERIOD)
                action = self._ppl.evaluate(
                    current_price, atr, pos.entry_price,
                    pos.side, current_sl, pos.ppl_phase, roi
                )
                if action.action == "TRAIL_SL" and action.new_sl is not None:
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda: self._client.update_stop_loss(self.symbol, action.new_sl)
                    )
                    pos.sl_price  = action.new_sl
                    pos.ppl_phase = action.new_phase
                    slog.log_position_update(
                        self.symbol, "TRAIL_SL", action.reason, "ppl",
                        new_sl=action.new_sl, pnl_pct=roi
                    )
            else:
                action = self._pos_mgr.evaluate(
                    df, pos.side, current_price, current_sl, roi
                )
                if action.action == "CLOSE":
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda: self._client.close_position(self.symbol, pos.side, pos.qty)
                    )
                    pnl = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: self._client.get_closed_pnl(self.symbol)
                    )
                    slog.log_position_update(
                        self.symbol, "CLOSE", action.reason, action.source, pnl_pct=roi
                    )
                    self._on_position_closed(pnl, reason=action.reason)
                    return

                if action.action == "TRAIL_SL":
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda: self._client.update_stop_loss(self.symbol, action.new_sl)
                    )
                    pos.sl_price = action.new_sl
                    slog.log_position_update(
                        self.symbol, "TRAIL_SL", action.reason, action.source,
                        new_sl=action.new_sl, pnl_pct=roi
                    )

    def _on_position_closed(self, pnl: float, reason: str) -> None:
        pos = self._position
        if not pos:
            return
        self.total_pnl += pnl
        display.clear_position(self.symbol)
        slog.log_trade_closed(self.symbol, pos.side, pos.entry_price, pnl, reason)
        self._capital.release(pos.slot_id, pnl)
        log.info(
            f"[{self.symbol}] POSICIÓN CERRADA: pnl={pnl:+.4f} "
            f"reason='{reason}' PnL sesión={self.total_pnl:+.4f}"
        )
        self._position = None
        self._cooldown_candles = config.COOLDOWN_CANDLES

    # ── Helpers ───────────────────────────────────────────────────────────────

    async def _wait_fill(
        self, order_id: str, timeout: float = _ORDER_FILL_TIMEOUT
    ) -> tuple[bool, float]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            filled, avg = self._client.is_order_filled(self.symbol, order_id)
            if filled:
                return True, avg
            await asyncio.sleep(1.0)
        return False, 0.0

    def _compute_atr_bybit(self) -> float:
        """Calcula ATR usando klines de Binance (para TP/SL de entrada)."""
        try:
            from model_signal.bridge import fetch_klines
            df = fetch_klines(self.sym_q, interval=self.interval, limit=50)
            if df is None or len(df) < 15:
                return 0.0
            from core.position_manager import _compute_atr
            return _compute_atr(df, config.ATR_PERIOD)
        except Exception as e:
            log.warning(f"[{self.symbol}] compute_atr error: {e}")
            return 0.0

    def _get_klines_df(self) -> pd.DataFrame | None:
        try:
            from model_signal.bridge import fetch_klines
            return fetch_klines(self.sym_q, interval=self.interval, limit=50)
        except Exception:
            return None

    @staticmethod
    def _calc_roi(side: str, current: float, entry: float) -> float:
        """ROI % sobre margen (ya incluye el apalancamiento conceptualmente)."""
        if entry <= 0:
            return 0.0
        raw = (current - entry) / entry if side == "Buy" else (entry - current) / entry
        return raw * config.LEVERAGE * 100

    @staticmethod
    def _round_qty(
        raw_qty: float, qty_step: float, min_qty: float, price: float
    ) -> float:
        if qty_step <= 0:
            return raw_qty
        dec = max(0, -int(math.floor(math.log10(qty_step))))
        qty = round(math.floor(raw_qty / qty_step) * qty_step, dec)
        # Bump si el notional queda por debajo del mínimo de Bybit
        while qty * price < config.BYBIT_MIN_NOTIONAL and qty_step > 0:
            qty += qty_step
            qty = round(qty, dec)
        return qty if qty >= min_qty else 0.0
