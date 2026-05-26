"""
BybitClient — wrapper ligero sobre pybit para la API v5 de Bybit Unified.

Cubre: órdenes, posiciones, balance, leverage, TP/SL, trailing stop.
"""
import math
import logging
from pybit.unified_trading import HTTP

log = logging.getLogger(__name__)


class BybitClient:
    def __init__(self, api_key: str, api_secret: str, testnet: bool = False):
        self.session = HTTP(
            testnet=testnet,
            api_key=api_key,
            api_secret=api_secret,
        )

    # ── Instrumento ──────────────────────────────────────────────────────────

    def get_instrument_info(self, symbol: str) -> dict:
        result = self.session.get_instruments_info(category="linear", symbol=symbol)
        items = result.get("result", {}).get("list", [])
        return items[0] if items else {}

    def get_tick_size(self, symbol: str) -> float:
        info = self.get_instrument_info(symbol)
        return float(info.get("priceFilter", {}).get("tickSize", 0.01))

    def get_qty_step(self, symbol: str) -> float:
        info = self.get_instrument_info(symbol)
        return float(info.get("lotSizeFilter", {}).get("qtyStep", 0.01))

    def get_min_qty(self, symbol: str) -> float:
        info = self.get_instrument_info(symbol)
        return float(info.get("lotSizeFilter", {}).get("minOrderQty", 0.01))

    # ── Apalancamiento ────────────────────────────────────────────────────────

    def set_leverage(self, symbol: str, leverage: int) -> None:
        try:
            self.session.set_leverage(
                category="linear",
                symbol=symbol,
                buyLeverage=str(leverage),
                sellLeverage=str(leverage),
            )
        except Exception:
            pass  # ya configurado

    # ── Órdenes ───────────────────────────────────────────────────────────────

    def place_limit_order(
        self,
        symbol: str,
        side: str,          # "Buy" | "Sell"
        qty: float,
        price: float,
        take_profit: float | None = None,
        stop_loss: float | None = None,
    ) -> dict | None:
        tick = self.get_tick_size(symbol)
        step = self.get_qty_step(symbol)

        params = {
            "category":    "linear",
            "symbol":      symbol,
            "side":        side,
            "orderType":   "Limit",
            "qty":         self._fmt_qty(qty, step),
            "price":       self._fmt_price(price, tick),
            "timeInForce": "GTC",
        }
        if take_profit:
            params["takeProfit"] = self._fmt_price(take_profit, tick)
        if stop_loss:
            params["stopLoss"] = self._fmt_price(stop_loss, tick)

        result = self.session.place_order(**params)
        ret = result.get("result", {})
        if ret.get("orderId"):
            log.info(f"[Bybit] Orden {side} {symbol} qty={qty} @ {price} → {ret['orderId']}")
            return ret
        log.warning(f"[Bybit] place_limit_order falló: {result}")
        return None

    def place_market_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        take_profit: float | None = None,
        stop_loss: float | None = None,
    ) -> dict | None:
        tick = self.get_tick_size(symbol)
        step = self.get_qty_step(symbol)

        params = {
            "category":    "linear",
            "symbol":      symbol,
            "side":        side,
            "orderType":   "Market",
            "qty":         self._fmt_qty(qty, step),
            "timeInForce": "GTC",
        }
        if take_profit:
            params["takeProfit"] = self._fmt_price(take_profit, tick)
        if stop_loss:
            params["stopLoss"] = self._fmt_price(stop_loss, tick)

        result = self.session.place_order(**params)
        ret = result.get("result", {})
        if ret.get("orderId"):
            log.info(f"[Bybit] Market {side} {symbol} qty={qty} → {ret['orderId']}")
            return ret
        log.warning(f"[Bybit] place_market_order falló: {result}")
        return None

    def cancel_order(self, symbol: str, order_id: str) -> None:
        try:
            self.session.cancel_order(category="linear", symbol=symbol, orderId=order_id)
        except Exception as e:
            log.warning(f"[Bybit] cancel_order error: {e}")

    def cancel_all_orders(self, symbol: str) -> None:
        try:
            self.session.cancel_all_orders(category="linear", symbol=symbol)
        except Exception as e:
            log.warning(f"[Bybit] cancel_all_orders error: {e}")

    def is_order_filled(self, symbol: str, order_id: str) -> tuple[bool, float]:
        """Retorna (filled, avg_price)."""
        try:
            result = self.session.get_open_orders(
                category="linear", symbol=symbol, orderId=order_id
            )
            orders = result.get("result", {}).get("list", [])
            if not orders:
                hist = self.session.get_order_history(
                    category="linear", symbol=symbol, orderId=order_id
                )
                for o in hist.get("result", {}).get("list", []):
                    if o.get("orderStatus") == "Filled":
                        return True, float(o.get("avgPrice", 0))
                return False, 0.0
            if orders[0].get("orderStatus") == "Filled":
                return True, float(orders[0].get("avgPrice", 0))
            return False, 0.0
        except Exception as e:
            log.error(f"[Bybit] is_order_filled error: {e}")
            return False, 0.0

    # ── Posiciones ────────────────────────────────────────────────────────────

    def get_position(self, symbol: str) -> dict | None:
        """Retorna posición abierta o None si no hay."""
        try:
            result = self.session.get_positions(category="linear", symbol=symbol)
            for pos in result.get("result", {}).get("list", []):
                if float(pos.get("size", 0)) > 0:
                    return {
                        "side":         pos.get("side"),
                        "size":         float(pos.get("size", 0)),
                        "entry_price":  float(pos.get("avgPrice", 0)),
                        "mark_price":   float(pos.get("markPrice", 0)),
                        "sl":           float(pos.get("stopLoss", 0) or 0),
                        "tp":           float(pos.get("takeProfit", 0) or 0),
                        "unrealised_pnl": float(pos.get("unrealisedPnl", 0)),
                        "leverage":     int(float(pos.get("leverage", 1))),
                    }
        except Exception as e:
            log.error(f"[Bybit] get_position error: {e}")
        return None

    def close_position(self, symbol: str, side: str, qty: float) -> None:
        """Cierra posición con orden de mercado reduceOnly."""
        close_side = "Sell" if side == "Buy" else "Buy"
        step = self.get_qty_step(symbol)
        try:
            self.session.place_order(
                category="linear",
                symbol=symbol,
                side=close_side,
                orderType="Market",
                qty=self._fmt_qty(qty, step),
                reduceOnly=True,
            )
            log.info(f"[Bybit] Posición {side} {symbol} cerrada (market)")
        except Exception as e:
            log.error(f"[Bybit] close_position error: {e}")

    def update_stop_loss(self, symbol: str, new_sl: float) -> None:
        tick = self.get_tick_size(symbol)
        try:
            self.session.set_trading_stop(
                category="linear",
                symbol=symbol,
                stopLoss=self._fmt_price(new_sl, tick),
                positionIdx=0,
            )
            log.info(f"[Bybit] SL actualizado → {new_sl:.6f}")
        except Exception as e:
            log.warning(f"[Bybit] update_stop_loss error: {e}")

    def get_closed_pnl(self, symbol: str) -> float:
        try:
            result = self.session.get_closed_pnl(category="linear", symbol=symbol, limit=1)
            items = result.get("result", {}).get("list", [])
            return float(items[0].get("closedPnl", 0)) if items else 0.0
        except Exception as e:
            log.warning(f"[Bybit] get_closed_pnl error: {e}")
            return 0.0

    # ── Balance ───────────────────────────────────────────────────────────────

    def get_balance(self) -> tuple[float, float]:
        """Retorna (equity, available_balance) en USDT."""
        if not self.session.api_key:
            return 0.0, 0.0  # sin API key (dry run sin credenciales)
        try:
            result = self.session.get_wallet_balance(accountType="UNIFIED")
            for acct in result.get("result", {}).get("list", []):
                for coin in acct.get("coin", []):
                    if coin.get("coin") == "USDT":
                        equity = coin.get("equity", "") or "0"
                        avail  = coin.get("availableToWithdraw", "") or "0"
                        return float(equity), float(avail)
        except Exception as e:
            log.warning(f"[Bybit] get_balance error: {e}")
        return 0.0, 0.0

    # ── Utilidades ────────────────────────────────────────────────────────────

    @staticmethod
    def _fmt_price(price: float, tick_size: float) -> str:
        if tick_size <= 0:
            return f"{price:.8f}"
        dec = max(0, -int(math.floor(math.log10(tick_size))))
        floored = round(round(price / tick_size) * tick_size, dec)
        return f"{floored:.{dec}f}"

    @staticmethod
    def _fmt_qty(qty: float, qty_step: float) -> str:
        if qty_step <= 0:
            return f"{qty:.8f}"
        dec = max(0, -int(math.floor(math.log10(qty_step))))
        floored = round(math.floor(qty / qty_step) * qty_step, dec)
        return f"{floored:.{dec}f}"
