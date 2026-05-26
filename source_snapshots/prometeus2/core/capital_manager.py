"""
CapitalManager — Gestión thread-safe del capital disponible.

Flujo: reserve() → place_order → confirm() → trade cierra → release()
"""
import threading
import logging
from dataclasses import dataclass, field
from datetime import datetime

log = logging.getLogger(__name__)

SAFETY_BUFFER_PCT = 0.03  # 3% del equity reservado para fees y funding


@dataclass
class CapitalSlot:
    slot_id:      str
    symbol:       str
    side:         str
    usdt_reserved: float
    leverage:     int
    reserved_at:  datetime = field(default_factory=datetime.now)
    order_id:     str | None = None
    status:       str = "reserved"   # reserved → active → released


class CapitalManager:

    def __init__(self):
        self._lock   = threading.RLock()
        self._slots: dict[str, CapitalSlot] = {}
        self._equity:    float = 0.0
        self._available: float = 0.0
        self._total_pnl: float = 0.0

    # ── Sync ─────────────────────────────────────────────────────────────────

    def sync_balance(self, equity: float, available: float) -> None:
        with self._lock:
            self._equity    = equity
            self._available = available

    # ── Queries ───────────────────────────────────────────────────────────────

    def equity(self) -> float:
        with self._lock:
            return self._equity

    def available(self) -> float:
        with self._lock:
            reserved = self._reserved_sum()
            buffer   = self._equity * SAFETY_BUFFER_PCT
            return max(self._equity - reserved - buffer, 0.0)

    def _reserved_sum(self) -> float:
        return sum(
            s.usdt_reserved for s in self._slots.values()
            if s.status in ("reserved", "active")
        )

    def active_slots(self) -> list[CapitalSlot]:
        with self._lock:
            return [s for s in self._slots.values() if s.status in ("reserved", "active")]

    # ── Reserve / Confirm / Release ───────────────────────────────────────────

    def reserve(
        self, slot_id: str, symbol: str, side: str,
        usdt_amount: float, leverage: int,
    ) -> CapitalSlot | None:
        with self._lock:
            avail = self._equity - self._reserved_sum() - self._equity * SAFETY_BUFFER_PCT
            if usdt_amount > avail:
                log.warning(
                    f"[Capital] RECHAZADO {slot_id}: quiere ${usdt_amount:.2f} "
                    f"pero solo disponible ${avail:.2f}"
                )
                return None
            slot = CapitalSlot(
                slot_id=slot_id, symbol=symbol, side=side,
                usdt_reserved=usdt_amount, leverage=leverage,
            )
            self._slots[slot_id] = slot
            log.info(f"[Capital] RESERVADO {slot_id}: ${usdt_amount:.2f} {symbol} {side}")
            return slot

    def confirm(self, slot_id: str, order_id: str) -> None:
        with self._lock:
            if slot_id in self._slots:
                self._slots[slot_id].status   = "active"
                self._slots[slot_id].order_id = order_id
                log.info(f"[Capital] CONFIRMADO {slot_id} → orden {order_id}")

    def release(self, slot_id: str, pnl: float = 0.0) -> None:
        with self._lock:
            if slot_id in self._slots:
                self._total_pnl += pnl
                del self._slots[slot_id]
                log.info(
                    f"[Capital] LIBERADO {slot_id}: pnl={pnl:+.4f} "
                    f"PnL acumulado={self._total_pnl:+.4f}"
                )

    def release_by_symbol(self, symbol: str) -> None:
        with self._lock:
            to_remove = [
                sid for sid, s in self._slots.items()
                if s.symbol == symbol and s.status in ("reserved", "active")
            ]
            for sid in to_remove:
                del self._slots[sid]
                log.info(f"[Capital] LIBERADO por símbolo {sid}")

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        with self._lock:
            return {
                "equity":       self._equity,
                "reserved":     self._reserved_sum(),
                "available":    self.available(),
                "active_slots": len(self.active_slots()),
                "total_pnl":    self._total_pnl,
            }
