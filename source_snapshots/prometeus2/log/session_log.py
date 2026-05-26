"""
session_log.py — Registro completo de sesión con señales incluidas.

Mejora respecto al bot original:
  - Todas las señales (incluyendo HOLDs) quedan en el JSON de sesión.
  - Cada orden incluye la señal que la disparó como campo `trigger_signal`.
  - El dump final incluye resumen de señales, trades y PnL.

Uso:
    from log.session_log import log_signal, log_order, log_position, dump_session
"""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import config

_lock         = threading.Lock()
_events: list[dict] = []
_session_id   = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── Funciones públicas de registro ────────────────────────────────────────────

def log_signal(signal: dict, symbol: str) -> None:
    """
    Registra TODA señal recibida del modelo, incluyendo HOLDs.
    `signal` es el dict devuelto por get_signal() de quantum/live_signal.
    """
    _append({
        "ts":     _ts(),
        "cat":    "signal",
        "act":    signal.get("action", "HOLD"),
        "symbol": symbol,
        "data": {
            "timestamp":  signal.get("timestamp"),
            "signal":     signal.get("signal"),
            "action":     signal.get("action"),
            "confidence": signal.get("confidence"),
            "above_thr":  signal.get("above_thr"),
            "p_sell":     signal.get("p_sell"),
            "p_hold":     signal.get("p_hold"),
            "p_buy":      signal.get("p_buy"),
            "close":      signal.get("close"),
        },
    })


def log_order(
    symbol: str,
    side: str,
    qty: float,
    price: float,
    tp: float,
    sl: float,
    order_id: str | None,
    trigger_signal: dict | None = None,
    dry_run: bool = False,
) -> None:
    """Registra colocación de orden, con la señal que la disparó adjunta."""
    _append({
        "ts":     _ts(),
        "cat":    "order",
        "act":    "placed" if not dry_run else "dry_run",
        "symbol": symbol,
        "data": {
            "side":      side,
            "qty":       qty,
            "price":     price,
            "tp":        tp,
            "sl":        sl,
            "order_id":  order_id,
            "trigger_signal": trigger_signal,
        },
    })


def log_position_update(
    symbol: str,
    action: str,
    reason: str,
    source: str,
    new_sl: float | None = None,
    pnl_pct: float | None = None,
) -> None:
    """Registra trailing stop, breakeven o cierre de posición."""
    _append({
        "ts":     _ts(),
        "cat":    "position",
        "act":    action,
        "symbol": symbol,
        "data": {
            "reason":  reason,
            "source":  source,
            "new_sl":  new_sl,
            "pnl_pct": pnl_pct,
        },
    })


def log_trade_closed(
    symbol: str,
    side: str,
    entry_price: float,
    closed_pnl: float,
    reason: str = "",
) -> None:
    """Registra el cierre definitivo de un trade (TP, SL o cierre manual)."""
    _append({
        "ts":     _ts(),
        "cat":    "trade",
        "act":    "closed",
        "symbol": symbol,
        "data": {
            "side":        side,
            "entry_price": entry_price,
            "pnl":         closed_pnl,
            "reason":      reason,
        },
    })


def log_error(context: str, error: str) -> None:
    _append({"ts": _ts(), "cat": "error", "act": context, "data": {"error": error}})


def log_startup(config_summary: dict) -> None:
    _append({"ts": _ts(), "cat": "startup", "act": "boot", "data": config_summary})


def log_shutdown(summary: dict) -> None:
    _append({"ts": _ts(), "cat": "shutdown", "act": "stop", "data": summary})


# ── Dump final ────────────────────────────────────────────────────────────────

def dump_session() -> str | None:
    """
    Escribe todos los eventos a un JSON en data/logs/.
    Incluye resumen de señales y trades al final.
    Retorna la ruta del archivo, o None si no hay eventos.
    """
    with _lock:
        if not _events:
            return None
        snapshot = list(_events)

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.LOG_DIR / f"session_{_session_id}.json"

    # Calcular resumen
    signals = [e for e in snapshot if e["cat"] == "signal"]
    trades  = [e for e in snapshot if e["cat"] == "trade"]
    errors  = [e for e in snapshot if e["cat"] == "error"]

    actionable = [s for s in signals if s["data"].get("above_thr")]
    pnl_total  = sum(t["data"].get("pnl", 0) for t in trades)
    wins       = sum(1 for t in trades if t["data"].get("pnl", 0) > 0)

    payload = {
        "session_id":    _session_id,
        "session_start": snapshot[0]["ts"] if snapshot else _ts(),
        "session_end":   _ts(),
        "summary": {
            "total_events":       len(snapshot),
            "signals_total":      len(signals),
            "signals_actionable": len(actionable),
            "trades_closed":      len(trades),
            "trades_win":         wins,
            "win_rate":           round(wins / len(trades), 3) if trades else None,
            "pnl_total":          round(pnl_total, 4),
            "errors":             len(errors),
        },
        "events": snapshot,
    }

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        return str(path)
    except Exception as e:
        return None


def recent(n: int = 20, cat: str | None = None) -> list[dict]:
    with _lock:
        evts = list(_events)
    if cat:
        evts = [e for e in evts if e["cat"] == cat]
    return list(reversed(evts[-n:]))


# ── Interno ───────────────────────────────────────────────────────────────────

def _append(event: dict) -> None:
    with _lock:
        _events.append(event)
