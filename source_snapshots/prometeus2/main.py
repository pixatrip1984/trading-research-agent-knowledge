"""
PROMETEUS2 — Bot autónomo de trading SOL/USDT

Arquitectura:
  - Señal: quantum/live_signal.py (ensemble IL+RL, 5m candles)
  - Ejecución: Bybit API v5 (órdenes límite con TP/SL ATR)
  - Gestión de posición: trailing stop ATR + EMA exit + breakeven + auto-profit
  - Logging: sesión completa con señales + trades en JSON

Uso:
  python main.py              # producción (mainnet)
  DRY_RUN=true python main.py # simulación sin enviar órdenes a Bybit
  BYBIT_TESTNET=true python main.py  # testnet
"""
import asyncio
import logging
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Añadir prometeus2/ al path para imports internos
sys.path.insert(0, str(Path(__file__).parent))

import config
import display
import log.session_log as slog
from core.bybit_client   import BybitClient
from core.capital_manager import CapitalManager
from core.executor        import AssetExecutor
from model_signal.bridge  import get_quantum_signal


# ── Logging → display ─────────────────────────────────────────────────────────
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
_handler = display.DisplayHandler()
_handler.setFormatter(_fmt)
logging.root.setLevel(logging.INFO)
logging.root.handlers = [_handler]

log = logging.getLogger("main")

BANNER = """
╔══════════════════════════════════════════════════╗
║          PROMETEUS2 — Ensemble IL+RL Bot         ║
╠══════════════════════════════════════════════════╣
║  Activo: SOL/USDT · Timeframe: 5m               ║
║  Señal: quantum/live_signal (v3p+v3i+v3l)        ║
║  Ejecución: Bybit Perpetuo USDT                  ║
╚══════════════════════════════════════════════════╝
"""


def _seconds_to_next_candle(interval_s: int = 300, offset: int = 8) -> float:
    """
    Calcula segundos hasta el próximo cierre de vela + offset.
    offset=8 da margen para que la API de Binance refleje el cierre.
    """
    now = time.time()
    elapsed = now % interval_s
    return interval_s - elapsed + offset


def _print_signal(sig: dict, symbol: str) -> None:
    flag = "✓ OPERAR" if sig.get("above_thr") else "· HOLD"
    ts   = sig.get("timestamp", "")[:16]
    thr  = sig.get("applied_threshold", config.SIGNAL_THRESHOLD)
    display.add_log(
        f"  [{ts}] {symbol}  {sig['signal']:<4} conf={sig['confidence']:.4f} thr={thr:.4f} {flag}"
        f"  close={sig['close']:.4f}"
    )


# ── Bucle principal ───────────────────────────────────────────────────────────

async def main_loop(
    client:    BybitClient,
    cap_mgr:   CapitalManager,
    executors: dict[str, AssetExecutor],
) -> None:

    # Bucle de revisión de posiciones (cada POSITION_POLL_S segundos)
    async def position_watcher():
        while True:
            await asyncio.sleep(config.POSITION_POLL_S)
            for exc in executors.values():
                try:
                    await exc.check_position()
                except Exception as e:
                    slog.log_error("position_watcher", str(e))
                    log.error(f"[position_watcher] {e}")

    asyncio.create_task(position_watcher())

    candle_s = config.CANDLE_SECONDS

    while True:
        # Esperar al próximo cierre de vela
        wait = _seconds_to_next_candle(candle_s, config.SIGNAL_OFFSET)
        next_ts = datetime.now(timezone.utc).replace(microsecond=0)
        log.debug(f"Próxima señal en {wait:.1f}s")
        await asyncio.sleep(wait)

        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
        display.add_log(f"\n─── {now_str} UTC ──────────────────────────────────")

        # Sync balance global (silencioso en dry run sin API keys)
        equity, avail = client.get_balance()
        cap_mgr.sync_balance(equity, avail)
        cap_s = cap_mgr.summary()
        display.set_status(session_pnl=sum(e.total_pnl for e in executors.values()))
        if equity > 0:
            display.add_log(
                f"  Balance: ${cap_s['equity']:.2f}  "
                f"Disponible: ${cap_s['available']:.2f}  "
                f"Slots: {cap_s['active_slots']}"
            )
        elif config.DRY_RUN:
            display.add_log(f"  [DRY RUN — sin API keys]  Slots: {cap_s['active_slots']}")

        # Obtener señal y ejecutar para cada activo
        for sym_bybit, sym_q, interval in config.ASSETS:
            exc = executors[sym_bybit]
            try:
                sig = get_quantum_signal(sym_q, config.SIGNAL_THRESHOLD, interval, config.SIGNAL_POLICY)
                _print_signal(sig, sym_bybit)
                await exc.run_on_signal(sig)
            except Exception as e:
                slog.log_error(f"signal_{sym_bybit}", str(e))
                log.error(f"[{sym_bybit}] Error en señal/ejecución: {e}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print(BANNER)

    if not config.BYBIT_API_KEY or not config.BYBIT_API_SECRET:
        print("ERROR: Faltan BYBIT_API_KEY y BYBIT_API_SECRET en .env")
        print("       Crea un .env basado en .env.example")
        sys.exit(1)

    net = "TESTNET" if config.BYBIT_TESTNET else "MAINNET"

    client  = BybitClient(config.BYBIT_API_KEY, config.BYBIT_API_SECRET, config.BYBIT_TESTNET)
    cap_mgr = CapitalManager()

    executors = {
        sym_b: AssetExecutor(sym_b, sym_q, iv, client, cap_mgr)
        for sym_b, sym_q, iv in config.ASSETS
    }

    # Configurar y arrancar display antes de cualquier log
    display.set_status(
        assets    = [a[0] for a in config.ASSETS],
        threshold = config.SIGNAL_THRESHOLD,
        network   = net,
        dry_run   = config.DRY_RUN,
        session_pnl = 0.0,
    )
    display.add_log(
        f"  Red: {net}"
        + (" [DRY RUN]" if config.DRY_RUN else "")
        + f"  |  Activos: {[a[0] for a in config.ASSETS]}"
        + f"  |  thr={config.SIGNAL_THRESHOLD}"
        + f"  |  policy={config.SIGNAL_POLICY}"
        + f"  |  ${config.POSITION_USDT} × {config.LEVERAGE}x"
    )
    display.start()

    slog.log_startup({
        "assets":     [a[0] for a in config.ASSETS],
        "threshold":  config.SIGNAL_THRESHOLD,
        "policy":     config.SIGNAL_POLICY,
        "position":   config.POSITION_USDT,
        "leverage":   config.LEVERAGE,
        "network":    net,
        "dry_run":    config.DRY_RUN,
    })

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown(signum, frame):
        log.info("Señal de salida recibida — guardando sesión …")
        cap_s     = cap_mgr.summary()
        trade_pnl = sum(e.total_pnl for e in executors.values())
        slog.log_shutdown({"capital": cap_s, "total_pnl": trade_pnl})
        path = slog.dump_session()
        loop.stop()
        display.stop()
        if path:
            print(f"\n  Sesión guardada: {path}")
        print(f"  PnL sesión: {trade_pnl:+.4f} USDT")

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        loop.run_until_complete(main_loop(client, cap_mgr, executors))
    except RuntimeError:
        pass   # loop detenido limpiamente
    finally:
        loop.close()


if __name__ == "__main__":
    main()
