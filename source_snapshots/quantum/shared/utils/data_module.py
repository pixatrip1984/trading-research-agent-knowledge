### Este código estará encargado de imprimir los datos en tiempo real del precio de un universo U de activos establecidos en un arreglo, aquí se asume que todos serán pares /USDT (BTC/USDT, SOL/USDT, etc).

### LOS DATOS LOS IMPRIMIRÁ A TRAVÉS DE WEBSOCKET de BINANCE y se imprimirán de forma ordenada y en paralelo.

### U = ["BTC", "SOL", "BUS", "OP", "DOGE", "TRUMP", "ETH"]

import asyncio
import json
import sys
import websockets
from datetime import datetime, timezone

# ── Universo de activos ────────────────────────────────────────────────────────
U = ["BTC", "SOL", "BNB", "OP", "DOGE", "TRUMP", "ETH"]

# ── Estado compartido ──────────────────────────────────────────────────────────
latest: dict[str, dict] = {s: {"price": None, "change": 0.0} for s in U}
lock = asyncio.Lock()

# ── Stream individual ──────────────────────────────────────────────────────────
async def stream_symbol(symbol: str) -> None:
    """Mantiene la conexión WebSocket para un símbolo y actualiza latest[]."""
    url = f"wss://stream.binance.com:9443/ws/{symbol.lower()}usdt@miniTicker"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                async for raw in ws:
                    data = json.loads(raw)
                    price = float(data["c"])          # precio cierre (último)
                    open_ = float(data["o"])          # apertura del día
                    change = ((price - open_) / open_) * 100 if open_ else 0.0
                    async with lock:
                        latest[symbol] = {"price": price, "change": change}
        except Exception:
            # Reconexión automática tras error
            await asyncio.sleep(3)


# ── Renderizado de pantalla ────────────────────────────────────────────────────
def _color(change: float) -> str:
    if change > 0:
        return "\033[32m"   # verde
    if change < 0:
        return "\033[31m"   # rojo
    return "\033[37m"       # gris


def render() -> None:
    """Imprime la tabla completa sobreescribiendo la salida anterior."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")
    lines = [
        "\033[H\033[J",                          # limpiar pantalla
        f"  {'─' * 38}",
        f"  {'Precios en tiempo real':^38}",
        f"  {now:^38}",
        f"  {'─' * 38}",
        f"  {'Par':<14}  {'Precio (USDT)':>14}  {'24h %':>7}",
        f"  {'─' * 38}",
    ]

    for symbol in U:
        info = latest[symbol]
        price = info["price"]
        change = info["change"]

        if price is None:
            price_str = "—"
            change_str = "—"
            color = "\033[37m"
        else:
            price_str = f"{price:,.4f}" if price < 1_000 else f"{price:,.2f}"
            change_str = f"{change:+.2f}%"
            color = _color(change)

        lines.append(
            f"  {color}{symbol + '/USDT':<14}  {price_str:>14}  {change_str:>7}\033[0m"
        )

    lines.append(f"  {'─' * 38}")
    lines.append("  Ctrl+C para salir")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


async def refresh_display(interval: float = 1.0) -> None:
    """Refresca la tabla cada `interval` segundos."""
    while True:
        async with lock:
            render()
        await asyncio.sleep(interval)


# ── Punto de entrada ───────────────────────────────────────────────────────────
async def main() -> None:
    streams = [asyncio.create_task(stream_symbol(s)) for s in U]
    display = asyncio.create_task(refresh_display())
    try:
        await asyncio.gather(*streams, display)
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nStream detenido.")
