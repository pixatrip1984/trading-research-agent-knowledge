"""
display.py — Terminal UI: tabla de posiciones en tiempo real + log rolling.

Divide la terminal en dos paneles con Rich Live (screen=True):
  · Superior: tabla de posiciones abiertas con PnL/ROI en tiempo real
  · Inferior:  log rolling de los últimos N eventos
"""
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone

from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# ── Estado compartido ─────────────────────────────────────────────────────────

_lock      = threading.Lock()
_positions: dict[str, dict]      = {}
_log_lines: deque                 = deque(maxlen=35)
_status:    dict                  = {}
_running    = False
_thread:    threading.Thread | None = None

# ── API pública ───────────────────────────────────────────────────────────────

def set_status(**kwargs) -> None:
    """Almacena info de configuración (red, threshold, assets…) para el header."""
    with _lock:
        _status.update(kwargs)


def update_position(symbol: str, **kwargs) -> None:
    """Crea o actualiza la fila de una posición abierta."""
    with _lock:
        if symbol not in _positions:
            _positions[symbol] = {
                "symbol":    symbol,
                "opened_at": datetime.now(timezone.utc),
            }
        _positions[symbol].update(kwargs)


def clear_position(symbol: str) -> None:
    """Elimina la fila cuando la posición se cierra."""
    with _lock:
        _positions.pop(symbol, None)


def add_log(line: str) -> None:
    """Añade una línea al panel de log."""
    with _lock:
        _log_lines.append(line)


def start(rate: float = 2.0) -> None:
    """Lanza el hilo de refresco del display."""
    global _running, _thread
    _running = True
    _thread  = threading.Thread(
        target=_refresh_loop, args=(rate,), daemon=True, name="display"
    )
    _thread.start()


def stop() -> None:
    """Detiene el hilo y restaura la terminal."""
    global _running
    _running = False
    if _thread:
        _thread.join(timeout=3.0)


# ── Construcción del layout ───────────────────────────────────────────────────

def _header_text() -> str:
    with _lock:
        st = dict(_status)
    now    = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    assets = "  ".join(st.get("assets", []))
    thr    = st.get("threshold", "—")
    net    = st.get("network", "")
    dry    = "  [bold yellow]· DRY RUN[/bold yellow]" if st.get("dry_run") else ""
    pnl    = st.get("session_pnl", 0.0)
    pnl_c  = "green" if pnl >= 0 else "red"
    return (
        f"[dim]{assets}  ·  thr={thr}  ·  {net}{dry}[/dim]"
        f"  ·  PnL: [{pnl_c}]{pnl:+.4f} USDT[/{pnl_c}]"
        f"  [dim]·  {now}[/dim]"
    )


def _positions_table() -> Table:
    t = Table(
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
        show_header=True,
        expand=True,
        padding=(0, 1),
        show_edge=False,
    )
    t.add_column("Símbolo",  style="bold white", min_width=9)
    t.add_column("Lado",     justify="center",   min_width=6)
    t.add_column("Entrada",  justify="right",    min_width=10)
    t.add_column("Actual",   justify="right",    min_width=10)
    t.add_column("ROI %",    justify="right",    min_width=9)
    t.add_column("PnL USDT", justify="right",    min_width=12)
    t.add_column("SL",       justify="right",    min_width=10)
    t.add_column("TP",       justify="right",    min_width=10)
    t.add_column("Duración", justify="right",    min_width=10)

    with _lock:
        snap = dict(_positions)

    if not snap:
        t.add_row(
            "[dim]—[/dim]", "[dim]—[/dim]", "[dim]—[/dim]", "[dim]—[/dim]",
            "[dim]—[/dim]", "[dim]—[/dim]", "[dim]—[/dim]", "[dim]—[/dim]",
            "[dim italic]Sin posiciones abiertas[/dim italic]",
        )
        return t

    for p in snap.values():
        side  = p.get("side", "—")
        entry = p.get("entry_price", 0.0)
        cur   = p.get("current_price", 0.0)
        roi   = p.get("roi", 0.0)
        pnl   = p.get("pnl", 0.0)
        sl    = p.get("sl", 0.0)
        tp    = p.get("tp", 0.0)
        ts    = p.get("opened_at")

        sc = "bright_green" if side == "Buy"  else "bright_red"
        rc = "green"        if roi  >= 0      else "red"
        pc = "green"        if pnl  >= 0      else "red"

        dur = "—"
        if ts:
            s   = int((datetime.now(timezone.utc) - ts).total_seconds())
            dur = f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"

        t.add_row(
            p.get("symbol", "—"),
            f"[{sc}]{side}[/{sc}]",
            f"{entry:.4f}",
            f"{cur:.4f}"          if cur else "[dim]—[/dim]",
            f"[{rc}]{roi:+.2f}%[/{rc}]",
            f"[{pc}]{pnl:+.4f}[/{pc}]",
            f"[dim]{sl:.4f}[/dim]" if sl else "[dim]—[/dim]",
            f"[dim]{tp:.4f}[/dim]" if tp else "[dim]—[/dim]",
            dur,
        )
    return t


def _log_text() -> Text:
    with _lock:
        lines = list(_log_lines)
    text = Text(overflow="fold", no_wrap=False)
    for line in lines:
        if not line:
            text.append("\n")
        elif "[ERROR]" in line:
            text.append(line + "\n", style="bold red")
        elif "[WARNING]" in line:
            text.append(line + "\n", style="yellow")
        elif "POSICIÓN ABIERTA" in line or "✓ OPERAR" in line:
            text.append(line + "\n", style="bold bright_green")
        elif "POSICIÓN CERRADA" in line or "Auto-profit" in line:
            text.append(line + "\n", style="bold bright_yellow")
        elif "SL movido" in line or "TRAIL_SL" in line or "Breakeven" in line:
            text.append(line + "\n", style="cyan")
        elif "· HOLD" in line or "DRY_RUN" in line or "[DEBUG]" in line:
            text.append(line + "\n", style="dim")
        elif "─── " in line:
            text.append(line + "\n", style="bold bright_black")
        else:
            text.append(line + "\n", style="white")
    return text


def _build() -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="pos", ratio=1),
        Layout(name="log", ratio=3),
    )

    # Panel superior: header + tabla
    inner = Layout()
    inner.split_column(
        Layout(Text.from_markup(_header_text(), justify="center"), size=1),
        Layout(_positions_table()),
    )
    layout["pos"].update(
        Panel(
            inner,
            title="[bold cyan]PROMETEUS2  ·  Posiciones Abiertas[/bold cyan]",
            border_style="cyan",
            padding=(0, 1),
        )
    )

    # Panel inferior: log
    layout["log"].update(
        Panel(
            _log_text(),
            title="[bold bright_black]Log[/bold bright_black]",
            border_style="bright_black",
            padding=(0, 1),
        )
    )
    return layout


# ── Hilo de refresco ──────────────────────────────────────────────────────────

_display_active = False   # True solo mientras Live está corriendo


def _refresh_loop(rate: float) -> None:
    global _display_active
    console = Console(highlight=False)
    try:
        with Live(
            _build(),
            console=console,
            screen=False,           # screen=True falla en WSL; False actualiza en-sitio
            refresh_per_second=rate,
            vertical_overflow="visible",
        ) as live:
            _display_active = True
            while _running:
                live.update(_build())
                time.sleep(1.0 / rate)
    except Exception as e:
        import sys as _sys
        print(f"[display] Rich Live falló: {e}", file=_sys.stderr)
    finally:
        _display_active = False


# ── Logging handler ───────────────────────────────────────────────────────────

class DisplayHandler(logging.Handler):
    """
    Redirige logs al panel inferior del display.
    Si el display no está activo (falló o aún no arrancó), escribe a stderr
    para que la terminal nunca quede en silencio.
    """

    def emit(self, record: logging.LogRecord) -> None:
        import sys as _sys
        try:
            msg = self.format(record)
            add_log(msg)
            if not _display_active:
                print(msg, file=_sys.stderr)
        except Exception:
            pass
