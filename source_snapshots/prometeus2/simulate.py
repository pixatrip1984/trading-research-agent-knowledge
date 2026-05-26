"""
simulate.py — Simulación de trades sobre datos históricos reales.

Genera señales del ensemble IL+RL sobre klines de Binance, simula operaciones
con el motor PPL (Progressive Profit Lock) y calcula PnL neto con tarifas reales.

Uso:
    python simulate.py                          # 900 velas, threshold del config
    python simulate.py --bars 900 --thr 0.74   # parámetros explícitos
    python simulate.py --sweep                  # barrido de umbral 0.62–0.84
    python simulate.py --symbol ETH --bars 500
"""
import sys
import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parent
QUANTUM = ROOT.parent / "quantum"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(QUANTUM))

import config
from core.profit_engine    import FeeModel, PPLConfig, ProfitEngine
from model_signal.bridge   import signal_to_bybit_side
from live_signal import (
    fetch_klines, build_features, run_inference, load_ensemble,
    N_LOOKBACK, ENSEMBLE_WEIGHTS,
)

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console(highlight=False)

# ── Constantes de simulación ──────────────────────────────────────────────────

ATR_PERIOD = config.ATR_PERIOD
LEVERAGE   = config.LEVERAGE
POS_USDT   = config.POSITION_USDT
COOLDOWN   = config.COOLDOWN_CANDLES

FEE = FeeModel(entry_type="maker", exit_type="taker")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _atr_series(df: pd.DataFrame, period: int = ATR_PERIOD) -> np.ndarray:
    """Calcula ATR exponencial para todos los bars del df."""
    hi  = df["high"].values
    lo  = df["low"].values
    cl  = df["close"].values
    prev_cl = np.concatenate([[cl[0]], cl[:-1]])
    tr  = np.maximum.reduce([hi - lo, np.abs(hi - prev_cl), np.abs(lo - prev_cl)])
    atr = np.full(len(tr), np.nan)
    for i, v in enumerate(tr):
        if i == 0:
            atr[i] = v
        else:
            atr[i] = atr[i-1] * (1 - 2 / (period + 1)) + v * (2 / (period + 1))
    return atr


def _roi_pct(side: str, price: float, entry: float) -> float:
    """ROI % sobre margen (incluye apalancamiento)."""
    raw = (price - entry) / entry if side == "Buy" else (entry - price) / entry
    return raw * LEVERAGE * 100.0


def _signals_with_idx(
    df: pd.DataFrame,
    ensemble: list,
    threshold: float,
) -> list[tuple[int, dict]]:
    """
    Genera señales para todos los bars válidos del df.
    Retorna lista de (bar_idx, signal_dict) ordenada cronológicamente.
    """
    X_raw, feat_names = build_features(df)
    valid_mask = ~np.any(np.isnan(X_raw), axis=1)
    valid_idx  = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return []
    signals = run_inference(df, ensemble, threshold=threshold, n_bars=len(valid_idx))
    return list(zip(valid_idx.tolist(), signals))


# ── Registro de un trade ──────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    idx:        int
    timestamp:  str
    side:       str
    confidence: float
    entry:      float
    exit_price: float
    exit_reason: str         # "TP" | "SL" | "END" (sin cerrar al acabar el df)
    exit_phase: int
    gross_pnl:  float
    fees_usdt:  float
    net_pnl:    float
    candles:    int
    phases_hit: list[int] = field(default_factory=list)


# ── Simulación de un solo trade ───────────────────────────────────────────────

def _simulate_trade(
    df: pd.DataFrame,
    atr_arr: np.ndarray,
    entry_bar: int,
    side: str,
    confidence: float,
    engine: ProfitEngine,
) -> TradeRecord | None:
    """
    Simula un trade desde `entry_bar` hasta que se cierra (TP/SL) o acaba el df.

    Reglas de simulación:
      · La evaluación PPL usa el cierre de la vela ANTERIOR para evitar
        lookahead intra-barra.
      · Dentro de cada vela, si SL y TP son golpeados, gana el SL (peor caso).
      · El TP no se mueve (es el target inicial ATR).
    """
    row0   = df.iloc[entry_bar]
    entry  = float(row0["close"])
    ts     = str(row0["timestamp"])[:16]

    atr0   = atr_arr[entry_bar]
    if math.isnan(atr0) or atr0 <= 0:
        return None

    tp, sl = engine.entry_levels(entry, atr0, side)

    # Nocional y qty para cálculo de PnL
    notional = POS_USDT * LEVERAGE
    qty      = notional / entry

    phase      = 0
    current_sl = sl
    phases_hit: list[int] = []

    for sim_bar in range(entry_bar + 1, len(df)):
        # ── Evaluar PPL con cierre de la vela ANTERIOR ────────────────────────
        prev      = df.iloc[sim_bar - 1]
        prev_atr  = atr_arr[sim_bar - 1]
        roi_prev  = _roi_pct(side, float(prev["close"]), entry)

        if not math.isnan(prev_atr) and prev_atr > 0:
            action = engine.evaluate(
                float(prev["close"]), prev_atr,
                entry, side, current_sl, phase, roi_prev,
            )
            if action.action == "TRAIL_SL" and action.new_sl is not None:
                current_sl = action.new_sl
                if action.new_phase > phase:
                    phases_hit.append(action.new_phase)
                phase = action.new_phase

        # ── Comprobar hits en la vela actual (high/low) ───────────────────────
        candle  = df.iloc[sim_bar]
        hi, lo  = float(candle["high"]), float(candle["low"])

        if side == "Buy":
            sl_hit = lo <= current_sl
            tp_hit = hi >= tp
        else:
            sl_hit = hi >= current_sl
            tp_hit = lo <= tp

        if sl_hit and tp_hit:
            # Ambos golpeados en la misma vela → SL primero (conservador)
            exit_price  = current_sl
            exit_reason = "SL"
        elif sl_hit:
            exit_price  = current_sl
            exit_reason = "SL"
        elif tp_hit:
            exit_price  = tp
            exit_reason = "TP"
        else:
            continue

        gross    = FEE.net_pnl(entry, exit_price, qty, side) + FEE.fees_usdt(notional)
        fees_u   = FEE.fees_usdt(notional)
        net      = FEE.net_pnl(entry, exit_price, qty, side)
        candles  = sim_bar - entry_bar

        return TradeRecord(
            idx=entry_bar, timestamp=ts, side=side, confidence=confidence,
            entry=entry, exit_price=exit_price,
            exit_reason=exit_reason, exit_phase=phase,
            gross_pnl=round(gross, 4), fees_usdt=round(fees_u, 4),
            net_pnl=round(net, 4), candles=candles, phases_hit=phases_hit,
        )

    # Trade abierto al acabar el df → cierre al precio de cierre del último bar
    last = df.iloc[-1]
    exit_price  = float(last["close"])
    gross    = FEE.net_pnl(entry, exit_price, qty, side) + FEE.fees_usdt(notional)
    fees_u   = FEE.fees_usdt(notional)
    net      = FEE.net_pnl(entry, exit_price, qty, side)
    return TradeRecord(
        idx=entry_bar, timestamp=ts, side=side, confidence=confidence,
        entry=entry, exit_price=exit_price,
        exit_reason="END", exit_phase=phase,
        gross_pnl=round(gross, 4), fees_usdt=round(fees_u, 4),
        net_pnl=round(net, 4), candles=len(df) - 1 - entry_bar,
        phases_hit=phases_hit,
    )


# ── Simulación completa ───────────────────────────────────────────────────────

def run_simulation(
    df:        pd.DataFrame,
    ensemble:  list,
    threshold: float,
    engine:    ProfitEngine,
) -> list[TradeRecord]:
    """
    Genera señales y simula todos los trades con una sola pasada.
    Respeta cooldown y el principio de una sola posición abierta.
    """
    atr_arr   = _atr_series(df)
    pairs     = _signals_with_idx(df, ensemble, threshold)
    trades    = []
    cooldown  = 0
    last_exit = -1   # bar index donde cerró el último trade

    for bar_idx, sig in pairs:
        # Solo las señales por encima del umbral
        if not sig.get("above_thr"):
            continue
        # Cooldown y no abrir mientras hay trade en curso
        if bar_idx <= last_exit + cooldown:
            continue

        side = signal_to_bybit_side(sig["action"])
        if not side:
            continue

        record = _simulate_trade(df, atr_arr, bar_idx, side, sig["confidence"], engine)
        if record is None:
            continue

        trades.append(record)
        last_exit = bar_idx + record.candles
        cooldown  = COOLDOWN

    return trades


# ── Estadísticas ──────────────────────────────────────────────────────────────

def _stats(trades: list[TradeRecord]) -> dict:
    if not trades:
        return {}
    net_vals   = [t.net_pnl  for t in trades]
    gross_vals = [t.gross_pnl for t in trades]
    fee_vals   = [t.fees_usdt for t in trades]

    wins  = [v for v in net_vals if v > 0]
    losss = [v for v in net_vals if v <= 0]

    gross_wins  = sum(wins)
    gross_losss = abs(sum(losss))

    # Drawdown máximo (sobre PnL acumulado)
    cumulative = np.cumsum(net_vals)
    peak       = np.maximum.accumulate(cumulative)
    drawdown   = (cumulative - peak)
    max_dd     = float(drawdown.min())

    return {
        "n":           len(trades),
        "wins":        len(wins),
        "losses":      len(losss),
        "wr":          len(wins) / len(trades) * 100,
        "net_total":   sum(net_vals),
        "gross_total": sum(gross_vals),
        "fees_total":  sum(fee_vals),
        "avg_win":     sum(wins)  / len(wins)  if wins  else 0.0,
        "avg_loss":    sum(losss) / len(losss) if losss else 0.0,
        "profit_factor": gross_wins / gross_losss if gross_losss > 0 else float("inf"),
        "max_dd":      max_dd,
        "avg_candles": sum(t.candles for t in trades) / len(trades),
    }


# ── Renderizado Rich ──────────────────────────────────────────────────────────

def _render_trades(trades: list[TradeRecord], threshold: float, symbol: str) -> None:
    if not trades:
        console.print("[yellow]No se generaron trades con este umbral.[/yellow]")
        return

    t = Table(
        title=f"[bold cyan]Trades simulados — {symbol}/USDT  thr={threshold}[/bold cyan]",
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
        show_header=True,
        expand=True,
        padding=(0, 1),
    )
    t.add_column("#",        justify="right",  min_width=3)
    t.add_column("Timestamp",                  min_width=14)
    t.add_column("Lado",     justify="center", min_width=5)
    t.add_column("Conf",     justify="right",  min_width=6)
    t.add_column("Entrada",  justify="right",  min_width=9)
    t.add_column("Salida",   justify="right",  min_width=9)
    t.add_column("Razón",    justify="center", min_width=6)
    t.add_column("Fase",     justify="center", min_width=5)
    t.add_column("Bruto",    justify="right",  min_width=8)
    t.add_column("Fees",     justify="right",  min_width=7)
    t.add_column("Neto",     justify="right",  min_width=8)
    t.add_column("Velas",    justify="right",  min_width=5)

    for i, tr in enumerate(trades, 1):
        sc   = "bright_green" if tr.side == "Buy" else "bright_red"
        nc   = "green"        if tr.net_pnl >= 0   else "red"
        bc   = "green"        if tr.gross_pnl >= 0 else "red"
        rsym = "✓ TP" if tr.exit_reason == "TP" else ("~ END" if tr.exit_reason == "END" else "✗ SL")
        rc   = "green" if tr.exit_reason == "TP" else ("yellow" if tr.exit_reason == "END" else "red")

        phases_str = ",".join(str(p) for p in tr.phases_hit) if tr.phases_hit else "—"

        t.add_row(
            str(i),
            tr.timestamp,
            f"[{sc}]{tr.side}[/{sc}]",
            f"{tr.confidence:.3f}",
            f"{tr.entry:.4f}",
            f"{tr.exit_price:.4f}",
            f"[{rc}]{rsym}[/{rc}]",
            phases_str,
            f"[{bc}]{tr.gross_pnl:+.4f}[/{bc}]",
            f"[dim]-{abs(tr.fees_usdt):.4f}[/dim]",
            f"[{nc}]{tr.net_pnl:+.4f}[/{nc}]",
            str(tr.candles),
        )

    console.print(t)


def _render_summary(stats: dict, ppl_info: dict, symbol: str) -> None:
    if not stats:
        return

    wr_c   = "green" if stats["wr"] >= 60 else ("yellow" if stats["wr"] >= 50 else "red")
    net_c  = "green" if stats["net_total"] >= 0 else "red"
    dd_c   = "red"   if stats["max_dd"] < -2 else "yellow"
    pf_c   = "green" if stats["profit_factor"] >= 1.5 else "yellow"

    lines = [
        f"[bold]Operaciones:[/bold] {stats['n']}   "
        f"[green]Ganadoras: {stats['wins']} ({stats['wr']:.1f}%)[/green]   "
        f"[red]Perdedoras: {stats['losses']} ({100-stats['wr']:.1f}%)[/red]",

        f"[bold]PnL:[/bold]  "
        f"Bruto [{('green' if stats['gross_total']>=0 else 'red')}]{stats['gross_total']:+.4f} USDT[/]   "
        f"Fees [dim]-{abs(stats['fees_total']):.4f} USDT[/dim]   "
        f"Neto [{net_c}]{stats['net_total']:+.4f} USDT[/{net_c}]",

        f"[bold]Avg:[/bold]  "
        f"[green]Win {stats['avg_win']:+.4f}[/green]   "
        f"[red]Loss {stats['avg_loss']:+.4f}[/red]   "
        f"[{pf_c}]Factor {stats['profit_factor']:.2f}[/{pf_c}]   "
        f"[{dd_c}]Max DD {stats['max_dd']:.4f}[/{dd_c}]   "
        f"Duración media: {stats['avg_candles']:.1f} velas",

        "",
        f"[dim]Break-even ROI: {ppl_info['breakeven_roi']:.3f}%  │  "
        f"Fase 1≥{ppl_info['phase1_trigger']:.3f}%  │  "
        f"Fase 2≥{ppl_info['phase2_trigger']:.3f}%  │  "
        f"Fase 3≥{ppl_info['phase3_trigger']:.3f}%  │  "
        f"Fase 4≥{ppl_info['phase4_trigger']:.3f}%[/dim]",
    ]

    console.print(Panel(
        "\n".join(lines),
        title=f"[bold]Resumen — {symbol}/USDT  ${POS_USDT}×{LEVERAGE}x  "
              f"fees {ppl_info['round_trip_pct']:.4f}%[/bold]",
        border_style="cyan",
        padding=(0, 2),
    ))


def _render_sweep(
    df:       pd.DataFrame,
    ensemble: list,
    engine:   ProfitEngine,
    symbol:   str,
    thresholds: list[float],
) -> None:
    console.print("\n[bold cyan]Barrido de umbral de confianza[/bold cyan]")

    t = Table(
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
        expand=False,
        padding=(0, 2),
    )
    t.add_column("Umbral",    justify="center", min_width=8)
    t.add_column("Trades",    justify="right",  min_width=7)
    t.add_column("WR %",      justify="right",  min_width=7)
    t.add_column("Bruto",     justify="right",  min_width=10)
    t.add_column("Fees",      justify="right",  min_width=9)
    t.add_column("Neto",      justify="right",  min_width=10)
    t.add_column("Factor",    justify="right",  min_width=7)
    t.add_column("Max DD",    justify="right",  min_width=8)
    t.add_column("Avg velas", justify="right",  min_width=9)

    best_neto = -float("inf")
    rows_data = []

    for thr in thresholds:
        trades = run_simulation(df, ensemble, thr, engine)
        s = _stats(trades)
        if not s:
            rows_data.append((thr, None))
            continue
        if s["net_total"] > best_neto:
            best_neto = s["net_total"]
        rows_data.append((thr, s))

    for thr, s in rows_data:
        if s is None:
            t.add_row(
                f"{thr:.3f}", "0", "—", "—", "—", "—", "—", "—", "—",
            )
            continue
        nc  = "green" if s["net_total"] >= 0 else "red"
        wr_c = "green" if s["wr"] >= 60 else ("yellow" if s["wr"] >= 50 else "red")
        star = " ★" if abs(s["net_total"] - best_neto) < 0.001 else ""
        t.add_row(
            f"[bold]{thr:.3f}{star}[/bold]" if star else f"{thr:.3f}",
            str(s["n"]),
            f"[{wr_c}]{s['wr']:.1f}%[/{wr_c}]",
            f"{s['gross_total']:+.4f}",
            f"[dim]-{abs(s['fees_total']):.4f}[/dim]",
            f"[{nc}]{s['net_total']:+.4f}[/{nc}]",
            f"{s['profit_factor']:.2f}",
            f"{s['max_dd']:.4f}",
            f"{s['avg_candles']:.1f}",
        )

    console.print(t)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulación de señales IL+RL con PPL y tarifas reales"
    )
    parser.add_argument("--symbol",  default="SOL",                  help="Símbolo base")
    parser.add_argument("--bars",    type=int, default=900,          help="Velas a descargar (máx 1000)")
    parser.add_argument("--thr",     type=float, default=config.SIGNAL_THRESHOLD,
                        help="Umbral de confianza")
    parser.add_argument("--interval", default="5m",                  help="Timeframe")
    parser.add_argument("--sweep",   action="store_true",            help="Barrido de umbrales 0.62–0.84")
    parser.add_argument("--no-trades", action="store_true",          help="Omite tabla de trades individuales")
    args = parser.parse_args()

    console.print(f"\n[bold cyan]━━ PROMETEUS2 · Simulador ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/bold cyan]")
    console.print(f"  Símbolo: [bold]{args.symbol}/USDT[/bold]  Timeframe: {args.interval}  "
                  f"Barras: {args.bars}  Threshold: {args.thr}")

    # ── Carga datos y ensemble ────────────────────────────────────────────────
    console.print(f"  Descargando klines…", end=" ")
    df = fetch_klines(args.symbol, interval=args.interval, limit=args.bars)
    console.print(f"[green]{len(df)} velas[/green]  "
                  f"[dim]{str(df['timestamp'].iloc[0])[:16]} → {str(df['timestamp'].iloc[-1])[:16]}[/dim]")

    n_signal_bars = sum(1 for v in ~np.any(np.isnan(build_features(df)[0]), axis=1) if v)
    console.print(f"  Barras válidas para señal: [bold]{n_signal_bars}[/bold]  "
                  f"(≥{N_LOOKBACK} lookback requerido)")

    console.print("  Cargando ensemble… ", end=" ")
    ensemble = load_ensemble()
    console.print(f"[green]listo[/green]  [dim]{list(ENSEMBLE_WEIGHTS.keys())}[/dim]\n")

    # ── Motor PPL ─────────────────────────────────────────────────────────────
    engine   = ProfitEngine(fee_model=FEE, leverage=LEVERAGE)
    ppl_info = engine.phase_thresholds()

    # ── Simulación principal ──────────────────────────────────────────────────
    trades = run_simulation(df, ensemble, args.thr, engine)
    stats  = _stats(trades)

    if not args.no_trades:
        _render_trades(trades, args.thr, args.symbol)

    _render_summary(stats, ppl_info, args.symbol)

    # ── Barrido de umbrales ───────────────────────────────────────────────────
    if args.sweep:
        sweep_thresholds = [round(v, 3) for v in np.arange(0.620, 0.850, 0.020)]
        _render_sweep(df, ensemble, engine, args.symbol, sweep_thresholds)

    console.print()


if __name__ == "__main__":
    main()
