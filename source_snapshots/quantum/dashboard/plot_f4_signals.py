"""
plot_f4_signals.py — Visualización de señales F4 en tiempo real.

Lee live_f4_signals.log y genera un gráfico con:
  - Panel superior: precio SOL/USDT con marcadores de señal
  - Panel inferior: buy_score y sell_score con líneas de umbral

Uso:
    python3 plot_f4_signals.py                        # muestra el gráfico
    python3 plot_f4_signals.py --save señales.png     # guarda imagen
    python3 plot_f4_signals.py --watch                # refresca cada 60s
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
LOG_PATH = BASE_DIR.parent / "assets" / "SOLUSDT" / "logs" / "live_f4_signals.log"

DEFAULT_BUY_THR  = 0.825
DEFAULT_SELL_THR = 0.750

# ── parsear log ───────────────────────────────────────────────────────────────

LINE_RE = re.compile(
    r"[★ ]\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+"
    r"(BUY|SELL|HOLD)\s+"
    r"close=([\d.]+)\s+"
    r"buy=([\d.]+)\s+"
    r"sell=([\d.]+)"
)

def parse_log(path: Path) -> pd.DataFrame:
    rows = []
    seen = set()
    with open(path) as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            ts   = m.group(1)
            if ts in seen:
                continue
            seen.add(ts)
            rows.append({
                "timestamp":  pd.to_datetime(ts, utc=True),
                "action":     m.group(2),
                "close":      float(m.group(3)),
                "buy_score":  float(m.group(4)),
                "sell_score": float(m.group(5)),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ── plot ──────────────────────────────────────────────────────────────────────

def plot(df: pd.DataFrame, buy_thr=DEFAULT_BUY_THR, sell_thr=DEFAULT_SELL_THR,
         save_path: str | None = None):
    if df.empty:
        print("Sin datos para graficar.")
        return

    ts     = df["timestamp"]
    close  = df["close"]
    b_sc   = df["buy_score"]
    s_sc   = df["sell_score"]
    action = df["action"]

    buys  = df[action == "BUY"]
    sells = df[action == "SELL"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 2]},
    )
    fig.patch.set_facecolor("#0e1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1a1d27")
        ax.tick_params(colors="#cccccc")
        ax.spines[:].set_color("#333344")
        ax.yaxis.label.set_color("#cccccc")
        ax.xaxis.label.set_color("#cccccc")
        ax.title.set_color("#eeeeee")

    # ── panel superior: precio ────────────────────────────────────────────────
    ax1.plot(ts, close, color="#4fc3f7", linewidth=1.2, label="SOL/USDT")
    ax1.fill_between(ts, close, close.min() * 0.999, alpha=0.08, color="#4fc3f7")

    # Colorear fondo según buy_score dominante
    for i in range(len(df) - 1):
        t0, t1 = ts.iloc[i], ts.iloc[i + 1]
        bs = b_sc.iloc[i]
        ss = s_sc.iloc[i]
        if bs > ss:
            col = f"#00e676{min(int(bs * 200), 60):02x}"   # verde proporcional
        else:
            col = f"#ff1744{min(int(ss * 200), 60):02x}"   # rojo proporcional
        ax1.axvspan(t0, t1, color=col, alpha=0.25, linewidth=0)

    # Marcadores de trade
    if not buys.empty:
        ax1.scatter(buys["timestamp"], buys["close"],
                    marker="^", color="#00e676", s=120, zorder=5,
                    label=f"BUY (≥{buy_thr})")
    if not sells.empty:
        ax1.scatter(sells["timestamp"], sells["close"],
                    marker="v", color="#ff1744", s=120, zorder=5,
                    label=f"SELL (≥{sell_thr})")

    ax1.set_ylabel("Precio (USDT)", fontsize=11)
    ax1.set_title(
        f"SOL/USDT 5m — Señales F4  |  {len(df)} barras  |  "
        f"BUY★={len(buys)}  SELL★={len(sells)}",
        fontsize=13, pad=10,
    )
    ax1.legend(loc="upper left", facecolor="#1a1d27", edgecolor="#333344",
               labelcolor="#cccccc", fontsize=10)
    ax1.grid(axis="y", color="#2a2d3a", linewidth=0.5)

    # ── panel inferior: scores ────────────────────────────────────────────────
    ax2.plot(ts, b_sc, color="#00e676", linewidth=1.4, label="buy_score", alpha=0.9)
    ax2.fill_between(ts, b_sc, 0, alpha=0.12, color="#00e676")
    ax2.plot(ts, s_sc, color="#ff5252", linewidth=1.4, label="sell_score", alpha=0.9)
    ax2.fill_between(ts, s_sc, 0, alpha=0.12, color="#ff5252")

    # Umbrales
    ax2.axhline(buy_thr,  color="#00e676", linestyle="--", linewidth=1.0, alpha=0.7,
                label=f"BUY thr={buy_thr}")
    ax2.axhline(sell_thr, color="#ff5252", linestyle="--", linewidth=1.0, alpha=0.7,
                label=f"SELL thr={sell_thr}")

    # Zona de activación (score encima del umbral)
    ax2.fill_between(ts, b_sc, buy_thr,
                     where=(b_sc > buy_thr), interpolate=True,
                     alpha=0.35, color="#00e676", label="_nolegend_")
    ax2.fill_between(ts, s_sc, sell_thr,
                     where=(s_sc > sell_thr), interpolate=True,
                     alpha=0.35, color="#ff5252", label="_nolegend_")

    # Annotaciones de score en puntos máximos de buy
    top_buy = df.nlargest(min(5, len(df)), "buy_score")
    for _, row in top_buy.iterrows():
        ax2.annotate(
            f"{row['buy_score']:.3f}",
            xy=(row["timestamp"], row["buy_score"]),
            xytext=(0, 6), textcoords="offset points",
            fontsize=7.5, color="#00e676", ha="center",
        )

    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Score", fontsize=11)
    ax2.legend(loc="upper left", facecolor="#1a1d27", edgecolor="#333344",
               labelcolor="#cccccc", fontsize=10, ncol=2)
    ax2.grid(axis="y", color="#2a2d3a", linewidth=0.5)

    # Eje X con formato de hora
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate(rotation=30, ha="right")

    # Subtítulo con rango de tiempo
    t_start = ts.iloc[0].strftime("%Y-%m-%d %H:%M")
    t_end   = ts.iloc[-1].strftime("%H:%M UTC")
    fig.text(0.5, 0.01, f"{t_start} → {t_end} UTC", ha="center",
             fontsize=9, color="#888888")

    plt.tight_layout(rect=[0, 0.02, 1, 1])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Guardado en {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log",       type=str, default=str(LOG_PATH), help="Ruta al log")
    parser.add_argument("--save",      type=str, default=None,          help="Guardar imagen")
    parser.add_argument("--watch",     action="store_true",             help="Refrescar cada 60s")
    parser.add_argument("--buy-thr",   type=float, default=DEFAULT_BUY_THR)
    parser.add_argument("--sell-thr",  type=float, default=DEFAULT_SELL_THR)
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"Log no encontrado: {log_path}")
        return

    if args.watch:
        print(f"Modo watch — refrescando cada 60s. Ctrl+C para salir.")
        save = args.save or "/tmp/f4_signals_live.png"
        while True:
            df = parse_log(log_path)
            print(f"  {pd.Timestamp.now().strftime('%H:%M:%S')} — {len(df)} barras en log")
            plot(df, args.buy_thr, args.sell_thr, save_path=save)
            time.sleep(60)
    else:
        df = parse_log(log_path)
        print(f"{len(df)} barras cargadas del log.")
        plot(df, args.buy_thr, args.sell_thr, save_path=args.save)


if __name__ == "__main__":
    main()
