import os
import time
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.signal import argrelextrema
from datetime import datetime, timezone

SYMBOL   = "SOL"
INTERVAL = "5m"
ORDER    = 3

def get_klines_full(symbol: str, interval: str = "5m") -> pd.DataFrame:
    """Descarga todos los datos disponibles en Binance para el par, paginando hacia atrás."""
    url    = "https://api.binance.com/api/v3/klines"
    cols   = ["open_time","open","high","low","close","volume",
              "close_time","quote_volume","trades",
              "taker_buy_base","taker_buy_quote","ignore"]
    chunks = []
    end_time = None

    print(f"Descargando datos históricos de {symbol}USDT [{interval}]...")
    while True:
        params = {"symbol": f"{symbol.upper()}USDT", "interval": interval, "limit": 1000}
        if end_time:
            params["endTime"] = end_time

        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            break

        chunks.append(data)
        earliest = data[0][0]

        if len(data) < 1000:
            break

        end_time = earliest - 1
        time.sleep(0.12)

    if not chunks:
        raise RuntimeError("No se obtuvieron datos de Binance.")

    all_rows = [row for chunk in reversed(chunks) for row in chunk]
    df = pd.DataFrame(all_rows, columns=cols)
    df["open_time"]  = pd.to_datetime(df["open_time"],  unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for col in ["open","high","low","close","volume","quote_volume",
                "taker_buy_base","taker_buy_quote"]:
        df[col] = df[col].astype(float)

    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    print(f"  Total velas: {len(df)} | {df['open_time'].iloc[0]} → {df['open_time'].iloc[-1]}")
    return df


def compute_volatility(df: pd.DataFrame, window: int = 10) -> pd.Series:
    log_ret = np.log(df["close"] / df["close"].shift(1))
    return log_ret.rolling(window=window, min_periods=1).std() * np.sqrt(window)


def find_extrema(prices: np.ndarray, order: int = ORDER):
    max_idx = argrelextrema(prices, np.greater, order=order)[0]
    min_idx = argrelextrema(prices, np.less,    order=order)[0]
    return max_idx, min_idx


def plot_extrema(df: pd.DataFrame, max_idx: np.ndarray, min_idx: np.ndarray, symbol: str) -> str:
    fig, ax = plt.subplots(figsize=(24, 7))
    ax.plot(df["open_time"], df["close"], color="steelblue", linewidth=0.6, label="Close")
    ax.scatter(df["open_time"].iloc[max_idx], df["close"].iloc[max_idx],
               color="limegreen", marker="^", s=18, zorder=5, label="Máximo")
    ax.scatter(df["open_time"].iloc[min_idx], df["close"].iloc[min_idx],
               color="tomato",    marker="v", s=18, zorder=5, label="Mínimo")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d", tz=timezone.utc))
    plt.xticks(rotation=45, ha="right", fontsize=7)
    ax.set_title(f"{symbol}/USDT — 5 min | Máximos y mínimos relativos (order={ORDER})",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Tiempo (UTC)")
    ax.set_ylabel("Precio (USDT)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.2, linestyle="--")
    plt.tight_layout()

    path = os.path.join(os.path.dirname(__file__), f"{symbol}USDT_5min_extremos.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(s: str = SYMBOL) -> pd.DataFrame:
    df = get_klines_full(s, INTERVAL)

    prices           = df["close"].values
    max_idx, min_idx = find_extrema(prices)
    print(f"  Máximos: {len(max_idx)} | Mínimos: {len(min_idx)}")

    img_path = plot_extrema(df, max_idx, min_idx, s)
    print(f"  Gráfico: {img_path}")

    df["volatility"]       = compute_volatility(df)
    df["vwap"]             = df["quote_volume"] / df["volume"]
    df["taker_sell_volume"]= df["volume"] - df["taker_buy_base"]
    df["delta"]            = df["taker_buy_base"] - df["taker_sell_volume"]
    df["type"]             = ""
    df.loc[max_idx, "type"] = "max"
    df.loc[min_idx, "type"] = "min"

    out = df.rename(columns={
        "open_time":       "timestamp",
        "trades":          "n_trades",
        "quote_volume":    "volume_usd",
        "taker_buy_base":  "taker_buy_volume",
    })[[
        "timestamp", "open", "high", "low", "close",
        "volume", "n_trades", "vwap", "volume_usd",
        "taker_buy_volume", "taker_sell_volume", "delta",
        "volatility", "type",
    ]]

    csv_path = os.path.join(os.path.dirname(__file__), f"{s}USDT_5min_full.csv")
    out.to_csv(csv_path, index=False)
    print(f"  CSV guardado: {csv_path}")

    return df


if __name__ == "__main__":
    run()
