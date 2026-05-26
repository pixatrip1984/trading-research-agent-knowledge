"""
Descarga BTCUSDT + ETHUSDT + SOLUSDT a 1h desde Binance Vision
y los combina en un CSV largo con columna symbol.

Reutiliza el cache existente en BTCUSDT/data/_cache/.
"""

from __future__ import annotations

import calendar
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
SYMBOLS    = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL   = "1h"
START_DATE = date(2021, 1, 1)
END_DATE   = date(2026, 4, 26)

BASE      = "https://data.binance.vision/data/spot"
CACHE_DIR = Path(os.getenv("CACHE_DIR", "/home/dell/space/quantum/assets/BTCUSDT/data/_cache"))
OUT_PATH  = Path(os.getenv("OUT_PATH",  "/home/dell/space/quantum/assets/multi/data/multi_1h_20210101_20260426.csv"))

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def month_iter(start: date, end: date):
    cur = date(start.year, start.month, 1)
    last = date(end.year, end.month, 1)
    while cur <= last:
        yield cur.year, cur.month
        cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)

def days_in_month(y, m): return calendar.monthrange(y, m)[1]

def download_bytes(url: str) -> bytes | None:
    try:
        with urlopen(url, timeout=60) as r: return r.read()
    except HTTPError as e:
        if e.code == 404: return None
        raise

def load_zip(payload: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as fh:
            return pd.read_csv(fh, header=None, names=COLUMNS)

def cached(url: str, cache_name: str) -> pd.DataFrame | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / cache_name
    if p.exists() and p.stat().st_size > 0:
        payload = p.read_bytes()
    else:
        payload = download_bytes(url)
        if payload is None: return None
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(payload); tmp.replace(p)
    return load_zip(payload)

def parse_ts(series: pd.Series) -> pd.Series:
    nums = pd.to_numeric(series, errors="coerce")
    out  = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    us   = nums > 10**14
    if us.any():  out[us]  = pd.to_datetime(nums[us],  unit="us", utc=True)
    if (~us).any(): out[~us] = pd.to_datetime(nums[~us], unit="ms", utc=True)
    return out

def normalize(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    for c in ["open","high","low","close","volume","quote_volume","taker_buy_base","taker_buy_quote"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["trades"] = pd.to_numeric(raw["trades"], errors="coerce").fillna(0).astype(int)
    out = pd.DataFrame({
        "timestamp":      parse_ts(raw["open_time"]),
        "symbol":         symbol,
        "open":           raw["open"].astype(float),
        "high":           raw["high"].astype(float),
        "low":            raw["low"].astype(float),
        "close":          raw["close"].astype(float),
        "volume":         raw["volume"].astype(float),
        "quote_volume":   raw["quote_volume"].astype(float),
        "trades":         raw["trades"].astype(int),
        "taker_buy_base": raw["taker_buy_base"].astype(float),
        "taker_buy_quote":raw["taker_buy_quote"].astype(float),
    })
    return out

# ── Descarga por símbolo ───────────────────────────────────────────────────────
def fetch_symbol(symbol: str) -> pd.DataFrame:
    print(f"\n  [{symbol}]")
    frames = []
    today_month = date.today().replace(day=1)

    for year, month in month_iter(START_DATE, END_DATE):
        m_start  = date(year, month, 1)
        m_end    = date(year, month, days_in_month(year, month))
        full_month = (START_DATE <= m_start and m_end <= END_DATE and m_end < today_month)

        if full_month:
            name = f"{symbol}-{INTERVAL}-{year:04d}-{month:02d}.zip"
            url  = f"{BASE}/monthly/klines/{symbol}/{INTERVAL}/{name}"
            print(f"    monthly {year:04d}-{month:02d}", end="", flush=True)
            df = cached(url, name)
            if df is not None: frames.append(df); print(" ✓")
            else: print(" 404")
            continue

        first = max(START_DATE, m_start)
        last  = min(END_DATE, m_end)
        cur   = first
        while cur <= last:
            name = f"{symbol}-{INTERVAL}-{cur:%Y-%m-%d}.zip"
            url  = f"{BASE}/daily/klines/{symbol}/{INTERVAL}/{name}"
            print(f"    daily {cur}", end="", flush=True)
            df = cached(url, name)
            if df is not None: frames.append(df); print(" ✓")
            else: print(" 404")
            cur += timedelta(days=1)

    if not frames:
        raise RuntimeError(f"No se descargó nada para {symbol}")

    raw = pd.concat(frames, ignore_index=True)
    out = normalize(raw, symbol)
    start_ts = pd.Timestamp(datetime.combine(START_DATE, datetime.min.time(), tzinfo=timezone.utc))
    end_ts   = pd.Timestamp(datetime.combine(END_DATE + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc))
    out = out[(out["timestamp"] >= start_ts) & (out["timestamp"] < end_ts)]
    out = out.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    print(f"    → {len(out):,} barras  {out['timestamp'].min()} → {out['timestamp'].max()}")
    return out

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Descargando {SYMBOLS} {INTERVAL}: {START_DATE} → {END_DATE}")
    all_frames = []
    for sym in SYMBOLS:
        df = fetch_symbol(sym)
        all_frames.append(df)

    combined = (
        pd.concat(all_frames, ignore_index=True)
        .sort_values(["timestamp", "symbol"])
        .reset_index(drop=True)
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(OUT_PATH.parent), suffix=".tmp")
    import os as _os; _os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    combined.to_csv(tmp_path, index=False)
    tmp_path.replace(OUT_PATH)

    print(f"\n✓  Guardado: {OUT_PATH}")
    print(f"   Total filas: {len(combined):,}")
    for sym in SYMBOLS:
        n = (combined["symbol"] == sym).sum()
        print(f"   {sym}: {n:,} barras")

if __name__ == "__main__":
    main()
