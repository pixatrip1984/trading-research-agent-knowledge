"""
Download Binance public kline archives for a clean low-timeframe branch.

Default scope is intentionally bounded for the first 1m probe:
  SOLUSDT 1m, 2024-07-01 through 2026-04-20.

Output schema matches the local 5m CSV columns used by the training scripts:
timestamp, open, high, low, close, volume, n_trades, vwap, volume_usd,
taker_buy_volume, taker_sell_volume, delta.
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


SYMBOL = os.getenv("SYMBOL", "SOLUSDT")
INTERVAL = os.getenv("INTERVAL", "1m")
START_DATE = date.fromisoformat(os.getenv("START_DATE", "2024-07-01"))
END_DATE = date.fromisoformat(os.getenv("END_DATE", "2026-04-20"))
OUT_PATH = Path(
    os.getenv(
        "OUT_PATH",
        f"/home/dell/space/quantum/assets/SOLUSDT/data/lowtf/{SYMBOL}_{INTERVAL}_{START_DATE:%Y%m%d}_{END_DATE:%Y%m%d}_binance.csv",
    )
)
CACHE_DIR = Path(os.getenv("CACHE_DIR", "/home/dell/space/quantum/assets/SOLUSDT/data/lowtf/_cache"))

BASE = "https://data.binance.vision/data/spot"
COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def month_iter(start: date, end: date):
    cur = date(start.year, start.month, 1)
    last = date(end.year, end.month, 1)
    while cur <= last:
        yield cur.year, cur.month
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)


def days_in_month(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def download_bytes(url: str) -> bytes | None:
    try:
        with urlopen(url, timeout=60) as resp:
            return resp.read()
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def load_zip_csv(payload: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(payload)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:
            raise RuntimeError("zip archive did not contain a csv")
        with zf.open(names[0]) as fh:
            return pd.read_csv(fh, header=None, names=COLUMNS)


def cached_archive(url: str, cache_name: str) -> pd.DataFrame | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / cache_name
    if cache_path.exists() and cache_path.stat().st_size > 0:
        payload = cache_path.read_bytes()
    else:
        payload = download_bytes(url)
        if payload is None:
            return None
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(cache_path)
    return load_zip_csv(payload)


def parse_time(values: pd.Series) -> pd.Series:
    # Binance archive timestamps may be milliseconds or microseconds, and the
    # unit can differ across archive months. Parse by row magnitude.
    nums = pd.to_numeric(values, errors="coerce")
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    mask_us = nums > 10**14
    if mask_us.any():
        out.loc[mask_us] = pd.to_datetime(nums.loc[mask_us], unit="us", utc=True)
    if (~mask_us).any():
        out.loc[~mask_us] = pd.to_datetime(nums.loc[~mask_us], unit="ms", utc=True)
    return out


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["timestamp"] = parse_time(raw["open_time"])
    for col in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["n_trades"] = pd.to_numeric(raw["n_trades"], errors="coerce").fillna(0).astype(int)

    out["open"] = raw["open"].astype(float)
    out["high"] = raw["high"].astype(float)
    out["low"] = raw["low"].astype(float)
    out["close"] = raw["close"].astype(float)
    out["volume"] = raw["volume"].astype(float)
    out["n_trades"] = raw["n_trades"].astype(int)
    out["vwap"] = pd.to_numeric(raw["quote_volume"] / raw["volume"].replace(0, float("nan")), errors="coerce")
    out["volume_usd"] = raw["quote_volume"].astype(float)
    out["taker_buy_volume"] = raw["taker_buy_volume"].astype(float)
    out["taker_sell_volume"] = (raw["volume"] - raw["taker_buy_volume"]).astype(float)
    out["delta"] = (out["taker_buy_volume"] - out["taker_sell_volume"]).astype(float)
    return out


def main() -> None:
    print(f"Download {SYMBOL} {INTERVAL}: {START_DATE} -> {END_DATE}")
    frames = []

    for year, month in month_iter(START_DATE, END_DATE):
        month_start = date(year, month, 1)
        month_end = date(year, month, days_in_month(year, month))
        full_month = START_DATE <= month_start and month_end <= END_DATE and month_end < date.today().replace(day=1)

        if full_month:
            name = f"{SYMBOL}-{INTERVAL}-{year:04d}-{month:02d}.zip"
            url = f"{BASE}/monthly/klines/{SYMBOL}/{INTERVAL}/{name}"
            print(f"  monthly {year:04d}-{month:02d}")
            df = cached_archive(url, name)
            if df is not None:
                frames.append(df)
            continue

        first = max(START_DATE, month_start)
        last = min(END_DATE, month_end)
        cur = first
        while cur <= last:
            name = f"{SYMBOL}-{INTERVAL}-{cur:%Y-%m-%d}.zip"
            url = f"{BASE}/daily/klines/{SYMBOL}/{INTERVAL}/{name}"
            print(f"  daily {cur}")
            df = cached_archive(url, name)
            if df is not None:
                frames.append(df)
            cur += timedelta(days=1)

    if not frames:
        raise RuntimeError("No klines downloaded")

    raw = pd.concat(frames, ignore_index=True)
    out = normalize(raw)
    start_ts = pd.Timestamp(datetime.combine(START_DATE, datetime.min.time(), tzinfo=timezone.utc))
    end_ts = pd.Timestamp(datetime.combine(END_DATE + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc))
    out = out[(out["timestamp"] >= start_ts) & (out["timestamp"] < end_ts)]
    out = out.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=OUT_PATH.name, suffix=".tmp", dir=str(OUT_PATH.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    out.to_csv(tmp_path, index=False)
    tmp_path.replace(OUT_PATH)

    print(f"Saved {len(out):,} rows -> {OUT_PATH}")
    print(f"Range: {out['timestamp'].min()} -> {out['timestamp'].max()}")


if __name__ == "__main__":
    main()
