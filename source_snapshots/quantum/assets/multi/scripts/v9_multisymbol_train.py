"""
v9 MultiSymbol — BTC + ETH + SOL @ 5min
=========================================
Nueva familia: 3 encoders GRU paralelos + CrossSymbolAttention.

Hipótesis: BTC y ETH contienen información de régimen/momentum
que precede los movimientos de SOL (lead-lag 5-20 min).

Arquitectura:
  SOL_seq(72, N_sol) ──► SymbolEncoder ──► h_sol(enc_dim)  ─┐
  BTC_seq(72, N_btc) ──► SymbolEncoder ──► h_btc(enc_dim)  ─┤─► CrossAttn ──► fused ──► decoders
  ETH_seq(72, N_eth) ──► SymbolEncoder ──► h_eth(enc_dim)  ─┘   (query=SOL)

Diferencias vs v8f4:
  - 3 entradas (SOL home + BTC/ETH contexto)
  - Sin MoE gate explícito (reemplazado por cross-attention como routing)
  - Sin v3m_score (no dependencia de modelos previos)
  - Self-contained para Google Colab con GPU

Uso en Colab:
  !pip install -q pandas numpy torch
  # Subir SOLUSDT_5min_full.csv a /content/
  # Script descarga BTC+ETH desde Binance Vision automáticamente
  !python v9_multisymbol_train.py
"""
from __future__ import annotations

import calendar
import copy
import hashlib
import json
import math
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# ── Detección de entorno ───────────────────────────────────────────────────────
IN_COLAB = "COLAB_GPU" in os.environ or Path("/content").exists()
BASE_DIR  = Path("/content") if IN_COLAB else Path(__file__).parent.parent

# ── Config ────────────────────────────────────────────────────────────────────
RUN_NAME   = os.getenv("RUN_NAME",   "v10_forward_quality_fixed6050_ep2_seed42_gpu")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Rutas de datos — un solo CSV largo (timestamp, symbol, open, high, low, close, ...)
MULTI_CSV  = Path(os.getenv("MULTI_CSV", str(BASE_DIR / "data/BTCETHSOL_5min_2024_2026.csv")))
OUT_DIR    = Path(os.getenv("OUT_DIR",   str(BASE_DIR / f"checkpoints/{RUN_NAME}")))
CACHE_DIR  = Path(os.getenv("CACHE_DIR", str(BASE_DIR / ".cache")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_csv() -> Path:
    """Devuelve la ruta al CSV. En Colab abre el widget de upload si no existe."""
    global MULTI_CSV
    if MULTI_CSV.exists():
        return MULTI_CSV
    if IN_COLAB:
        print(f"  CSV no encontrado en {MULTI_CSV}")
        print("  Selecciona el archivo BTCETHSOL_5min_2024_2026.csv ↓")
        from google.colab import files as _colab_files
        uploaded = _colab_files.upload()
        if not uploaded:
            raise RuntimeError("No se seleccionó ningún archivo.")
        fname = list(uploaded.keys())[0]
        dest = Path("/content/data") / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(uploaded[fname])
        print(f"  ✓ Guardado: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
        MULTI_CSV = dest
        return dest
    raise FileNotFoundError(
        f"CSV no encontrado: {MULTI_CSV}\n"
        "Descárgalo localmente o define la variable de entorno MULTI_CSV."
    )


SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
HOME    = "SOLUSDT"   # símbolo para el que predecimos

# Splits temporales
TRAIN_END    = pd.Timestamp("2025-05-01", tz="UTC")
VAL_END      = pd.Timestamp("2025-10-31 23:59:59", tz="UTC")
TEST_END     = pd.Timestamp("2026-02-28 23:59:59", tz="UTC")
RECENT_DAYS  = int(os.getenv("RECENT_DAYS", "60"))

# Triple-barrier
VOL_LOOKBACK = int(os.getenv("VOL_LOOKBACK",  "288"))
TIMEOUT_BARS = int(os.getenv("TIMEOUT_BARS",  "12"))
TP_MULT      = float(os.getenv("TP_MULT",     "1.25"))
SL_MULT      = float(os.getenv("SL_MULT",     "1.00"))
SIGMA_FLOOR  = float(os.getenv("SIGMA_FLOOR", "0.0010"))
SIGMA_CAP    = float(os.getenv("SIGMA_CAP",   "0.0070"))
SIGMA_MODE   = os.getenv("SIGMA_MODE", "horizon").lower()
TB_LABEL_MODE = os.getenv("TB_LABEL_MODE", "barrier_first").lower()
TB_DOM_MARGIN = float(os.getenv("TB_DOM_MARGIN", "0.35"))
TB_DOM_RATIO  = float(os.getenv("TB_DOM_RATIO",  "1.15"))
TB_RET_MULT   = float(os.getenv("TB_RET_MULT",   "1.25"))
TB_RET_FEE_BPS = float(os.getenv("TB_RET_FEE_BPS", "0.0"))

# Modelo
ARCH       = os.getenv("ARCH",       "v10").lower()
SEQ_LEN    = int(os.getenv("SEQ_LEN",    "72"))
GRU_HIDDEN = int(os.getenv("GRU_HIDDEN", "32"))
N_HEADS    = int(os.getenv("N_HEADS",    "4"))
HEAD_H     = int(os.getenv("HEAD_H",     "64"))
DROPOUT    = float(os.getenv("DROPOUT",  "0.10"))

# Entrenamiento
EPOCHS          = int(os.getenv("EPOCHS",           "5"))
BS              = int(os.getenv("BS",               "512"))
LR              = float(os.getenv("LR",             "3e-4"))
WD              = float(os.getenv("WD",             "1e-4"))
NUM_WORKERS     = int(os.getenv("NUM_WORKERS",      "0"))
MAX_TRAIN_BATCHES = int(os.getenv("MAX_TRAIN_BATCHES", "0"))
MAX_EVAL_BARS     = int(os.getenv("MAX_EVAL_BARS",     "0"))
RECENCY_LAMBDA  = float(os.getenv("RECENCY_LAMBDA", "3.0"))
W_BUY           = float(os.getenv("W_BUY",          "1.0"))
W_SELL          = float(os.getenv("W_SELL",         "1.0"))
POS_WEIGHT_SCALE = float(os.getenv("POS_WEIGHT_SCALE", "1.0"))
W_AUX           = float(os.getenv("W_AUX",          "0.10"))
W_QUAL          = float(os.getenv("W_QUAL",         "0.20"))
QUALITY_INFER   = int(os.getenv("QUALITY_INFER",    "1"))
W_EV            = float(os.getenv("W_EV",           "0.0"))
EV_INFER        = int(os.getenv("EV_INFER",         "0"))
FEE_BPS_EV      = float(os.getenv("FEE_BPS_EV",     "8.0"))
W_RANK          = float(os.getenv("W_RANK",         "0.0"))
RANK_BY_REGIME  = int(os.getenv("RANK_BY_REGIME",   "0"))
REGIME_MODE     = os.getenv("REGIME_MODE",          "full").lower()
RANK_PAIRS      = int(os.getenv("RANK_PAIRS",       "512"))
RANK_MARGIN     = float(os.getenv("RANK_MARGIN",    "0.05"))
MIN_VAL_TRADES  = int(os.getenv("MIN_VAL_TRADES",   "20"))
SELECT_MODE     = os.getenv("SELECT_MODE",          "forward_prod").lower()
SELECT_CHUNKS   = int(os.getenv("SELECT_CHUNKS",    "6"))
SELECT_STABLE_WEIGHT = float(os.getenv("SELECT_STABLE_WEIGHT", "1.0"))
SELECT_NEG_CHUNK_PENALTY = float(os.getenv("SELECT_NEG_CHUNK_PENALTY", "0.75"))
SELECT_TAIL_FRAC = float(os.getenv("SELECT_TAIL_FRAC", "0.40"))
SELECT_TAIL_WEIGHT = float(os.getenv("SELECT_TAIL_WEIGHT", "1.0"))
SELECT_FULL_WEIGHT = float(os.getenv("SELECT_FULL_WEIGHT", "0.25"))
SELECT_NEG_TAIL_PENALTY = float(os.getenv("SELECT_NEG_TAIL_PENALTY", "1.0"))
SELECT_MAX_EPOCH = int(os.getenv("SELECT_MAX_EPOCH", "2"))
EARLY_WARN_ON_NEG_VAL = int(os.getenv(
    "EARLY_WARN_ON_NEG_VAL",
    "1" if SELECT_MAX_EPOCH == 1 else "0",
))
SELECT_MIN_SIDE_TRADES = int(os.getenv("SELECT_MIN_SIDE_TRADES", "0"))
SELECT_MAX_SIDE_RATIO = float(os.getenv("SELECT_MAX_SIDE_RATIO", "0.0"))
SELECT_MIN_ACTIONS_PER_SIDE = int(os.getenv("SELECT_MIN_ACTIONS_PER_SIDE", "20"))
SELECT_MAX_ACTION_RATIO = float(os.getenv("SELECT_MAX_ACTION_RATIO", "5.0"))
SELECT_FALLBACK_NO_GATE = int(os.getenv(
    "SELECT_FALLBACK_NO_GATE",
    "1",
))
SELECT_FALLBACK_ON_NEG_VAL = int(os.getenv(
    "SELECT_FALLBACK_ON_NEG_VAL",
    "1",
))
SELECT_PPT_WEIGHT = float(os.getenv("SELECT_PPT_WEIGHT", "0.0"))
SELECT_PF_WEIGHT = float(os.getenv("SELECT_PF_WEIGHT", "0.0"))
SELECT_CONSENSUS_PENALTY = float(os.getenv("SELECT_CONSENSUS_PENALTY", "0.0"))
SELECT_CONSENSUS_BUY_LOW = float(os.getenv("SELECT_CONSENSUS_BUY_LOW", "0.60"))
SELECT_CONSENSUS_BUY_HIGH = float(os.getenv("SELECT_CONSENSUS_BUY_HIGH", "0.70"))
SELECT_CONSENSUS_SELL_LOW = float(os.getenv("SELECT_CONSENSUS_SELL_LOW", "0.50"))
SELECT_CONSENSUS_SELL_HIGH = float(os.getenv("SELECT_CONSENSUS_SELL_HIGH", "0.55"))
THRESHOLD_MODE = os.getenv("THRESHOLD_MODE", "absolute").lower()
CONSENSUS_BUY_THR = float(os.getenv("CONSENSUS_BUY_THR", "0.60"))
CONSENSUS_SELL_THR = float(os.getenv("CONSENSUS_SELL_THR", "0.55"))
CONSENSUS_WARN_ON_NEG_VAL = int(os.getenv(
    "CONSENSUS_WARN_ON_NEG_VAL",
    "1" if SELECT_MODE.startswith("fixed_") else "0",
))
N_CURRICULUM    = int(os.getenv("N_CURRICULUM",     "5"))
MFE_CUR_THR     = float(os.getenv("MFE_CUR_THR",   "0.70"))
EASY_WEIGHT     = float(os.getenv("EASY_WEIGHT",    "5.0"))
MFE_WEIGHT_BUY  = float(os.getenv("MFE_WEIGHT_BUY", "1.0"))
MFE_WEIGHT_SELL = float(os.getenv("MFE_WEIGHT_SELL","1.0"))

BUY_THR_FROM  = float(os.getenv("BUY_THR_FROM",  "0.60"))
BUY_THR_TO    = float(os.getenv("BUY_THR_TO",    "0.60"))
BUY_THR_STEP  = float(os.getenv("BUY_THR_STEP",  "0.05"))
SELL_THR_FROM = float(os.getenv("SELL_THR_FROM", "0.50"))
SELL_THR_TO   = float(os.getenv("SELL_THR_TO",   "0.50"))
SELL_THR_STEP = float(os.getenv("SELL_THR_STEP", "0.05"))
SIM_MODE      = os.getenv("SIM_MODE", "position").lower()
HOLD_BARS     = int(os.getenv("HOLD_BARS", "12"))
TB_RET_HOLD_BARS = int(os.getenv("TB_RET_HOLD_BARS", str(HOLD_BARS)))

SEED = int(os.getenv("SEED", "42"))
torch.manual_seed(SEED)
np.random.seed(SEED)

LABEL_BUY  = 1
LABEL_SELL = 2
LABEL_HOLD = 0

print(f"Device : {DEVICE}")
print(f"RUN    : {RUN_NAME}")
print(f"ARCH   : {ARCH}")
print(f"SEED   : {SEED}")
print(f"SEQ    : {SEQ_LEN}  GRU_H: {GRU_HIDDEN}  HEADS: {N_HEADS}")
print(f"Epochs : {EPOCHS}  BS: {BS}  LR: {LR}")
print(f"Sim    : {SIM_MODE}" + (f"  HOLD_BARS={HOLD_BARS}" if SIM_MODE == "hold" else ""))
print(f"Quality: W_QUAL={W_QUAL:g} infer={QUALITY_INFER}  W_EV={W_EV:g} ev_infer={EV_INFER}")
_select_extra = ""
if SELECT_MODE in {"robust", "stable_prod"}:
    _select_extra = f"  chunks={SELECT_CHUNKS}"
    if SELECT_MODE == "stable_prod":
        _select_extra += f"  stable_w={SELECT_STABLE_WEIGHT:g} neg_pen={SELECT_NEG_CHUNK_PENALTY:g}"
elif SELECT_MODE == "forward_prod":
    _select_extra = (f"  tail={SELECT_TAIL_FRAC:g}"
                     f" tail_w={SELECT_TAIL_WEIGHT:g}"
                     f" full_w={SELECT_FULL_WEIGHT:g}"
                     f" neg_pen={SELECT_NEG_TAIL_PENALTY:g}")
if SELECT_MAX_EPOCH > 0:
    _select_extra += f"  max_ep={SELECT_MAX_EPOCH}"
if EARLY_WARN_ON_NEG_VAL:
    _select_extra += "  early_neg_val=warning"
if SELECT_MIN_SIDE_TRADES > 0:
    _select_extra += f"  min_side={SELECT_MIN_SIDE_TRADES}"
if SELECT_MAX_SIDE_RATIO > 0:
    _select_extra += f"  max_side_ratio={SELECT_MAX_SIDE_RATIO:g}"
if SELECT_MIN_ACTIONS_PER_SIDE > 0:
    _select_extra += f"  min_action_side={SELECT_MIN_ACTIONS_PER_SIDE}"
if SELECT_MAX_ACTION_RATIO > 0:
    _select_extra += f"  max_action_ratio={SELECT_MAX_ACTION_RATIO:g}"
if SELECT_FALLBACK_NO_GATE:
    _select_extra += "  fallback_no_gate=1"
if SELECT_FALLBACK_ON_NEG_VAL:
    _select_extra += "  fallback_on_neg=1"
if SELECT_PPT_WEIGHT or SELECT_PF_WEIGHT or SELECT_CONSENSUS_PENALTY:
    _select_extra += (
        f"  ppt_w={SELECT_PPT_WEIGHT:g} pf_w={SELECT_PF_WEIGHT:g}"
        f" band_pen={SELECT_CONSENSUS_PENALTY:g}"
    )
if SELECT_MODE.startswith("fixed_"):
    _select_extra += f"  consensus=B{CONSENSUS_BUY_THR:.2f}/S{CONSENSUS_SELL_THR:.2f}"
print(f"Select : {SELECT_MODE}{_select_extra}")
print(f"Grid   : BUY {BUY_THR_FROM:.2f}-{BUY_THR_TO:.2f}/{BUY_THR_STEP:.2f}"
      f"  SELL {SELL_THR_FROM:.2f}-{SELL_THR_TO:.2f}/{SELL_THR_STEP:.2f}"
      f"  mode={THRESHOLD_MODE}")
tb_extra = ""
if TB_LABEL_MODE == "dominant":
    tb_extra = f"  dom_margin={TB_DOM_MARGIN}  dom_ratio={TB_DOM_RATIO}"
elif TB_LABEL_MODE == "hold_return":
    tb_extra = f"  ret_bars={TB_RET_HOLD_BARS}  ret_mult={TB_RET_MULT}  ret_fee_bps={TB_RET_FEE_BPS}"
print(f"TB     : {TB_LABEL_MODE}  sigma={SIGMA_MODE}  timeout={TIMEOUT_BARS}  tp={TP_MULT}  sl={SL_MULT}{tb_extra}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. DESCARGA DE DATOS (Binance Vision — funciona en Colab sin API key)
# ══════════════════════════════════════════════════════════════════════════════

BINANCE_BASE = "https://data.binance.vision/data/spot"
_KLINE_COLS = [
    "open_time","open","high","low","close","volume",
    "close_time","quote_volume","n_trades",
    "taker_buy_volume","taker_buy_quote","ignore",
]

def _month_iter(start: date, end: date):
    cur  = date(start.year, start.month, 1)
    last = date(end.year,   end.month,   1)
    while cur <= last:
        yield cur.year, cur.month
        cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)

def _dl(url: str) -> bytes | None:
    try:
        with urlopen(url, timeout=60) as r: return r.read()
    except HTTPError as e:
        if e.code == 404: return None
        raise

def _zip_to_df(payload: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as fh:
            return pd.read_csv(fh, header=None, names=_KLINE_COLS)

def _cached_dl(url: str, name: str) -> pd.DataFrame | None:
    p = CACHE_DIR / name
    if p.exists() and p.stat().st_size > 0:
        payload = p.read_bytes()
    else:
        payload = _dl(url)
        if payload is None: return None
        tmp = p.with_suffix(".tmp"); tmp.write_bytes(payload); tmp.replace(p)
    return _zip_to_df(payload)

def _parse_ts(s: pd.Series) -> pd.Series:
    nums = pd.to_numeric(s, errors="coerce")
    out  = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    us   = nums > 10**14
    if us.any():   out[us]   = pd.to_datetime(nums[us],   unit="us", utc=True)
    if (~us).any(): out[~us] = pd.to_datetime(nums[~us],  unit="ms", utc=True)
    return out

def _normalize_klines(raw: pd.DataFrame) -> pd.DataFrame:
    for c in ["open","high","low","close","volume","quote_volume","taker_buy_volume"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["n_trades"] = pd.to_numeric(raw["n_trades"], errors="coerce").fillna(0).astype(int)
    tbv = raw["taker_buy_volume"].astype(float)
    tsv = raw["volume"].astype(float) - tbv
    return pd.DataFrame({
        "timestamp":         _parse_ts(raw["open_time"]),
        "open":              raw["open"].astype(float),
        "high":              raw["high"].astype(float),
        "low":               raw["low"].astype(float),
        "close":             raw["close"].astype(float),
        "volume":            raw["volume"].astype(float),
        "n_trades":          raw["n_trades"].astype(int),
        "taker_buy_volume":  tbv,
        "taker_sell_volume": tsv,
        "delta":             (tbv - tsv).astype(float),
    })

def download_5min(symbol: str, start: date, end: date, out_path: Path) -> pd.DataFrame:
    """Descarga klines 5m de Binance Vision y las guarda en out_path."""
    if out_path.exists():
        print(f"  {symbol} 5m: usando caché local {out_path.name}")
        return pd.read_csv(out_path, parse_dates=["timestamp"])

    print(f"  Descargando {symbol} 5m: {start} → {end}")
    frames = []
    today_month = date.today().replace(day=1)

    for year, month in _month_iter(start, end):
        m_start = date(year, month, 1)
        m_end   = date(year, month, calendar.monthrange(year, month)[1])
        full    = (start <= m_start and m_end <= end and m_end < today_month)

        if full:
            name = f"{symbol}-5m-{year:04d}-{month:02d}.zip"
            url  = f"{BINANCE_BASE}/monthly/klines/{symbol}/5m/{name}"
            df   = _cached_dl(url, name)
            if df is not None: frames.append(df)
            continue

        cur = max(start, m_start)
        while cur <= min(end, m_end):
            name = f"{symbol}-5m-{cur:%Y-%m-%d}.zip"
            url  = f"{BINANCE_BASE}/daily/klines/{symbol}/5m/{name}"
            df   = _cached_dl(url, name)
            if df is not None: frames.append(df)
            cur += timedelta(days=1)

    raw = pd.concat(frames, ignore_index=True)
    out = _normalize_klines(raw)
    s_ts = pd.Timestamp(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc))
    e_ts = pd.Timestamp(datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc))
    out  = out[(out["timestamp"] >= s_ts) & (out["timestamp"] < e_ts)]
    out  = out.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    out.to_csv(out_path, index=False)
    print(f"    → {len(out):,} barras  {out['timestamp'].min()} → {out['timestamp'].max()}")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def _causal_zscore(s: pd.Series, w: int) -> pd.Series:
    mu  = s.rolling(w, min_periods=w).mean()
    std = s.rolling(w, min_periods=w).std()
    return (s - mu) / std.replace(0.0, np.nan)

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    d    = close.diff()
    gain = d.where(d > 0, 0.0)
    loss = (-d).where(d < 0, 0.0)
    ag   = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al   = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return 100 - (100 / (1 + ag / al.replace(0, np.nan)))

def build_symbol_features(df: pd.DataFrame, include_temporal: bool = False) -> pd.DataFrame:
    """
    Construye features causales para un símbolo (15 base + temporales opcionales).

    15 features base:
      ret_1/6/12/24/48/288, vol_12/48, rsi_14, bb_pos,
      vol_z50, delta_ratio, price_pos_288, hl_range, tb_sigma_h

    Temporales (solo SOL como símbolo home):
      hour/dow cíclicos + sesiones Asia/London/NY y flags de apertura.
    """
    f = pd.DataFrame(index=df.index)
    lc = np.log(df["close"])
    r1 = lc.diff()

    for k in [1, 6, 12, 24, 48, 288]:
        f[f"ret_{k}"] = lc.diff(k)

    for w in [12, 48]:
        f[f"vol_{w}"] = r1.rolling(w, min_periods=w).std()

    f["rsi_14"]  = _rsi(df["close"], 14) / 100.0
    sma20 = df["close"].rolling(20, min_periods=20).mean()
    std20 = df["close"].rolling(20, min_periods=20).std()
    f["bb_pos"]  = (df["close"] - sma20) / (2 * std20.replace(0, np.nan))

    f["vol_z50"] = _causal_zscore(df["volume"], 50)

    vol_safe = df["volume"].replace(0, np.nan)
    f["delta_ratio"] = df["delta"] / vol_safe

    roll_max = df["high"].rolling(288, min_periods=288).max()
    roll_min = df["low"].rolling(288, min_periods=288).min()
    f["price_pos_288"] = (df["close"] - roll_min) / (roll_max - roll_min).replace(0, np.nan)

    f["hl_range"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)

    tb_sigma = r1.rolling(288, min_periods=288).std() * np.sqrt(12)
    f["tb_sigma_h"] = tb_sigma.clip(SIGMA_FLOOR, SIGMA_CAP)

    if include_temporal:
        ts = pd.to_datetime(df["timestamp"])
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize("UTC")
        hour = ts.dt.hour + ts.dt.minute / 60.0
        dow  = ts.dt.dayofweek.astype(float)
        f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        f["dow_sin"]  = np.sin(2 * np.pi * dow  / 7)
        f["dow_cos"]  = np.cos(2 * np.pi * dow  / 7)

        minute_utc = ts.dt.hour * 60 + ts.dt.minute
        ny = ts.dt.tz_convert("America/New_York")
        minute_ny = ny.dt.hour * 60 + ny.dt.minute
        ny_open = 9 * 60 + 30
        ny_close = 16 * 60
        f["ny_session"]     = ((minute_ny >= ny_open) & (minute_ny < ny_close)).astype(float)
        f["ny_first_30m"]   = ((minute_ny >= ny_open) & (minute_ny < ny_open + 30)).astype(float)
        f["ny_first_60m"]   = ((minute_ny >= ny_open) & (minute_ny < ny_open + 60)).astype(float)
        f["ny_lunch"]       = ((minute_ny >= 12 * 60) & (minute_ny < 13 * 60)).astype(float)
        f["london_session"] = ((minute_utc >= 7 * 60) & (minute_utc < 16 * 60)).astype(float)
        f["asia_session"]   = ((minute_utc >= 0) & (minute_utc < 8 * 60)).astype(float)
        f["weekend"]        = (dow >= 5).astype(float)
        f["monday_utc"]     = (dow == 0).astype(float)

    return f


def build_cross_features(sol_feats: pd.DataFrame,
                         btc_feats: pd.DataFrame,
                         eth_feats: pd.DataFrame) -> pd.DataFrame:
    """
    3 features de correlación inter-símbolo (añadidas a SOL):
      sol_btc_spread_1 : SOL outperforming BTC en última barra
      sol_eth_spread_1 : SOL outperforming ETH en última barra
      btc_eth_lead     : BTC t-1 minus SOL t-1 (señal de arrastre BTC→SOL)
    """
    c = pd.DataFrame(index=sol_feats.index)
    c["sol_btc_spread"] = sol_feats["ret_1"] - btc_feats["ret_1"]
    c["sol_eth_spread"] = sol_feats["ret_1"] - eth_feats["ret_1"]
    c["btc_lead_sol"]   = btc_feats["ret_1"].shift(1) - sol_feats["ret_1"]

    sol_r = sol_feats["ret_1"]
    btc_r = btc_feats["ret_1"]
    eth_r = eth_feats["ret_1"]

    for lag in [1, 2, 3, 6, 12]:
        btc_l = btc_r.shift(lag)
        eth_l = eth_r.shift(lag)
        sol_l = sol_r.shift(lag)
        c[f"btc_ret_lag_{lag}"] = btc_l
        c[f"eth_ret_lag_{lag}"] = eth_l
        c[f"eth_btc_spread_lag_{lag}"] = eth_l - btc_l
        c[f"sol_btc_spread_lag_{lag}"] = sol_l - btc_l
        c[f"sol_eth_spread_lag_{lag}"] = sol_l - eth_l

    for w in [12, 48, 288]:
        cov_sb = sol_r.rolling(w, min_periods=w).cov(btc_r)
        cov_se = sol_r.rolling(w, min_periods=w).cov(eth_r)
        var_b = btc_r.rolling(w, min_periods=w).var()
        var_e = eth_r.rolling(w, min_periods=w).var()
        beta_b = cov_sb / var_b.replace(0.0, np.nan)
        beta_e = cov_se / var_e.replace(0.0, np.nan)
        c[f"corr_sol_btc_{w}"] = sol_r.rolling(w, min_periods=w).corr(btc_r)
        c[f"corr_sol_eth_{w}"] = sol_r.rolling(w, min_periods=w).corr(eth_r)
        c[f"corr_btc_eth_{w}"] = btc_r.rolling(w, min_periods=w).corr(eth_r)
        c[f"beta_sol_btc_{w}"] = beta_b
        c[f"beta_sol_eth_{w}"] = beta_e
        c[f"resid_sol_btc_{w}"] = sol_r - beta_b * btc_r
        c[f"resid_sol_eth_{w}"] = sol_r - beta_e * eth_r
    return c


def build_regime_ids(sol_feats: pd.DataFrame,
                     cross_feats: pd.DataFrame,
                     train_mask: np.ndarray) -> np.ndarray:
    """Buckets causales para ranking intra-regimen."""
    bb = np.nan_to_num(sol_feats["bb_pos"].to_numpy(np.float32), nan=0.0)
    bb_bucket = np.where(bb < -0.15, 0, np.where(bb > 0.15, 2, 1)).astype(np.int64)

    sig = np.nan_to_num(sol_feats["tb_sigma_h"].to_numpy(np.float32), nan=SIGMA_FLOOR)
    q1, q2 = np.quantile(sig[train_mask], [0.33, 0.66])
    vol_bucket = np.where(sig < q1, 0, np.where(sig > q2, 2, 1)).astype(np.int64)

    def _col(name: str) -> np.ndarray:
        if name not in sol_feats.columns:
            return np.zeros(len(sol_feats), dtype=np.float32)
        return np.nan_to_num(sol_feats[name].to_numpy(np.float32), nan=0.0)

    ny = _col("ny_session") > 0.5
    london = _col("london_session") > 0.5
    asia = _col("asia_session") > 0.5
    session_bucket = np.where(ny, 0, np.where(london, 1, np.where(asia, 2, 3))).astype(np.int64)

    lead = np.nan_to_num(
        (cross_feats.get("btc_ret_lag_1", pd.Series(0.0, index=sol_feats.index)) +
         cross_feats.get("eth_ret_lag_1", pd.Series(0.0, index=sol_feats.index))).to_numpy(np.float32),
        nan=0.0,
    )
    lead_q = np.quantile(np.abs(lead[train_mask]), 0.60)
    lead_bucket = np.where(lead > lead_q, 2, np.where(lead < -lead_q, 0, 1)).astype(np.int64)

    if REGIME_MODE == "bb":
        regime = bb_bucket
    elif REGIME_MODE == "bb_vol":
        regime = bb_bucket + 3 * vol_bucket
    elif REGIME_MODE == "bb_vol_lead":
        regime = bb_bucket + 3 * vol_bucket + 9 * lead_bucket
    elif REGIME_MODE == "full":
        regime = bb_bucket + 3 * vol_bucket + 9 * session_bucket + 36 * lead_bucket
    else:
        raise ValueError(f"REGIME_MODE no soportado: {REGIME_MODE}")
    return regime.astype(np.int64)


# ══════════════════════════════════════════════════════════════════════════════
# 3. TRIPLE-BARRIER LABELING (solo SOL)
# ══════════════════════════════════════════════════════════════════════════════

def triple_barrier_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica triple-barrier label sobre el precio de cierre de SOL.
    Retorna columnas: tb_label, tb_mfe_up, tb_mfe_down, sigma_h
    """
    if SIGMA_MODE not in ("step", "horizon"):
        raise ValueError(f"SIGMA_MODE no soportado: {SIGMA_MODE}")
    if TB_LABEL_MODE not in ("clean", "first_touch", "dominant", "hold_return", "barrier_first"):
        raise ValueError(f"TB_LABEL_MODE no soportado: {TB_LABEL_MODE}")

    close  = df["close"].to_numpy(np.float64)
    high   = df["high"].to_numpy(np.float64)
    low    = df["low"].to_numpy(np.float64)
    n      = len(close)

    log_r  = np.diff(np.log(close), prepend=np.nan)
    sigma  = pd.Series(log_r).rolling(VOL_LOOKBACK, min_periods=VOL_LOOKBACK).std().to_numpy()
    if SIGMA_MODE == "horizon":
        sigma = sigma * np.sqrt(TIMEOUT_BARS)
    sigma  = np.clip(sigma, SIGMA_FLOOR, SIGMA_CAP)
    hold_ret = np.full(n, np.nan, dtype=np.float64)
    if TB_RET_HOLD_BARS > 0 and TB_RET_HOLD_BARS < n:
        hold_ret[:-TB_RET_HOLD_BARS] = np.log(close[TB_RET_HOLD_BARS:] / close[:-TB_RET_HOLD_BARS])

    labels    = np.full(n, LABEL_HOLD, dtype=np.int64)
    mfe_up    = np.zeros(n, dtype=np.float32)
    mfe_down  = np.zeros(n, dtype=np.float32)

    for i in range(n - 1):
        if np.isnan(sigma[i]): continue
        tp_up = close[i] * np.exp( TP_MULT * sigma[i])
        sl_up = close[i] * np.exp(-SL_MULT * sigma[i])
        tp_dn = close[i] * np.exp(-TP_MULT * sigma[i])
        sl_dn = close[i] * np.exp( SL_MULT * sigma[i])

        end = min(i + TIMEOUT_BARS + 1, n)
        fut_high = high[i+1:end]
        fut_low  = low[i+1:end]

        buy_tp_hits = fut_high >= tp_up
        buy_sl_hits = fut_low  <= sl_up
        sel_tp_hits = fut_low  <= tp_dn
        sel_sl_hits = fut_high >= sl_dn

        hit_buy_tp = np.any(buy_tp_hits)
        hit_buy_sl = np.any(buy_sl_hits)
        hit_sel_tp = np.any(sel_tp_hits)
        hit_sel_sl = np.any(sel_sl_hits)

        # MFE normalizado por sigma (cuánto sigma se capturó en la dirección)
        max_up = np.log(np.max(fut_high) / close[i]) / sigma[i] if len(fut_high) > 0 else 0.
        max_dn = np.log(close[i] / np.min(fut_low))  / sigma[i] if len(fut_low)  > 0 else 0.
        mfe_up[i]   = max(max_up, 0.)
        mfe_down[i] = max(max_dn, 0.)

        if TB_LABEL_MODE == "clean":
            if hit_buy_tp and not hit_buy_sl:
                labels[i] = LABEL_BUY
            elif hit_sel_tp and not hit_sel_sl:
                labels[i] = LABEL_SELL
        elif TB_LABEL_MODE == "barrier_first":
            up_hits = np.flatnonzero(fut_high >= tp_up)
            dn_hits = np.flatnonzero(fut_low <= sl_up)
            up_i = int(up_hits[0]) if len(up_hits) else TIMEOUT_BARS + 1
            dn_i = int(dn_hits[0]) if len(dn_hits) else TIMEOUT_BARS + 1
            if up_i < dn_i:
                labels[i] = LABEL_BUY
            elif dn_i < up_i:
                labels[i] = LABEL_SELL
        elif TB_LABEL_MODE == "first_touch":
            def first_hit(mask):
                idx = np.flatnonzero(mask)
                return int(idx[0]) if len(idx) else None

            buy_tp_i = first_hit(buy_tp_hits)
            buy_sl_i = first_hit(buy_sl_hits)
            sel_tp_i = first_hit(sel_tp_hits)
            sel_sl_i = first_hit(sel_sl_hits)

            buy_win = buy_tp_i is not None and (buy_sl_i is None or buy_tp_i < buy_sl_i)
            sel_win = sel_tp_i is not None and (sel_sl_i is None or sel_tp_i < sel_sl_i)
            if buy_win and sel_win:
                if buy_tp_i < sel_tp_i:
                    labels[i] = LABEL_BUY
                elif sel_tp_i < buy_tp_i:
                    labels[i] = LABEL_SELL
            elif buy_win:
                labels[i] = LABEL_BUY
            elif sel_win:
                labels[i] = LABEL_SELL
        elif TB_LABEL_MODE == "dominant":
            buy_ok = (
                max_up >= TP_MULT and
                max_up - max_dn >= TB_DOM_MARGIN and
                max_up >= TB_DOM_RATIO * max_dn
            )
            sell_ok = (
                max_dn >= TP_MULT and
                max_dn - max_up >= TB_DOM_MARGIN and
                max_dn >= TB_DOM_RATIO * max_up
            )
            if buy_ok and sell_ok:
                labels[i] = LABEL_BUY if max_up > max_dn else LABEL_SELL
            elif buy_ok:
                labels[i] = LABEL_BUY
            elif sell_ok:
                labels[i] = LABEL_SELL
        else:
            ret = hold_ret[i]
            if not np.isnan(ret):
                hurdle = TB_RET_MULT * sigma[i] + TB_RET_FEE_BPS / 10000.0
                if ret > hurdle:
                    labels[i] = LABEL_BUY
                elif ret < -hurdle:
                    labels[i] = LABEL_SELL

    result = df.copy()
    result["tb_label"]    = labels
    result["tb_mfe_up"]   = mfe_up
    result["tb_mfe_down"] = mfe_down
    result["sigma_h"]     = sigma
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 4. ARQUITECTURA v9
# ══════════════════════════════════════════════════════════════════════════════

class SymbolEncoder(nn.Module):
    """
    MultiScale GRU encoder idéntico al de F4BilateralMoE.
    Genera representación de dim gru_h×3 para un símbolo.
    """
    def __init__(self, n_feat: int, gru_h: int, seq_len: int, dropout: float):
        super().__init__()
        assert seq_len % 6 == 0, "SEQ_LEN debe ser divisible por 6"
        self.n_micro = 12
        self.n_meso  = seq_len // 3   # grupos de 3 barras → resolución 15m
        self.n_macro = seq_len // 6   # grupos de 6 barras → resolución 30m

        self.gru_micro  = nn.GRU(n_feat, gru_h, batch_first=True)
        self.gru_meso   = nn.GRU(n_feat, gru_h, batch_first=True)
        self.gru_macro  = nn.GRU(n_feat, gru_h, batch_first=True)
        self.attn_micro = nn.Linear(gru_h, 1)
        self.attn_meso  = nn.Linear(gru_h, 1)
        self.drop       = nn.Dropout(dropout)
        self.out_dim    = gru_h * 3

    @staticmethod
    def _attn_pool(out: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        w = torch.softmax(layer(out).squeeze(-1), dim=1)
        return (out * w.unsqueeze(-1)).sum(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, F = x.shape
        # Micro: últimas n_micro barras a resolución nativa
        o_mic, _ = self.gru_micro(x[:, -self.n_micro:, :])
        h_mic    = self._attn_pool(o_mic, self.attn_micro)

        # Meso: promedio de grupos de 3 barras
        x_mes    = x.reshape(B, self.n_meso, 3, F).mean(2)
        o_mes, _ = self.gru_meso(x_mes)
        h_mes    = self._attn_pool(o_mes, self.attn_meso)

        # Macro: promedio de grupos de 6 barras (último hidden state)
        x_mac    = x.reshape(B, self.n_macro, 6, F).mean(2)
        _, h_mac = self.gru_macro(x_mac)
        h_mac    = h_mac.squeeze(0)

        return self.drop(torch.cat([h_mic, h_mes, h_mac], dim=1))


class CrossSymbolAttention(nn.Module):
    """
    SOL (query) atiende al contexto de BTC y ETH (keys/values).
    Residual connection: el modelo puede aprender a ignorar contexto si no es útil.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.mha  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_sol: torch.Tensor,
                h_btc: torch.Tensor,
                h_eth: torch.Tensor) -> torch.Tensor:
        q  = h_sol.unsqueeze(1)                         # (B, 1, d)
        kv = torch.stack([h_btc, h_eth], dim=1)         # (B, 2, d)
        ctx, _ = self.mha(q, kv, kv)                    # (B, 1, d)
        ctx    = ctx.squeeze(1)                          # (B, d)
        return self.norm(h_sol + self.drop(ctx))         # residual


class V9MultiSymbol(nn.Module):
    """
    v9 — Parallel symbol encoders + cross-symbol attention.

    Entradas:
      x_sol : (B, SEQ_LEN, N_SOL)  — features SOL (incluye temporales + cross)
      x_btc : (B, SEQ_LEN, N_BTC)  — features BTC
      x_eth : (B, SEQ_LEN, N_ETH)  — features ETH

    Salidas:
      buy_logit  : (B,)
      sell_logit : (B,)
      vol_pred   : (B,)   [auxiliar — solo en entrenamiento]
    """
    def __init__(self, n_sol: int, n_btc: int, n_eth: int,
                 seq_len: int, gru_h: int, n_heads: int,
                 head_h: int, dropout: float):
        super().__init__()
        enc_dim = gru_h * 3

        self.sol_enc    = SymbolEncoder(n_sol, gru_h, seq_len, dropout)
        self.btc_enc    = SymbolEncoder(n_btc, gru_h, seq_len, dropout)
        self.eth_enc    = SymbolEncoder(n_eth, gru_h, seq_len, dropout)
        self.cross_attn = CrossSymbolAttention(enc_dim, n_heads, dropout)

        fused_dim = enc_dim * 2   # [h_sol_raw ‖ h_sol_attended]
        self.norm = nn.LayerNorm(fused_dim)

        def _dec():
            return nn.Sequential(
                nn.Linear(fused_dim, head_h), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(head_h, 1),
            )
        self.buy_dec  = _dec()
        self.sell_dec = _dec()
        self.vol_head = nn.Linear(fused_dim, 1)

    def forward(self, x_sol: torch.Tensor,
                x_btc: torch.Tensor,
                x_eth: torch.Tensor):
        h_sol = self.sol_enc(x_sol)                         # (B, enc_dim)
        h_btc = self.btc_enc(x_btc)                         # (B, enc_dim)
        h_eth = self.eth_enc(x_eth)                         # (B, enc_dim)

        h_ctx  = self.cross_attn(h_sol, h_btc, h_eth)       # (B, enc_dim)
        fused  = self.norm(torch.cat([h_sol, h_ctx], dim=1)) # (B, 2*enc_dim)

        buy_logit  = self.buy_dec(fused).squeeze(-1)
        sell_logit = self.sell_dec(fused).squeeze(-1)
        vol_pred   = self.vol_head(fused).squeeze(-1)
        return buy_logit, sell_logit, vol_pred


class FeatureGroupToken(nn.Module):
    """Convierte un grupo de columnas en un token temporal con attention pooling."""
    def __init__(self, n_feat: int, d_model: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(n_feat, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.attn = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        w = torch.softmax(self.attn(z).squeeze(-1), dim=1)
        return (z * w.unsqueeze(-1)).sum(1)


class V10QualityBase(nn.Module):
    """
    v10 — encoders multi-símbolo + tokens por grupo de features.

    En vez de comprimir BTC/ETH a un único contexto, construye tokens para
    grupos causales (core SOL, temporal/sesión, lead-lag, corr/beta) y aplica
    atención variate-centric desde SOL. También aprende un gate suave sobre
    tokens para reducir covariables ruidosas por régimen.
    """
    def __init__(self, n_sol: int, n_btc: int, n_eth: int,
                 seq_len: int, gru_h: int, n_heads: int,
                 head_h: int, dropout: float,
                 group_indices: dict[str, list[int]]):
        super().__init__()
        enc_dim = gru_h * 3

        self.sol_enc = SymbolEncoder(n_sol, gru_h, seq_len, dropout)
        self.btc_enc = SymbolEncoder(n_btc, gru_h, seq_len, dropout)
        self.eth_enc = SymbolEncoder(n_eth, gru_h, seq_len, dropout)

        self.group_names = [k for k, v in group_indices.items() if len(v) > 0]
        self.group_indices = [torch.tensor(group_indices[k], dtype=torch.long)
                              for k in self.group_names]
        self.group_encoders = nn.ModuleList([
            FeatureGroupToken(len(group_indices[k]), enc_dim, dropout)
            for k in self.group_names
        ])

        self.var_attn = nn.MultiheadAttention(enc_dim, n_heads, dropout=dropout,
                                              batch_first=True)
        self.token_gate = nn.Sequential(
            nn.Linear(enc_dim, head_h),
            nn.GELU(),
            nn.Linear(head_h, 1),
        )
        self.norm_attn = nn.LayerNorm(enc_dim)
        self.norm_gate = nn.LayerNorm(enc_dim)

        fused_dim = enc_dim * 3  # [SOL raw | attended context | gated token mix]
        self.norm = nn.LayerNorm(fused_dim)

        def _dec():
            return nn.Sequential(
                nn.Linear(fused_dim, head_h), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(head_h, 1),
            )
        self.buy_dec = _dec()
        self.sell_dec = _dec()
        self.vol_head = nn.Linear(fused_dim, 1)
        self.buy_quality = _dec()
        self.sell_quality = _dec()
        self.buy_ev = _dec()
        self.sell_ev = _dec()

    def _group_tokens(self, x_sol: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for idx, enc in zip(self.group_indices, self.group_encoders):
            idx = idx.to(x_sol.device)
            out.append(enc(x_sol.index_select(2, idx)))
        return out

    def forward(self, x_sol: torch.Tensor,
                x_btc: torch.Tensor,
                x_eth: torch.Tensor):
        h_sol = self.sol_enc(x_sol)
        h_btc = self.btc_enc(x_btc)
        h_eth = self.eth_enc(x_eth)

        group_tokens = self._group_tokens(x_sol)
        tokens = torch.stack([h_sol, h_btc, h_eth, *group_tokens], dim=1)

        ctx, _ = self.var_attn(h_sol.unsqueeze(1), tokens, tokens)
        ctx = self.norm_attn(h_sol + ctx.squeeze(1))

        gate = torch.softmax(self.token_gate(tokens).squeeze(-1), dim=1)
        gated = self.norm_gate((tokens * gate.unsqueeze(-1)).sum(1))

        fused = self.norm(torch.cat([h_sol, ctx, gated], dim=1))
        buy_logit = self.buy_dec(fused).squeeze(-1)
        sell_logit = self.sell_dec(fused).squeeze(-1)
        vol_pred = self.vol_head(fused).squeeze(-1)
        buy_q = self.buy_quality(fused).squeeze(-1)
        sell_q = self.sell_quality(fused).squeeze(-1)
        buy_ev = self.buy_ev(fused).squeeze(-1)
        sell_ev = self.sell_ev(fused).squeeze(-1)
        return buy_logit, sell_logit, vol_pred, buy_q, sell_q, buy_ev, sell_ev


def build_sol_feature_groups(sol_cols: list[str]) -> dict[str, list[int]]:
    groups = {
        "sol_core": [],
        "temporal_session": [],
        "lead_lag_spread": [],
        "corr_beta_resid": [],
        "other": [],
    }
    temporal_keys = ("hour_", "dow_", "ny_", "london_", "asia_", "weekend", "monday")
    lead_keys = ("lag", "lead", "spread")
    corr_keys = ("corr_", "beta_", "resid_")
    for i, col in enumerate(sol_cols):
        if col.startswith(temporal_keys) or col in ("weekend", "monday_utc"):
            groups["temporal_session"].append(i)
        elif any(k in col for k in corr_keys):
            groups["corr_beta_resid"].append(i)
        elif any(k in col for k in lead_keys):
            groups["lead_lag_spread"].append(i)
        elif (col.startswith("ret_") or col.startswith("vol_") or
              col in ("rsi_14", "bb_pos", "delta_ratio", "price_pos_288",
                      "hl_range", "tb_sigma_h")):
            groups["sol_core"].append(i)
        else:
            groups["other"].append(i)
    groups = {k: v for k, v in groups.items() if len(v) > 0}
    if "all" not in groups:
        groups["all"] = list(range(len(sol_cols)))
    return groups


# ══════════════════════════════════════════════════════════════════════════════
# 5. DATASET
# ══════════════════════════════════════════════════════════════════════════════

class MultiSymbolDataset(Dataset):
    """
    Cada muestra es una ventana de SEQ_LEN barras para los 3 símbolos + targets de SOL.
    x_sol, x_btc, x_eth están pre-escalados y alineados por timestamp.
    """
    def __init__(self, x_sol, x_btc, x_eth,
                 y_buy, y_sell, mfe_buy, mfe_sell,
                 sigma_target, seq_len, weights=None, regime_ids=None):
        self.x_sol = x_sol; self.x_btc = x_btc; self.x_eth = x_eth
        self.y_buy = y_buy; self.y_sell = y_sell
        self.mfe_buy = mfe_buy; self.mfe_sell = mfe_sell
        self.sigma   = sigma_target
        self.seq_len = seq_len
        self.offset  = seq_len - 1
        self.weights = weights
        self.regime_ids = (np.zeros(len(x_sol), dtype=np.int64)
                           if regime_ids is None else regime_ids.astype(np.int64))

    def __len__(self):
        return len(self.x_sol) - self.offset

    def __getitem__(self, idx):
        i  = idx + self.offset
        sl = slice(i - self.seq_len + 1, i + 1)
        w  = float(self.weights[i]) if self.weights is not None else 1.0
        return (
            torch.tensor(self.x_sol[sl], dtype=torch.float32),
            torch.tensor(self.x_btc[sl], dtype=torch.float32),
            torch.tensor(self.x_eth[sl], dtype=torch.float32),
            torch.tensor(float(self.y_buy[i]),   dtype=torch.float32),
            torch.tensor(float(self.y_sell[i]),  dtype=torch.float32),
            torch.tensor(float(self.mfe_buy[i]), dtype=torch.float32),
            torch.tensor(float(self.mfe_sell[i]),dtype=torch.float32),
            torch.tensor(float(self.sigma[i]),   dtype=torch.float32),
            torch.tensor(w,                      dtype=torch.float32),
            torch.tensor(int(self.regime_ids[i]), dtype=torch.long),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 6. HELPERS DE ENTRENAMIENTO E INFERENCIA
# ══════════════════════════════════════════════════════════════════════════════

class SimpleStandardScaler:
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.mean_  = np.nanmean(X, axis=0)
        self.scale_ = np.nanstd(X,  axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return (X - self.mean_) / self.scale_

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_


def pairwise_rank_loss(score: torch.Tensor,
                       y_pos: torch.Tensor,
                       quality: torch.Tensor,
                       n_pairs: int,
                       margin: float,
                       regime: torch.Tensor | None = None) -> torch.Tensor:
    if regime is not None:
        losses = []
        unique_regimes = torch.unique(regime)
        pairs_per_regime = max(8, n_pairs // max(int(unique_regimes.numel()), 1))
        for r in unique_regimes:
            mask = regime == r
            pos_idx = torch.nonzero((y_pos > 0.5) & mask, as_tuple=False).squeeze(1)
            neg_idx = torch.nonzero((y_pos <= 0.5) & mask, as_tuple=False).squeeze(1)
            if pos_idx.numel() == 0 or neg_idx.numel() == 0:
                continue
            n = min(pairs_per_regime, int(pos_idx.numel()) * int(neg_idx.numel()))
            pi = pos_idx[torch.randint(0, pos_idx.numel(), (n,), device=score.device)]
            ni = neg_idx[torch.randint(0, neg_idx.numel(), (n,), device=score.device)]
            q_margin = margin + 0.10 * quality[pi].detach()
            losses.append(F.softplus(q_margin - (score[pi] - score[ni])).mean())
        if losses:
            return torch.stack(losses).mean()
        return score.new_tensor(0.0)

    pos_idx = torch.nonzero(y_pos > 0.5, as_tuple=False).squeeze(1)
    neg_idx = torch.nonzero(y_pos <= 0.5, as_tuple=False).squeeze(1)
    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
        return score.new_tensor(0.0)
    n = min(n_pairs, int(pos_idx.numel()) * int(neg_idx.numel()))
    pi = pos_idx[torch.randint(0, pos_idx.numel(), (n,), device=score.device)]
    ni = neg_idx[torch.randint(0, neg_idx.numel(), (n,), device=score.device)]
    q_margin = margin + 0.10 * quality[pi].detach()
    return F.softplus(q_margin - (score[pi] - score[ni])).mean()


def train_epoch(model, dl, opt, pw_buy_t, pw_sell_t,
                sigma_mean_t, sigma_std_t, max_batches: int = 0):
    model.train()
    total_loss = 0.; n = 0
    for batch_idx, batch in enumerate(dl, start=1):
        xs, xb, xe, yb, ys, mfb, mfs, sig, wt, reg = batch
        xs  = xs.to(DEVICE);  xb  = xb.to(DEVICE);  xe  = xe.to(DEVICE)
        yb  = yb.to(DEVICE);  ys  = ys.to(DEVICE)
        mfb = mfb.to(DEVICE); mfs = mfs.to(DEVICE)
        sig = sig.to(DEVICE); wt  = wt.to(DEVICE); reg = reg.to(DEVICE)

        out = model(xs, xb, xe)
        bl, sl, vp = out[:3]

        l_buy  = F.binary_cross_entropy_with_logits(bl, yb, pos_weight=pw_buy_t,  reduction="none")
        l_sell = F.binary_cross_entropy_with_logits(sl, ys, pos_weight=pw_sell_t, reduction="none")

        wb = torch.where(yb > 0.5, 1. + MFE_WEIGHT_BUY  * mfb, torch.ones_like(yb))
        ws = torch.where(ys > 0.5, 1. + MFE_WEIGHT_SELL * mfs, torch.ones_like(ys))

        sig_norm = (sig - sigma_mean_t) / sigma_std_t.clamp_min(1e-8)
        l_aux    = F.mse_loss(vp, sig_norm)

        loss = (((W_BUY * l_buy * wb + W_SELL * l_sell * ws) * wt).sum()
                / wt.sum().clamp_min(1e-6)
                + W_AUX * l_aux)
        if W_QUAL > 0 and len(out) >= 5:
            bq, sq = out[3], out[4]
            l_qb = F.mse_loss(torch.sigmoid(bq), mfb)
            l_qs = F.mse_loss(torch.sigmoid(sq), mfs)
            loss = loss + W_QUAL * (l_qb + l_qs)
        if W_EV > 0 and len(out) >= 7:
            bev, sev = out[5], out[6]
            fee_sigma = FEE_BPS_EV / 10000.0 / sig.clamp_min(SIGMA_FLOOR)
            buy_ev_t = torch.tanh((mfb - mfs - fee_sigma).clamp(-3.0, 3.0))
            sell_ev_t = torch.tanh((mfs - mfb - fee_sigma).clamp(-3.0, 3.0))
            ev_w = torch.where((yb > 0.5) | (ys > 0.5), 2.0, 0.5)
            l_ev = ((F.mse_loss(torch.tanh(bev), buy_ev_t, reduction="none") +
                     F.mse_loss(torch.tanh(sev), sell_ev_t, reduction="none")) * ev_w).mean()
            loss = loss + W_EV * l_ev
        if W_RANK > 0 and len(out) >= 7:
            buy_score = torch.sigmoid(bl) * torch.sigmoid(out[5])
            sell_score = torch.sigmoid(sl) * torch.sigmoid(out[6])
            l_rank = (
                pairwise_rank_loss(buy_score, yb, mfb, RANK_PAIRS, RANK_MARGIN,
                                   reg if RANK_BY_REGIME else None) +
                pairwise_rank_loss(sell_score, ys, mfs, RANK_PAIRS, RANK_MARGIN,
                                   reg if RANK_BY_REGIME else None)
            )
            loss = loss + W_RANK * l_rank

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total_loss += loss.item() * len(xs)
        n += len(xs)
        if max_batches > 0 and batch_idx >= max_batches:
            break
    return total_loss / max(n, 1)


@torch.no_grad()
def predict(model, x_sol, x_btc, x_eth, seq_len, bs=512):
    model.eval()
    buys, sells = [], []
    N = len(x_sol) - seq_len + 1
    for s in range(0, N, bs):
        e    = min(s + bs, N)
        idxs = range(s, e)
        def _stack(arr):
            return torch.tensor(
                np.stack([arr[i: i + seq_len] for i in idxs]),
                dtype=torch.float32, device=DEVICE)
        out = model(_stack(x_sol), _stack(x_btc), _stack(x_eth))
        bl, sl = out[0], out[1]
        b = torch.sigmoid(bl)
        s = torch.sigmoid(sl)
        if QUALITY_INFER and len(out) >= 5:
            b = b * torch.sigmoid(out[3])
            s = s * torch.sigmoid(out[4])
        if EV_INFER and len(out) >= 7:
            b = b * torch.sigmoid(out[5])
            s = s * torch.sigmoid(out[6])
        buys.append(b.cpu().numpy())
        sells.append(s.cpu().numpy())
    return np.concatenate(buys), np.concatenate(sells)


def _resolve_action_threshold(scores, thr):
    if THRESHOLD_MODE in {"absolute", "abs"}:
        return float(thr)
    if THRESHOLD_MODE in {"quantile", "percentile"}:
        q = float(thr)
        if q > 1.0:
            q /= 100.0
        q = min(max(q, 0.0), 1.0)
        return float(np.quantile(scores, q))
    raise ValueError(f"THRESHOLD_MODE no soportado: {THRESHOLD_MODE}")


def make_actions(buy_sc, sell_sc, buy_thr, sell_thr):
    buy_cut = _resolve_action_threshold(buy_sc, buy_thr)
    sell_cut = _resolve_action_threshold(sell_sc, sell_thr)
    b = buy_sc  > buy_cut
    s = sell_sc > sell_cut
    c = b & s
    b = b & (~c | (buy_sc  >= sell_sc))
    s = s & (~c | (sell_sc >  buy_sc))
    return np.where(b, "BUY", np.where(s, "SELL", "HOLD"))


def _simulate_pnl_next_bar(actions, prices, fee=0.0004):
    pnl = 0.; wins = 0; total = 0
    in_trade  = None
    entry_px  = 0.
    for i, act in enumerate(actions):
        if in_trade is None:
            if act in ("BUY", "SELL"):
                in_trade = act; entry_px = prices[i] * (1 + fee if act == "BUY" else 1 - fee)
        else:
            exit_px = prices[i] * (1 - fee if in_trade == "BUY" else 1 + fee)
            ret     = (exit_px - entry_px) / entry_px * (1 if in_trade == "BUY" else -1)
            pnl    += ret * 1000
            wins   += int(ret > 0)
            total  += 1
            in_trade = None
            if act in ("BUY", "SELL"):
                in_trade = act; entry_px = prices[i] * (1 + fee if act == "BUY" else 1 - fee)
    wr = 100 * wins / total if total > 0 else 0.
    return {"pnl": round(pnl, 4), "n_trades": total, "win_rate": round(wr, 2),
            "profit_factor": 0.}


def _simulate_pnl_hold(actions, prices, hold_bars: int, fee=0.0004):
    pnl = 0.; wins = 0; total = 0
    i = 0
    n = len(actions)
    while i < n - 1:
        act = actions[i]
        if act not in ("BUY", "SELL"):
            i += 1
            continue
        exit_i = min(i + hold_bars, n - 1)
        entry_px = prices[i] * (1 + fee if act == "BUY" else 1 - fee)
        exit_px = prices[exit_i] * (1 - fee if act == "BUY" else 1 + fee)
        ret = (exit_px - entry_px) / entry_px * (1 if act == "BUY" else -1)
        pnl += ret * 1000
        wins += int(ret > 0)
        total += 1
        i = exit_i + 1
    wr = 100 * wins / total if total > 0 else 0.
    return {"pnl": round(pnl, 4), "n_trades": total, "win_rate": round(wr, 2),
            "profit_factor": 0.}


def _simulate_pnl_position(actions, prices, fee=0.0004):
    pnl = 0.0
    pos = 0
    entry_px = 0.0
    wins = 0
    total = 0
    gross_wins = []
    gross_losses = []

    for act, px in zip(actions, prices):
        desired = 1 if act == "BUY" else (-1 if act == "SELL" else 0)
        if desired == pos:
            continue
        if pos != 0:
            net = pos * (px - entry_px) / entry_px * 1000.0 - 2.0 * fee * 1000.0
            pnl += net
            total += 1
            if net > 0:
                wins += 1
                gross_wins.append(net)
            else:
                gross_losses.append(-net)
        if desired != 0:
            entry_px = px
        pos = desired

    if pos != 0 and len(prices):
        px = prices[-1]
        net = pos * (px - entry_px) / entry_px * 1000.0 - 2.0 * fee * 1000.0
        pnl += net
        total += 1
        if net > 0:
            wins += 1
            gross_wins.append(net)
        else:
            gross_losses.append(-net)

    wr = 100 * wins / total if total > 0 else 0.0
    pf = 0.0
    if gross_losses and np.mean(gross_losses) > 0:
        pf = float(np.sum(gross_wins) / np.sum(gross_losses))
    return {"pnl": round(pnl, 4), "n_trades": total, "win_rate": round(wr, 2),
            "profit_factor": round(pf, 4)}


def simulate_pnl(actions, prices, fee=0.0004):
    """PnL simulado en USDT por $1000 de capital fijo."""
    if SIM_MODE == "next_bar":
        return _simulate_pnl_next_bar(actions, prices, fee)
    if SIM_MODE == "hold":
        return _simulate_pnl_hold(actions, prices, HOLD_BARS, fee)
    if SIM_MODE == "position":
        return _simulate_pnl_position(actions, prices, fee)
    raise ValueError(f"SIM_MODE no soportado: {SIM_MODE}")


def selection_value(res, min_trades):
    if res["n_trades"] < min_trades: return -1e9
    return res["pnl"]


def _position_side_entries(actions):
    buy_entries = 0
    sell_entries = 0
    pos = 0
    for act in actions:
        desired = 1 if act == "BUY" else (-1 if act == "SELL" else 0)
        if desired != pos and desired != 0:
            if desired == 1:
                buy_entries += 1
            else:
                sell_entries += 1
        pos = desired
    return buy_entries, sell_entries


def _action_side_counts(actions):
    return int((actions == "BUY").sum()), int((actions == "SELL").sum())


def _passes_side_gate(actions):
    if (SELECT_MIN_SIDE_TRADES <= 0 and SELECT_MAX_SIDE_RATIO <= 0 and
            SELECT_MIN_ACTIONS_PER_SIDE <= 0 and SELECT_MAX_ACTION_RATIO <= 0):
        return True
    buy_entries, sell_entries = _position_side_entries(actions)
    if SELECT_MIN_SIDE_TRADES > 0:
        if buy_entries < SELECT_MIN_SIDE_TRADES or sell_entries < SELECT_MIN_SIDE_TRADES:
            return False
    if SELECT_MAX_SIDE_RATIO > 0:
        lo = max(min(buy_entries, sell_entries), 1)
        hi = max(buy_entries, sell_entries)
        if hi / lo > SELECT_MAX_SIDE_RATIO:
            return False
    buy_actions, sell_actions = _action_side_counts(actions)
    if SELECT_MIN_ACTIONS_PER_SIDE > 0:
        if buy_actions < SELECT_MIN_ACTIONS_PER_SIDE or sell_actions < SELECT_MIN_ACTIONS_PER_SIDE:
            return False
    if SELECT_MAX_ACTION_RATIO > 0:
        lo = max(min(buy_actions, sell_actions), 1)
        hi = max(buy_actions, sell_actions)
        if hi / lo > SELECT_MAX_ACTION_RATIO:
            return False
    return True


def _selection_mode_base():
    return SELECT_MODE[6:] if SELECT_MODE.startswith("fixed_") else SELECT_MODE


def _outside_band_distance(x, lo, hi):
    if x < lo:
        return lo - x
    if x > hi:
        return x - hi
    return 0.0


def _selection_quality_adjustment(res, bt=None, st=None):
    adj = 0.0
    if SELECT_PPT_WEIGHT:
        adj += SELECT_PPT_WEIGHT * (float(res["pnl"]) / max(int(res["n_trades"]), 1))
    if SELECT_PF_WEIGHT:
        pf = float(res.get("profit_factor", 0.0))
        if pf > 0:
            adj += SELECT_PF_WEIGHT * math.log(max(pf, 1e-6))
    if SELECT_CONSENSUS_PENALTY and bt is not None and st is not None:
        dist = (
            _outside_band_distance(float(bt), SELECT_CONSENSUS_BUY_LOW, SELECT_CONSENSUS_BUY_HIGH) +
            _outside_band_distance(float(st), SELECT_CONSENSUS_SELL_LOW, SELECT_CONSENSUS_SELL_HIGH)
        )
        adj -= SELECT_CONSENSUS_PENALTY * dist
    return float(adj)


def selection_score(actions, prices, res, min_trades, bt=None, st=None, use_gates=True):
    if res["n_trades"] < min_trades:
        return -1e9
    if use_gates and not _passes_side_gate(actions):
        return -1e9
    mode = _selection_mode_base()
    if mode == "pnl":
        return res["pnl"] + _selection_quality_adjustment(res, bt, st)
    prod_score = res["pnl"] * math.sqrt(max(res["n_trades"], 1))
    if mode == "prod":
        return prod_score + _selection_quality_adjustment(res, bt, st)
    if mode == "forward_prod":
        tail_n = max(2, int(len(actions) * SELECT_TAIL_FRAC))
        tail_actions = actions[-tail_n:]
        tail_prices = prices[-tail_n:]
        tail_res = simulate_pnl(tail_actions, tail_prices)
        tail_min_trades = max(5, int(math.ceil(min_trades * SELECT_TAIL_FRAC)))
        if tail_res["n_trades"] < tail_min_trades:
            return -1e9
        tail_score = tail_res["pnl"] * math.sqrt(max(tail_res["n_trades"], 1))
        neg_penalty = (
            max(-float(res["pnl"]), 0.0) * math.sqrt(max(res["n_trades"], 1)) +
            max(-float(tail_res["pnl"]), 0.0) * math.sqrt(max(tail_res["n_trades"], 1))
        )
        base = float(
            SELECT_TAIL_WEIGHT * tail_score +
            SELECT_FULL_WEIGHT * prod_score -
            SELECT_NEG_TAIL_PENALTY * neg_penalty
        )
        return base + _selection_quality_adjustment(res, bt, st)
    if mode not in {"robust", "stable_prod"}:
        raise ValueError(f"SELECT_MODE no soportado: {SELECT_MODE}")

    chunks = np.array_split(np.arange(len(actions)), max(1, SELECT_CHUNKS))
    chunk_pnls = []
    chunk_scores = []
    for idx in chunks:
        if len(idx) < 2:
            continue
        chunk_res = simulate_pnl(actions[idx], prices[idx])
        chunk_pnls.append(float(chunk_res["pnl"]))
        chunk_scores.append(
            float(chunk_res["pnl"]) * math.sqrt(max(int(chunk_res["n_trades"]), 1))
        )
    if not chunk_pnls:
        base = prod_score if mode == "stable_prod" else res["pnl"]
        return base + _selection_quality_adjustment(res, bt, st)

    chunk_pnls = np.asarray(chunk_pnls, dtype=np.float64)
    if mode == "robust":
        return float(np.median(chunk_pnls) + 0.25 * np.min(chunk_pnls) + 0.25 * res["pnl"])

    chunk_scores = np.asarray(chunk_scores, dtype=np.float64)
    neg_penalty = float(np.maximum(-chunk_scores, 0.0).sum())
    stable_term = float(np.median(chunk_scores) + 0.25 * np.min(chunk_scores))
    base = float(prod_score + SELECT_STABLE_WEIGHT * stable_term
                 - SELECT_NEG_CHUNK_PENALTY * neg_penalty)
    return base + _selection_quality_adjustment(res, bt, st)


def sweep(buy_sc, sell_sc, prices, buy_thrs, sell_thrs):
    return [
        (bt, st, simulate_pnl(make_actions(buy_sc, sell_sc, bt, st), prices))
        for bt in buy_thrs for st in sell_thrs
    ]


# ══════════════════════════════════════════════════════════════════════════════
# 7. PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def load_long_csv(path: Path) -> dict[str, pd.DataFrame]:
    """
    Carga CSV largo (timestamp, symbol, open, high, low, close, volume, ...).
    Devuelve dict {symbol -> DataFrame} alineados por timestamp (intersección).
    """
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, format="mixed")
    raw["symbol"]    = raw["symbol"].astype(str).str.upper().str.strip()

    for col in ["open","high","low","close","volume"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Renombres de columnas opcionales
    if "taker_buy_base" in raw.columns:
        raw = raw.rename(columns={"taker_buy_base": "taker_buy_volume"})
    if "trades" in raw.columns:
        raw = raw.rename(columns={"trades": "n_trades"})

    if "taker_buy_volume" not in raw.columns:
        raw["taker_buy_volume"] = raw["volume"] * 0.5
    if "n_trades" not in raw.columns:
        raw["n_trades"] = 0

    raw["taker_sell_volume"] = raw["volume"] - raw["taker_buy_volume"]
    raw["delta"]             = raw["taker_buy_volume"] - raw["taker_sell_volume"]

    # Split por símbolo y alinear por timestamp (intersección)
    per_sym = {}
    for sym in SYMBOLS:
        sub = (raw[raw["symbol"] == sym]
               .drop_duplicates("timestamp")
               .sort_values("timestamp")
               .reset_index(drop=True))
        per_sym[sym] = sub

    ts_sets   = [set(per_sym[s]["timestamp"]) for s in SYMBOLS]
    ts_common = sorted(ts_sets[0].intersection(*ts_sets[1:]))

    ts_set = set(ts_common)
    for sym in SYMBOLS:
        per_sym[sym] = (per_sym[sym][per_sym[sym]["timestamp"].isin(ts_set)]
                        .sort_values("timestamp")
                        .reset_index(drop=True))

    n0 = len(per_sym[SYMBOLS[0]])
    assert all(len(per_sym[s]) == n0 for s in SYMBOLS), "Desalineación tras filtrado"
    return per_sym, ts_common


def main():
    # ── 7.1 + 7.2 Cargar y alinear desde CSV único ───────────────────────────
    csv_path = _ensure_csv()
    print("\n[1/7] Cargando datos...")
    print(f"  CSV: {csv_path}")
    per_sym, ts_common = load_long_csv(csv_path)

    for sym in SYMBOLS:
        df_s = per_sym[sym]
        print(f"  {sym}: {len(df_s):,} barras  "
              f"{df_s['timestamp'].iloc[0]} → {df_s['timestamp'].iloc[-1]}")

    print(f"\n[2/7] Alineación completada: {len(ts_common):,} barras comunes")

    sol = per_sym["SOLUSDT"]
    btc = per_sym["BTCUSDT"]
    eth = per_sym["ETHUSDT"]

    # ── 7.3 Feature engineering ────────────────────────────────────────────────
    print("\n[3/7] Construyendo features...")
    cache_cfg = {
        "n": len(ts_common),
        "start": str(ts_common[0]),
        "end": str(ts_common[-1]),
        "vol_lookback": VOL_LOOKBACK,
        "timeout_bars": TIMEOUT_BARS,
        "tp_mult": TP_MULT,
        "sl_mult": SL_MULT,
        "sigma_floor": SIGMA_FLOOR,
        "sigma_cap": SIGMA_CAP,
        "sigma_mode": SIGMA_MODE,
        "tb_label_mode": TB_LABEL_MODE,
        "tb_dom_margin": TB_DOM_MARGIN,
        "tb_dom_ratio": TB_DOM_RATIO,
        "tb_ret_hold_bars": TB_RET_HOLD_BARS,
        "tb_ret_mult": TB_RET_MULT,
        "tb_ret_fee_bps": TB_RET_FEE_BPS,
        "feature_set": "v10_leadlag_sessions_groups_20260428",
    }
    cache_key = hashlib.md5(json.dumps(cache_cfg, sort_keys=True).encode()).hexdigest()[:10]
    cache_path = CACHE_DIR / f"v9_features_{cache_key}.pkl"

    if cache_path.exists():
        print(f"  Usando caché: {cache_path.name}")
        bundle = pd.read_pickle(cache_path)
        sol_feats = bundle["sol"]; btc_feats = bundle["btc"]; eth_feats = bundle["eth"]
        cross_feats = bundle["cross"]; sol_labeled = bundle["labeled"]
    else:
        sol_feats   = build_symbol_features(sol, include_temporal=True)
        btc_feats   = build_symbol_features(btc, include_temporal=False)
        eth_feats   = build_symbol_features(eth, include_temporal=False)
        cross_feats = build_cross_features(sol_feats, btc_feats, eth_feats)

        print("  Triple-barrier labeling (solo SOL)...")
        sol_labeled = triple_barrier_label(sol)

        pd.to_pickle({
            "sol": sol_feats, "btc": btc_feats, "eth": eth_feats,
            "cross": cross_feats, "labeled": sol_labeled,
        }, cache_path)
        print(f"  Caché guardada: {cache_path.name}")

    # SOL = home symbol features plus cross-symbol context.
    sol_all_feats = pd.concat([sol_feats, cross_feats], axis=1)
    sol_cols = list(sol_all_feats.columns)
    btc_cols = list(btc_feats.columns)   # 15
    eth_cols = list(eth_feats.columns)   # 15

    print(f"  SOL feats: {len(sol_cols)} | BTC feats: {len(btc_cols)} | ETH feats: {len(eth_cols)}")

    # Alinear índices — usar la columna timestamp como referencia
    ts_series = sol_labeled["timestamp"]

    # Validar labels
    n_buy  = int((sol_labeled["tb_label"] == LABEL_BUY).sum())
    n_sell = int((sol_labeled["tb_label"] == LABEL_SELL).sum())
    n_hold = int((sol_labeled["tb_label"] == LABEL_HOLD).sum())
    print(f"  Labels: BUY={n_buy:,}  SELL={n_sell:,}  HOLD={n_hold:,}")

    # ── 7.4 Splits ────────────────────────────────────────────────────────────
    print("\n[4/7] Definiendo splits...")
    ts_dt = pd.to_datetime(ts_series)
    if ts_dt.dt.tz is None:
        ts_dt = ts_dt.dt.tz_localize("UTC")

    recent_start = ts_dt.max() - pd.Timedelta(days=RECENT_DAYS)

    mask_tr  = (ts_dt <= TRAIN_END).to_numpy()
    mask_val = ((ts_dt > TRAIN_END) & (ts_dt <= VAL_END)).to_numpy()
    mask_te  = ((ts_dt > VAL_END)   & (ts_dt <= TEST_END)).to_numpy()
    mask_rec = (ts_dt >= recent_start).to_numpy()

    MIN_SPLIT = SEQ_LEN * 4   # mínimo razonable para eval
    if mask_val.sum() < MIN_SPLIT or mask_te.sum() < MIN_SPLIT:
        print("  AVISO: splits por fecha insuficientes — usando proporcional 60/15/15/10")
        n   = len(ts_dt)
        idx = np.arange(n)
        b0, b1, b2, b3 = int(n*.60), int(n*.75), int(n*.90), int(n*.90)
        mask_tr  = idx < b0
        mask_val = (idx >= b0) & (idx < b1)
        mask_te  = (idx >= b1) & (idx < b2)
        mask_rec = idx >= b3

    print(f"  Train : {mask_tr.sum():,}  Val: {mask_val.sum():,}  "
          f"Test: {mask_te.sum():,}  Recent: {mask_rec.sum():,}")
    regime_all = build_regime_ids(sol_feats, cross_feats, mask_tr)

    # ── 7.5 Escalar por símbolo ────────────────────────────────────────────────
    print("\n[5/7] Escalado...")
    def _prepare(feat_df: pd.DataFrame, cols: list[str]):
        arr = feat_df[cols].to_numpy(np.float32)
        arr = np.nan_to_num(arr, nan=0., posinf=0., neginf=0.)
        return arr

    raw_sol = _prepare(sol_all_feats, sol_cols)
    raw_btc = _prepare(btc_feats,     btc_cols)
    raw_eth = _prepare(eth_feats,     eth_cols)

    sc_sol = SimpleStandardScaler(); X_sol_all = sc_sol.fit_transform(raw_sol[mask_tr])
    sc_btc = SimpleStandardScaler(); X_btc_all = sc_btc.fit_transform(raw_btc[mask_tr])
    sc_eth = SimpleStandardScaler(); X_eth_all = sc_eth.fit_transform(raw_eth[mask_tr])

    # Aplicar scaler al dataset completo
    X_sol_all = sc_sol.transform(raw_sol)
    X_btc_all = sc_btc.transform(raw_btc)
    X_eth_all = sc_eth.transform(raw_eth)

    # Splits de arrays escalados
    Xs = {sp: (X_sol_all[m], X_btc_all[m], X_eth_all[m])
          for sp, m in [("tr",mask_tr),("val",mask_val),("te",mask_te),("rec",mask_rec)]}

    # Targets y precios
    tb   = sol_labeled["tb_label"].to_numpy(np.int64)
    mfeu = np.nan_to_num(sol_labeled["tb_mfe_up"].to_numpy(np.float32),   nan=0.)
    mfed = np.nan_to_num(sol_labeled["tb_mfe_down"].to_numpy(np.float32), nan=0.)
    sig  = np.nan_to_num(sol_labeled["sigma_h"].to_numpy(np.float32),     nan=SIGMA_FLOOR)
    close_arr = sol_labeled["close"].to_numpy(np.float64)

    def _targets(m):
        yb = (tb[m] == LABEL_BUY).astype(np.float32)
        ys = (tb[m] == LABEL_SELL).astype(np.float32)
        return yb, ys, np.clip(mfeu[m]/2., 0., 1.), np.clip(mfed[m]/2., 0., 1.), sig[m]

    yb_tr, ys_tr, mfb_tr, mfs_tr, sig_tr = _targets(mask_tr)
    reg_tr = regime_all[mask_tr]
    prices_val = close_arr[mask_val]
    prices_te  = close_arr[mask_te]
    prices_rec = close_arr[mask_rec]

    if MAX_EVAL_BARS > 0:
        def _tail_eval(name: str, prices):
            n = min(MAX_EVAL_BARS, len(prices))
            if n <= SEQ_LEN:
                raise ValueError(f"MAX_EVAL_BARS debe ser > SEQ_LEN ({SEQ_LEN}); recibido {MAX_EVAL_BARS}")
            Xs[name] = tuple(x[-n:] for x in Xs[name])
            return prices[-n:]
        prices_val = _tail_eval("val", prices_val)
        prices_te  = _tail_eval("te",  prices_te)
        prices_rec = _tail_eval("rec", prices_rec)
        print(f"  PROBE eval: usando últimas {MAX_EVAL_BARS:,} barras por split")

    n_buy_tr  = yb_tr.sum(); n_sell_tr = ys_tr.sum()
    print(f"  Train labels: BUY={int(n_buy_tr):,}  SELL={int(n_sell_tr):,}"
          f"  HOLD={int(len(yb_tr)-n_buy_tr-n_sell_tr):,}")

    # Curriculum
    easy = (
        ((yb_tr > 0.5) & (mfb_tr > MFE_CUR_THR)) |
        ((ys_tr > 0.5) & (mfs_tr > MFE_CUR_THR)) |
        ((yb_tr + ys_tr) < 0.5)
    )
    cur_w  = np.where(easy[SEQ_LEN-1:], EASY_WEIGHT, 1.).astype(np.float32)
    recency = np.linspace(1., 1. + RECENCY_LAMBDA, len(yb_tr), dtype=np.float32)

    train_ds = MultiSymbolDataset(
        *Xs["tr"], yb_tr, ys_tr, mfb_tr, mfs_tr, sig_tr, SEQ_LEN, recency, reg_tr)
    train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=(DEVICE.type=="cuda"))
    if MAX_TRAIN_BATCHES > 0:
        print(f"  PROBE train: máximo {MAX_TRAIN_BATCHES:,} batches por época")
    print(f"  Train seqs: {len(train_ds):,}  Val barras: {len(prices_val):,}")
    if RANK_BY_REGIME:
        print(f"  Regime rank: mode={REGIME_MODE}  {len(np.unique(reg_tr))} regímenes en TRAIN")

    # ── 7.6 Modelo ────────────────────────────────────────────────────────────
    print("\n[6/7] Inicializando modelo...")
    group_indices = build_sol_feature_groups(sol_cols)
    if ARCH == "v9":
        model = V9MultiSymbol(
            n_sol=len(sol_cols), n_btc=len(btc_cols), n_eth=len(eth_cols),
            seq_len=SEQ_LEN, gru_h=GRU_HIDDEN, n_heads=N_HEADS,
            head_h=HEAD_H, dropout=DROPOUT,
        ).to(DEVICE)
    elif ARCH == "v10":
        model = V10QualityBase(
            n_sol=len(sol_cols), n_btc=len(btc_cols), n_eth=len(eth_cols),
            seq_len=SEQ_LEN, gru_h=GRU_HIDDEN, n_heads=N_HEADS,
            head_h=HEAD_H, dropout=DROPOUT, group_indices=group_indices,
        ).to(DEVICE)
    else:
        raise ValueError(f"ARCH no soportada: {ARCH}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {model.__class__.__name__}: {n_params:,} parámetros")
    fused_dim_print = GRU_HIDDEN * (9 if ARCH == "v10" else 6)
    print(f"  SOL_enc: {len(sol_cols)}→{GRU_HIDDEN*3} | BTC_enc: {len(btc_cols)}→{GRU_HIDDEN*3}"
          f" | ETH_enc: {len(eth_cols)}→{GRU_HIDDEN*3} | fused: {fused_dim_print}")
    if ARCH == "v10":
        print("  V10 groups: " + ", ".join(f"{k}={len(v)}" for k, v in group_indices.items()))

    n_tr = float(len(yb_tr))
    base_pw_buy = (n_tr - n_buy_tr)  / max(n_buy_tr,  1.)
    base_pw_sell = (n_tr - n_sell_tr) / max(n_sell_tr, 1.)
    pw_buy_v = 1.0 + POS_WEIGHT_SCALE * (base_pw_buy - 1.0)
    pw_sell_v = 1.0 + POS_WEIGHT_SCALE * (base_pw_sell - 1.0)
    pw_buy  = torch.tensor(pw_buy_v, dtype=torch.float32, device=DEVICE)
    pw_sell = torch.tensor(pw_sell_v, dtype=torch.float32, device=DEVICE)
    print(f"  pos_weight: BUY={float(pw_buy):.2f}  SELL={float(pw_sell):.2f}")

    sigma_mean_t = torch.tensor(float(np.nanmean(sig_tr)), dtype=torch.float32, device=DEVICE)
    sigma_std_t  = torch.tensor(float(max(np.nanstd(sig_tr), 1e-8)), dtype=torch.float32, device=DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR*0.1)

    buy_thrs  = [round(x,2) for x in np.arange(BUY_THR_FROM,  BUY_THR_TO  + 1e-9, BUY_THR_STEP)]
    sell_thrs = [round(x,2) for x in np.arange(SELL_THR_FROM, SELL_THR_TO + 1e-9, SELL_THR_STEP)]

    # ── 7.7 Entrenamiento ─────────────────────────────────────────────────────
    print("\n[7/7] Entrenando...")
    best_state  = None
    best_metric = -1e18
    best_bt = buy_thrs[0]; best_st = sell_thrs[0]
    best_test = best_recent = None
    buy_te = sell_te = buy_re = sell_re = 0

    for ep in range(1, EPOCHS + 1):
        # Curriculum: sobre-muestrea fáciles en las primeras épocas
        if N_CURRICULUM > 0 and ep <= N_CURRICULUM:
            sampler = WeightedRandomSampler(
                torch.from_numpy(cur_w), num_samples=len(train_ds), replacement=True)
            dl = DataLoader(train_ds, batch_size=BS, sampler=sampler,
                            num_workers=NUM_WORKERS, pin_memory=(DEVICE.type=="cuda"))
        else:
            dl = train_dl

        tr_loss = train_epoch(model, dl, opt, pw_buy, pw_sell,
                              sigma_mean_t, sigma_std_t, MAX_TRAIN_BATCHES)
        scheduler.step()

        # Evaluación en VAL
        b_val, s_val = predict(model, *Xs["val"], SEQ_LEN)
        ep_best = -1e18; ep_bt = buy_thrs[0]; ep_st = sell_thrs[0]
        ep_fallback = False
        p_val = prices_val[SEQ_LEN-1:]
        if SELECT_MODE.startswith("fixed_"):
            ep_bt = round(CONSENSUS_BUY_THR, 2)
            ep_st = round(CONSENSUS_SELL_THR, 2)
            acts_val = make_actions(b_val, s_val, ep_bt, ep_st)
            res = simulate_pnl(acts_val, p_val)
            ep_best = selection_score(acts_val, p_val, res, MIN_VAL_TRADES, ep_bt, ep_st)
        else:
            for bt in buy_thrs:
                for st in sell_thrs:
                    acts_val = make_actions(b_val, s_val, bt, st)
                    res = simulate_pnl(acts_val, p_val)
                    m = selection_score(acts_val, p_val, res, MIN_VAL_TRADES, bt, st)
                    if m > ep_best:
                        ep_best = m; ep_bt = bt; ep_st = st
            if ((ep_best <= -1e8 and SELECT_FALLBACK_NO_GATE) or
                    (ep_best <= 0 and SELECT_FALLBACK_ON_NEG_VAL)):
                ep_fallback = True
                ep_best = -1e18; ep_bt = buy_thrs[0]; ep_st = sell_thrs[0]
                for bt in buy_thrs:
                    for st in sell_thrs:
                        acts_val = make_actions(b_val, s_val, bt, st)
                        res = simulate_pnl(acts_val, p_val)
                        m = selection_score(
                            acts_val, p_val, res, MIN_VAL_TRADES, bt, st, use_gates=False)
                        if m > ep_best:
                            ep_best = m; ep_bt = bt; ep_st = st

        selectable_epoch = SELECT_MAX_EPOCH <= 0 or ep <= SELECT_MAX_EPOCH
        if selectable_epoch and ep_best > best_metric:
            best_metric = ep_best; best_bt = ep_bt; best_st = ep_st
            best_state  = copy.deepcopy(model.state_dict())

            b_te, s_te = predict(model, *Xs["te"],  SEQ_LEN)
            b_re, s_re = predict(model, *Xs["rec"], SEQ_LEN)

            acts_te     = make_actions(b_te, s_te, best_bt, best_st)
            best_test   = simulate_pnl(acts_te, prices_te[SEQ_LEN-1:])
            buy_te  = int((acts_te == "BUY").sum()); sell_te = int((acts_te == "SELL").sum())

            acts_re     = make_actions(b_re, s_re, best_bt, best_st)
            best_recent = simulate_pnl(acts_re, prices_rec[SEQ_LEN-1:])
            buy_re  = int((acts_re == "BUY").sum()); sell_re = int((acts_re == "SELL").sum())

        cur_tag = "C" if (N_CURRICULUM > 0 and ep <= N_CURRICULUM) else " "
        star    = "★" if selectable_epoch and ep_best == best_metric else " "
        info    = ""
        if best_test is not None:
            info = (f" TEST n={best_test['n_trades']} WR={best_test['win_rate']:.1f}%"
                    f" PnL={best_test['pnl']:+.2f} [{buy_te}B/{sell_te}S]"
                    f" | REC n={best_recent['n_trades']} PnL={best_recent['pnl']:+.2f}"
                    f" [{buy_re}B/{sell_re}S]")
        fb_tag = " fallback" if ep_fallback else ""
        print(f"{star}{cur_tag}ep{ep:03d} loss={tr_loss:.4f} val={ep_best:.2f}{fb_tag}"
              f" (b≥{ep_bt:.2f} s≥{ep_st:.2f}){info}")

    # ── Resultados finales ────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"RESULTADO  {RUN_NAME}")
    print("=" * 72)
    print(f"  Thresholds : BUY≥{best_bt:.2f}  SELL≥{best_st:.2f}")
    print(f"  TEST       : n={best_test['n_trades']}  WR={best_test['win_rate']:.1f}%"
          f"  PnL={best_test['pnl']:+.2f}")
    print(f"  RECENT     : n={best_recent['n_trades']}  PnL={best_recent['pnl']:+.2f}")
    if best_metric <= -1e8:
        if CONSENSUS_WARN_ON_NEG_VAL:
            run_status = "invalid_consensus_gate"
        elif EARLY_WARN_ON_NEG_VAL:
            run_status = "warning_invalid_gate_early"
        else:
            run_status = "rejected_invalid_gate"
    elif best_metric > 0:
        run_status = "accepted"
    elif CONSENSUS_WARN_ON_NEG_VAL:
        run_status = "warning_neg_val_consensus"
    elif EARLY_WARN_ON_NEG_VAL:
        run_status = "warning_neg_val_early"
    else:
        run_status = "rejected"
    if best_metric <= 0:
        if best_metric <= -1e8:
            if EARLY_WARN_ON_NEG_VAL:
                print(f"  STATUS     : WARNING — ningun punto paso gates en VAL; metric={best_metric:+.2f} en modo early max_ep={SELECT_MAX_EPOCH}")
            else:
                print(f"  STATUS     : INVALID — ningun punto seleccionable paso gates; metric={best_metric:+.2f}")
        elif CONSENSUS_WARN_ON_NEG_VAL:
            print(f"  STATUS     : WARNING — best VAL metric={best_metric:+.2f} <= 0 en modo consenso")
        elif EARLY_WARN_ON_NEG_VAL:
            print(f"  STATUS     : WARNING — best VAL metric={best_metric:+.2f} <= 0 en modo early max_ep={SELECT_MAX_EPOCH}")
        else:
            print(f"  STATUS     : RECHAZADO — best VAL metric={best_metric:+.2f} <= 0")
    print(f"  Baseline   : 131 trades  WR=62.6%  PnL=+18.14 (meta_v6bd_ctx_v1)")
    print(f"  Prod v8f4  : 218 trades  WR=50.5%  PnL=+67.66 (v8f4_mfe70)")

    # ── Barrido post-hoc sobre TEST ───────────────────────────────────────────
    model.load_state_dict(best_state)
    b_te, s_te = predict(model, *Xs["te"],  SEQ_LEN)
    b_re, s_re = predict(model, *Xs["rec"], SEQ_LEN)
    p_te = prices_te[SEQ_LEN-1:]
    p_re = prices_rec[SEQ_LEN-1:]

    asym = [round(x,2) for x in np.arange(0.30, 0.92, 0.05)]
    rows_post = [
        (bt, st,
         simulate_pnl(make_actions(b_te, s_te, bt, st), p_te),
         simulate_pnl(make_actions(b_re, s_re, bt, st), p_re))
        for bt in asym for st in asym
    ]
    good = [(bt, st, tr, rr) for bt, st, tr, rr in rows_post
            if tr["pnl"] > 0 and rr["pnl"] >= 0]
    good.sort(key=lambda r: r[2]["pnl"], reverse=True)

    print("\nTOP-10 post-hoc (TEST>0 y RECENT≥0):")
    for bt, st, tr, rr in good[:10]:
        acts = make_actions(b_te, s_te, bt, st)
        print(f"  B≥{bt:.2f} S≥{st:.2f}  TEST n={tr['n_trades']} WR={tr['win_rate']:.1f}%"
              f" PnL={tr['pnl']:+.2f} [{(acts=='BUY').sum()}B/{(acts=='SELL').sum()}S]"
              f"  |  REC n={rr['n_trades']} PnL={rr['pnl']:+.2f}")

    # ── Guardar checkpoint ────────────────────────────────────────────────────
    ckpt = {
        "model_state": best_state,
        "sol_cols": sol_cols, "btc_cols": btc_cols, "eth_cols": eth_cols,
        "sc_sol_mean": sc_sol.mean_.tolist(), "sc_sol_scale": sc_sol.scale_.tolist(),
        "sc_btc_mean": sc_btc.mean_.tolist(), "sc_btc_scale": sc_btc.scale_.tolist(),
        "sc_eth_mean": sc_eth.mean_.tolist(), "sc_eth_scale": sc_eth.scale_.tolist(),
        "seq_len": SEQ_LEN, "best_buy_thr": best_bt, "best_sell_thr": best_st,
        "sim_mode": SIM_MODE, "hold_bars": HOLD_BARS,
        "arch": {
            "name": ARCH,
            "n_sol": len(sol_cols), "n_btc": len(btc_cols), "n_eth": len(eth_cols),
            "seq_len": SEQ_LEN, "gru_h": GRU_HIDDEN, "n_heads": N_HEADS,
            "head_h": HEAD_H, "dropout": DROPOUT,
            "group_indices": group_indices if ARCH == "v10" else None,
            "quality_infer": QUALITY_INFER, "w_qual": W_QUAL,
            "ev_infer": EV_INFER, "w_ev": W_EV, "fee_bps_ev": FEE_BPS_EV,
            "w_rank": W_RANK, "rank_by_regime": RANK_BY_REGIME,
            "regime_mode": REGIME_MODE,
            "rank_pairs": RANK_PAIRS, "rank_margin": RANK_MARGIN,
            "pos_weight_scale": POS_WEIGHT_SCALE,
            "select_mode": SELECT_MODE, "select_chunks": SELECT_CHUNKS,
            "select_stable_weight": SELECT_STABLE_WEIGHT,
            "select_neg_chunk_penalty": SELECT_NEG_CHUNK_PENALTY,
            "select_tail_frac": SELECT_TAIL_FRAC,
            "select_tail_weight": SELECT_TAIL_WEIGHT,
            "select_full_weight": SELECT_FULL_WEIGHT,
            "select_neg_tail_penalty": SELECT_NEG_TAIL_PENALTY,
            "select_max_epoch": SELECT_MAX_EPOCH,
            "early_warn_on_neg_val": EARLY_WARN_ON_NEG_VAL,
            "select_min_side_trades": SELECT_MIN_SIDE_TRADES,
            "select_max_side_ratio": SELECT_MAX_SIDE_RATIO,
            "select_min_actions_per_side": SELECT_MIN_ACTIONS_PER_SIDE,
            "select_max_action_ratio": SELECT_MAX_ACTION_RATIO,
            "select_fallback_no_gate": SELECT_FALLBACK_NO_GATE,
            "select_fallback_on_neg_val": SELECT_FALLBACK_ON_NEG_VAL,
            "select_ppt_weight": SELECT_PPT_WEIGHT,
            "select_pf_weight": SELECT_PF_WEIGHT,
            "select_consensus_penalty": SELECT_CONSENSUS_PENALTY,
            "select_consensus_buy_low": SELECT_CONSENSUS_BUY_LOW,
            "select_consensus_buy_high": SELECT_CONSENSUS_BUY_HIGH,
            "select_consensus_sell_low": SELECT_CONSENSUS_SELL_LOW,
            "select_consensus_sell_high": SELECT_CONSENSUS_SELL_HIGH,
            "threshold_mode": THRESHOLD_MODE,
            "consensus_buy_thr": CONSENSUS_BUY_THR,
            "consensus_sell_thr": CONSENSUS_SELL_THR,
            "consensus_warn_on_neg_val": CONSENSUS_WARN_ON_NEG_VAL,
        },
        "label_cfg": {
            "vol_lookback": VOL_LOOKBACK, "timeout_bars": TIMEOUT_BARS,
            "tp_mult": TP_MULT, "sl_mult": SL_MULT,
            "sigma_floor": SIGMA_FLOOR, "sigma_cap": SIGMA_CAP,
            "sigma_mode": SIGMA_MODE,
            "tb_label_mode": TB_LABEL_MODE,
            "tb_dom_margin": TB_DOM_MARGIN, "tb_dom_ratio": TB_DOM_RATIO,
            "tb_ret_hold_bars": TB_RET_HOLD_BARS, "tb_ret_mult": TB_RET_MULT,
            "tb_ret_fee_bps": TB_RET_FEE_BPS,
        },
        "best_test": best_test, "best_recent": best_recent,
    }
    torch.save(ckpt, OUT_DIR / "model_final.pt")
    with open(OUT_DIR / "summary.json", "w") as fh:
        json.dump({
            "version": RUN_NAME,
            "buy_thr": best_bt, "sell_thr": best_st,
            "arch": ARCH, "sim_mode": SIM_MODE, "hold_bars": HOLD_BARS,
            "select_mode": SELECT_MODE,
            "threshold_mode": THRESHOLD_MODE,
            "best_val_metric": round(float(best_metric), 4),
            "status": run_status,
            "select_quality": {
                "ppt_weight": SELECT_PPT_WEIGHT,
                "pf_weight": SELECT_PF_WEIGHT,
                "consensus_penalty": SELECT_CONSENSUS_PENALTY,
            },
            "test": best_test, "recent": best_recent,
        }, fh, indent=2)

    print(f"\nCheckpoint guardado: {OUT_DIR}/model_final.pt")

    # ── Análisis de atención (qué símbolo aporta más) ─────────────────────────
    if hasattr(model, "cross_attn"):
        print("\nAnálisis de atención cross-symbol (TEST):")
        model.eval()
        attn_weights = []
        N = len(Xs["te"][0]) - SEQ_LEN + 1
        with torch.no_grad():
            for s in range(0, N, 512):
                e = min(s + 512, N)
                def _b(arr):
                    return torch.tensor(
                        np.stack([arr[i:i+SEQ_LEN] for i in range(s, e)]),
                        dtype=torch.float32, device=DEVICE)
                xs, xb, xe = _b(Xs["te"][0]), _b(Xs["te"][1]), _b(Xs["te"][2])
                h_sol = model.sol_enc(xs)
                h_btc = model.btc_enc(xb)
                h_eth = model.eth_enc(xe)
                q  = h_sol.unsqueeze(1)
                kv = torch.stack([h_btc, h_eth], dim=1)
                _, w = model.cross_attn.mha(q, kv, kv)  # w: (B, 1, 2)
                attn_weights.append(w.squeeze(1).cpu().numpy())  # (B, 2)

        attn_all = np.concatenate(attn_weights, axis=0)  # (N, 2)
        print(f"  BTC weight: {attn_all[:,0].mean():.3f} ± {attn_all[:,0].std():.3f}")
        print(f"  ETH weight: {attn_all[:,1].mean():.3f} ± {attn_all[:,1].std():.3f}")
    elif ARCH == "v10":
        print("\nAnálisis v10:")
        print("  Tokens:", ", ".join(["SOL", "BTC", "ETH", *model.group_names]))


if __name__ == "__main__":
    main()
