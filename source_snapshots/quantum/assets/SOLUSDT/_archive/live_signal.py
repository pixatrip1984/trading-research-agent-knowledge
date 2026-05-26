"""
live_signal.py — Módulo compacto de inferencia en vivo

Obtiene las últimas barras de Binance REST API y emite señal
del ensemble entrenado (v3p × 0.70 + v3i × 0.24 + v3l × 0.06).

Uso rápido:
    python3 live_signal.py                        # SOL, señal del último bar
    python3 live_signal.py --symbol ETH           # otro símbolo
    python3 live_signal.py --bars 5               # últimas 5 señales
    python3 live_signal.py --threshold 0.74       # override umbral
    python3 live_signal.py --model v3p            # un solo modelo
    python3 live_signal.py --csv path/a/datos.csv # desde CSV local

Importado como módulo:
    from live_signal import get_signal
    sig = get_signal("SOL")          # {"action": "BUY", "confidence": 0.81, ...}
"""

import sys
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════
# CONFIG POR DEFECTO  (editar aquí o pasar --args)
# ══════════════════════════════════════════════════════════════

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "imitation_results"
META_V6A_PATH = MODELS_DIR / "v6a_meta_aggr8" / "model_final.pt"
META_V6B_PATH = MODELS_DIR / "v6b_side_bal_full8" / "model_final.pt"
META_V6D_PATH = MODELS_DIR / "v6d_round_macro_recent8" / "model_final.pt"

DEFAULT_SYMBOL    = "SOL"
DEFAULT_INTERVAL  = "5m"
DEFAULT_THRESHOLD = 0.740
DEFAULT_POLICY    = "fixed"
DEFAULT_N_FETCH   = 600   # barras a pedir (necesitamos ≥ 400 válidas)
N_LOOKBACK        = 400   # mínimo para que las features no sean NaN

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP   = {0: "SELL", 1: "HOLD", 2: "BUY"}
DEVICE    = "cpu"

# Pesos ensemble (deben sumar 1.0)
ENSEMBLE_WEIGHTS = {
    "v3p": 0.70,
    "v3i": 0.24,
    "v3l": 0.06,
}

# Política de aceptación opcional.
# fixed:
#   usa un threshold global único
# extremes_v1:
#   baja BUY solo en extremo alto de Bollinger
#   baja SELL solo en extremo bajo de Bollinger
# margin_v1:
#   ignora HOLD como argmax y opera por margen direccional del ensemble:
#   P(BUY)-P(SELL). Es una politica agresiva de investigacion.
# margin_ms_v1:
#   igual que margin_v1, pero exige convergencia multi-escala del mismo margen
#   en ventanas 6 y 12 de barras de 5m.
# meta_v6a_aggr_side_v1:
#   meta-filtro entrenado sobre señales débiles convergentes de prod_dir_margin.
#   deja pasar señales fuertes y decide por lado en la zona débil.
# meta_v6b_bal_side_v1:
#   igual base de margen, pero con acceptores separados por lado.
# meta_v6bd_ctx_v1 / meta_v6bd_ctx_aggr_v1:
#   usa v6b como acceptor principal y v6d solo como rescate SELL contextual
#   en zonas altas de precio.
POLICY_CONFIGS = {
    "fixed": {
        "buy_hi": DEFAULT_THRESHOLD,
        "buy_lo": DEFAULT_THRESHOLD,
        "sell_hi": DEFAULT_THRESHOLD,
        "sell_lo": DEFAULT_THRESHOLD,
        "bb_high_cut": 0.15,
        "bb_low_cut": -0.15,
    },
    "extremes_v1": {
        "buy_hi": 0.74,
        "buy_lo": 0.66,
        "sell_hi": 0.64,
        "sell_lo": 0.62,
        "bb_high_cut": 0.15,
        "bb_low_cut": -0.15,
    },
    "margin_v1": {
        "buy_margin": 0.54,
        "sell_margin": 0.46,
        "buy_hi": DEFAULT_THRESHOLD,
        "buy_lo": DEFAULT_THRESHOLD,
        "sell_hi": DEFAULT_THRESHOLD,
        "sell_lo": DEFAULT_THRESHOLD,
        "bb_high_cut": 0.15,
        "bb_low_cut": -0.15,
    },
    "margin_ms_v1": {
        "buy_margin": 0.54,
        "sell_margin": 0.46,
        "mid_margin": 0.22,
        "long_margin": 0.22,
        "mid_window": 6,
        "long_window": 12,
        "buy_hi": DEFAULT_THRESHOLD,
        "buy_lo": DEFAULT_THRESHOLD,
        "sell_hi": DEFAULT_THRESHOLD,
        "sell_lo": DEFAULT_THRESHOLD,
        "bb_high_cut": 0.15,
        "bb_low_cut": -0.15,
    },
    "meta_v6a_aggr_side_v1": {
        "strong_buy": 0.54,
        "strong_sell": 0.46,
        "weak_buy": 0.30,
        "weak_sell": 0.34,
        "mid_margin": 0.10,
        "long_margin": 0.10,
        "mid_window": 6,
        "long_window": 12,
        "accept_buy_thr": 0.84,
        "accept_sell_thr": 0.68,
        "model_path": META_V6A_PATH,
    },
    "meta_v6b_bal_side_v1": {
        "strong_buy": 0.54,
        "strong_sell": 0.46,
        "weak_buy": 0.30,
        "weak_sell": 0.34,
        "mid_margin": 0.10,
        "long_margin": 0.10,
        "mid_window": 6,
        "long_window": 12,
        "accept_buy_thr": 0.71,
        "accept_sell_thr": 0.63,
        "model_path": META_V6B_PATH,
    },
    "meta_v6bd_ctx_v1": {
        "strong_buy": 0.54,
        "strong_sell": 0.46,
        "weak_buy": 0.30,
        "weak_sell": 0.34,
        "mid_margin": 0.10,
        "long_margin": 0.10,
        "mid_window": 6,
        "long_window": 12,
        "accept_buy_thr": 0.71,
        "accept_sell_thr": 0.63,
        "model_path": META_V6B_PATH,
        "rescue_model_path": META_V6D_PATH,
        "rescue_sell_thr": 0.695,
        "rescue_base_floor": 0.60,
        "rescue_bb_pos_min": 0.35,
        "rescue_price_pos_min": 0.675,
    },
    "meta_v6bd_ctx_aggr_v1": {
        "strong_buy": 0.54,
        "strong_sell": 0.46,
        "weak_buy": 0.30,
        "weak_sell": 0.34,
        "mid_margin": 0.10,
        "long_margin": 0.10,
        "mid_window": 6,
        "long_window": 12,
        "accept_buy_thr": 0.71,
        "accept_sell_thr": 0.63,
        "model_path": META_V6B_PATH,
        "rescue_model_path": META_V6D_PATH,
        "rescue_sell_thr": 0.695,
        "rescue_base_floor": 0.60,
        "rescue_bb_pos_min": 0.25,
        "rescue_price_pos_min": 0.675,
    },
}


# ══════════════════════════════════════════════════════════════
# ARQUITECTURAS
# ══════════════════════════════════════════════════════════════

class PolicyMLP_2L(nn.Module):
    def __init__(self, n_in, h1, h2, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),   nn.ReLU(), nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class PolicyMLP_3L(nn.Module):
    def __init__(self, n_in, h1, h2, h3, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),   nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(h2, h3),   nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class MetaMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


# ══════════════════════════════════════════════════════════════
# CARGA DE MODELOS
# ══════════════════════════════════════════════════════════════

def _load_checkpoint(version: str) -> tuple:
    """Carga un modelo desde imitation_results/<version>/model_final.pt"""
    path = MODELS_DIR / version / "model_final.pt"
    if not path.exists():
        raise FileNotFoundError(f"No se encontró checkpoint: {path}")
    ck = torch.load(path, map_location=DEVICE)
    cfg = ck["config"]

    if "h3" in cfg:
        n_in = len(ck["feature_cols"])
        m = PolicyMLP_3L(n_in, cfg["h1"], cfg["h2"], cfg["h3"], cfg["dropout"])
    else:
        n_in = len(ck["feature_cols"])
        m = PolicyMLP_2L(n_in, cfg["h1"], cfg["h2"], cfg["dropout"])

    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def load_ensemble(versions: list[str] | None = None) -> list[tuple]:
    """Carga los modelos del ensemble. Retorna [(model, checkpoint), ...]"""
    versions = versions or list(ENSEMBLE_WEIGHTS.keys())
    ensemble = []
    for v in versions:
        try:
            m, ck = _load_checkpoint(v)
            ensemble.append((v, m, ck))
        except FileNotFoundError as e:
            print(f"  AVISO: {e} — se omitirá del ensemble", file=sys.stderr)
    if not ensemble:
        raise RuntimeError("No se pudo cargar ningún modelo del ensemble.")
    return ensemble


_META_V6A_CACHE = {}
_META_V6B_CACHE = {}


def _load_meta_v6a(model_path: Path) -> tuple[nn.Module, dict]:
    global _META_V6A_CACHE
    model_path = Path(model_path)
    cached = _META_V6A_CACHE.get(str(model_path))
    if cached is not None:
        return cached
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró checkpoint meta: {model_path}")
    ck = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = MetaMLP(len(ck["feature_cols"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    _META_V6A_CACHE[str(model_path)] = (model, ck)
    return _META_V6A_CACHE[str(model_path)]


def _load_meta_v6b(model_path: Path) -> tuple[nn.Module, nn.Module, dict]:
    global _META_V6B_CACHE
    model_path = Path(model_path)
    cached = _META_V6B_CACHE.get(str(model_path))
    if cached is not None:
        return cached
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró checkpoint meta side: {model_path}")
    ck = torch.load(model_path, map_location=DEVICE, weights_only=False)
    buy_model = MetaMLP(len(ck["feature_cols"]))
    sell_model = MetaMLP(len(ck["feature_cols"]))
    buy_model.load_state_dict(ck["buy_state_dict"])
    sell_model.load_state_dict(ck["sell_state_dict"])
    buy_model.eval()
    sell_model.eval()
    _META_V6B_CACHE[str(model_path)] = (buy_model, sell_model, ck)
    return _META_V6B_CACHE[str(model_path)]


# ══════════════════════════════════════════════════════════════
# OBTENCIÓN DE DATOS
# ══════════════════════════════════════════════════════════════

def fetch_klines(symbol: str, interval: str = "5m", limit: int = 600) -> pd.DataFrame:
    """
    Descarga las últimas `limit` velas de Binance REST API (sin API key).
    Retorna DataFrame con columnas: timestamp, open, high, low, close, volume, delta
    """
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": f"{symbol.upper()}USDT", "interval": interval, "limit": limit}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    raw = r.json()

    df = pd.DataFrame(raw, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "n_trades",
        "taker_buy_base", "taker_buy_quote", "_ignore"
    ])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume", "taker_buy_base"]:
        df[col] = df[col].astype(float)

    # delta = buy_volume - sell_volume = 2×taker_buy − total_volume
    df["delta"] = 2 * df["taker_buy_base"] - df["volume"]

    return df[["timestamp", "open", "high", "low", "close", "volume", "delta"]].copy()


def load_csv(path: str | Path, n_last: int | None = None) -> pd.DataFrame:
    """Carga datos desde CSV local. Asume columnas estándar OHLCV."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    if n_last:
        df = df.tail(n_last).reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════
# FEATURES
# ══════════════════════════════════════════════════════════════

def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Construye todas las features (20 en total) a partir de OHLCV.
    Retorna (X_raw: ndarray [N×20], feature_names: list).
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    N = len(df)

    log_c  = np.log(df["close"].values)
    s_c    = pd.Series(df["close"].values)
    s_h    = pd.Series(df["high"].values)
    s_l    = pd.Series(df["low"].values)
    s_vol  = pd.Series(df["volume"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    ts_dt  = pd.to_datetime(df["timestamp"])

    feat = {}

    # Retornos logarítmicos
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(
            np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]])
        )
    feat["ret_288"] = pd.Series(
        np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]])
    )

    # Volatilidad realizada
    feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()

    # RSI 14 normalizado a [0, 1]
    dp   = s_c.diff()
    gain = dp.where(dp > 0, 0.0)
    loss = (-dp).where(dp < 0, 0.0)
    avg_g = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_l = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))) / 100.0

    # Bollinger Bands
    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

    # Volumen z-score
    mu_v = s_vol.rolling(50, min_periods=50).mean()
    sd_v = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu_v) / sd_v.replace(0, np.nan)

    # Delta ratio (order flow)
    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns \
              else pd.Series(np.zeros(N))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

    # Posición en rango 24h
    rm  = s_h.rolling(288, min_periods=288).max()
    rmi = s_l.rolling(288, min_periods=288).min()
    feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)

    # Tiempo cíclico
    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow  = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"]  = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"]  = pd.Series(np.cos(2 * np.pi * dow / 7))

    # Features extra (para v3l)
    feat["hl_range"] = (s_h - s_l) / s_c.replace(0, np.nan)
    feat["ret_96"]   = pd.Series(
        np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])
    )
    feat["ret_144"]  = pd.Series(
        np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])
    )

    feat_names = list(feat.keys())   # 20 features en este orden
    X_raw = pd.DataFrame(feat).values.astype(np.float64)
    X_raw[np.isinf(X_raw)] = np.nan
    return X_raw, feat_names


def apply_scaler(X_raw: np.ndarray, feat_names: list[str], ck: dict) -> np.ndarray:
    """
    Aplica la normalización guardada en el checkpoint.
    Selecciona las columnas correctas para cada modelo (17 o 20 features).
    """
    mean  = np.array(ck["scaler_mean"])
    scale = np.array(ck["scaler_scale"])
    lo    = np.array(ck["clip_lo"])
    hi    = np.array(ck["clip_hi"])
    meds  = np.array(ck["medians"])
    cols  = ck["feature_cols"]

    col_idx = [feat_names.index(c) for c in cols]
    X = X_raw[:, col_idx].copy()

    nans = np.where(np.isnan(X))
    X[nans] = np.take(meds, nans[1])
    np.clip(X, lo, hi, out=X)
    return ((X - mean) / scale).astype(np.float32)


# ══════════════════════════════════════════════════════════════
# INFERENCIA
# ══════════════════════════════════════════════════════════════

@torch.no_grad()
def _model_probs(m: nn.Module, X: np.ndarray, bs: int = 512) -> np.ndarray:
    """Pasa X por el modelo en batches y retorna softmax probabilities."""
    out = []
    xt = torch.tensor(X)
    for i in range(0, len(xt), bs):
        out.append(torch.softmax(m(xt[i:i+bs]), dim=1))
    return torch.cat(out).numpy()


def _roll_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).mean().to_numpy()


def _roll_std(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).std().to_numpy()


def _safe_nanmin(arr: np.ndarray, axis: int) -> np.ndarray:
    valid = np.isfinite(arr)
    tmp = np.where(valid, arr, np.inf)
    out = tmp.min(axis=axis)
    out[valid.sum(axis=axis) == 0] = np.nan
    return out


def _safe_nanmax(arr: np.ndarray, axis: int) -> np.ndarray:
    valid = np.isfinite(arr)
    tmp = np.where(valid, arr, -np.inf)
    out = tmp.max(axis=axis)
    out[valid.sum(axis=axis) == 0] = np.nan
    return out


def _safe_nanmean(arr: np.ndarray, axis: int) -> np.ndarray:
    valid = np.isfinite(arr)
    num = np.where(valid, arr, 0.0).sum(axis=axis)
    den = valid.sum(axis=axis)
    return np.divide(num, den, out=np.full(num.shape, np.nan, dtype=np.float64), where=den > 0)


def _safe_nanstd(arr: np.ndarray, axis: int) -> np.ndarray:
    mean = _safe_nanmean(arr, axis=axis)
    expanded = np.expand_dims(mean, axis=axis)
    valid = np.isfinite(arr)
    sq = np.where(valid, (arr - expanded) ** 2, 0.0).sum(axis=axis)
    den = valid.sum(axis=axis)
    out = np.divide(sq, den, out=np.full(sq.shape, np.nan, dtype=np.float64), where=den > 0)
    return np.sqrt(out)


def _same_bucket_density(bucket: np.ndarray, window: int) -> np.ndarray:
    bucket = bucket.astype(np.int64, copy=False)
    n = len(bucket)
    out = np.empty(n, dtype=np.float32)
    seen: dict[int, int] = {}
    occ = np.empty(n, dtype=np.int32)
    pos_map: dict[int, list[int]] = {}
    for i, b in enumerate(bucket):
        occ_i = seen.get(int(b), 0)
        occ[i] = occ_i
        seen[int(b)] = occ_i + 1
        pos_map.setdefault(int(b), []).append(i)
    pos_map_np = {k: np.asarray(v, dtype=np.int32) for k, v in pos_map.items()}
    left_edge = np.arange(n, dtype=np.int32) - window + 1
    for i, b in enumerate(bucket):
        arr = pos_map_np[int(b)]
        left = np.searchsorted(arr, left_edge[i], side="left")
        out[i] = ((occ[i] + 1) - left) / float(window)
    return out


def _v6d_struct_round_feat_map(df_valid: pd.DataFrame, ck_cfg: dict) -> dict[str, np.ndarray]:
    close = df_valid["close"].to_numpy(dtype=np.float64)
    high = df_valid["high"].to_numpy(dtype=np.float64)
    low = df_valid["low"].to_numpy(dtype=np.float64)
    s_c = pd.Series(close)
    s_h = pd.Series(high)
    s_l = pd.Series(low)
    feat_map: dict[str, np.ndarray] = {}

    struct_windows = list(ck_cfg.get("struct_windows", [4, 8, 16, 32]))
    fib_tol = float(ck_cfg.get("fib_tol", 0.06))
    cluster_tol = float(ck_cfg.get("cluster_tol", 0.12))
    fib_levels = np.array([0.236, 0.382, 0.500, 0.618, 0.786], dtype=np.float32)

    for w in struct_windows:
        hh = s_h.rolling(w, min_periods=w).max()
        ll = s_l.rolling(w, min_periods=w).min()
        rng = (hh - ll).replace(0, np.nan)
        pos = (s_c - ll) / rng
        span = rng / s_c.replace(0, np.nan)
        mid_dev = (s_c - (hh + ll) / 2.0) / rng

        fib_mat = np.abs(pos.to_numpy()[:, None] - fib_levels[None, :])
        feat_map[f"range_pos_{w}"] = pos.to_numpy(dtype=np.float32)
        feat_map[f"range_span_{w}"] = span.to_numpy(dtype=np.float32)
        feat_map[f"mid_dev_{w}"] = mid_dev.to_numpy(dtype=np.float32)
        feat_map[f"fib_min_{w}"] = _safe_nanmin(fib_mat, axis=1).astype(np.float32)
        feat_map[f"fib_382_{w}"] = fib_mat[:, 1].astype(np.float32)
        feat_map[f"fib_618_{w}"] = fib_mat[:, 3].astype(np.float32)

        near_high_now = (s_h >= (hh - cluster_tol * rng)).astype(float)
        near_low_now = (s_l <= (ll + cluster_tol * rng)).astype(float)
        feat_map[f"high_cluster_{w}"] = near_high_now.rolling(w, min_periods=w).mean().to_numpy(dtype=np.float32)
        feat_map[f"low_cluster_{w}"] = near_low_now.rolling(w, min_periods=w).mean().to_numpy(dtype=np.float32)

    fib_stack = np.column_stack([feat_map[f"fib_min_{w}"] for w in struct_windows]).astype(np.float32)
    hi_stack = np.column_stack([feat_map[f"range_pos_{w}"] for w in struct_windows]).astype(np.float32)
    span_0 = feat_map[f"range_span_{struct_windows[0]}"]
    span_n = feat_map[f"range_span_{struct_windows[-1]}"]
    high_cluster_stack = np.column_stack([feat_map[f"high_cluster_{w}"] for w in struct_windows]).astype(np.float32)
    low_cluster_stack = np.column_stack([feat_map[f"low_cluster_{w}"] for w in struct_windows]).astype(np.float32)

    feat_map["fib_confluence"] = np.nansum(fib_stack <= fib_tol, axis=1).astype(np.float32)
    feat_map["high_extreme_confluence"] = np.nansum(hi_stack >= 0.85, axis=1).astype(np.float32)
    feat_map["low_extreme_confluence"] = np.nansum(hi_stack <= 0.15, axis=1).astype(np.float32)
    feat_map["range_compression_4_32"] = (span_0 / span_n).astype(np.float32)
    feat_map["high_cluster_mean"] = _safe_nanmean(high_cluster_stack, axis=1).astype(np.float32)
    feat_map["low_cluster_mean"] = _safe_nanmean(low_cluster_stack, axis=1).astype(np.float32)
    feat_map["fib_min_best"] = _safe_nanmin(fib_stack, axis=1).astype(np.float32)
    feat_map["swing_pos_dispersion"] = _safe_nanstd(hi_stack, axis=1).astype(np.float32)

    round_grids = [float(x) for x in ck_cfg.get("round_grids", [0.25, 0.5, 1.0, 2.0, 5.0])]
    round_windows = [int(x) for x in ck_cfg.get("round_windows", [12, 48, 144])]
    round_tol = float(ck_cfg.get("round_tol", 0.08))
    round_abs_cols: list[str] = []
    touch_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}
    rej_up_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}
    rej_dn_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}
    same_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}

    for grid in round_grids:
        tag = f"{grid:g}".replace(".", "p")
        scaled_close = close / grid
        nearest = np.round(scaled_close)
        signed_offset = scaled_close - nearest
        abs_offset = np.abs(signed_offset)
        feat_map[f"round_abs_{tag}"] = abs_offset.astype(np.float32)
        feat_map[f"round_signed_{tag}"] = signed_offset.astype(np.float32)
        feat_map[f"round_up_gap_{tag}"] = (np.ceil(scaled_close) - scaled_close).astype(np.float32)
        feat_map[f"round_dn_gap_{tag}"] = (scaled_close - np.floor(scaled_close)).astype(np.float32)
        round_abs_cols.append(f"round_abs_{tag}")

        near_round = (abs_offset <= round_tol).astype(np.float32)
        scaled_high = high / grid
        scaled_low = low / grid
        high_abs = np.abs(scaled_high - np.round(scaled_high))
        low_abs = np.abs(scaled_low - np.round(scaled_low))
        high_level = np.round(scaled_high) * grid
        low_level = np.round(scaled_low) * grid
        reject_up = ((high_abs <= round_tol) & (close + 1e-12 < high_level)).astype(np.float32)
        reject_dn = ((low_abs <= round_tol) & (close - 1e-12 > low_level)).astype(np.float32)
        bucket = np.round(close / grid).astype(np.int64)

        for w in round_windows:
            touch_col = f"round_touch_{tag}_{w}"
            rej_up_col = f"round_reject_up_{tag}_{w}"
            rej_dn_col = f"round_reject_dn_{tag}_{w}"
            same_col = f"round_same_bucket_{tag}_{w}"
            feat_map[touch_col] = _roll_mean(near_round, w).astype(np.float32)
            feat_map[rej_up_col] = _roll_mean(reject_up, w).astype(np.float32)
            feat_map[rej_dn_col] = _roll_mean(reject_dn, w).astype(np.float32)
            feat_map[same_col] = _same_bucket_density(bucket, w).astype(np.float32)
            touch_cols_by_win[w].append(touch_col)
            rej_up_cols_by_win[w].append(rej_up_col)
            rej_dn_cols_by_win[w].append(rej_dn_col)
            same_cols_by_win[w].append(same_col)

    round_abs_stack = np.column_stack([feat_map[c] for c in round_abs_cols]).astype(np.float32)
    feat_map["round_confluence"] = np.nansum(round_abs_stack <= round_tol, axis=1).astype(np.float32)
    feat_map["round_abs_best"] = _safe_nanmin(round_abs_stack, axis=1).astype(np.float32)

    for w in round_windows:
        touch_stack = np.column_stack([feat_map[c] for c in touch_cols_by_win[w]]).astype(np.float32)
        rej_up_stack = np.column_stack([feat_map[c] for c in rej_up_cols_by_win[w]]).astype(np.float32)
        rej_dn_stack = np.column_stack([feat_map[c] for c in rej_dn_cols_by_win[w]]).astype(np.float32)
        same_stack = np.column_stack([feat_map[c] for c in same_cols_by_win[w]]).astype(np.float32)
        feat_map[f"round_touch_mean_{w}"] = _safe_nanmean(touch_stack, axis=1).astype(np.float32)
        feat_map[f"round_reject_up_mean_{w}"] = _safe_nanmean(rej_up_stack, axis=1).astype(np.float32)
        feat_map[f"round_reject_dn_mean_{w}"] = _safe_nanmean(rej_dn_stack, axis=1).astype(np.float32)
        feat_map[f"round_same_bucket_best_{w}"] = _safe_nanmax(same_stack, axis=1).astype(np.float32)
        feat_map[f"round_pressure_{w}"] = (feat_map[f"round_reject_up_mean_{w}"] - feat_map[f"round_reject_dn_mean_{w}"]).astype(np.float32)

    return feat_map


@torch.no_grad()
def _meta_v6a_probs(
    margin_series: np.ndarray,
    X_valid: np.ndarray,
    feat_names: list[str],
    policy_cfg: dict,
) -> np.ndarray:
    model, ck = _load_meta_v6a(Path(policy_cfg["model_path"]))
    direction = np.where(margin_series >= 0, 1.0, -1.0)

    idx = {name: feat_names.index(name) for name in [
        "bb_pos", "price_pos_288", "rsi_14", "ret_1", "ret_6", "ret_12",
        "ret_24", "ret_48", "vol_12", "vol_48", "vol_z50", "delta_ratio",
    ]}

    m3 = _roll_mean(margin_series, 3)
    m6 = _roll_mean(margin_series, int(policy_cfg["mid_window"]))
    m12 = _roll_mean(margin_series, int(policy_cfg["long_window"]))
    m24 = _roll_mean(margin_series, 24)
    s6 = _roll_std(margin_series, int(policy_cfg["mid_window"]))
    s12 = _roll_std(margin_series, int(policy_cfg["long_window"]))

    strong_gap = np.where(direction > 0, policy_cfg["strong_buy"] - margin_series, policy_cfg["strong_sell"] - np.abs(margin_series))
    feat_map = {
        "margin_abs": np.abs(margin_series),
        "m3_dir": direction * m3,
        "m6_dir": direction * m6,
        "m12_dir": direction * m12,
        "m24_dir": direction * m24,
        "slope_3_12": direction * (m3 - m12),
        "slope_6_24": direction * (m6 - m24),
        "std_6": s6,
        "std_12": s12,
        "gap_to_strong": strong_gap,
        "bb_pos_dir": direction * X_valid[:, idx["bb_pos"]],
        "price_pos_dir": direction * (X_valid[:, idx["price_pos_288"]] - 0.5),
        "rsi_dir": direction * (X_valid[:, idx["rsi_14"]] - 0.5),
        "ret1_dir": direction * X_valid[:, idx["ret_1"]],
        "ret6_dir": direction * X_valid[:, idx["ret_6"]],
        "ret12_dir": direction * X_valid[:, idx["ret_12"]],
        "ret24_dir": direction * X_valid[:, idx["ret_24"]],
        "ret48_dir": direction * X_valid[:, idx["ret_48"]],
        "vol12": X_valid[:, idx["vol_12"]],
        "vol48": X_valid[:, idx["vol_48"]],
        "vol_z50": X_valid[:, idx["vol_z50"]],
        "delta_dir": direction * X_valid[:, idx["delta_ratio"]],
    }
    meta = np.column_stack([feat_map[name] for name in ck["feature_cols"]]).astype(np.float32)
    meta = (meta - np.array(ck["scaler_mean"], dtype=np.float32)) / np.array(ck["scaler_scale"], dtype=np.float32)
    meta[np.isnan(meta)] = 0.0
    meta[np.isinf(meta)] = 0.0
    logits = model(torch.tensor(meta, dtype=torch.float32))
    return torch.sigmoid(logits).numpy()


@torch.no_grad()
def _meta_v6b_probs(
    margin_series: np.ndarray,
    X_valid: np.ndarray,
    feat_names: list[str],
    policy_cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    buy_model, sell_model, ck = _load_meta_v6b(Path(policy_cfg["model_path"]))

    idx = {name: feat_names.index(name) for name in [
        "bb_pos", "price_pos_288", "rsi_14", "ret_1", "ret_6", "ret_12",
        "ret_24", "ret_48", "vol_12", "vol_48", "vol_z50", "delta_ratio",
    ]}

    m3 = _roll_mean(margin_series, 3)
    m6 = _roll_mean(margin_series, int(policy_cfg["mid_window"]))
    m12 = _roll_mean(margin_series, int(policy_cfg["long_window"]))
    m24 = _roll_mean(margin_series, 24)
    s6 = _roll_std(margin_series, int(policy_cfg["mid_window"]))
    s12 = _roll_std(margin_series, int(policy_cfg["long_window"]))

    feat_map = {
        "v3m_score": margin_series,
        "score_abs": np.abs(margin_series),
        "m3": m3,
        "m6": m6,
        "m12": m12,
        "m24": m24,
        "slope_3_12": m3 - m12,
        "slope_6_24": m6 - m24,
        "s6": s6,
        "s12": s12,
        "gap_buy_strong": policy_cfg["strong_buy"] - margin_series,
        "gap_sell_strong": policy_cfg["strong_sell"] - np.abs(margin_series),
        "bb_pos": X_valid[:, idx["bb_pos"]],
        "price_pos_288": X_valid[:, idx["price_pos_288"]],
        "rsi_14": X_valid[:, idx["rsi_14"]],
        "ret_1": X_valid[:, idx["ret_1"]],
        "ret_6": X_valid[:, idx["ret_6"]],
        "ret_12": X_valid[:, idx["ret_12"]],
        "ret_24": X_valid[:, idx["ret_24"]],
        "ret_48": X_valid[:, idx["ret_48"]],
        "vol_12": X_valid[:, idx["vol_12"]],
        "vol_48": X_valid[:, idx["vol_48"]],
        "vol_z50": X_valid[:, idx["vol_z50"]],
        "delta_ratio": X_valid[:, idx["delta_ratio"]],
        "close_pos_score": np.clip(margin_series, 0.0, None),
        "close_neg_score": np.clip(-margin_series, 0.0, None),
    }
    meta = np.column_stack([feat_map[name] for name in ck["feature_cols"]]).astype(np.float32)
    meta[np.isnan(meta)] = 0.0
    meta[np.isinf(meta)] = 0.0

    buy_x = (meta - np.array(ck["buy_scaler_mean"], dtype=np.float32)) / np.array(ck["buy_scaler_scale"], dtype=np.float32)
    sell_x = (meta - np.array(ck["sell_scaler_mean"], dtype=np.float32)) / np.array(ck["sell_scaler_scale"], dtype=np.float32)

    buy_logits = buy_model(torch.tensor(buy_x, dtype=torch.float32))
    sell_logits = sell_model(torch.tensor(sell_x, dtype=torch.float32))
    return torch.sigmoid(buy_logits).numpy(), torch.sigmoid(sell_logits).numpy()


@torch.no_grad()
def _meta_v6d_probs(
    margin_series: np.ndarray,
    X_valid: np.ndarray,
    feat_names: list[str],
    df_valid: pd.DataFrame,
    policy_cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    buy_model, sell_model, ck = _load_meta_v6b(Path(policy_cfg["rescue_model_path"]))

    idx = {name: feat_names.index(name) for name in [
        "bb_pos", "price_pos_288", "rsi_14", "ret_1", "ret_6", "ret_12",
        "ret_24", "ret_48", "vol_12", "vol_48", "vol_z50", "delta_ratio",
    ]}

    m3 = _roll_mean(margin_series, 3)
    m6 = _roll_mean(margin_series, int(policy_cfg["mid_window"]))
    m12 = _roll_mean(margin_series, int(policy_cfg["long_window"]))
    m24 = _roll_mean(margin_series, 24)
    s6 = _roll_std(margin_series, int(policy_cfg["mid_window"]))
    s12 = _roll_std(margin_series, int(policy_cfg["long_window"]))

    feat_map = {
        "v3m_score": margin_series,
        "score_abs": np.abs(margin_series),
        "m3": m3,
        "m6": m6,
        "m12": m12,
        "m24": m24,
        "slope_3_12": m3 - m12,
        "slope_6_24": m6 - m24,
        "s6": s6,
        "s12": s12,
        "gap_buy_strong": policy_cfg["strong_buy"] - margin_series,
        "gap_sell_strong": policy_cfg["strong_sell"] - np.abs(margin_series),
        "bb_pos": X_valid[:, idx["bb_pos"]],
        "price_pos_288": X_valid[:, idx["price_pos_288"]],
        "rsi_14": X_valid[:, idx["rsi_14"]],
        "ret_1": X_valid[:, idx["ret_1"]],
        "ret_6": X_valid[:, idx["ret_6"]],
        "ret_12": X_valid[:, idx["ret_12"]],
        "ret_24": X_valid[:, idx["ret_24"]],
        "ret_48": X_valid[:, idx["ret_48"]],
        "vol_12": X_valid[:, idx["vol_12"]],
        "vol_48": X_valid[:, idx["vol_48"]],
        "vol_z50": X_valid[:, idx["vol_z50"]],
        "delta_ratio": X_valid[:, idx["delta_ratio"]],
        "close_pos_score": np.clip(margin_series, 0.0, None),
        "close_neg_score": np.clip(-margin_series, 0.0, None),
    }
    feat_map.update(_v6d_struct_round_feat_map(df_valid, ck["config"]))
    meta = np.column_stack([feat_map[name] for name in ck["feature_cols"]]).astype(np.float32)
    meta[np.isnan(meta)] = 0.0
    meta[np.isinf(meta)] = 0.0

    buy_x = (meta - np.array(ck["buy_scaler_mean"], dtype=np.float32)) / np.array(ck["buy_scaler_scale"], dtype=np.float32)
    sell_x = (meta - np.array(ck["sell_scaler_mean"], dtype=np.float32)) / np.array(ck["sell_scaler_scale"], dtype=np.float32)

    buy_logits = buy_model(torch.tensor(buy_x, dtype=torch.float32))
    sell_logits = sell_model(torch.tensor(sell_x, dtype=torch.float32))
    return torch.sigmoid(buy_logits).numpy(), torch.sigmoid(sell_logits).numpy()


def run_inference(
    df_raw: pd.DataFrame,
    ensemble: list[tuple],
    threshold: float = DEFAULT_THRESHOLD,
    n_bars: int = 1,
    weights: dict | None = None,
    policy: str = DEFAULT_POLICY,
) -> list[dict]:
    """
    Corre el ensemble sobre df_raw y retorna señales.

    Args:
        df_raw:   DataFrame con columnas timestamp, open, high, low, close, volume[, delta]
        ensemble: Lista de (version, model, checkpoint) de load_ensemble()
        threshold: Umbral de confianza mínima para emitir acción
        n_bars:   Cuántas barras recientes evaluar
        weights:  Dict {version: peso}. Si None usa ENSEMBLE_WEIGHTS.
        policy:   fixed | extremes_v1 | margin_v1 | margin_ms_v1 | meta_v6a_aggr_side_v1 | meta_v6b_bal_side_v1 | meta_v6bd_ctx_v1 | meta_v6bd_ctx_aggr_v1

    Returns:
        Lista de dicts: timestamp, signal, action, confidence, p_sell, p_hold, p_buy, above_thr, close
    """
    if len(df_raw) < N_LOOKBACK:
        raise ValueError(f"Se necesitan ≥ {N_LOOKBACK} barras, se recibieron {len(df_raw)}")

    weights = weights or ENSEMBLE_WEIGHTS
    if policy not in POLICY_CONFIGS:
        raise ValueError(f"Política desconocida: {policy}. Opciones: {list(POLICY_CONFIGS.keys())}")
    policy_cfg = POLICY_CONFIGS[policy]

    X_raw, feat_names = build_features(df_raw)
    bb_idx = feat_names.index("bb_pos")
    price_pos_idx = feat_names.index("price_pos_288")

    # Máscara de filas válidas (sin NaN en ninguna feature)
    valid_mask = ~np.any(np.isnan(X_raw), axis=1)
    valid_idx  = np.where(valid_mask)[0]
    if len(valid_idx) < n_bars:
        raise ValueError(f"Solo {len(valid_idx)} filas válidas, se pidieron {n_bars}")
    target_idx = valid_idx[-n_bars:]
    eval_idx = valid_idx

    # Obtener probs ponderadas del ensemble
    ensemble_probs = None
    total_w = 0.0

    for version, m, ck in ensemble:
        w = weights.get(version, 0.0)
        if w == 0.0:
            continue
        X_norm = apply_scaler(X_raw, feat_names, ck)
        probs = _model_probs(m, X_norm[eval_idx])
        ensemble_probs = probs * w if ensemble_probs is None else ensemble_probs + probs * w
        total_w += w

    if ensemble_probs is None:
        raise RuntimeError("Ningún modelo del ensemble tiene peso > 0.")
    if abs(total_w - 1.0) > 0.01:
        ensemble_probs /= total_w   # normalizar si pesos no suman exactamente 1

    target_pos = np.arange(len(eval_idx) - n_bars, len(eval_idx))
    margin_series = ensemble_probs[:, LABEL_MAP["BUY"]] - ensemble_probs[:, LABEL_MAP["SELL"]]
    mid_series = None
    long_series = None
    meta_accept = None
    weak_buy_mask = None
    weak_sell_mask = None
    strong_buy_mask = None
    strong_sell_mask = None

    if policy == "margin_ms_v1":
        mid_series = _roll_mean(margin_series, int(policy_cfg["mid_window"]))
        long_series = _roll_mean(margin_series, int(policy_cfg["long_window"]))
    elif policy in {"meta_v6a_aggr_side_v1", "meta_v6b_bal_side_v1", "meta_v6bd_ctx_v1", "meta_v6bd_ctx_aggr_v1"}:
        mid_series = _roll_mean(margin_series, int(policy_cfg["mid_window"]))
        long_series = _roll_mean(margin_series, int(policy_cfg["long_window"]))
        strong_buy_mask = margin_series >= policy_cfg["strong_buy"]
        strong_sell_mask = margin_series <= -policy_cfg["strong_sell"]
        weak_buy_mask = (
            (~strong_buy_mask)
            & (margin_series >= policy_cfg["weak_buy"])
            & (mid_series >= policy_cfg["mid_margin"])
            & (long_series >= policy_cfg["long_margin"])
        )
        weak_sell_mask = (
            (~strong_sell_mask)
            & (margin_series <= -policy_cfg["weak_sell"])
            & (mid_series <= -policy_cfg["mid_margin"])
            & (long_series <= -policy_cfg["long_margin"])
        )
        if policy == "meta_v6a_aggr_side_v1":
            meta_accept = _meta_v6a_probs(margin_series, X_raw[eval_idx], feat_names, policy_cfg)
        elif policy == "meta_v6b_bal_side_v1":
            meta_accept = _meta_v6b_probs(margin_series, X_raw[eval_idx], feat_names, policy_cfg)
        else:
            buy_meta, sell_meta = _meta_v6b_probs(margin_series, X_raw[eval_idx], feat_names, policy_cfg)
            _, rescue_sell = _meta_v6d_probs(margin_series, X_raw[eval_idx], feat_names, df_raw.iloc[eval_idx].reset_index(drop=True), policy_cfg)
            meta_accept = (buy_meta, sell_meta, rescue_sell)

    ts_col = pd.to_datetime(df_raw["timestamp"])
    results = []
    for k, pos in enumerate(target_pos):
        idx = eval_idx[pos]
        probs    = ensemble_probs[pos]
        conf     = float(probs.max())
        pred_cls = int(probs.argmax())
        signal   = INV_MAP[pred_cls]
        bb_pos   = float(X_raw[idx, bb_idx])
        price_pos = float(X_raw[idx, price_pos_idx])
        dir_margin = float(probs[LABEL_MAP["BUY"]] - probs[LABEL_MAP["SELL"]])
        decision_score = conf
        mid_mean = None
        long_mean = None
        meta_prob = None
        rescue_prob = None
        if policy == "margin_v1":
            if dir_margin >= policy_cfg["buy_margin"]:
                signal = "BUY"
                action = "BUY"
                applied_threshold = policy_cfg["buy_margin"]
                decision_score = abs(dir_margin)
            elif dir_margin <= -policy_cfg["sell_margin"]:
                signal = "SELL"
                action = "SELL"
                applied_threshold = policy_cfg["sell_margin"]
                decision_score = abs(dir_margin)
            else:
                action = "HOLD"
                applied_threshold = policy_cfg["buy_margin"] if dir_margin >= 0 else policy_cfg["sell_margin"]
                decision_score = abs(dir_margin)
        elif policy == "margin_ms_v1":
            mid_mean = float(mid_series[pos]) if mid_series is not None and not np.isnan(mid_series[pos]) else np.nan
            long_mean = float(long_series[pos]) if long_series is not None and not np.isnan(long_series[pos]) else np.nan
            if (
                not np.isnan(long_mean)
                and dir_margin >= policy_cfg["buy_margin"]
                and mid_mean >= policy_cfg["mid_margin"]
                and long_mean >= policy_cfg["long_margin"]
            ):
                signal = "BUY"
                action = "BUY"
                applied_threshold = policy_cfg["buy_margin"]
            elif (
                not np.isnan(long_mean)
                and dir_margin <= -policy_cfg["sell_margin"]
                and mid_mean <= -policy_cfg["mid_margin"]
                and long_mean <= -policy_cfg["long_margin"]
            ):
                signal = "SELL"
                action = "SELL"
                applied_threshold = policy_cfg["sell_margin"]
            else:
                action = "HOLD"
                applied_threshold = policy_cfg["buy_margin"] if dir_margin >= 0 else policy_cfg["sell_margin"]
            decision_score = abs(dir_margin)
        elif policy == "meta_v6a_aggr_side_v1":
            mid_mean = float(mid_series[pos]) if mid_series is not None and not np.isnan(mid_series[pos]) else np.nan
            long_mean = float(long_series[pos]) if long_series is not None and not np.isnan(long_series[pos]) else np.nan
            meta_prob = float(meta_accept[pos]) if meta_accept is not None else np.nan
            if strong_buy_mask[pos]:
                signal = "BUY"
                action = "BUY"
                applied_threshold = policy_cfg["strong_buy"]
                decision_score = abs(dir_margin)
            elif strong_sell_mask[pos]:
                signal = "SELL"
                action = "SELL"
                applied_threshold = policy_cfg["strong_sell"]
                decision_score = abs(dir_margin)
            elif weak_buy_mask[pos]:
                signal = "BUY"
                action = "BUY" if meta_prob >= policy_cfg["accept_buy_thr"] else "HOLD"
                applied_threshold = policy_cfg["accept_buy_thr"]
                decision_score = meta_prob
            elif weak_sell_mask[pos]:
                signal = "SELL"
                action = "SELL" if meta_prob >= policy_cfg["accept_sell_thr"] else "HOLD"
                applied_threshold = policy_cfg["accept_sell_thr"]
                decision_score = meta_prob
            else:
                signal = "BUY" if dir_margin >= 0 else "SELL"
                action = "HOLD"
                applied_threshold = policy_cfg["weak_buy"] if dir_margin >= 0 else policy_cfg["weak_sell"]
                decision_score = abs(dir_margin)
        elif policy == "meta_v6b_bal_side_v1":
            mid_mean = float(mid_series[pos]) if mid_series is not None and not np.isnan(mid_series[pos]) else np.nan
            long_mean = float(long_series[pos]) if long_series is not None and not np.isnan(long_series[pos]) else np.nan
            buy_meta, sell_meta = meta_accept
            buy_meta_prob = float(buy_meta[pos]) if buy_meta is not None else np.nan
            sell_meta_prob = float(sell_meta[pos]) if sell_meta is not None else np.nan
            meta_prob = buy_meta_prob if dir_margin >= 0 else sell_meta_prob
            if strong_buy_mask[pos]:
                signal = "BUY"
                action = "BUY"
                applied_threshold = policy_cfg["strong_buy"]
                decision_score = abs(dir_margin)
            elif strong_sell_mask[pos]:
                signal = "SELL"
                action = "SELL"
                applied_threshold = policy_cfg["strong_sell"]
                decision_score = abs(dir_margin)
            elif weak_buy_mask[pos]:
                signal = "BUY"
                action = "BUY" if buy_meta_prob >= policy_cfg["accept_buy_thr"] else "HOLD"
                applied_threshold = policy_cfg["accept_buy_thr"]
                decision_score = buy_meta_prob
            elif weak_sell_mask[pos]:
                signal = "SELL"
                action = "SELL" if sell_meta_prob >= policy_cfg["accept_sell_thr"] else "HOLD"
                applied_threshold = policy_cfg["accept_sell_thr"]
                decision_score = sell_meta_prob
            else:
                signal = "BUY" if dir_margin >= 0 else "SELL"
                action = "HOLD"
                applied_threshold = policy_cfg["weak_buy"] if dir_margin >= 0 else policy_cfg["weak_sell"]
                decision_score = abs(dir_margin)
        elif policy in {"meta_v6bd_ctx_v1", "meta_v6bd_ctx_aggr_v1"}:
            mid_mean = float(mid_series[pos]) if mid_series is not None and not np.isnan(mid_series[pos]) else np.nan
            long_mean = float(long_series[pos]) if long_series is not None and not np.isnan(long_series[pos]) else np.nan
            buy_meta, sell_meta, rescue_sell = meta_accept
            buy_meta_prob = float(buy_meta[pos]) if buy_meta is not None else np.nan
            sell_meta_prob = float(sell_meta[pos]) if sell_meta is not None else np.nan
            rescue_sell_prob = float(rescue_sell[pos]) if rescue_sell is not None else np.nan
            rescue_prob = rescue_sell_prob
            meta_prob = buy_meta_prob if dir_margin >= 0 else sell_meta_prob
            if strong_buy_mask[pos]:
                signal = "BUY"
                action = "BUY"
                applied_threshold = policy_cfg["strong_buy"]
                decision_score = abs(dir_margin)
            elif strong_sell_mask[pos]:
                signal = "SELL"
                action = "SELL"
                applied_threshold = policy_cfg["strong_sell"]
                decision_score = abs(dir_margin)
            elif weak_buy_mask[pos]:
                signal = "BUY"
                action = "BUY" if buy_meta_prob >= policy_cfg["accept_buy_thr"] else "HOLD"
                applied_threshold = policy_cfg["accept_buy_thr"]
                decision_score = buy_meta_prob
            elif weak_sell_mask[pos]:
                signal = "SELL"
                sell_ok = sell_meta_prob >= policy_cfg["accept_sell_thr"]
                rescue_ok = (
                    (not sell_ok)
                    and sell_meta_prob >= policy_cfg["rescue_base_floor"]
                    and rescue_sell_prob >= policy_cfg["rescue_sell_thr"]
                    and bb_pos >= policy_cfg["rescue_bb_pos_min"]
                    and price_pos >= policy_cfg["rescue_price_pos_min"]
                )
                action = "SELL" if (sell_ok or rescue_ok) else "HOLD"
                applied_threshold = policy_cfg["accept_sell_thr"] if sell_ok else policy_cfg["rescue_sell_thr"]
                decision_score = sell_meta_prob if sell_ok else rescue_sell_prob
            else:
                signal = "BUY" if dir_margin >= 0 else "SELL"
                action = "HOLD"
                applied_threshold = policy_cfg["weak_buy"] if dir_margin >= 0 else policy_cfg["weak_sell"]
                decision_score = abs(dir_margin)
        elif signal == "BUY":
            applied_threshold = policy_cfg["buy_lo"] if bb_pos > policy_cfg["bb_high_cut"] else policy_cfg["buy_hi"]
            action = signal if conf >= applied_threshold else "HOLD"
        elif signal == "SELL":
            applied_threshold = policy_cfg["sell_lo"] if bb_pos < policy_cfg["bb_low_cut"] else policy_cfg["sell_hi"]
            action = signal if conf >= applied_threshold else "HOLD"
        else:
            applied_threshold = threshold
            action = signal if conf >= applied_threshold else "HOLD"
        if policy == "fixed":
            applied_threshold = threshold
            action = signal if conf >= applied_threshold else "HOLD"
        ts       = ts_col.iloc[idx] if idx < len(ts_col) else "?"

        results.append({
            "timestamp":  str(ts),
            "signal":     signal,
            "action":     action,
            "confidence": round(conf, 4),
            "p_sell":     round(float(probs[0]), 4),
            "p_hold":     round(float(probs[1]), 4),
            "p_buy":      round(float(probs[2]), 4),
            "above_thr":  decision_score >= applied_threshold,
            "applied_threshold": round(float(applied_threshold), 4),
            "dir_margin": round(dir_margin, 4),
            "decision_score": round(float(decision_score), 4),
            "mid_margin": round(float(mid_mean), 4) if mid_mean is not None and not np.isnan(mid_mean) else None,
            "long_margin": round(float(long_mean), 4) if long_mean is not None and not np.isnan(long_mean) else None,
            "meta_accept_prob": round(meta_prob, 4) if meta_prob is not None and not np.isnan(meta_prob) else None,
            "rescue_accept_prob": round(rescue_prob, 4) if rescue_prob is not None and not np.isnan(rescue_prob) else None,
            "policy":     policy,
            "bb_pos":     round(bb_pos, 4),
            "price_pos_288": round(price_pos, 4),
            "close":      float(df_raw["close"].iloc[idx]),
        })

    return results


# ══════════════════════════════════════════════════════════════
# API PÚBLICA DEL MÓDULO
# ══════════════════════════════════════════════════════════════

def get_signal(
    symbol: str = DEFAULT_SYMBOL,
    threshold: float = DEFAULT_THRESHOLD,
    interval: str = DEFAULT_INTERVAL,
    n_bars: int = 1,
    versions: list[str] | None = None,
    csv_path: str | Path | None = None,
    policy: str = DEFAULT_POLICY,
) -> list[dict]:
    """
    Punto de entrada principal.

    Obtiene datos (API o CSV), carga ensemble y retorna señales.

    Args:
        symbol:    Par sin USDT, ej: "SOL", "BTC", "ETH"
        threshold: Confianza mínima para emitir acción (default 0.740)
        interval:  Timeframe de las velas (default "5m")
        n_bars:    Cuántas barras evaluar (default 1 = solo la última)
        versions:  Modelos a usar, ej: ["v3p", "v3i"]. None = ensemble completo.
        csv_path:  Si se especifica, usa CSV local en lugar de la API
        policy:    Política de aceptación. fixed o extremes_v1.

    Returns:
        Lista de dicts con señales (ver run_inference)

    Ejemplo:
        >>> from live_signal import get_signal
        >>> sig = get_signal("SOL")
        >>> print(sig[0]["action"], sig[0]["confidence"])
        HOLD 0.4123
    """
    if csv_path:
        df = load_csv(csv_path, n_last=DEFAULT_N_FETCH)
    else:
        df = fetch_klines(symbol, interval=interval, limit=DEFAULT_N_FETCH)

    ensemble = load_ensemble(versions)
    return run_inference(df, ensemble, threshold=threshold, n_bars=n_bars, policy=policy)


# ══════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════

def _print_table(signals: list[dict], threshold: float, policy: str) -> None:
    score_label = "Score" if policy.startswith("meta_") else ("Margin" if policy in {"margin_v1", "margin_ms_v1"} else "Conf")
    header = f"{'Timestamp':<26} {'Signal':<6} {'Action':<6} {score_label:>6} {'Thr':>6}  {'P_SELL':>7} {'P_HOLD':>7} {'P_BUY':>7}  {'Close':>12}"
    print(f"\n{header}")
    print("─" * 89)
    for s in signals:
        flag = "✓" if s["above_thr"] else "·"
        print(
            f"  {s['timestamp'][:19]:<24} {s['signal']:<6} {s['action']:<6} "
            f"{s.get('decision_score', s['confidence']):>6.4f}{flag} {s['applied_threshold']:>6.4f}  "
            f"{s['p_sell']:>7.4f} {s['p_hold']:>7.4f} {s['p_buy']:>7.4f}  "
            f"{s['close']:>12.4f}"
        )
    if policy == "fixed":
        print(f"\n  Solo 'action' ≠ HOLD cuando confidence ≥ {threshold}")
    elif policy == "margin_v1":
        print("\n  Política margin_v1: action por |P_BUY - P_SELL|, no por confidence max.")
    elif policy == "margin_ms_v1":
        print("\n  Política margin_ms_v1: margen actual + convergencia en ventanas 6 y 12.")
    elif policy == "meta_v6a_aggr_side_v1":
        print("\n  Política meta_v6a_aggr_side_v1: fuertes por margen, débiles por meta-filtro entrenado.")
    elif policy == "meta_v6b_bal_side_v1":
        print("\n  Política meta_v6b_bal_side_v1: fuertes por margen, débiles por acceptores BUY/SELL separados.")
    elif policy == "meta_v6bd_ctx_v1":
        print("\n  Política meta_v6bd_ctx_v1: v6b base + rescate SELL contextual con v6d en precio alto.")
    elif policy == "meta_v6bd_ctx_aggr_v1":
        print("\n  Política meta_v6bd_ctx_aggr_v1: igual rescate contextual, pero con bb_pos más laxo.")
    else:
        print(f"\n  Política {policy}: umbral dinámico por clase/régimen")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Señal de trading en vivo — Ensemble IL+RL")
    parser.add_argument("--symbol",    type=str,   default=DEFAULT_SYMBOL,    help="Símbolo base (sin USDT)")
    parser.add_argument("--bars",      type=int,   default=1,                 help="Barras recientes a evaluar")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Umbral de confianza")
    parser.add_argument("--interval",  type=str,   default=DEFAULT_INTERVAL,  help="Timeframe: 5m, 15m, 1h...")
    parser.add_argument("--model",     type=str,   default=None,              help="Un solo modelo, ej: v3p")
    parser.add_argument("--policy",    type=str,   default=DEFAULT_POLICY,    help=f"Política: {', '.join(POLICY_CONFIGS.keys())}")
    parser.add_argument("--csv",       type=str,   default=None,              help="Ruta a CSV local (OHLCV)")
    parser.add_argument("--json",      action="store_true",                   help="Output en JSON")
    args = parser.parse_args()

    versions = [args.model] if args.model else None

    print(f"\n{'═'*55}")
    src = f"CSV: {args.csv}" if args.csv else f"Binance API — {args.symbol}/USDT {args.interval}"
    print(f"  Ensemble IL+RL  |  {src}")
    print(f"  Threshold: {args.threshold}  |  Policy: {args.policy}  |  Modelos: {versions or list(ENSEMBLE_WEIGHTS.keys())}")
    print(f"{'═'*55}")

    try:
        signals = get_signal(
            symbol=args.symbol,
            threshold=args.threshold,
            interval=args.interval,
            n_bars=args.bars,
            versions=versions,
            csv_path=args.csv,
            policy=args.policy,
        )
    except requests.exceptions.RequestException as e:
        print(f"\n  ERROR al conectar con Binance: {e}", file=sys.stderr)
        print("  → Verifica tu conexión o usa --csv para datos locales.", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(signals, indent=2, default=str))
    else:
        _print_table(signals, args.threshold, args.policy)
