from pathlib import Path
import math
import numpy as np, pandas as pd, torch, torch.nn as nn, json, threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import logging, sys, time

DEVICE       = 'cpu'
SEQ_LEN      = 72
VOL_LOOKBACK = 288
TIMEOUT_BARS = 12
W_V3P, W_V3I, W_V3L = 0.70, 0.24, 0.06
DEFAULT_BUY_THR  = 0.825
DEFAULT_SELL_THR = 0.750

ARCHIVE   = Path(__file__).parent.parent / 'assets' / 'SOLUSDT' / 'checkpoints' / 'archive'
DATA_PATH = Path(__file__).parent.parent / 'assets' / 'SOLUSDT' / 'data' / 'SOLUSDT_5min_full.csv'
CKPT_PATH = ARCHIVE / 'v8f4_mfe70_ep1check' / 'model_final.pt'
V3P_PATH  = ARCHIVE / 'v3p' / 'model_final.pt'
V3I_PATH  = ARCHIVE / 'v3i' / 'model_final.pt'
V3L_PATH  = ARCHIVE / 'v3l' / 'model_final.pt'
PLOTLY_JS = Path('/home/dell/space/.venv/lib/python3.12/site-packages/plotly/package_data/plotly.min.js')

PERIODS = {
    'train':  (None, '2025-05-01'),
    'val':    ('2025-05-01', '2025-10-01'),
    'test':   ('2025-10-01', '2026-02-28'),
    'recent': ('2026-02-28', None),
    'all':    (None, None),
}

_cache = {
    'df': None,
    'buy_scores': None,
    'sell_scores': None,
    'timestamps': None,
}

_cache_lock = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(message)s',
)


class PolicyMLP_2L(nn.Module):
    def __init__(self, n_in, h1, h2, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),   nn.ReLU(), nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))


class PolicyMLP_3L(nn.Module):
    def __init__(self, n_in, h1, h2, h3, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),   nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(h2, h3),   nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))


class F4BilateralMoE(nn.Module):
    def __init__(self, n_feat, regime_dim, seq_len,
                 gru_h, gate_h1, head_h, n_reg_exp, dropout, gate_temp):
        super().__init__()
        assert seq_len % 6 == 0
        self.seq_len   = seq_len
        self.n_micro   = 12
        self.n_meso    = seq_len // 3
        self.n_macro   = seq_len // 6
        self.gate_temp = gate_temp

        self.gru_micro  = nn.GRU(n_feat, gru_h, batch_first=True)
        self.gru_meso   = nn.GRU(n_feat, gru_h, batch_first=True)
        self.gru_macro  = nn.GRU(n_feat, gru_h, batch_first=True)
        self.attn_micro = nn.Linear(gru_h, 1)
        self.attn_meso  = nn.Linear(gru_h, 1)
        self.attn_macro = nn.Linear(gru_h, 1)

        fused_dim = gru_h * 3
        self.gate = nn.Sequential(
            nn.Linear(regime_dim, gate_h1), nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(gate_h1, n_reg_exp),
        )
        enc_dim = fused_dim + n_reg_exp
        self.buy_dec = nn.Sequential(
            nn.Linear(enc_dim, head_h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_h, 1),
        )
        self.sell_dec = nn.Sequential(
            nn.Linear(enc_dim, head_h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_h, 1),
        )
        self.vol_head = nn.Linear(enc_dim, 1)

    @staticmethod
    def _attn_pool(out, layer):
        w = torch.softmax(layer(out).squeeze(-1), dim=1)
        return (out * w.unsqueeze(-1)).sum(1)

    def forward(self, x, regime_x):
        B, T, F = x.shape
        o_mic, _ = self.gru_micro(x[:, -self.n_micro:, :])
        h_mic    = self._attn_pool(o_mic, self.attn_micro)
        x_mes    = x.reshape(B, self.n_meso, 3, F).mean(2)
        o_mes, _ = self.gru_meso(x_mes)
        h_mes    = self._attn_pool(o_mes, self.attn_meso)
        x_mac    = x.reshape(B, self.n_macro, 6, F).mean(2)
        o_mac, _ = self.gru_macro(x_mac)
        h_mac    = self._attn_pool(o_mac, self.attn_macro)

        fused       = torch.cat([h_mic, h_mes, h_mac], dim=1)
        gate_probs  = torch.softmax(self.gate(regime_x) / max(self.gate_temp, 1e-4), dim=1)
        enc         = torch.cat([fused, gate_probs], dim=1)
        return torch.sigmoid(self.buy_dec(enc).squeeze(-1)), \
               torch.sigmoid(self.sell_dec(enc).squeeze(-1))


def _load_v3(path, ck):
    cfg = ck["config"]
    if "h3" in cfg:
        m = PolicyMLP_3L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["h3"], cfg["dropout"])
    else:
        m = PolicyMLP_2L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["dropout"])
    m.load_state_dict(ck["state_dict"]); m.eval(); return m, ck


def build_base_features_20(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)
    log_c  = np.log(df["close"].values)
    s_c    = pd.Series(df["close"].values)
    s_h    = pd.Series(df["high"].values)
    s_l    = pd.Series(df["low"].values)
    s_vol  = pd.Series(df["volume"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    ts_dt  = pd.to_datetime(df["timestamp"])

    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"]  = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"]  = ret_1s.rolling(48, min_periods=48).std()
    dp   = s_c.diff()
    gain = dp.where(dp > 0, 0.0);  loss = (-dp).where(dp < 0, 0.0)
    avg_g = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_l = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))) / 100.0
    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))
    mu_v  = s_vol.rolling(50, min_periods=50).mean()
    sd_v  = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu_v) / sd_v.replace(0, np.nan)
    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(len(df)))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)
    rm  = s_h.rolling(288, min_periods=288).max()
    rmi = s_l.rolling(288, min_periods=288).min()
    feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)
    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow  = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"]  = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"]  = pd.Series(np.cos(2 * np.pi * dow / 7))
    feat["hl_range"] = (s_h - s_l) / s_c.replace(0, np.nan)
    feat["ret_96"]   = pd.Series(np.concatenate([[np.nan]*96,  log_c[96:]  - log_c[:-96]]))
    feat["ret_144"]  = pd.Series(np.concatenate([[np.nan]*144, log_c[144:] - log_c[:-144]]))
    return pd.DataFrame(feat)


def build_v3_features(df: pd.DataFrame, feat20_df: pd.DataFrame,
                      m_p, ck_p, m_i, ck_i, m_l, ck_l) -> np.ndarray:
    """Compute v3m_score = weighted(P_BUY) - weighted(P_SELL)."""
    def v3_transform(feat_df, ck):
        cols = ck["feature_cols"]
        x = feat_df[cols].values.astype(np.float64)
        x[np.isinf(x)] = np.nan
        med = np.array(ck["medians"]);  lo = np.array(ck["clip_lo"]); hi = np.array(ck["clip_hi"])
        mn  = np.array(ck["scaler_mean"]); sc = np.array(ck["scaler_scale"])
        nans = np.where(np.isnan(x)); x[nans] = np.take(med, nans[1])
        np.clip(x, lo, hi, out=x)
        return ((x - mn) / sc).astype(np.float32)

    @torch.no_grad()
    def probs(model_, x):
        out = []
        for i in range(0, len(x), 512):
            xb = torch.tensor(x[i:i+512])
            out.append(torch.softmax(model_(xb), dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32)

    feat20_df = feat20_df.copy()
    feat20_df["timestamp"] = df["timestamp"].values
    feat20_df["close"]     = df["close"].values

    x_p = v3_transform(feat20_df, ck_p)
    x_i = v3_transform(feat20_df, ck_i)
    x_l = v3_transform(feat20_df, ck_l)

    pp = probs(m_p, x_p)
    pi = probs(m_i, x_i)
    pl = probs(m_l, x_l)

    v3m = (W_V3P * pp[:, 2] + W_V3I * pi[:, 2] + W_V3L * pl[:, 2]) - \
          (W_V3P * pp[:, 0] + W_V3I * pi[:, 0] + W_V3L * pl[:, 0])
    return v3m


def build_sigma_h(df: pd.DataFrame) -> np.ndarray:
    """tb_sigma_h = rolling_std(ret_1, 288) * sqrt(TIMEOUT_BARS), clipped."""
    log_c = np.log(df["close"].values)
    ret_1 = np.diff(log_c, prepend=np.nan)
    sigma_step = pd.Series(ret_1).rolling(VOL_LOOKBACK, min_periods=VOL_LOOKBACK).std().to_numpy()
    sigma_h    = sigma_step * math.sqrt(TIMEOUT_BARS)
    return np.clip(sigma_h, 0.001, 0.007).astype(np.float32)


def build_regime(df: pd.DataFrame, feat20_df: pd.DataFrame) -> np.ndarray:
    s_c     = pd.Series(df["close"].values)
    log_c   = np.log(df["close"].values)
    ret_1   = np.diff(log_c, prepend=np.nan)
    sigma24 = pd.Series(ret_1).rolling(288, min_periods=288).std() * math.sqrt(288)
    sma20   = s_c.rolling(20, min_periods=20).mean()
    std20   = s_c.rolling(20, min_periods=20).std()
    bb_width = 4. * std20 / sma20.replace(0, np.nan)
    ret_288  = feat20_df["ret_288"].values
    trend    = pd.Series(np.abs(ret_288)) / sigma24.replace(0, np.nan)
    vol_12   = feat20_df["vol_12"].values
    vol_48   = feat20_df["vol_48"].values
    vol_exp  = pd.Series(vol_12) / pd.Series(vol_48).replace(0, np.nan)
    regime   = pd.DataFrame({
        "sigma_24h":           sigma24,
        "trend_strength_24h":  trend,
        "hour_sin_gate":       feat20_df["hour_sin"].values,
        "hour_cos_gate":       feat20_df["hour_cos"].values,
        "bb_width":            bb_width,
        "vol_expansion_ratio": vol_exp,
        "volume_regime":       feat20_df["vol_z50"].values,
        "bb_pos_gate":         feat20_df["bb_pos"].values,
        "price_pos_288_gate":  feat20_df["price_pos_288"].values,
    }).replace([np.inf, -np.inf], np.nan)
    regime = regime.fillna(regime.median(numeric_only=True)).fillna(0.0)
    return regime.to_numpy(np.float32)


def _load_dataframe():
    df = pd.read_csv(DATA_PATH)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')

    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'delta' in df.columns:
        df['delta'] = pd.to_numeric(df['delta'], errors='coerce').fillna(0.0)
    elif 'taker_buy_volume' in df.columns and 'taker_sell_volume' in df.columns:
        buy = pd.to_numeric(df['taker_buy_volume'], errors='coerce').fillna(0.0)
        sell = pd.to_numeric(df['taker_sell_volume'], errors='coerce').fillna(0.0)
        df['delta'] = buy - sell
    else:
        df['delta'] = 0.0

    df = df.dropna(subset=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume', 'delta']].copy()


def _feature_frame_for_scaler(df, v3_models):
    m_p, ck_p, m_i, ck_i, m_l, ck_l = v3_models
    feat20_df = build_base_features_20(df)
    v3m = build_v3_features(df, feat20_df, m_p, ck_p, m_i, ck_i, m_l, ck_l)
    sigma_h = build_sigma_h(df)
    f20 = feat20_df.copy()
    f20['v3m_score'] = v3m
    f20['v3m_abs'] = np.abs(v3m)
    f20['tb_sigma_h'] = sigma_h
    return f20


def _compute_scaler_from_data(v3_models, feature_cols=None):
    df = _load_dataframe()
    feature_frame = _feature_frame_for_scaler(df, v3_models)
    if not feature_cols:
        feature_cols = list(feature_frame.columns)
    X_all = feature_frame[feature_cols].values.astype(np.float32)
    X_all[np.isinf(X_all)] = np.nan
    with np.errstate(invalid='ignore'):
        col_medians = np.nanmedian(X_all, axis=0)
    col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
    nan_mask = np.isnan(X_all)
    for j in range(X_all.shape[1]):
        X_all[nan_mask[:, j], j] = col_medians[j]
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
    scaler_mean = X_all.mean(axis=0).astype(np.float32)
    scaler_scale = X_all.std(axis=0).astype(np.float32)
    scaler_scale[~np.isfinite(scaler_scale) | (scaler_scale == 0)] = 1.0
    return scaler_mean, scaler_scale, list(feature_cols)


def load_models():
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    arch = ckpt['arch']
    f4model = F4BilateralMoE(
        n_feat=arch['n_feat'], regime_dim=arch['regime_dim'], seq_len=arch['seq_len'],
        gru_h=arch['gru_h'], gate_h1=32, head_h=arch['head_h'],
        n_reg_exp=arch['n_reg_exp'], dropout=0.10, gate_temp=0.75,
    )
    state_dict = ckpt['model_state'] if 'model_state' in ckpt else ckpt['state_dict']
    f4model.load_state_dict(state_dict)
    f4model.eval()

    ck_p = torch.load(V3P_PATH, map_location=DEVICE, weights_only=False)
    ck_i = torch.load(V3I_PATH, map_location=DEVICE, weights_only=False)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE, weights_only=False)
    m_p, _ = _load_v3(V3P_PATH, ck_p)
    m_i, _ = _load_v3(V3I_PATH, ck_i)
    m_l, _ = _load_v3(V3L_PATH, ck_l)
    v3_models = (m_p, ck_p, m_i, ck_i, m_l, ck_l)

    feature_cols = ckpt.get('feature_cols')
    scaler_mean = ckpt.get('scaler_mean')
    scaler_scale = ckpt.get('scaler_scale')

    if feature_cols is not None:
        feature_cols = list(feature_cols)
    if scaler_mean is not None:
        scaler_mean = np.asarray(scaler_mean, dtype=np.float32)
    if scaler_scale is not None:
        scaler_scale = np.asarray(scaler_scale, dtype=np.float32)

    if not feature_cols or scaler_mean is None or scaler_scale is None:
        scaler_mean, scaler_scale, feature_cols = _compute_scaler_from_data(v3_models, feature_cols)
    else:
        scaler_scale[~np.isfinite(scaler_scale) | (scaler_scale == 0)] = 1.0

    return f4model, v3_models, scaler_mean, scaler_scale, feature_cols


def run_historical_inference(df, f4model, v3_models, scaler_mean, scaler_scale, feature_cols):
    m_p, ck_p, m_i, ck_i, m_l, ck_l = v3_models
    feat20_df = build_base_features_20(df)
    v3m       = build_v3_features(df, feat20_df, m_p, ck_p, m_i, ck_i, m_l, ck_l)
    sigma_h   = build_sigma_h(df)
    regime_np = build_regime(df, feat20_df)

    f20 = feat20_df.copy()
    f20['v3m_score'] = v3m
    f20['v3m_abs']   = np.abs(v3m)
    f20['tb_sigma_h'] = sigma_h
    X_all = f20[feature_cols].values.astype(np.float32)
    X_all[np.isinf(X_all)] = np.nan
    nan_mask = np.isnan(X_all)
    col_medians = np.nanmedian(X_all, axis=0)
    for j in range(X_all.shape[1]):
        X_all[nan_mask[:, j], j] = col_medians[j]
    X_all = (X_all - scaler_mean) / scaler_scale

    regime_np_clean = np.nan_to_num(regime_np, nan=0.0)

    buy_scores  = np.zeros(len(df), dtype=np.float32)
    sell_scores = np.zeros(len(df), dtype=np.float32)

    with torch.no_grad():
        for i in range(SEQ_LEN - 1, len(df)):
            x_seq = torch.tensor(X_all[i - SEQ_LEN + 1:i + 1]).unsqueeze(0)
            r_row = torch.tensor(regime_np_clean[i]).unsqueeze(0)
            b, s  = f4model(x_seq, r_row)
            buy_scores[i]  = b.item()
            sell_scores[i] = s.item()

    return buy_scores, sell_scores


def compute_equity(timestamps, close, buy_scores, sell_scores, buy_thr, sell_thr):
    n = len(close)
    actions = []
    for i in range(n):
        if buy_scores[i] >= buy_thr:
            actions.append('BUY')
        elif sell_scores[i] >= sell_thr:
            actions.append('SELL')
        else:
            actions.append('HOLD')

    equity = [0.0]
    trades = []
    cum_pnl = 0.0
    for i in range(n - 1):
        if actions[i] == 'BUY':
            ret = float(close[i + 1]) - float(close[i])
            cum_pnl += ret
            trades.append(ret)
        elif actions[i] == 'SELL':
            ret = float(close[i]) - float(close[i + 1])
            cum_pnl += ret
            trades.append(ret)
        equity.append(cum_pnl)

    wins   = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    n_buy  = sum(1 for a in actions if a == 'BUY')
    n_sell = sum(1 for a in actions if a == 'SELL')
    stats  = {
        'n_trades':  len(trades),
        'n_buy':     n_buy,
        'n_sell':    n_sell,
        'win_rate':  len(wins) / max(len(trades), 1),
        'pnl':       round(cum_pnl, 4),
        'avg_win':   round(sum(wins) / max(len(wins), 1), 4),
        'avg_loss':  round(sum(losses) / max(len(losses), 1), 4),
    }
    return actions, equity, stats


def _period_mask(df, period):
    start, end = PERIODS.get(period, PERIODS['test'])
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= df['timestamp'] >= pd.Timestamp(start, tz='UTC')
    if end is not None:
        mask &= df['timestamp'] < pd.Timestamp(end, tz='UTC')
    return mask.to_numpy(dtype=bool)


def _parse_threshold(value, default):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return min(0.99, max(0.50, parsed))


def _empty_stats():
    return {
        'n_trades': 0,
        'n_buy': 0,
        'n_sell': 0,
        'win_rate': 0.0,
        'pnl': 0.0,
        'avg_win': 0.0,
        'avg_loss': 0.0,
    }


def _build_payload(period, buy_thr, sell_thr):
    with _cache_lock:
        df = _cache['df']
        buy_scores = _cache['buy_scores']
        sell_scores = _cache['sell_scores']
        timestamps = _cache['timestamps']

    if df is None or buy_scores is None or sell_scores is None or timestamps is None:
        raise RuntimeError('Cache no inicializada')

    mask = _period_mask(df, period)
    sub_df = df.loc[mask].reset_index(drop=True)
    sub_buy = np.asarray(buy_scores)[mask]
    sub_sell = np.asarray(sell_scores)[mask]
    sub_timestamps = np.asarray(timestamps)[mask]

    if len(sub_df) == 0:
        return {
            'timestamps': [],
            'open': [],
            'high': [],
            'low': [],
            'close': [],
            'volume': [],
            'buy_score': [],
            'sell_score': [],
            'action': [],
            'equity': [],
            'stats': _empty_stats(),
        }

    actions, equity, stats = compute_equity(
        sub_timestamps,
        sub_df['close'].to_numpy(np.float32),
        sub_buy,
        sub_sell,
        buy_thr,
        sell_thr,
    )

    return {
        'timestamps': sub_timestamps.tolist(),
        'open': sub_df['open'].astype(float).tolist(),
        'high': sub_df['high'].astype(float).tolist(),
        'low': sub_df['low'].astype(float).tolist(),
        'close': sub_df['close'].astype(float).tolist(),
        'volume': sub_df['volume'].astype(float).tolist(),
        'buy_score': sub_buy.astype(float).tolist(),
        'sell_score': sub_sell.astype(float).tolist(),
        'action': actions,
        'equity': [float(x) for x in equity],
        'stats': stats,
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quantum Dashboard — SOLUSDT Backtest</title>
<script src="/static/plotly.min.js"></script>
<style>
  :root {
    --bg: #0e1117;
    --panel: #1a1d27;
    --text: #cccccc;
    --muted: #8f96a3;
    --border: #2a3140;
    --buy: #00e676;
    --sell: #ff1744;
    --price: #4fc3f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
  }
  .shell {
    min-height: 100vh;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
  }
  .header {
    padding: 18px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }
  .header h1 {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 700;
    color: #f5f7fb;
  }
  .header .status {
    color: var(--muted);
    font-size: 0.92rem;
  }
  .controls {
    padding: 16px 20px;
    display: flex;
    gap: 18px;
    align-items: flex-end;
    flex-wrap: wrap;
  }
  .periods {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .period-btn, .refresh-btn {
    border: 1px solid var(--border);
    background: #141823;
    color: var(--text);
    border-radius: 10px;
    padding: 10px 14px;
    cursor: pointer;
    font-size: 0.95rem;
  }
  .period-btn.active {
    background: rgba(79, 195, 247, 0.18);
    color: #e7f7ff;
    border-color: var(--price);
  }
  .refresh-btn {
    background: linear-gradient(135deg, rgba(79,195,247,0.22), rgba(79,195,247,0.08));
    border-color: rgba(79, 195, 247, 0.7);
    min-width: 128px;
  }
  .control-group {
    min-width: 220px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .control-group label {
    color: var(--muted);
    font-size: 0.9rem;
  }
  .slider-row {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  input[type="range"] {
    width: 100%;
    accent-color: var(--price);
  }
  .slider-value {
    min-width: 56px;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  .stats {
    padding: 12px 20px 16px;
    display: grid;
    gap: 12px;
    grid-template-columns: repeat(5, minmax(120px, 1fr));
  }
  .stat-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-radius: 12px;
    padding: 12px 14px;
  }
  .stat-label {
    color: var(--muted);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .stat-value {
    margin-top: 6px;
    font-size: 1.1rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  #chart-panel {
    padding: 10px;
  }
  #chart {
    width: 100%;
    height: calc(100vh - 260px);
    min-height: 620px;
  }
  @media (max-width: 900px) {
    .stats {
      grid-template-columns: repeat(2, minmax(120px, 1fr));
    }
    #chart {
      height: 72vh;
      min-height: 520px;
    }
  }
  @media (max-width: 560px) {
    .shell {
      padding: 10px;
    }
    .header, .controls, .stats {
      padding-left: 14px;
      padding-right: 14px;
    }
    .stats {
      grid-template-columns: 1fr;
    }
    .control-group {
      width: 100%;
      min-width: 0;
    }
    .refresh-btn {
      width: 100%;
    }
  }
</style>
</head>
<body>
  <div class="shell">
    <div class="panel">
      <div class="header">
        <h1>Quantum Dashboard — SOLUSDT Backtest</h1>
        <div class="status" id="status">Periodo seleccionado: Test</div>
      </div>
      <div class="controls">
        <div class="periods">
          <button class="period-btn" data-period="train">Train</button>
          <button class="period-btn" data-period="val">Val</button>
          <button class="period-btn active" data-period="test">Test</button>
          <button class="period-btn" data-period="recent">Recent</button>
          <button class="period-btn" data-period="all">All</button>
        </div>
        <div class="control-group">
          <label for="buy-thr">BUY threshold</label>
          <div class="slider-row">
            <input id="buy-thr" type="range" min="0.50" max="0.99" step="0.025" value="0.825">
            <span class="slider-value" id="buy-thr-value">0.825</span>
          </div>
        </div>
        <div class="control-group">
          <label for="sell-thr">SELL threshold</label>
          <div class="slider-row">
            <input id="sell-thr" type="range" min="0.50" max="0.99" step="0.025" value="0.750">
            <span class="slider-value" id="sell-thr-value">0.750</span>
          </div>
        </div>
        <button class="refresh-btn" id="refresh-btn">Actualizar</button>
      </div>
      <div class="stats">
        <div class="stat-card">
          <div class="stat-label">n_trades</div>
          <div class="stat-value" id="stat-n-trades">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">WR</div>
          <div class="stat-value" id="stat-wr">0.0%</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">PnL</div>
          <div class="stat-value" id="stat-pnl">0.0000</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">avg_win</div>
          <div class="stat-value" id="stat-avg-win">0.0000</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">avg_loss</div>
          <div class="stat-value" id="stat-avg-loss">0.0000</div>
        </div>
      </div>
    </div>
    <div class="panel" id="chart-panel">
      <div id="chart"></div>
    </div>
  </div>
<script>
  const COLORS = {
    buy: '#00e676',
    sell: '#ff1744',
    price: '#4fc3f7',
    bg: '#0e1117',
    panel: '#1a1d27',
    text: '#cccccc',
    grid: '#2a3140'
  };

  let currentPeriod = 'test';

  function formatFixed(value, digits) {
    const n = Number(value);
    return Number.isFinite(n) ? n.toFixed(digits) : '0.0000';
  }

  function updateThresholdLabels() {
    document.getElementById('buy-thr-value').textContent = Number(document.getElementById('buy-thr').value).toFixed(3);
    document.getElementById('sell-thr-value').textContent = Number(document.getElementById('sell-thr').value).toFixed(3);
  }

  function setStatus(text) {
    document.getElementById('status').textContent = text;
  }

  function setPeriod(period) {
    currentPeriod = period;
    document.querySelectorAll('.period-btn').forEach((button) => {
      button.classList.toggle('active', button.dataset.period === period);
    });
    const label = period.charAt(0).toUpperCase() + period.slice(1);
    setStatus(`Periodo seleccionado: ${label}. Pulsa Actualizar.`);
  }

  function updateStats(stats) {
    document.getElementById('stat-n-trades').textContent = String(stats.n_trades ?? 0);
    document.getElementById('stat-wr').textContent = `${((stats.win_rate ?? 0) * 100).toFixed(1)}%`;
    document.getElementById('stat-pnl').textContent = formatFixed(stats.pnl ?? 0, 4);
    document.getElementById('stat-avg-win').textContent = formatFixed(stats.avg_win ?? 0, 4);
    document.getElementById('stat-avg-loss').textContent = formatFixed(stats.avg_loss ?? 0, 4);

    document.getElementById('stat-pnl').style.color = (stats.pnl ?? 0) >= 0 ? COLORS.buy : COLORS.sell;
    document.getElementById('stat-wr').style.color = (stats.win_rate ?? 0) >= 0.5 ? COLORS.buy : COLORS.sell;
    document.getElementById('stat-avg-win').style.color = COLORS.buy;
    document.getElementById('stat-avg-loss').style.color = COLORS.sell;
  }

  function renderChart(payload, buyThr, sellThr) {
    const ts = payload.timestamps || [];
    const open = payload.open || [];
    const high = payload.high || [];
    const low = payload.low || [];
    const close = payload.close || [];
    const volume = payload.volume || [];
    const buyScore = payload.buy_score || [];
    const sellScore = payload.sell_score || [];
    const actions = payload.action || [];

    const buyX = [];
    const buyY = [];
    const buyText = [];
    const sellX = [];
    const sellY = [];
    const sellText = [];

    for (let i = 0; i < ts.length; i += 1) {
      if (actions[i] === 'BUY') {
        buyX.push(ts[i]);
        buyY.push(low[i] * 0.9975);
        buyText.push(`BUY<br>${Number(buyScore[i] || 0).toFixed(3)}`);
      } else if (actions[i] === 'SELL') {
        sellX.push(ts[i]);
        sellY.push(high[i] * 1.0025);
        sellText.push(`SELL<br>${Number(sellScore[i] || 0).toFixed(3)}`);
      }
    }

    const volumeColors = close.map((c, idx) => (c >= open[idx] ? 'rgba(0,230,118,0.20)' : 'rgba(255,23,68,0.20)'));
    const equityColor = (payload.stats && payload.stats.pnl >= 0) ? COLORS.buy : COLORS.sell;
    const buyThrLine = new Array(ts.length).fill(buyThr);
    const sellThrLine = new Array(ts.length).fill(sellThr);

    const traces = [
      {
        type: 'bar',
        x: ts,
        y: volume,
        name: 'Volume',
        marker: { color: volumeColors },
        opacity: 0.35,
        yaxis: 'y4',
        xaxis: 'x',
        hovertemplate: 'Volume: %{y}<extra></extra>'
      },
      {
        type: 'candlestick',
        x: ts,
        open: open,
        high: high,
        low: low,
        close: close,
        name: 'SOLUSDT',
        increasing: { line: { color: COLORS.buy }, fillcolor: COLORS.buy },
        decreasing: { line: { color: COLORS.sell }, fillcolor: COLORS.sell },
        xaxis: 'x',
        yaxis: 'y'
      },
      {
        type: 'scatter',
        mode: 'markers',
        x: buyX,
        y: buyY,
        name: 'BUY',
        marker: {
          symbol: 'triangle-up',
          size: 11,
          color: COLORS.buy,
          line: { color: '#062b12', width: 1 }
        },
        text: buyText,
        hovertemplate: '%{text}<extra></extra>',
        xaxis: 'x',
        yaxis: 'y'
      },
      {
        type: 'scatter',
        mode: 'markers',
        x: sellX,
        y: sellY,
        name: 'SELL',
        marker: {
          symbol: 'triangle-down',
          size: 11,
          color: COLORS.sell,
          line: { color: '#3b0a14', width: 1 }
        },
        text: sellText,
        hovertemplate: '%{text}<extra></extra>',
        xaxis: 'x',
        yaxis: 'y'
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: ts,
        y: payload.equity || [],
        name: 'Equity',
        line: { color: equityColor, width: 2 },
        xaxis: 'x2',
        yaxis: 'y2',
        hovertemplate: 'Equity: %{y:.4f}<extra></extra>'
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: ts,
        y: buyScore,
        name: 'Buy score',
        line: { color: COLORS.buy, width: 2 },
        xaxis: 'x3',
        yaxis: 'y3',
        hovertemplate: 'Buy: %{y:.4f}<extra></extra>'
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: ts,
        y: sellScore,
        name: 'Sell score',
        line: { color: COLORS.sell, width: 2 },
        xaxis: 'x3',
        yaxis: 'y3',
        hovertemplate: 'Sell: %{y:.4f}<extra></extra>'
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: ts,
        y: buyThrLine,
        name: 'BUY thr',
        line: { color: COLORS.buy, width: 1, dash: 'dot' },
        xaxis: 'x3',
        yaxis: 'y3',
        hoverinfo: 'skip'
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: ts,
        y: sellThrLine,
        name: 'SELL thr',
        line: { color: COLORS.sell, width: 1, dash: 'dot' },
        xaxis: 'x3',
        yaxis: 'y3',
        hoverinfo: 'skip'
      }
    ];

    const layout = {
      paper_bgcolor: COLORS.panel,
      plot_bgcolor: COLORS.panel,
      font: { color: COLORS.text },
      hovermode: 'x unified',
      margin: { t: 24, r: 70, b: 40, l: 60 },
      legend: {
        orientation: 'h',
        x: 0,
        y: 1.07,
        bgcolor: 'rgba(0,0,0,0)'
      },
      xaxis: {
        domain: [0, 1],
        anchor: 'y',
        showgrid: true,
        gridcolor: COLORS.grid,
        zeroline: false,
        rangeslider: { visible: false },
        showticklabels: false
      },
      yaxis: {
        domain: [0.45, 1.0],
        title: 'Precio',
        showgrid: true,
        gridcolor: COLORS.grid,
        zeroline: false
      },
      yaxis4: {
        overlaying: 'y',
        side: 'right',
        title: 'Volume',
        showgrid: false,
        zeroline: false,
        rangemode: 'tozero'
      },
      xaxis2: {
        domain: [0, 1],
        anchor: 'y2',
        showgrid: true,
        gridcolor: COLORS.grid,
        zeroline: false,
        matches: 'x',
        showticklabels: false
      },
      yaxis2: {
        domain: [0.30, 0.45],
        title: 'Equity',
        showgrid: true,
        gridcolor: COLORS.grid,
        zeroline: true,
        zerolinecolor: COLORS.grid
      },
      xaxis3: {
        domain: [0, 1],
        anchor: 'y3',
        showgrid: true,
        gridcolor: COLORS.grid,
        zeroline: false,
        matches: 'x'
      },
      yaxis3: {
        domain: [0.0, 0.30],
        title: 'Scores',
        range: [0, 1],
        showgrid: true,
        gridcolor: COLORS.grid,
        zeroline: false
      }
    };

    Plotly.react('chart', traces, layout, {
      responsive: true,
      displaylogo: false
    });
  }

  async function loadData() {
    const buyThr = Number(document.getElementById('buy-thr').value);
    const sellThr = Number(document.getElementById('sell-thr').value);
    setStatus(`Cargando ${currentPeriod}...`);

    try {
      const response = await fetch(`/api/data?period=${encodeURIComponent(currentPeriod)}&buy_thr=${encodeURIComponent(buyThr)}&sell_thr=${encodeURIComponent(sellThr)}`);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const payload = await response.json();
      updateStats(payload.stats || {});
      renderChart(payload, buyThr, sellThr);
      setStatus(`Periodo: ${currentPeriod} | barras: ${payload.timestamps.length} | BUY ${buyThr.toFixed(3)} | SELL ${sellThr.toFixed(3)}`);
    } catch (error) {
      setStatus(`Error cargando datos: ${error.message}`);
    }
  }

  document.querySelectorAll('.period-btn').forEach((button) => {
    button.addEventListener('click', () => setPeriod(button.dataset.period));
  });
  document.getElementById('buy-thr').addEventListener('input', updateThresholdLabels);
  document.getElementById('sell-thr').addEventListener('input', updateThresholdLabels);
  document.getElementById('refresh-btn').addEventListener('click', loadData);
  window.addEventListener('resize', () => {
    const chart = document.getElementById('chart');
    if (chart && window.Plotly) {
      Plotly.Plots.resize(chart);
    }
  });

  updateThresholdLabels();
  setPeriod('test');
  loadData();
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        logging.info('%s - %s', self.address_string(), fmt % args)

    def _send_bytes(self, payload, content_type='text/plain; charset=utf-8', status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self._send_bytes(body, 'application/json; charset=utf-8', status=status)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/':
            self._send_bytes(HTML_TEMPLATE.encode('utf-8'), 'text/html; charset=utf-8')
            return

        if path == '/static/plotly.min.js':
            if not PLOTLY_JS.exists():
                self._send_bytes(b'plotly.min.js no encontrado', status=404)
                return
            self._send_bytes(PLOTLY_JS.read_bytes(), 'application/javascript; charset=utf-8')
            return

        if path == '/api/symbols':
            self._send_json(['SOLUSDT'])
            return

        if path == '/api/data':
            query = parse_qs(parsed.query)
            period = query.get('period', ['test'])[0].lower()
            if period not in PERIODS:
                period = 'test'
            buy_thr = _parse_threshold(query.get('buy_thr', [DEFAULT_BUY_THR])[0], DEFAULT_BUY_THR)
            sell_thr = _parse_threshold(query.get('sell_thr', [DEFAULT_SELL_THR])[0], DEFAULT_SELL_THR)
            try:
                payload = _build_payload(period, buy_thr, sell_thr)
            except Exception as exc:
                logging.exception('Error generando payload')
                self._send_json({'error': str(exc)}, status=500)
                return
            self._send_json(payload)
            return

        self._send_bytes(b'Not found', status=404)


def main():
    print('Cargando CSV...')
    df = _load_dataframe()
    print('Cargando modelos...')
    f4model, v3_models, scaler_mean, scaler_scale, feature_cols = load_models()
    print('Computando scores (puede tardar)...')
    started = time.time()
    buy_scores, sell_scores = run_historical_inference(df, f4model, v3_models, scaler_mean, scaler_scale, feature_cols)
    timestamps = df['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy()
    with _cache_lock:
        _cache['df'] = df
        _cache['buy_scores'] = buy_scores
        _cache['sell_scores'] = sell_scores
        _cache['timestamps'] = timestamps
    logging.info('Scores computados en %.2fs', time.time() - started)
    print('Listo.')
    server = HTTPServer(('0.0.0.0', 8765), DashboardHandler)
    print('Dashboard en http://localhost:8765')
    server.serve_forever()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nSaliendo.')
        sys.exit(0)
