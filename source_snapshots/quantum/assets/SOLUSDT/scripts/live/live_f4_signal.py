"""
live_f4_signal.py — Runner de señal en tiempo real para modelo v8f4_mfe70.

Umbral operativo: BUY≥0.825  SELL≥0.750
Fuente: Binance REST API (sin API key) / SOL/USDT 5m

Uso:
    python3 live_f4_signal.py                      # loop cada 5 min
    python3 live_f4_signal.py --once               # una sola evaluación y salir
    python3 live_f4_signal.py --bars 10            # últimas 10 barras (sin loop)
    python3 live_f4_signal.py --buy-thr 0.85       # override umbral BUY
    python3 live_f4_signal.py --sell-thr 0.75      # override umbral SELL
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn

ASSET_DIR  = Path(__file__).parent.parent.parent
CKPT_PATH  = ASSET_DIR / "checkpoints" / "archive" / "v8f4_mfe70_ep1check" / "model_final.pt"
V3P_PATH   = ASSET_DIR / "checkpoints" / "archive" / "v3p" / "model_final.pt"
V3I_PATH   = ASSET_DIR / "checkpoints" / "archive" / "v3i" / "model_final.pt"
V3L_PATH   = ASSET_DIR / "checkpoints" / "archive" / "v3l" / "model_final.pt"
LOG_PATH   = ASSET_DIR / "logs" / "live_f4_signals.log"
DEVICE     = "cpu"

DEFAULT_BUY_THR  = 0.825
DEFAULT_SELL_THR = 0.750
SYMBOL    = "SOL"
INTERVAL  = "5m"
N_FETCH   = 600     # barras a descargar (necesitamos ≥ 360 válidas para features)
SEQ_LEN   = 72      # ventana temporal del modelo

# Config de volatilidad (debe coincidir con entrenamiento)
VOL_LOOKBACK  = 288
TIMEOUT_BARS  = 12

# Pesos v3 ensemble para v3m_score
W_V3P, W_V3I, W_V3L = 0.70, 0.24, 0.06


# ── arquitecturas v3 ──────────────────────────────────────────────────────────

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


# ── arquitectura F4 ───────────────────────────────────────────────────────────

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


# ── carga de modelos ──────────────────────────────────────────────────────────

def _load_v3(path, ck):
    cfg = ck["config"]
    if "h3" in cfg:
        m = PolicyMLP_3L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["h3"], cfg["dropout"])
    else:
        m = PolicyMLP_2L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["dropout"])
    m.load_state_dict(ck["state_dict"]); m.eval(); return m, ck


def load_models():
    print("Cargando modelos F4 y v3 ensemble...")
    ckpt    = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    arch    = ckpt["arch"]
    f4model = F4BilateralMoE(
        n_feat=arch["n_feat"], regime_dim=arch["regime_dim"], seq_len=arch["seq_len"],
        gru_h=arch["gru_h"], gate_h1=32, head_h=arch["head_h"],
        n_reg_exp=arch["n_reg_exp"], dropout=0.10, gate_temp=0.75,
    )
    f4model.load_state_dict(ckpt["model_state"])
    f4model.eval()

    ck_p = torch.load(V3P_PATH, map_location=DEVICE, weights_only=False)
    ck_i = torch.load(V3I_PATH, map_location=DEVICE, weights_only=False)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE, weights_only=False)
    m_p, _ = _load_v3(V3P_PATH, ck_p)
    m_i, _ = _load_v3(V3I_PATH, ck_i)
    m_l, _ = _load_v3(V3L_PATH, ck_l)

    scaler_mean  = np.array(ckpt["scaler_mean"],  dtype=np.float32)
    scaler_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
    feature_cols = ckpt["feature_cols"]

    print(f"  F4BilateralMoE: {sum(p.numel() for p in f4model.parameters()):,} params")
    print(f"  Features: {feature_cols}")
    return f4model, (m_p, ck_p), (m_i, ck_i), (m_l, ck_l), scaler_mean, scaler_scale, feature_cols


# ── datos de Binance ──────────────────────────────────────────────────────────

def fetch_klines(symbol=SYMBOL, interval=INTERVAL, limit=N_FETCH):
    url = "https://api.binance.com/api/v3/klines"
    r = requests.get(url, params={"symbol": f"{symbol.upper()}USDT",
                                   "interval": interval, "limit": limit}, timeout=10)
    r.raise_for_status()
    raw = r.json()
    df = pd.DataFrame(raw, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "n_trades",
        "taker_buy_base", "taker_buy_quote", "_ignore",
    ])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume", "taker_buy_base"]:
        df[col] = df[col].astype(float)
    df["delta"] = 2 * df["taker_buy_base"] - df["volume"]
    return df[["timestamp", "open", "high", "low", "close", "volume", "delta"]].copy()


# ── construcción de features ──────────────────────────────────────────────────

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


# ── inferencia ────────────────────────────────────────────────────────────────

def infer(df: pd.DataFrame, f4model, v3_models, scaler_mean, scaler_scale,
          feature_cols, n_bars=1):
    """
    Construye features, aplica el modelo F4, retorna señales para las últimas n_bars.
    Retorna lista de dicts: {timestamp, close, buy_score, sell_score, action, ...}
    """
    m_p, ck_p, m_i, ck_i, m_l, ck_l = v3_models

    feat20_df = build_base_features_20(df)
    v3m       = build_v3_features(df, feat20_df, m_p, ck_p, m_i, ck_i, m_l, ck_l)
    sigma_h   = build_sigma_h(df)

    # Ensamblar las 23 features en el orden correcto
    feat20_df["v3m_score"] = v3m
    feat20_df["v3m_abs"]   = np.abs(v3m)
    feat20_df["tb_sigma_h"] = sigma_h

    X_raw = feat20_df[feature_cols].to_numpy(np.float32)
    X_raw[np.isinf(X_raw)] = np.nan
    # Rellenar NaN con 0 (medias del scaler ya centradas)
    nan_mask = np.isnan(X_raw)
    X_raw[nan_mask] = 0.0
    X_sc = (X_raw - scaler_mean) / scaler_scale

    regime_np = build_regime(df, feat20_df)

    N = len(df)
    results = []
    for offset in range(n_bars, 0, -1):
        idx = N - offset   # índice del bar target (0-based en df)
        if idx < SEQ_LEN - 1:
            continue
        seq     = X_sc[idx - SEQ_LEN + 1: idx + 1]        # [SEQ_LEN, 23]
        reg_row = regime_np[idx]                            # [9]

        xb = torch.tensor(seq[np.newaxis], dtype=torch.float32)
        rb = torch.tensor(reg_row[np.newaxis], dtype=torch.float32)
        with torch.no_grad():
            b_sc, s_sc = f4model(xb, rb)
        buy_score  = float(b_sc[0])
        sell_score = float(s_sc[0])

        results.append({
            "timestamp":  str(df["timestamp"].iloc[idx]),
            "close":      float(df["close"].iloc[idx]),
            "buy_score":  round(buy_score,  4),
            "sell_score": round(sell_score, 4),
        })
    return results


def apply_threshold(result, buy_thr, sell_thr):
    b, s = result["buy_score"], result["sell_score"]
    if b > buy_thr and b >= s:
        action = "BUY"
    elif s > sell_thr and s > b:
        action = "SELL"
    else:
        action = "HOLD"
    result["action"]    = action
    result["buy_thr"]   = buy_thr
    result["sell_thr"]  = sell_thr
    return result


# ── logging ───────────────────────────────────────────────────────────────────

def log_signal(result: dict):
    action  = result["action"]
    ts      = result["timestamp"][:19]
    close   = result["close"]
    b_sc    = result["buy_score"]
    s_sc    = result["sell_score"]
    flag    = "★" if action != "HOLD" else " "
    line    = (f"{flag} {ts}  {action:<4}  close={close:.4f}"
               f"  buy={b_sc:.4f}  sell={s_sc:.4f}")
    print(line)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")
    if action != "HOLD":
        trade_line = (f">>> TRADE {action}  {ts}  entry={close:.4f}"
                      f"  buy_score={b_sc:.4f}  sell_score={s_sc:.4f}")
        print(trade_line)
        with open(LOG_PATH, "a") as f:
            f.write(trade_line + "\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once",      action="store_true", help="Evaluar una vez y salir")
    parser.add_argument("--bars",      type=int,   default=1,                help="Barras a evaluar")
    parser.add_argument("--buy-thr",   type=float, default=DEFAULT_BUY_THR,  help="Umbral BUY")
    parser.add_argument("--sell-thr",  type=float, default=DEFAULT_SELL_THR, help="Umbral SELL")
    parser.add_argument("--symbol",    type=str,   default=SYMBOL)
    args = parser.parse_args()

    buy_thr  = args.buy_thr
    sell_thr = args.sell_thr

    f4model, (m_p, ck_p), (m_i, ck_i), (m_l, ck_l), scaler_mean, scaler_scale, feature_cols = load_models()
    v3_models = (m_p, ck_p, m_i, ck_i, m_l, ck_l)

    print(f"\nUmbral: BUY≥{buy_thr}  SELL≥{sell_thr}")
    print(f"Log: {LOG_PATH}\n")
    header = f"{'Timestamp':<20} {'Acción':<5}  {'Close':>10}  {'B-score':>8}  {'S-score':>8}"
    print(header); print("─" * len(header))

    # Cabecera en log
    with open(LOG_PATH, "a") as f:
        f.write(f"\n=== START {datetime.now(timezone.utc).isoformat()} "
                f"BUY≥{buy_thr} SELL≥{sell_thr} ===\n")

    def run_once(n_bars):
        df = fetch_klines(args.symbol, limit=N_FETCH)
        results = infer(df, f4model, v3_models, scaler_mean, scaler_scale,
                        feature_cols, n_bars=n_bars)
        for r in results:
            apply_threshold(r, buy_thr, sell_thr)
            log_signal(r)

    if args.once or args.bars > 1:
        run_once(args.bars)
        return

    # Loop continuo: evalúa en cada cierre de vela de 5m
    print("Modo loop — Ctrl+C para salir\n")
    while True:
        try:
            run_once(1)
        except requests.exceptions.RequestException as e:
            msg = f"  [ERROR Binance] {e}"
            print(msg)
            with open(LOG_PATH, "a") as f:
                f.write(msg + "\n")
        except Exception as e:
            msg = f"  [ERROR] {e}"
            print(msg)
            with open(LOG_PATH, "a") as f:
                f.write(msg + "\n")

        # Esperar al próximo cierre de vela de 5m
        now       = time.time()
        bar_secs  = 5 * 60
        next_bar  = (now // bar_secs + 1) * bar_secs + 2  # +2s de margen
        sleep_sec = max(next_bar - now, 1)
        print(f"  (próxima evaluación en {int(sleep_sec)}s)", flush=True)
        time.sleep(sleep_sec)


if __name__ == "__main__":
    main()
