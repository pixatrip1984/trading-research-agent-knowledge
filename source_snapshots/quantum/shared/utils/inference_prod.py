"""
Script de inferencia para produccion — Ensemble v3p(0.7) + v3m(0.3)
WR=77.1%, PnL=+$14.96, thr=0.740 (seleccionado en VAL por PF)

Uso:
    python3 inference_prod.py                    # lee CSV y da señal del ultimo bar
    python3 inference_prod.py --bars 5           # ultimas 5 señales
    python3 inference_prod.py --threshold 0.74   # override threshold

La señal es BUY/SELL/HOLD + probabilidades + confianza.
Solo actuar si confianza >= threshold.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import argparse
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

CSV_PATH   = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
V3P_PATH   = Path("imitation_results/v3p/model_final.pt")
V3I_PATH   = Path("imitation_results/v3i/model_final.pt")
V3L_PATH   = Path("imitation_results/v3l/model_final.pt")

# Pesos del ensemble: 70% v3p + 30% v3m(=80%v3i+20%v3l)
W_V3P = 0.70
W_V3I = 0.30 * 0.80   # = 0.24
W_V3L = 0.30 * 0.20   # = 0.06

THRESHOLD   = 0.740    # umbral de confianza — solo actuar si max_prob >= threshold
N_LOOKBACK  = 400      # barras de historia necesarias para features (ret_288 = 24h)
N_FORWARD   = 24       # para referencia (no se usa en inferencia)
LABEL_MAP   = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP     = {0: "SELL", 1: "HOLD", 2: "BUY"}
DEVICE      = "cpu"


# ============================================================
# MODELOS
# ============================================================

class PolicyMLP_2L(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2)
        )
        self.policy_head = nn.Linear(h2, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))


class PolicyMLP_3L(nn.Module):
    def __init__(self, i, h1, h2, h3, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
            nn.Linear(h2, h3), nn.ReLU()
        )
        self.policy_head = nn.Linear(h3, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))


def load_models():
    ck_p = torch.load(V3P_PATH, map_location=DEVICE)
    ck_i = torch.load(V3I_PATH, map_location=DEVICE)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE)

    cp = ck_p["config"]; ci = ck_i["config"]; cl = ck_l["config"]

    m_p = PolicyMLP_2L(17, cp["h1"], cp["h2"], cp["dropout"])
    m_i = PolicyMLP_2L(17, ci["h1"], ci["h2"], ci["dropout"])
    m_l = PolicyMLP_3L(20, cl["h1"], cl["h2"], cl["h3"], cl["dropout"])

    m_p.load_state_dict(ck_p["state_dict"]); m_p.eval()
    m_i.load_state_dict(ck_i["state_dict"]); m_i.eval()
    m_l.load_state_dict(ck_l["state_dict"]); m_l.eval()

    return m_p, ck_p, m_i, ck_i, m_l, ck_l


# ============================================================
# FEATURES
# ============================================================

def build_features(df: pd.DataFrame):
    """
    Recibe un DataFrame con columnas: timestamp, open, high, low, close, volume
    Devuelve (X17, X20) — arrays normalizados listos para inferencia.
    Requiere al menos N_LOOKBACK=400 filas.
    """
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    N = len(df)

    log_c = np.log(df["close"].values)
    s_c   = pd.Series(df["close"].values)
    s_h   = pd.Series(df["high"].values)
    s_l   = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    ts_dt  = pd.to_datetime(df["timestamp"])

    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"]  = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"]  = ret_1s.rolling(48, min_periods=48).std()

    dp = s_c.diff(); g = dp.where(dp > 0, 0.0); lo_s = (-dp).where(dp < 0, 0.0)
    ag  = g.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    al_ = lo_s.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + ag / al_.replace(0, np.nan))) / 100.0

    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

    def cz(s, w):
        mu = s.rolling(w, min_periods=w).mean()
        sd = s.rolling(w, min_periods=w).std()
        return (s - mu) / sd.replace(0, np.nan)

    feat["vol_z50"] = cz(s_vol, 50)

    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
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

    # Features extra para v3l (20 total)
    feat["hl_range"] = (s_h - s_l) / s_c.replace(0, np.nan)
    feat["ret_96"]   = pd.Series(np.concatenate([[np.nan]*96,  log_c[96:]  - log_c[:-96]]))
    feat["ret_144"]  = pd.Series(np.concatenate([[np.nan]*144, log_c[144:] - log_c[:-144]]))

    COLS_17 = list(feat.keys())[:17]
    COLS_20 = list(feat.keys())   # todos

    feats_df = pd.DataFrame(feat)
    X_raw = feats_df[COLS_20].values.astype(np.float64)
    X_raw[np.isinf(X_raw)] = np.nan

    return feats_df, COLS_17, COLS_20, X_raw


def apply_scaler(X_raw, ck, feat_cols):
    """Aplica clip + standardize usando parámetros guardados en el checkpoint."""
    mean  = np.array(ck["scaler_mean"])
    scale = np.array(ck["scaler_scale"])
    lo    = np.array(ck["clip_lo"])
    hi    = np.array(ck["clip_hi"])
    meds  = np.array(ck["medians"])
    cols  = ck["feature_cols"]

    # Seleccionar columnas correctas
    col_idx = [feat_cols.index(c) for c in cols]
    X = X_raw[:, col_idx].copy()

    nans = np.where(np.isnan(X))
    X[nans] = np.take(meds, nans[1])
    np.clip(X, lo, hi, out=X)
    return ((X - mean) / scale).astype(np.float32)


# ============================================================
# INFERENCIA
# ============================================================

def predict(df_raw: pd.DataFrame, threshold: float = THRESHOLD, n_bars: int = 1):
    """
    df_raw: DataFrame con columnas timestamp, open, high, low, close, volume
    threshold: confianza mínima para emitir señal
    n_bars: cuantas barras recientes evaluar

    Retorna lista de dicts con: timestamp, signal, confidence, p_sell, p_hold, p_buy, action
    """
    if len(df_raw) < N_LOOKBACK:
        raise ValueError(f"Necesitas al menos {N_LOOKBACK} barras, tienes {len(df_raw)}")

    m_p, ck_p, m_i, ck_i, m_l, ck_l = load_models()

    feats_df, COLS_17, COLS_20, X_raw = build_features(df_raw)

    # Normalizar para cada modelo
    X17_p = apply_scaler(X_raw, ck_p, COLS_20)   # v3p usa 17 features (guardados como COLS_17)
    X17_i = apply_scaler(X_raw, ck_i, COLS_20)
    X20_l = apply_scaler(X_raw, ck_l, COLS_20)

    # Inferencia — tomar ultimas n_bars filas validas (sin NaN)
    valid_mask = ~np.any(np.isnan(X_raw), axis=1)
    valid_idx  = np.where(valid_mask)[0]

    if len(valid_idx) < n_bars:
        raise ValueError(f"Solo {len(valid_idx)} filas validas, necesitas {n_bars}")

    target_idx = valid_idx[-n_bars:]
    results = []

    with torch.no_grad():
        xp = torch.tensor(X17_p[target_idx])
        xi = torch.tensor(X17_i[target_idx])
        xl = torch.tensor(X20_l[target_idx])

        pp = torch.softmax(m_p(xp), dim=1).numpy()
        pi = torch.softmax(m_i(xi), dim=1).numpy()
        pl = torch.softmax(m_l(xl), dim=1).numpy()

    # Ensemble: 70% v3p + 24% v3i + 6% v3l
    ensemble = W_V3P * pp + W_V3I * pi + W_V3L * pl

    ts_col = pd.to_datetime(df_raw["timestamp"])

    for k, idx in enumerate(target_idx):
        probs    = ensemble[k]
        conf     = float(probs.max())
        pred_cls = int(probs.argmax())

        if conf >= threshold:
            signal = INV_MAP[pred_cls]
            action = signal
        else:
            signal = INV_MAP[pred_cls]
            action = "HOLD"   # debajo del umbral → no operar

        ts = ts_col.iloc[idx] if idx < len(ts_col) else "?"
        results.append({
            "timestamp":  str(ts),
            "signal":     signal,
            "action":     action,        # lo que deberías hacer
            "confidence": round(conf, 4),
            "p_sell":     round(float(probs[0]), 4),
            "p_hold":     round(float(probs[1]), 4),
            "p_buy":      round(float(probs[2]), 4),
            "above_thr":  conf >= threshold,
            "close":      float(df_raw["close"].iloc[idx]),
        })

    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bars",      type=int,   default=1,         help="Cuantas barras recientes evaluar")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,  help="Umbral de confianza")
    parser.add_argument("--csv",       type=str,   default=str(CSV_PATH), help="Ruta al CSV")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Ensemble v3p(0.7)+v3m(0.3) — Threshold={args.threshold}")
    print(f"{'='*60}")

    print(f"Cargando {args.csv}...")
    df = pd.read_csv(args.csv, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"  {len(df):,} barras  |  última: {df['timestamp'].iloc[-1]}")

    signals = predict(df, threshold=args.threshold, n_bars=args.bars)

    print(f"\n{'Timestamp':<25} {'Signal':<6} {'Action':<6} {'Conf':>6}  {'P_SELL':>7} {'P_HOLD':>7} {'P_BUY':>7}  {'Close':>10}")
    print("-"*85)
    for s in signals:
        flag = "✓" if s["above_thr"] else "·"
        print(f"  {s['timestamp'][:19]:<23} {s['signal']:<6} {s['action']:<6} {s['confidence']:>6.4f}{flag}"
              f"  {s['p_sell']:>7.4f} {s['p_hold']:>7.4f} {s['p_buy']:>7.4f}  {s['close']:>10.4f}")

    print(f"\nNota: solo 'action' != HOLD cuando confidence >= {args.threshold}")
    print(f"WR historico en TEST (Nov25-Apr26): 77.1%  |  N=35 trades  |  PnL=+$14.96")
