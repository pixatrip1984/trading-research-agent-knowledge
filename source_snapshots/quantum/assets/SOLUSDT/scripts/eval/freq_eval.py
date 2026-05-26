"""
freq_eval.py — Evaluación alternativa del ensemble v3p existente.

Hipótesis: el umbral 0.74 es demasiado conservador.
Probamos:
  1. Criterio estándar (PF) — referencia
  2. Criterio frecuencia-ponderada: WR * (N_trades/50)^0.4
  3. Criterio "not-HOLD": operar cuando p_HOLD < thr_hold; dirección = argmax(BUY,SELL)
  4. Sweep completo de umbrales para ver la curva WR vs N_trades

No requiere reentrenamiento. Resultado en ~30 segundos.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# CONFIG
# ============================================================
CSV_PATH  = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
V3P_PATH  = Path("imitation_results/v3p/model_final.pt")
V3I_PATH  = Path("imitation_results/v3i/model_final.pt")
V3L_PATH  = Path("imitation_results/v3l/model_final.pt")

DATA_START_V3P = "2022-01-01"
DATA_START_V3I = "2023-01-01"
TRAIN_END  = "2025-04-30"
VAL_END    = "2025-10-31"

N_FORWARD   = 24
X_THRESHOLD = 0.0090

INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
FEE_TAKER       = 0.00055
MIN_TRADES_PF   = 20

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}
DEVICE    = "cpu"

CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2)  for t in np.arange(0.40, 0.605, 0.01).tolist()]
    + [round(t, 3)  for t in np.arange(0.60, 0.905, 0.005).tolist()]
)

# ============================================================
# MODELOS
# ============================================================
class PolicyMLP_2L(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2))
        self.policy_head = nn.Linear(h2, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))

class PolicyMLP_3L(nn.Module):
    def __init__(self, i, h1, h2, h3, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
            nn.Linear(h2, h3), nn.ReLU())
        self.policy_head = nn.Linear(h3, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))

# ============================================================
# CARGA DE DATOS Y FEATURES (reproduce v3p exactamente)
# ============================================================
def build_features_17(df_in):
    df = df_in.copy().reset_index(drop=True)
    N = len(df)
    log_c = np.log(df["close"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    ts_dt = pd.to_datetime(df["timestamp"])
    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()
    dp = s_c.diff()
    g = dp.where(dp > 0, 0.0); lo_ = (-dp).where(dp < 0, 0.0)
    ag = g.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    al = lo_.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + ag / al.replace(0, np.nan))) / 100.0
    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))
    mu = s_vol.rolling(50, min_periods=50).mean()
    sd = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu) / sd.replace(0, np.nan)
    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)
    rm = s_h.rolling(288, min_periods=288).max()
    rmi = s_l.rolling(288, min_periods=288).min()
    feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)
    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))
    fc = list(feat.keys())
    feats_df = pd.DataFrame(feat)
    df_out = pd.concat([df[["timestamp", "close"]], feats_df], axis=1)
    first_valid = feats_df.notna().all(axis=1).idxmax()
    df_out = df_out.iloc[first_valid:].reset_index(drop=True)
    return df_out, fc

def apply_norm(X, med, lo_c, hi_c, sc_mean, sc_scale):
    X = X.astype(np.float64).copy()
    X[np.isinf(X)] = np.nan
    nans = np.where(np.isnan(X))
    X[nans] = np.take(med, nans[1])
    np.clip(X, lo_c, hi_c, out=X)
    return ((X - sc_mean) / sc_scale).astype(np.float32)

# ============================================================
# SIMULACIÓN
# ============================================================
def simulate_pnl(acts, prices):
    eq = INITIAL_CAPITAL; pos = 0; ep_p = 0.0; nt = nw = 0
    wins = []; losses = []
    curve = np.full(len(prices), INITIAL_CAPITAL)
    for t, (a, price) in enumerate(zip(acts, prices)):
        des = 1 if a == "BUY" else (-1 if a == "SELL" else 0)
        if des != pos:
            if pos != 0:
                net = pos * (price - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net; nt += 1
                (wins if net > 0 else losses).append(abs(net))
                if net > 0: nw += 1
            if des != 0: ep_p = price
            pos = des
        curve[t] = eq
    if pos != 0:
        net = pos * (prices[-1] - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net; nt += 1
        (wins if net > 0 else losses).append(abs(net))
        if net > 0: nw += 1
    aw = np.mean(wins) if wins else 0.0
    al = np.mean(losses) if losses else 0.0
    pf = aw * len(wins) / (al * len(losses)) if losses and al > 0 else 0.0
    return {"pnl": eq - INITIAL_CAPITAL, "n_trades": nt,
            "win_rate": nw / nt * 100 if nt > 0 else 0,
            "profit_factor": pf, "avg_win": aw, "avg_loss": al, "curve": curve}

def get_probs(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        return F.softmax(logits, dim=1).numpy()

def sweep_thresholds(probs, prices):
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        acts = [INV_MAP[p] for p in preds]
        res[thr] = simulate_pnl(acts, prices)
    return res

def select_threshold(results, criterion):
    best_thr = None; best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0: continue
        if criterion == "pf":
            v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr":
            v = r["win_rate"] if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        elif criterion == "freq_wr":
            # frecuencia ponderada: WR alta + más trades (objetivo de esta sesión)
            v = (r["win_rate"] / 100) * (r["n_trades"] ** 0.4) if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        elif criterion == "pnl_n":
            # PnL positivo penalizando poca frecuencia
            v = r["pnl"] * (r["n_trades"] ** 0.2) if r["n_trades"] >= 10 else -1e9
        else:
            v = r["pnl"]
        if v > best_val:
            best_val = v; best_thr = thr
    return best_thr, best_val

# ============================================================
# MAIN
# ============================================================
print("Cargando datos...")
df_raw = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)

# --- Datos con 2022 start (para v3p scaler) ---
df_2022 = df_raw[df_raw["timestamp"] >= DATA_START_V3P].reset_index(drop=True)
df_feat_2022, FC17 = build_features_17(df_2022)
ts22 = pd.to_datetime(df_feat_2022["timestamp"])
train22 = df_feat_2022[ts22 <= TRAIN_END].reset_index(drop=True)
val22   = df_feat_2022[(ts22 > TRAIN_END) & (ts22 <= VAL_END)].reset_index(drop=True)
test22  = df_feat_2022[ts22 > VAL_END].reset_index(drop=True)

# Construir scaler v3p desde training data
ck_p = torch.load(V3P_PATH, map_location=DEVICE)
sc_p_mean  = np.array(ck_p["scaler_mean"])
sc_p_scale = np.array(ck_p["scaler_scale"])
lo_p = np.array(ck_p["clip_lo"])
hi_p = np.array(ck_p["clip_hi"])
med_p = np.array(ck_p["medians"])

Xva_p  = apply_norm(val22[FC17].values,  med_p, lo_p, hi_p, sc_p_mean, sc_p_scale)
Xte_p  = apply_norm(test22[FC17].values, med_p, lo_p, hi_p, sc_p_mean, sc_p_scale)

# --- Datos con 2023 start (para v3i/v3l scaler) ---
df_2023 = df_raw[df_raw["timestamp"] >= DATA_START_V3I].reset_index(drop=True)
df_feat_2023, FC17_ = build_features_17(df_2023)
ts23 = pd.to_datetime(df_feat_2023["timestamp"])
val23  = df_feat_2023[(ts23 > TRAIN_END) & (ts23 <= VAL_END)].reset_index(drop=True)
test23 = df_feat_2023[ts23 > VAL_END].reset_index(drop=True)

ck_i = torch.load(V3I_PATH, map_location=DEVICE)
ck_l = torch.load(V3L_PATH, map_location=DEVICE)

sc_i_mean = np.array(ck_i["scaler_mean"]); sc_i_scale = np.array(ck_i["scaler_scale"])
lo_i = np.array(ck_i["clip_lo"]); hi_i = np.array(ck_i["clip_hi"]); med_i = np.array(ck_i["medians"])
Xva_i  = apply_norm(val23[FC17_].values,  med_i, lo_i, hi_i, sc_i_mean, sc_i_scale)
Xte_i  = apply_norm(test23[FC17_].values, med_i, lo_i, hi_i, sc_i_mean, sc_i_scale)

FC20 = ck_l["feature_cols"]
sc_l_mean = np.array(ck_l["scaler_mean"]); sc_l_scale = np.array(ck_l["scaler_scale"])
lo_l = np.array(ck_l["clip_lo"]); hi_l = np.array(ck_l["clip_hi"]); med_l = np.array(ck_l["medians"])

df_2023_20 = df_2023.copy().reset_index(drop=True)
log_c23 = np.log(df_2023_20["close"].values)
feat23_20 = {}
for k in [1, 6, 12, 24, 48]:
    feat23_20[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c23[k:] - log_c23[:-k]]))
feat23_20["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c23[288:] - log_c23[:-288]]))
s_h23 = pd.Series(df_2023_20["high"].values)
s_l23 = pd.Series(df_2023_20["low"].values)
s_c23 = pd.Series(df_2023_20["close"].values)
feat23_20["hl_range"]  = (s_h23 - s_l23) / s_c23.replace(0, np.nan)
feat23_20["ret_96"]    = pd.Series(np.concatenate([[np.nan]*96,  log_c23[96:]  - log_c23[:-96]]))
feat23_20["ret_144"]   = pd.Series(np.concatenate([[np.nan]*144, log_c23[144:] - log_c23[:-144]]))
# rellenar 17 restantes (ret_1s, vol_12, etc. ya calculadas en df_feat_2023)
for col in FC17_:
    if col not in feat23_20:
        feat23_20[col] = df_feat_2023[col] if col in df_feat_2023.columns else pd.Series(np.zeros(len(df_2023_20)))

df_feat_2023_20 = pd.DataFrame(feat23_20)
first_valid = df_feat_2023_20.notna().all(axis=1).idxmax()
df_feat_2023_20 = df_feat_2023_20.iloc[first_valid:].reset_index(drop=True)
ts23_l = pd.to_datetime(df_2023_20["timestamp"].iloc[first_valid:].reset_index(drop=True))
val23_l  = df_feat_2023_20[(ts23_l > TRAIN_END) & (ts23_l <= VAL_END)].reset_index(drop=True)
test23_l = df_feat_2023_20[ts23_l > VAL_END].reset_index(drop=True)
Xva_l  = apply_norm(val23_l[FC20].values,  med_l, lo_l, hi_l, sc_l_mean, sc_l_scale)
Xte_l  = apply_norm(test23_l[FC20].values, med_l, lo_l, hi_l, sc_l_mean, sc_l_scale)

# Precios
prices_val  = val22["close"].values.astype(np.float64)
prices_test = test22["close"].values.astype(np.float64)
print(f"  VAL: {len(prices_val):,} barras | TEST: {len(prices_test):,} barras")

# ============================================================
# CARGAR MODELOS
# ============================================================
print("Cargando modelos...")
cp = ck_p["config"]
m_p = PolicyMLP_2L(17, cp["h1"], cp["h2"], cp["dropout"])
m_p.load_state_dict(ck_p["state_dict"]); m_p.eval()

ci = ck_i["config"]
m_i = PolicyMLP_2L(17, ci["h1"], ci["h2"], ci["dropout"])
m_i.load_state_dict(ck_i["state_dict"]); m_i.eval()

cl = ck_l["config"]
m_l = PolicyMLP_3L(20, cl["h1"], cl["h2"], cl["h3"], cl["dropout"])
m_l.load_state_dict(ck_l["state_dict"]); m_l.eval()

# Probabilidades
pv_p = get_probs(m_p, Xva_p); pt_p = get_probs(m_p, Xte_p)
pv_i = get_probs(m_i, Xva_i); pt_i = get_probs(m_i, Xte_i)
pv_l = get_probs(m_l, Xva_l); pt_l = get_probs(m_l, Xte_l)

# Ensembles (reproduce v3p)
# v3m = 0.8*v3i + 0.2*v3l
pv_m  = 0.8 * pv_i + 0.2 * pv_l
pt_m  = 0.8 * pt_i + 0.2 * pt_l
# v3p(0.7)+v3m(0.3) — el candidato de producción actual
pv_ens = 0.7 * pv_p + 0.3 * pv_m
pt_ens = 0.7 * pt_p + 0.3 * pt_m

# ============================================================
# BARRIDO 1: criterios estándar vs frecuencia-ponderados
# ============================================================
print("\n" + "="*70)
print("PARTE 1: Criterios de selección de umbral (ensemble v3p(0.7)+v3m)")
print("="*70)
print(f"{'Criterio':<15} {'Umbral':>8} {'VAL N':>7} {'VAL WR':>7} {'VAL PnL':>9} {'TEST N':>7} {'TEST WR':>8} {'TEST PnL':>9}")
print("-"*70)

rv_ens = sweep_thresholds(pv_ens, prices_val)
rt_ens = sweep_thresholds(pt_ens, prices_test)

for crit in ["pf", "wr", "freq_wr", "pnl_n"]:
    thr, _ = select_threshold(rv_ens, crit)
    if thr is None: continue
    vr = rv_ens[thr]; tr = rt_ens[thr]
    print(f"  {crit:<13} {thr:>8.3f} {vr['n_trades']:>7,} {vr['win_rate']:>6.1f}% {vr['pnl']:>+9.2f}"
          f"  {tr['n_trades']:>7,} {tr['win_rate']:>7.1f}% {tr['pnl']:>+9.2f}")

# ============================================================
# BARRIDO 2: curva completa WR vs N_trades (para entender el trade-off)
# ============================================================
print("\n" + "="*70)
print("PARTE 2: Curva umbral vs (N_trades, WR, PnL) en TEST")
print("="*70)
print(f"{'Umbral':>8} {'N_trades':>9} {'WR':>7} {'PnL':>9} {'PF':>6} {'AvgW':>7} {'AvgL':>7}")
print("-"*60)

for thr in CONF_THRESHOLDS:
    if thr == 0.0: continue
    r = rt_ens[thr]
    if r["n_trades"] == 0: continue
    marker = " <--ACTUAL" if abs(thr - 0.740) < 0.001 else ""
    print(f"  {thr:6.3f}  {r['n_trades']:>7,} {r['win_rate']:>7.1f}% {r['pnl']:>+9.2f} {r['profit_factor']:>6.2f}"
          f"  {r['avg_win']:>6.2f} {r['avg_loss']:>6.2f}{marker}")

# ============================================================
# BARRIDO 3: lógica "Not-HOLD" — operar cuando p_HOLD < umbral
# ============================================================
print("\n" + "="*70)
print("PARTE 3: Lógica Not-HOLD — operar cuando p_HOLD < umbral_HOLD")
print("(dirección = argmax(p_BUY, p_SELL))")
print("="*70)
print(f"{'thr_HOLD':>9} {'N_trades':>9} {'WR':>7} {'PnL':>9} {'PF':>6}")
print("-"*50)

for thr_hold in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
    # Cuando p_HOLD < thr_hold → no confiamos en HOLD → tomamos posición
    acts_not_hold = []
    for probs_row in pt_ens:
        if probs_row[LABEL_MAP["HOLD"]] < thr_hold:
            # Elegir entre BUY y SELL
            if probs_row[LABEL_MAP["BUY"]] > probs_row[LABEL_MAP["SELL"]]:
                acts_not_hold.append("BUY")
            else:
                acts_not_hold.append("SELL")
        else:
            acts_not_hold.append("HOLD")
    r = simulate_pnl(acts_not_hold, prices_test)
    print(f"  {thr_hold:7.2f}  {r['n_trades']:>7,} {r['win_rate']:>7.1f}% {r['pnl']:>+9.2f} {r['profit_factor']:>6.2f}")

# ============================================================
# BARRIDO 4: umbral conf + umbral HOLD combinados
# ============================================================
print("\n" + "="*70)
print("PARTE 4: Combinado — conf_thr + not-HOLD(0.50) en TEST")
print("(operar si max(BUY,SELL) >= conf_thr O p_HOLD < 0.50)")
print("="*70)
print(f"{'conf_thr':>9} {'N_trades':>9} {'WR':>7} {'PnL':>9} {'PF':>6}")
print("-"*50)

for conf_thr in [0.55, 0.60, 0.65, 0.70, 0.74, 0.80]:
    acts_combo = []
    for probs_row in pt_ens:
        max_dir = max(probs_row[LABEL_MAP["BUY"]], probs_row[LABEL_MAP["SELL"]])
        p_hold = probs_row[LABEL_MAP["HOLD"]]
        if max_dir >= conf_thr or p_hold < 0.50:
            if probs_row[LABEL_MAP["BUY"]] > probs_row[LABEL_MAP["SELL"]]:
                acts_combo.append("BUY")
            else:
                acts_combo.append("SELL")
        else:
            acts_combo.append("HOLD")
    r = simulate_pnl(acts_combo, prices_test)
    print(f"  {conf_thr:7.3f}  {r['n_trades']:>7,} {r['win_rate']:>7.1f}% {r['pnl']:>+9.2f} {r['profit_factor']:>6.2f}")

print("\nDone.")
