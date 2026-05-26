"""
Iteracion 3q — Oracle más activo: X_THRESHOLD = 0.006

Hipótesis: Si el modelo aprende con un oracle que genera señales BUY/SELL el 87%
del tiempo (vs 69% en v3p), su distribución interna de probabilidades estará más
sesgada hacia direccionalidad. Resultado esperado: más trades a igual threshold,
manteniendo WR aceptable (objetivo >65%).

Único cambio vs v3p: X_THRESHOLD 0.009 → 0.006
Todo lo demás idéntico (arquitectura, splits, IL, RL).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json, math, copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
CSV_PATH  = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR   = Path("imitation_results/v3q")
V3I_PATH  = Path("imitation_results/v3i/model_final.pt")
V3L_PATH  = Path("imitation_results/v3l/model_final.pt")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0060  # <-- CAMBIO CLAVE vs v3p (0.009→0.006)

DATA_START  = "2022-01-01"
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

HIDDEN_1 = 256; HIDDEN_2 = 128; DROPOUT = 0.25
ENS_W    = 0.8

IL_LR_MAX    = 3e-4
IL_LR_MIN    = 5e-5
IL_EPOCHS    = 60
IL_BS        = 512
LABEL_SMOOTH = 0.1

RL_LR_MAX      = 2e-4
RL_LR_MIN      = 1e-5
RL_EPOCHS      = 80
KL_START       = 0.001
KL_END         = 0.01
WARMUP_EPOCHS  = 5
CKPT_EVERY     = 10
BASELINE_ALPHA = 0.05
ENTROPY_BETA   = 0.015
RL_EPISODE_LEN = 512
GAMMA          = 0.99
GRAD_CLIP      = 0.5
REWARD_SCALE   = 50.0

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
MIN_TRADES_PF   = 20

CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.60, 0.905, 0.005).tolist()]
)

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | X_THRESHOLD={X_THRESHOLD} N_FORWARD={N_FORWARD}")

# ============================================================
# 1-2. CARGA + EXPERTO
# ============================================================
print(f"\nCargando CSV (desde {DATA_START})...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
N  = len(df)
print(f"  {N:,} filas totales")

print(f"Experto (N={N_FORWARD}, X={X_THRESHOLD*100:.2f}%)...")
close = df["close"].to_numpy(); high = df["high"].to_numpy(); low = df["low"].to_numpy()
action = np.full(N, "HOLD", dtype=object)
for t in range(N - N_FORWARD):
    c = close[t]; u, l = c * (1 + X_THRESHOLD), c * (1 - X_THRESHOLD)
    fh = high[t+1:t+1+N_FORWARD]; fl = low[t+1:t+1+N_FORWARD]
    fu = np.where(fh >= u)[0]; fd = np.where(fl <= l)[0]
    fu = fu[0] if len(fu) > 0 else N_FORWARD + 1
    fd = fd[0] if len(fd) > 0 else N_FORWARD + 1
    if fu < fd: action[t] = "BUY"
    elif fd < fu: action[t] = "SELL"
df["action_expert"] = action

# ============================================================
# 3. FEATURES (17 — mismas que v3p)
# ============================================================
print("Construyendo 17 features...")
ts_dt = pd.to_datetime(df["timestamp"])
s_c = pd.Series(df["close"].values); log_c = np.log(df["close"].values)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
s_h = pd.Series(df["high"].values); s_l = pd.Series(df["low"].values)
s_vol = pd.Series(df["volume"].values)

feat = {}
for k in [1, 6, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:] - log_c[:-k]]))
feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:] - log_c[:-288]]))
feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()
dp = s_c.diff(); g = dp.where(dp > 0, 0.0); lo_s = (-dp).where(dp < 0, 0.0)
ag = g.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
al_ = lo_s.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
feat["rsi_14"] = (100 - 100 / (1 + ag / al_.replace(0, np.nan))) / 100.0
sma20 = s_c.rolling(20, min_periods=20).mean(); std20 = s_c.rolling(20, min_periods=20).std()
feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))
def cz(s, w):
    mu = s.rolling(w, min_periods=w).mean(); sd = s.rolling(w, min_periods=w).std()
    return (s - mu) / sd.replace(0, np.nan)
feat["vol_z50"] = cz(s_vol, 50)
s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)
rm = s_h.rolling(288, min_periods=288).max(); rmi = s_l.rolling(288, min_periods=288).min()
feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)
hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0; dow = ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))

FEATURE_COLS_17 = list(feat.keys())
feats_df = pd.DataFrame(feat)
df_full = pd.concat([df[["timestamp", "close", "action_expert"]], feats_df], axis=1)
first_valid = feats_df.notna().all(axis=1).idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(df_full):,} filas validas")

# ============================================================
# 4. SPLIT
# ============================================================
ts = pd.to_datetime(df_full["timestamp"])
train_df = df_full[ts <= TRAIN_END].reset_index(drop=True)
val_df   = df_full[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
test_df  = df_full[ts > VAL_END].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}

def make_split(dfs, scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    X = dfs[FEATURE_COLS_17].values.astype(np.float64); X[np.isinf(X)] = np.nan
    if meds is None: meds = np.nanmedian(X, axis=0)
    X[np.where(np.isnan(X))] = np.take(meds, np.where(np.isnan(X))[1])
    if lo_c is None: lo_c = np.percentile(X, 0.5, axis=0)
    if hi_c is None: hi_c = np.percentile(X, 99.5, axis=0)
    np.clip(X, lo_c, hi_c, out=X)
    if scaler is None: scaler = StandardScaler()
    X = (scaler.fit_transform(X) if fit else scaler.transform(X)).astype(np.float32)
    y = dfs["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    return X, y, scaler, meds, lo_c, hi_c

Xtr, ytr, sc, med, lo, hi = make_split(train_df, fit=True)
Xva, yva, _, _, _, _ = make_split(val_df, sc, meds=med, lo_c=lo, hi_c=hi)
Xte, yte, _, _, _, _ = make_split(test_df, sc, meds=med, lo_c=lo, hi_c=hi)

# ============================================================
# 5. CARGAR ENSEMBLE v3m (para comparacion — mismos scalers que v3p)
# ============================================================
class PolicyMLP_2L(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
                                      nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d/2))
        self.policy_head = nn.Linear(h2, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))

class PolicyMLP_3L(nn.Module):
    def __init__(self, i, h1, h2, h3, d):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
                                      nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d/2),
                                      nn.Linear(h2, h3), nn.ReLU())
        self.policy_head = nn.Linear(h3, 3)
    def forward(self, x): return self.policy_head(self.backbone(x))

print("\nCargando ensemble v3m para comparacion...")
ck_i = torch.load(V3I_PATH, map_location=DEVICE)
ck_l = torch.load(V3L_PATH, map_location=DEVICE)
ci = ck_i["config"]; cl = ck_l["config"]
m_vi = PolicyMLP_2L(17, ci["h1"], ci["h2"], ci["dropout"]).to(DEVICE)
m_vl = PolicyMLP_3L(20, cl["h1"], cl["h2"], cl["h3"], cl["dropout"]).to(DEVICE)
m_vi.load_state_dict(ck_i["state_dict"]); m_vi.eval()
m_vl.load_state_dict(ck_l["state_dict"]); m_vl.eval()

df_2023 = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df_2023 = df_2023.sort_values("timestamp").reset_index(drop=True)
df_2023 = df_2023[df_2023["timestamp"] >= "2023-01-01"].reset_index(drop=True)
N23 = len(df_2023)
close23 = df_2023["close"].to_numpy(); high23 = df_2023["high"].to_numpy()
low23 = df_2023["low"].to_numpy(); log_c23 = np.log(close23)
ret_1s23 = pd.Series(np.diff(log_c23, prepend=np.nan))
s_c23 = pd.Series(close23); s_h23 = pd.Series(high23); s_l23 = pd.Series(low23)
s_vol23 = pd.Series(df_2023["volume"].values); ts_dt23 = pd.to_datetime(df_2023["timestamp"])
feat23 = {}
for k in [1, 6, 12, 24, 48]:
    feat23[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c23[k:] - log_c23[:-k]]))
feat23["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c23[288:] - log_c23[:-288]]))
feat23["vol_12"] = ret_1s23.rolling(12, min_periods=12).std()
feat23["vol_48"] = ret_1s23.rolling(48, min_periods=48).std()
dp23 = s_c23.diff(); g23 = dp23.where(dp23 > 0, 0.0); lo23_s = (-dp23).where(dp23 < 0, 0.0)
ag23 = g23.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
al23_ = lo23_s.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
feat23["rsi_14"] = (100 - 100 / (1 + ag23 / al23_.replace(0, np.nan))) / 100.0
sma20_23 = s_c23.rolling(20, min_periods=20).mean(); std20_23 = s_c23.rolling(20, min_periods=20).std()
feat23["bb_pos"] = (s_c23 - sma20_23) / (2 * std20_23.replace(0, np.nan))
def cz23(s, w):
    mu = s.rolling(w, min_periods=w).mean(); sd = s.rolling(w, min_periods=w).std()
    return (s - mu) / sd.replace(0, np.nan)
feat23["vol_z50"] = cz23(s_vol23, 50)
s_delta23 = pd.Series(df_2023["delta"].values) if "delta" in df_2023.columns else pd.Series(np.zeros(N23))
feat23["delta_ratio"] = s_delta23 / s_vol23.replace(0, np.nan)
rm23 = s_h23.rolling(288, min_periods=288).max(); rmi23 = s_l23.rolling(288, min_periods=288).min()
feat23["price_pos_288"] = (s_c23 - rmi23) / (rm23 - rmi23).replace(0, np.nan)
hour23 = ts_dt23.dt.hour + ts_dt23.dt.minute / 60.0; dow23 = ts_dt23.dt.dayofweek.astype(float)
feat23["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour23 / 24))
feat23["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour23 / 24))
feat23["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow23 / 7))
feat23["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow23 / 7))
FC17 = list(feat23.keys())
feats23_df = pd.DataFrame(feat23)
df_full23 = pd.concat([df_2023[["timestamp", "close"]], feats23_df], axis=1)
fv23 = feats23_df.notna().all(axis=1).idxmax()
df_full23 = df_full23.iloc[fv23:].reset_index(drop=True)
ts23 = pd.to_datetime(df_full23["timestamp"])
val23_df   = df_full23[(ts23 > TRAIN_END) & (ts23 <= VAL_END)].reset_index(drop=True)
test23_df  = df_full23[ts23 > VAL_END].reset_index(drop=True)
train23_df = df_full23[ts23 <= TRAIN_END].reset_index(drop=True)
sc_v3i_mean  = np.array(ck_i["scaler_mean"]); sc_v3i_scale = np.array(ck_i["scaler_scale"])
lo_v3i = np.array(ck_i["clip_lo"]); hi_v3i = np.array(ck_i["clip_hi"]); med_v3i = np.array(ck_i["medians"])

def transform_v3i(dfs_df):
    X = dfs_df[FC17].values.astype(np.float64); X[np.isinf(X)] = np.nan
    nans = np.where(np.isnan(X)); X[nans] = np.take(med_v3i, nans[1])
    np.clip(X, lo_v3i, hi_v3i, out=X)
    return ((X - sc_v3i_mean) / sc_v3i_scale).astype(np.float32)

sc_v3l_mean  = np.array(ck_l["scaler_mean"]); sc_v3l_scale = np.array(ck_l["scaler_scale"])
lo_v3l = np.array(ck_l["clip_lo"]); hi_v3l = np.array(ck_l["clip_hi"]); med_v3l = np.array(ck_l["medians"])
FC20 = ck_l["feature_cols"]
feat23_20 = dict(feat23)
feat23_20["hl_range"] = (s_h23 - s_l23) / s_c23.replace(0, np.nan)
feat23_20["ret_96"]   = pd.Series(np.concatenate([[np.nan]*96,  log_c23[96:]  - log_c23[:-96]]))
feat23_20["ret_144"]  = pd.Series(np.concatenate([[np.nan]*144, log_c23[144:] - log_c23[:-144]]))
feats23_20_df = pd.DataFrame(feat23_20)
df_full23_20 = pd.concat([df_2023[["timestamp", "close"]], feats23_20_df], axis=1)
fv23_20 = feats23_20_df.notna().all(axis=1).idxmax()
df_full23_20 = df_full23_20.iloc[fv23_20:].reset_index(drop=True)
ts23_20 = pd.to_datetime(df_full23_20["timestamp"])
val23_20   = df_full23_20[(ts23_20 > TRAIN_END) & (ts23_20 <= VAL_END)].reset_index(drop=True)
test23_20  = df_full23_20[ts23_20 > VAL_END].reset_index(drop=True)

def transform_v3l(dfs_df):
    X = dfs_df[FC20].values.astype(np.float64); X[np.isinf(X)] = np.nan
    nans = np.where(np.isnan(X)); X[nans] = np.take(med_v3l, nans[1])
    np.clip(X, lo_v3l, hi_v3l, out=X)
    return ((X - sc_v3l_mean) / sc_v3l_scale).astype(np.float32)

Xva17_v3i = transform_v3i(val23_df); Xte17_v3i = transform_v3i(test23_df)
Xva20_v3l = transform_v3l(val23_20); Xte20_v3l = transform_v3l(test23_20)

def ensemble_probs_v3m(X17, X20, bs=1024):
    def fwd(m, X):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                out.append(torch.softmax(m(torch.tensor(X[i:i+bs], device=DEVICE)), dim=1).cpu())
        return torch.cat(out).numpy()
    return ENS_W * fwd(m_vi, X17) + (1 - ENS_W) * fwd(m_vl, X20)

ens_va = ensemble_probs_v3m(Xva17_v3i, Xva20_v3l)
ens_te = ensemble_probs_v3m(Xte17_v3i, Xte20_v3l)
print(f"  Ensemble v3m cargado: val={ens_va.shape}, test={ens_te.shape}")

# ============================================================
# 6. MODELO v3q
# ============================================================
model = PolicyMLP_2L(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo v3q: 17->{HIDDEN_1}->{HIDDEN_2}->3  ({n_params:,} params)")

# ============================================================
# 7. FASE IL
# ============================================================
print(f"\n{'='*60}")
print(f"FASE IL: {IL_EPOCHS} epocas, label_smooth={LABEL_SMOOTH}, X={X_THRESHOLD}")
print(f"{'='*60}")

counts = np.bincount(ytr)
print(f"Class counts: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}")

ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
dl_tr = DataLoader(ds_tr, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_val = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
                    batch_size=IL_BS, shuffle=False, num_workers=0)

il_optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
il_sched = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=IL_LR_MIN)

def smooth_ce_loss(logits, targets, eps):
    log_prob = F.log_softmax(logits, dim=1)
    nll = F.nll_loss(log_prob, targets)
    smooth = -log_prob.mean()
    return (1 - eps) * nll + eps * smooth

best_il_f1 = 0.0; best_il_state = None; il_hist = {"loss": [], "val_f1": []}

for ep in range(1, IL_EPOCHS + 1):
    model.train(); tl = 0.0; n_samp = 0
    for xb, yb in dl_tr:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        logits = model(xb)
        loss = smooth_ce_loss(logits, yb, LABEL_SMOOTH)
        il_optim.zero_grad(); loss.backward(); il_optim.step()
        tl += loss.item() * len(xb); n_samp += len(xb)
    il_sched.step()
    model.eval(); ap = []; ay = []
    with torch.no_grad():
        for xb, yb in dl_val:
            ap.append(model(xb.to(DEVICE)).argmax(1).cpu()); ay.append(yb)
    preds = torch.cat(ap).numpy(); true = torch.cat(ay).numpy()
    vf1 = f1_score(true, preds, average="macro")
    il_hist["loss"].append(tl / n_samp); il_hist["val_f1"].append(vf1)
    if vf1 > best_il_f1:
        best_il_f1 = vf1; best_il_state = copy.deepcopy(model.state_dict())
    if ep % 10 == 0:
        print(f"  IL ep{ep:3d}  loss={tl/n_samp:.4f}  val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR / "model_il.pt")
print(f"\nMejor IL val_f1={best_il_f1:.4f}")

# ============================================================
# 8. SIMULACION + SWEEP
# ============================================================
def get_probs(m, X, bs=1024):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(m(torch.tensor(X[i:i+bs], device=DEVICE)), dim=1).cpu())
    return torch.cat(out).numpy()

def simulate_pnl(acts, prices):
    eq = INITIAL_CAPITAL; pos = 0; ep_p = 0.0; nt = nw = 0
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    wins = []; losses = []
    for t, (a, price) in enumerate(zip(acts, prices)):
        des = 1 if a == "BUY" else (-1 if a == "SELL" else 0)
        if des != pos:
            if pos != 0:
                net = pos * (price - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net; nt += 1
                (wins if net > 0 else losses).append(net if net > 0 else -net)
                if net > 0: nw += 1
            if des != 0: ep_p = price
            pos = des
        curve[t] = eq
    if pos != 0:
        net = pos * (prices[-1] - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net; nt += 1
        (wins if net > 0 else losses).append(net if net > 0 else -net)
        if net > 0: nw += 1; curve[-1] = eq
    peak = np.maximum.accumulate(curve)
    aw = np.mean(wins) if wins else 0.0; al = np.mean(losses) if losses else 0.0
    pf = aw * len(wins) / (al * len(losses)) if losses and al > 0 else 0.0
    return {"pnl": eq - INITIAL_CAPITAL, "n_trades": nt,
            "win_rate": nw / nt * 100 if nt > 0 else 0,
            "max_dd": ((curve - peak) / (peak + 1e-9)).min() * 100,
            "curve": curve, "avg_win": aw, "avg_loss": -al, "profit_factor": pf}

def sweep_thresholds(probs, prices):
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0: preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        res[thr] = simulate_pnl(np.array([INV_MAP[p] for p in preds]), prices)
    return res

def select_threshold(results, criterion="pf"):
    best_thr = None; best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0: continue
        if criterion == "pnl": v = r["pnl"]
        elif criterion == "pf": v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr": v = r["win_rate"] if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        elif criterion == "freq_wr": v = (r["win_rate"] / 100) * (r["n_trades"] ** 0.4) if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        else: v = r["pnl"] * (r["win_rate"] / 100) * (r["n_trades"] ** 0.3) - max(0, -r["max_dd"] - 5) * 0.5 if r["n_trades"] >= 10 else -1e9
        if v > best_val: best_val = v; best_thr = thr
    return best_thr, best_val

# ============================================================
# 9. FASE RL
# ============================================================
model_ref = PolicyMLP_2L(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
model_ref.load_state_dict(best_il_state); model_ref.eval()
for p in model_ref.parameters(): p.requires_grad = False

X_train_t   = torch.tensor(Xtr, dtype=torch.float32)
prices_trn  = train_df["close"].values.astype(np.float64)
prices_val  = val_df["close"].values
prices_test = test_df["close"].values
n_train     = len(X_train_t)

fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train - N_FORWARD):
    fwd_ret_tr[t] = (prices_trn[t + N_FORWARD] - prices_trn[t]) / (prices_trn[t] + 1e-9)

ep_starts = list(range(0, n_train - RL_EPISODE_LEN - N_FORWARD, RL_EPISODE_LEN))

for p in model.backbone.parameters(): p.requires_grad = False
rl_params = [p for p in model.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in rl_params)

print(f"\n{'='*60}")
print(f"FASE RL: {n_trainable} params (solo policy_head), {RL_EPOCHS} epocas")
print(f"{'='*60}")

rl_optim = torch.optim.Adam(rl_params, lr=RL_LR_MAX)

def get_lr(ep):
    if ep <= WARMUP_EPOCHS: return 1e-5 + (RL_LR_MAX - 1e-5) * ep / WARMUP_EPOCHS
    t = (ep - WARMUP_EPOCHS) / (RL_EPOCHS - WARMUP_EPOCHS)
    return RL_LR_MIN + 0.5 * (RL_LR_MAX - RL_LR_MIN) * (1 + math.cos(math.pi * t))

def get_kl(ep):
    return KL_START + (KL_END - KL_START) * min(1.0, (ep - 1) / (RL_EPOCHS * 0.6))

baseline = 0.0
hist = {"return": [], "entropy": [], "hold_pct": [], "kl": [], "val_ckpts": []}
best_val_pnl = -1e9; best_ckpt_state = None; best_ckpt_epoch = 0

for ep in range(1, RL_EPOCHS + 1):
    lr_ep = get_lr(ep); kl_ep = get_kl(ep)
    for pg in rl_optim.param_groups: pg["lr"] = lr_ep

    model.train()
    ep_ret = []; ep_ent = []; ep_h = []; ep_kl = []
    starts = ep_starts.copy(); np.random.shuffle(starts)

    for ep_s in starts:
        xb = X_train_t[ep_s:ep_s + RL_EPISODE_LEN].to(DEVICE)
        fwd_rets = fwd_ret_tr[ep_s:ep_s + RL_EPISODE_LEN]
        logits = model(xb)
        dist = torch.distributions.Categorical(logits=logits)
        actions_t = dist.sample(); log_probs = dist.log_prob(actions_t); entropy = dist.entropy()

        with torch.no_grad():
            il_probs = F.softmax(model_ref(xb), dim=1)
        kl = F.kl_div(F.log_softmax(logits, dim=1), il_probs, reduction="batchmean")

        acts_np = actions_t.detach().cpu().numpy()
        rewards = np.zeros(RL_EPISODE_LEN, dtype=np.float32); position = 0
        for t in range(RL_EPISODE_LEN):
            a = acts_np[t]; desired = 1 if a == 2 else (-1 if a == 0 else 0)
            if desired != position: position = desired
            rewards[t] = position * fwd_rets[t] * REWARD_SCALE
        ep_h.append((acts_np == LABEL_MAP["HOLD"]).sum() / RL_EPISODE_LEN)

        G = np.zeros(RL_EPISODE_LEN, dtype=np.float32); running = 0.0
        for t in reversed(range(RL_EPISODE_LEN)):
            running = rewards[t] + GAMMA * running; G[t] = running

        baseline = (1 - BASELINE_ALPHA) * baseline + BASELINE_ALPHA * float(G.mean())
        G_t = torch.tensor(G, dtype=torch.float32, device=DEVICE)
        adv = G_t - baseline; adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        loss = -(log_probs * adv).mean() - ENTROPY_BETA * entropy.mean() + kl_ep * kl
        rl_optim.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(rl_params, GRAD_CLIP); rl_optim.step()

        ep_ret.append(float(G.mean())); ep_ent.append(float(entropy.mean().item()))
        ep_kl.append(float(kl.item()))

    mr = np.mean(ep_ret); me = np.mean(ep_ent); mh = np.mean(ep_h); mk = np.mean(ep_kl)
    hist["return"].append(mr); hist["entropy"].append(me)
    hist["hold_pct"].append(mh); hist["kl"].append(mk)

    if ep % CKPT_EVERY == 0 or ep == RL_EPOCHS:
        pv = get_probs(model, Xva)
        rv = sweep_thresholds(pv, prices_val)
        vthr, vpnl = select_threshold(rv, "pf")
        vr = rv[vthr] if vthr else {}
        hist["val_ckpts"].append((ep, vpnl, vthr))
        if vpnl > best_val_pnl:
            best_val_pnl = vpnl; best_ckpt_state = copy.deepcopy(model.state_dict()); best_ckpt_epoch = ep
            torch.save(best_ckpt_state, OUT_DIR / "model_rl_best.pt")
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}"
              f"  || VAL PF: thr={vthr} PnL=${vpnl:+.2f} WR={vr.get('win_rate',0):.0f}%")
    else:
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")

print(f"\nMejor checkpoint VAL (PF): ep{best_ckpt_epoch}, PnL=${best_val_pnl:+.2f}")
torch.save(model.state_dict(), OUT_DIR / "model_rl_last.pt")

# ============================================================
# 10. EVALUACION FINAL
# ============================================================
print("\n" + "="*60); print("EVALUACION FINAL v3q"); print("="*60)

def load_m(p_or_s):
    m = PolicyMLP_2L(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
    if isinstance(p_or_s, dict): m.load_state_dict(p_or_s)
    else: m.load_state_dict(torch.load(p_or_s, map_location=DEVICE))
    return m

m_il   = load_m(OUT_DIR / "model_il.pt")
m_best = load_m(best_ckpt_state) if best_ckpt_state is not None else load_m(OUT_DIR / "model_rl_best.pt")
m_last = load_m(OUT_DIR / "model_rl_last.pt")

exp_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO q] VAL ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}% N={exp_val['n_trades']}")
print(f"[EXPERTO q] TEST ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}% N={exp_test['n_trades']}")

all_res = {}
print(f"\n{'Modelo':<28} {'Crit':>4} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-"*88)

models_eval = [
    ("IL(v3q)", m_il),
    (f"BestVal(ep{best_ckpt_epoch})", m_best),
    ("LastEp", m_last),
]

for mname, m in models_eval:
    pv = get_probs(m, Xva); pt = get_probs(m, Xte)
    rv = sweep_thresholds(pv, prices_val)
    rt = sweep_thresholds(pt, prices_test)
    all_res[mname] = {"val": rv, "test": rt, "pv": pv, "pt": pt}
    for crit in ["pf", "freq_wr"]:
        vthr, _ = select_threshold(rv, crit)
        if vthr is None: continue
        vr_ = rv[vthr]; tr_ = rt[vthr]
        print(f"  {mname:<26} {crit:>8} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
              f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}")

# Ensemble con v3m
bm = f"BestVal(ep{best_ckpt_epoch})"
print(f"\n--- Ensemble v3q_best + v3m ---")
for ew in [0.3, 0.5, 0.7]:
    p_ens_va = ew * all_res[bm]["pv"] + (1 - ew) * ens_va
    p_ens_te = ew * all_res[bm]["pt"] + (1 - ew) * ens_te
    rv_e = sweep_thresholds(p_ens_va, prices_val)
    rt_e = sweep_thresholds(p_ens_te, prices_test)
    for crit in ["pf", "freq_wr"]:
        vthr, _ = select_threshold(rv_e, crit)
        if vthr is None: continue
        vr_ = rv_e[vthr]; tr_ = rt_e[vthr]
        print(f"  Ens v3q({ew:.1f})+v3m  {crit:>8}  thr={vthr:.3f}  "
              f"VAL ${vr_['pnl']:>+8,.2f}  TEST ${tr_['pnl']:>+8,.2f}  N={tr_['n_trades']:,}  WR={tr_['win_rate']:.1f}%  PF={tr_['profit_factor']:.2f}")

# Tabla completa de umbral vs métricas (mejor ensemble)
best_ew = 0.7
p_final_va = best_ew * all_res[bm]["pv"] + (1 - best_ew) * ens_va
p_final_te = best_ew * all_res[bm]["pt"] + (1 - best_ew) * ens_te
rv_f = sweep_thresholds(p_final_va, prices_val)
rt_f = sweep_thresholds(p_final_te, prices_test)
print(f"\n--- Curva umbral (Ens v3q(0.7)+v3m) en TEST ---")
print(f"{'Umbral':>8} {'N_trades':>9} {'WR':>7} {'PnL':>9} {'PF':>6}")
for thr in CONF_THRESHOLDS:
    if thr == 0.0: continue
    r = rt_f[thr]
    if r["n_trades"] == 0: continue
    print(f"  {thr:6.3f}  {r['n_trades']:>7,} {r['win_rate']:>7.1f}% {r['pnl']:>+9.2f} {r['profit_factor']:>6.2f}")

# Guardar modelo final
model.load_state_dict(best_ckpt_state if best_ckpt_state else torch.load(OUT_DIR / "model_rl_best.pt", map_location=DEVICE))
torch.save({
    "state_dict":   model.state_dict(),
    "feature_cols": FEATURE_COLS_17,
    "scaler_mean":  sc.mean_.tolist(),
    "scaler_scale": sc.scale_.tolist(),
    "clip_lo":      lo.tolist(),
    "clip_hi":      hi.tolist(),
    "medians":      med.tolist(),
    "label_map":    LABEL_MAP,
    "version":      "v3q",
    "config":       {"h1": HIDDEN_1, "h2": HIDDEN_2, "dropout": DROPOUT}
}, OUT_DIR / "model_final.pt")

# Guardar summary
vthr_final, _ = select_threshold(rv_f, "pf")
vthr_freq, _  = select_threshold(rv_f, "freq_wr")
summary = {
    "version": "3q",
    "x_threshold": X_THRESHOLD,
    "n_forward": N_FORWARD,
    "best_pf_thr": vthr_final,
    "best_pf_test": rt_f[vthr_final] if vthr_final else {},
    "best_freq_thr": vthr_freq,
    "best_freq_test": rt_f[vthr_freq] if vthr_freq else {},
    "best_ckpt_epoch": best_ckpt_epoch,
    "expert_test_pnl": exp_test["pnl"],
    "expert_test_n": exp_test["n_trades"],
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(f"\n✓ v3q guardado en {OUT_DIR}")
print(f"  PF criterion:   thr={vthr_final}  N={rt_f[vthr_final]['n_trades'] if vthr_final else 0}  WR={rt_f[vthr_final]['win_rate'] if vthr_final else 0:.1f}%")
print(f"  freq_wr crit:   thr={vthr_freq}   N={rt_f[vthr_freq]['n_trades'] if vthr_freq else 0}   WR={rt_f[vthr_freq]['win_rate'] if vthr_freq else 0:.1f}%")
