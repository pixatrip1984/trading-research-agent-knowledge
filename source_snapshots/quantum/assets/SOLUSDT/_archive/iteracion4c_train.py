"""
Iteracion 4c: IL semisuave con RL opcional

Hallazgo de v4b:
  La mejora importante aparece en el checkpoint post-IL. La RL, al menos en la
  receta actual, degrada con frecuencia la senal operable.

Hipotesis v4c:
  Consolidar la IL semisuave como base principal y tratar RL como una fase
  opcional, no obligatoria.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json, math, copy
import os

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
# 0. CONFIG
# ============================================================

BASE_DIR  = Path(__file__).parent
CSV_PATH  = BASE_DIR / "SOLUSDT_5min_full.csv"
OUT_DIR   = BASE_DIR / "imitation_results" / "v4c"
V3I_PATH  = BASE_DIR / "imitation_results" / "v3i" / "model_final.pt"
V3L_PATH  = BASE_DIR / "imitation_results" / "v3l" / "model_final.pt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0090
DATA_START  = "2022-01-01"   # antes: 2023-01-01 — 30% mas datos
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

# Arquitectura: MAS ANCHA que v3i (128->64) pero mismas 2 capas
HIDDEN_1 = 256; HIDDEN_2 = 128; DROPOUT = 0.25

ENS_W = 0.8  # peso v3i en ensemble v3m (para comparacion)

# IL
IL_LR_MAX   = 3e-4
IL_LR_MIN   = 5e-5
IL_EPOCHS   = int(os.getenv("IL_EPOCHS", "60"))
IL_BS       = 512
LABEL_SMOOTH= 0.03
SOFT_TAU    = 7.0
AMBIG_TAU   = 3.0
AMBIG_DECISION_GAP = 5
DIR_HARD_MAIN = 0.92
DIR_SOFT_MAIN = 0.78
HOLD_HARD_MAIN = 0.90
HOLD_BASE   = 0.04
HOLD_AMBIG  = 0.18
DIR_W_MIN   = 1.15
DIR_W_MAX   = 2.30
HOLD_W_MIN  = 0.70
HOLD_W_MAX  = 1.00
MARGIN_LAMBDA = 0.18
MARGIN_TARGET = 0.28

# RL (identico a v3i: backbone congelado, solo policy_head)
RL_LR_MAX     = 2e-4
RL_LR_MIN     = 1e-5
RL_EPOCHS     = int(os.getenv("RL_EPOCHS", "0"))
KL_START      = 0.001
KL_END        = 0.01
WARMUP_EPOCHS = 5
CKPT_EVERY    = int(os.getenv("CKPT_EVERY", "10"))
BASELINE_ALPHA= 0.05
ENTROPY_BETA  = 0.015

RL_EPISODE_LEN = 512
GAMMA          = 0.99
GRAD_CLIP      = 0.5
REWARD_SCALE   = 50.0
PRINT_EVERY    = int(os.getenv("PRINT_EVERY", "10"))

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
MIN_TRADES_PF   = 20

CONF_THRESHOLDS = (
    [0.0]
    + [round(t,2)  for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t,3)  for t in np.arange(0.60, 0.905, 0.005).tolist()]
)

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ============================================================
# 1-2. CARGA + EXPERTO
# ============================================================

print(f"\nCargando CSV (desde {DATA_START})...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
N  = len(df)
print(f"  {N:,} filas totales")

print(f"Experto semisuave (N={N_FORWARD}, X={X_THRESHOLD*100:.2f}%)...")
close=df["close"].to_numpy(); high=df["high"].to_numpy(); low=df["low"].to_numpy()
action=np.full(N,"HOLD",dtype=object)
soft_targets=np.zeros((N,3),dtype=np.float32)
expert_weight=np.ones(N,dtype=np.float32)
for t in range(N-N_FORWARD):
    c=close[t]; u,l=c*(1+X_THRESHOLD),c*(1-X_THRESHOLD)
    fh=high[t+1:t+1+N_FORWARD]; fl=low[t+1:t+1+N_FORWARD]
    fu=np.where(fh>=u)[0]; fd=np.where(fl<=l)[0]
    hit_up = len(fu)>0
    hit_dn = len(fd)>0
    fu=fu[0] if hit_up else N_FORWARD+1
    fd=fd[0] if hit_dn else N_FORWARD+1
    if fu<fd:
        action[t]="BUY"
    elif fd<fu:
        action[t]="SELL"

    s_up = math.exp(-(fu+1)/SOFT_TAU) if hit_up else 0.0
    s_dn = math.exp(-(fd+1)/SOFT_TAU) if hit_dn else 0.0
    gap = abs(fu - fd)
    is_ambiguous = hit_up and hit_dn and gap <= AMBIG_DECISION_GAP
    if hit_up and hit_dn:
        hold_raw = HOLD_BASE + HOLD_AMBIG * math.exp(-abs(fu-fd)/AMBIG_TAU)
    elif not hit_up and not hit_dn:
        hold_raw = 1.0
    else:
        hold_raw = HOLD_BASE

    if action[t] == "BUY":
        if is_ambiguous:
            raw = np.array([0.08 + 0.18 * (s_dn / max(s_up + s_dn, 1e-6)), 0.14 + hold_raw, DIR_SOFT_MAIN], dtype=np.float32)
        else:
            raw = np.array([0.03, 0.05 + 0.04 * hold_raw, DIR_HARD_MAIN], dtype=np.float32)
    elif action[t] == "SELL":
        if is_ambiguous:
            raw = np.array([DIR_SOFT_MAIN, 0.14 + hold_raw, 0.08 + 0.18 * (s_up / max(s_up + s_dn, 1e-6))], dtype=np.float32)
        else:
            raw = np.array([DIR_HARD_MAIN, 0.05 + 0.04 * hold_raw, 0.03], dtype=np.float32)
    else:
        if hit_up or hit_dn:
            raw = np.array([0.14 * (s_dn > 0), HOLD_HARD_MAIN, 0.14 * (s_up > 0)], dtype=np.float32)
        else:
            raw = np.array([0.05, HOLD_HARD_MAIN, 0.05], dtype=np.float32)
    if raw.sum() == 0:
        raw[:] = np.array([0.05, 0.90, 0.05], dtype=np.float32)
    probs = raw / raw.sum()
    soft_targets[t] = probs

    if action[t] == "HOLD":
        hold_conf = probs[1] - max(probs[0], probs[2])
        expert_weight[t] = HOLD_W_MIN + (HOLD_W_MAX - HOLD_W_MIN) * max(hold_conf, 0.0)
    else:
        lead = 1.0 - min(fu, fd) / N_FORWARD
        margin = abs(s_up - s_dn)
        decisiveness = min(1.0, 0.50 * lead + 0.30 * margin + 0.20 * (0.0 if is_ambiguous else 1.0))
        expert_weight[t] = DIR_W_MIN + (DIR_W_MAX - DIR_W_MIN) * decisiveness
df["action_expert"]=action
df["exp_p_sell"] = soft_targets[:, 0]
df["exp_p_hold"] = soft_targets[:, 1]
df["exp_p_buy"]  = soft_targets[:, 2]
df["expert_weight"] = expert_weight


# ============================================================
# 3. FEATURES (17 — mismas que v3i)
# ============================================================

print("Construyendo 17 features...")
ts_dt=pd.to_datetime(df["timestamp"])
s_c=pd.Series(df["close"].values); log_c=np.log(df["close"].values)
ret_1s=pd.Series(np.diff(log_c,prepend=np.nan))
s_h=pd.Series(df["high"].values); s_l=pd.Series(df["low"].values)
s_vol=pd.Series(df["volume"].values)

feat={}
for k in [1,6,12,24,48]:
    feat[f"ret_{k}"]=pd.Series(np.concatenate([[np.nan]*k, log_c[k:]-log_c[:-k]]))
feat["ret_288"]=pd.Series(np.concatenate([[np.nan]*288, log_c[288:]-log_c[:-288]]))
feat["vol_12"]=ret_1s.rolling(12,min_periods=12).std()
feat["vol_48"]=ret_1s.rolling(48,min_periods=48).std()
dp=s_c.diff(); g=dp.where(dp>0,0.0); lo=(-dp).where(dp<0,0.0)
ag=g.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
al_=lo.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
feat["rsi_14"]=(100-100/(1+ag/al_.replace(0,np.nan)))/100.0
sma20=s_c.rolling(20,min_periods=20).mean(); std20=s_c.rolling(20,min_periods=20).std()
feat["bb_pos"]=(s_c-sma20)/(2*std20.replace(0,np.nan))
def cz(s,w):
    mu=s.rolling(w,min_periods=w).mean(); sd=s.rolling(w,min_periods=w).std()
    return (s-mu)/sd.replace(0,np.nan)
feat["vol_z50"]=cz(s_vol,50)
s_delta=pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
feat["delta_ratio"]=s_delta/s_vol.replace(0,np.nan)
rm=s_h.rolling(288,min_periods=288).max(); rmi=s_l.rolling(288,min_periods=288).min()
feat["price_pos_288"]=(s_c-rmi)/(rm-rmi).replace(0,np.nan)
hour=ts_dt.dt.hour+ts_dt.dt.minute/60.0; dow=ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"]=pd.Series(np.sin(2*np.pi*hour/24))
feat["hour_cos"]=pd.Series(np.cos(2*np.pi*hour/24))
feat["dow_sin"]=pd.Series(np.sin(2*np.pi*dow/7))
feat["dow_cos"]=pd.Series(np.cos(2*np.pi*dow/7))

FEATURE_COLS_17=list(feat.keys())  # exactamente las 17 de v3i
feats_df=pd.DataFrame(feat)
df_full=pd.concat([
    df[["timestamp","close","action_expert","exp_p_sell","exp_p_hold","exp_p_buy","expert_weight"]],
    feats_df
],axis=1)
first_valid=feats_df.notna().all(axis=1).idxmax()
df_full=df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(df_full):,} filas validas")


# ============================================================
# 4. SPLIT
# ============================================================

ts=pd.to_datetime(df_full["timestamp"])
train_df=df_full[ts<=TRAIN_END].reset_index(drop=True)
val_df  =df_full[(ts>TRAIN_END)&(ts<=VAL_END)].reset_index(drop=True)
test_df =df_full[ts>VAL_END].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

LABEL_MAP={"SELL":0,"HOLD":1,"BUY":2}; INV_MAP={v:k for k,v in LABEL_MAP.items()}

def make_split(dfs, scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    X=dfs[FEATURE_COLS_17].values.astype(np.float64); X[np.isinf(X)]=np.nan
    if meds is None: meds=np.nanmedian(X,axis=0)
    X[np.where(np.isnan(X))]=np.take(meds,np.where(np.isnan(X))[1])
    if lo_c is None: lo_c=np.percentile(X,0.5,axis=0)
    if hi_c is None: hi_c=np.percentile(X,99.5,axis=0)
    np.clip(X,lo_c,hi_c,out=X)
    if scaler is None: scaler=StandardScaler()
    X=(scaler.fit_transform(X) if fit else scaler.transform(X)).astype(np.float32)
    y=dfs["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    soft=dfs[["exp_p_sell","exp_p_hold","exp_p_buy"]].values.astype(np.float32)
    w=dfs["expert_weight"].values.astype(np.float32)
    return X, y, soft, w, scaler, meds, lo_c, hi_c

Xtr,ytr,soft_tr,w_tr,sc,med,lo,hi=make_split(train_df,fit=True)
Xva,yva,soft_va,w_va,_,_,_,_=make_split(val_df,sc,meds=med,lo_c=lo,hi_c=hi)
Xte,yte,soft_te,w_te,_,_,_,_=make_split(test_df,sc,meds=med,lo_c=lo,hi_c=hi)


# ============================================================
# 5. CARGAR ENSEMBLE v3m (para comparacion)
# ============================================================

class PolicyMLP_2L(nn.Module):
    def __init__(self,i,h1,h2,d):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(i,h1),nn.ReLU(),nn.Dropout(d),
                                    nn.Linear(h1,h2),nn.ReLU(),nn.Dropout(d/2))
        self.policy_head=nn.Linear(h2,3)
    def forward(self,x): return self.policy_head(self.backbone(x))

class PolicyMLP_3L(nn.Module):
    def __init__(self,i,h1,h2,h3,d):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(i,h1),nn.ReLU(),nn.Dropout(d),
                                    nn.Linear(h1,h2),nn.ReLU(),nn.Dropout(d/2),
                                    nn.Linear(h2,h3),nn.ReLU())
        self.policy_head=nn.Linear(h3,3)
    def forward(self,x): return self.policy_head(self.backbone(x))

# Scaler para v3i (17 features, datos desde 2023)
print("\nCargando ensemble v3m para comparacion...")
ck_i=torch.load(V3I_PATH,map_location=DEVICE); ck_l=torch.load(V3L_PATH,map_location=DEVICE)
ci=ck_i["config"]; cl=ck_l["config"]
m_vi=PolicyMLP_2L(17,ci["h1"],ci["h2"],ci["dropout"]).to(DEVICE)
m_vl=PolicyMLP_3L(20,cl["h1"],cl["h2"],cl["h3"],cl["dropout"]).to(DEVICE)
m_vi.load_state_dict(ck_i["state_dict"]); m_vi.eval()
m_vl.load_state_dict(ck_l["state_dict"]); m_vl.eval()

# Para v3i/v3l necesitamos los scalers originales
# Reconstruir scaler v3i con datos 2023+
df_2023 = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df_2023 = df_2023.sort_values("timestamp").reset_index(drop=True)
df_2023 = df_2023[df_2023["timestamp"] >= "2023-01-01"].reset_index(drop=True)
N23 = len(df_2023)
# Rebuild features for v3i scaler
close23=df_2023["close"].to_numpy(); high23=df_2023["high"].to_numpy(); low23=df_2023["low"].to_numpy()
log_c23=np.log(close23); ret_1s23=pd.Series(np.diff(log_c23,prepend=np.nan))
s_c23=pd.Series(close23); s_h23=pd.Series(high23); s_l23=pd.Series(low23)
s_vol23=pd.Series(df_2023["volume"].values)
ts_dt23=pd.to_datetime(df_2023["timestamp"])
feat23={}
for k in [1,6,12,24,48]:
    feat23[f"ret_{k}"]=pd.Series(np.concatenate([[np.nan]*k, log_c23[k:]-log_c23[:-k]]))
feat23["ret_288"]=pd.Series(np.concatenate([[np.nan]*288, log_c23[288:]-log_c23[:-288]]))
feat23["vol_12"]=ret_1s23.rolling(12,min_periods=12).std()
feat23["vol_48"]=ret_1s23.rolling(48,min_periods=48).std()
dp23=s_c23.diff(); g23=dp23.where(dp23>0,0.0); lo23_s=(-dp23).where(dp23<0,0.0)
ag23=g23.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
al23_=lo23_s.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
feat23["rsi_14"]=(100-100/(1+ag23/al23_.replace(0,np.nan)))/100.0
sma20_23=s_c23.rolling(20,min_periods=20).mean(); std20_23=s_c23.rolling(20,min_periods=20).std()
feat23["bb_pos"]=(s_c23-sma20_23)/(2*std20_23.replace(0,np.nan))
def cz23(s,w):
    mu=s.rolling(w,min_periods=w).mean(); sd=s.rolling(w,min_periods=w).std()
    return (s-mu)/sd.replace(0,np.nan)
feat23["vol_z50"]=cz23(s_vol23,50)
s_delta23=pd.Series(df_2023["delta"].values) if "delta" in df_2023.columns else pd.Series(np.zeros(N23))
feat23["delta_ratio"]=s_delta23/s_vol23.replace(0,np.nan)
rm23=s_h23.rolling(288,min_periods=288).max(); rmi23=s_l23.rolling(288,min_periods=288).min()
feat23["price_pos_288"]=(s_c23-rmi23)/(rm23-rmi23).replace(0,np.nan)
hour23=ts_dt23.dt.hour+ts_dt23.dt.minute/60.0; dow23=ts_dt23.dt.dayofweek.astype(float)
feat23["hour_sin"]=pd.Series(np.sin(2*np.pi*hour23/24))
feat23["hour_cos"]=pd.Series(np.cos(2*np.pi*hour23/24))
feat23["dow_sin"]=pd.Series(np.sin(2*np.pi*dow23/7))
feat23["dow_cos"]=pd.Series(np.cos(2*np.pi*dow23/7))
FC17 = list(feat23.keys())
feats23_df=pd.DataFrame(feat23)
df_full23=pd.concat([df_2023[["timestamp","close"]],feats23_df],axis=1)
fv23=feats23_df.notna().all(axis=1).idxmax()
df_full23=df_full23.iloc[fv23:].reset_index(drop=True)
ts23=pd.to_datetime(df_full23["timestamp"])
# Usar los mismos splits de val/test
val23_df  =df_full23[(ts23>TRAIN_END)&(ts23<=VAL_END)].reset_index(drop=True)
test23_df =df_full23[ts23>VAL_END].reset_index(drop=True)
train23_df=df_full23[ts23<=TRAIN_END].reset_index(drop=True)
# Usar scaler cargado del modelo v3i
sc_v3i_mean = np.array(ck_i["scaler_mean"])
sc_v3i_scale= np.array(ck_i["scaler_scale"])
lo_v3i = np.array(ck_i["clip_lo"])
hi_v3i = np.array(ck_i["clip_hi"])
med_v3i= np.array(ck_i["medians"])

def transform_v3i(dfs_df):
    X=dfs_df[FC17].values.astype(np.float64); X[np.isinf(X)]=np.nan
    nans=np.where(np.isnan(X)); X[nans]=np.take(med_v3i,nans[1])
    np.clip(X,lo_v3i,hi_v3i,out=X)
    return ((X-sc_v3i_mean)/sc_v3i_scale).astype(np.float32)

# Para v3l (20 features) — usar scaler del modelo
sc_v3l_mean = np.array(ck_l["scaler_mean"])
sc_v3l_scale= np.array(ck_l["scaler_scale"])
lo_v3l = np.array(ck_l["clip_lo"])
hi_v3l = np.array(ck_l["clip_hi"])
med_v3l= np.array(ck_l["medians"])
FC20 = ck_l["feature_cols"]

# Build 20 features for val/test
feat23_20=dict(feat23)  # already have 17
feat23_20["hl_range"]=((s_h23-s_l23)/s_c23.replace(0,np.nan))
feat23_20["ret_96"]  =pd.Series(np.concatenate([[np.nan]*96,  log_c23[96:]-log_c23[:-96]]))
feat23_20["ret_144"] =pd.Series(np.concatenate([[np.nan]*144, log_c23[144:]-log_c23[:-144]]))
feats23_20_df=pd.DataFrame(feat23_20)
df_full23_20=pd.concat([df_2023[["timestamp","close"]],feats23_20_df],axis=1)
fv23_20=feats23_20_df.notna().all(axis=1).idxmax()
df_full23_20=df_full23_20.iloc[fv23_20:].reset_index(drop=True)
ts23_20=pd.to_datetime(df_full23_20["timestamp"])
val23_20  =df_full23_20[(ts23_20>TRAIN_END)&(ts23_20<=VAL_END)].reset_index(drop=True)
test23_20 =df_full23_20[ts23_20>VAL_END].reset_index(drop=True)

def transform_v3l(dfs_df):
    X=dfs_df[FC20].values.astype(np.float64); X[np.isinf(X)]=np.nan
    nans=np.where(np.isnan(X)); X[nans]=np.take(med_v3l,nans[1])
    np.clip(X,lo_v3l,hi_v3l,out=X)
    return ((X-sc_v3l_mean)/sc_v3l_scale).astype(np.float32)

Xva17_v3i = transform_v3i(val23_df)
Xte17_v3i = transform_v3i(test23_df)
Xva20_v3l = transform_v3l(val23_20)
Xte20_v3l = transform_v3l(test23_20)

def ensemble_probs_v3m(X17, X20, bs=1024):
    def fwd(m,X):
        out=[]
        with torch.no_grad():
            for i in range(0,len(X),bs):
                out.append(torch.softmax(m(torch.tensor(X[i:i+bs],device=DEVICE)),dim=1).cpu())
        return torch.cat(out).numpy()
    return ENS_W*fwd(m_vi,X17) + (1-ENS_W)*fwd(m_vl,X20)

ens_va = ensemble_probs_v3m(Xva17_v3i, Xva20_v3l)
ens_te = ensemble_probs_v3m(Xte17_v3i, Xte20_v3l)
print(f"  Ensemble v3m cargado: val={ens_va.shape}, test={ens_te.shape}")


# ============================================================
# 6. MODELO v4a (2L ancho: 256->128)
# ============================================================

model = PolicyMLP_2L(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo v4c: 17->{HIDDEN_1}->{HIDDEN_2}->3  ({n_params:,} params)")
print(f"  vs v3i: 17->128->64->3 ({17*128+128 + 128*64+64 + 64*3+3:,} params)")


# ============================================================
# 7. FASE IL CON EXPERTO SUAVE
# ============================================================

print(f"\n{'='*60}")
print(f"FASE IL: {IL_EPOCHS} epocas, semisoft_targets + label_smooth={LABEL_SMOOTH}")
print(f"{'='*60}")

counts = np.bincount(ytr)
print(f"Class counts: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}")

ds_tr = TensorDataset(
    torch.from_numpy(Xtr),
    torch.from_numpy(ytr),
    torch.from_numpy(soft_tr),
    torch.from_numpy(w_tr),
)
dl_tr = DataLoader(ds_tr, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_val= DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
                   batch_size=IL_BS, shuffle=False, num_workers=0)

il_optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
il_sched = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=IL_LR_MIN)

n_classes = 3

def soft_ce_loss(logits, soft_targets, sample_w, eps):
    """Cross-entropy contra target suave + peso por muestra."""
    log_prob = F.log_softmax(logits, dim=1)
    tgt = (1 - eps) * soft_targets + eps / soft_targets.shape[1]
    ce = -(tgt * log_prob).sum(dim=1)
    return (ce * sample_w).sum() / sample_w.sum()

def margin_regularizer(logits, hard_targets, sample_w):
    probs = F.softmax(logits, dim=1)
    top2 = torch.topk(probs, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    dir_mask = (hard_targets != LABEL_MAP["HOLD"]).float()
    w = torch.clamp((sample_w - DIR_W_MIN) / max(DIR_W_MAX - DIR_W_MIN, 1e-6), 0.0, 1.0)
    penalty = F.relu(MARGIN_TARGET * w - margin)
    denom = torch.clamp((dir_mask * torch.clamp(sample_w, min=1.0)).sum(), min=1.0)
    return (penalty * dir_mask * torch.clamp(sample_w, min=1.0)).sum() / denom

best_il_f1=0.0; best_il_state=None; il_hist={"loss":[],"val_f1":[]}

for ep in range(1, IL_EPOCHS+1):
    model.train(); tl=0.0; n_samp=0
    for xb, yb, sb, wb in dl_tr:
        xb=xb.to(DEVICE); yb=yb.to(DEVICE); sb=sb.to(DEVICE); wb=wb.to(DEVICE)
        logits=model(xb)
        loss = soft_ce_loss(logits, sb, wb, LABEL_SMOOTH) + MARGIN_LAMBDA * margin_regularizer(logits, yb, wb)
        il_optim.zero_grad(); loss.backward(); il_optim.step()
        tl += loss.item()*len(xb); n_samp += len(xb)
    il_sched.step()

    model.eval(); ap=[]; ay=[]
    with torch.no_grad():
        for xb,yb in dl_val:
            ap.append(model(xb.to(DEVICE)).argmax(1).cpu()); ay.append(yb)
    preds=torch.cat(ap).numpy(); true=torch.cat(ay).numpy()
    vf1=f1_score(true,preds,average="macro")
    il_hist["loss"].append(tl/n_samp); il_hist["val_f1"].append(vf1)
    if vf1>best_il_f1:
        best_il_f1=vf1; best_il_state=copy.deepcopy(model.state_dict())
    if ep % PRINT_EVERY == 0 or ep == 1:
        print(f"  IL ep{ep:3d}  loss={tl/n_samp:.4f}  val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR/"model_il.pt")
print(f"\nMejor IL val_f1={best_il_f1:.4f}")
print(classification_report(true, preds, target_names=["SELL","HOLD","BUY"]))

model_ref=PolicyMLP_2L(17,HIDDEN_1,HIDDEN_2,DROPOUT).to(DEVICE)
model_ref.load_state_dict(best_il_state)
model_ref.eval()
for p in model_ref.parameters(): p.requires_grad=False


# ============================================================
# 8. UTILS BACKTEST
# ============================================================

def get_probs(m, X, bs=1024):
    m.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(X),bs):
            out.append(torch.softmax(m(torch.tensor(X[i:i+bs],device=DEVICE)),dim=1).cpu())
    return torch.cat(out).numpy()

def simulate_pnl(acts, prices):
    eq=INITIAL_CAPITAL; pos=0; ep_p=0.0; nt=nw=0
    curve=np.full(len(prices),INITIAL_CAPITAL,dtype=np.float64)
    wins=[]; losses=[]
    for t,(a,price) in enumerate(zip(acts,prices)):
        des=1 if a=="BUY" else (-1 if a=="SELL" else 0)
        if des!=pos:
            if pos!=0:
                net=pos*(price-ep_p)/ep_p*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
                eq+=net; nt+=1
                (wins if net>0 else losses).append(net if net>0 else -net)
                if net>0: nw+=1
            if des!=0: ep_p=price
            pos=des
        curve[t]=eq
    if pos!=0:
        net=pos*(prices[-1]-ep_p)/ep_p*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
        eq+=net; nt+=1
        (wins if net>0 else losses).append(net if net>0 else -net)
        if net>0: nw+=1; curve[-1]=eq
    peak=np.maximum.accumulate(curve)
    aw=np.mean(wins) if wins else 0.0; al=np.mean(losses) if losses else 0.0
    pf=aw*len(wins)/(al*len(losses)) if losses and al>0 else 0.0
    return {"pnl":eq-INITIAL_CAPITAL,"n_trades":nt,
            "win_rate":nw/nt*100 if nt>0 else 0,
            "max_dd":((curve-peak)/(peak+1e-9)).min()*100,
            "curve":curve,"avg_win":aw,"avg_loss":-al,"profit_factor":pf}

def sweep_thresholds(probs, prices):
    res={}
    for thr in CONF_THRESHOLDS:
        preds=probs.argmax(1)
        if thr>0: preds=np.where(probs.max(1)<thr, LABEL_MAP["HOLD"], preds)
        res[thr]=simulate_pnl(np.array([INV_MAP[p] for p in preds]), prices)
    return res

def select_threshold(results, criterion="pf"):
    best_thr=None; best_val=-np.inf
    for thr,r in results.items():
        if thr==0.0: continue
        if criterion=="pnl": v=r["pnl"]
        elif criterion=="pf": v=r["profit_factor"] if r["n_trades"]>=MIN_TRADES_PF else -1e9
        elif criterion=="wr": v=r["win_rate"] if (r["n_trades"]>=15 and r["pnl"]>0) else -1e9
        else: v=r["pnl"]*(r["win_rate"]/100)*(r["n_trades"]**0.3)-max(0,-r["max_dd"]-5)*0.5 if r["n_trades"]>=10 else -1e9
        if v>best_val: best_val=v; best_thr=thr
    return best_thr, best_val


# ============================================================
# 9. FASE RL (identica a v3i: solo policy_head)
# ============================================================

X_train_t  = torch.tensor(Xtr, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values
prices_test= test_df["close"].values
n_train    = len(X_train_t)

fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t]=(prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)

ep_starts=list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))

# Congelar TODA la backbone — igual que v3i
for p in model.backbone.parameters(): p.requires_grad=False
rl_params=[p for p in model.parameters() if p.requires_grad]
n_trainable=sum(p.numel() for p in rl_params)

hist={"return":[],"entropy":[],"hold_pct":[],"kl":[],"val_ckpts":[]}
best_val_pnl=-1e9; best_ckpt_state=None; best_ckpt_epoch=0

if RL_EPOCHS > 0:
    print(f"\n{'='*60}")
    print(f"FASE RL: {n_trainable} params (solo policy_head), {RL_EPOCHS} epocas")
    print(f"{'='*60}")

    rl_optim=torch.optim.Adam(rl_params, lr=RL_LR_MAX)

    def get_lr(ep):
        if ep<=WARMUP_EPOCHS: return 1e-5+(RL_LR_MAX-1e-5)*ep/WARMUP_EPOCHS
        t=(ep-WARMUP_EPOCHS)/(RL_EPOCHS-WARMUP_EPOCHS)
        return RL_LR_MIN+0.5*(RL_LR_MAX-RL_LR_MIN)*(1+math.cos(math.pi*t))

    def get_kl(ep):
        return KL_START+(KL_END-KL_START)*min(1.0,(ep-1)/(RL_EPOCHS*0.6))

    baseline=0.0

    for ep in range(1, RL_EPOCHS+1):
        lr_ep=get_lr(ep); kl_ep=get_kl(ep)
        for pg in rl_optim.param_groups: pg["lr"]=lr_ep

        model.train()
        ep_ret=[]; ep_ent=[]; ep_h=[]; ep_kl=[]
        starts=ep_starts.copy(); np.random.shuffle(starts)

        for ep_s in starts:
            xb=X_train_t[ep_s:ep_s+RL_EPISODE_LEN].to(DEVICE)
            fwd_rets=fwd_ret_tr[ep_s:ep_s+RL_EPISODE_LEN]

            logits=model(xb)
            dist=torch.distributions.Categorical(logits=logits)
            actions_t=dist.sample(); log_probs=dist.log_prob(actions_t); entropy=dist.entropy()

            with torch.no_grad():
                il_probs=F.softmax(model_ref(xb),dim=1)
            kl=F.kl_div(F.log_softmax(logits,dim=1), il_probs, reduction="batchmean")

            acts_np=actions_t.detach().cpu().numpy()
            rewards=np.zeros(RL_EPISODE_LEN,dtype=np.float32); position=0
            for t in range(RL_EPISODE_LEN):
                a=acts_np[t]; desired=1 if a==2 else (-1 if a==0 else 0)
                if desired!=position: position=desired
                rewards[t]=position*fwd_rets[t]*REWARD_SCALE
            ep_h.append((acts_np==LABEL_MAP["HOLD"]).sum()/RL_EPISODE_LEN)

            G=np.zeros(RL_EPISODE_LEN,dtype=np.float32); running=0.0
            for t in reversed(range(RL_EPISODE_LEN)):
                running=rewards[t]+GAMMA*running; G[t]=running

            baseline=(1-BASELINE_ALPHA)*baseline+BASELINE_ALPHA*float(G.mean())
            G_t=torch.tensor(G,dtype=torch.float32,device=DEVICE)
            adv=G_t-baseline; adv=(adv-adv.mean())/(adv.std()+1e-8)

            loss=-(log_probs*adv).mean()-ENTROPY_BETA*entropy.mean()+kl_ep*kl
            rl_optim.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(rl_params,GRAD_CLIP); rl_optim.step()

            ep_ret.append(float(G.mean()))
            ep_ent.append(float(entropy.mean().item()))
            ep_kl.append(float(kl.item()))

        mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h); mk=np.mean(ep_kl)
        hist["return"].append(mr); hist["entropy"].append(me)
        hist["hold_pct"].append(mh); hist["kl"].append(mk)

        if ep%CKPT_EVERY==0 or ep==RL_EPOCHS:
            pv=get_probs(model,Xva)
            rv=sweep_thresholds(pv,prices_val)
            vthr,vpnl=select_threshold(rv,"pf")
            vr=rv[vthr] if vthr else {}
            hist["val_ckpts"].append((ep,vpnl,vthr))
            if vpnl>best_val_pnl:
                best_val_pnl=vpnl; best_ckpt_state=copy.deepcopy(model.state_dict()); best_ckpt_epoch=ep
                torch.save(best_ckpt_state, OUT_DIR/"model_rl_best.pt")
            print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}"
                  f"  || VAL PF: thr={vthr} PnL=${vpnl:+.2f} WR={vr.get('win_rate',0):.0f}%")
        else:
            print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")

    print(f"\nMejor checkpoint VAL (PF): ep{best_ckpt_epoch}, PnL=${best_val_pnl:+.2f}")
    torch.save(model.state_dict(), OUT_DIR/"model_rl_last.pt")
else:
    print(f"\n{'='*60}")
    print("FASE RL omitida (RL_EPOCHS=0)")
    print(f"{'='*60}")


# ============================================================
# 10. EVALUACION FINAL
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL"); print("="*60)

def load_m(p_or_s):
    m=PolicyMLP_2L(17,HIDDEN_1,HIDDEN_2,DROPOUT).to(DEVICE)
    if isinstance(p_or_s,dict): m.load_state_dict(p_or_s)
    else: m.load_state_dict(torch.load(p_or_s,map_location=DEVICE))
    return m

m_il   = load_m(OUT_DIR/"model_il.pt")
if RL_EPOCHS > 0:
    m_best = load_m(best_ckpt_state) if best_ckpt_state is not None else load_m(OUT_DIR/"model_rl_best.pt")
    m_last = load_m(OUT_DIR/"model_rl_last.pt")
else:
    m_best = m_il
    m_last = m_il

exp_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO] VAL ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}%  "
      f"TEST ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}%")

all_res={}
print(f"\n{'Modelo':<28} {'Crit':>4} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-"*88)

models_eval=[("IL(v4c)", m_il)]
if RL_EPOCHS > 0:
    models_eval += [
        (f"BestVal(ep{best_ckpt_epoch})", m_best),
        ("LastEp", m_last),
    ]

for mname, m in models_eval:
    pv=get_probs(m,Xva); pt=get_probs(m,Xte)
    rv=sweep_thresholds(pv,prices_val)
    rt=sweep_thresholds(pt,prices_test)
    all_res[mname]={"val":rv,"test":rt,"pv":pv,"pt":pt}
    for crit in ["pf","wr"]:
        vthr,_=select_threshold(rv,crit)
        vr_=rv[vthr]; tr_=rt[vthr]
        print(f"  {mname:<26} {crit:>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
              f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}")

# Ensemble fuente + v3m
bm = "IL(v4c)" if RL_EPOCHS <= 0 else f"BestVal(ep{best_ckpt_epoch})"
for ew in [0.3, 0.5, 0.7]:
    p_ens_va = ew*all_res[bm]["pv"] + (1-ew)*ens_va
    p_ens_te = ew*all_res[bm]["pt"] + (1-ew)*ens_te
    rv_e=sweep_thresholds(p_ens_va,prices_val)
    rt_e=sweep_thresholds(p_ens_te,prices_test)
    mname=f"Ens v4c({ew})+v3m"
    all_res[mname]={"val":rv_e,"test":rt_e,"pv":p_ens_va,"pt":p_ens_te}
    for crit in ["pf","wr"]:
        vthr,_=select_threshold(rv_e,crit)
        vr_=rv_e[vthr]; tr_=rt_e[vthr]
        print(f"  {mname:<26} {crit:>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
              f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}")

print(f"\n--- Upper bound (thr en TEST) ---")
for mname,d in all_res.items():
    bt,_=select_threshold(d["test"],"pf")
    tr=d["test"][bt]
    print(f"  {mname:<28} thr={bt:.3f}  ${tr['pnl']:>+8,.2f}  N={tr['n_trades']:,}  WR={tr['win_rate']:.1f}%  PF={tr['profit_factor']:.2f}")


# ============================================================
# 11. TABLA DETALLADA
# ============================================================

rows=[]
for mname,d in all_res.items():
    vthr,_=select_threshold(d["val"],"pf")
    tr=d["test"][vthr]
    rows.append((mname,vthr,d["val"][vthr]["pnl"],tr["pnl"],tr["n_trades"],tr["win_rate"],tr["profit_factor"],tr["curve"]))

valid_rows=[r for r in rows if r[3]>0 and r[4]>0]
if not valid_rows: valid_rows=rows

best_wr_row=max(valid_rows, key=lambda r: r[5])
best_pnl_row=max(valid_rows, key=lambda r: r[3])

print(f"\n{'='*60}")
print(f"DETALLE: {best_wr_row[0]} (mejor WR con PnL>0)")
print(f"{'='*60}")
d_best=all_res[best_wr_row[0]]
rv=d_best["val"]; rt=d_best["test"]
print(f"{'Thr':>7}  {'VAL N':>7} {'VAL WR':>7} {'VAL PF':>6} {'VAL PnL':>10}   {'TST N':>7} {'TST WR':>7} {'TST PF':>6} {'TST PnL':>10}")
for thr in CONF_THRESHOLDS:
    vr_=rv[thr]; tr_=rt[thr]
    if vr_["n_trades"]==0 and tr_["n_trades"]==0: continue
    print(f"  {thr:6.3f}  {vr_['n_trades']:>6,} {vr_['win_rate']:>6.1f}% {vr_['profit_factor']:>5.2f}{'*' if vr_['pnl']>0 else ' '}"
          f" ${vr_['pnl']:>+8,.2f}   {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% "
          f"{tr_['profit_factor']:>5.2f}{'*' if tr_['pnl']>0 else ' '} ${tr_['pnl']:>+8,.2f}")


# ============================================================
# 12. PLOTS
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))

axes[0,0].plot(il_hist["val_f1"],color="royalblue",label="IL f1")
axes[0,0].set_title("IL: val_f1"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)

if hist["return"]:
    axes[0,1].plot(hist["return"],color="darkorange",marker="o",markersize=2)
axes[0,1].set_title("RL: Return"); axes[0,1].grid(alpha=0.3)

ckpt_ep=[x[0] for x in hist["val_ckpts"]]; ckpt_pnl=[x[1] for x in hist["val_ckpts"]]
if ckpt_ep:
    axes[0,2].plot(ckpt_ep,ckpt_pnl,color="royalblue",marker="s",markersize=5)
if best_ckpt_epoch:
    axes[0,2].axvline(best_ckpt_epoch,color="red",ls="--",alpha=0.7,label=f"ep{best_ckpt_epoch}")
axes[0,2].axhline(0,color="black",ls="--",alpha=0.3)
axes[0,2].set_title("Val PF-PnL por checkpoint"); axes[0,2].legend(); axes[0,2].grid(alpha=0.3)

axes[1,0].plot(test_df["timestamp"],exp_test["curve"],label=f"Experto ${exp_test['pnl']:+,.0f}",color="green",lw=1,alpha=0.6)
colors_list=["gray","darkorange","royalblue","purple","red","brown"]
for i,r in enumerate(rows[:5]):
    axes[1,0].plot(test_df["timestamp"],r[7],label=f"{r[0]} ${r[3]:+,.0f}(WR={r[5]:.0f}%)",lw=1,color=colors_list[i%len(colors_list)])
axes[1,0].axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.3)
axes[1,0].set_title("Equity TEST"); axes[1,0].legend(fontsize=6); axes[1,0].grid(alpha=0.3)

thrs_p=[t for t in CONF_THRESHOLDS if t>0]
rt_best=d_best["test"]; rv_best=d_best["val"]
axes[1,1].plot(thrs_p,[rv_best[t]["win_rate"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,1].plot(thrs_p,[rt_best[t]["win_rate"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,1].axhline(50,color="red",ls="--",alpha=0.4); axes[1,1].set_title("WinRate VAL vs TEST")
axes[1,1].legend(); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(thrs_p,[rv_best[t]["pnl"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,2].plot(thrs_p,[rt_best[t]["pnl"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,2].axhline(0,color="black"); axes[1,2].set_title("PnL VAL vs TEST")
axes[1,2].legend(); axes[1,2].grid(alpha=0.3)

plt.suptitle(f"v4c — experto semisuave | DATA 2022+ | 17feat | 256->128 | RL optional")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png",dpi=110)

summary={
    "version":"4c",
    "best_wr_strategy":  best_wr_row[0],
    "best_wr_test":      float(best_wr_row[5]),
    "best_wr_pnl":       float(best_wr_row[3]),
    "best_pnl_strategy": best_pnl_row[0],
    "best_pnl_test":     float(best_pnl_row[3]),
    "best_pnl_wr":       float(best_pnl_row[5]),
    "best_ckpt_epoch":   best_ckpt_epoch,
    "rl_epochs":         RL_EPOCHS,
    "expert_test_pnl":   float(exp_test["pnl"]),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)
torch.save({"state_dict": best_ckpt_state if best_ckpt_state else best_il_state,
            "feature_cols": FEATURE_COLS_17,
            "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
            "clip_lo": lo.tolist(), "clip_hi": hi.tolist(), "medians": med.tolist(),
            "label_map": LABEL_MAP, "version": "4c",
            "config": {"h1": HIDDEN_1, "h2": HIDDEN_2, "dropout": DROPOUT}},
           OUT_DIR/"model_final.pt")

print(f"\n{'='*60}"); print("RESUMEN FINAL v4c"); print(f"{'='*60}")
print(f"  Mejor WR  ({best_wr_row[0]}): WR={best_wr_row[5]:.1f}%  PnL=${best_wr_row[3]:+.2f}  N={best_wr_row[4]}")
print(f"  Mejor PnL ({best_pnl_row[0]}): PnL=${best_pnl_row[3]:+.2f}  WR={best_pnl_row[5]:.1f}%  N={best_pnl_row[4]}")
print(f"  Experto: ${exp_test['pnl']:+,.2f}  WR={exp_test['win_rate']:.1f}%")
print("\nListo.")
