"""
Iteracion 3o: IL con anti-confusion loss + RL con backbone parcialmente descongelado

HALLAZGOS v3n:
  BestVal(ep20): WR=73.9%, PnL=+$9.96, N=23 (mejor WR limpio)
  Ens v3n(0.3)+v3m: WR=70.5%, PnL=+$14.11
  WR_sig=49.8% constante: el WR reward por paso NO mejora WR real

PROBLEMAS v3n:
  1. Destilacion crea modelo HOLD-pesado (modelo de teacher muy conservador)
  2. Solo 99 params entrenables en RL (policy_head) -> capacidad muy limitada
  3. WR_BONUS/WR_PEN por paso demasiado ruidosos

ESTRATEGIA v3o:
  1. IL DESDE CERO con:
     - Cross-entropy ponderada (upweight BUY/SELL)
     - Penalizacion anti-confusion: extra penalizacion por predecir BUY cuando truth=SELL
     - 60 epocas con cosine LR
  2. RL con MAS PARAMETROS ENTRENABLES:
     - Descongelar backbone capa 3 (Linear 64->32) + policy_head
     - ~2,200 params trainables (vs 99 en v3n)
  3. REWARD WR-DIRECTO MEJORADO:
     - WR_BONUS=0.6, WR_PEN=0.4 (mas fuerte)
     - Al final de cada episodio: bonus proporcional a (WR_ep - 0.5)
  4. THRESHOLD: evaluar criterio PF y WR por separado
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
# 0. CONFIG
# ============================================================

CSV_PATH  = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR   = Path("imitation_results/v3o")
V3I_PATH  = Path("imitation_results/v3i/model_final.pt")
V3L_PATH  = Path("imitation_results/v3l/model_final.pt")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0090
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

HIDDEN_1 = 128; HIDDEN_2 = 64; HIDDEN_3 = 32; DROPOUT = 0.25
ENS_W    = 0.8   # peso v3i en ensemble v3m

# IL
IL_LR_MAX    = 3e-4
IL_LR_MIN    = 5e-5
IL_EPOCHS    = 60
IL_BS        = 512
CONF_LAMBDA  = 0.3   # peso de la penalizacion anti-confusion

# RL
RL_LR_MAX     = 2e-4
RL_LR_MIN     = 1e-5
RL_EPOCHS     = 100
KL_START      = 0.001
KL_END        = 0.008
WARMUP_EPOCHS = 5
CKPT_EVERY    = 10
BASELINE_ALPHA= 0.05
ENTROPY_BETA  = 0.015

RL_EPISODE_LEN   = 512
GAMMA            = 0.99
GRAD_CLIP        = 0.5
REWARD_SCALE     = 50.0
WR_BONUS         = 0.6   # bonus por acertar direccion (por paso)
WR_PEN           = 0.4   # penalizacion por fallar direccion (por paso)
EPISODE_WR_SCALE = 2.0   # bonus/penalizacion de nivel episodio por WR

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
MIN_TRADES_PF   = 20

CONF_THRESHOLDS = (
    [0.0]
    + [round(t,2)  for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t,3)  for t in np.arange(0.60, 0.855, 0.005).tolist()]
)

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ============================================================
# 1-2. CARGA + EXPERTO
# ============================================================

print("\nCargando CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= "2023-01-01"].reset_index(drop=True)
N  = len(df)

print(f"Experto (N={N_FORWARD}, X={X_THRESHOLD*100:.2f}%)...")
close=df["close"].to_numpy(); high=df["high"].to_numpy(); low=df["low"].to_numpy()
action=np.full(N,"HOLD",dtype=object)
for t in range(N-N_FORWARD):
    c=close[t]; u,l=c*(1+X_THRESHOLD),c*(1-X_THRESHOLD)
    fh=high[t+1:t+1+N_FORWARD]; fl=low[t+1:t+1+N_FORWARD]
    fu=np.where(fh>=u)[0]; fd=np.where(fl<=l)[0]
    fu=fu[0] if len(fu)>0 else N_FORWARD+1; fd=fd[0] if len(fd)>0 else N_FORWARD+1
    if fu<fd: action[t]="BUY"
    elif fd<fu: action[t]="SELL"
df["action_expert"]=action


# ============================================================
# 3. FEATURES (20)
# ============================================================

print("Construyendo 20 features...")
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
feat["hl_range"] =((s_h-s_l)/s_c.replace(0,np.nan))
feat["ret_96"]   =pd.Series(np.concatenate([[np.nan]*96,  log_c[96:]-log_c[:-96]]))
feat["ret_144"]  =pd.Series(np.concatenate([[np.nan]*144, log_c[144:]-log_c[:-144]]))

FEATURE_COLS_20=list(feat.keys())
FEATURE_COLS_17=FEATURE_COLS_20[:17]
feats_df=pd.DataFrame(feat)
df_full=pd.concat([df[["timestamp","close","action_expert"]],feats_df],axis=1)
first_valid=feats_df.notna().all(axis=1).idxmax()
df_full=df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(df_full):,} filas validas")


# ============================================================
# 4. SPLIT + SANITIZACION
# ============================================================

ts=pd.to_datetime(df_full["timestamp"])
train_df=df_full[ts<=TRAIN_END].reset_index(drop=True)
val_df  =df_full[(ts>TRAIN_END)&(ts<=VAL_END)].reset_index(drop=True)
test_df =df_full[ts>VAL_END].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

LABEL_MAP={"SELL":0,"HOLD":1,"BUY":2}; INV_MAP={v:k for k,v in LABEL_MAP.items()}

def make_split(dfs, feat_cols, scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    X=dfs[feat_cols].values.astype(np.float64); X[np.isinf(X)]=np.nan
    if meds is None: meds=np.nanmedian(X,axis=0)
    X[np.where(np.isnan(X))]=np.take(meds,np.where(np.isnan(X))[1])
    if lo_c is None: lo_c=np.percentile(X,0.5,axis=0)
    if hi_c is None: hi_c=np.percentile(X,99.5,axis=0)
    np.clip(X,lo_c,hi_c,out=X)
    if scaler is None: scaler=StandardScaler()
    X=(scaler.fit_transform(X) if fit else scaler.transform(X)).astype(np.float32)
    y=dfs["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    return X, y, scaler, meds, lo_c, hi_c

Xtr20,ytr,sc20,m20,lo20,hi20=make_split(train_df,FEATURE_COLS_20,fit=True)
Xva20,yva,_,_,_,_=make_split(val_df,  FEATURE_COLS_20,sc20,meds=m20,lo_c=lo20,hi_c=hi20)
Xte20,yte,_,_,_,_=make_split(test_df, FEATURE_COLS_20,sc20,meds=m20,lo_c=lo20,hi_c=hi20)

Xtr17,_,sc17,m17,lo17,hi17=make_split(train_df,FEATURE_COLS_17,fit=True)
Xva17,_,_,_,_,_=make_split(val_df,  FEATURE_COLS_17,sc17,meds=m17,lo_c=lo17,hi_c=hi17)
Xte17,_,_,_,_,_=make_split(test_df, FEATURE_COLS_17,sc17,meds=m17,lo_c=lo17,hi_c=hi17)


# ============================================================
# 5. MODELOS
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


# ============================================================
# 6. CARGAR ENSEMBLE v3m (para evaluacion y comparacion)
# ============================================================

ck_i=torch.load(V3I_PATH,map_location=DEVICE); ck_l=torch.load(V3L_PATH,map_location=DEVICE)
ci=ck_i["config"]; cl=ck_l["config"]
m_i=PolicyMLP_2L(17,ci["h1"],ci["h2"],ci["dropout"]).to(DEVICE)
m_l=PolicyMLP_3L(20,cl["h1"],cl["h2"],cl["h3"],cl["dropout"]).to(DEVICE)
m_i.load_state_dict(ck_i["state_dict"]); m_i.eval()
m_l.load_state_dict(ck_l["state_dict"]); m_l.eval()
print(f"\nEnsemble v3m cargado: v3i({sum(p.numel() for p in m_i.parameters()):,}) + v3l({sum(p.numel() for p in m_l.parameters()):,})")

def ensemble_probs(X17, X20, bs=1024):
    def fwd(m,X):
        out=[]
        with torch.no_grad():
            for i in range(0,len(X),bs):
                out.append(torch.softmax(m(torch.tensor(X[i:i+bs],device=DEVICE)),dim=1).cpu())
        return torch.cat(out).numpy()
    return ENS_W*fwd(m_i,X17) + (1-ENS_W)*fwd(m_l,X20)

ens_va = ensemble_probs(Xva17, Xva20)
ens_te = ensemble_probs(Xte17, Xte20)


# ============================================================
# 7. FASE IL CON ANTI-CONFUSION LOSS
# ============================================================

model = PolicyMLP_3L(20, HIDDEN_1, HIDDEN_2, HIDDEN_3, DROPOUT).to(DEVICE)
print(f"\nModelo v3o: {sum(p.numel() for p in model.parameters()):,} params")

# Class weights: upweight BUY/SELL
counts = np.bincount(ytr)
cw = torch.tensor(len(ytr)/(3*counts), dtype=torch.float32).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=cw)

print(f"\n{'='*60}")
print(f"FASE IL: {IL_EPOCHS} epocas, anti-confusion lambda={CONF_LAMBDA}")
print(f"Class counts: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}")
print(f"Weights:      SELL={cw[0]:.3f}  HOLD={cw[1]:.3f}  BUY={cw[2]:.3f}")
print(f"{'='*60}")

ds_tr = TensorDataset(torch.from_numpy(Xtr20), torch.from_numpy(ytr))
dl_tr = DataLoader(ds_tr, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_val= DataLoader(TensorDataset(torch.from_numpy(Xva20), torch.from_numpy(yva)),
                   batch_size=IL_BS, shuffle=False, num_workers=0)

il_optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
il_sched = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=IL_LR_MIN)

best_il_f1=0.0; best_il_state=None; il_hist={"loss":[],"val_f1":[]}

for ep in range(1, IL_EPOCHS+1):
    model.train(); tl=0.0; n_samp=0
    for xb, yb in dl_tr:
        xb=xb.to(DEVICE); yb=yb.to(DEVICE)
        logits=model(xb)
        # Standard weighted cross-entropy
        loss = criterion(logits, yb)
        # Anti-confusion penalty: penaliza predecir direccion opuesta
        probs = F.softmax(logits, dim=1)
        buy_mask  = (yb == LABEL_MAP["BUY"])
        sell_mask = (yb == LABEL_MAP["SELL"])
        confusion = 0.0
        if buy_mask.sum() > 0 and sell_mask.sum() > 0:
            # Prob de SELL cuando truth=BUY + prob de BUY cuando truth=SELL
            confusion = probs[buy_mask, LABEL_MAP["SELL"]].mean() + \
                        probs[sell_mask, LABEL_MAP["BUY"]].mean()
        total_loss = loss + CONF_LAMBDA * confusion
        il_optim.zero_grad(); total_loss.backward(); il_optim.step()
        tl += total_loss.item()*len(xb); n_samp += len(xb)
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
    if ep%10==0:
        print(f"  IL ep{ep:3d}  loss={tl/n_samp:.4f}  val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR/"model_il.pt")
print(f"\nMejor IL val_f1={best_il_f1:.4f}")
print(classification_report(true, preds, target_names=["SELL","HOLD","BUY"]))

# Referencia congelada para KL en RL
model_ref=PolicyMLP_3L(20,HIDDEN_1,HIDDEN_2,HIDDEN_3,DROPOUT).to(DEVICE)
model_ref.load_state_dict(best_il_state)
model_ref.eval()
for p in model_ref.parameters(): p.requires_grad=False


# ============================================================
# 8. UTILS BACKTEST
# ============================================================

def get_probs_20(m, X, bs=1024):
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
        if criterion=="pnl":
            v=r["pnl"]
        elif criterion=="pf":
            v=r["profit_factor"] if r["n_trades"]>=MIN_TRADES_PF else -1e9
        elif criterion=="wr":
            # Maximizar WR donde PnL>0 y N>=15
            v=r["win_rate"] if (r["n_trades"]>=15 and r["pnl"]>0) else -1e9
        else:
            v=r["pnl"]*(r["win_rate"]/100)*(r["n_trades"]**0.3)-max(0,-r["max_dd"]-5)*0.5 if r["n_trades"]>=10 else -1e9
        if v>best_val: best_val=v; best_thr=thr
    return best_thr, best_val


# ============================================================
# 9. FASE RL CON BACKBONE PARCIAL + WR REWARD MEJORADO
# ============================================================

X_train_t = torch.tensor(Xtr20, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values
prices_test= test_df["close"].values
n_train    = len(X_train_t)

fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t]=(prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)

ep_starts=list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))

# Congelar capas 0-5 del backbone (primeras 2 capas lineales)
# backbone = [Lin(20,128), ReLU, Dropout, Lin(128,64), ReLU, Dropout, Lin(64,32), ReLU]
# indices:       0          1      2        3            4      5        6           7
# Congelar: 0-5 (primeras 2 lineales + activaciones)
# Entrenar: 6,7 (ultima capa lineal 64->32 + ReLU) + policy_head
for i, module in enumerate(model.backbone):
    if i < 6:
        for p in module.parameters(): p.requires_grad=False

rl_params=[p for p in model.parameters() if p.requires_grad]
n_trainable=sum(p.numel() for p in rl_params)

print(f"\n{'='*60}")
print(f"FASE RL: {n_trainable} params entrenables (backbone[-1]+head), {RL_EPOCHS} epocas")
print(f"Reward = pos*ret*{REWARD_SCALE} + {WR_BONUS}*acertar - {WR_PEN}*fallar + ep_WR*{EPISODE_WR_SCALE}")
print(f"{'='*60}")

rl_optim=torch.optim.Adam(rl_params, lr=RL_LR_MAX)

def get_lr(ep):
    if ep<=WARMUP_EPOCHS: return 1e-5+(RL_LR_MAX-1e-5)*ep/WARMUP_EPOCHS
    t=(ep-WARMUP_EPOCHS)/(RL_EPOCHS-WARMUP_EPOCHS)
    return RL_LR_MIN+0.5*(RL_LR_MAX-RL_LR_MIN)*(1+math.cos(math.pi*t))

def get_kl(ep):
    return KL_START+(KL_END-KL_START)*min(1.0,(ep-1)/(RL_EPOCHS*0.6))

baseline=0.0
hist={"return":[],"entropy":[],"hold_pct":[],"kl":[],"wr_signal":[],"val_ckpts":[]}
best_val_pnl=-1e9; best_ckpt_state=None; best_ckpt_epoch=0

for ep in range(1, RL_EPOCHS+1):
    lr_ep=get_lr(ep); kl_ep=get_kl(ep)
    for pg in rl_optim.param_groups: pg["lr"]=lr_ep

    model.train()
    ep_ret=[]; ep_ent=[]; ep_h=[]; ep_kl=[]; ep_wr_sig=[]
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
        n_correct=0; n_directional=0
        for t in range(RL_EPISODE_LEN):
            a=acts_np[t]; desired=1 if a==2 else (-1 if a==0 else 0)
            if desired!=position: position=desired
            base_r=position*fwd_rets[t]*REWARD_SCALE
            if position!=0:
                n_directional+=1
                if position*fwd_rets[t]>0:
                    wr_r=WR_BONUS; n_correct+=1
                else:
                    wr_r=-WR_PEN
                rewards[t]=base_r+wr_r
            else:
                rewards[t]=base_r

        # Bonus/penalizacion de nivel episodio basado en WR del episodio
        if n_directional > 0:
            ep_wr = n_correct / n_directional
            # Bonus positivo si WR > 50%, negativo si WR < 50%
            rewards[-1] += (ep_wr - 0.5) * EPISODE_WR_SCALE

        ep_h.append((acts_np==LABEL_MAP["HOLD"]).sum()/RL_EPISODE_LEN)
        ep_wr_sig.append(n_correct/max(n_directional,1))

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

    mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h)
    mk=np.mean(ep_kl); mw=np.mean(ep_wr_sig)
    hist["return"].append(mr); hist["entropy"].append(me)
    hist["hold_pct"].append(mh); hist["kl"].append(mk); hist["wr_signal"].append(mw)

    if ep%CKPT_EVERY==0 or ep==RL_EPOCHS:
        pv=get_probs_20(model,Xva20)
        rv=sweep_thresholds(pv,prices_val)
        vthr,vpnl=select_threshold(rv,"pf")
        vr=rv[vthr] if vthr else {}
        hist["val_ckpts"].append((ep,vpnl,vthr))
        if vpnl>best_val_pnl:
            best_val_pnl=vpnl; best_ckpt_state=copy.deepcopy(model.state_dict()); best_ckpt_epoch=ep
            torch.save(best_ckpt_state, OUT_DIR/"model_rl_best.pt")
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}  WR_sig={mw*100:.1f}%"
              f"  || VAL PF: thr={vthr} PnL=${vpnl:+.2f} WR={vr.get('win_rate',0):.0f}%")
    else:
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}  WR_sig={mw*100:.1f}%")

print(f"\nMejor checkpoint VAL (PF): ep{best_ckpt_epoch}, PnL=${best_val_pnl:+.2f}")
torch.save(model.state_dict(), OUT_DIR/"model_rl_last.pt")


# ============================================================
# 10. EVALUACION FINAL
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL"); print("="*60)

def load_m(p_or_s):
    m=PolicyMLP_3L(20,HIDDEN_1,HIDDEN_2,HIDDEN_3,DROPOUT).to(DEVICE)
    if isinstance(p_or_s,dict): m.load_state_dict(p_or_s)
    else: m.load_state_dict(torch.load(p_or_s,map_location=DEVICE))
    return m

m_il   = load_m(OUT_DIR/"model_il.pt")
m_best = load_m(best_ckpt_state) if best_ckpt_state is not None else load_m(OUT_DIR/"model_rl_best.pt")
m_last = load_m(OUT_DIR/"model_rl_last.pt")

exp_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO] VAL ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}%  "
      f"TEST ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}%")

all_res={}
print(f"\n{'Modelo':<28} {'Crit':>4} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-"*88)

models_eval=[
    ("IL(v3o)",             m_il),
    (f"BestVal(ep{best_ckpt_epoch})", m_best),
    ("LastEp",              m_last),
]

for mname, m in models_eval:
    pv=get_probs_20(m,Xva20); pt=get_probs_20(m,Xte20)
    rv=sweep_thresholds(pv,prices_val)
    rt=sweep_thresholds(pt,prices_test)
    all_res[mname]={"val":rv,"test":rt,"pv":pv,"pt":pt}
    for crit in ["pf","wr"]:
        vthr,_=select_threshold(rv,crit)
        vr_=rv[vthr]; tr_=rt[vthr]
        print(f"  {mname:<26} {crit:>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
              f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}")

# Ensemble v3o_best + v3m (ensemble original)
bm = f"BestVal(ep{best_ckpt_epoch})"
for ew in [0.3, 0.5, 0.7]:
    p_ens_va = ew*all_res[bm]["pv"] + (1-ew)*ens_va
    p_ens_te = ew*all_res[bm]["pt"] + (1-ew)*ens_te
    rv_e=sweep_thresholds(p_ens_va,prices_val)
    rt_e=sweep_thresholds(p_ens_te,prices_test)
    for crit in ["pf","wr"]:
        vthr,_=select_threshold(rv_e,crit)
        vr_=rv_e[vthr]; tr_=rt_e[vthr]
        mname=f"Ens v3o({ew})+v3m"
        if crit=="pf":
            all_res[mname]={"val":rv_e,"test":rt_e,"pv":p_ens_va,"pt":p_ens_te}
        print(f"  {mname:<26} {crit:>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
              f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}")

print(f"\n--- Upper bound (thr en TEST) ---")
for mname,d in all_res.items():
    bt,_=select_threshold(d["test"],"pf")
    tr=d["test"][bt]
    print(f"  {mname:<28} thr={bt:.3f}  ${tr['pnl']:>+8,.2f}  N={tr['n_trades']:,}  WR={tr['win_rate']:.1f}%  PF={tr['profit_factor']:.2f}")


# ============================================================
# 11. TABLA DETALLADA — mejor modelo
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

axes[0,1].plot(hist["return"],color="darkorange",marker="o",markersize=2,label="return")
ax2=axes[0,1].twinx()
ax2.plot(hist["wr_signal"],color="green",ls="--",alpha=0.7,label="WR_signal")
axes[0,1].set_title("RL: Return + WR signal"); axes[0,1].grid(alpha=0.3)

ckpt_ep=[x[0] for x in hist["val_ckpts"]]; ckpt_pnl=[x[1] for x in hist["val_ckpts"]]
axes[0,2].plot(ckpt_ep,ckpt_pnl,color="royalblue",marker="s",markersize=5)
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
axes[1,1].axhline(50,color="red",ls="--",alpha=0.4); axes[1,1].set_title("WinRate VAL vs TEST (mejor modelo)")
axes[1,1].legend(); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(thrs_p,[rv_best[t]["pnl"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,2].plot(thrs_p,[rt_best[t]["pnl"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,2].axhline(0,color="black"); axes[1,2].set_title("PnL VAL vs TEST")
axes[1,2].legend(); axes[1,2].grid(alpha=0.3)

plt.suptitle(f"v3o — IL anti-confusion + RL backbone parcial (WR_bonus={WR_BONUS}, ep_WR={EPISODE_WR_SCALE})")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png",dpi=110)

summary={
    "version":"3o",
    "best_wr_strategy":  best_wr_row[0],
    "best_wr_test":      float(best_wr_row[5]),
    "best_wr_pnl":       float(best_wr_row[3]),
    "best_pnl_strategy": best_pnl_row[0],
    "best_pnl_test":     float(best_pnl_row[3]),
    "best_pnl_wr":       float(best_pnl_row[5]),
    "best_ckpt_epoch":   best_ckpt_epoch,
    "expert_test_pnl":   float(exp_test["pnl"]),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)
torch.save({"state_dict":best_ckpt_state if best_ckpt_state else model.state_dict(),
            "feature_cols":FEATURE_COLS_20,
            "scaler_mean":sc20.mean_.tolist(),"scaler_scale":sc20.scale_.tolist(),
            "clip_lo":lo20.tolist(),"clip_hi":hi20.tolist(),"medians":m20.tolist(),
            "label_map":LABEL_MAP,"version":"3o",
            "config":{"h1":HIDDEN_1,"h2":HIDDEN_2,"h3":HIDDEN_3,"dropout":DROPOUT}},
           OUT_DIR/"model_final.pt")

print(f"\n{'='*60}"); print("RESUMEN FINAL v3o"); print(f"{'='*60}")
print(f"  Mejor WR  ({best_wr_row[0]}): WR={best_wr_row[5]:.1f}%  PnL=${best_wr_row[3]:+.2f}  N={best_wr_row[4]}")
print(f"  Mejor PnL ({best_pnl_row[0]}): PnL=${best_pnl_row[3]:+.2f}  WR={best_pnl_row[5]:.1f}%  N={best_pnl_row[4]}")
print(f"  Experto: ${exp_test['pnl']:+,.2f}  WR={exp_test['win_rate']:.1f}%")
print("\nListo.")
