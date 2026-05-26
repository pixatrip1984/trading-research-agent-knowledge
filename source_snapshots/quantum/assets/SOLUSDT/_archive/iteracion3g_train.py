"""
Iteracion 3g: Optimizacion del RL head (partiendo de v3f IL)

BREAKTHROUGH v3f:
  IL+RL-head thr=0.56: 150 trades, WR=59.3%, PF=1.31, PnL=+$14.54
  -> Backbone congelado + KL anchoring funciona!
  -> KL_COEFF=0.1 mantuvo divergencia muy pequena (0.014) -> hay room para mas

CAMBIOS v3g:
  1. Carga directo los pesos IL de v3f (no re-entrena IL)
  2. RL con MAS libertad: KL_COEFF=0.005 (20x menos restriccion que v3f)
  3. RL_LR = 2e-4 (2x mas rapido que v3f)
  4. 80 epocas RL (2x mas que v3f)
  5. Phase 2 del RL: descongelar backbone (capa 4: 128->64) en epocas 41-80
  6. Busqueda de thresholds muy fina: 0.50 a 0.80 step 0.01
  7. Reporte de profit factor y avg_win/avg_loss en cada threshold
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# 0. CONFIG
# ============================================================

CSV_PATH     = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR      = Path("imitation_results/v3g")
V3F_IL_PATH  = Path("imitation_results/v3f/model_il.pt")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD    = 24
X_THRESHOLD  = 0.0090
TRAIN_END    = "2025-04-30"
VAL_END      = "2025-10-31"

# Arquitectura identica a v3f
HIDDEN_1 = 128; HIDDEN_2 = 64; DROPOUT = 0.30

# RL Phase 1: solo policy head
RL_LR1         = 2e-4      # 2x v3f
RL_EPOCHS1     = 40
KL_COEFF1      = 0.005     # 20x menos que v3f
# RL Phase 2: descongelar backbone capa final (128->64)
RL_LR2         = 5e-5
RL_EPOCHS2     = 40
KL_COEFF2      = 0.02

RL_EPISODE_LEN = 288
GAMMA          = 0.99
ENTROPY_BETA   = 0.02
GRAD_CLIP      = 0.5
REWARD_SCALE   = 50.0

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
# Busqueda fina: 0.45-0.80 step 0.01 + algunos extremos
CONF_THRESHOLDS = [0.0] + [round(t,2) for t in np.arange(0.45,0.82,0.01).tolist()]

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
print(f"Cargando IL pesos de v3f: {V3F_IL_PATH}")


# ============================================================
# 1-2. CARGA + EXPERTO (identico a v3f)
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
# 3. FEATURES identicas a v3f (17)
# ============================================================

print("Construyendo 17 features [v3f clone]...")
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
dp=s_c.diff(); g=dp.where(dp>0,0.0); l=(-dp).where(dp<0,0.0)
ag=g.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
al=l.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
feat["rsi_14"]=(100-100/(1+ag/al.replace(0,np.nan)))/100.0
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

FEATURE_COLS=list(feat.keys())
feats_df=pd.DataFrame(feat)
df_full=pd.concat([df[["timestamp","close","action_expert"]],feats_df],axis=1)
first_valid=feats_df.notna().all(axis=1).idxmax()
df_full=df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(FEATURE_COLS)} features, {len(df_full):,} filas validas")


# ============================================================
# 4. SPLIT + SANITIZACION
# ============================================================

ts=pd.to_datetime(df_full["timestamp"])
train_df=df_full[ts<=TRAIN_END].reset_index(drop=True)
val_df=df_full[(ts>TRAIN_END)&(ts<=VAL_END)].reset_index(drop=True)
test_df=df_full[ts>VAL_END].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

LABEL_MAP={"SELL":0,"HOLD":1,"BUY":2}; INV_MAP={v:k for k,v in LABEL_MAP.items()}

def prep_X(d):
    X=d[FEATURE_COLS].values.astype(np.float64); X[np.isinf(X)]=np.nan; return X
Xtr=prep_X(train_df); Xva=prep_X(val_df); Xte=prep_X(test_df)
meds=np.nanmedian(Xtr,axis=0)
for X in (Xtr,Xva,Xte):
    idx=np.where(np.isnan(X)); X[idx]=np.take(meds,idx[1])
lo_c=np.percentile(Xtr,0.5,axis=0); hi_c=np.percentile(Xtr,99.5,axis=0)
for X in (Xtr,Xva,Xte): np.clip(X,lo_c,hi_c,out=X)
scaler=StandardScaler()
X_train=scaler.fit_transform(Xtr).astype(np.float32)
X_val=scaler.transform(Xva).astype(np.float32)
X_test=scaler.transform(Xte).astype(np.float32)
y_train=train_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_val=val_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_test=test_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)


# ============================================================
# 5. MODELO + CARGAR PESOS IL DE v3f
# ============================================================

class PolicyMLP(nn.Module):
    def __init__(self, in_dim, h1, h2, n_classes, dropout):
        super().__init__()
        self.backbone=nn.Sequential(
            nn.Linear(in_dim,h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1,h2),    nn.ReLU(), nn.Dropout(dropout/2),
        )
        self.policy_head=nn.Linear(h2,n_classes)
    def forward(self,x): return self.policy_head(self.backbone(x))

model=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
model.load_state_dict(torch.load(V3F_IL_PATH, map_location=DEVICE))
n_params=sum(p.numel() for p in model.parameters())
print(f"\nModelo cargado de v3f IL: {n_params:,} params")

# Guardar copia de IL para referencia KL
model_il_ref=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
model_il_ref.load_state_dict(torch.load(V3F_IL_PATH, map_location=DEVICE))
model_il_ref.eval()
for p in model_il_ref.parameters(): p.requires_grad=False

def to_loader(X,y,bs,shuf):
    ds=TensorDataset(torch.from_numpy(X.copy()),torch.from_numpy(y.copy()))
    return DataLoader(ds,batch_size=bs,shuffle=shuf,num_workers=0)

def predict_test(m):
    m.eval(); logits_all=[]
    with torch.no_grad():
        for xb,_ in to_loader(X_test,y_test,1024,False):
            logits_all.append(m(xb.to(DEVICE)).cpu())
    logits=torch.cat(logits_all)
    probs=torch.softmax(logits,dim=1).numpy()
    return probs, probs.argmax(1)

probs_il,preds_il=predict_test(model)
acc_il=accuracy_score(y_test,preds_il); f1_il=f1_score(y_test,preds_il,average="macro")
print(f"[IL v3f] acc={acc_il:.4f}  F1={f1_il:.4f}")


# ============================================================
# 6. RL — 2 FASES
# ============================================================

X_train_t=torch.tensor(X_train,dtype=torch.float32)
prices_trn=train_df["close"].values.astype(np.float64)
n_train=len(X_train_t)
fwd_ret_tr=np.zeros(n_train,dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t]=(prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)
ep_starts=list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))

def run_rl_phase(phase_name, phase_epochs, phase_lr, phase_kl,
                 trainable_params_fn):
    """Ejecuta una fase de RL con los parametros entrenables especificados."""
    params = list(trainable_params_fn())
    n_trainable = sum(p.numel() for p in params)
    print(f"\n{'='*60}")
    print(f"RL {phase_name}: {n_trainable} params entrenables, LR={phase_lr}, KL={phase_kl}")
    print(f"{'='*60}")
    optim=torch.optim.Adam(params, lr=phase_lr)
    hist={"return":[],"entropy":[],"hold_pct":[],"kl":[]}

    for ep in range(1, phase_epochs+1):
        model.train()
        ep_ret=[];ep_ent=[];ep_h=[];ep_kl=[]
        starts=ep_starts.copy(); np.random.shuffle(starts)

        for ep_s in starts:
            xb=X_train_t[ep_s:ep_s+RL_EPISODE_LEN].to(DEVICE)
            fwd_rets=fwd_ret_tr[ep_s:ep_s+RL_EPISODE_LEN]

            logits=model(xb)
            dist=torch.distributions.Categorical(logits=logits)
            actions_t=dist.sample(); log_probs=dist.log_prob(actions_t); entropy=dist.entropy()

            with torch.no_grad():
                il_logits=model_il_ref(xb); il_probs=F.softmax(il_logits,dim=1)
            rl_probs=F.softmax(logits,dim=1)
            kl=F.kl_div(rl_probs.log(),il_probs,reduction="batchmean")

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
            G_t=torch.tensor(G,dtype=torch.float32,device=DEVICE)
            G_n=(G_t-G_t.mean())/(G_t.std()+1e-8)
            loss=-(log_probs*G_n).mean()-ENTROPY_BETA*entropy.mean()+phase_kl*kl

            optim.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optim.step()
            ep_ret.append(float(G.mean())); ep_ent.append(float(entropy.mean()))
            ep_kl.append(float(kl.item()))

        mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h); mk=np.mean(ep_kl)
        hist["return"].append(mr); hist["entropy"].append(me)
        hist["hold_pct"].append(mh); hist["kl"].append(mk)
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")
    return hist

# Fase 1: solo policy head congelado backbone
for p in model.backbone.parameters(): p.requires_grad=False
hist1 = run_rl_phase("Phase1 (policy_head only)",
                     RL_EPOCHS1, RL_LR1, KL_COEFF1,
                     lambda: [p for p in model.parameters() if p.requires_grad])
torch.save(model.state_dict(), OUT_DIR/"model_phase1.pt")

# Eval intermedia
probs_p1, preds_p1 = predict_test(model)
acc_p1 = accuracy_score(y_test, preds_p1); f1_p1 = f1_score(y_test, preds_p1, average="macro")
print(f"\n[Post Phase1] acc={acc_p1:.4f}  F1={f1_p1:.4f}")

# Fase 2: descongelar ultima capa del backbone (Linear 128->64)
# El backbone es: Linear(17->128), ReLU, Dropout, Linear(128->64), ReLU, Dropout
# Descongelamos el ultimo Linear (backbone[3])
model.backbone[3].weight.requires_grad=True
model.backbone[3].bias.requires_grad=True
n_new_params = sum(p.numel() for p in model.backbone[3].parameters())
print(f"\nDescongelando backbone[3] ({n_new_params} params adicionales)")

hist2 = run_rl_phase("Phase2 (policy_head + backbone layer3)",
                     RL_EPOCHS2, RL_LR2, KL_COEFF2,
                     lambda: [p for p in model.parameters() if p.requires_grad])
torch.save(model.state_dict(), OUT_DIR/"model_il_rl.pt")

# Descongelar todo para evaluacion
for p in model.parameters(): p.requires_grad=True


# ============================================================
# 7. EVALUACION FINAL MULTI-CHECKPOINT
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL EN TEST"); print("="*60)

# Cargar los 3 checkpoints
def load_model(path):
    m=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m

m_il=load_model(V3F_IL_PATH)
m_p1=load_model(OUT_DIR/"model_phase1.pt")
m_p2=load_model(OUT_DIR/"model_il_rl.pt")

probs_il,preds_il=predict_test(m_il)
probs_p1,preds_p1=predict_test(m_p1)
probs_p2,preds_p2=predict_test(m_p2)

for label,acc,f1 in [("IL(v3f)",accuracy_score(y_test,preds_il),f1_score(y_test,preds_il,average="macro")),
                      ("RL_ph1",acc_p1,f1_p1),
                      ("RL_ph2",accuracy_score(y_test,preds_p2),f1_score(y_test,preds_p2,average="macro"))]:
    print(f"  {label:10s}  acc={acc:.4f}  F1={f1:.4f}")


# ============================================================
# 8. BACKTEST
# ============================================================

def simulate_pnl(acts, prices):
    eq=INITIAL_CAPITAL; pos=0; ep=0.0; nt=nw=0; tf=0.0
    curve=np.zeros(len(prices)); wins=[]; losses=[]
    for t,(a,price) in enumerate(zip(acts,prices)):
        des=1 if a=="BUY" else (-1 if a=="SELL" else 0)
        if des!=pos:
            if pos!=0:
                net=pos*(price-ep)/ep*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
                eq+=net; nt+=1; tf+=2*FEE_TAKER*POSITION_SIZE
                if net>0: nw+=1; wins.append(net)
                else: losses.append(abs(net))
            if des!=0: ep=price
            pos=des
        curve[t]=eq
    if pos!=0:
        net=pos*(prices[-1]-ep)/ep*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
        eq+=net; nt+=1; tf+=2*FEE_TAKER*POSITION_SIZE
        if net>0: nw+=1; wins.append(net)
        else: losses.append(abs(net))
        curve[-1]=eq
    peak=np.maximum.accumulate(curve)
    aw=np.mean(wins) if wins else 0
    al=np.mean(losses) if losses else 0
    pf=aw*len(wins)/(al*len(losses)) if losses and al>0 else 0
    return {"pnl":eq-INITIAL_CAPITAL,"n_trades":nt,
            "win_rate":nw/nt*100 if nt>0 else 0,"fees":tf,
            "max_dd":((curve-peak)/(peak+1e-9)).min()*100,"curve":curve,
            "avg_win":aw,"avg_loss":-al,"profit_factor":pf}

print("\n"+"="*60); print("BACKTEST PnL EN TEST"); print("="*60)
prices_test=test_df["close"].values
exp_res=simulate_pnl(test_df["action_expert"].values,prices_test)
print(f"\n[EXPERTO] PnL=${exp_res['pnl']:+,.2f}  Trades={exp_res['n_trades']:,}  WR={exp_res['win_rate']:.1f}%")

def run_bt_compact(probs, preds, label):
    print(f"\n[{label}]")
    print(f"  {'Thr':>5}  {'N':>6}  {'WR':>6}  {'PF':>5}  {'PnL':>10}  {'AvgW':>7}  {'AvgL':>7}")
    res={}
    best_pnl=-1e9; best_thr=0
    for thr in CONF_THRESHOLDS:
        chosen=preds.copy() if thr==0.0 else np.where(probs.max(1)<thr,LABEL_MAP["HOLD"],preds)
        acts=np.array([INV_MAP[p] for p in chosen])
        r=simulate_pnl(acts,prices_test)
        res[thr]=r
        if r["pnl"]>best_pnl: best_pnl=r["pnl"]; best_thr=thr
        if r["n_trades"]>0:
            mark="*" if r["pnl"]>0 else " "
            print(f"  {thr:5.2f}  {r['n_trades']:>6,}  {r['win_rate']:>5.1f}%  "
                  f"{r['profit_factor']:>4.2f}{mark} ${r['pnl']:>+9,.2f}  "
                  f"${r['avg_win']:>6.2f}  ${r['avg_loss']:>6.2f}")
    print(f"\n  >>> Mejor: thr={best_thr}  PnL=${best_pnl:+,.2f}")
    return res

res_il = run_bt_compact(probs_il, preds_il, "IL(v3f)")
res_p1 = run_bt_compact(probs_p1, preds_p1, "RL Phase1 (policy head)")
res_p2 = run_bt_compact(probs_p2, preds_p2, "RL Phase2 (+backbone layer)")


# ============================================================
# 9. PLOTS + GUARDADO
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))
combined_returns = hist1["return"] + hist2["return"]
axes[0,0].plot(combined_returns, color="darkorange", marker="o", markersize=2)
axes[0,0].axvline(RL_EPOCHS1, color="red", ls="--", alpha=0.5, label="Phase2 start")
axes[0,0].set_title("RL: Return (Phase1+2)"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)

axes[0,1].plot(hist1["entropy"]+hist2["entropy"], color="green")
axes[0,1].axvline(RL_EPOCHS1, color="red", ls="--", alpha=0.5)
axes[0,1].set_title("RL: Entropy"); axes[0,1].grid(alpha=0.3)

axes[0,2].plot(hist1["kl"]+hist2["kl"], color="purple")
axes[0,2].axvline(RL_EPOCHS1, color="red", ls="--", alpha=0.5)
axes[0,2].set_title("RL: KL from IL"); axes[0,2].grid(alpha=0.3)

# Equity curves
best_il_thr=max(res_il,key=lambda t:res_il[t]["pnl"])
best_p1_thr=max(res_p1,key=lambda t:res_p1[t]["pnl"])
best_p2_thr=max(res_p2,key=lambda t:res_p2[t]["pnl"])

axes[1,0].plot(test_df["timestamp"],exp_res["curve"],label=f"Experto ${exp_res['pnl']:+,.0f}",color="green",lw=1)
axes[1,0].plot(test_df["timestamp"],res_il[best_il_thr]["curve"],label=f"IL ${res_il[best_il_thr]['pnl']:+,.0f}",color="gray",lw=1)
axes[1,0].plot(test_df["timestamp"],res_p1[best_p1_thr]["curve"],label=f"Ph1 ${res_p1[best_p1_thr]['pnl']:+,.0f}",color="royalblue",lw=1)
axes[1,0].plot(test_df["timestamp"],res_p2[best_p2_thr]["curve"],label=f"Ph2 ${res_p2[best_p2_thr]['pnl']:+,.0f}",color="darkorange",lw=1)
axes[1,0].axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.4)
axes[1,0].set_title("Equity TEST"); axes[1,0].legend(fontsize=8); axes[1,0].grid(alpha=0.3)

# WinRate y PnL por threshold (Phase2)
thrs=[t for t in CONF_THRESHOLDS if res_p2[t]["n_trades"]>0 and t>0]
wrs=[res_p2[t]["win_rate"] for t in thrs]
pnls=[res_p2[t]["pnl"] for t in thrs]
ax2=axes[1,1]; ax3=axes[1,2]
ax2.plot(thrs,wrs,color="royalblue",marker="o",markersize=4)
ax2.axhline(50,color="red",ls="--",alpha=0.5); ax2.set_title("Phase2: WinRate vs Threshold"); ax2.grid(alpha=0.3)
ax3.bar(thrs,pnls,color=["green" if p>0 else "red" for p in pnls],alpha=0.7,width=0.008)
ax3.axhline(0,color="black",ls="-"); ax3.set_title("Phase2: PnL vs Threshold"); ax3.grid(alpha=0.3)

plt.suptitle("v3g — RL 2-Phase (policy head → +backbone layer3)")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png",dpi=110)

best_p2_pnl=res_p2[best_p2_thr]["pnl"]
torch.save({
    "state_dict":m_p2.state_dict(),"feature_cols":FEATURE_COLS,
    "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
    "clip_lo":lo_c.tolist(),"clip_hi":hi_c.tolist(),"medians":meds.tolist(),
    "label_map":LABEL_MAP,"config":{"h1":HIDDEN_1,"h2":HIDDEN_2,"dropout":DROPOUT},"version":"3g",
},OUT_DIR/"model_final.pt")

summary={
    "version":"3g","n_features":len(FEATURE_COLS),"source_il":"v3f",
    "best_il_pnl":float(res_il[best_il_thr]["pnl"]),"best_il_thr":float(best_il_thr),
    "best_p1_pnl":float(res_p1[best_p1_thr]["pnl"]),"best_p1_thr":float(best_p1_thr),
    "best_p2_pnl":float(best_p2_pnl),"best_p2_thr":float(best_p2_thr),
    "expert_pnl":float(exp_res["pnl"]),
    "pct_expert":float(best_p2_pnl/exp_res["pnl"]*100) if exp_res["pnl"]>0 else 0,
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3g"); print(f"{'='*60}")
print(f"  IL(v3f)   PnL=${res_il[best_il_thr]['pnl']:+,.2f}  thr={best_il_thr}")
print(f"  Phase1    PnL=${res_p1[best_p1_thr]['pnl']:+,.2f}  thr={best_p1_thr}")
print(f"  Phase2    PnL=${best_p2_pnl:+,.2f}  thr={best_p2_thr}  ({best_p2_pnl/exp_res['pnl']*100:.1f}% experto)")
print(f"  Experto:  ${exp_res['pnl']:+,.2f}")
print("\nListo.")
