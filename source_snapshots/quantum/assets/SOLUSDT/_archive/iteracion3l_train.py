"""
Iteracion 3l: MLP 3 capas + REINFORCE (combinacion ganadora)

DIAGNOSTICO ACUMULADO:
  v3i  MLP(128-64)   REINFORCE:  TEST WR=73.6%, PnL=+$12.35  <- MEJOR LIMPIO
  v3j  GRU(32x1)     REINFORCE:  TEST WR=71.4%, PnL=+$11.10  <- GRU pequeno no mejora
  v3k  MLP(128-64-32) PPO:       TEST WR=53.7%, PnL=-$3.92   <- PPO degrade
  v3k  IL solo (3 capas):        TEST WR=52.4%, PnL=+$7.36   <- IL 3 capas > IL 2 capas

HIPOTESIS: MLP(128-64-32) + REINFORCE = mejor de ambos mundos
  - IL mas rico (3 capas aprende representacion mas profunda)
  - REINFORCE probado funcionar (no PPO)
  - 20 features (vs 17 de v3i)

CAMBIOS vs v3i:
  1. Arquitectura: 128->64->32 en lugar de 128->64
  2. 20 features (+ hl_range, ret_96, ret_144)
  3. IL: 50 epocas + class weights + cosine annealing
  4. RL: igual que v3i (REINFORCE + EMA baseline + cosine LR + KL annealing)
  5. Threshold: criterio PF en val (probado generalizar mejor)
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
from sklearn.metrics import accuracy_score, f1_score, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# 0. CONFIG
# ============================================================

CSV_PATH  = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR   = Path("imitation_results/v3l")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0090
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

HIDDEN_1 = 128; HIDDEN_2 = 64; HIDDEN_3 = 32; DROPOUT = 0.25

IL_LR     = 3e-4
IL_EPOCHS = 50
IL_BS     = 512

RL_LR_MAX     = 2e-4
RL_LR_MIN     = 1e-5
RL_EPOCHS     = 80
KL_START      = 0.001
KL_END        = 0.01
WARMUP_EPOCHS = 5
CKPT_EVERY    = 10
BASELINE_ALPHA= 0.05
ENTROPY_BETA  = 0.02

RL_EPISODE_LEN = 512
GAMMA          = 0.99
GRAD_CLIP      = 0.5
REWARD_SCALE   = 50.0
MIN_TRADES_PF  = 20

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0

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

FEATURE_COLS=list(feat.keys()); N_FEAT=len(FEATURE_COLS)
feats_df=pd.DataFrame(feat)
df_full=pd.concat([df[["timestamp","close","action_expert"]],feats_df],axis=1)
first_valid=feats_df.notna().all(axis=1).idxmax()
df_full=df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {N_FEAT} features, {len(df_full):,} filas validas")


# ============================================================
# 4. SPLIT + SANITIZACION
# ============================================================

ts=pd.to_datetime(df_full["timestamp"])
train_df=df_full[ts<=TRAIN_END].reset_index(drop=True)
val_df  =df_full[(ts>TRAIN_END)&(ts<=VAL_END)].reset_index(drop=True)
test_df =df_full[ts>VAL_END].reset_index(drop=True)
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
X_val  =scaler.transform(Xva).astype(np.float32)
X_test =scaler.transform(Xte).astype(np.float32)
y_train=train_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_val  =val_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_test =test_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)


# ============================================================
# 5. MODELO MLP 3 capas
# ============================================================

class PolicyMLP(nn.Module):
    def __init__(self, in_dim, h1, h2, h3, n_classes, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),    nn.ReLU(), nn.Dropout(dropout/2),
            nn.Linear(h2, h3),    nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, n_classes)
    def forward(self, x):
        return self.policy_head(self.backbone(x))

model = PolicyMLP(N_FEAT, HIDDEN_1, HIDDEN_2, HIDDEN_3, 3, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo MLP 3 capas: {n_params:,} params  ({N_FEAT}->{HIDDEN_1}->{HIDDEN_2}->{HIDDEN_3}->3)")


# ============================================================
# 6. FASE IL con class weights
# ============================================================

print(f"\n{'='*60}")
print(f"FASE IL: {IL_EPOCHS} epocas, LR={IL_LR}, BS={IL_BS}")
print(f"{'='*60}")

counts = np.bincount(y_train)
cw = torch.tensor(len(y_train)/(3*counts), dtype=torch.float32).to(DEVICE)
print(f"  Dist: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}  Weights:{cw.cpu().numpy().round(3)}")

dl_tr=DataLoader(TensorDataset(torch.from_numpy(X_train),torch.from_numpy(y_train)),
                 batch_size=IL_BS,shuffle=True,num_workers=0)
dl_va=DataLoader(TensorDataset(torch.from_numpy(X_val),  torch.from_numpy(y_val)),
                 batch_size=IL_BS,shuffle=False,num_workers=0)

il_optim  = torch.optim.Adam(model.parameters(), lr=IL_LR, weight_decay=1e-5)
il_sched  = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=5e-5)
criterion = nn.CrossEntropyLoss(weight=cw)

best_il_f1=0.0; best_il_state=None; il_hist={"loss":[],"val_f1":[]}

for ep in range(1, IL_EPOCHS+1):
    model.train(); tl=0
    for xb,yb in dl_tr:
        xb,yb=xb.to(DEVICE),yb.to(DEVICE)
        loss=criterion(model(xb),yb)
        il_optim.zero_grad(); loss.backward(); il_optim.step()
        tl+=loss.item()*len(xb)
    il_sched.step()

    model.eval(); ap=[]; ay=[]
    with torch.no_grad():
        for xb,yb in dl_va:
            ap.append(model(xb.to(DEVICE)).argmax(1).cpu()); ay.append(yb)
    preds=torch.cat(ap).numpy(); true=torch.cat(ay).numpy()
    vf1=f1_score(true,preds,average="macro")
    vacc=accuracy_score(true,preds)
    il_hist["loss"].append(tl/len(y_train)); il_hist["val_f1"].append(vf1)
    if vf1>best_il_f1:
        best_il_f1=vf1; best_il_state=copy.deepcopy(model.state_dict())
    if ep % 5 == 0:
        print(f"  IL ep{ep:3d}  loss={tl/len(y_train):.4f}  val_acc={vacc:.4f}  val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR/"model_il.pt")
print(f"\nMejor IL val_f1={best_il_f1:.4f}")
print(classification_report(true, preds, target_names=["SELL","HOLD","BUY"]))

model_il_ref=PolicyMLP(N_FEAT,HIDDEN_1,HIDDEN_2,HIDDEN_3,3,DROPOUT).to(DEVICE)
model_il_ref.load_state_dict(best_il_state)
model_il_ref.eval()
for p in model_il_ref.parameters(): p.requires_grad=False


# ============================================================
# 7. UTILS BACKTEST
# ============================================================

def get_probs(m, X, y, bs=1024):
    m.eval(); out=[]
    ds=TensorDataset(torch.from_numpy(X.copy()),torch.from_numpy(y.copy()))
    with torch.no_grad():
        for xb,_ in DataLoader(ds,batch_size=bs,shuffle=False,num_workers=0):
            out.append(m(xb.to(DEVICE)).cpu())
    probs=torch.softmax(torch.cat(out),dim=1).numpy()
    return probs, probs.argmax(1)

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

def sweep_thresholds(probs, preds, prices):
    res={}
    for thr in CONF_THRESHOLDS:
        chosen=preds.copy() if thr==0.0 else np.where(probs.max(1)<thr,LABEL_MAP["HOLD"],preds)
        res[thr]=simulate_pnl(np.array([INV_MAP[p] for p in chosen]),prices)
    return res

def select_threshold(results, criterion="pf"):
    best_thr=None; best_val=-1e9
    for thr,r in results.items():
        if thr==0.0: continue
        if criterion=="pnl": v=r["pnl"]
        elif criterion=="pf": v=r["profit_factor"] if r["n_trades"]>=MIN_TRADES_PF else -1e9
        else:
            v=r["pnl"]*(r["win_rate"]/100)*(r["n_trades"]**0.3)-max(0,-r["max_dd"]-5)*0.5 if r["n_trades"]>=10 else -1e9
        if v>best_val: best_val=v; best_thr=thr
    return best_thr, best_val


# ============================================================
# 8. FASE RL — REINFORCE + EMA baseline (igual que v3i)
# ============================================================

X_train_t = torch.tensor(X_train, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values
prices_test= test_df["close"].values
n_train = len(X_train_t)
fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t]=(prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)
ep_starts=list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))

# Congelar backbone, solo policy_head
for p in model.backbone.parameters(): p.requires_grad=False
rl_params=[p for p in model.parameters() if p.requires_grad]
n_trainable=sum(p.numel() for p in rl_params)

print(f"\n{'='*60}")
print(f"FASE RL: {n_trainable} params (policy_head), {RL_EPOCHS} epocas")
print(f"LR cosine {RL_LR_MAX}->{RL_LR_MIN}, KL {KL_START}->{KL_END}")
print(f"{'='*60}")

rl_optim=torch.optim.Adam(rl_params, lr=RL_LR_MAX)

def get_lr(ep):
    if ep<=WARMUP_EPOCHS: return 1e-5+(RL_LR_MAX-1e-5)*ep/WARMUP_EPOCHS
    t=(ep-WARMUP_EPOCHS)/(RL_EPOCHS-WARMUP_EPOCHS)
    return RL_LR_MIN+0.5*(RL_LR_MAX-RL_LR_MIN)*(1+math.cos(math.pi*t))

def get_kl(ep):
    return KL_START+(KL_END-KL_START)*min(1.0,(ep-1)/(RL_EPOCHS*0.6))

baseline=0.0; hist={"return":[],"entropy":[],"hold_pct":[],"kl":[],"val_ckpts":[]}
best_val_pnl=-1e9; best_ckpt_state=None; best_ckpt_epoch=0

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
            il_probs=F.softmax(model_il_ref(xb),dim=1)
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

    if ep % CKPT_EVERY == 0 or ep == RL_EPOCHS:
        probs_v,preds_v=get_probs(model,X_val,y_val)
        res_v=sweep_thresholds(probs_v,preds_v,prices_val)
        vthr,vpnl=select_threshold(res_v,"pf")
        vr=res_v[vthr] if vthr else {}
        hist["val_ckpts"].append((ep,vpnl,vthr))
        if vpnl>best_val_pnl:
            best_val_pnl=vpnl; best_ckpt_state=copy.deepcopy(model.state_dict()); best_ckpt_epoch=ep
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}"
              f"  || VAL PF: thr={vthr} PnL=${vpnl:+.2f} WR={vr.get('win_rate',0):.0f}% N={vr.get('n_trades',0)}")
    else:
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")

print(f"\nMejor checkpoint VAL (PF): ep{best_ckpt_epoch}, PnL=${best_val_pnl:+.2f}")
torch.save(model.state_dict(), OUT_DIR/"model_rl_last.pt")


# ============================================================
# 9. EVALUACION FINAL
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL (threshold en VAL -> TEST)"); print("="*60)

def load_model(p_or_s):
    m=PolicyMLP(N_FEAT,HIDDEN_1,HIDDEN_2,HIDDEN_3,3,DROPOUT).to(DEVICE)
    if isinstance(p_or_s,dict): m.load_state_dict(p_or_s)
    else: m.load_state_dict(torch.load(p_or_s,map_location=DEVICE))
    return m

m_il   = load_model(OUT_DIR/"model_il.pt")
m_best = load_model(best_ckpt_state)
m_last = load_model(OUT_DIR/"model_rl_last.pt")

exp_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO] VAL: ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}%  "
      f"TEST: ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}%")

all_res={}
print(f"\n{'Modelo':<24} {'Crit':>4} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-"*86)

for mname,m in [("IL",m_il),(f"BestVal(ep{best_ckpt_epoch})",m_best),("LastEp",m_last)]:
    pv,predv=get_probs(m,X_val,y_val)
    pt,predt=get_probs(m,X_test,y_test)
    rv=sweep_thresholds(pv,predv,prices_val)
    rt=sweep_thresholds(pt,predt,prices_test)
    all_res[mname]={"val":rv,"test":rt}
    for crit in ["pf","pnl"]:
        vthr,_=select_threshold(rv,crit)
        vr_=rv[vthr]; tr_=rt[vthr]
        print(f"  {mname:<22} {crit:>4} {vthr:>8.3f} ${vr_['pnl']:>+8,.2f} "
              f"${tr_['pnl']:>+8,.2f} {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% {tr_['profit_factor']:>5.2f}")

print(f"\n--- Upper bound ---")
for mname,d in all_res.items():
    bt,_=select_threshold(d["test"],"pf")
    tr=d["test"][bt]
    print(f"  {mname:<24} thr={bt:.3f}  TEST ${tr['pnl']:>+8,.2f}  N={tr['n_trades']:,}  WR={tr['win_rate']:.1f}%  PF={tr['profit_factor']:.2f}")

# Tabla detallada BestVal
print(f"\n{'='*60}")
bm=f"BestVal(ep{best_ckpt_epoch})"
rv=all_res[bm]["val"]; rt=all_res[bm]["test"]
print(f"DETALLE: {bm}")
print(f"{'Thr':>7}  {'VAL N':>7} {'VAL WR':>7} {'VAL PF':>6} {'VAL PnL':>10}   {'TST N':>7} {'TST WR':>7} {'TST PF':>6} {'TST PnL':>10}")
for thr in CONF_THRESHOLDS:
    vr_=rv[thr]; tr_=rt[thr]
    if vr_["n_trades"]==0 and tr_["n_trades"]==0: continue
    print(f"  {thr:6.3f}  {vr_['n_trades']:>6,} {vr_['win_rate']:>6.1f}% {vr_['profit_factor']:>5.2f}{'*' if vr_['pnl']>0 else ' '}"
          f" ${vr_['pnl']:>+8,.2f}   {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% "
          f"{tr_['profit_factor']:>5.2f}{'*' if tr_['pnl']>0 else ' '} ${tr_['pnl']:>+8,.2f}")


# ============================================================
# 10. PLOTS
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))
axes[0,0].plot(il_hist["val_f1"],color="royalblue"); axes[0,0].set_title("IL val_f1"); axes[0,0].grid(alpha=0.3)
axes[0,1].plot(hist["return"],color="darkorange",marker="o",markersize=2)
axes[0,1].set_title("RL Return"); axes[0,1].grid(alpha=0.3)
ckpt_ep=[x[0] for x in hist["val_ckpts"]]; ckpt_pnl=[x[1] for x in hist["val_ckpts"]]
axes[0,2].plot(ckpt_ep,ckpt_pnl,color="royalblue",marker="s",markersize=5)
axes[0,2].axvline(best_ckpt_epoch,color="red",ls="--",alpha=0.7,label=f"ep{best_ckpt_epoch}")
axes[0,2].axhline(0,color="black",ls="--",alpha=0.3)
axes[0,2].set_title("Val PF-PnL por checkpoint"); axes[0,2].legend(); axes[0,2].grid(alpha=0.3)

axes[1,0].plot(test_df["timestamp"],exp_test["curve"],label=f"Experto ${exp_test['pnl']:+,.0f}",color="green",lw=1,alpha=0.7)
colors={"IL":"gray",f"BestVal(ep{best_ckpt_epoch})":"darkorange","LastEp":"royalblue"}
for mname,d in all_res.items():
    vthr,_=select_threshold(d["val"],"pf")
    tr=d["test"][vthr]
    axes[1,0].plot(test_df["timestamp"],tr["curve"],label=f"{mname} ${tr['pnl']:+,.0f}(thr={vthr})",lw=1.2,color=colors.get(mname,"black"))
axes[1,0].axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.4)
axes[1,0].set_title("Equity TEST (thr VAL PF)"); axes[1,0].legend(fontsize=7); axes[1,0].grid(alpha=0.3)

thrs_p=[t for t in CONF_THRESHOLDS if rt[t]["n_trades"]>0 and t>0]
axes[1,1].plot(thrs_p,[rv[t]["win_rate"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,1].plot(thrs_p,[rt[t]["win_rate"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,1].axhline(50,color="red",ls="--",alpha=0.4); axes[1,1].set_title("WinRate VAL vs TEST")
axes[1,1].legend(); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(thrs_p,[rv[t]["pnl"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,2].plot(thrs_p,[rt[t]["pnl"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,2].axhline(0,color="black"); axes[1,2].set_title("PnL VAL vs TEST")
axes[1,2].legend(); axes[1,2].grid(alpha=0.3)

plt.suptitle(f"v3l — MLP({HIDDEN_1}-{HIDDEN_2}-{HIDDEN_3}) + IL(cw) + REINFORCE + EMA baseline")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png",dpi=110)

vthr_f,_=select_threshold(all_res[bm]["val"],"pf")
tr_f=all_res[bm]["test"][vthr_f]
torch.save({"state_dict":best_ckpt_state,"feature_cols":FEATURE_COLS,
            "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
            "clip_lo":lo_c.tolist(),"clip_hi":hi_c.tolist(),"medians":meds.tolist(),
            "label_map":LABEL_MAP,"threshold":vthr_f,
            "config":{"h1":HIDDEN_1,"h2":HIDDEN_2,"h3":HIDDEN_3,"dropout":DROPOUT},
            "version":"3l"},OUT_DIR/"model_final.pt")
summary={"version":"3l","best_ckpt_epoch":best_ckpt_epoch,
         "val_threshold":float(vthr_f),"threshold_criterion":"pf_val",
         "test_pnl_clean":float(tr_f["pnl"]),"test_wr_clean":float(tr_f["win_rate"]),
         "test_pf_clean":float(tr_f["profit_factor"]),"test_n_trades":int(tr_f["n_trades"]),
         "expert_test_pnl":float(exp_test["pnl"])}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3l"); print(f"{'='*60}")
print(f"  Arquitectura: MLP {N_FEAT}->{HIDDEN_1}->{HIDDEN_2}->{HIDDEN_3}->3")
print(f"  Threshold VAL (PF): {vthr_f}")
print(f"  TEST PnL:    ${tr_f['pnl']:+,.2f}")
print(f"  TEST WR:     {tr_f['win_rate']:.1f}%")
print(f"  TEST trades: {tr_f['n_trades']}")
print(f"  TEST PF:     {tr_f['profit_factor']:.2f}")
print(f"  Experto:     ${exp_test['pnl']:+,.2f}")
print("\nListo.")
