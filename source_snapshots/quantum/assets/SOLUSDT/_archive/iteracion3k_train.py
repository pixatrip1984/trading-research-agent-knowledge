"""
Iteracion 3k: PPO (Proximal Policy Optimization) + MLP

HALLAZGOS ACUMULADOS:
  v3i (MLP + REINFORCE + baseline): TEST WR=73.6%, PnL=+$12.35 (limpio, thr=val PF)
  v3j (GRU seq=12, reducido):       TEST WR=71.4%, PnL=+$11.10 — GRU no mejora en CPU
  -> MLP con features escalares es la arquitectura correcta para CPU

CAMBIO PRINCIPAL v3k: REINFORCE -> PPO
  PPO ventajas sobre REINFORCE:
    1. Clipping de ratio (evita actualizaciones destructivas grandes)
    2. Multiple mini-epochs por update (usa cada batch mas eficientemente)
    3. Value function separada como baseline (reduce varianza mejor que EMA)
    4. Entropy bonus integrado

  Implementacion: PPO-clip estandar (Schulman et al. 2017)
    - ratio = pi(a|s) / pi_old(a|s)
    - L_clip = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
    - Value loss: MSE(V(s), returns)
    - Total: -L_clip + c1*V_loss - c2*entropy

MEJORAS ADICIONALES:
  - MLP ampliado: 128->64->32 (capa extra de refinamiento)
  - Reward: retorno ajustado por volatilidad (Sharpe-like)
  - GAE (Generalized Advantage Estimation, lambda=0.95) para mejor estimacion de ventaja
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
OUT_DIR   = Path("imitation_results/v3k")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0090
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

# Arquitectura MLP ampliada
HIDDEN_1 = 128; HIDDEN_2 = 64; HIDDEN_3 = 32; DROPOUT = 0.25

# IL
IL_LR     = 3e-4
IL_EPOCHS = 50
IL_BS     = 512

# PPO hiperparametros
PPO_LR        = 3e-4
PPO_LR_MIN    = 1e-5
PPO_EPOCHS    = 60        # epocas de entrenamiento PPO
PPO_K_EPOCHS  = 4         # mini-epochs por update (reusar datos)
PPO_EPS_CLIP  = 0.2       # epsilon de clipping
PPO_GAMMA     = 0.99
PPO_LAMBDA    = 0.95      # GAE lambda
PPO_ENT_COEF  = 0.02      # coeficiente entropia
PPO_VAL_COEF  = 0.5       # coeficiente value loss
PPO_GRAD_CLIP = 0.5
PPO_EPISODE   = 512       # pasos por episodio
PPO_WARMUP    = 5
CKPT_EVERY    = 10

# KL vs IL (para no alejarse demasiado del IL)
KL_START  = 0.002
KL_END    = 0.015

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
REWARD_SCALE    = 50.0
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
# 3. FEATURES (20: 17 originales + 3 extras)
# ============================================================

print("Construyendo features...")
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
# Extras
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
# 5. MODELO: Actor-Critic MLP ampliado
# ============================================================

class ActorCriticMLP(nn.Module):
    """Backbone compartido + cabeza de politica + cabeza de valor."""
    def __init__(self, in_dim, h1, h2, h3, n_actions, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),    nn.ReLU(), nn.Dropout(dropout/2),
            nn.Linear(h2, h3),    nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, n_actions)
        self.value_head  = nn.Linear(h3, 1)

    def forward(self, x):
        feat = self.backbone(x)
        return self.policy_head(feat), self.value_head(feat).squeeze(-1)

    def get_action_dist(self, x):
        feat = self.backbone(x)
        return torch.distributions.Categorical(logits=self.policy_head(feat))

model = ActorCriticMLP(N_FEAT, HIDDEN_1, HIDDEN_2, HIDDEN_3, 3, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo ActorCritic MLP: {n_params:,} params")
print(f"  {N_FEAT} -> {HIDDEN_1} -> {HIDDEN_2} -> {HIDDEN_3} -> [policy:3, value:1]")


# ============================================================
# 6. FASE IL con class weights
# ============================================================

print(f"\n{'='*60}")
print(f"FASE IL: {IL_EPOCHS} epocas, LR={IL_LR}")
print(f"{'='*60}")

counts = np.bincount(y_train)
weights = torch.tensor(len(y_train)/(3*counts), dtype=torch.float32).to(DEVICE)
print(f"  Distribucion: SELL={counts[0]:,} HOLD={counts[1]:,} BUY={counts[2]:,}")
print(f"  Weights:      {weights.cpu().numpy().round(3)}")

ds_tr = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
ds_va = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))
dl_tr = DataLoader(ds_tr, batch_size=IL_BS, shuffle=True,  num_workers=0)
dl_va = DataLoader(ds_va, batch_size=IL_BS, shuffle=False, num_workers=0)

il_optim  = torch.optim.Adam(model.parameters(), lr=IL_LR, weight_decay=1e-5)
il_sched  = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=5e-5)
criterion = nn.CrossEntropyLoss(weight=weights)

best_il_f1=0; best_il_state=None
il_hist={"loss":[],"val_acc":[],"val_f1":[]}

for ep in range(1, IL_EPOCHS+1):
    model.train(); tl=0
    for xb,yb in dl_tr:
        xb,yb=xb.to(DEVICE),yb.to(DEVICE)
        logits,_=model(xb)
        loss=criterion(logits,yb)
        il_optim.zero_grad(); loss.backward(); il_optim.step()
        tl+=loss.item()*len(xb)
    il_sched.step()

    model.eval(); ap=[]; ay=[]
    with torch.no_grad():
        for xb,yb in dl_va:
            logits,_=model(xb.to(DEVICE))
            ap.append(logits.argmax(1).cpu()); ay.append(yb)
    preds=torch.cat(ap).numpy(); true=torch.cat(ay).numpy()
    vacc=accuracy_score(true,preds); vf1=f1_score(true,preds,average="macro")
    il_hist["loss"].append(tl/len(y_train))
    il_hist["val_acc"].append(vacc); il_hist["val_f1"].append(vf1)
    if vf1>best_il_f1:
        best_il_f1=vf1; best_il_state=copy.deepcopy(model.state_dict())
    if ep % 5 == 0:
        print(f"  IL ep{ep:3d}  loss={tl/len(y_train):.4f}  val_acc={vacc:.4f}  val_f1={vf1:.4f}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR/"model_il.pt")
print(f"\nMejor IL val_f1={best_il_f1:.4f}")
print(classification_report(true, preds, target_names=["SELL","HOLD","BUY"]))

# Referencia IL frozen para KL
model_il_ref = ActorCriticMLP(N_FEAT,HIDDEN_1,HIDDEN_2,HIDDEN_3,3,DROPOUT).to(DEVICE)
model_il_ref.load_state_dict(best_il_state)
model_il_ref.eval()
for p in model_il_ref.parameters(): p.requires_grad=False


# ============================================================
# 7. UTILS BACKTEST
# ============================================================

def get_probs(m, X, y, bs=1024):
    m.eval(); out=[]
    ds=TensorDataset(torch.from_numpy(X.copy()),torch.from_numpy(y.copy()))
    dl=DataLoader(ds,batch_size=bs,shuffle=False,num_workers=0)
    with torch.no_grad():
        for xb,_ in dl:
            logits,_=m(xb.to(DEVICE)); out.append(logits.cpu())
    logits=torch.cat(out); probs=torch.softmax(logits,dim=1).numpy()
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
                (wins if net>0 else losses).append(abs(net) if net<0 else net)
                if net>0: nw+=1
            if des!=0: ep_p=price
            pos=des
        curve[t]=eq
    if pos!=0:
        net=pos*(prices[-1]-ep_p)/ep_p*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
        eq+=net; nt+=1
        (wins if net>0 else losses).append(abs(net) if net<0 else net)
        if net>0: nw+=1
        curve[-1]=eq
    peak=np.maximum.accumulate(curve)
    aw=np.mean(wins) if wins else 0.0
    al=np.mean(losses) if losses else 0.0
    pf=aw*len(wins)/(al*len(losses)) if losses and al>0 else 0.0
    return {"pnl":eq-INITIAL_CAPITAL,"n_trades":nt,
            "win_rate":nw/nt*100 if nt>0 else 0,
            "max_dd":((curve-peak)/(peak+1e-9)).min()*100,
            "curve":curve,"avg_win":aw,"avg_loss":-al,"profit_factor":pf}

def sweep_thresholds(probs, preds, prices):
    res={}
    for thr in CONF_THRESHOLDS:
        chosen=preds.copy() if thr==0.0 else np.where(probs.max(1)<thr,LABEL_MAP["HOLD"],preds)
        acts=np.array([INV_MAP[p] for p in chosen])
        res[thr]=simulate_pnl(acts,prices)
    return res

def select_threshold(results, criterion="pf"):
    best_thr=None; best_val=-1e9
    for thr,r in results.items():
        if thr==0.0: continue
        if criterion=="pnl": v=r["pnl"]
        elif criterion=="pf": v=r["profit_factor"] if r["n_trades"]>=MIN_TRADES_PF else -1e9
        else:
            if r["n_trades"]<10: v=-1e9
            else: v=r["pnl"]*(r["win_rate"]/100)*(r["n_trades"]**0.3)-max(0,-r["max_dd"]-5)*0.5
        if v>best_val: best_val=v; best_thr=thr
    return best_thr, best_val


# ============================================================
# 8. FASE PPO
# ============================================================

X_train_t = torch.tensor(X_train, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values
prices_test= test_df["close"].values
n_train = len(X_train_t)

fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t]=(prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)

ep_starts=list(range(0, n_train-PPO_EPISODE-N_FORWARD, PPO_EPISODE))

# Solo entrenar backbone[2] (ultima capa) + policy_head + value_head
# El backbone[0:4] se congela inicialmente
for p in model.backbone.parameters(): p.requires_grad=False
for p in model.backbone[4].parameters(): p.requires_grad=True  # ultima capa backbone
rl_params=[p for p in model.parameters() if p.requires_grad]
n_trainable=sum(p.numel() for p in rl_params)

print(f"\n{'='*60}")
print(f"FASE PPO: {n_trainable} params, {PPO_EPOCHS} epocas, K={PPO_K_EPOCHS}")
print(f"eps_clip={PPO_EPS_CLIP}, GAE lambda={PPO_LAMBDA}")
print(f"{'='*60}")

ppo_optim=torch.optim.Adam(rl_params, lr=PPO_LR)

def get_lr(ep):
    if ep<=PPO_WARMUP:
        return 1e-5+(PPO_LR-1e-5)*ep/PPO_WARMUP
    t=(ep-PPO_WARMUP)/(PPO_EPOCHS-PPO_WARMUP)
    return PPO_LR_MIN+0.5*(PPO_LR-PPO_LR_MIN)*(1+math.cos(math.pi*t))

def get_kl_coef(ep):
    t=min(1.0,(ep-1)/(PPO_EPOCHS*0.6))
    return KL_START+(KL_END-KL_START)*t

hist={"pol_loss":[],"val_loss":[],"entropy":[],"hold_pct":[],"kl":[],"val_ckpts":[]}
best_val_pnl=-1e9; best_ckpt_state=None; best_ckpt_epoch=0

for ep in range(1, PPO_EPOCHS+1):
    lr_ep=get_lr(ep); kl_ep=get_kl_coef(ep)
    for pg in ppo_optim.param_groups: pg["lr"]=lr_ep

    model.train()
    ep_pol=[]; ep_vl=[]; ep_ent=[]; ep_h=[]; ep_kl=[]
    starts=ep_starts.copy(); np.random.shuffle(starts)

    for ep_s in starts:
        xb_np = X_train[ep_s:ep_s+PPO_EPISODE]
        fwd_rets = fwd_ret_tr[ep_s:ep_s+PPO_EPISODE]
        xb = torch.tensor(xb_np, dtype=torch.float32, device=DEVICE)

        # ---- Recolectar trayectoria con politica actual ----
        model.eval()
        with torch.no_grad():
            logits_old, vals_old = model(xb)
            dist_old = torch.distributions.Categorical(logits=logits_old)
            actions_old = dist_old.sample()
            logp_old = dist_old.log_prob(actions_old)

            il_probs = F.softmax(model_il_ref.get_action_dist(xb).logits if False
                                 else model_il_ref(xb)[0], dim=1)

        acts_np = actions_old.cpu().numpy()
        rewards = np.zeros(PPO_EPISODE, dtype=np.float32); position=0
        for t in range(PPO_EPISODE):
            a=acts_np[t]; desired=1 if a==2 else (-1 if a==0 else 0)
            if desired!=position: position=desired
            rewards[t]=position*fwd_rets[t]*REWARD_SCALE
        ep_h.append((acts_np==LABEL_MAP["HOLD"]).sum()/PPO_EPISODE)

        # GAE
        with torch.no_grad():
            vals_np = vals_old.cpu().numpy()
        advantages = np.zeros(PPO_EPISODE, dtype=np.float32)
        gae=0.0
        for t in reversed(range(PPO_EPISODE)):
            next_val = vals_np[t+1] if t < PPO_EPISODE-1 else 0.0
            delta = rewards[t] + PPO_GAMMA*next_val - vals_np[t]
            gae = delta + PPO_GAMMA*PPO_LAMBDA*gae
            advantages[t] = gae
        returns = advantages + vals_np

        adv_t   = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
        adv_t   = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t   = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
        acts_t  = actions_old
        logp_old_t = logp_old

        # ---- PPO K mini-epochs ----
        model.train()
        for _ in range(PPO_K_EPOCHS):
            logits_new, vals_new = model(xb)
            dist_new = torch.distributions.Categorical(logits=logits_new)
            logp_new = dist_new.log_prob(acts_t)
            entropy  = dist_new.entropy().mean()

            ratio = torch.exp(logp_new - logp_old_t.detach())
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1-PPO_EPS_CLIP, 1+PPO_EPS_CLIP) * adv_t
            pol_loss  = -torch.min(surr1, surr2).mean()
            val_loss  = F.mse_loss(vals_new, ret_t)

            rl_probs = F.softmax(logits_new, dim=1)
            kl = F.kl_div(rl_probs.log(), il_probs.detach(), reduction="batchmean")

            loss = pol_loss + PPO_VAL_COEF*val_loss - PPO_ENT_COEF*entropy + kl_ep*kl

            ppo_optim.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(rl_params, PPO_GRAD_CLIP)
            ppo_optim.step()

        ep_pol.append(float(pol_loss.item()))
        ep_vl.append(float(val_loss.item()))
        ep_ent.append(float(entropy.item()))
        ep_kl.append(float(kl.item()))

    mp=np.mean(ep_pol); mv=np.mean(ep_vl); me=np.mean(ep_ent)
    mh=np.mean(ep_h); mk=np.mean(ep_kl)
    hist["pol_loss"].append(mp); hist["val_loss"].append(mv)
    hist["entropy"].append(me); hist["hold_pct"].append(mh); hist["kl"].append(mk)

    if ep % CKPT_EVERY == 0 or ep == PPO_EPOCHS:
        probs_v,preds_v = get_probs(model, X_val, y_val)
        res_v = sweep_thresholds(probs_v, preds_v, prices_val)
        vthr, vpnl = select_threshold(res_v, "pf")
        vr = res_v[vthr] if vthr else {}
        hist["val_ckpts"].append((ep, vpnl, vthr))
        if vpnl > best_val_pnl:
            best_val_pnl=vpnl; best_ckpt_state=copy.deepcopy(model.state_dict()); best_ckpt_epoch=ep
        n_t = vr.get("n_trades",0); wr=vr.get("win_rate",0)
        print(f"  {ep:3d}  pol={mp:+.4f} vl={mv:.4f} ent={me:.3f} hold%={mh*100:.1f}%  KL={mk:.5f}"
              f"  || VAL PF: thr={vthr} PnL=${vpnl:+.2f} WR={wr:.0f}% N={n_t}")
    else:
        print(f"  {ep:3d}  pol={mp:+.4f} vl={mv:.4f} ent={me:.3f} hold%={mh*100:.1f}%  KL={mk:.5f}")

print(f"\nMejor checkpoint VAL (PF): ep{best_ckpt_epoch}, PnL=${best_val_pnl:+.2f}")
torch.save(model.state_dict(), OUT_DIR/"model_ppo_last.pt")


# ============================================================
# 9. EVALUACION FINAL
# ============================================================

print("\n"+"="*60)
print("EVALUACION FINAL (threshold en VAL -> TEST)")
print("="*60)

def load_model(path_or_state):
    m=ActorCriticMLP(N_FEAT,HIDDEN_1,HIDDEN_2,HIDDEN_3,3,DROPOUT).to(DEVICE)
    if isinstance(path_or_state,dict): m.load_state_dict(path_or_state)
    else: m.load_state_dict(torch.load(path_or_state,map_location=DEVICE))
    return m

m_il   = load_model(OUT_DIR/"model_il.pt")
m_best = load_model(best_ckpt_state)
m_last = load_model(OUT_DIR/"model_ppo_last.pt")

exp_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO] VAL: ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}%  "
      f"TEST: ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}%")

models_eval={"IL": m_il, f"BestVal(ep{best_ckpt_epoch})": m_best, "LastEp": m_last}
all_res={}

print(f"\n{'Modelo':<22} {'Crit':>5} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-"*84)

for mname, m in models_eval.items():
    pv,predv=get_probs(m,X_val,y_val)
    pt,predt=get_probs(m,X_test,y_test)
    rv=sweep_thresholds(pv,predv,prices_val)
    rt=sweep_thresholds(pt,predt,prices_test)
    all_res[mname]={"val":rv,"test":rt}

    for crit in ["pf","pnl"]:
        vthr,_=select_threshold(rv,crit)
        vr=rv[vthr]; tr=rt[vthr]
        print(f"  {mname:<20} {crit:>5} {vthr:>8.3f} ${vr['pnl']:>+8,.2f} "
              f"${tr['pnl']:>+8,.2f} {tr['n_trades']:>6,} {tr['win_rate']:>6.1f}% {tr['profit_factor']:>5.2f}")

print(f"\n--- Upper bound (thr en TEST) ---")
for mname,d in all_res.items():
    bt,_=select_threshold(d["test"],"pf")
    tr=d["test"][bt]
    print(f"  {mname:<22} thr={bt:.3f}  TEST PnL=${tr['pnl']:>+8,.2f}  N={tr['n_trades']:,}  WR={tr['win_rate']:.1f}%  PF={tr['profit_factor']:.2f}")


# ============================================================
# 10. TABLA DETALLADA BestVal
# ============================================================

print(f"\n{'='*60}")
bm=f"BestVal(ep{best_ckpt_epoch})"
rv=all_res[bm]["val"]; rt=all_res[bm]["test"]
print(f"DETALLE: {bm}")
print(f"{'='*60}")
print(f"{'Thr':>7}  {'VAL N':>7} {'VAL WR':>7} {'VAL PF':>6} {'VAL PnL':>10}   {'TST N':>7} {'TST WR':>7} {'TST PF':>6} {'TST PnL':>10}")
for thr in CONF_THRESHOLDS:
    vr_=rv[thr]; tr_=rt[thr]
    if vr_["n_trades"]==0 and tr_["n_trades"]==0: continue
    vm="*" if vr_["pnl"]>0 else " "; tm="*" if tr_["pnl"]>0 else " "
    print(f"  {thr:6.3f}  {vr_['n_trades']:>6,} {vr_['win_rate']:>6.1f}% {vr_['profit_factor']:>5.2f}{vm}"
          f" ${vr_['pnl']:>+8,.2f}   {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% "
          f"{tr_['profit_factor']:>5.2f}{tm} ${tr_['pnl']:>+8,.2f}")


# ============================================================
# 11. PLOTS
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))

axes[0,0].plot(il_hist["val_acc"],color="royalblue",label="val_acc")
axes[0,0].plot(il_hist["val_f1"],color="orange",label="val_f1")
axes[0,0].set_title("IL: val acc/f1"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)

axes[0,1].plot(hist["pol_loss"],color="darkorange",label="policy")
ax2=axes[0,1].twinx()
ax2.plot(hist["val_loss"],color="gray",ls="--",alpha=0.6,label="value")
axes[0,1].set_title("PPO: policy + value loss"); axes[0,1].grid(alpha=0.3)

ckpt_ep=[x[0] for x in hist["val_ckpts"]]
ckpt_pnl=[x[1] for x in hist["val_ckpts"]]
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
axes[1,1].axhline(50,color="red",ls="--",alpha=0.4)
axes[1,1].set_title("WinRate VAL vs TEST"); axes[1,1].legend(); axes[1,1].grid(alpha=0.3)

axes[1,2].plot(thrs_p,[rv[t]["pnl"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,2].plot(thrs_p,[rt[t]["pnl"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,2].axhline(0,color="black")
axes[1,2].set_title("PnL VAL vs TEST"); axes[1,2].legend(); axes[1,2].grid(alpha=0.3)

plt.suptitle(f"v3k — PPO + ActorCritic MLP({HIDDEN_1}-{HIDDEN_2}-{HIDDEN_3}) + GAE")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png",dpi=110)

# Guardar
vthr_f,_=select_threshold(all_res[bm]["val"],"pf")
tr_f=all_res[bm]["test"][vthr_f]
torch.save({
    "state_dict":best_ckpt_state,"feature_cols":FEATURE_COLS,
    "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
    "clip_lo":lo_c.tolist(),"clip_hi":hi_c.tolist(),"medians":meds.tolist(),
    "label_map":LABEL_MAP,"threshold":vthr_f,
    "config":{"h1":HIDDEN_1,"h2":HIDDEN_2,"h3":HIDDEN_3,"dropout":DROPOUT},
    "version":"3k",
},OUT_DIR/"model_final.pt")

summary={
    "version":"3k","best_ckpt_epoch":best_ckpt_epoch,
    "val_threshold":float(vthr_f),"threshold_criterion":"pf_val",
    "test_pnl_clean":float(tr_f["pnl"]),"test_wr_clean":float(tr_f["win_rate"]),
    "test_pf_clean":float(tr_f["profit_factor"]),"test_n_trades":int(tr_f["n_trades"]),
    "expert_test_pnl":float(exp_test["pnl"]),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3k"); print(f"{'='*60}")
print(f"  Threshold VAL (PF): {vthr_f}")
print(f"  TEST PnL:    ${tr_f['pnl']:+,.2f}")
print(f"  TEST WR:     {tr_f['win_rate']:.1f}%")
print(f"  TEST trades: {tr_f['n_trades']}")
print(f"  TEST PF:     {tr_f['profit_factor']:.2f}")
print(f"  Experto:     ${exp_test['pnl']:+,.2f}")
print("\nListo.")
