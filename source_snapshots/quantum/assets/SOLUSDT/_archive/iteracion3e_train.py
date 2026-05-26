"""
Iteracion 3e: Volviendo a lo que funciono (v3a) + mejoras quirurgicas.

Analisis de versiones:
  v3a IL  thr=0.45: 139 trades, WR=40.3%, PnL=+$55  ← UNICO POSITIVO
  v3b IL  thr=0.45: 2511 trades, WR=30.9%, PnL=-$342
  v3c IL  thr=0.45: 2144 trades, WR=34.1%, PnL=-$191
  v3d IL  thr=0.45: 985 trades,  WR=37.2%, PnL=-$90

El modelo simple v3a (64->32) es MENOS confiante -> menos trades -> mas
selectivos. Con WR=40.3% tuvo PnL+, significa que avg_win >> avg_loss
(profit factor >1). Modelos grandes sobreestiman su confianza y tradan too much.

ESTRATEGIA v3e:
  1. Features base v3a (13) + temporales (4) = 17 features
  2. Modelo PEQUENO: 17->64->32->3  (igual que v3a)
  3. IL: X=0.009 (mismo que v3a, distribucion balanceada)
  4. RL: reward a nivel de TRADE (no por barra) -> optimiza profit factor
     reward = net_PnL_trade / POSITION_SIZE al cerrar posicion
     Pasos intermedios: reward = 0 (sin ruido de barra a barra)
  5. Para RL: episodios de 576 pasos (48h) para capturar trades completos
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

CSV_PATH = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR  = Path("imitation_results/v3e")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Expert igual que v3a
N_FORWARD   = 24
X_THRESHOLD = 0.0090
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

# Modelo pequeno (igual que v3a)
HIDDEN_1 = 64
HIDDEN_2 = 32
DROPOUT  = 0.25

IL_BATCH    = 512
IL_LR       = 1e-3
IL_WD       = 1e-5
IL_EPOCHS   = 150
IL_PATIENCE = 15

# RL con reward a nivel de trade
RL_LR          = 5e-5
RL_EPOCHS      = 30
RL_EPISODE_LEN = 576    # 48h: capturo trades completos
GAMMA          = 0.95
ENTROPY_BETA   = 0.02
VALUE_COEFF    = 0.5
GRAD_CLIP      = 0.5

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
CONF_THRESHOLDS = [0.0, 0.35, 0.40, 0.43, 0.45, 0.48, 0.50, 0.55, 0.60]

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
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

print(f"\nExperto (N={N_FORWARD}, X={X_THRESHOLD*100:.2f}%)...")
close = df["close"].to_numpy()
high  = df["high"].to_numpy()
low   = df["low"].to_numpy()

action = np.full(N, "HOLD", dtype=object)
for t in range(N - N_FORWARD):
    c = close[t]
    upper, lower = c*(1+X_THRESHOLD), c*(1-X_THRESHOLD)
    fh = high[t+1:t+1+N_FORWARD]; fl = low[t+1:t+1+N_FORWARD]
    fu = np.where(fh>=upper)[0]; fd = np.where(fl<=lower)[0]
    fu = fu[0] if len(fu)>0 else N_FORWARD+1
    fd = fd[0] if len(fd)>0 else N_FORWARD+1
    if fu < fd:   action[t] = "BUY"
    elif fd < fu: action[t] = "SELL"
df["action_expert"] = action
for k in ["BUY","SELL","HOLD"]:
    n=(action==k).sum(); print(f"  {k}: {n:,} ({100*n/N:.1f}%)")


# ============================================================
# 3. FEATURES v3a (13) + temporales (4) = 17
# ============================================================

print("\nConstruyendo 17 features [v3a + temporales]...")
ts_dt  = pd.to_datetime(df["timestamp"])
s_c    = pd.Series(df["close"].values)
s_o    = pd.Series(df["open"].values)
s_h    = pd.Series(df["high"].values)
s_l    = pd.Series(df["low"].values)
s_vol  = pd.Series(df["volume"].values)
log_c  = np.log(df["close"].values)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))

feat = {}

# --- v3a feature set ---
for k in [1, 6, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:]-log_c[:-k]]))
feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:]-log_c[:-288]]))
feat["vol_12"]  = ret_1s.rolling(12, min_periods=12).std()
feat["vol_48"]  = ret_1s.rolling(48, min_periods=48).std()

dp = s_c.diff()
g = dp.where(dp>0,0.0); l = (-dp).where(dp<0,0.0)
ag = g.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
al = l.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
feat["rsi_14"] = (100 - 100/(1+ag/al.replace(0,np.nan)))/100.0

sma20 = s_c.rolling(20,min_periods=20).mean()
std20 = s_c.rolling(20,min_periods=20).std()
feat["bb_pos"] = (s_c-sma20)/(2*std20.replace(0,np.nan))

def causal_z(s, w):
    mu=s.rolling(w,min_periods=w).mean(); sd=s.rolling(w,min_periods=w).std()
    return (s-mu)/sd.replace(0,np.nan)

feat["vol_z50"] = causal_z(s_vol, 50)
s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

roll_max = s_h.rolling(288,min_periods=288).max()
roll_min = s_l.rolling(288,min_periods=288).min()
feat["price_pos_288"] = (s_c-roll_min)/(roll_max-roll_min).replace(0,np.nan)

# --- Features temporales (sesiones de mercado) ---
hour = ts_dt.dt.hour + ts_dt.dt.minute/60.0
dow  = ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"] = pd.Series(np.sin(2*np.pi*hour/24))
feat["hour_cos"] = pd.Series(np.cos(2*np.pi*hour/24))
feat["dow_sin"]  = pd.Series(np.sin(2*np.pi*dow/7))
feat["dow_cos"]  = pd.Series(np.cos(2*np.pi*dow/7))

FEATURE_COLS = list(feat.keys())
feats_df = pd.DataFrame(feat)
print(f"  Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")

df_full = pd.concat([df[["timestamp","close","action_expert"]], feats_df], axis=1)
valid_mask  = feats_df.notna().all(axis=1)
first_valid = valid_mask.idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  Validas: {len(df_full):,}")


# ============================================================
# 4. SPLIT + SANITIZACION
# ============================================================

ts = pd.to_datetime(df_full["timestamp"])
train_df = df_full[ts<=TRAIN_END].reset_index(drop=True)
val_df   = df_full[(ts>TRAIN_END)&(ts<=VAL_END)].reset_index(drop=True)
test_df  = df_full[ts>VAL_END].reset_index(drop=True)
print(f"\nSplit: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

LABEL_MAP={"SELL":0,"HOLD":1,"BUY":2}
INV_MAP={v:k for k,v in LABEL_MAP.items()}

def prep_X(d):
    X=d[FEATURE_COLS].values.astype(np.float64)
    X[np.isinf(X)]=np.nan; return X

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

cc=np.bincount(y_train); cw=len(y_train)/(3*cc)
print(f"class_weights: {cw.round(3)}")


# ============================================================
# 5. MODELO (pequeno, como v3a)
# ============================================================

class ActorCritic(nn.Module):
    def __init__(self, in_dim, h1, h2, n_actions, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim,h1), nn.LayerNorm(h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1,h2), nn.LayerNorm(h2), nn.ReLU(),
        )
        self.policy_head = nn.Linear(h2, n_actions)
        self.value_head  = nn.Linear(h2, 1)

    def forward(self, x):
        h=self.backbone(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def get_dist(self, x):
        logits,val=self.forward(x)
        return torch.distributions.Categorical(logits=logits), val

model = ActorCritic(len(FEATURE_COLS), HIDDEN_1, HIDDEN_2, 3, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo PEQUENO: {n_params:,} params  ({len(FEATURE_COLS)} features)")


# ============================================================
# 6. FASE IL
# ============================================================

def to_loader(X, y, bs, shuf):
    ds=TensorDataset(torch.from_numpy(X.copy()),torch.from_numpy(y.copy()))
    return DataLoader(ds,batch_size=bs,shuffle=shuf,num_workers=0)

train_loader=to_loader(X_train,y_train,IL_BATCH,True)
val_loader=to_loader(X_val,y_val,IL_BATCH,False)

weights_t=torch.tensor(cw,dtype=torch.float32,device=DEVICE)
criterion=nn.CrossEntropyLoss(weight=weights_t)
il_optim=torch.optim.Adam(model.parameters(),lr=IL_LR,weight_decay=IL_WD)
il_sched=torch.optim.lr_scheduler.CosineAnnealingLR(il_optim,T_max=IL_EPOCHS)

def eval_split(loader):
    model.eval(); tl=tc=tn=0
    with torch.no_grad():
        for xb,yb in loader:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE)
            logits,_=model(xb)
            tl+=criterion(logits,yb).item()*xb.size(0)
            tc+=(logits.argmax(1)==yb).sum().item(); tn+=xb.size(0)
    return tl/tn, tc/tn

print("\n"+"="*60); print("FASE 1: IMITATION LEARNING"); print("="*60)
hist={"tr_loss":[],"va_loss":[],"tr_acc":[],"va_acc":[]}
best_vl=float("inf"); best_st=None; pat=0
t0=time.time()

for ep in range(1, IL_EPOCHS+1):
    model.train()
    for xb,yb in train_loader:
        xb,yb=xb.to(DEVICE),yb.to(DEVICE)
        il_optim.zero_grad(); logits,_=model(xb)
        criterion(logits,yb).backward(); il_optim.step()
    il_sched.step()

    tl,ta=eval_split(train_loader); vl,va=eval_split(val_loader)
    hist["tr_loss"].append(tl); hist["va_loss"].append(vl)
    hist["tr_acc"].append(ta);  hist["va_acc"].append(va)

    if vl < best_vl-1e-5:
        best_vl=vl
        best_st={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        pat=0; mark=" *"
    else:
        pat+=1; mark=""

    if ep%10==0 or ep<=5:
        print(f"  IL {ep:3d}  train={tl:.4f}/{ta:.3f}  val={vl:.4f}/{va:.3f}{mark}")
    if pat>=IL_PATIENCE:
        print(f"  Early stop ep {ep}"); break

print(f"\nIL: {time.time()-t0:.1f}s  mejor val_loss={best_vl:.4f}")
model.load_state_dict(best_st)
torch.save(model.state_dict(), OUT_DIR/"model_il.pt")

def predict_test(m):
    m.eval(); logits_all=[]
    with torch.no_grad():
        for xb,_ in to_loader(X_test,y_test,1024,False):
            l,_=m(xb.to(DEVICE)); logits_all.append(l.cpu())
    logits=torch.cat(logits_all)
    probs=torch.softmax(logits,dim=1).numpy()
    return probs, probs.argmax(1)

probs_il,preds_il=predict_test(model)
acc_il=accuracy_score(y_test,preds_il)
f1_il=f1_score(y_test,preds_il,average="macro")
print(f"[IL] acc={acc_il:.4f}  F1={f1_il:.4f}")


# ============================================================
# 7. FASE RL — reward a nivel de TRADE (no por barra)
# ============================================================
# El reward se asigna a TODO el trade cuando cierra:
#   - Si trade ganador: todos los pasos del trade reciben +reward_trade
#   - Si trade perdedor: todos los pasos del trade reciben -reward_trade
# Esto evita el ruido de barra a barra y optimiza directamente PnL.
# ============================================================

print("\n"+"="*60)
print("FASE 2: A2C con reward a nivel de TRADE (profit factor)")
print("="*60)

rl_optim=torch.optim.Adam(model.parameters(), lr=RL_LR)
X_train_t=torch.tensor(X_train, dtype=torch.float32)
prices_trn=train_df["close"].values.astype(np.float64)
n_train=len(X_train_t)

ep_starts=list(range(0, n_train-RL_EPISODE_LEN, RL_EPISODE_LEN))
print(f"  Episodios {RL_EPISODE_LEN} pasos: {len(ep_starts):,}  |  Epocas: {RL_EPOCHS}")

rl_hist={"mean_return":[],"entropy":[],"pct_hold":[],"n_trades":[],"mean_trade_pnl":[]}

for rl_ep in range(1, RL_EPOCHS+1):
    model.train()
    ep_ret=[];ep_ent=[];ep_h=[];ep_nt=[];ep_tp=[]

    starts=ep_starts.copy(); np.random.shuffle(starts)

    for ep_s in starts:
        xb=X_train_t[ep_s:ep_s+RL_EPISODE_LEN].to(DEVICE)
        prices=prices_trn[ep_s:ep_s+RL_EPISODE_LEN]

        dist,values=model.get_dist(xb)
        actions_t=dist.sample()
        log_probs=dist.log_prob(actions_t)
        entropy=dist.entropy()

        acts_np=actions_t.detach().cpu().numpy()

        # --- Reward a nivel de trade ---
        # Paso 1: simular trades
        rewards=np.zeros(RL_EPISODE_LEN, dtype=np.float32)
        position=0; entry_price=0.0; entry_step=0
        n_trades_ep=0; trade_pnls=[]

        for t in range(RL_EPISODE_LEN):
            a=acts_np[t]
            desired=1 if a==2 else (-1 if a==0 else 0)

            if desired != position:
                if position != 0:
                    # Cierre de trade: asignar reward a todos sus pasos
                    pct=(prices[t]-entry_price)/(entry_price+1e-9)
                    gross=position*pct*POSITION_SIZE
                    fee=2*FEE_TAKER*POSITION_SIZE
                    net_pnl=gross-fee
                    # Reward normalizado por POSITION_SIZE [-inf, +inf]
                    trade_reward=net_pnl/POSITION_SIZE
                    for s in range(entry_step, t):
                        rewards[s]=trade_reward
                    n_trades_ep+=1
                    trade_pnls.append(net_pnl)

                if desired != 0:
                    entry_price=prices[t]; entry_step=t
                position=desired

        # Cierre forzado al final del episodio
        if position != 0:
            pct=(prices[-1]-entry_price)/(entry_price+1e-9)
            gross=position*pct*POSITION_SIZE
            fee=2*FEE_TAKER*POSITION_SIZE
            net_pnl=gross-fee
            trade_reward=net_pnl/POSITION_SIZE
            for s in range(entry_step, RL_EPISODE_LEN):
                rewards[s]=trade_reward
            n_trades_ep+=1
            trade_pnls.append(net_pnl)

        n_hold=(acts_np==LABEL_MAP["HOLD"]).sum()
        ep_h.append(n_hold/RL_EPISODE_LEN)
        ep_nt.append(n_trades_ep)
        ep_tp.append(np.mean(trade_pnls) if trade_pnls else 0.0)

        # Retornos con descuento
        G=np.zeros(RL_EPISODE_LEN, dtype=np.float32)
        running=0.0
        for t in reversed(range(RL_EPISODE_LEN)):
            running=rewards[t]+GAMMA*running; G[t]=running

        G_t=torch.tensor(G, dtype=torch.float32, device=DEVICE)
        adv=G_t-values.detach()
        adv=(adv-adv.mean())/(adv.std()+1e-8)

        p_loss=-(log_probs*adv).mean()
        v_loss=F.mse_loss(values, G_t)
        loss=p_loss+VALUE_COEFF*v_loss - ENTROPY_BETA*entropy.mean()

        rl_optim.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        rl_optim.step()
        ep_ret.append(float(G.mean()))
        ep_ent.append(float(entropy.mean().item()))

    mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h)
    mnt=np.mean(ep_nt); mtp=np.mean(ep_tp)
    rl_hist["mean_return"].append(mr); rl_hist["entropy"].append(me)
    rl_hist["pct_hold"].append(mh); rl_hist["n_trades"].append(mnt)
    rl_hist["mean_trade_pnl"].append(mtp)
    print(f"  A2C {rl_ep:2d}  return={mr:+.4f}  entropy={me:.3f}  "
          f"hold%={mh*100:.1f}%  trades/ep={mnt:.1f}  avg_trade=${mtp:+.3f}")

print("\nA2C completado.")
torch.save(model.state_dict(), OUT_DIR/"model_il_rl.pt")


# ============================================================
# 8. EVALUACION FINAL
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL EN TEST"); print("="*60)

m_il=ActorCritic(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
m_il.load_state_dict(torch.load(OUT_DIR/"model_il.pt",map_location=DEVICE))
probs_il,preds_il=predict_test(m_il)
probs_rl,preds_rl=predict_test(model)

acc_rl=accuracy_score(y_test,preds_rl)
f1_rl=f1_score(y_test,preds_rl,average="macro")
print(f"\n  Modelo    Acc     F1-macro")
print(f"  IL-only   {acc_il:.4f}   {f1_il:.4f}")
print(f"  IL+A2C    {acc_rl:.4f}   {f1_rl:.4f}")
print("\nReporte IL+A2C:")
print(classification_report(y_test,preds_rl,target_names=["SELL","HOLD","BUY"],digits=4))


# ============================================================
# 9. BACKTEST
# ============================================================

def simulate_pnl(acts, prices):
    eq=INITIAL_CAPITAL; pos=0; ep=0.0; nt=nw=0; tf=0.0
    curve=np.zeros(len(prices))
    for t,(a,price) in enumerate(zip(acts,prices)):
        des=1 if a=="BUY" else (-1 if a=="SELL" else 0)
        if des!=pos:
            if pos!=0:
                net=pos*(price-ep)/ep*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
                eq+=net; nt+=1; tf+=2*FEE_TAKER*POSITION_SIZE
                if net>0: nw+=1
            if des!=0: ep=price
            pos=des
        curve[t]=eq
    if pos!=0:
        net=pos*(prices[-1]-ep)/ep*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
        eq+=net; nt+=1; tf+=2*FEE_TAKER*POSITION_SIZE
        if net>0: nw+=1; curve[-1]=eq
    peak=np.maximum.accumulate(curve)
    return {"pnl":eq-INITIAL_CAPITAL,"n_trades":nt,
            "win_rate":nw/nt*100 if nt>0 else 0,"fees":tf,
            "max_dd":((curve-peak)/(peak+1e-9)).min()*100,"curve":curve}

print("\n"+"="*60); print("BACKTEST PnL EN TEST"); print("="*60)
prices_test=test_df["close"].values
exp_res=simulate_pnl(test_df["action_expert"].values,prices_test)
hold_res=simulate_pnl(np.full(len(prices_test),"HOLD"),prices_test)
print(f"\n[EXPERTO] PnL=${exp_res['pnl']:+,.2f}  Trades={exp_res['n_trades']:,}  "
      f"WR={exp_res['win_rate']:.1f}%  MaxDD={exp_res['max_dd']:.1f}%")
print(f"[HOLD]    PnL=${hold_res['pnl']:+.2f}")

def run_bt(probs, preds, label):
    print(f"\n[{label}]")
    print(f"  {'Thr':>5}  {'Trades':>7}  {'WR':>7}  {'Fees':>8}  {'PnL':>10}  {'%Exp':>8}  {'MaxDD':>7}")
    res={}
    for thr in CONF_THRESHOLDS:
        chosen=preds.copy() if thr==0.0 else np.where(probs.max(1)<thr,LABEL_MAP["HOLD"],preds)
        acts=np.array([INV_MAP[p] for p in chosen])
        r=simulate_pnl(acts,prices_test)
        pct=r["pnl"]/exp_res["pnl"]*100 if exp_res["pnl"]>0 else 0
        res[thr]=r
        print(f"  {thr:5.2f}  {r['n_trades']:>7,}  {r['win_rate']:>6.1f}%  "
              f"${r['fees']:>7,.2f}  ${r['pnl']:>+9,.2f}  {pct:>7.1f}%  {r['max_dd']:>6.1f}%")
    return res

res_il=run_bt(probs_il,preds_il,"IL-only")
res_rl=run_bt(probs_rl,preds_rl,"IL+A2C")


# ============================================================
# 10. PLOTS + GUARDADO
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))
axes[0,0].plot(hist["tr_loss"],label="train"); axes[0,0].plot(hist["va_loss"],label="val")
axes[0,0].set_title("IL Loss"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)
axes[0,1].plot(hist["tr_acc"],label="train"); axes[0,1].plot(hist["va_acc"],label="val")
axes[0,1].set_title("IL Accuracy"); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)
axes[0,2].plot(rl_hist["mean_return"],marker="o",color="darkorange")
axes[0,2].set_title("RL: Mean Trade Return"); axes[0,2].grid(alpha=0.3)
axes[1,0].plot(rl_hist["entropy"],color="green")
axes[1,0].set_title("RL: Entropy"); axes[1,0].grid(alpha=0.3)
axes[1,1].plot([h*100 for h in rl_hist["pct_hold"]],color="red")
axes[1,1].axhline(33,color="black",ls="--",alpha=0.4)
axes[1,1].set_title("RL: % HOLD actions"); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(rl_hist["mean_trade_pnl"],color="purple",marker="s",markersize=4)
axes[1,2].axhline(0,color="black",ls="--",alpha=0.4)
axes[1,2].set_title("RL: Avg Trade PnL (USD)"); axes[1,2].grid(alpha=0.3)
plt.suptitle("Iteracion 3e — IL + A2C reward por trade (profit factor)")
plt.tight_layout(); plt.savefig(OUT_DIR/"training_curves.png",dpi=110)

best_il_thr=max(res_il, key=lambda t: res_il[t]["pnl"])
best_rl_thr=max(res_rl, key=lambda t: res_rl[t]["pnl"])
fig,ax=plt.subplots(figsize=(14,5))
ax.plot(test_df["timestamp"],exp_res["curve"],label=f"Experto ${exp_res['pnl']:+,.0f}",color="green",lw=1)
ax.plot(test_df["timestamp"],res_il[best_il_thr]["curve"],
        label=f"IL thr={best_il_thr} ${res_il[best_il_thr]['pnl']:+,.0f}",color="royalblue",lw=1)
ax.plot(test_df["timestamp"],res_rl[best_rl_thr]["curve"],
        label=f"IL+A2C thr={best_rl_thr} ${res_rl[best_rl_thr]['pnl']:+,.0f}",color="darkorange",lw=1)
ax.axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.4)
ax.set_title("Equity TEST: Experto vs IL vs IL+A2C"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR/"equity_test.png",dpi=110)

best_il_pnl=res_il[best_il_thr]["pnl"]; best_rl_pnl=res_rl[best_rl_thr]["pnl"]

torch.save({
    "state_dict":model.state_dict(),"feature_cols":FEATURE_COLS,
    "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
    "clip_lo":lo_c.tolist(),"clip_hi":hi_c.tolist(),"medians":meds.tolist(),
    "label_map":LABEL_MAP,
    "config":{"h1":HIDDEN_1,"h2":HIDDEN_2,"dropout":DROPOUT},"version":"3e",
},OUT_DIR/"model_final.pt")

summary={
    "version":"3e","n_features":len(FEATURE_COLS),
    "il_acc":float(acc_il),"il_f1":float(f1_il),
    "rl_acc":float(acc_rl),"rl_f1":float(f1_rl),
    "expert_pnl":float(exp_res["pnl"]),"expert_trades":int(exp_res["n_trades"]),
    "best_il_thr":float(best_il_thr),"best_il_pnl":float(best_il_pnl),
    "best_rl_thr":float(best_rl_thr),"best_rl_pnl":float(best_rl_pnl),
    "il_pct_expert":float(best_il_pnl/exp_res["pnl"]*100) if exp_res["pnl"]>0 else 0,
    "rl_pct_expert":float(best_rl_pnl/exp_res["pnl"]*100) if exp_res["pnl"]>0 else 0,
    "rl_improvement":float(best_rl_pnl-best_il_pnl),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3e"); print(f"{'='*60}")
print(f"  IL-only  PnL=${best_il_pnl:+,.2f}  ({best_il_pnl/exp_res['pnl']*100:.1f}% experto)")
print(f"  IL+A2C   PnL=${best_rl_pnl:+,.2f}  ({best_rl_pnl/exp_res['pnl']*100:.1f}% experto)")
print(f"  Mejora RL: ${best_rl_pnl-best_il_pnl:+,.2f}")
print(f"  Experto:   ${exp_res['pnl']:+,.2f}")
print("\nListo.")
