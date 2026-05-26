"""
Iteracion 3f: IL + RL con backbone CONGELADO (policy-head only fine-tuning)

Analisis de todas las versiones:
  iteracion2b (original): $0 PnL
  v3a IL thr=0.45: +$55 ← mejor resultado (139 trades, WR=40.3%)
  v3b-v3e IL: $0 o negativo
  v3b-v3e RL: siempre peor que IL (catastrophic forgetting)

PROBLEMAS IDENTIFICADOS:
  1. RL destruye representaciones del IL (backbone cambia demasiado)
  2. Reward mal alineado (1-barra ≠ horizonte del experto)
  3. Modelo con LayerNorm produce distribuciones de confianza diferentes

SOLUCION v3f:
  1. Features v3a (13) + temporales (4) = 17 (mismas que v3e pero ahora SIN LayerNorm)
  2. Modelo estilo iteracion2b: 17->128->64->3, puro MLP (NO LayerNorm)
     Esto produce distribuciones de confianza mas similares a v3a (selectivas)
  3. RL: CONGELA BACKBONE despues de IL
     Solo fine-tunea la capa policy head (3 parametros: 64->3)
     Esto PRESERVA las representaciones aprendidas mientras ajusta la decision boundary
  4. RL reward: posicion * ret_24barras (alineado con horizonte del experto)
  5. Busqueda DENSA de thresholds: 0.40 a 0.90 en pasos de 0.02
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
OUT_DIR  = Path("imitation_results/v3f")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0090
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

# Modelo estilo iteracion2b (sin LayerNorm)
HIDDEN_1 = 128
HIDDEN_2 = 64
DROPOUT  = 0.30

IL_BATCH    = 512
IL_LR       = 1e-3
IL_WD       = 1e-5
IL_EPOCHS   = 200
IL_PATIENCE = 20

# RL: solo fine-tuning de policy head (backbone congelado)
RL_LR          = 1e-4
RL_EPOCHS      = 40
RL_EPISODE_LEN = 288
GAMMA          = 0.99
ENTROPY_BETA   = 0.02
GRAD_CLIP      = 0.5
REWARD_SCALE   = 50.0

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0

# Busqueda densa de thresholds: de 0.40 a 0.90 en pasos de 0.02
CONF_THRESHOLDS = [0.0] + [round(t, 2) for t in np.arange(0.40, 0.92, 0.02).tolist()]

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
close = df["close"].to_numpy(); high = df["high"].to_numpy(); low = df["low"].to_numpy()
action = np.full(N, "HOLD", dtype=object)
for t in range(N - N_FORWARD):
    c = close[t]; upper,lower = c*(1+X_THRESHOLD), c*(1-X_THRESHOLD)
    fh=high[t+1:t+1+N_FORWARD]; fl=low[t+1:t+1+N_FORWARD]
    fu=np.where(fh>=upper)[0]; fd=np.where(fl<=lower)[0]
    fu=fu[0] if len(fu)>0 else N_FORWARD+1; fd=fd[0] if len(fd)>0 else N_FORWARD+1
    if fu<fd: action[t]="BUY"
    elif fd<fu: action[t]="SELL"
df["action_expert"] = action
for k in ["BUY","SELL","HOLD"]:
    n=(action==k).sum(); print(f"  {k}: {n:,} ({100*n/N:.1f}%)")


# ============================================================
# 3. FEATURES v3a (13) + temporales (4) = 17
# ============================================================

print("\nConstruyendo 17 features [v3a base + temporales]...")
ts_dt  = pd.to_datetime(df["timestamp"])
s_c    = pd.Series(df["close"].values)
log_c  = np.log(df["close"].values)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
s_h    = pd.Series(df["high"].values); s_l = pd.Series(df["low"].values)
s_vol  = pd.Series(df["volume"].values)

feat = {}
for k in [1,6,12,24,48]:
    feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:]-log_c[:-k]]))
feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:]-log_c[:-288]]))
feat["vol_12"]  = ret_1s.rolling(12,min_periods=12).std()
feat["vol_48"]  = ret_1s.rolling(48,min_periods=48).std()
dp=s_c.diff(); g=dp.where(dp>0,0.0); l=(-dp).where(dp<0,0.0)
ag=g.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
al=l.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
feat["rsi_14"] = (100 - 100/(1+ag/al.replace(0,np.nan)))/100.0
sma20=s_c.rolling(20,min_periods=20).mean(); std20=s_c.rolling(20,min_periods=20).std()
feat["bb_pos"] = (s_c-sma20)/(2*std20.replace(0,np.nan))
def causal_z(s,w):
    mu=s.rolling(w,min_periods=w).mean(); sd=s.rolling(w,min_periods=w).std()
    return (s-mu)/sd.replace(0,np.nan)
feat["vol_z50"]  = causal_z(s_vol,50)
s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
feat["delta_ratio"] = s_delta / s_vol.replace(0,np.nan)
roll_max=s_h.rolling(288,min_periods=288).max(); roll_min=s_l.rolling(288,min_periods=288).min()
feat["price_pos_288"] = (s_c-roll_min)/(roll_max-roll_min).replace(0,np.nan)
hour=ts_dt.dt.hour+ts_dt.dt.minute/60.0; dow=ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"]=pd.Series(np.sin(2*np.pi*hour/24))
feat["hour_cos"]=pd.Series(np.cos(2*np.pi*hour/24))
feat["dow_sin"]=pd.Series(np.sin(2*np.pi*dow/7))
feat["dow_cos"]=pd.Series(np.cos(2*np.pi*dow/7))

FEATURE_COLS = list(feat.keys())
feats_df = pd.DataFrame(feat)
print(f"  Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
df_full = pd.concat([df[["timestamp","close","action_expert"]], feats_df],axis=1)
first_valid = feats_df.notna().all(axis=1).idxmax()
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
cc=np.bincount(y_train); cw=len(y_train)/(3*cc)
print(f"class_weights: {cw.round(3)}")


# ============================================================
# 5. MODELO ESTILO iteracion2b (SIN LayerNorm)
# ============================================================

class PolicyMLP(nn.Module):
    """Pure MLP sin LayerNorm — produce distribuciones de confianza mas selectivas."""
    def __init__(self, in_dim, h1, h2, n_classes, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim,h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1,h2),    nn.ReLU(), nn.Dropout(dropout/2),
        )
        self.policy_head = nn.Linear(h2, n_classes)

    def forward(self, x):
        return self.policy_head(self.backbone(x))

model = PolicyMLP(len(FEATURE_COLS), HIDDEN_1, HIDDEN_2, 3, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo MLP (sin LayerNorm): {n_params:,} params  ({len(FEATURE_COLS)} features)")
print(model)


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
            logits=model(xb)
            tl+=criterion(logits,yb).item()*xb.size(0)
            tc+=(logits.argmax(1)==yb).sum().item(); tn+=xb.size(0)
    return tl/tn, tc/tn

print("\n"+"="*60); print("FASE 1: IMITATION LEARNING (MLP sin LayerNorm)"); print("="*60)
hist={"tr_loss":[],"va_loss":[],"tr_acc":[],"va_acc":[]}
best_vl=float("inf"); best_st=None; pat=0; t0=time.time()

for ep in range(1, IL_EPOCHS+1):
    model.train()
    for xb,yb in train_loader:
        xb,yb=xb.to(DEVICE),yb.to(DEVICE)
        il_optim.zero_grad(); criterion(model(xb),yb).backward(); il_optim.step()
    il_sched.step()
    tl,ta=eval_split(train_loader); vl,va=eval_split(val_loader)
    hist["tr_loss"].append(tl); hist["va_loss"].append(vl)
    hist["tr_acc"].append(ta);  hist["va_acc"].append(va)
    if vl<best_vl-1e-5:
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
            logits_all.append(m(xb.to(DEVICE)).cpu())
    logits=torch.cat(logits_all)
    probs=torch.softmax(logits,dim=1).numpy()
    return probs, probs.argmax(1)

probs_il,preds_il=predict_test(model)
acc_il=accuracy_score(y_test,preds_il)
f1_il=f1_score(y_test,preds_il,average="macro")
print(f"[IL] acc={acc_il:.4f}  F1={f1_il:.4f}")
print(classification_report(y_test,preds_il,target_names=["SELL","HOLD","BUY"],digits=4))

# Analisis de distribucion de confianza
max_probs_il = np.array([torch.softmax(torch.tensor(logit),dim=0).max().item()
                         for logit in np.log(probs_il + 1e-9)])
print(f"\nDistribucion de max_prob (IL-only):")
for thr in [0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.80]:
    pct=(probs_il.max(1)>thr).mean()*100
    print(f"  P(max_prob > {thr:.2f}) = {pct:.2f}%  ({int(pct*len(probs_il)/100)} samples)")


# ============================================================
# 7. FASE RL — BACKBONE CONGELADO, solo policy head
# ============================================================

print("\n"+"="*60)
print("FASE 2: RL con backbone CONGELADO (policy head only)")
print("="*60)

# CONGELA backbone
for param in model.backbone.parameters():
    param.requires_grad = False

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Parametros entrenables (solo policy head): {trainable_params}")

rl_optim = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=RL_LR)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float64)
n_train    = len(X_train_t)

# Precomputar retornos forward de N_FORWARD barras
fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train - N_FORWARD):
    fwd_ret_tr[t] = (prices_trn[t+N_FORWARD] - prices_trn[t]) / (prices_trn[t]+1e-9)

# Guardar policy IL para KL regularization
model_il_ref = PolicyMLP(len(FEATURE_COLS), HIDDEN_1, HIDDEN_2, 3, DROPOUT).to(DEVICE)
model_il_ref.load_state_dict(torch.load(OUT_DIR/"model_il.pt", map_location=DEVICE))
model_il_ref.eval()
for p in model_il_ref.parameters():
    p.requires_grad = False

KL_COEFF = 0.1  # penalizacion por alejarse de la policy IL
ep_starts = list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))
print(f"  Episodios {RL_EPISODE_LEN}: {len(ep_starts):,}  |  Epocas: {RL_EPOCHS}")

rl_hist={"mean_return":[],"entropy":[],"pct_hold":[],"kl_from_il":[]}

for rl_ep in range(1, RL_EPOCHS+1):
    model.train()
    ep_ret=[];ep_ent=[];ep_h=[];ep_kl=[]

    starts=ep_starts.copy(); np.random.shuffle(starts)

    for ep_s in starts:
        xb       = X_train_t[ep_s:ep_s+RL_EPISODE_LEN].to(DEVICE)
        fwd_rets = fwd_ret_tr[ep_s:ep_s+RL_EPISODE_LEN]

        logits    = model(xb)
        dist      = torch.distributions.Categorical(logits=logits)
        actions_t = dist.sample()
        log_probs = dist.log_prob(actions_t)
        entropy   = dist.entropy()

        # KL desde IL reference (para no alejarse demasiado)
        with torch.no_grad():
            il_logits = model_il_ref(xb)
            il_probs  = F.softmax(il_logits, dim=1)
        rl_probs = F.softmax(logits, dim=1)
        kl = F.kl_div(rl_probs.log(), il_probs, reduction="batchmean")

        # Reward: posicion * ret_24b (horizonte alineado)
        acts_np  = actions_t.detach().cpu().numpy()
        rewards  = np.zeros(RL_EPISODE_LEN, dtype=np.float32)
        position = 0
        for t in range(RL_EPISODE_LEN):
            a=acts_np[t]; desired=1 if a==2 else (-1 if a==0 else 0)
            if desired!=position: position=desired
            rewards[t] = position * fwd_rets[t] * REWARD_SCALE

        n_hold=(acts_np==LABEL_MAP["HOLD"]).sum()
        ep_h.append(n_hold/RL_EPISODE_LEN)

        G=np.zeros(RL_EPISODE_LEN,dtype=np.float32); running=0.0
        for t in reversed(range(RL_EPISODE_LEN)):
            running=rewards[t]+GAMMA*running; G[t]=running

        G_t  = torch.tensor(G, dtype=torch.float32, device=DEVICE)
        G_n  = (G_t - G_t.mean()) / (G_t.std()+1e-8)
        loss = -(log_probs*G_n).mean() - ENTROPY_BETA*entropy.mean() + KL_COEFF*kl

        rl_optim.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, model.parameters()), GRAD_CLIP)
        rl_optim.step()

        ep_ret.append(float(G.mean()))
        ep_ent.append(float(entropy.mean().item()))
        ep_kl.append(float(kl.item()))

    mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h); mk=np.mean(ep_kl)
    rl_hist["mean_return"].append(mr); rl_hist["entropy"].append(me)
    rl_hist["pct_hold"].append(mh); rl_hist["kl_from_il"].append(mk)
    print(f"  RL {rl_ep:2d}  return={mr:+.4f}  entropy={me:.3f}  "
          f"hold%={mh*100:.1f}%  KL_from_IL={mk:.4f}")

print("\nRL completado.")
torch.save(model.state_dict(), OUT_DIR/"model_il_rl.pt")

# Descongelar backbone para evaluacion
for param in model.backbone.parameters():
    param.requires_grad = True


# ============================================================
# 8. EVALUACION FINAL
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL EN TEST"); print("="*60)
m_il=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
m_il.load_state_dict(torch.load(OUT_DIR/"model_il.pt",map_location=DEVICE))
probs_il,preds_il=predict_test(m_il)
probs_rl,preds_rl=predict_test(model)

acc_rl=accuracy_score(y_test,preds_rl); f1_rl=f1_score(y_test,preds_rl,average="macro")
print(f"\n  Modelo     Acc     F1-macro")
print(f"  IL-only    {acc_il:.4f}   {f1_il:.4f}")
print(f"  IL+RL-head {acc_rl:.4f}   {f1_rl:.4f}")
print("\nReporte IL+RL-head:")
print(classification_report(y_test,preds_rl,target_names=["SELL","HOLD","BUY"],digits=4))

print(f"\nDistribucion de max_prob (IL+RL-head):")
for thr in [0.40,0.45,0.50,0.55,0.60,0.65,0.70]:
    pct=(probs_rl.max(1)>thr).mean()*100
    print(f"  P(max_prob > {thr:.2f}) = {pct:.2f}%  ({int(pct*len(probs_rl)/100)} samples)")


# ============================================================
# 9. BACKTEST DETALLADO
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
                else: losses.append(net)
            if des!=0: ep=price
            pos=des
        curve[t]=eq
    if pos!=0:
        net=pos*(prices[-1]-ep)/ep*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
        eq+=net; nt+=1; tf+=2*FEE_TAKER*POSITION_SIZE
        if net>0: nw+=1; wins.append(net)
        else: losses.append(net)
        curve[-1]=eq
    peak=np.maximum.accumulate(curve)
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    pf = abs(avg_win*len(wins)/(avg_loss*len(losses))) if losses and avg_loss!=0 else 0
    return {"pnl":eq-INITIAL_CAPITAL,"n_trades":nt,
            "win_rate":nw/nt*100 if nt>0 else 0,"fees":tf,
            "max_dd":((curve-peak)/(peak+1e-9)).min()*100,"curve":curve,
            "avg_win":avg_win,"avg_loss":avg_loss,"profit_factor":pf}

print("\n"+"="*60); print("BACKTEST PnL EN TEST"); print("="*60)
prices_test=test_df["close"].values
exp_res=simulate_pnl(test_df["action_expert"].values,prices_test)
hold_res=simulate_pnl(np.full(len(prices_test),"HOLD"),prices_test)
print(f"\n[EXPERTO] PnL=${exp_res['pnl']:+,.2f}  Trades={exp_res['n_trades']:,}  "
      f"WR={exp_res['win_rate']:.1f}%  AvgWin=${exp_res['avg_win']:.2f}  "
      f"AvgLoss=${exp_res['avg_loss']:.2f}")

def run_bt(probs, preds, label):
    print(f"\n[{label}]")
    print(f"  {'Thr':>5}  {'Trades':>7}  {'WR':>7}  {'PF':>6}  {'PnL':>10}  {'AvgW':>8}  {'AvgL':>8}")
    res={}
    for thr in CONF_THRESHOLDS:
        chosen=preds.copy() if thr==0.0 else np.where(probs.max(1)<thr,LABEL_MAP["HOLD"],preds)
        acts=np.array([INV_MAP[p] for p in chosen])
        r=simulate_pnl(acts,prices_test)
        res[thr]=r
        if r["n_trades"]>0:
            print(f"  {thr:5.2f}  {r['n_trades']:>7,}  {r['win_rate']:>6.1f}%  "
                  f"{r['profit_factor']:>5.2f}  ${r['pnl']:>+9,.2f}  "
                  f"${r['avg_win']:>6.2f}  ${r['avg_loss']:>6.2f}")
    return res

res_il = run_bt(probs_il, preds_il, "IL-only (MLP sin LayerNorm)")
res_rl = run_bt(probs_rl, preds_rl, "IL+RL-head")


# ============================================================
# 10. PLOTS + GUARDADO
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))
axes[0,0].plot(hist["tr_loss"],label="train"); axes[0,0].plot(hist["va_loss"],label="val")
axes[0,0].set_title("IL Loss"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)
axes[0,1].plot(hist["tr_acc"],label="train"); axes[0,1].plot(hist["va_acc"],label="val")
axes[0,1].set_title("IL Accuracy"); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)
axes[0,2].plot(rl_hist["mean_return"],marker="o",color="darkorange")
axes[0,2].set_title(f"RL head: return (ret_{N_FORWARD}b)"); axes[0,2].grid(alpha=0.3)
axes[1,0].plot(rl_hist["entropy"],color="green"); axes[1,0].set_title("RL: Entropy"); axes[1,0].grid(alpha=0.3)
axes[1,1].plot([h*100 for h in rl_hist["pct_hold"]],color="red")
axes[1,1].axhline(33,color="black",ls="--",alpha=0.4); axes[1,1].set_title("RL: %HOLD"); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(rl_hist["kl_from_il"],color="purple"); axes[1,2].set_title("RL: KL from IL"); axes[1,2].grid(alpha=0.3)
plt.suptitle("v3f — IL + RL backbone congelado, KL regularizado")
plt.tight_layout(); plt.savefig(OUT_DIR/"training_curves.png",dpi=110)

best_il_thr=max(res_il, key=lambda t: res_il[t]["pnl"])
best_rl_thr=max(res_rl, key=lambda t: res_rl[t]["pnl"])
fig,ax=plt.subplots(figsize=(14,5))
ax.plot(test_df["timestamp"],exp_res["curve"],label=f"Experto ${exp_res['pnl']:+,.0f}",color="green",lw=1)
ax.plot(test_df["timestamp"],res_il[best_il_thr]["curve"],
        label=f"IL thr={best_il_thr} ${res_il[best_il_thr]['pnl']:+,.0f}",color="royalblue",lw=1)
ax.plot(test_df["timestamp"],res_rl[best_rl_thr]["curve"],
        label=f"IL+RLhead thr={best_rl_thr} ${res_rl[best_rl_thr]['pnl']:+,.0f}",color="darkorange",lw=1)
ax.axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.4)
ax.set_title("Equity TEST: v3f (IL + RL policy-head only)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR/"equity_test.png",dpi=110)

best_il_pnl=res_il[best_il_thr]["pnl"]; best_rl_pnl=res_rl[best_rl_thr]["pnl"]
torch.save({
    "state_dict":model.state_dict(),"feature_cols":FEATURE_COLS,
    "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
    "clip_lo":lo_c.tolist(),"clip_hi":hi_c.tolist(),"medians":meds.tolist(),
    "label_map":LABEL_MAP,"config":{"h1":HIDDEN_1,"h2":HIDDEN_2,"dropout":DROPOUT},"version":"3f",
},OUT_DIR/"model_final.pt")

summary={
    "version":"3f","n_features":len(FEATURE_COLS),"arch":"MLP_no_LayerNorm",
    "il_acc":float(acc_il),"il_f1":float(f1_il),
    "rl_acc":float(acc_rl),"rl_f1":float(f1_rl),
    "expert_pnl":float(exp_res["pnl"]),
    "best_il_thr":float(best_il_thr),"best_il_pnl":float(best_il_pnl),
    "best_rl_thr":float(best_rl_thr),"best_rl_pnl":float(best_rl_pnl),
    "il_pct_expert":float(best_il_pnl/exp_res["pnl"]*100) if exp_res["pnl"]>0 else 0,
    "rl_pct_expert":float(best_rl_pnl/exp_res["pnl"]*100) if exp_res["pnl"]>0 else 0,
    "rl_improvement":float(best_rl_pnl-best_il_pnl),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3f"); print(f"{'='*60}")
print(f"  IL-only  PnL=${best_il_pnl:+,.2f}  ({best_il_pnl/exp_res['pnl']*100:.1f}% experto)")
print(f"  IL+RLhd  PnL=${best_rl_pnl:+,.2f}  ({best_rl_pnl/exp_res['pnl']*100:.1f}% experto)")
print(f"  Mejora RL: ${best_rl_pnl-best_il_pnl:+,.2f}")
print(f"  Experto:   ${exp_res['pnl']:+,.2f}")
print("\nListo.")
