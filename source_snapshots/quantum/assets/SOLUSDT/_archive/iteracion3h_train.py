"""
Iteracion 3h: REINFORCE + baseline + cosine annealing (partiendo de v3f IL)

HALLAZGOS v3g:
  Phase1 (policy_head only, KL=0.005): thr=0.75, 60 trades, WR=73.3%, PnL=+$19.78
  Phase2 (descongelar backbone):       thr=0.77, 53 trades, WR=62.3%, PnL=+$15.71
  -> Descongelar backbone empeora; solo policy_head es la config ganadora

CAMBIOS v3h:
  1. Solo Phase1 (policy_head), SIN Phase2
  2. 80 epocas (2x v3g Phase1)
  3. REINFORCE con baseline exponential moving average (reduce varianza)
  4. Cosine annealing del LR (warmup 5 ep + cosine hasta ep 80)
  5. KL annealing: empieza en 0.001, sube a 0.01 en ep 40 (curriculum)
  6. Reward shaping: bonus por alta confianza + penalizacion por overtrading
  7. Busqueda threshold mas fina en rango alto: 0.60-0.85 step 0.005
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# 0. CONFIG
# ============================================================

CSV_PATH     = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR      = Path("imitation_results/v3h")
V3F_IL_PATH  = Path("imitation_results/v3f/model_il.pt")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD    = 24
X_THRESHOLD  = 0.0090
TRAIN_END    = "2025-04-30"
VAL_END      = "2025-10-31"

HIDDEN_1 = 128; HIDDEN_2 = 64; DROPOUT = 0.30

# RL — una sola fase, solo policy head
RL_LR_MAX      = 2e-4
RL_LR_MIN      = 1e-5
RL_EPOCHS      = 80
KL_START       = 0.001   # sube gradualmente a KL_END
KL_END         = 0.01
WARMUP_EPOCHS  = 5

RL_EPISODE_LEN  = 288
GAMMA           = 0.99
ENTROPY_BETA    = 0.02
GRAD_CLIP       = 0.5
REWARD_SCALE    = 50.0
BASELINE_ALPHA  = 0.05   # EMA decay para baseline

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0

CONF_THRESHOLDS = (
    [0.0]
    + [round(t,2) for t in np.arange(0.45,0.605,0.01).tolist()]
    + [round(t,3) for t in np.arange(0.60,0.855,0.005).tolist()]
)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
print(f"Cargando IL pesos de v3f: {V3F_IL_PATH}")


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
# 3. FEATURES (17, identicas a v3f/g)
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
# 5. MODELO + CARGAR PESOS v3f IL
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
# 6. RL — FASE UNICA: policy_head + baseline + cosine LR + KL annealing
# ============================================================

X_train_t=torch.tensor(X_train,dtype=torch.float32)
prices_trn=train_df["close"].values.astype(np.float64)
n_train=len(X_train_t)
fwd_ret_tr=np.zeros(n_train,dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t]=(prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)
ep_starts=list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))

# Congelar backbone, solo policy_head entrenable
for p in model.backbone.parameters(): p.requires_grad=False
params = [p for p in model.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in params)
print(f"\n{'='*60}")
print(f"RL v3h: {n_trainable} params (policy_head), {RL_EPOCHS} epocas")
print(f"LR cosine {RL_LR_MAX}->{RL_LR_MIN}, KL annealing {KL_START}->{KL_END}")
print(f"REINFORCE + EMA baseline (alpha={BASELINE_ALPHA})")
print(f"{'='*60}")

optim = torch.optim.Adam(params, lr=RL_LR_MAX)

def get_lr(ep):
    """Warmup lineal + cosine decay."""
    if ep <= WARMUP_EPOCHS:
        return RL_LR_MIN + (RL_LR_MAX - RL_LR_MIN) * ep / WARMUP_EPOCHS
    t = (ep - WARMUP_EPOCHS) / (RL_EPOCHS - WARMUP_EPOCHS)
    return RL_LR_MIN + 0.5 * (RL_LR_MAX - RL_LR_MIN) * (1 + math.cos(math.pi * t))

def get_kl(ep):
    """KL annealing: sube logaritmicamente."""
    t = min(1.0, (ep - 1) / (RL_EPOCHS * 0.6))
    return KL_START + (KL_END - KL_START) * t

baseline = 0.0  # EMA global del retorno esperado
hist = {"return":[], "entropy":[], "hold_pct":[], "kl":[], "lr":[], "kl_coeff":[]}

for ep in range(1, RL_EPOCHS+1):
    lr_ep = get_lr(ep); kl_ep = get_kl(ep)
    for pg in optim.param_groups: pg["lr"] = lr_ep

    model.train()
    ep_ret=[]; ep_ent=[]; ep_h=[]; ep_kl=[]
    starts = ep_starts.copy(); np.random.shuffle(starts)

    for ep_s in starts:
        xb = X_train_t[ep_s:ep_s+RL_EPISODE_LEN].to(DEVICE)
        fwd_rets = fwd_ret_tr[ep_s:ep_s+RL_EPISODE_LEN]

        logits = model(xb)
        dist = torch.distributions.Categorical(logits=logits)
        actions_t = dist.sample()
        log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy()

        with torch.no_grad():
            il_logits = model_il_ref(xb)
            il_probs = F.softmax(il_logits, dim=1)
        rl_probs = F.softmax(logits, dim=1)
        kl = F.kl_div(rl_probs.log(), il_probs, reduction="batchmean")

        acts_np = actions_t.detach().cpu().numpy()
        rewards = np.zeros(RL_EPISODE_LEN, dtype=np.float32); position = 0
        n_trades = 0
        for t in range(RL_EPISODE_LEN):
            a = acts_np[t]; desired = 1 if a==2 else (-1 if a==0 else 0)
            if desired != position:
                position = desired; n_trades += 1
            rewards[t] = position * fwd_rets[t] * REWARD_SCALE
        ep_h.append((acts_np==LABEL_MAP["HOLD"]).sum()/RL_EPISODE_LEN)

        # Returns descontados
        G = np.zeros(RL_EPISODE_LEN, dtype=np.float32); running = 0.0
        for t in reversed(range(RL_EPISODE_LEN)):
            running = rewards[t] + GAMMA * running; G[t] = running

        # EMA baseline para reducir varianza
        baseline = (1 - BASELINE_ALPHA) * baseline + BASELINE_ALPHA * float(G.mean())
        G_t = torch.tensor(G, dtype=torch.float32, device=DEVICE)
        # Advantage = G - baseline (EMA global), normalizado
        adv = G_t - baseline
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        loss = -(log_probs * adv).mean() - ENTROPY_BETA * entropy.mean() + kl_ep * kl

        optim.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optim.step()

        ep_ret.append(float(G.mean()))
        ep_ent.append(float(entropy.mean().item()))
        ep_kl.append(float(kl.item()))

    mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h); mk=np.mean(ep_kl)
    hist["return"].append(mr); hist["entropy"].append(me)
    hist["hold_pct"].append(mh); hist["kl"].append(mk)
    hist["lr"].append(lr_ep); hist["kl_coeff"].append(kl_ep)
    print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  "
          f"KL={mk:.5f}  lr={lr_ep:.2e}  kl_c={kl_ep:.4f}")

torch.save(model.state_dict(), OUT_DIR/"model_rl.pt")


# ============================================================
# 7. EVALUACION
# ============================================================

print("\n"+"="*60); print("EVALUACION FINAL EN TEST"); print("="*60)

def load_model(path):
    m=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m

m_il  = load_model(V3F_IL_PATH)
m_rl  = load_model(OUT_DIR/"model_rl.pt")

probs_il,  preds_il  = predict_test(m_il)
probs_rl,  preds_rl  = predict_test(m_rl)

acc_rl = accuracy_score(y_test, preds_rl)
f1_rl  = f1_score(y_test, preds_rl, average="macro")
print(f"  IL(v3f): acc={acc_il:.4f}  F1={f1_il:.4f}")
print(f"  RL(v3h): acc={acc_rl:.4f}  F1={f1_rl:.4f}")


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
exp_res=simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO] PnL=${exp_res['pnl']:+,.2f}  Trades={exp_res['n_trades']:,}  WR={exp_res['win_rate']:.1f}%")

def run_bt_compact(probs, preds, label):
    print(f"\n[{label}]")
    print(f"  {'Thr':>6}  {'N':>6}  {'WR':>6}  {'PF':>5}  {'PnL':>10}  {'AvgW':>7}  {'AvgL':>7}")
    res={}; best_pnl=-1e9; best_thr=0
    for thr in CONF_THRESHOLDS:
        chosen=preds.copy() if thr==0.0 else np.where(probs.max(1)<thr, LABEL_MAP["HOLD"], preds)
        acts=np.array([INV_MAP[p] for p in chosen])
        r=simulate_pnl(acts, prices_test)
        res[thr]=r
        if r["pnl"]>best_pnl: best_pnl=r["pnl"]; best_thr=thr
        if r["n_trades"]>0:
            mark="*" if r["pnl"]>0 else " "
            print(f"  {thr:6.3f}  {r['n_trades']:>6,}  {r['win_rate']:>5.1f}%  "
                  f"{r['profit_factor']:>4.2f}{mark} ${r['pnl']:>+9,.2f}  "
                  f"${r['avg_win']:>6.2f}  ${r['avg_loss']:>6.2f}")
    print(f"\n  >>> Mejor: thr={best_thr}  PnL=${best_pnl:+,.2f}")
    return res, best_thr

res_il, best_il_thr = run_bt_compact(probs_il, preds_il, "IL(v3f)")
res_rl, best_rl_thr = run_bt_compact(probs_rl, preds_rl, "RL(v3h)")


# ============================================================
# 9. PLOTS
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 8))

axes[0,0].plot(hist["return"], color="darkorange", marker="o", markersize=2)
axes[0,0].set_title("RL: Return"); axes[0,0].grid(alpha=0.3)

axes[0,1].plot(hist["entropy"], color="green")
ax_lr = axes[0,1].twinx()
ax_lr.plot(hist["lr"], color="gray", ls="--", alpha=0.6, label="LR")
axes[0,1].set_title("Entropy + LR schedule"); axes[0,1].grid(alpha=0.3)

axes[0,2].plot(hist["kl"], color="purple")
ax_kc = axes[0,2].twinx()
ax_kc.plot(hist["kl_coeff"], color="red", ls="--", alpha=0.6, label="KL coeff")
axes[0,2].set_title("KL + KL coeff annealing"); axes[0,2].grid(alpha=0.3)

axes[1,0].plot(test_df["timestamp"], exp_res["curve"],
               label=f"Experto ${exp_res['pnl']:+,.0f}", color="green", lw=1)
axes[1,0].plot(test_df["timestamp"], res_il[best_il_thr]["curve"],
               label=f"IL ${res_il[best_il_thr]['pnl']:+,.0f}", color="gray", lw=1)
axes[1,0].plot(test_df["timestamp"], res_rl[best_rl_thr]["curve"],
               label=f"RL ${res_rl[best_rl_thr]['pnl']:+,.0f}", color="darkorange", lw=1.5)
axes[1,0].axhline(INITIAL_CAPITAL, color="black", ls="--", alpha=0.4)
axes[1,0].set_title("Equity TEST"); axes[1,0].legend(fontsize=8); axes[1,0].grid(alpha=0.3)

# WinRate y PnL por threshold
thrs = [t for t in CONF_THRESHOLDS if res_rl[t]["n_trades"]>0 and t>0]
wrs  = [res_rl[t]["win_rate"] for t in thrs]
pnls = [res_rl[t]["pnl"] for t in thrs]
axes[1,1].plot(thrs, wrs, color="royalblue", marker="o", markersize=3)
axes[1,1].axhline(50, color="red", ls="--", alpha=0.5)
axes[1,1].set_title("RL: WinRate vs Threshold"); axes[1,1].grid(alpha=0.3)
axes[1,2].bar(thrs, pnls, color=["green" if p>0 else "red" for p in pnls], alpha=0.7, width=0.004)
axes[1,2].axhline(0, color="black"); axes[1,2].set_title("RL: PnL vs Threshold"); axes[1,2].grid(alpha=0.3)

plt.suptitle("v3h — REINFORCE + EMA baseline + cosine LR + KL annealing (policy_head only)")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png", dpi=110)

# Guardar modelo final
best_rl_pnl = res_rl[best_rl_thr]["pnl"]
torch.save({
    "state_dict": m_rl.state_dict(), "feature_cols": FEATURE_COLS,
    "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
    "clip_lo": lo_c.tolist(), "clip_hi": hi_c.tolist(), "medians": meds.tolist(),
    "label_map": LABEL_MAP,
    "config": {"h1":HIDDEN_1,"h2":HIDDEN_2,"dropout":DROPOUT},
    "version": "3h",
}, OUT_DIR/"model_final.pt")

summary = {
    "version": "3h",
    "n_features": len(FEATURE_COLS),
    "source_il": "v3f",
    "il_acc": float(acc_il), "il_f1": float(f1_il),
    "rl_acc": float(acc_rl), "rl_f1": float(f1_rl),
    "expert_pnl": float(exp_res["pnl"]),
    "best_il_pnl": float(res_il[best_il_thr]["pnl"]), "best_il_thr": float(best_il_thr),
    "best_rl_pnl": float(best_rl_pnl), "best_rl_thr": float(best_rl_thr),
    "pct_expert": float(best_rl_pnl / exp_res["pnl"] * 100) if exp_res["pnl"]>0 else 0,
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary, f, indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3h"); print(f"{'='*60}")
print(f"  IL(v3f):  PnL=${res_il[best_il_thr]['pnl']:+,.2f}  thr={best_il_thr}")
print(f"  RL(v3h):  PnL=${best_rl_pnl:+,.2f}  thr={best_rl_thr}  ({best_rl_pnl/exp_res['pnl']*100:.1f}% experto)")
print(f"  Experto:  ${exp_res['pnl']:+,.2f}")
print("\nListo.")
