"""
Iteracion 3i: Evaluacion limpia con threshold seleccionado en VAL set

PROBLEMA DETECTADO en v3f-v3h:
  El threshold se elegía mirando el TEST set -> data leakage en evaluacion.
  El modelo era el mismo pero la metrica reportada era optimista.

METODOLOGIA v3i (produccion-ready):
  1. Entrenamiento: solo en TRAIN (identico a v3h)
  2. Seleccion de threshold: en VAL set (Mayo-Oct 2025) - simula forward test
  3. Evaluacion final: TEST set con threshold fijo desde VAL
  4. Se reportan 3 criterios de seleccion en val:
       A) Mejor PnL absoluto en val
       B) Mejor Profit Factor (con min 20 trades)
       C) Score compuesto: PnL * WR * sqrt(trades) / max_dd_penalty

CAMBIOS de entrenamiento vs v3h:
  - Mismos hiperparametros RL (REINFORCE + EMA baseline + cosine LR + KL annealing)
  - Adicionalmente se guarda checkpoint cada 10 epocas, se evalua en val,
    y se usa el mejor checkpoint por PnL en val (early stopping suave)
  - 80 epocas igual que v3h
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import math
import copy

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
OUT_DIR      = Path("imitation_results/v3i")
V3F_IL_PATH  = Path("imitation_results/v3f/model_il.pt")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD    = 24
X_THRESHOLD  = 0.0090
TRAIN_END    = "2025-04-30"
VAL_END      = "2025-10-31"

HIDDEN_1 = 128; HIDDEN_2 = 64; DROPOUT = 0.30

RL_LR_MAX      = 2e-4
RL_LR_MIN      = 1e-5
RL_EPOCHS      = 80
KL_START       = 0.001
KL_END         = 0.01
WARMUP_EPOCHS  = 5
CKPT_EVERY     = 10   # evaluar en val cada N epocas

RL_EPISODE_LEN  = 288
GAMMA           = 0.99
ENTROPY_BETA    = 0.02
GRAD_CLIP       = 0.5
REWARD_SCALE    = 50.0
BASELINE_ALPHA  = 0.05

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
MIN_TRADES_PF   = 20   # minimo de trades para considerar PF valido

# Rango de thresholds para busqueda
CONF_THRESHOLDS = (
    [0.0]
    + [round(t,2) for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t,3) for t in np.arange(0.60, 0.855, 0.005).tolist()]
)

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
# 3. FEATURES (17)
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
al=lo.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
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
print(f"\nModelo cargado de v3f IL: {sum(p.numel() for p in model.parameters()):,} params")

model_il_ref=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
model_il_ref.load_state_dict(torch.load(V3F_IL_PATH, map_location=DEVICE))
model_il_ref.eval()
for p in model_il_ref.parameters(): p.requires_grad=False

def get_probs(m, X, y, bs=1024):
    m.eval(); out=[]
    ds=TensorDataset(torch.from_numpy(X.copy()),torch.from_numpy(y.copy()))
    dl=DataLoader(ds,batch_size=bs,shuffle=False,num_workers=0)
    with torch.no_grad():
        for xb,_ in dl: out.append(m(xb.to(DEVICE)).cpu())
    logits=torch.cat(out)
    probs=torch.softmax(logits,dim=1).numpy()
    return probs, probs.argmax(1)


# ============================================================
# 6. BACKTEST — funcion generica para cualquier split
# ============================================================

def simulate_pnl(acts, prices):
    eq=INITIAL_CAPITAL; pos=0; ep_price=0.0; nt=nw=0; tf=0.0
    curve=np.zeros(len(prices)); wins=[]; losses=[]
    for t,(a,price) in enumerate(zip(acts,prices)):
        des=1 if a=="BUY" else (-1 if a=="SELL" else 0)
        if des!=pos:
            if pos!=0:
                net=pos*(price-ep_price)/ep_price*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
                eq+=net; nt+=1; tf+=2*FEE_TAKER*POSITION_SIZE
                if net>0: nw+=1; wins.append(net)
                else: losses.append(abs(net))
            if des!=0: ep_price=price
            pos=des
        curve[t]=eq
    if pos!=0:
        net=pos*(prices[-1]-ep_price)/ep_price*POSITION_SIZE-2*FEE_TAKER*POSITION_SIZE
        eq+=net; nt+=1
        if net>0: nw+=1; wins.append(net)
        else: losses.append(abs(net))
        curve[-1]=eq
    peak=np.maximum.accumulate(np.where(curve==0, INITIAL_CAPITAL, curve))
    curve=np.where(curve==0, INITIAL_CAPITAL, curve)
    aw=np.mean(wins) if wins else 0.0
    al=np.mean(losses) if losses else 0.0
    pf=aw*len(wins)/(al*len(losses)) if losses and al>0 and len(losses)>0 else 0.0
    max_dd=((curve-peak)/(peak+1e-9)).min()*100
    return {"pnl":eq-INITIAL_CAPITAL,"n_trades":nt,
            "win_rate":nw/nt*100 if nt>0 else 0,"fees":tf,
            "max_dd":max_dd,"curve":curve,
            "avg_win":aw,"avg_loss":-al,"profit_factor":pf}

def sweep_thresholds(probs, preds, prices, label_map=LABEL_MAP, inv_map=INV_MAP):
    """Evalua todos los thresholds. Retorna dict {thr: resultado}."""
    results = {}
    for thr in CONF_THRESHOLDS:
        chosen = preds.copy() if thr==0.0 else np.where(probs.max(1)<thr, label_map["HOLD"], preds)
        acts = np.array([inv_map[p] for p in chosen])
        results[thr] = simulate_pnl(acts, prices)
    return results

def score_compuesto(r):
    """Score de produccion: premia PnL, WR alta, trades suficientes, penaliza drawdown."""
    if r["n_trades"] < 10: return -1e9
    dd_penalty = max(0, -r["max_dd"] - 5) * 0.5  # penaliza si dd > 5%
    return r["pnl"] * (r["win_rate"]/100) * (r["n_trades"]**0.3) - dd_penalty

def select_threshold(results, criterion="pnl"):
    """
    criterion: 'pnl'   -> mejor PnL absoluto
               'pf'    -> mejor Profit Factor (min MIN_TRADES_PF trades)
               'score' -> score compuesto de produccion
    """
    best_thr = None; best_val = -1e9
    for thr, r in results.items():
        if thr == 0.0: continue
        if criterion == "pnl":
            v = r["pnl"]
        elif criterion == "pf":
            v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        else:  # score
            v = score_compuesto(r)
        if v > best_val:
            best_val = v; best_thr = thr
    return best_thr, best_val


# ============================================================
# 7. RL — REINFORCE + EMA baseline + cosine LR + KL annealing
#         con checkpoint en val cada CKPT_EVERY epocas
# ============================================================

X_train_t = torch.tensor(X_train, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float64)
prices_val = val_df["close"].values
prices_test = test_df["close"].values

n_train = len(X_train_t)
fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train-N_FORWARD):
    fwd_ret_tr[t] = (prices_trn[t+N_FORWARD]-prices_trn[t])/(prices_trn[t]+1e-9)
ep_starts = list(range(0, n_train-RL_EPISODE_LEN-N_FORWARD, RL_EPISODE_LEN))

for p in model.backbone.parameters(): p.requires_grad=False
params = [p for p in model.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in params)
print(f"\n{'='*60}")
print(f"RL v3i: {n_trainable} params (policy_head), {RL_EPOCHS} epocas")
print(f"LR cosine {RL_LR_MAX}->{RL_LR_MIN}, KL annealing {KL_START}->{KL_END}")
print(f"Checkpoint cada {CKPT_EVERY} epocas evaluado en VAL")
print(f"{'='*60}")

optim = torch.optim.Adam(params, lr=RL_LR_MAX)

def get_lr(ep):
    if ep <= WARMUP_EPOCHS:
        return RL_LR_MIN + (RL_LR_MAX - RL_LR_MIN) * ep / WARMUP_EPOCHS
    t = (ep - WARMUP_EPOCHS) / (RL_EPOCHS - WARMUP_EPOCHS)
    return RL_LR_MIN + 0.5*(RL_LR_MAX-RL_LR_MIN)*(1+math.cos(math.pi*t))

def get_kl(ep):
    t = min(1.0, (ep-1)/(RL_EPOCHS*0.6))
    return KL_START + (KL_END-KL_START)*t

baseline = 0.0
hist = {"return":[],"entropy":[],"hold_pct":[],"kl":[],"lr":[],"kl_coeff":[],
        "val_pnl_pnl":[], "val_pnl_pf":[], "val_pnl_score":[]}

best_val_pnl = -1e9
best_ckpt_state = None
best_ckpt_epoch = 0

for ep in range(1, RL_EPOCHS+1):
    lr_ep=get_lr(ep); kl_ep=get_kl(ep)
    for pg in optim.param_groups: pg["lr"]=lr_ep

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
        optim.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params,GRAD_CLIP)
        optim.step()

        ep_ret.append(float(G.mean()))
        ep_ent.append(float(entropy.mean().item()))
        ep_kl.append(float(kl.item()))

    mr=np.mean(ep_ret); me=np.mean(ep_ent); mh=np.mean(ep_h); mk=np.mean(ep_kl)
    hist["return"].append(mr); hist["entropy"].append(me)
    hist["hold_pct"].append(mh); hist["kl"].append(mk)
    hist["lr"].append(lr_ep); hist["kl_coeff"].append(kl_ep)

    # Evaluar en VAL cada CKPT_EVERY epocas
    if ep % CKPT_EVERY == 0 or ep == RL_EPOCHS:
        probs_v, preds_v = get_probs(model, X_val, y_val)
        res_v = sweep_thresholds(probs_v, preds_v, prices_val)
        thr_pnl,  vpnl  = select_threshold(res_v, "pnl")
        thr_pf,   vpf   = select_threshold(res_v, "pf")
        thr_sc,   vsc   = select_threshold(res_v, "score")
        hist["val_pnl_pnl"].append((ep, vpnl, thr_pnl))
        hist["val_pnl_pf"].append((ep, vpf, thr_pf))
        hist["val_pnl_score"].append((ep, vsc, thr_sc))
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}"
              f"  || VAL: PnL=${vpnl:+.2f}(thr={thr_pnl})  PF={vpf:.3f}(thr={thr_pf})  sc={vsc:.2f}")
        if vpnl > best_val_pnl:
            best_val_pnl = vpnl
            best_ckpt_state = copy.deepcopy(model.state_dict())
            best_ckpt_epoch = ep
    else:
        print(f"  {ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")

print(f"\nMejor checkpoint en VAL: epoca {best_ckpt_epoch}, PnL val=${best_val_pnl:+.2f}")
torch.save(model.state_dict(), OUT_DIR/"model_final_ep.pt")  # ultima epoca


# ============================================================
# 8. EVALUACION FINAL — 3 MODELOS x 3 CRITERIOS
# ============================================================

print("\n"+"="*60)
print("EVALUACION FINAL (threshold elegido en VAL, aplicado en TEST)")
print("="*60)

def load_model(path):
    m=PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE)); return m

# 3 versiones del modelo
m_il   = load_model(V3F_IL_PATH)
m_best = PolicyMLP(len(FEATURE_COLS),HIDDEN_1,HIDDEN_2,3,DROPOUT).to(DEVICE)
m_best.load_state_dict(best_ckpt_state)
m_last = load_model(OUT_DIR/"model_final_ep.pt")

models = {"IL(v3f)": m_il, f"BestVal(ep{best_ckpt_epoch})": m_best, "LastEp": m_last}

# Experto en test
exp_res_test = simulate_pnl(test_df["action_expert"].values, prices_test)
exp_res_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
print(f"\n[EXPERTO] VAL: ${exp_res_val['pnl']:+,.2f}  TEST: ${exp_res_test['pnl']:+,.2f}")
print(f"          VAL trades={exp_res_val['n_trades']:,} WR={exp_res_val['win_rate']:.1f}%  "
      f"TEST trades={exp_res_test['n_trades']:,} WR={exp_res_test['win_rate']:.1f}%")

all_results = {}
print(f"\n{'Modelo':<22} {'Criterio':<8} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'TEST N':>7} {'TEST WR':>7} {'TEST PF':>6}")
print("-"*85)

for mname, m in models.items():
    probs_v, preds_v = get_probs(m, X_val,  y_val)
    probs_t, preds_t = get_probs(m, X_test, y_test)
    res_val  = sweep_thresholds(probs_v, preds_v, prices_val)
    res_test = sweep_thresholds(probs_t, preds_t, prices_test)

    all_results[mname] = {"val": res_val, "test": res_test,
                          "probs_t": probs_t, "preds_t": preds_t}

    for crit in ["pnl","pf","score"]:
        vthr, _ = select_threshold(res_val, crit)
        vr = res_val[vthr]; tr = res_test[vthr]
        print(f"  {mname:<20} {crit:<8} {vthr:>8.3f} ${vr['pnl']:>+9,.2f} "
              f"${tr['pnl']:>+9,.2f} {tr['n_trades']:>7,} {tr['win_rate']:>6.1f}% {tr['profit_factor']:>5.2f}")

# Referencia: mejor threshold en TEST (upper bound, no produccion)
print(f"\n{'--- REFERENCIA upper bound (threshold elegido en TEST = data leakage) ---':}")
for mname, d in all_results.items():
    best_t, _ = select_threshold(d["test"], "pnl")
    tr = d["test"][best_t]
    print(f"  {mname:<20} thr={best_t:.3f}  TEST PnL=${tr['pnl']:>+9,.2f}  "
          f"N={tr['n_trades']:,}  WR={tr['win_rate']:.1f}%  PF={tr['profit_factor']:.2f}")


# ============================================================
# 9. TABLA COMPLETA DE THRESHOLDS — modelo BestVal, PRODUCCION
# ============================================================

print(f"\n{'='*60}")
print(f"DETALLE COMPLETO: BestVal — umbral elegido en VAL -> evaluado en TEST")
print(f"{'='*60}")

m_name = f"BestVal(ep{best_ckpt_epoch})"
res_v  = all_results[m_name]["val"]
res_t  = all_results[m_name]["test"]

print(f"\n{'Thr':>7}  {'VAL N':>7} {'VAL WR':>7} {'VAL PF':>6} {'VAL PnL':>10}  "
      f"{'TEST N':>7} {'TEST WR':>7} {'TEST PF':>6} {'TEST PnL':>10}")
for thr in CONF_THRESHOLDS:
    vr=res_v[thr]; tr=res_t[thr]
    if vr["n_trades"]==0 and tr["n_trades"]==0: continue
    vm="*" if vr["pnl"]>0 else " "
    tm="*" if tr["pnl"]>0 else " "
    print(f"  {thr:6.3f}  {vr['n_trades']:>6,} {vr['win_rate']:>6.1f}% {vr['profit_factor']:>5.2f}{vm}"
          f" ${vr['pnl']:>+8,.2f}   {tr['n_trades']:>6,} {tr['win_rate']:>6.1f}% "
          f"{tr['profit_factor']:>5.2f}{tm} ${tr['pnl']:>+8,.2f}")


# ============================================================
# 10. PLOTS
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 8))

axes[0,0].plot(hist["return"], color="darkorange", marker="o", markersize=2)
axes[0,0].set_title("RL: Return"); axes[0,0].grid(alpha=0.3)

val_epochs = [x[0] for x in hist["val_pnl_pnl"]]
val_pnls   = [x[1] for x in hist["val_pnl_pnl"]]
axes[0,1].plot(val_epochs, val_pnls, color="royalblue", marker="s", markersize=5)
axes[0,1].axvline(best_ckpt_epoch, color="red", ls="--", alpha=0.7, label=f"Best ep{best_ckpt_epoch}")
axes[0,1].axhline(0, color="black", ls="--", alpha=0.3)
axes[0,1].set_title("Val PnL por checkpoint"); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

axes[0,2].plot(hist["kl"], color="purple", label="KL")
ax2=axes[0,2].twinx()
ax2.plot(hist["lr"], color="gray", ls="--", alpha=0.6, label="LR")
axes[0,2].set_title("KL + LR schedule"); axes[0,2].grid(alpha=0.3)

# Equity curves TEST: IL vs BestVal vs LastEp con threshold elegido en VAL
colors={"IL(v3f)":"gray", f"BestVal(ep{best_ckpt_epoch})":"darkorange", "LastEp":"royalblue"}
axes[1,0].plot(test_df["timestamp"], exp_res_test["curve"],
               label=f"Experto ${exp_res_test['pnl']:+,.0f}", color="green", lw=1, alpha=0.7)
for mname, d in all_results.items():
    vthr, _ = select_threshold(d["val"], "score")
    tr = d["test"][vthr]
    axes[1,0].plot(test_df["timestamp"], tr["curve"],
                   label=f"{mname} ${tr['pnl']:+,.0f}(thr={vthr})", lw=1.2,
                   color=colors.get(mname,"black"))
axes[1,0].axhline(INITIAL_CAPITAL, color="black", ls="--", alpha=0.4)
axes[1,0].set_title("Equity TEST (thr de VAL score)"); axes[1,0].legend(fontsize=7); axes[1,0].grid(alpha=0.3)

# WinRate y PnL TEST por threshold para BestVal
thrs_plot=[t for t in CONF_THRESHOLDS if res_t[t]["n_trades"]>0 and t>0]
wrs_t=[res_t[t]["win_rate"] for t in thrs_plot]
pnls_t=[res_t[t]["pnl"] for t in thrs_plot]
wrs_v=[res_v[t]["win_rate"] for t in thrs_plot]
pnls_v=[res_v[t]["pnl"] for t in thrs_plot]
axes[1,1].plot(thrs_plot, wrs_v, color="royalblue", label="VAL", marker="o", markersize=2)
axes[1,1].plot(thrs_plot, wrs_t, color="darkorange", label="TEST", marker="o", markersize=2)
axes[1,1].axhline(50, color="red", ls="--", alpha=0.4)
axes[1,1].set_title("WinRate: VAL vs TEST"); axes[1,1].legend(); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(thrs_plot, pnls_v, color="royalblue", label="VAL", marker="o", markersize=2)
axes[1,2].plot(thrs_plot, pnls_t, color="darkorange", label="TEST", marker="o", markersize=2)
axes[1,2].axhline(0, color="black")
axes[1,2].set_title("PnL: VAL vs TEST"); axes[1,2].legend(); axes[1,2].grid(alpha=0.3)

plt.suptitle(f"v3i — Evaluacion limpia: threshold elegido en VAL (ep{best_ckpt_epoch})")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png", dpi=110)

# Guardar modelo y summary
vthr_sc, _ = select_threshold(all_results[f"BestVal(ep{best_ckpt_epoch})"]["val"], "score")
tr_final = all_results[f"BestVal(ep{best_ckpt_epoch})"]["test"][vthr_sc]
torch.save({
    "state_dict": best_ckpt_state,
    "feature_cols": FEATURE_COLS,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "clip_lo": lo_c.tolist(), "clip_hi": hi_c.tolist(),
    "medians": meds.tolist(),
    "label_map": LABEL_MAP,
    "threshold": vthr_sc,
    "config": {"h1":HIDDEN_1,"h2":HIDDEN_2,"dropout":DROPOUT},
    "version": "3i",
}, OUT_DIR/"model_final.pt")

summary = {
    "version": "3i",
    "best_ckpt_epoch": best_ckpt_epoch,
    "threshold_selected_on": "val_score",
    "val_threshold": float(vthr_sc),
    "test_pnl_clean": float(tr_final["pnl"]),
    "test_wr_clean": float(tr_final["win_rate"]),
    "test_pf_clean": float(tr_final["profit_factor"]),
    "test_n_trades_clean": int(tr_final["n_trades"]),
    "expert_test_pnl": float(exp_res_test["pnl"]),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3i (PRODUCCION)"); print(f"{'='*60}")
print(f"  Threshold elegido en VAL (score): {vthr_sc}")
print(f"  TEST PnL:     ${tr_final['pnl']:+,.2f}")
print(f"  TEST WR:      {tr_final['win_rate']:.1f}%")
print(f"  TEST trades:  {tr_final['n_trades']}")
print(f"  TEST PF:      {tr_final['profit_factor']:.2f}")
print(f"  Experto TEST: ${exp_res_test['pnl']:+,.2f}")
print("\nListo.")
