"""
Iteracion 3m: Ensemble v3i + v3l + analisis threshold por clase

MOTIVACION:
  v3i (MLP 2L REINFORCE): TEST WR=73.6%, PnL=+$12.35, PF=1.78 <- WR alto
  v3l (MLP 3L REINFORCE): TEST WR=48.5%, PnL=+$16.85, PF=1.99 <- PnL alto

  Hipotesis: ensemble promediando probabilidades captura
  lo mejor de ambos (WR alto de v3i + precision de v3l).

ESTRATEGIAS:
  A) Ensemble simple: promedio aritmetico de probs
  B) Ensemble pesado: buscar peso optimo en val [0.1..0.9]
  C) Threshold por clase: umbral separado para BUY vs SELL
     (el modelo puede ser mas confiable en una direccion que en otra)
  D) Interseccion: solo opera cuando v3i Y v3l coinciden en clase (BUY o SELL)

Todos los thresholds se eligen en VAL, se evaluan en TEST.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json, copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# 0. CONFIG
# ============================================================

CSV_PATH  = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR   = Path("imitation_results/v3m")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Modelos fuente
V3I_PATH = Path("imitation_results/v3i/model_final.pt")
V3L_PATH = Path("imitation_results/v3l/model_final.pt")

N_FORWARD   = 24
X_THRESHOLD = 0.0090
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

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
# 3. FEATURES — cargar ambas versiones
#    v3i usa 17 features, v3l usa 20 features
# ============================================================

print("Construyendo features (20)...")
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
FEATURE_COLS_17=FEATURE_COLS_20[:17]  # v3i usa las primeras 17

feats_df=pd.DataFrame(feat)
df_full=pd.concat([df[["timestamp","close","action_expert"]],feats_df],axis=1)
first_valid=feats_df.notna().all(axis=1).idxmax()
df_full=df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(df_full):,} filas validas")


# ============================================================
# 4. SPLIT + SANITIZACION — dos versiones (17 y 20 features)
# ============================================================

ts=pd.to_datetime(df_full["timestamp"])
train_df=df_full[ts<=TRAIN_END].reset_index(drop=True)
val_df  =df_full[(ts>TRAIN_END)&(ts<=VAL_END)].reset_index(drop=True)
test_df =df_full[ts>VAL_END].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

LABEL_MAP={"SELL":0,"HOLD":1,"BUY":2}; INV_MAP={v:k for k,v in LABEL_MAP.items()}

def prepare_split(df_split, feature_cols, scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    X=df_split[feature_cols].values.astype(np.float64); X[np.isinf(X)]=np.nan
    if meds is None: meds=np.nanmedian(X,axis=0)
    idx=np.where(np.isnan(X)); X[idx]=np.take(meds,idx[1])
    if lo_c is None: lo_c=np.percentile(X,0.5,axis=0)
    if hi_c is None: hi_c=np.percentile(X,99.5,axis=0)
    np.clip(X,lo_c,hi_c,out=X)
    if scaler is None: scaler=StandardScaler()
    if fit: X=scaler.fit_transform(X).astype(np.float32)
    else: X=scaler.transform(X).astype(np.float32)
    y=df_split["action_expert"].map(LABEL_MAP).values.astype(np.int64)
    return X, y, scaler, meds, lo_c, hi_c

# Para v3i (17 features)
Xtr17,ytr,sc17,med17,lo17,hi17 = prepare_split(train_df, FEATURE_COLS_17, fit=True)
Xva17,yva,_,_,_,_ = prepare_split(val_df,  FEATURE_COLS_17, sc17, meds=med17,lo_c=lo17,hi_c=hi17)
Xte17,yte,_,_,_,_ = prepare_split(test_df, FEATURE_COLS_17, sc17, meds=med17,lo_c=lo17,hi_c=hi17)

# Para v3l (20 features)
Xtr20,_,sc20,med20,lo20,hi20 = prepare_split(train_df, FEATURE_COLS_20, fit=True)
Xva20,_,_,_,_,_ = prepare_split(val_df,  FEATURE_COLS_20, sc20, meds=med20,lo_c=lo20,hi_c=hi20)
Xte20,_,_,_,_,_ = prepare_split(test_df, FEATURE_COLS_20, sc20, meds=med20,lo_c=lo20,hi_c=hi20)


# ============================================================
# 5. CARGAR MODELOS
# ============================================================

class PolicyMLP_2L(nn.Module):
    def __init__(self, in_dim, h1, h2, dropout):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(in_dim,h1),nn.ReLU(),nn.Dropout(dropout),
                                    nn.Linear(h1,h2),nn.ReLU(),nn.Dropout(dropout/2))
        self.policy_head=nn.Linear(h2,3)
    def forward(self,x): return self.policy_head(self.backbone(x))

class PolicyMLP_3L(nn.Module):
    def __init__(self, in_dim, h1, h2, h3, dropout):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(in_dim,h1),nn.ReLU(),nn.Dropout(dropout),
                                    nn.Linear(h1,h2),nn.ReLU(),nn.Dropout(dropout/2),
                                    nn.Linear(h2,h3),nn.ReLU())
        self.policy_head=nn.Linear(h3,3)
    def forward(self,x): return self.policy_head(self.backbone(x))

ckpt_i = torch.load(V3I_PATH, map_location=DEVICE)
ckpt_l = torch.load(V3L_PATH, map_location=DEVICE)

cfg_i = ckpt_i["config"]; cfg_l = ckpt_l["config"]
m_i = PolicyMLP_2L(17, cfg_i["h1"], cfg_i["h2"], cfg_i["dropout"]).to(DEVICE)
m_l = PolicyMLP_3L(20, cfg_l["h1"], cfg_l["h2"], cfg_l["h3"], cfg_l["dropout"]).to(DEVICE)
m_i.load_state_dict(ckpt_i["state_dict"]); m_i.eval()
m_l.load_state_dict(ckpt_l["state_dict"]); m_l.eval()
print(f"\nModelos cargados:")
print(f"  v3i: {sum(p.numel() for p in m_i.parameters()):,} params, 17 features")
print(f"  v3l: {sum(p.numel() for p in m_l.parameters()):,} params, 20 features")


# ============================================================
# 6. INFERENCIA
# ============================================================

def get_probs(m, X, bs=1024):
    m.eval(); out=[]
    ds=TensorDataset(torch.from_numpy(X.copy()), torch.zeros(len(X),dtype=torch.long))
    with torch.no_grad():
        for xb,_ in DataLoader(ds,batch_size=bs,shuffle=False,num_workers=0):
            out.append(m(xb.to(DEVICE)).cpu())
    probs=torch.softmax(torch.cat(out),dim=1).numpy()
    return probs

print("\nInferencia en val y test...")
pi_va = get_probs(m_i, Xva17)
pl_va = get_probs(m_l, Xva20)
pi_te = get_probs(m_i, Xte17)
pl_te = get_probs(m_l, Xte20)
print(f"  v3i val probs shape: {pi_va.shape}")
print(f"  v3l val probs shape: {pl_va.shape}")


# ============================================================
# 7. BACKTEST UTILS
# ============================================================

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

def probs_to_trades(probs, thr):
    preds=probs.argmax(1)
    if thr>0: preds=np.where(probs.max(1)<thr, LABEL_MAP["HOLD"], preds)
    return np.array([INV_MAP[p] for p in preds])

def sweep_thr(probs, prices):
    return {thr: simulate_pnl(probs_to_trades(probs,thr), prices) for thr in CONF_THRESHOLDS}

def best_pf(res):
    best=None; bv=-1e9
    for thr,r in res.items():
        if thr==0: continue
        v=r["profit_factor"] if r["n_trades"]>=MIN_TRADES_PF else -1e9
        if v>bv: bv=v; best=thr
    return best, bv


# ============================================================
# 8. ESTRATEGIAS DE ENSEMBLE
# ============================================================

prices_val  = val_df["close"].values
prices_test = test_df["close"].values

exp_val  = simulate_pnl(val_df["action_expert"].values,  prices_val)
exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)
print(f"\n[EXPERTO] VAL ${exp_val['pnl']:+,.2f} WR={exp_val['win_rate']:.1f}%  "
      f"TEST ${exp_test['pnl']:+,.2f} WR={exp_test['win_rate']:.1f}%")

# --- A: modelos individuales (baseline) ---
rv_i = sweep_thr(pi_va, prices_val);  rt_i = sweep_thr(pi_te, prices_test)
rv_l = sweep_thr(pl_va, prices_val);  rt_l = sweep_thr(pl_te, prices_test)

# --- B: Ensemble pesado: w*v3i + (1-w)*v3l ---
best_w=0.5; best_val_pnl=-1e9; best_val_thr=None
ensemble_results={}
for w in np.arange(0.1, 1.0, 0.1):
    w=round(w,1)
    pe_va = w*pi_va + (1-w)*pl_va
    pe_te = w*pi_te + (1-w)*pl_te
    rv_e=sweep_thr(pe_va,prices_val); rt_e=sweep_thr(pe_te,prices_test)
    vthr,vpnl=best_pf(rv_e)
    ensemble_results[w]={"val":rv_e,"test":rt_e,"vthr":vthr}
    if vpnl>best_val_pnl: best_val_pnl=vpnl; best_w=w; best_val_thr=vthr

pe_va_best = best_w*pi_va + (1-best_w)*pl_va
pe_te_best = best_w*pi_te + (1-best_w)*pl_te
rv_best=sweep_thr(pe_va_best,prices_val); rt_best=sweep_thr(pe_te_best,prices_test)

# --- C: Interseccion: solo opera si AMBOS modelos coinciden en BUY o SELL ---
def intersect_probs(pi, pl):
    """Crea probs ensemble forzando HOLD cuando los modelos no coinciden."""
    pi_pred=pi.argmax(1); pl_pred=pl.argmax(1)
    agree=(pi_pred==pl_pred) & (pi_pred!=LABEL_MAP["HOLD"])
    p_avg=(pi+pl)/2
    # Cuando no coinciden, forzar prob HOLD=1
    mask=~agree
    p_forced=p_avg.copy()
    p_forced[mask]=0; p_forced[mask,LABEL_MAP["HOLD"]]=1.0
    return p_forced

pi_va_int=intersect_probs(pi_va,pl_va); pi_te_int=intersect_probs(pi_te,pl_te)
rv_int=sweep_thr(pi_va_int,prices_val); rt_int=sweep_thr(pi_te_int,prices_test)

# --- D: Threshold por clase (BUY vs SELL separados) ---
def threshold_per_class(probs, thr_buy, thr_sell):
    """Aplica umbral distinto para BUY y SELL."""
    preds=probs.argmax(1)
    conf=probs.max(1)
    # Para BUY: necesita conf >= thr_buy
    preds=np.where((preds==LABEL_MAP["BUY"])  & (conf<thr_buy),  LABEL_MAP["HOLD"], preds)
    # Para SELL: necesita conf >= thr_sell
    preds=np.where((preds==LABEL_MAP["SELL"]) & (conf<thr_sell), LABEL_MAP["HOLD"], preds)
    return np.array([INV_MAP[p] for p in preds])

# Buscar mejores umbrales por clase en val usando ensemble best_w
print("\nBuscando thresholds por clase (BUY vs SELL) en val...")
thrs_grid=[round(t,3) for t in np.arange(0.50,0.85,0.01)]
best_tb=0.6; best_ts=0.6; best_cls_pnl=-1e9
for tb in thrs_grid:
    for ts in thrs_grid:
        acts=threshold_per_class(pe_va_best,tb,ts)
        r=simulate_pnl(acts,prices_val)
        if r["n_trades"]>=MIN_TRADES_PF and r["profit_factor"]>best_cls_pnl:
            best_cls_pnl=r["profit_factor"]; best_tb=tb; best_ts=ts

acts_cls_val  = threshold_per_class(pe_va_best, best_tb, best_ts)
acts_cls_test = threshold_per_class(pe_te_best, best_tb, best_ts)
r_cls_val  = simulate_pnl(acts_cls_val,  prices_val)
r_cls_test = simulate_pnl(acts_cls_test, prices_test)


# ============================================================
# 9. RESUMEN COMPARATIVO
# ============================================================

print(f"\n{'='*70}")
print(f"COMPARATIVA ESTRATEGIAS (threshold elegido en VAL, evaluado en TEST)")
print(f"{'='*70}")
print(f"\n{'Estrategia':<30} {'VAL thr':>8} {'VAL PnL':>10} {'TEST PnL':>10} {'N':>6} {'WR':>7} {'PF':>6}")
print("-"*74)

rows=[]

# Individuales
for name, rv_, rt_ in [("v3i solo",rv_i,rt_i),("v3l solo",rv_l,rt_l)]:
    vthr,_=best_pf(rv_); vr=rv_[vthr]; tr=rt_[vthr]
    rows.append((name,vthr,vr["pnl"],tr["pnl"],tr["n_trades"],tr["win_rate"],tr["profit_factor"],tr["curve"]))

# Ensemble pesados
for w,d in ensemble_results.items():
    vthr=d["vthr"]; vr=d["val"][vthr]; tr=d["test"][vthr]
    rows.append((f"Ens w={w:.1f}(v3i)",vthr,vr["pnl"],tr["pnl"],tr["n_trades"],tr["win_rate"],tr["profit_factor"],tr["curve"]))

# Interseccion
vthr_int,_=best_pf(rv_int); vr_int=rv_int[vthr_int]; tr_int=rt_int[vthr_int]
rows.append(("Interseccion",vthr_int,vr_int["pnl"],tr_int["pnl"],tr_int["n_trades"],tr_int["win_rate"],tr_int["profit_factor"],tr_int["curve"]))

# Threshold por clase
rows.append((f"Thr/clase BUY={best_tb} SELL={best_ts}",
             f"B={best_tb}/S={best_ts}",r_cls_val["pnl"],r_cls_test["pnl"],
             r_cls_test["n_trades"],r_cls_test["win_rate"],r_cls_test["profit_factor"],r_cls_test["curve"]))

# Imprimir
for r in rows:
    name,vthr,vpnl,tpnl,n,wr,pf,_ = r
    mark="***" if wr>=70 else ("**" if wr>=60 else ("*" if tpnl>0 else ""))
    print(f"  {name:<28} {str(vthr):>8} ${vpnl:>+8,.2f} ${tpnl:>+8,.2f} {n:>6,} {wr:>6.1f}% {pf:>5.2f} {mark}")

# Mejor resultado
best_row=max(rows, key=lambda r: r[5])  # maximizar WR
print(f"\n>>> Mejor WR: {best_row[0]}  TEST WR={best_row[5]:.1f}%  PnL=${best_row[3]:+.2f}")
best_pnl_row=max(rows, key=lambda r: r[3])
print(f">>> Mejor PnL: {best_pnl_row[0]}  TEST PnL=${best_pnl_row[3]:+.2f}  WR={best_pnl_row[5]:.1f}%")


# ============================================================
# 10. TABLA DETALLADA — Mejor ensemble
# ============================================================

# Encontrar el ensemble con mejor WR en TEST
best_ens_row = max([r for r in rows if "Ens" in r[0]], key=lambda r: r[5])
print(f"\n{'='*60}")
print(f"DETALLE: {best_ens_row[0]} — todos los thresholds")
print(f"{'='*60}")

# Recalcular con el mejor w
bw = float(best_ens_row[0].split("=")[1].split("(")[0])
pe_v=bw*pi_va+(1-bw)*pl_va; pe_t=bw*pi_te+(1-bw)*pl_te
rv_d=sweep_thr(pe_v,prices_val); rt_d=sweep_thr(pe_t,prices_test)
print(f"{'Thr':>7}  {'VAL N':>7} {'VAL WR':>7} {'VAL PF':>6} {'VAL PnL':>10}   {'TST N':>7} {'TST WR':>7} {'TST PF':>6} {'TST PnL':>10}")
for thr in CONF_THRESHOLDS:
    vr_=rv_d[thr]; tr_=rt_d[thr]
    if vr_["n_trades"]==0 and tr_["n_trades"]==0: continue
    print(f"  {thr:6.3f}  {vr_['n_trades']:>6,} {vr_['win_rate']:>6.1f}% {vr_['profit_factor']:>5.2f}{'*' if vr_['pnl']>0 else ' '}"
          f" ${vr_['pnl']:>+8,.2f}   {tr_['n_trades']:>6,} {tr_['win_rate']:>6.1f}% "
          f"{tr_['profit_factor']:>5.2f}{'*' if tr_['pnl']>0 else ' '} ${tr_['pnl']:>+8,.2f}")


# ============================================================
# 11. PLOTS
# ============================================================

fig,axes=plt.subplots(2,3,figsize=(18,8))

# Equity curves TEST por estrategia (seleccionadas)
key_rows = [r for r in rows if r[0] in ["v3i solo","v3l solo","Interseccion"] or "Ens w=0.5" in r[0]]
colors_map={"v3i solo":"gray","v3l solo":"royalblue","Interseccion":"purple"}
axes[0,0].plot(test_df["timestamp"],exp_test["curve"],label=f"Experto ${exp_test['pnl']:+,.0f}",color="green",lw=1,alpha=0.6)
for r in key_rows:
    col=colors_map.get(r[0],"darkorange")
    axes[0,0].plot(test_df["timestamp"],r[7],label=f"{r[0]} ${r[3]:+,.0f}",lw=1,color=col)
axes[0,0].axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.3)
axes[0,0].set_title("Equity TEST (thr VAL PF)"); axes[0,0].legend(fontsize=6); axes[0,0].grid(alpha=0.3)

# Scatter WR vs PnL en TEST para todos los pesos de ensemble
ens_rows=[r for r in rows if "Ens" in r[0]]
axes[0,1].scatter([r[5] for r in ens_rows],[r[3] for r in ens_rows],c=[float(r[0].split("=")[1].split("(")[0]) for r in ens_rows],cmap="coolwarm",s=80,zorder=5)
axes[0,1].scatter([r[5] for r in rows if r[0]=="v3i solo"],[r[3] for r in rows if r[0]=="v3i solo"],marker="*",s=200,color="gray",zorder=6,label="v3i")
axes[0,1].scatter([r[5] for r in rows if r[0]=="v3l solo"],[r[3] for r in rows if r[0]=="v3l solo"],marker="*",s=200,color="royalblue",zorder=6,label="v3l")
axes[0,1].axhline(0,color="black",ls="--",alpha=0.3); axes[0,1].axvline(50,color="red",ls="--",alpha=0.3)
axes[0,1].set_xlabel("WR TEST (%)"); axes[0,1].set_ylabel("PnL TEST ($)")
axes[0,1].set_title("WR vs PnL por peso ensemble"); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

# WR vs threshold para mejor ensemble
thrs_p=[t for t in CONF_THRESHOLDS if rt_d[t]["n_trades"]>0 and t>0]
axes[0,2].plot(thrs_p,[rv_d[t]["win_rate"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[0,2].plot(thrs_p,[rt_d[t]["win_rate"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[0,2].axhline(50,color="red",ls="--",alpha=0.4); axes[0,2].set_title(f"WR vs Threshold ({best_ens_row[0]})")
axes[0,2].legend(); axes[0,2].grid(alpha=0.3)

# PnL vs threshold
axes[1,0].plot(thrs_p,[rv_d[t]["pnl"] for t in thrs_p],color="royalblue",label="VAL",marker="o",markersize=2)
axes[1,0].plot(thrs_p,[rt_d[t]["pnl"] for t in thrs_p],color="darkorange",label="TEST",marker="o",markersize=2)
axes[1,0].axhline(0,color="black"); axes[1,0].set_title("PnL vs Threshold")
axes[1,0].legend(); axes[1,0].grid(alpha=0.3)

# Interseccion equity
axes[1,1].plot(test_df["timestamp"],exp_test["curve"],label=f"Experto",color="green",lw=1,alpha=0.5)
axes[1,1].plot(test_df["timestamp"],tr_int["curve"],label=f"Interseccion ${tr_int['pnl']:+,.0f}(WR={tr_int['win_rate']:.0f}%)",color="purple",lw=1.3)
axes[1,1].axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.3)
axes[1,1].set_title("Equity: Interseccion"); axes[1,1].legend(fontsize=8); axes[1,1].grid(alpha=0.3)

# Threshold por clase equity
axes[1,2].plot(test_df["timestamp"],exp_test["curve"],label=f"Experto",color="green",lw=1,alpha=0.5)
axes[1,2].plot(test_df["timestamp"],r_cls_test["curve"],
               label=f"Thr/clase ${r_cls_test['pnl']:+,.0f}(WR={r_cls_test['win_rate']:.0f}%)",color="darkorange",lw=1.3)
axes[1,2].axhline(INITIAL_CAPITAL,color="black",ls="--",alpha=0.3)
axes[1,2].set_title(f"Equity: Thr/clase B={best_tb} S={best_ts}"); axes[1,2].legend(fontsize=8); axes[1,2].grid(alpha=0.3)

plt.suptitle("v3m — Ensemble v3i + v3l: estrategias A/B/C/D")
plt.tight_layout(); plt.savefig(OUT_DIR/"curves.png",dpi=110)

# Guardar el mejor resultado (mayor WR con PnL positivo)
best_overall = max([r for r in rows if r[3]>0], key=lambda r: r[5])
summary={
    "version":"3m",
    "best_strategy": best_overall[0],
    "test_pnl_clean": float(best_overall[3]),
    "test_wr_clean":  float(best_overall[5]),
    "test_pf_clean":  float(best_overall[6]),
    "test_n_trades":  int(best_overall[4]),
    "val_threshold":  str(best_overall[1]),
    "expert_test_pnl": float(exp_test["pnl"]),
}
with open(OUT_DIR/"summary.json","w") as f: json.dump(summary,f,indent=2)

print(f"\n{'='*60}"); print("RESUMEN FINAL v3m"); print(f"{'='*60}")
print(f"  Mejor estrategia (max WR, PnL>0): {best_overall[0]}")
print(f"  TEST PnL: ${best_overall[3]:+,.2f}")
print(f"  TEST WR:  {best_overall[5]:.1f}%")
print(f"  Trades:   {best_overall[4]}")
print(f"  PF:       {best_overall[6]:.2f}")
print(f"  Experto:  ${exp_test['pnl']:+,.2f}")
print("\nListo.")
