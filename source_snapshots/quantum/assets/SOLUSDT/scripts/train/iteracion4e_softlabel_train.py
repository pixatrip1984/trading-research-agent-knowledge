"""
Iteración 4e: IL con Augmentación Estricta + BayesianFeatureGate

FIX respecto a v4d (causa raíz):
  v4d generaba K versiones con subconjuntos ALEATORIOS del pool de variantes.
  El mismo bar t aparecía con etiqueta SELL en versión 1 y HOLD en versión 3.
  Gradientes contradictorios → val_f1 pico en ep2, WR TEST = 25%.

SOLUCIÓN (Augmentación determinista estricta):
  Un bar vecino t' recibe la misma etiqueta que el experto en t_exp si y
  solo si:
    1. El precio objetivo EXACTO del experto (close[t_exp]×(1±X)) es
       alcanzable desde t' en N_FORWARD barras.
    2. El retorno neto desde close[t'] a ese precio objetivo ≥ min_pnl_usd.
    3. No hay experto en dirección contraria dentro del mismo radio (conflicto
       → HOLD, excluido).

  Sin aleatoriedad. Sin K versiones. UN solo dataset sin contradicciones.
  El modelo aprende de entradas variadas pero todas económicamente válidas.

Baseline a superar: v3p+v3m  WR=77.1%  PnL=+$14.96  n=35  thr=0.740
"""

import sys
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_REPO))
from shared.utils.expert_augmenter import augment_expert_strict, compute_expert_labels


# ============================================================
# CONFIG
# ============================================================

CSV_PATH = Path("/home/dell/space/quantum/assets/SOLUSDT/data/SOLUSDT_5min_full.csv")
OUT_DIR  = Path("/home/dell/space/imitation_results/v4e_soft")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FORWARD   = 24
X_THRESHOLD = 0.0090
DATA_START  = "2022-01-01"
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
MIN_TRADES_PF   = 20

# Augmentation — determinista (sin n_versions ni seed)
AUG_RADIUS  = 4
AUG_MIN_PNL = 0.20

# Arquitectura (igual que v3p y v4d)
HIDDEN_1 = 256
HIDDEN_2 = 128
DROPOUT  = 0.25

# IL
IL_LR_MAX    = 3e-4
IL_LR_MIN    = 5e-5
IL_EPOCHS    = 80
IL_BS        = 512
LABEL_SMOOTH = 0.1   # label smoothing sobre hard labels del dataset aumentado

CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2)  for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3)  for t in np.arange(0.60, 0.905, 0.005).tolist()]
)

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ============================================================
# 1. DATOS
# ============================================================

print(f"\nCargando CSV (desde {DATA_START})...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
N  = len(df)
print(f"  {N:,} filas  |  {df['timestamp'].min()} → {df['timestamp'].max()}")


# ============================================================
# 2. EXPERT AUGMENTATION ESTRICTA (determinista)
# ============================================================

print(f"\nAugmentación estricta (radius={AUG_RADIUS}, min_pnl=${AUG_MIN_PNL})...")
action_aug = augment_expert_strict(
    df,
    N_FORWARD    = N_FORWARD,
    X_THRESHOLD  = X_THRESHOLD,
    FEE_TAKER    = FEE_TAKER,
    POSITION_SIZE= POSITION_SIZE,
    radius       = AUG_RADIUS,
    min_pnl_usd  = AUG_MIN_PNL,
)
df["action_expert"] = action_aug


# ============================================================
# 3. FEATURES (17)
# ============================================================

print("\nConstruyendo 17 features...")
ts_dt = pd.to_datetime(df["timestamp"])
s_c   = pd.Series(df["close"].values)
s_h   = pd.Series(df["high"].values)
s_l   = pd.Series(df["low"].values)
s_vol = pd.Series(df["volume"].values)
log_c = np.log(df["close"].values)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))

feat = {}
for k in [1, 6, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]]))
feat["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]]))
feat["vol_12"]  = ret_1s.rolling(12, min_periods=12).std()
feat["vol_48"]  = ret_1s.rolling(48, min_periods=48).std()

dp  = s_c.diff()
g   = dp.where(dp > 0, 0.0)
lo_ = (-dp).where(dp < 0, 0.0)
ag  = g.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
al_ = lo_.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
feat["rsi_14"]  = (100 - 100 / (1 + ag / al_.replace(0, np.nan))) / 100.0

sma20 = s_c.rolling(20, min_periods=20).mean()
std20 = s_c.rolling(20, min_periods=20).std()
feat["bb_pos"]  = (s_c - sma20) / (2 * std20.replace(0, np.nan))

def cz(s, w):
    mu = s.rolling(w, min_periods=w).mean()
    sd = s.rolling(w, min_periods=w).std()
    return (s - mu) / sd.replace(0, np.nan)

feat["vol_z50"] = cz(s_vol, 50)
s_delta = (pd.Series(df["delta"].values) if "delta" in df.columns
           else pd.Series(np.zeros(N)))
feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

rm  = s_h.rolling(288, min_periods=288).max()
rmi = s_l.rolling(288, min_periods=288).min()
feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)

hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
dow  = ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
feat["dow_sin"]  = pd.Series(np.sin(2 * np.pi * dow / 7))
feat["dow_cos"]  = pd.Series(np.cos(2 * np.pi * dow / 7))

FEATURE_COLS = list(feat.keys())
assert len(FEATURE_COLS) == 17

feats_df = pd.DataFrame(feat)
df_full  = pd.concat([df[["timestamp", "close", "action_expert"]], feats_df], axis=1)
first_v  = feats_df.notna().all(axis=1).idxmax()
df_full  = df_full.iloc[first_v:].reset_index(drop=True)

print(f"  {len(df_full):,} filas válidas  |  {len(FEATURE_COLS)} features")


# ============================================================
# 4. SPLIT
# ============================================================

ts      = pd.to_datetime(df_full["timestamp"])
mask_tr = ts <= TRAIN_END
mask_va = (ts > TRAIN_END) & (ts <= VAL_END)
mask_te = ts > VAL_END

train_df = df_full[mask_tr].reset_index(drop=True)
val_df   = df_full[mask_va].reset_index(drop=True)
test_df  = df_full[mask_te].reset_index(drop=True)

# Hard labels del dataset aumentado (un solo array, sin contradicciones)
ytr = np.array([LABEL_MAP[a] for a in train_df["action_expert"]]).astype(np.int64)
yva = np.array([LABEL_MAP[a] for a in val_df["action_expert"]]).astype(np.int64)
yte = np.array([LABEL_MAP[a] for a in test_df["action_expert"]]).astype(np.int64)

counts = np.bincount(ytr)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")
print(f"TRAIN labels: SELL={counts[0]:,}  HOLD={counts[1]:,}  BUY={counts[2]:,}")


# ============================================================
# 5. PREPROCESADO
# ============================================================

def preprocess(dfs, scaler=None, fit=False, meds=None, lo_c=None, hi_c=None):
    X = dfs[FEATURE_COLS].values.astype(np.float64)
    X[np.isinf(X)] = np.nan
    if meds is None:
        meds = np.nanmedian(X, axis=0)
    nans = np.where(np.isnan(X))
    X[nans] = np.take(meds, nans[1])
    if lo_c is None:
        lo_c = np.percentile(X, 0.5, axis=0)
    if hi_c is None:
        hi_c = np.percentile(X, 99.5, axis=0)
    np.clip(X, lo_c, hi_c, out=X)
    if scaler is None:
        scaler = StandardScaler()
    X = (scaler.fit_transform(X) if fit else scaler.transform(X)).astype(np.float32)
    return X, scaler, meds, lo_c, hi_c

Xtr, sc, med, lo, hi = preprocess(train_df, fit=True)
Xva, _, _, _, _      = preprocess(val_df,  sc, meds=med, lo_c=lo, hi_c=hi)
Xte, _, _, _, _      = preprocess(test_df, sc, meds=med, lo_c=lo, hi_c=hi)

print(f"\nXtr={Xtr.shape}  Xva={Xva.shape}  Xte={Xte.shape}")


# ============================================================
# 6. MODELO
# ============================================================

class BayesianFeatureGate(nn.Module):
    """Capa multiplicativa aprendible: sigma(alpha_i) por feature."""
    def __init__(self, n: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(n))
    def forward(self, x):
        return x * torch.sigmoid(self.log_alpha)
    def weights(self):
        return torch.sigmoid(self.log_alpha).detach().cpu().numpy()


class PolicyMLP_Bay(nn.Module):
    def __init__(self, input_dim, h1, h2, dropout):
        super().__init__()
        self.gate     = BayesianFeatureGate(input_dim)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),         nn.ReLU(), nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)
    def forward(self, x):
        return self.policy_head(self.backbone(self.gate(x)))


model    = PolicyMLP_Bay(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo v4e: BayesGate(17) → {HIDDEN_1} → {HIDDEN_2} → 3  ({n_params:,} params)")


# ============================================================
# 7. FASE IL
# ============================================================

def smooth_ce_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float) -> torch.Tensor:
    log_prob = F.log_softmax(logits, dim=1)
    nll      = F.nll_loss(log_prob, targets)
    smooth   = -log_prob.mean()
    return (1 - eps) * nll + eps * smooth


ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
dl_tr = DataLoader(ds_tr, batch_size=IL_BS, shuffle=True, num_workers=0)
dl_va = DataLoader(
    TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
    batch_size=IL_BS, shuffle=False, num_workers=0,
)

il_optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
il_sched = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=IL_LR_MIN)

best_il_f1    = 0.0
best_il_state = None
il_hist       = {"loss": [], "val_f1": [], "gate_mean": [], "gate_std": []}

print(f"\n{'='*60}")
print(f"FASE IL: {IL_EPOCHS} épocas  |  label_smooth={LABEL_SMOOTH}  |  aug estricto")
print(f"  Train: {len(Xtr):,}  |  Val: {len(Xva):,}")
print(f"{'='*60}")

for ep in range(1, IL_EPOCHS + 1):
    model.train()
    tl, ns = 0.0, 0
    for xb, yb in dl_tr:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        loss = smooth_ce_loss(model(xb), yb, LABEL_SMOOTH)
        il_optim.zero_grad()
        loss.backward()
        il_optim.step()
        tl += loss.item() * len(xb)
        ns += len(xb)
    il_sched.step()

    model.eval()
    ap, ay = [], []
    with torch.no_grad():
        for xb, yb in dl_va:
            ap.append(model(xb.to(DEVICE)).argmax(1).cpu())
            ay.append(yb)
    preds = torch.cat(ap).numpy()
    true  = torch.cat(ay).numpy()
    vf1   = f1_score(true, preds, average="macro", zero_division=0)

    gw = model.gate.weights()
    il_hist["loss"].append(tl / ns)
    il_hist["val_f1"].append(vf1)
    il_hist["gate_mean"].append(float(gw.mean()))
    il_hist["gate_std"].append(float(gw.std()))

    if vf1 > best_il_f1:
        best_il_f1    = vf1
        best_il_state = copy.deepcopy(model.state_dict())

    if ep % 10 == 0:
        print(f"  ep{ep:3d}  loss={tl/ns:.4f}  val_f1={vf1:.4f}  "
              f"gate=[{gw.min():.3f},{gw.max():.3f}]  mean={gw.mean():.3f}")

model.load_state_dict(best_il_state)
print(f"\nMejor IL val_f1={best_il_f1:.4f}")
print(classification_report(true, preds, target_names=["SELL", "HOLD", "BUY"], zero_division=0))


# ============================================================
# 8. BACKTEST
# ============================================================

def get_probs(m, X, bs=1024):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(m(torch.tensor(X[i:i+bs], device=DEVICE)), dim=1).cpu())
    return torch.cat(out).numpy()


def simulate_pnl(acts, prices):
    eq  = INITIAL_CAPITAL; pos = 0; ep_p = 0.0
    nt = nw = 0
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    wins, losses = [], []
    for t, (a, price) in enumerate(zip(acts, prices)):
        des = 1 if a == "BUY" else (-1 if a == "SELL" else 0)
        if des != pos:
            if pos != 0:
                net = pos*(price-ep_p)/ep_p*POSITION_SIZE - 2*FEE_TAKER*POSITION_SIZE
                eq += net; nt += 1
                (wins if net > 0 else losses).append(abs(net))
                if net > 0: nw += 1
            if des != 0: ep_p = price
            pos = des
        curve[t] = eq
    if pos != 0:
        net = pos*(prices[-1]-ep_p)/ep_p*POSITION_SIZE - 2*FEE_TAKER*POSITION_SIZE
        eq += net; nt += 1
        (wins if net > 0 else losses).append(abs(net))
        if net > 0: nw += 1; curve[-1] = eq
    peak = np.maximum.accumulate(curve)
    aw = float(np.mean(wins))   if wins   else 0.0
    al = float(np.mean(losses)) if losses else 0.0
    pf = aw*len(wins)/(al*len(losses)) if losses and al > 0 else 0.0
    return {"pnl": eq-INITIAL_CAPITAL, "n_trades": nt,
            "win_rate": nw/nt*100 if nt > 0 else 0.0,
            "max_dd": ((curve-peak)/(peak+1e-9)).min()*100,
            "curve": curve, "avg_win": aw, "avg_loss": -al, "profit_factor": pf}


def sweep(probs, prices):
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        res[thr] = simulate_pnl(np.array([INV_MAP[p] for p in preds]), prices)
    return res


def best_thr(results, crit="pf"):
    best, bv = None, -np.inf
    for thr, r in results.items():
        if thr == 0.0: continue
        v = (r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9) if crit == "pf" else r["pnl"]
        if v > bv: bv, best = v, thr
    return best, bv


probs_va = get_probs(model, Xva)
probs_te = get_probs(model, Xte)
prices_va = val_df["close"].values.astype(np.float64)
prices_te = test_df["close"].values.astype(np.float64)

res_va = sweep(probs_va, prices_va)
res_te = sweep(probs_te, prices_te)

thr_pf, _ = best_thr(res_va, "pf")
va = res_va[thr_pf]; te = res_te[thr_pf]

print(f"\n{'='*60}")
print(f"RESULTADOS v4e (thr={thr_pf} por PF en VAL)")
print(f"{'='*60}")
print(f"  VAL : n={va['n_trades']:3d}  WR={va['win_rate']:.1f}%  PnL=${va['pnl']:+.2f}  PF={va['profit_factor']:.2f}")
print(f"  TEST: n={te['n_trades']:3d}  WR={te['win_rate']:.1f}%  PnL=${te['pnl']:+.2f}  PF={te['profit_factor']:.2f}  DD={te['max_dd']:.1f}%")
print(f"\n  BASELINE v3p+v3m: WR=77.1%  PnL=+$14.96  n=35  thr=0.740")
print(f"  v4d (fallido):    WR=25.0%  PnL=-$4.46   n=20  thr=0.560")

print(f"\nTabla por threshold (TEST):")
print(f"{'thr':>8}  {'n':>5}  {'WR%':>7}  {'PnL':>8}  {'PF':>6}")
print("-" * 42)
for thr in [0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.85]:
    if thr in res_te:
        r = res_te[thr]
        print(f"  {thr:.3f}  {r['n_trades']:>5}  {r['win_rate']:>6.1f}%  "
              f"${r['pnl']:>7.2f}  {r['profit_factor']:>6.2f}")


# ============================================================
# 9. GUARDAR MODELO
# ============================================================

gw_final = model.gate.weights()
ck = {
    "state_dict":   best_il_state,
    "config": {
        "h1": HIDDEN_1, "h2": HIDDEN_2, "dropout": DROPOUT,
        "input_dim": 17, "arch": "PolicyMLP_Bay_SoftLabel",
        "aug_radius": AUG_RADIUS, "aug_n_versions": AUG_N_VERSIONS,
        "aug_min_pnl": AUG_MIN_PNL,
    },
    "feature_cols":  FEATURE_COLS,
    "scaler_mean":   sc.mean_.tolist(),
    "scaler_scale":  sc.scale_.tolist(),
    "clip_lo":       lo.tolist(),
    "clip_hi":       hi.tolist(),
    "medians":       med.tolist(),
    "gate_weights":  gw_final.tolist(),
    "best_thr_pf":   thr_pf,
    "metrics_val":   {k: v for k, v in va.items() if k != "curve"},
    "metrics_test":  {k: v for k, v in te.items() if k != "curve"},
    "il_hist":       il_hist,
    "aug_method":    "strict_deterministic",
}
torch.save(ck, OUT_DIR / "model_final.pt")
print(f"\nModelo guardado: {OUT_DIR}/model_final.pt")


# ============================================================
# 10. PLOTS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f"v4e AugEstricto+BayesGate  |  TEST: WR={te['win_rate']:.1f}%  "
    f"PnL=${te['pnl']:+.2f}  n={te['n_trades']}  (baseline WR=77.1%)",
    fontsize=11,
)

# — Pesos bayesianos —
ax = axes[0, 0]
idx_s  = np.argsort(gw_final)[::-1]
colors = ["steelblue" if gw_final[i] >= 0.5 else "salmon" for i in idx_s]
ax.barh([FEATURE_COLS[i] for i in idx_s], [gw_final[i] for i in idx_s], color=colors)
ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="prior (0.5)")
ax.set_xlabel("σ(αᵢ)")
ax.set_title("Relevancia bayesiana por feature")
ax.legend(fontsize=8)

# — Equity curve TEST —
ax = axes[0, 1]
ax.plot(te["curve"], color="steelblue", linewidth=1.2)
ax.axhline(INITIAL_CAPITAL, color="black", linestyle="--", alpha=0.4)
ax.set_title(f"Equity TEST  (thr={thr_pf})")
ax.set_ylabel("USD")

# — Historia IL —
ax  = axes[1, 0]
ax2 = ax.twinx()
ax.plot(il_hist["loss"],    color="tomato",    linewidth=1, label="loss")
ax2.plot(il_hist["val_f1"], color="steelblue", linewidth=1, label="val_f1")
ax.set_xlabel("Época"); ax.set_ylabel("Loss", color="tomato")
ax2.set_ylabel("Val F1", color="steelblue"); ax.set_title("Historia IL")
lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
labs  = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
ax.legend(lines, labs, fontsize=8)

# — Gate convergencia —
ax = axes[1, 1]
gm = np.array(il_hist["gate_mean"])
gs = np.array(il_hist["gate_std"])
ax.plot(gm, color="purple", linewidth=1.2, label="mean")
ax.fill_between(range(len(gm)), gm - gs, gm + gs, alpha=0.2, color="purple")
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6, label="prior")
ax.set_xlabel("Época"); ax.set_ylabel("σ(αᵢ) promedio")
ax.set_title("Convergencia gate bayesiana (soft labels)")
ax.legend(fontsize=8)

plt.tight_layout()
plot_path = OUT_DIR / "training_summary.png"
plt.savefig(plot_path, dpi=110)
print(f"Plot: {plot_path}")

gw_idx = np.argsort(gw_final)[::-1]
print(f"\nPesos bayesianos finales (top-6):")
for i in gw_idx[:6]:
    print(f"  {FEATURE_COLS[i]:<18} w={gw_final[i]:.4f}")
print(f"Gate rango: [{gw_final.min():.4f}, {gw_final.max():.4f}]")
print(f"\nListo. v4e completado.")
