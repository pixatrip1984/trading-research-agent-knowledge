"""
Iteración 4d: IL Bayesiano con Expert Augmentation

Hipótesis: el experto tiene entradas únicas (exactamente en máximos/mínimos),
lo que produce pocas muestras de aprendizaje repetibles. Dos cambios:

  1. Expert Augmentation: se generan K=5 versiones del dataset del experto con
     puntos de entrada ligeramente variados pero rentables. El modelo aprende de
     múltiples "expertos virtuales" con estilos distintos pero igualmente exitosos.

  2. BayesianFeatureGate: capa multiplicativa aprendible antes del backbone.
     Inicializada en 0.5 (prior uniforme). Durante el IL cada peso sigma(alpha_i)
     converge al P(H_i | E_i) efectivo — la relevancia bayesiana de cada feature
     para discriminar BUY/SELL/HOLD.

Baseline a superar:
  v3p+v3m ensemble: WR=77.1%, PnL=+$14.96, 35 trades, thr=0.740

Sin RL (lección de v4b/v4c: RL degrada IL en esta familia).
"""

import sys
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Importar augmenter ──────────────────────────────────────────────────────
_REPO = Path(__file__).resolve().parents[4]  # quantum/
sys.path.insert(0, str(_REPO))
from shared.utils.expert_augmenter import augment_expert, compute_expert_labels


# ============================================================
# CONFIG
# ============================================================

CSV_PATH  = Path("/home/dell/space/quantum/assets/SOLUSDT/data/SOLUSDT_5min_full.csv")
OUT_DIR   = Path("/home/dell/space/imitation_results/v4d_bay")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Experto
N_FORWARD   = 24
X_THRESHOLD = 0.0090
DATA_START  = "2022-01-01"
TRAIN_END   = "2025-04-30"
VAL_END     = "2025-10-31"

# Capital
FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
MIN_TRADES_PF   = 20

# Augmentation
AUG_RADIUS     = 4     # ±4 barras = ±20min
AUG_MIN_PNL    = 0.20  # PnL mínimo en USD para aceptar variante
AUG_N_VERSIONS = 5     # versiones del experto (incluye la original)
AUG_SEED       = 42

# Arquitectura (igual que v3p)
HIDDEN_1 = 256
HIDDEN_2 = 128
DROPOUT  = 0.25

# IL
IL_LR_MAX    = 3e-4
IL_LR_MIN    = 5e-5
IL_EPOCHS    = 70
IL_BS        = 512
LABEL_SMOOTH = 0.1

# Thresholds a evaluar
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
# 1. CARGA DE DATOS
# ============================================================

print(f"\nCargando CSV (desde {DATA_START})...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= DATA_START].reset_index(drop=True)
N  = len(df)
print(f"  {N:,} filas  |  {df['timestamp'].min()} → {df['timestamp'].max()}")


# ============================================================
# 2. EXPERT AUGMENTATION
# ============================================================

print(f"\nGenerando expertos aumentados (radius={AUG_RADIUS}, min_pnl=${AUG_MIN_PNL}, K={AUG_N_VERSIONS})...")
expert_versions = augment_expert(
    df,
    N_FORWARD    = N_FORWARD,
    X_THRESHOLD  = X_THRESHOLD,
    FEE_TAKER    = FEE_TAKER,
    POSITION_SIZE= POSITION_SIZE,
    radius       = AUG_RADIUS,
    min_pnl_usd  = AUG_MIN_PNL,
    n_versions   = AUG_N_VERSIONS,
    seed         = AUG_SEED,
)
# Añadir etiqueta original al df para referencia
df["action_expert"] = expert_versions[0]


# ============================================================
# 3. FEATURES (17 — idénticas a v3p/v3i)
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

s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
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

FEATURE_COLS = list(feat.keys())  # 17 features
assert len(FEATURE_COLS) == 17, f"Esperadas 17, got {len(FEATURE_COLS)}"

feats_df  = pd.DataFrame(feat)
df_full   = pd.concat([df[["timestamp", "close"]], feats_df], axis=1)
first_v   = feats_df.notna().all(axis=1).idxmax()
df_full   = df_full.iloc[first_v:].reset_index(drop=True)

# Alinear cada versión del experto con df_full
expert_aligned = [v[first_v:] for v in expert_versions]

print(f"  {len(df_full):,} filas válidas  |  {len(FEATURE_COLS)} features")


# ============================================================
# 4. SPLIT
# ============================================================

ts       = pd.to_datetime(df_full["timestamp"])
mask_tr  = ts <= TRAIN_END
mask_va  = (ts > TRAIN_END) & (ts <= VAL_END)
mask_te  = ts > VAL_END

train_df = df_full[mask_tr].reset_index(drop=True)
val_df   = df_full[mask_va].reset_index(drop=True)
test_df  = df_full[mask_te].reset_index(drop=True)
print(f"Split: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")


# ============================================================
# 5. PREPROCESADO (scaler fit sobre TRAIN original)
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

# Fit scaler sobre training original (versión 0)
# expert_aligned ya está cortado desde first_v → alineado con df_full (y mask_*)
train_actions_orig = expert_aligned[0][mask_tr.values]
Xtr_orig, sc, med, lo, hi = preprocess(train_df, fit=True)
ytr_orig = np.array([LABEL_MAP[a] for a in train_actions_orig]).astype(np.int64)

Xva, _, _, _, _ = preprocess(val_df,  sc, meds=med, lo_c=lo, hi_c=hi)
Xte, _, _, _, _ = preprocess(test_df, sc, meds=med, lo_c=lo, hi_c=hi)

val_actions_orig  = expert_aligned[0][mask_va.values]
test_actions_orig = expert_aligned[0][mask_te.values]
yva  = np.array([LABEL_MAP[a] for a in val_actions_orig]).astype(np.int64)
yte  = np.array([LABEL_MAP[a] for a in test_actions_orig]).astype(np.int64)

# Construir dataset augmentado: concatenar K versiones de TRAIN
all_X, all_y = [Xtr_orig], [ytr_orig]
for v_idx, actions_v in enumerate(expert_aligned[1:], start=1):
    train_actions_v = actions_v[mask_tr.values]
    ytr_v = np.array([LABEL_MAP[a] for a in train_actions_v]).astype(np.int64)
    all_X.append(Xtr_orig)
    all_y.append(ytr_v)

Xtr_aug = np.concatenate(all_X, axis=0)
ytr_aug = np.concatenate(all_y, axis=0)

counts_aug = np.bincount(ytr_aug)
counts_ori = np.bincount(ytr_orig)
print(f"\nDataset TRAIN augmentado: {len(Xtr_aug):,} muestras "
      f"(SELL={counts_aug[0]:,}  HOLD={counts_aug[1]:,}  BUY={counts_aug[2]:,})")
print(f"Dataset TRAIN original:   {len(Xtr_orig):,} muestras "
      f"(SELL={counts_ori[0]:,}  HOLD={counts_ori[1]:,}  BUY={counts_ori[2]:,})")
print(f"  Enriquecimiento efectivo: {len(Xtr_aug)/len(Xtr_orig):.1f}x")


# ============================================================
# 6. MODELO CON BAYESIAN FEATURE GATE
# ============================================================

class BayesianFeatureGate(nn.Module):
    """
    Capa de ponderación bayesiana por feature.

    Aprende log_alpha_i para cada feature i. Durante el IL los pesos
    convergen desde un prior uniforme (sigma(0)=0.5) hacia P(H_i|E_i),
    la relevancia bayesiana de cada feature para la tarea de clasificación.

    Al finalizar el entrenamiento, get_weights() devuelve el vector de
    relevancias aprendidas: el "posterior" bayesiano por feature.
    """
    def __init__(self, n_features: int):
        super().__init__()
        # Inicializar en 0 → sigmoid(0) = 0.5 (prior uniforme)
        self.log_alpha = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.sigmoid(self.log_alpha)
        return x * weights

    def get_weights(self) -> np.ndarray:
        return torch.sigmoid(self.log_alpha).detach().cpu().numpy()


class PolicyMLP_Bay(nn.Module):
    """MLP 2L con BayesianFeatureGate: gate → backbone 256→128 → policy_head."""
    def __init__(self, input_dim: int, h1: int, h2: int, dropout: float):
        super().__init__()
        self.gate = BayesianFeatureGate(input_dim)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),         nn.ReLU(), nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self.backbone(self.gate(x)))


model   = PolicyMLP_Bay(17, HIDDEN_1, HIDDEN_2, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo v4d: BayesGate(17) → {HIDDEN_1} → {HIDDEN_2} → 3  ({n_params:,} params)")
print(f"  Gate: {sum(p.numel() for p in model.gate.parameters())} params (prior uniforme)")


# ============================================================
# 7. FASE IL
# ============================================================

def smooth_ce_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float) -> torch.Tensor:
    log_prob = F.log_softmax(logits, dim=1)
    nll      = F.nll_loss(log_prob, targets)
    smooth   = -log_prob.mean()
    return (1 - eps) * nll + eps * smooth


ds_tr = TensorDataset(torch.from_numpy(Xtr_aug), torch.from_numpy(ytr_aug))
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
print(f"FASE IL: {IL_EPOCHS} épocas, label_smooth={LABEL_SMOOTH}, aug={AUG_N_VERSIONS}v")
print(f"  Train: {len(Xtr_aug):,} muestras  |  Val: {len(Xva):,}")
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

    gate_w = model.gate.get_weights()
    il_hist["loss"].append(tl / ns)
    il_hist["val_f1"].append(vf1)
    il_hist["gate_mean"].append(float(gate_w.mean()))
    il_hist["gate_std"].append(float(gate_w.std()))

    if vf1 > best_il_f1:
        best_il_f1    = vf1
        best_il_state = copy.deepcopy(model.state_dict())

    if ep % 10 == 0:
        print(f"  ep{ep:3d}  loss={tl/ns:.4f}  val_f1={vf1:.4f}  "
              f"gate_mean={gate_w.mean():.3f}±{gate_w.std():.3f}")

model.load_state_dict(best_il_state)
print(f"\nMejor IL val_f1={best_il_f1:.4f}")
print(classification_report(true, preds, target_names=["SELL", "HOLD", "BUY"], zero_division=0))


# ============================================================
# 8. BACKTEST
# ============================================================

def get_probs(m: nn.Module, X: np.ndarray, bs: int = 1024) -> np.ndarray:
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(
                torch.softmax(m(torch.tensor(X[i:i+bs], device=DEVICE)), dim=1).cpu()
            )
    return torch.cat(out).numpy()


def simulate_pnl(acts: np.ndarray, prices: np.ndarray) -> dict:
    eq  = INITIAL_CAPITAL
    pos = 0
    ep_p = 0.0
    nt = nw = 0
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    wins, losses = [], []

    for t, (a, price) in enumerate(zip(acts, prices)):
        des = 1 if a == "BUY" else (-1 if a == "SELL" else 0)
        if des != pos:
            if pos != 0:
                net = pos * (price - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                nt += 1
                if net > 0:
                    wins.append(net)
                    nw += 1
                else:
                    losses.append(-net)
            if des != 0:
                ep_p = price
            pos = des
        curve[t] = eq

    if pos != 0:
        net = pos * (prices[-1] - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net
        nt += 1
        if net > 0:
            wins.append(net)
            nw += 1
        else:
            losses.append(-net)
        curve[-1] = eq

    peak   = np.maximum.accumulate(curve)
    aw     = float(np.mean(wins))   if wins   else 0.0
    al     = float(np.mean(losses)) if losses else 0.0
    pf     = aw * len(wins) / (al * len(losses)) if (losses and al > 0) else 0.0
    return {
        "pnl": eq - INITIAL_CAPITAL,
        "n_trades": nt,
        "win_rate": nw / nt * 100 if nt > 0 else 0.0,
        "max_dd": ((curve - peak) / (peak + 1e-9)).min() * 100,
        "curve": curve,
        "avg_win": aw,
        "avg_loss": -al,
        "profit_factor": pf,
    }


def sweep_thresholds(probs: np.ndarray, prices: np.ndarray) -> dict:
    results = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        acts = np.array([INV_MAP[p] for p in preds])
        results[thr] = simulate_pnl(acts, prices)
    return results


def best_threshold(results: dict, criterion: str = "pf") -> tuple:
    best_thr, best_val = None, -np.inf
    for thr, r in results.items():
        if thr == 0.0:
            continue
        if criterion == "pnl":
            v = r["pnl"]
        elif criterion == "pf":
            v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr":
            v = r["win_rate"] if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        else:
            v = -1e9
        if v > best_val:
            best_val, best_thr = v, thr
    return best_thr, best_val


probs_va = get_probs(model, Xva)
probs_te = get_probs(model, Xte)

prices_va = val_df["close"].values.astype(np.float64)
prices_te = test_df["close"].values.astype(np.float64)

res_va = sweep_thresholds(probs_va, prices_va)
res_te = sweep_thresholds(probs_te, prices_te)

best_thr, _ = best_threshold(res_va, "pf")

va = res_va[best_thr]
te = res_te[best_thr]

print(f"\n{'='*60}")
print(f"RESULTADOS v4d (thr={best_thr} por PF en VAL)")
print(f"{'='*60}")
print(f"  VAL : n={va['n_trades']:3d}  WR={va['win_rate']:.1f}%  "
      f"PnL=${va['pnl']:+.2f}  PF={va['profit_factor']:.2f}  DD={va['max_dd']:.1f}%")
print(f"  TEST: n={te['n_trades']:3d}  WR={te['win_rate']:.1f}%  "
      f"PnL=${te['pnl']:+.2f}  PF={te['profit_factor']:.2f}  DD={te['max_dd']:.1f}%")
print(f"\n  BASELINE v3p+v3m: WR=77.1%  PnL=+$14.96  n=35  thr=0.740")

# Buscar también por mejor WR en TEST (sin filtrar por VAL para debug)
best_thr_wr, _ = best_threshold(res_te, "wr")
te_wr = res_te[best_thr_wr]
print(f"\n  Mejor WR en TEST (thr={best_thr_wr}): "
      f"n={te_wr['n_trades']}  WR={te_wr['win_rate']:.1f}%  PnL=${te_wr['pnl']:+.2f}")

# Tabla de thresholds en TEST
print(f"\n{'thr':>8}  {'n':>5}  {'WR%':>7}  {'PnL':>8}  {'PF':>6}")
print("-" * 42)
for thr in [0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.85]:
    if thr in res_te:
        r = res_te[thr]
        print(f"  {thr:.3f}  {r['n_trades']:>5}  {r['win_rate']:>6.1f}%  "
              f"${r['pnl']:>7.2f}  {r['profit_factor']:>6.2f}")


# ============================================================
# 9. GUARDAR MODELO
# ============================================================

gate_weights_final = model.gate.get_weights()

ck = {
    "state_dict":    best_il_state,
    "config": {
        "h1": HIDDEN_1, "h2": HIDDEN_2, "dropout": DROPOUT,
        "input_dim": 17, "arch": "PolicyMLP_Bay",
        "aug_radius": AUG_RADIUS, "aug_n_versions": AUG_N_VERSIONS,
        "aug_min_pnl": AUG_MIN_PNL,
    },
    "feature_cols":  FEATURE_COLS,
    "scaler_mean":   sc.mean_.tolist(),
    "scaler_scale":  sc.scale_.tolist(),
    "clip_lo":       lo.tolist(),
    "clip_hi":       hi.tolist(),
    "medians":       med.tolist(),
    "gate_weights":  gate_weights_final.tolist(),
    "best_thr_pf":   best_thr,
    "metrics_val":   {k: v for k, v in va.items() if k != "curve"},
    "metrics_test":  {k: v for k, v in te.items() if k != "curve"},
    "il_hist":       il_hist,
}
torch.save(ck, OUT_DIR / "model_final.pt")
print(f"\nModelo guardado: {OUT_DIR}/model_final.pt")


# ============================================================
# 10. PLOTS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"v4d BayesIL+Augmentation  |  TEST: WR={te['win_rate']:.1f}%  PnL=${te['pnl']:+.2f}  n={te['n_trades']}", fontsize=12)

# — Pesos bayesianos aprendidos —
ax = axes[0, 0]
idx_sorted = np.argsort(gate_weights_final)[::-1]
colors = ["steelblue" if gate_weights_final[i] >= 0.5 else "salmon" for i in idx_sorted]
ax.barh(
    [FEATURE_COLS[i] for i in idx_sorted],
    [gate_weights_final[i] for i in idx_sorted],
    color=colors,
)
ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="prior (0.5)")
ax.set_xlabel("Peso bayesiano σ(αᵢ)")
ax.set_title("Relevancia bayesiana por feature\n(>0.5 = más informativa que prior)")
ax.legend(fontsize=8)

# — Curva equity TEST —
ax = axes[0, 1]
ax.plot(te["curve"], color="steelblue", linewidth=1.2)
ax.axhline(INITIAL_CAPITAL, color="black", linestyle="--", alpha=0.4)
ax.set_title(f"Equity curve TEST  (thr={best_thr})")
ax.set_ylabel("USD")

# — Historia IL —
ax = axes[1, 0]
ax2 = ax.twinx()
ax.plot(il_hist["loss"],    color="tomato",     linewidth=1, label="loss")
ax2.plot(il_hist["val_f1"], color="steelblue",  linewidth=1, label="val_f1")
ax.set_xlabel("Época")
ax.set_ylabel("Loss", color="tomato")
ax2.set_ylabel("Val F1", color="steelblue")
ax.set_title("Historia IL")
lines1, l1 = ax.get_legend_handles_labels()
lines2, l2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, l1 + l2, fontsize=8)

# — Evolución de la gate durante IL —
ax = axes[1, 1]
ax.plot(il_hist["gate_mean"], color="purple",  linewidth=1.2, label="mean")
ax.fill_between(
    range(len(il_hist["gate_mean"])),
    np.array(il_hist["gate_mean"]) - np.array(il_hist["gate_std"]),
    np.array(il_hist["gate_mean"]) + np.array(il_hist["gate_std"]),
    alpha=0.2, color="purple",
)
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.6, label="prior")
ax.set_xlabel("Época")
ax.set_ylabel("σ(αᵢ) promedio")
ax.set_title("Convergencia del prior bayesiano durante IL")
ax.legend(fontsize=8)

plt.tight_layout()
plot_path = OUT_DIR / "training_summary.png"
plt.savefig(plot_path, dpi=110)
print(f"Plot guardado: {plot_path}")

print(f"\n{'='*60}")
print(f"Pesos bayesianos finales (top features):")
for i in idx_sorted[:8]:
    print(f"  {FEATURE_COLS[i]:<20} w={gate_weights_final[i]:.4f}")
print(f"\nListo. v4d completado.")
