"""
BTCUSDT 1h — Entrenamiento en 3 fases con Domain Adaptation.

Marco teórico:
  Las distribuciones de features cambian entre regímenes de mercado (Bull/Bear/Rebote).
  Un modelo entrenado solo en datos históricos aprende cross-sections sigma del pasado.
  La Fase 3 adapta las fronteras de decisión a la distribución del mercado actual.

FASE 1 — Pre-entrenamiento IL:
  Aprende P_global(BUY|X) con datos 2021-2025.
  BayesianFeatureGate converge a las features con mayor poder predictivo.

FASE 2 — RL de selección:
  Backbone + gate frozen. Solo policy_head se actualiza.
  Reward = PnL real. Aprende CUÁNDO operar (selectividad).

FASE 3 — Fine-tuning de dominio:
  Backbone + gate frozen. Solo policy_head se re-entrena sobre datos recientes.
  LR = 1/10 del LR de IL. Adapta las fronteras a P_2026(X) sin olvidar el conocimiento general.

Parámetros clave:
  X_THRESHOLD = 3%    (señal real, no ruido)
  N_FORWARD   = 24h   (lookahead de 24 barras = 24 horas)
  radius      = 1     (augmentación ±1h — validado en v4g)
"""

import copy, json, math, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Importar augmenter compartido ──────────────────────────────────────────────
REPO_DIR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_DIR))
from shared.utils.expert_augmenter import augment_expert_strict, compute_expert_labels


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  0. CONFIG                                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def env_bool(k, d): return os.getenv(k, "1" if d else "0").strip().lower() in {"1","true","yes","y"}

CSV_PATH = Path(os.getenv(
    "CSV_PATH",
    str(REPO_DIR / "assets" / "BTCUSDT" / "data" / "BTCUSDT_1h_20210101_20260425_binance.csv"),
))
RUN_NAME  = os.getenv("RUN_NAME", "btc1h_v1")
OUT_DIR   = Path(os.getenv("OUT_DIR", f"/home/dell/space/imitation_results/{RUN_NAME}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Levers
LEVER_AUG = env_bool("LEVER_AUG", True)
LEVER_BAY = env_bool("LEVER_BAY", True)
LEVER_RL  = env_bool("LEVER_RL",  True)
LEVER_FT  = env_bool("LEVER_FT",  True)   # Fase 3: fine-tuning de dominio

# Triple-barrier
N_FORWARD   = int(os.getenv("N_FORWARD",   "24"))
X_THRESHOLD = float(os.getenv("X_THRESHOLD", "0.030"))   # 3%

# Splits temporales
TRAIN_END    = os.getenv("TRAIN_END",    "2025-03-31")   # ~36k barras
VAL_END      = os.getenv("VAL_END",      "2025-09-30")   # ~4k barras
FT_END       = os.getenv("FT_END",       "2026-01-31")   # ~3k barras  ← FINETUNE
# TEST = todo lo posterior a FT_END (~Feb-Abr 2026)

RECENT_START = os.getenv("RECENT_START", "2026-03-01")   # sub-período "más reciente"

# Augmentación
AUG_RADIUS  = int(os.getenv("AUG_RADIUS",  "1"))
AUG_MIN_PNL = float(os.getenv("AUG_MIN_PNL", "0.20"))

# Arquitectura
HIDDEN_1 = int(os.getenv("HIDDEN_1", "256"))
HIDDEN_2 = int(os.getenv("HIDDEN_2", "128"))
DROPOUT  = float(os.getenv("DROPOUT", "0.25"))

# Fase 1 — IL
IL_LR_MAX    = float(os.getenv("IL_LR_MAX",    "3e-4"))
IL_LR_MIN    = float(os.getenv("IL_LR_MIN",    "5e-5"))
IL_EPOCHS    = int(os.getenv("IL_EPOCHS",    "60"))
IL_BS        = int(os.getenv("IL_BS",        "512"))
LABEL_SMOOTH = float(os.getenv("LABEL_SMOOTH", "0.10"))

# Fase 2 — RL
RL_LR_MAX      = float(os.getenv("RL_LR_MAX",      "2e-4"))
RL_LR_MIN      = float(os.getenv("RL_LR_MIN",      "1e-5"))
RL_EPOCHS      = int(os.getenv("RL_EPOCHS",      "80"))
KL_START       = float(os.getenv("KL_START",       "0.001"))
KL_END         = float(os.getenv("KL_END",         "0.01"))
WARMUP_EPOCHS  = int(os.getenv("WARMUP_EPOCHS",  "5"))
BASELINE_ALPHA = float(os.getenv("BASELINE_ALPHA", "0.05"))
ENTROPY_BETA   = float(os.getenv("ENTROPY_BETA",   "0.015"))
RL_EPISODE_LEN = int(os.getenv("RL_EPISODE_LEN", "512"))
GAMMA          = float(os.getenv("GAMMA",          "0.99"))
GRAD_CLIP      = float(os.getenv("GRAD_CLIP",      "0.5"))
REWARD_SCALE   = float(os.getenv("REWARD_SCALE",   "50.0"))
CKPT_EVERY     = int(os.getenv("CKPT_EVERY",     "10"))

# Fase 3 — Fine-tuning de dominio
FT_LR_MAX   = float(os.getenv("FT_LR_MAX",   "3e-5"))    # 1/10 del IL lr
FT_LR_MIN   = float(os.getenv("FT_LR_MIN",   "1e-6"))
FT_EPOCHS   = int(os.getenv("FT_EPOCHS",   "20"))
FT_BS       = int(os.getenv("FT_BS",       "256"))
FT_VAL_FRAC = float(os.getenv("FT_VAL_FRAC", "0.20"))    # últimos 20% del FINETUNE como val

# Trading
FEE_TAKER       = float(os.getenv("FEE_TAKER",       "0.00055"))
INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", "400.0"))
POSITION_SIZE   = float(os.getenv("POSITION_SIZE",   "120.0"))
MIN_TRADES_PF   = int(os.getenv("MIN_TRADES_PF",   "10"))

CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.45, 0.61, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.60, 0.901, 0.005).tolist()]
)

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}
SEED      = int(os.getenv("SEED", "42"))
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n{'='*62}")
print(f"  BTCUSDT 1h — 3-Phase Training")
print(f"{'='*62}")
print(f"  Run   : {RUN_NAME}")
print(f"  Device: {DEVICE}")
print(f"  Phases: IL={LEVER_AUG}/{LEVER_BAY}  RL={LEVER_RL}  FT={LEVER_FT}")
print(f"  X_THR : {X_THRESHOLD*100:.1f}%  N_FWD={N_FORWARD}h  radius={AUG_RADIUS}")
print(f"  Splits: TRAIN→{TRAIN_END}  VAL→{VAL_END}  FT→{FT_END}  TEST→present")
print(f"  Output: {OUT_DIR}\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  1. DATOS + ETIQUETAS                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("Cargando CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
# Rellenar NaN en close/high/low con forward-fill para no romper el augmenter
for col in ["open", "high", "low", "close", "volume"]:
    df[col] = df[col].ffill()
N = len(df)
print(f"  {N:,} barras  |  {df['timestamp'].min()} → {df['timestamp'].max()}")

print(f"\nEtiquetas experto  (X={X_THRESHOLD*100:.1f}%  N={N_FORWARD}h)...")
close = df["close"].to_numpy()
high  = df["high"].to_numpy()
low   = df["low"].to_numpy()
action_orig = compute_expert_labels(close, high, low, N_FORWARD, X_THRESHOLD)
n_buy_orig  = int(np.sum(action_orig == "BUY"))
n_sell_orig = int(np.sum(action_orig == "SELL"))
print(f"  Original: BUY={n_buy_orig:,}  SELL={n_sell_orig:,}  "
      f"HOLD={(N-n_buy_orig-n_sell_orig):,}  "
      f"Activos={100*(n_buy_orig+n_sell_orig)/N:.1f}%")

if LEVER_AUG:
    print(f"\nAugmentación estricta  (radius={AUG_RADIUS}  min_pnl=${AUG_MIN_PNL:.2f})...")
    action = augment_expert_strict(
        df,
        N_FORWARD=N_FORWARD, X_THRESHOLD=X_THRESHOLD,
        FEE_TAKER=FEE_TAKER, POSITION_SIZE=POSITION_SIZE,
        radius=AUG_RADIUS, min_pnl_usd=AUG_MIN_PNL,
    )
else:
    action = action_orig.copy()
    print("  Sin augmentación.")

df["action"] = action
df["action_orig"] = action_orig
print(f"  Total activos: BUY={np.sum(action=='BUY'):,}  SELL={np.sum(action=='SELL'):,}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  2. FEATURES  (16 features adaptadas a 1h)                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\nConstruyendo features (1h)...")
ts_dt = pd.to_datetime(df["timestamp"])
s_c   = pd.Series(close)
log_c = np.log(close)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
s_h   = pd.Series(high)
s_l   = pd.Series(low)
s_vol = pd.Series(df["volume"].values)

feat = {}

# ── Retornos log en múltiples ventanas ─────────────────────────────────────
for k in [1, 4, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(
        np.concatenate([[np.nan]*k, log_c[k:] - log_c[:-k]])
    )
# Retorno 7 días = 168 barras a 1h
feat["ret_168"] = pd.Series(
    np.concatenate([[np.nan]*168, log_c[168:] - log_c[:-168]])
)

# ── Volatilidad realizada ────────────────────────────────────────────────
feat["vol_12"]  = ret_1s.rolling(12,  min_periods=12).std()
feat["vol_48"]  = ret_1s.rolling(48,  min_periods=48).std()

# ── RSI 14 ───────────────────────────────────────────────────────────────
dp  = s_c.diff()
g   = dp.where(dp > 0, 0.0)
lo_ = (-dp).where(dp < 0, 0.0)
ag  = g.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
al_ = lo_.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
feat["rsi_14"] = (100 - 100 / (1 + ag / al_.replace(0, np.nan))) / 100.0

# ── Bollinger Band position ──────────────────────────────────────────────
sma20 = s_c.rolling(20, min_periods=20).mean()
std20 = s_c.rolling(20, min_periods=20).std()
feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

# ── Volume z-score ───────────────────────────────────────────────────────
v_mu  = s_vol.rolling(50, min_periods=50).mean()
v_sd  = s_vol.rolling(50, min_periods=50).std()
feat["vol_z50"] = (s_vol - v_mu) / v_sd.replace(0, np.nan)

# ── Delta ratio (buy pressure) ───────────────────────────────────────────
if "delta" in df.columns:
    s_delta = pd.Series(df["delta"].values)
else:
    # delta = taker_buy_volume - taker_sell_volume si está disponible
    if "taker_buy_volume" in df.columns and "taker_sell_volume" in df.columns:
        s_delta = pd.Series(
            df["taker_buy_volume"].values - df["taker_sell_volume"].values
        )
    else:
        s_delta = pd.Series(np.zeros(N))
feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

# ── Posición en rango 168h (7 días) ─────────────────────────────────────
rm_168  = s_h.rolling(168, min_periods=168).max()
rmi_168 = s_l.rolling(168, min_periods=168).min()
feat["price_pos_168"] = (s_c - rmi_168) / (rm_168 - rmi_168).replace(0, np.nan)

# ── Tiempo (circular) ────────────────────────────────────────────────────
hour = ts_dt.dt.hour.astype(float)
dow  = ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
feat["dow_sin"]  = pd.Series(np.sin(2 * np.pi * dow / 7))
feat["dow_cos"]  = pd.Series(np.cos(2 * np.pi * dow / 7))

FEATURE_COLS = list(feat.keys())
INPUT_DIM    = len(FEATURE_COLS)
print(f"  {INPUT_DIM} features: {FEATURE_COLS}")

feats_df = pd.DataFrame(feat)
df_full  = pd.concat(
    [df[["timestamp", "close", "action", "action_orig"]], feats_df], axis=1
)
first_valid = feats_df.notna().all(axis=1).idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  {len(df_full):,} filas válidas (descartadas {first_valid} por warmup)")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  3. SPLITS                                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

ts = pd.to_datetime(df_full["timestamp"])
train_df = df_full[ts <= TRAIN_END].reset_index(drop=True)
val_df   = df_full[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
ft_df    = df_full[(ts > VAL_END)   & (ts <= FT_END)].reset_index(drop=True)
test_df  = df_full[ts > FT_END].reset_index(drop=True)

print(f"\n  TRAIN    : {len(train_df):>6,}  ({train_df['timestamp'].min().date()} → {train_df['timestamp'].max().date()})")
print(f"  VAL      : {len(val_df):>6,}  ({val_df['timestamp'].min().date()}  → {val_df['timestamp'].max().date()})")
print(f"  FINETUNE : {len(ft_df):>6,}  ({ft_df['timestamp'].min().date()}  → {ft_df['timestamp'].max().date()})")
print(f"  TEST     : {len(test_df):>6,}  ({test_df['timestamp'].min().date()}  → {test_df['timestamp'].max().date()})")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  4. PREPROCESAMIENTO  (scaler fit solo en TRAIN)                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def preprocess(dfs, scaler=None, meds=None, clip_lo=None, clip_hi=None, fit=False):
    X = dfs[FEATURE_COLS].values.astype(np.float64)
    X[np.isinf(X)] = np.nan
    if meds is None:
        meds = np.nanmedian(X, axis=0)
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(meds, np.where(nan_mask)[1])
    if clip_lo is None:
        clip_lo = np.percentile(X, 0.5, axis=0)
    if clip_hi is None:
        clip_hi = np.percentile(X, 99.5, axis=0)
    np.clip(X, clip_lo, clip_hi, out=X)
    if scaler is None:
        scaler = StandardScaler()
    X = (scaler.fit_transform(X) if fit else scaler.transform(X)).astype(np.float32)
    y = dfs["action"].map(LABEL_MAP).values.astype(np.int64)
    return X, y, scaler, meds, clip_lo, clip_hi

Xtr, ytr, sc, med, clo, chi = preprocess(train_df, fit=True)
Xva, yva, *_ = preprocess(val_df,  sc, med, clo, chi)
Xft, yft, *_ = preprocess(ft_df,   sc, med, clo, chi)
Xte, yte, *_ = preprocess(test_df, sc, med, clo, chi)

cnt = np.bincount(ytr, minlength=3)
print(f"\n  TRAIN labels: SELL={cnt[0]:,}  HOLD={cnt[1]:,}  BUY={cnt[2]:,}  "
      f"Activos={100*(cnt[0]+cnt[2])/cnt.sum():.1f}%")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  5. MODELOS                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class BayesianFeatureGate(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(n))
    def forward(self, x):
        return x * torch.sigmoid(self.log_alpha)
    def weights(self):
        return torch.sigmoid(self.log_alpha).detach().cpu().numpy()


class PolicyMLP(nn.Module):
    """MLP 2 capas con gate bayesiano opcional."""
    def __init__(self, inp, h1, h2, dropout, use_gate=True):
        super().__init__()
        self.use_gate = use_gate
        if use_gate:
            self.gate = BayesianFeatureGate(inp)
        self.backbone = nn.Sequential(
            nn.Linear(inp, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        if self.use_gate:
            x = self.gate(x)
        return self.policy_head(self.backbone(x))


def build_model():
    return PolicyMLP(INPUT_DIM, HIDDEN_1, HIDDEN_2, DROPOUT, use_gate=LEVER_BAY).to(DEVICE)


def get_probs(m, X, bs=1024):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(F.softmax(m(torch.tensor(X[i:i+bs], device=DEVICE)), dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 3), np.float32)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  6. FASE 1 — IL                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

model = build_model()
n_params = sum(p.numel() for p in model.parameters())
print(f"\n{'='*62}")
print(f"  FASE 1 — IL   ({n_params:,} params  {IL_EPOCHS} épocas)")
print(f"{'='*62}")

dl_tr = DataLoader(
    TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
    batch_size=IL_BS, shuffle=True,
)
dl_va = DataLoader(
    TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
    batch_size=IL_BS, shuffle=False,
)

il_optim = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
il_sched = torch.optim.lr_scheduler.CosineAnnealingLR(il_optim, IL_EPOCHS, eta_min=IL_LR_MIN)

def smooth_ce(logits, tgt, eps):
    lp = F.log_softmax(logits, dim=1)
    return (1 - eps) * F.nll_loss(lp, tgt) + eps * (-lp.mean())

best_il_f1    = 0.0
best_il_state = None
il_hist = {"loss": [], "val_f1": [], "gate_mean": [], "gate_spread": []}

for ep in range(1, IL_EPOCHS + 1):
    model.train(); tl = 0.0; ns = 0
    for xb, yb in dl_tr:
        loss = smooth_ce(model(xb.to(DEVICE)), yb.to(DEVICE), LABEL_SMOOTH)
        il_optim.zero_grad(); loss.backward(); il_optim.step()
        tl += loss.item() * len(xb); ns += len(xb)
    il_sched.step()

    model.eval(); ap, ay = [], []
    with torch.no_grad():
        for xb, yb in dl_va:
            ap.append(model(xb.to(DEVICE)).argmax(1).cpu()); ay.append(yb)
    vf1 = f1_score(torch.cat(ay).numpy(), torch.cat(ap).numpy(),
                   average="macro", zero_division=0)

    gw = model.gate.weights() if LEVER_BAY else np.array([0.5])
    il_hist["loss"].append(float(tl / ns))
    il_hist["val_f1"].append(float(vf1))
    il_hist["gate_mean"].append(float(gw.mean()))
    il_hist["gate_spread"].append(float(gw.max() - gw.min()))

    if vf1 > best_il_f1:
        best_il_f1    = float(vf1)
        best_il_state = copy.deepcopy(model.state_dict())

    if ep % 10 == 0 or ep == 1 or ep == IL_EPOCHS:
        gate_str = f"  gate=[{gw.min():.3f},{gw.max():.3f}]" if LEVER_BAY else ""
        print(f"  IL ep{ep:3d}  loss={tl/ns:.4f}  val_f1={vf1:.4f}{gate_str}")

model.load_state_dict(best_il_state)
torch.save(best_il_state, OUT_DIR / "model_il.pt")
print(f"\n  Mejor IL val_f1={best_il_f1:.4f}")

# Modelo de referencia IL (frozen) para KL en fase RL
model_ref = build_model()
model_ref.load_state_dict(best_il_state)
model_ref.eval()
for p in model_ref.parameters():
    p.requires_grad = False


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  7. BACKTEST UTILS                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def simulate_pnl(acts, prices):
    if len(prices) == 0:
        return {"pnl": 0.0, "n_trades": 0, "win_rate": 0.0, "max_dd": 0.0,
                "curve": np.array([]), "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0}
    eq = INITIAL_CAPITAL; pos = ep_p = 0.0; nt = nw = 0
    curve = np.full(len(prices), INITIAL_CAPITAL, dtype=np.float64)
    wins, losses = [], []
    for t, (a, price) in enumerate(zip(acts, prices)):
        des = 1 if a == "BUY" else (-1 if a == "SELL" else 0)
        if des != pos:
            if pos != 0:
                net = pos * (price - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net; nt += 1
                (wins if net > 0 else losses).append(abs(net))
                if net > 0: nw += 1
            if des != 0: ep_p = price
            pos = des
        curve[t] = eq
    if pos != 0:
        net = pos * (prices[-1] - ep_p) / ep_p * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net; nt += 1
        (wins if net > 0 else losses).append(abs(net))
        if net > 0: nw += 1; curve[-1] = eq
    peak = np.maximum.accumulate(curve)
    aw = np.mean(wins)   if wins   else 0.0
    al = np.mean(losses) if losses else 0.0
    pf = aw * len(wins) / (al * len(losses)) if losses and al > 0 else 0.0
    return {"pnl": eq - INITIAL_CAPITAL, "n_trades": nt,
            "win_rate": nw / nt * 100 if nt > 0 else 0.0,
            "max_dd": ((curve - peak) / (peak + 1e-9)).min() * 100,
            "curve": curve, "avg_win": aw, "avg_loss": -al, "profit_factor": pf}


def sweep_thresholds(probs, prices):
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1).copy()
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        res[thr] = simulate_pnl([INV_MAP[p] for p in preds], prices)
    return res


def select_threshold(results, criterion="pf"):
    best_thr = None; best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0: continue
        if criterion == "pnl":
            v = r["pnl"]
        elif criterion == "pf":
            v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr":
            v = r["win_rate"] if r["n_trades"] >= 8 and r["pnl"] > 0 else -1e9
        else:
            v = (r["pnl"] * (r["win_rate"] / 100) * (r["n_trades"] ** 0.3)
                 - max(0, -r["max_dd"] - 5) * 0.5 if r["n_trades"] >= 8 else -1e9)
        if v > best_val: best_val = v; best_thr = thr
    return best_thr, best_val


def no_curve(r):
    return {k: (int(v) if isinstance(v, (np.integer, int)) else float(v))
            for k, v in r.items() if k != "curve"}


def eval_recent(probs, dframe, thr):
    mask   = pd.to_datetime(dframe["timestamp"]) >= RECENT_START
    prices = dframe.loc[mask, "close"].values.astype(np.float64)
    pr     = probs[mask.values]
    preds  = pr.argmax(1).copy() if len(pr) else np.array([], dtype=np.int64)
    if thr > 0 and len(pr):
        preds = np.where(pr.max(1) < thr, LABEL_MAP["HOLD"], preds)
    return simulate_pnl([INV_MAP[p] for p in preds], prices)


prices_tr = train_df["close"].values.astype(np.float64)
prices_va = val_df["close"].values.astype(np.float64)
prices_ft = ft_df["close"].values.astype(np.float64)
prices_te = test_df["close"].values.astype(np.float64)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  8. FASE 2 — RL                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

X_train_t  = torch.tensor(Xtr, dtype=torch.float32)
n_train    = len(X_train_t)
fwd_ret_tr = np.zeros(n_train, dtype=np.float32)
for t in range(n_train - N_FORWARD):
    fwd_ret_tr[t] = (prices_tr[t + N_FORWARD] - prices_tr[t]) / (prices_tr[t] + 1e-9)
ep_starts = list(range(0, n_train - RL_EPISODE_LEN - N_FORWARD, RL_EPISODE_LEN))

rl_hist = {"return": [], "entropy": [], "hold_pct": [], "kl": [], "val_ckpts": []}
best_rl_state = copy.deepcopy(best_il_state)
best_rl_epoch = 0
best_val_pf   = -1e9

if LEVER_RL:
    for p in model.backbone.parameters(): p.requires_grad = False
    if hasattr(model, "gate"):
        for p in model.gate.parameters(): p.requires_grad = False
    rl_params    = [p for p in model.parameters() if p.requires_grad]
    n_rl_trainable = sum(p.numel() for p in rl_params)

    print(f"\n{'='*62}")
    print(f"  FASE 2 — RL   ({n_rl_trainable} params — solo policy_head  {RL_EPOCHS} épocas)")
    print(f"{'='*62}")

    rl_optim = torch.optim.Adam(rl_params, lr=RL_LR_MAX)

    def get_lr_rl(ep):
        if ep <= WARMUP_EPOCHS:
            return 1e-5 + (RL_LR_MAX - 1e-5) * ep / WARMUP_EPOCHS
        t = (ep - WARMUP_EPOCHS) / max(1, RL_EPOCHS - WARMUP_EPOCHS)
        return RL_LR_MIN + 0.5 * (RL_LR_MAX - RL_LR_MIN) * (1 + math.cos(math.pi * t))

    def get_kl(ep):
        return KL_START + (KL_END - KL_START) * min(1.0, (ep - 1) / max(1, RL_EPOCHS * 0.6))

    baseline = 0.0

    for ep in range(1, RL_EPOCHS + 1):
        lr_ep = get_lr_rl(ep); kl_ep = get_kl(ep)
        for pg in rl_optim.param_groups: pg["lr"] = lr_ep

        model.train(); ep_ret, ep_ent, ep_h, ep_kl = [], [], [], []
        starts = ep_starts.copy(); np.random.shuffle(starts)

        for ep_s in starts:
            xb       = X_train_t[ep_s:ep_s + RL_EPISODE_LEN].to(DEVICE)
            fwd_rets = fwd_ret_tr[ep_s:ep_s + RL_EPISODE_LEN]
            logits   = model(xb)
            dist     = torch.distributions.Categorical(logits=logits)
            acts_t   = dist.sample()
            log_probs = dist.log_prob(acts_t)
            entropy   = dist.entropy()
            with torch.no_grad():
                il_probs = F.softmax(model_ref(xb), dim=1)
            kl = F.kl_div(F.log_softmax(logits, dim=1), il_probs, reduction="batchmean")

            acts_np = acts_t.detach().cpu().numpy()
            rewards = np.zeros(RL_EPISODE_LEN, dtype=np.float32); position = 0
            for t in range(RL_EPISODE_LEN):
                a = acts_np[t]; des = 1 if a == 2 else (-1 if a == 0 else 0)
                if des != position: position = des
                rewards[t] = position * fwd_rets[t] * REWARD_SCALE
            ep_h.append((acts_np == LABEL_MAP["HOLD"]).sum() / RL_EPISODE_LEN)

            G = np.zeros(RL_EPISODE_LEN, dtype=np.float32); run = 0.0
            for t in reversed(range(RL_EPISODE_LEN)):
                run = rewards[t] + GAMMA * run; G[t] = run
            baseline = (1 - BASELINE_ALPHA) * baseline + BASELINE_ALPHA * float(G.mean())
            G_t = torch.tensor(G, dtype=torch.float32, device=DEVICE)
            adv = G_t - baseline; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            loss = -(log_probs * adv).mean() - ENTROPY_BETA * entropy.mean() + kl_ep * kl
            rl_optim.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(rl_params, GRAD_CLIP); rl_optim.step()
            ep_ret.append(float(G.mean())); ep_ent.append(float(entropy.mean().item()))
            ep_kl.append(float(kl.item()))

        mr = np.mean(ep_ret); me = np.mean(ep_ent)
        mh = np.mean(ep_h);  mk = np.mean(ep_kl)
        rl_hist["return"].append(mr); rl_hist["entropy"].append(me)
        rl_hist["hold_pct"].append(mh); rl_hist["kl"].append(mk)

        if ep % CKPT_EVERY == 0 or ep == RL_EPOCHS:
            pv_rl = get_probs(model, Xva)
            rv_rl = sweep_thresholds(pv_rl, prices_va)
            vthr, vpf = select_threshold(rv_rl, "pf")
            vr = rv_rl.get(vthr, {})
            vpnl = float(vr.get("pnl", 0.0))
            rl_hist["val_ckpts"].append((int(ep), float(vpf), float(vthr), vpnl))
            if vpf > best_val_pf:
                best_val_pf  = float(vpf)
                best_rl_state = copy.deepcopy(model.state_dict())
                best_rl_epoch = int(ep)
                torch.save(best_rl_state, OUT_DIR / "model_rl_best.pt")
            print(f"  RL ep{ep:3d}  ret={mr:+.4f}  hold%={mh*100:.1f}%  KL={mk:.5f}"
                  f"  || VAL: thr={vthr} PF={vpf:.2f} PnL=${vpnl:+.2f} WR={vr.get('win_rate',0):.0f}%")
        else:
            print(f"  RL ep{ep:3d}  ret={mr:+.4f}  ent={me:.3f}  hold%={mh*100:.1f}%  KL={mk:.5f}")

    torch.save(model.state_dict(), OUT_DIR / "model_rl_last.pt")
    print(f"\n  Mejor RL checkpoint: ep{best_rl_epoch}  PF={best_val_pf:.4f}")
else:
    print("\n  FASE 2 omitida (LEVER_RL=0).")
    torch.save(best_il_state, OUT_DIR / "model_rl_best.pt")
    torch.save(best_il_state, OUT_DIR / "model_rl_last.pt")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  9. FASE 3 — FINE-TUNING DE DOMINIO                                        ║
# ║  Solo policy_head re-entrenado sobre datos recientes (FINETUNE).           ║
# ║  Backbone + gate frozen — preserva el conocimiento general.                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

ft_hist = {"loss": [], "val_f1": []}
best_ft_state  = copy.deepcopy(best_rl_state)
best_ft_f1     = 0.0

if LEVER_FT and len(Xft) > 50:
    # Dividir FINETUNE cronológicamente: 80% train, 20% val
    n_ft      = len(Xft)
    n_ft_val  = max(1, int(n_ft * FT_VAL_FRAC))
    n_ft_tr   = n_ft - n_ft_val

    Xft_tr, yft_tr = Xft[:n_ft_tr], yft[:n_ft_tr]
    Xft_va, yft_va = Xft[n_ft_tr:], yft[n_ft_tr:]

    cnt_ft = np.bincount(yft_tr, minlength=3)
    print(f"\n{'='*62}")
    print(f"  FASE 3 — FINE-TUNE  ({n_ft_tr} barras  val={n_ft_val}  {FT_EPOCHS} épocas)")
    print(f"  Labels FT_TRAIN: SELL={cnt_ft[0]}  HOLD={cnt_ft[1]}  BUY={cnt_ft[2]}")
    print(f"  LR = {FT_LR_MAX}  (1/10 del IL)")
    print(f"{'='*62}")

    # Cargar mejor RL y congelar todo excepto policy_head
    model.load_state_dict(best_rl_state)
    for p in model.parameters(): p.requires_grad = False
    for p in model.policy_head.parameters(): p.requires_grad = True
    n_ft_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params entrenables: {n_ft_params}  (solo policy_head)")

    dl_ft_tr = DataLoader(
        TensorDataset(torch.from_numpy(Xft_tr), torch.from_numpy(yft_tr)),
        batch_size=FT_BS, shuffle=True,
    )
    dl_ft_va = DataLoader(
        TensorDataset(torch.from_numpy(Xft_va), torch.from_numpy(yft_va)),
        batch_size=FT_BS, shuffle=False,
    )

    ft_optim = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=FT_LR_MAX, weight_decay=1e-4,
    )
    ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        ft_optim, FT_EPOCHS, eta_min=FT_LR_MIN
    )

    for ep in range(1, FT_EPOCHS + 1):
        model.train(); tl = 0.0; ns = 0
        for xb, yb in dl_ft_tr:
            loss = smooth_ce(model(xb.to(DEVICE)), yb.to(DEVICE), LABEL_SMOOTH)
            ft_optim.zero_grad(); loss.backward(); ft_optim.step()
            tl += loss.item() * len(xb); ns += len(xb)
        ft_sched.step()

        model.eval(); ap, ay = [], []
        with torch.no_grad():
            for xb, yb in dl_ft_va:
                ap.append(model(xb.to(DEVICE)).argmax(1).cpu()); ay.append(yb)
        vf1 = f1_score(torch.cat(ay).numpy(), torch.cat(ap).numpy(),
                       average="macro", zero_division=0)
        ft_hist["loss"].append(float(tl / ns))
        ft_hist["val_f1"].append(float(vf1))

        if vf1 > best_ft_f1:
            best_ft_f1    = float(vf1)
            best_ft_state = copy.deepcopy(model.state_dict())

        if ep % 5 == 0 or ep == 1 or ep == FT_EPOCHS:
            print(f"  FT ep{ep:3d}  loss={tl/ns:.4f}  ft_val_f1={vf1:.4f}")

    torch.save(best_ft_state, OUT_DIR / "model_ft.pt")
    print(f"\n  Mejor FT ft_val_f1={best_ft_f1:.4f}")
else:
    if not LEVER_FT:
        print("\n  FASE 3 omitida (LEVER_FT=0).")
    else:
        print(f"\n  FASE 3 omitida (FINETUNE dataset muy pequeño: {len(Xft)} barras).")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  10. EVALUACIÓN FINAL                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print(f"\n{'='*62}\n  EVALUACIÓN FINAL\n{'='*62}")

def load_m(src):
    m = build_model()
    sd = src if isinstance(src, dict) else torch.load(src, map_location=DEVICE, weights_only=False)
    m.load_state_dict(sd); return m

checkpoints = [
    ("IL",           OUT_DIR / "model_il.pt"),
    (f"RL(ep{best_rl_epoch})", OUT_DIR / "model_rl_best.pt"),
]
if LEVER_FT and len(Xft) > 50:
    checkpoints.append(("FT",  OUT_DIR / "model_ft.pt"))

# Experto como upper bound
exp_test = simulate_pnl(test_df["action"].values, prices_te)
exp_orig  = simulate_pnl(test_df["action_orig"].values, prices_te)
print(f"\n  [EXPERTO aug]  TEST n={exp_test['n_trades']:,}  WR={exp_test['win_rate']:.1f}%  PnL=${exp_test['pnl']:+,.2f}")
print(f"  [EXPERTO orig] TEST n={exp_orig['n_trades']:,}  WR={exp_orig['win_rate']:.1f}%  PnL=${exp_orig['pnl']:+,.2f}")

all_results = {}
print(f"\n  {'Modelo':<22} {'Crit':>4} {'VAL thr':>8} {'VAL PnL':>10} "
      f"{'TEST PnL':>10} {'N':>5} {'WR':>7} {'PF':>6} {'RECENT_n':>9}")
print("  " + "-"*88)

for name, ckpt in checkpoints:
    m = load_m(ckpt)
    pv = get_probs(m, Xva); pt = get_probs(m, Xte)
    rv = sweep_thresholds(pv, prices_va)
    rt = sweep_thresholds(pt, prices_te)
    all_results[name] = {"pv": pv, "pt": pt, "rv": rv, "rt": rt}
    for crit in ["pf", "wr"]:
        vthr, _ = select_threshold(rv, crit)
        if vthr is None: continue
        vr = rv[vthr]; tr = rt[vthr]
        rec = eval_recent(pt, test_df, vthr)
        print(f"  {name:<22} {crit:>4} {vthr:>8.3f} ${vr['pnl']:>+8,.2f} "
              f"${tr['pnl']:>+8,.2f} {tr['n_trades']:>5,} {tr['win_rate']:>6.1f}% "
              f"{tr['profit_factor']:>5.2f}   RECENT={rec['n_trades']}(WR={rec['win_rate']:.0f}%)")

# Comparación directa IL vs FT en TEST
print(f"\n  {'─'*50}")
print("  Impacto de la Fase 3 (fine-tuning de dominio):")
for phase in ["IL", "FT"]:
    if phase not in all_results: continue
    rv = all_results[phase]["rv"]; rt = all_results[phase]["rt"]
    pt = all_results[phase]["pt"]
    vthr, _ = select_threshold(rv, "pf")
    if vthr is None: continue
    vr = rv[vthr]; tr = rt[vthr]
    rec = eval_recent(pt, test_df, vthr)
    print(f"    {phase} (thr={vthr:.3f}): TEST WR={tr['win_rate']:.1f}%  PnL=${tr['pnl']:+.2f}  "
          f"RECENT n={rec['n_trades']}  WR={rec['win_rate']:.0f}%")

# Mejor modelo final (FT si disponible, sino RL)
final_name  = "FT" if ("FT" in all_results) else f"RL(ep{best_rl_epoch})"
final_rv    = all_results[final_name]["rv"]
final_rt    = all_results[final_name]["rt"]
final_pt    = all_results[final_name]["pt"]
best_thr, _ = select_threshold(final_rv, "pf")
if best_thr is None: best_thr = 0.65
final_vr    = final_rv[best_thr]
final_tr    = final_rt[best_thr]
final_rec   = eval_recent(final_pt, test_df, best_thr)

print(f"\n  {'='*62}")
print(f"  RESULTADO FINAL: {final_name}  thr={best_thr:.3f}")
print(f"  VAL  : n={final_vr['n_trades']}  WR={final_vr['win_rate']:.1f}%  PnL=${final_vr['pnl']:+.2f}  PF={final_vr['profit_factor']:.2f}")
print(f"  TEST : n={final_tr['n_trades']}  WR={final_tr['win_rate']:.1f}%  PnL=${final_tr['pnl']:+.2f}  PF={final_tr['profit_factor']:.2f}")
print(f"  RECENT ({RECENT_START}+): n={final_rec['n_trades']}  WR={final_rec['win_rate']:.1f}%  PnL=${final_rec['pnl']:+.2f}")

# Sweep de thresholds completo
pd.DataFrame([
    {"thr": thr,
     "val_n": final_rv.get(thr, {}).get("n_trades", 0),
     "val_wr": final_rv.get(thr, {}).get("win_rate", 0),
     "val_pf": final_rv.get(thr, {}).get("profit_factor", 0),
     "val_pnl": final_rv.get(thr, {}).get("pnl", 0),
     "test_n": final_rt.get(thr, {}).get("n_trades", 0),
     "test_wr": final_rt.get(thr, {}).get("win_rate", 0),
     "test_pf": final_rt.get(thr, {}).get("profit_factor", 0),
     "test_pnl": final_rt.get(thr, {}).get("pnl", 0)}
    for thr in CONF_THRESHOLDS
]).to_csv(OUT_DIR / "threshold_sweep.csv", index=False)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  11. PLOTS                                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

fig, axes = plt.subplots(3, 3, figsize=(18, 13))
ax = axes.ravel()

# 1. IL val_f1
ax[0].plot(il_hist["val_f1"], color="royalblue", lw=1.5)
ax[0].set_title("IL — val F1 macro"); ax[0].grid(alpha=0.3)

# 2. IL gate convergencia
if LEVER_BAY and il_hist["gate_mean"][0] is not None:
    gm = np.array(il_hist["gate_mean"]); gs = np.array(il_hist["gate_spread"])
    ax[1].plot(gm, color="purple", lw=1.5, label="mean")
    ax[1].fill_between(range(len(gm)), gm - gs/2, gm + gs/2, alpha=0.2, color="purple")
    ax[1].axhline(0.5, color="gray", ls="--", alpha=0.5)
    ax[1].set_title("BayesGate — convergencia"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
else:
    ax[1].axis("off")

# 3. RL return
if rl_hist["return"]:
    ax[2].plot(rl_hist["return"], color="darkorange", lw=1, marker="o", markersize=2)
    ax[2].axhline(0, color="black", ls="--", alpha=0.3)
    ax[2].set_title("RL — return por época"); ax[2].grid(alpha=0.3)
    if rl_hist["val_ckpts"]:
        ce = [x[0] for x in rl_hist["val_ckpts"]]
        cp = [x[3] for x in rl_hist["val_ckpts"]]
        ax2b = ax[2].twinx()
        ax2b.plot(ce, cp, color="royalblue", marker="s", markersize=4, lw=1.5, label="VAL PnL")
        ax2b.axvline(best_rl_epoch, color="red", ls="--", alpha=0.6)
        ax2b.legend(fontsize=8)
else:
    ax[2].text(0.5, 0.5, "RL omitida", ha="center", va="center"); ax[2].axis("off")

# 4. FT val_f1
if ft_hist["val_f1"]:
    ax[3].plot(ft_hist["val_f1"], color="green", lw=1.5)
    ax[3].axhline(best_il_f1, color="royalblue", ls="--", alpha=0.6, label=f"IL f1={best_il_f1:.4f}")
    ax[3].set_title("Fase 3 FT — val F1"); ax[3].legend(fontsize=8); ax[3].grid(alpha=0.3)
else:
    ax[3].text(0.5, 0.5, "FT omitida", ha="center", va="center"); ax[3].axis("off")

# 5. Equity curves TEST
colors_eq = {"IL": "royalblue", f"RL(ep{best_rl_epoch})": "darkorange", "FT": "green"}
for nm, d in all_results.items():
    vthr, _ = select_threshold(d["rv"], "pf")
    if vthr is None: continue
    tr_eq = d["rt"][vthr]
    ax[4].plot(test_df["timestamp"], tr_eq["curve"],
               label=f"{nm}(thr={vthr:.3f}) ${tr_eq['pnl']:+,.0f} WR={tr_eq['win_rate']:.0f}%",
               lw=1.2, color=colors_eq.get(nm, "gray"))
ax[4].axhline(INITIAL_CAPITAL, color="black", ls="--", alpha=0.3)
ax[4].set_title("Equity curves — TEST"); ax[4].legend(fontsize=7); ax[4].grid(alpha=0.3)

# 6. WR vs threshold
thrs_p = [t for t in CONF_THRESHOLDS if t > 0]
for nm, d in all_results.items():
    ax[5].plot(thrs_p, [d["rt"][t]["win_rate"] for t in thrs_p],
               label=nm, lw=1.2, color=colors_eq.get(nm, "gray"))
ax[5].axhline(50, color="red", ls="--", alpha=0.4)
ax[5].set_title("WR vs threshold (TEST)"); ax[5].legend(fontsize=8); ax[5].grid(alpha=0.3)

# 7. PnL vs threshold
for nm, d in all_results.items():
    ax[6].plot(thrs_p, [d["rt"][t]["pnl"] for t in thrs_p],
               label=nm, lw=1.2, color=colors_eq.get(nm, "gray"))
ax[6].axhline(0, color="black", ls="--", alpha=0.4); ax[6].axvline(best_thr, color="red", ls="--", alpha=0.5)
ax[6].set_title("PnL vs threshold (TEST)"); ax[6].legend(fontsize=8); ax[6].grid(alpha=0.3)

# 8. BayesGate weights
if LEVER_BAY:
    m_f = build_model()
    m_f.load_state_dict(best_ft_state if LEVER_FT and len(Xft) > 50 else best_rl_state)
    gw = m_f.gate.weights()
    idx_s = np.argsort(gw)[::-1]
    cols = ["steelblue" if gw[i] >= 0.5 else "salmon" for i in idx_s]
    ax[7].barh([FEATURE_COLS[i] for i in idx_s], [gw[i] for i in idx_s], color=cols)
    ax[7].axvline(0.5, color="gray", ls="--", alpha=0.6)
    ax[7].set_xlabel("σ(α_i)"); ax[7].set_title("BayesGate — pesos finales"); ax[7].grid(alpha=0.3)

# 9. Distribución de labels FINETUNE vs TRAIN
cnt_tr_full = np.bincount(ytr, minlength=3)
cnt_ft_full = np.bincount(yft, minlength=3) if len(yft) > 0 else np.zeros(3)
x_pos = np.arange(3); w = 0.35
ax[8].bar(x_pos - w/2, cnt_tr_full / cnt_tr_full.sum(), w, label="TRAIN", color="royalblue", alpha=0.8)
ax[8].bar(x_pos + w/2, cnt_ft_full / cnt_ft_full.sum() if cnt_ft_full.sum() > 0 else cnt_ft_full,
          w, label="FINETUNE", color="green", alpha=0.8)
ax[8].set_xticks(x_pos); ax[8].set_xticklabels(["SELL", "HOLD", "BUY"])
ax[8].set_title("Distribución de labels: TRAIN vs FINETUNE"); ax[8].legend(fontsize=8); ax[8].grid(alpha=0.3)

plt.suptitle(
    f"{RUN_NAME}  |  BTC 1h  X={X_THRESHOLD*100:.0f}%  N={N_FORWARD}h  radius={AUG_RADIUS}\n"
    f"TEST: WR={final_tr['win_rate']:.1f}%  PnL=${final_tr['pnl']:+.2f}  "
    f"n={final_tr['n_trades']}  RECENT_n={final_rec['n_trades']}",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(OUT_DIR / "curves.png", dpi=110)
print(f"  Plot guardado: {OUT_DIR / 'curves.png'}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  12. CHECKPOINT + SUMMARY                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

gate_weights = {}
gate_range   = None
if LEVER_BAY:
    m_final = build_model()
    m_final.load_state_dict(best_ft_state if LEVER_FT and len(Xft) > 50 else best_rl_state)
    gw_final = m_final.gate.weights()
    gate_weights = {FEATURE_COLS[i]: float(gw_final[i]) for i in range(INPUT_DIM)}
    gate_range   = [float(gw_final.min()), float(gw_final.max())]

final_state = best_ft_state if LEVER_FT and len(Xft) > 50 else best_rl_state

torch.save({
    "state_dict": final_state,
    "feature_cols": FEATURE_COLS, "input_dim": INPUT_DIM,
    "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
    "clip_lo": clo.tolist(), "clip_hi": chi.tolist(), "medians": med.tolist(),
    "label_map": LABEL_MAP, "version": RUN_NAME,
    "config": {
        "h1": HIDDEN_1, "h2": HIDDEN_2, "dropout": DROPOUT,
        "lever_aug": bool(LEVER_AUG), "lever_bay": bool(LEVER_BAY),
        "lever_rl": bool(LEVER_RL),  "lever_ft":  bool(LEVER_FT),
        "n_forward": N_FORWARD, "x_threshold": X_THRESHOLD,
        "aug_radius": AUG_RADIUS, "aug_min_pnl": AUG_MIN_PNL,
        "symbol": "BTCUSDT", "interval": "1h",
        "train_end": TRAIN_END, "val_end": VAL_END, "ft_end": FT_END,
    },
    "gate_weights": gate_weights,
    "il_hist": il_hist, "rl_hist": rl_hist, "ft_hist": ft_hist,
    "metrics": no_curve(final_tr),
}, OUT_DIR / "model_final.pt")

summary = {
    "version": RUN_NAME,
    "symbol": "BTCUSDT", "interval": "1h",
    "x_threshold": X_THRESHOLD, "n_forward": N_FORWARD,
    "levers": {"aug": bool(LEVER_AUG), "bay": bool(LEVER_BAY),
               "rl": bool(LEVER_RL),  "ft":  bool(LEVER_FT)},
    "best_model": final_name,
    "best_thr": float(best_thr),
    "val":    no_curve(final_vr),
    "test":   no_curve(final_tr),
    "recent": no_curve(final_rec),
    "expert_test":  no_curve(exp_test),
    "gate_weights": gate_weights,
    "gate_range":   gate_range,
    "rl_best_epoch": best_rl_epoch,
    "ft_best_f1":    float(best_ft_f1),
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n  Checkpoint: {OUT_DIR / 'model_final.pt'}")
print(f"  Summary   : {OUT_DIR / 'summary.json'}")

if LEVER_BAY:
    print("\n  Top features (BayesGate):")
    for name, w in sorted(gate_weights.items(), key=lambda kv: kv[1], reverse=True)[:6]:
        print(f"    {name:<20} {w:.4f}")
    print("  Bottom features:")
    for name, w in sorted(gate_weights.items(), key=lambda kv: kv[1])[:3]:
        print(f"    {name:<20} {w:.4f}")
    print(f"  Gate range: [{gate_range[0]:.4f}, {gate_range[1]:.4f}]  spread={gate_range[1]-gate_range[0]:.4f}")

print(f"\n{'='*62}")
print(f"  LISTO — {RUN_NAME}")
print(f"{'='*62}\n")
