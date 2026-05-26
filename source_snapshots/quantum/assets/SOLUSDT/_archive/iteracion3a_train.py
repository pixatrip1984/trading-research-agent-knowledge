"""
Iteracion 3a: Imitation Learning + transicion a Reinforcement Learning
para SOLUSDT 5min. Version 1 - Simple y self-contained.

Pipeline completo en un archivo:
  - Carga CSV raw directamente.
  - Construye etiquetas del experto (oracle look-ahead).
  - Construye 14 features causales manuales.
  - Fase 1: Imitation Learning (CrossEntropy, early stopping).
  - Fase 2: RL fine-tuning (REINFORCE con recompensa PnL por paso).
  - Backtest comparativo: IL-only vs IL+RL vs experto.

Arquitectura: MLP 14 -> 64 -> 32 -> 3 (SELL / HOLD / BUY)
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
# 0. CONFIGURACION
# ============================================================

CSV_PATH = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
OUT_DIR  = Path("imitation_results/v3a")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Experto
N_FORWARD   = 24       # ventana look-ahead: 2h
X_THRESHOLD = 0.0090   # umbral: 0.9%

# Split cronologico
TRAIN_END = "2025-04-30"
VAL_END   = "2025-10-31"

# Modelo
HIDDEN_1 = 64
HIDDEN_2 = 32
DROPOUT  = 0.25

# Fase IL
IL_BATCH    = 512
IL_LR       = 1e-3
IL_WD       = 1e-5
IL_EPOCHS   = 100
IL_PATIENCE = 10

# Fase RL (REINFORCE)
RL_LR         = 5e-5     # LR bajo para no destruir IL
RL_EPOCHS     = 15       # pasadas sobre datos de train
RL_EPISODE_LEN = 288     # 24h por episodio
GAMMA         = 0.99     # descuento
ENTROPY_BETA  = 0.01     # regularizacion entropia

# Backtest
FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
CONF_THRESHOLDS = [0.0, 0.45, 0.55, 0.65]

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ============================================================
# 1. CARGA DEL CSV
# ============================================================

print("\nCargando CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df = df[df["timestamp"] >= "2023-01-01"].reset_index(drop=True)
print(f"  Velas: {len(df):,}  ({df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]})")


# ============================================================
# 2. ETIQUETAS DEL EXPERTO (oracle look-ahead causal en produccion = OFF)
# ============================================================

print(f"\nGenerando etiquetas del experto (N={N_FORWARD}, x={X_THRESHOLD*100:.2f}%)...")
close = df["close"].to_numpy()
high  = df["high"].to_numpy()
low   = df["low"].to_numpy()
N = len(df)

action = np.full(N, "HOLD", dtype=object)
for t in range(N - N_FORWARD):
    c      = close[t]
    upper  = c * (1 + X_THRESHOLD)
    lower  = c * (1 - X_THRESHOLD)
    f_high = high[t+1 : t+1+N_FORWARD]
    f_low  = low[t+1  : t+1+N_FORWARD]
    hits_up   = np.where(f_high >= upper)[0]
    hits_down = np.where(f_low  <= lower)[0]
    first_up   = hits_up[0]   if len(hits_up)   > 0 else N_FORWARD + 1
    first_down = hits_down[0] if len(hits_down) > 0 else N_FORWARD + 1
    if first_up < first_down:
        action[t] = "BUY"
    elif first_down < first_up:
        action[t] = "SELL"

df["action_expert"] = action
counts = pd.Series(action).value_counts()
for k in ["BUY", "SELL", "HOLD"]:
    n = counts.get(k, 0)
    print(f"  {k:5s}: {n:>8,}  ({100*n/N:.2f}%)")


# ============================================================
# 3. FEATURES (14 causales, sin look-ahead)
# ============================================================

print("\nConstruyendo 14 features causales...")

log_c  = np.log(df["close"])
ret_1  = pd.Series(log_c).diff(1)

# --- Momentum multi-escala (5) ---
feat = {}
for k in [1, 6, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(log_c).diff(k)

# Retorno 24h (288 velas a 5min)
feat["ret_288"] = pd.Series(log_c).diff(288)

# --- Volatilidad (2) ---
feat["vol_12"] = ret_1.rolling(12, min_periods=12).std()
feat["vol_48"] = ret_1.rolling(48, min_periods=48).std()

# --- RSI(14) normalizado [0,1] (1) ---
delta_p = pd.Series(df["close"]).diff()
gain = delta_p.where(delta_p > 0, 0.0)
loss = (-delta_p).where(delta_p < 0, 0.0)
avg_g = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
avg_l = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
rs = avg_g / avg_l.replace(0.0, np.nan)
feat["rsi_14"] = (100 - 100 / (1 + rs)) / 100.0

# --- Bollinger Band position [-1, 1] (1) ---
sma20 = pd.Series(df["close"]).rolling(20, min_periods=20).mean()
std20 = pd.Series(df["close"]).rolling(20, min_periods=20).std()
feat["bb_pos"] = (pd.Series(df["close"]) - sma20) / (2 * std20.replace(0, np.nan))

# --- Volumen z-score (1) ---
vol_s  = pd.Series(df["volume"])
vol_mu = vol_s.rolling(50, min_periods=50).mean()
vol_sd = vol_s.rolling(50, min_periods=50).std()
feat["vol_z50"] = (vol_s - vol_mu) / vol_sd.replace(0, np.nan)

# --- Order flow: delta/volume (1) ---
if "delta" in df.columns:
    feat["delta_ratio"] = pd.Series(df["delta"]) / pd.Series(df["volume"]).replace(0, np.nan)
else:
    feat["delta_ratio"] = pd.Series(np.zeros(N))

# --- Posicion en rango 24h (1) ---
roll_max = pd.Series(df["high"]).rolling(288, min_periods=288).max()
roll_min = pd.Series(df["low"]).rolling(288, min_periods=288).min()
feat["price_pos_288"] = (pd.Series(df["close"]) - roll_min) / (roll_max - roll_min).replace(0, np.nan)

# Construimos DataFrame de features
feats_df = pd.DataFrame(feat)
FEATURE_COLS = list(feats_df.columns)
print(f"  Features: {FEATURE_COLS}")
print(f"  Total: {len(FEATURE_COLS)}")

# Combinamos
df_full = pd.concat([
    df[["timestamp", "close", "action_expert"]],
    feats_df
], axis=1)

# Recortamos desde primera fila con todas las features validas
valid_mask = feats_df.notna().all(axis=1)
first_valid = valid_mask.idxmax()
df_full = df_full.iloc[first_valid:].reset_index(drop=True)
print(f"  Warmup descartado: {first_valid:,} filas  |  Filas validas: {len(df_full):,}")


# ============================================================
# 4. SPLIT CRONOLOGICO + SANITIZACION
# ============================================================

ts = pd.to_datetime(df_full["timestamp"])
train_mask = ts <= TRAIN_END
val_mask   = (ts > TRAIN_END) & (ts <= VAL_END)
test_mask  = ts > VAL_END

train_df = df_full[train_mask].reset_index(drop=True)
val_df   = df_full[val_mask].reset_index(drop=True)
test_df  = df_full[test_mask].reset_index(drop=True)

print(f"\nSplit:")
print(f"  Train: {len(train_df):>7,}  ({ts[train_mask].min()} -> {ts[train_mask].max()})")
print(f"  Val:   {len(val_df):>7,}  ({ts[val_mask].min()} -> {ts[val_mask].max()})")
print(f"  Test:  {len(test_df):>7,}  ({ts[test_mask].min()} -> {ts[test_mask].max()})")

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}

def prepare_arrays(d):
    X = d[FEATURE_COLS].values.astype(np.float64)
    X[np.isinf(X)] = np.nan
    return X

X_train_raw = prepare_arrays(train_df)
X_val_raw   = prepare_arrays(val_df)
X_test_raw  = prepare_arrays(test_df)

# Imputacion por mediana de train
medians = np.nanmedian(X_train_raw, axis=0)
for X in (X_train_raw, X_val_raw, X_test_raw):
    idx = np.where(np.isnan(X))
    X[idx] = np.take(medians, idx[1])

# Clip [p0.5, p99.5] de train
lo_clip = np.percentile(X_train_raw, 0.5, axis=0)
hi_clip = np.percentile(X_train_raw, 99.5, axis=0)
for X in (X_train_raw, X_val_raw, X_test_raw):
    np.clip(X, lo_clip, hi_clip, out=X)

# Escalar
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val   = scaler.transform(X_val_raw).astype(np.float32)
X_test  = scaler.transform(X_test_raw).astype(np.float32)

y_train = train_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_val   = val_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)
y_test  = test_df["action_expert"].map(LABEL_MAP).values.astype(np.int64)

assert not np.isnan(X_train).any()
print(f"\nX_train shape: {X_train.shape}  range=[{X_train.min():.2f}, {X_train.max():.2f}]")

class_counts = np.bincount(y_train)
class_weights = len(y_train) / (3 * class_counts)
print(f"Class weights (SELL/HOLD/BUY): {class_weights.round(3)}")


# ============================================================
# 5. MODELO MLP
# ============================================================

class PolicyMLP(nn.Module):
    def __init__(self, in_dim, h1, h2, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)

    def get_action_dist(self, x):
        """Devuelve distribucion de probabilidad (para RL)."""
        logits = self.forward(x)
        return torch.distributions.Categorical(logits=logits)

model = PolicyMLP(len(FEATURE_COLS), HIDDEN_1, HIDDEN_2, 3, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo: {n_params:,} parametros")
print(model)


# ============================================================
# 6. FASE 1: IMITATION LEARNING
# ============================================================

def to_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X.copy()),
                       torch.from_numpy(y.copy()))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

train_loader = to_loader(X_train, y_train, IL_BATCH, shuffle=True)
val_loader   = to_loader(X_val,   y_val,   IL_BATCH, shuffle=False)

weights_t  = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
criterion  = nn.CrossEntropyLoss(weight=weights_t)
il_optim   = torch.optim.Adam(model.parameters(), lr=IL_LR, weight_decay=IL_WD)

def eval_split(loader):
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss    += loss.item() * xb.size(0)
            total_correct += (logits.argmax(1) == yb).sum().item()
            total_n       += xb.size(0)
    return total_loss / total_n, total_correct / total_n

print("\n" + "="*60)
print("FASE 1: IMITATION LEARNING")
print("="*60)

history = {"il_train_loss": [], "il_val_loss": [], "il_train_acc": [], "il_val_acc": []}
best_val_loss   = float("inf")
best_state_il   = None
patience_ctr    = 0
t0 = time.time()

for epoch in range(1, IL_EPOCHS + 1):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        il_optim.zero_grad()
        criterion(model(xb), yb).backward()
        il_optim.step()

    tr_loss, tr_acc = eval_split(train_loader)
    va_loss, va_acc = eval_split(val_loader)
    history["il_train_loss"].append(tr_loss)
    history["il_val_loss"].append(va_loss)
    history["il_train_acc"].append(tr_acc)
    history["il_val_acc"].append(va_acc)

    improved = va_loss < best_val_loss - 1e-5
    if improved:
        best_val_loss = va_loss
        best_state_il = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        patience_ctr  = 0
        mark = " *"
    else:
        patience_ctr += 1
        mark = ""

    print(f"  IL Epoch {epoch:3d}  train={tr_loss:.4f}/{tr_acc:.3f}  "
          f"val={va_loss:.4f}/{va_acc:.3f}{mark}")

    if patience_ctr >= IL_PATIENCE:
        print(f"  Early stopping (paciencia {IL_PATIENCE})")
        break

print(f"\nIL completado en {time.time()-t0:.1f}s  |  mejor val_loss={best_val_loss:.4f}")
model.load_state_dict(best_state_il)

# Guardamos pesos IL para comparar despues
torch.save(model.state_dict(), OUT_DIR / "model_il.pt")


# ============================================================
# 7. EVALUACION RAPIDA POST-IL
# ============================================================

def predict_test(model_):
    model_.eval()
    all_logits = []
    with torch.no_grad():
        for xb, _ in to_loader(X_test, y_test, 1024, False):
            all_logits.append(model_(xb.to(DEVICE)).cpu())
    logits = torch.cat(all_logits)
    probs  = torch.softmax(logits, dim=1).numpy()
    preds  = probs.argmax(1)
    return probs, preds

probs_il, preds_il = predict_test(model)
acc_il  = accuracy_score(y_test, preds_il)
f1_il   = f1_score(y_test, preds_il, average="macro")
print(f"\n[IL] Test accuracy={acc_il:.4f}  F1-macro={f1_il:.4f}")


# ============================================================
# 8. FASE 2: REINFORCE (RL fine-tuning)
# ============================================================
# Cada episodio = RL_EPISODE_LEN velas consecutivas del set de TRAIN.
# Recompensa por paso: PnL realizado del cambio de precio sostenido por
# la posicion actual, menos comision al abrir/cerrar.
# Actualizacion: REINFORCE con baseline (media de retornos del episodio).
# ============================================================

print("\n" + "="*60)
print("FASE 2: REINFORCE (RL fine-tuning)")
print("="*60)

rl_optim = torch.optim.Adam(model.parameters(), lr=RL_LR)

X_train_t  = torch.tensor(X_train, dtype=torch.float32)
prices_trn = train_df["close"].values.astype(np.float32)

n_train = len(X_train_t)

# Construimos episodios: indices de inicio de cada episodio
episode_starts = list(range(0, n_train - RL_EPISODE_LEN, RL_EPISODE_LEN))
print(f"  Episodios de {RL_EPISODE_LEN} pasos: {len(episode_starts):,}")
print(f"  Epocas RL: {RL_EPOCHS}")

rl_history = {"mean_reward": [], "mean_loss": []}

for rl_epoch in range(1, RL_EPOCHS + 1):
    model.train()
    epoch_rewards = []
    epoch_losses  = []

    # Orden aleatorio de episodios por epoca
    rng_starts = episode_starts.copy()
    np.random.shuffle(rng_starts)

    for ep_start in rng_starts:
        ep_end = ep_start + RL_EPISODE_LEN

        xb     = X_train_t[ep_start:ep_end].to(DEVICE)
        prices = prices_trn[ep_start:ep_end]

        # Forward: obtenemos logits paso a paso en batch
        logits = model(xb)                             # (T, 3)
        dist   = torch.distributions.Categorical(logits=logits)
        actions_t = dist.sample()                      # (T,) indices 0/1/2
        log_probs = dist.log_prob(actions_t)           # (T,)
        entropy   = dist.entropy()                     # (T,)

        # Calculamos recompensas por paso (numpy, causal)
        actions_np = actions_t.detach().cpu().numpy()
        rewards    = np.zeros(RL_EPISODE_LEN, dtype=np.float32)
        position   = 0
        entry_price = 0.0

        for t in range(RL_EPISODE_LEN):
            a = actions_np[t]
            desired = 1 if a == 2 else (-1 if a == 0 else 0)  # BUY=+1, SELL=-1, HOLD=0

            if desired != position:
                # Cierre de posicion anterior
                if position != 0 and t > 0:
                    pct = (prices[t] - entry_price) / entry_price
                    gross = position * pct * POSITION_SIZE
                    fee   = FEE_TAKER * POSITION_SIZE
                    rewards[t] += (gross - fee) / POSITION_SIZE  # normalizado

                # Apertura nueva
                if desired != 0:
                    entry_price = prices[t]
                    rewards[t] -= FEE_TAKER  # costo de apertura

                position = desired
            else:
                # Sostenemos: recompensa mark-to-market por el cambio de precio
                if position != 0 and t > 0:
                    pct = (prices[t] - prices[t-1]) / prices[t-1]
                    rewards[t] = position * pct  # fraccion de precio, normalizada

        # Retornos con descuento
        G = np.zeros(RL_EPISODE_LEN, dtype=np.float32)
        running = 0.0
        for t in reversed(range(RL_EPISODE_LEN)):
            running = rewards[t] + GAMMA * running
            G[t] = running

        # Baseline: media del episodio
        G_t    = torch.tensor(G, dtype=torch.float32, device=DEVICE)
        G_norm = (G_t - G_t.mean()) / (G_t.std() + 1e-8)

        # Loss REINFORCE con regularizacion de entropia
        policy_loss = -(log_probs * G_norm).mean()
        entropy_loss = -ENTROPY_BETA * entropy.mean()
        loss = policy_loss + entropy_loss

        rl_optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        rl_optim.step()

        epoch_rewards.append(float(G.mean()))
        epoch_losses.append(float(loss.item()))

    mean_r = np.mean(epoch_rewards)
    mean_l = np.mean(epoch_losses)
    rl_history["mean_reward"].append(mean_r)
    rl_history["mean_loss"].append(mean_l)
    print(f"  RL Epoch {rl_epoch:2d}  mean_return={mean_r:+.5f}  loss={mean_l:.5f}")

print("\nRL fine-tuning completado.")
torch.save(model.state_dict(), OUT_DIR / "model_il_rl.pt")


# ============================================================
# 9. EVALUACION FINAL: IL vs IL+RL
# ============================================================

print("\n" + "="*60)
print("EVALUACION FINAL EN TEST")
print("="*60)

# Recargamos modelo IL para comparar
model_il = PolicyMLP(len(FEATURE_COLS), HIDDEN_1, HIDDEN_2, 3, DROPOUT).to(DEVICE)
model_il.load_state_dict(torch.load(OUT_DIR / "model_il.pt", map_location=DEVICE))

probs_il, preds_il     = predict_test(model_il)
probs_rl, preds_rl     = predict_test(model)

acc_il = accuracy_score(y_test, preds_il)
acc_rl = accuracy_score(y_test, preds_rl)
f1_il  = f1_score(y_test, preds_il, average="macro")
f1_rl  = f1_score(y_test, preds_rl, average="macro")

print(f"\n  Modelo    Accuracy   F1-macro")
print(f"  IL-only   {acc_il:.4f}     {f1_il:.4f}")
print(f"  IL+RL     {acc_rl:.4f}     {f1_rl:.4f}")

print("\nReporte IL+RL:")
print(classification_report(y_test, preds_rl,
      target_names=["SELL", "HOLD", "BUY"], digits=4))


# ============================================================
# 10. BACKTEST PnL
# ============================================================

def simulate_pnl(actions_arr, prices_arr):
    equity = INITIAL_CAPITAL
    position = 0
    entry_price = None
    n_trades = 0; n_wins = 0; total_fees = 0.0
    equity_curve = np.zeros(len(prices_arr))

    for t in range(len(prices_arr)):
        a = actions_arr[t]
        price = prices_arr[t]
        desired = position
        if a == "BUY":   desired = +1
        elif a == "SELL": desired = -1

        if desired != position:
            if position != 0:
                pct  = (price - entry_price) / entry_price
                gross = position * pct * POSITION_SIZE
                fee   = 2 * FEE_TAKER * POSITION_SIZE
                net   = gross - fee
                equity += net
                n_trades += 1
                if net > 0: n_wins += 1
                total_fees += fee
            if desired != 0:
                entry_price = price
            position = desired
        equity_curve[t] = equity

    if position != 0:
        pct  = (prices_arr[-1] - entry_price) / entry_price
        gross = position * pct * POSITION_SIZE
        fee   = 2 * FEE_TAKER * POSITION_SIZE
        net   = gross - fee
        equity += net
        n_trades += 1
        if net > 0: n_wins += 1
        total_fees += fee
        equity_curve[-1] = equity

    peak = np.maximum.accumulate(equity_curve)
    dd_pct = ((equity_curve - peak) / (peak + 1e-9)).min() * 100

    return {
        "final_equity": equity,
        "pnl": equity - INITIAL_CAPITAL,
        "n_trades": n_trades,
        "win_rate": n_wins / n_trades * 100 if n_trades > 0 else 0,
        "fees": total_fees,
        "max_dd_pct": dd_pct,
        "equity_curve": equity_curve,
    }

print("\n" + "="*60)
print("BACKTEST PnL EN TEST")
print("="*60)

prices_test = test_df["close"].values
expert_acts = test_df["action_expert"].values
hold_acts   = np.array(["HOLD"] * len(prices_test))

exp_res  = simulate_pnl(expert_acts, prices_test)
hold_res = simulate_pnl(hold_acts,  prices_test)

print(f"\n[EXPERTO - techo teorico]  PnL=${exp_res['pnl']:+,.2f}  "
      f"Trades={exp_res['n_trades']:,}  WR={exp_res['win_rate']:.1f}%  "
      f"MaxDD={exp_res['max_dd_pct']:.1f}%")
print(f"[HOLD baseline]            PnL=${hold_res['pnl']:+.2f}")

def run_backtest_thresholds(probs, preds, label):
    print(f"\n[{label}]")
    print(f"  {'Umbral':>7} {'Trades':>7} {'WR':>7} {'Fees':>8} {'PnL':>10} {'%Expert':>9} {'MaxDD':>8}")
    results = {}
    for thr in CONF_THRESHOLDS:
        if thr == 0.0:
            acts = np.array([INV_MAP[p] for p in preds])
        else:
            chosen = preds.copy()
            chosen[probs.max(axis=1) < thr] = LABEL_MAP["HOLD"]
            acts = np.array([INV_MAP[p] for p in chosen])
        r = simulate_pnl(acts, prices_test)
        pct_exp = (r["pnl"] / exp_res["pnl"] * 100) if exp_res["pnl"] > 0 else 0
        results[thr] = r
        print(f"  {thr:>7.2f} {r['n_trades']:>7,} {r['win_rate']:>6.1f}% "
              f"${r['fees']:>7,.2f} ${r['pnl']:>+9,.2f} {pct_exp:>8.1f}% "
              f"{r['max_dd_pct']:>7.1f}%")
    return results

res_il = run_backtest_thresholds(probs_il, preds_il, "IL-only")
res_rl = run_backtest_thresholds(probs_rl, preds_rl, "IL+RL")


# ============================================================
# 11. PLOTS
# ============================================================

# Curvas de entrenamiento
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(history["il_train_loss"], label="train")
axes[0].plot(history["il_val_loss"],   label="val")
axes[0].set_title("IL: Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(history["il_train_acc"], label="train")
axes[1].plot(history["il_val_acc"],   label="val")
axes[1].set_title("IL: Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(rl_history["mean_reward"], marker="o", color="darkorange")
axes[2].set_title("RL: Mean Episode Return"); axes[2].grid(alpha=0.3)

plt.suptitle("Iteracion 3a - Curvas de entrenamiento")
plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.png", dpi=110)
print(f"\nPlot: training_curves.png")

# Equity curves
best_il_thr = max(res_il, key=lambda t: res_il[t]["pnl"])
best_rl_thr = max(res_rl, key=lambda t: res_rl[t]["pnl"])

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df["timestamp"], exp_res["equity_curve"],
        label=f"Experto ${exp_res['pnl']:+,.0f}", color="green", lw=1)
ax.plot(test_df["timestamp"], res_il[best_il_thr]["equity_curve"],
        label=f"IL thr={best_il_thr} ${res_il[best_il_thr]['pnl']:+,.0f}", color="royalblue", lw=1)
ax.plot(test_df["timestamp"], res_rl[best_rl_thr]["equity_curve"],
        label=f"IL+RL thr={best_rl_thr} ${res_rl[best_rl_thr]['pnl']:+,.0f}", color="darkorange", lw=1)
ax.axhline(INITIAL_CAPITAL, color="black", ls="--", alpha=0.4)
ax.set_title("Equity en TEST: Experto vs IL-only vs IL+RL")
ax.set_ylabel("Equity (USD)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "equity_test.png", dpi=110)
print(f"Plot: equity_test.png")


# ============================================================
# 12. GUARDADO DE ARTEFACTOS
# ============================================================

# Modelo final IL+RL (ya guardado como model_il_rl.pt)
torch.save({
    "state_dict":   model.state_dict(),
    "feature_cols": FEATURE_COLS,
    "scaler_mean":  scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "clip_lo":      lo_clip.tolist(),
    "clip_hi":      hi_clip.tolist(),
    "medians":      medians.tolist(),
    "label_map":    LABEL_MAP,
    "config": {"hidden_1": HIDDEN_1, "hidden_2": HIDDEN_2, "dropout": DROPOUT},
    "version": "3a",
}, OUT_DIR / "model_final.pt")

best_il_pnl = res_il[best_il_thr]["pnl"]
best_rl_pnl = res_rl[best_rl_thr]["pnl"]
summary = {
    "version": "3a",
    "n_features": len(FEATURE_COLS),
    "feature_cols": FEATURE_COLS,
    "il_test_accuracy": float(acc_il),
    "il_test_f1_macro": float(f1_il),
    "rl_test_accuracy": float(acc_rl),
    "rl_test_f1_macro": float(f1_rl),
    "expert_pnl": float(exp_res["pnl"]),
    "expert_trades": int(exp_res["n_trades"]),
    "expert_winrate": float(exp_res["win_rate"]),
    "best_il_threshold": float(best_il_thr),
    "best_il_pnl": float(best_il_pnl),
    "best_il_pct_expert": float(best_il_pnl / exp_res["pnl"] * 100) if exp_res["pnl"] > 0 else 0.0,
    "best_rl_threshold": float(best_rl_thr),
    "best_rl_pnl": float(best_rl_pnl),
    "best_rl_pct_expert": float(best_rl_pnl / exp_res["pnl"] * 100) if exp_res["pnl"] > 0 else 0.0,
    "rl_improvement_usd": float(best_rl_pnl - best_il_pnl),
    "hold_baseline_pnl": float(hold_res["pnl"]),
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nArtefactos guardados en: {OUT_DIR}/")
print(f"\n{'='*60}")
print("RESUMEN FINAL")
print(f"{'='*60}")
print(f"  IL-only  mejor PnL: ${best_il_pnl:+,.2f}  ({best_il_pnl/exp_res['pnl']*100:.1f}% del experto)")
print(f"  IL+RL    mejor PnL: ${best_rl_pnl:+,.2f}  ({best_rl_pnl/exp_res['pnl']*100:.1f}% del experto)")
print(f"  Mejora RL vs IL:    ${best_rl_pnl - best_il_pnl:+,.2f}")
print(f"  Experto (techo):    ${exp_res['pnl']:+,.2f}")
print("\nListo.")
