"""
Iteracion 2b: Entrenamiento del MLP (imitation learning del experto).

- Split cronologico 70/15/15.
- Sanitizacion anti-NaN/Inf (clip + imputacion por mediana, todo causal).
- StandardScaler ajustado SOLO en train.
- MLP 27 -> 128 -> 64 -> 3, dropout 0.3.
- CrossEntropy con class weights.
- Early stopping en val loss (paciencia 10).
- Evaluacion: accuracy, F1 por clase, matriz de confusion.
- Backtest PnL en test con varios umbrales de confianza.
- Comparacion vs experto y vs baseline trivial.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)

import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURACION
# ============================================================

IN_PARQUET = Path("imitation_results/dataset_features.parquet")
OUT_DIR    = Path("imitation_results")
OUT_DIR.mkdir(exist_ok=True)

# Split
TRAIN_END = "2025-04-30"
VAL_END   = "2025-10-31"

# Modelo
HIDDEN_1 = 128
HIDDEN_2 = 64
DROPOUT  = 0.3

# Entrenamiento
BATCH_SIZE   = 1024
LR           = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS   = 100
PATIENCE     = 10
SEED         = 42

# Backtest
FEE_TAKER       = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE   = 120.0
CONF_THRESHOLDS = [0.0, 0.40, 0.50, 0.60, 0.70]

# Reproducibilidad
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ============================================================
# 2. CARGA Y SPLIT
# ============================================================

print("\nCargando dataset...")
df = pd.read_parquet(IN_PARQUET)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp").reset_index(drop=True)
print(f"  Filas: {len(df):,}")

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}
df["y"] = df["action_expert"].map(LABEL_MAP).astype(np.int64)

feature_cols = [c for c in df.columns
                if c not in ("timestamp", "close", "action_expert", "y")]
print(f"  Features: {len(feature_cols)}")

# Split cronologico
train_mask = df["timestamp"] <= TRAIN_END
val_mask   = (df["timestamp"] > TRAIN_END) & (df["timestamp"] <= VAL_END)
test_mask  = df["timestamp"] > VAL_END

train_df = df[train_mask].reset_index(drop=True)
val_df   = df[val_mask].reset_index(drop=True)
test_df  = df[test_mask].reset_index(drop=True)

print(f"\nSplit cronologico:")
print(f"  Train: {len(train_df):>7,}  ({train_df['timestamp'].min()} -> {train_df['timestamp'].max()})")
print(f"  Val:   {len(val_df):>7,}  ({val_df['timestamp'].min()} -> {val_df['timestamp'].max()})")
print(f"  Test:  {len(test_df):>7,}  ({test_df['timestamp'].min()} -> {test_df['timestamp'].max()})")

print("\nDistribucion de clases por split:")
for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    counts = d["action_expert"].value_counts(normalize=True) * 100
    print(f"  {name:6s} BUY={counts.get('BUY',0):.1f}%  "
          f"SELL={counts.get('SELL',0):.1f}%  HOLD={counts.get('HOLD',0):.1f}%")


# ============================================================
# 2.5. SANITIZACION DE FEATURES (anti-NaN/Inf)
# ============================================================

print("\nSanitizando features (clip + nan/inf check)...")

X_train_raw = train_df[feature_cols].values.astype(np.float64)
X_val_raw   = val_df[feature_cols].values.astype(np.float64)
X_test_raw  = test_df[feature_cols].values.astype(np.float64)

def report_bad(X, name):
    n_inf = int(np.isinf(X).sum())
    n_nan = int(np.isnan(X).sum())
    if n_inf or n_nan:
        print(f"  {name}: {n_inf:,} inf, {n_nan:,} nan")
        bad_cols_inf = np.where(np.isinf(X).any(axis=0))[0]
        bad_cols_nan = np.where(np.isnan(X).any(axis=0))[0]
        for i in bad_cols_inf:
            print(f"    inf en columna '{feature_cols[i]}': {int(np.isinf(X[:,i]).sum()):,}")
        for i in bad_cols_nan:
            print(f"    nan en columna '{feature_cols[i]}': {int(np.isnan(X[:,i]).sum()):,}")
    else:
        print(f"  {name}: limpio (0 inf, 0 nan)")

report_bad(X_train_raw, "Train")
report_bad(X_val_raw,   "Val")
report_bad(X_test_raw,  "Test")

# 1. inf -> nan
for X in (X_train_raw, X_val_raw, X_test_raw):
    X[np.isinf(X)] = np.nan

# 2. Imputacion por mediana de TRAIN
medians = np.nanmedian(X_train_raw, axis=0)
for X in (X_train_raw, X_val_raw, X_test_raw):
    inds = np.where(np.isnan(X))
    X[inds] = np.take(medians, inds[1])

# 3. Clip a [p0.5, p99.5] de TRAIN
lo = np.nanpercentile(X_train_raw, 0.5, axis=0)
hi = np.nanpercentile(X_train_raw, 99.5, axis=0)
X_train_raw = np.clip(X_train_raw, lo, hi)
X_val_raw   = np.clip(X_val_raw,   lo, hi)
X_test_raw  = np.clip(X_test_raw,  lo, hi)

print("  OK: imputacion por mediana + clip [p0.5, p99.5] aplicado")

# Verificacion final
assert not np.isnan(X_train_raw).any(), "Quedan NaN en train"
assert not np.isnan(X_val_raw).any(),   "Quedan NaN en val"
assert not np.isnan(X_test_raw).any(),  "Quedan NaN en test"
assert not np.isinf(X_train_raw).any(), "Quedan Inf en train"
print("  Verificacion: cero NaN/Inf despues de sanitizar")


# ============================================================
# 3. NORMALIZACION (FIT EN TRAIN)
# ============================================================

print("\nAjustando StandardScaler en TRAIN...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val   = scaler.transform(X_val_raw).astype(np.float32)
X_test  = scaler.transform(X_test_raw).astype(np.float32)

y_train = train_df["y"].values.astype(np.int64)
y_val   = val_df["y"].values.astype(np.int64)
y_test  = test_df["y"].values.astype(np.int64)

print(f"  X_train shape: {X_train.shape}  range=[{X_train.min():.2f}, {X_train.max():.2f}]")
print(f"  X_val   shape: {X_val.shape}    range=[{X_val.min():.2f}, {X_val.max():.2f}]")
print(f"  X_test  shape: {X_test.shape}   range=[{X_test.min():.2f}, {X_test.max():.2f}]")

# Class weights (inverso de la frecuencia, normalizado a media 1)
class_counts = np.bincount(y_train)
class_weights = len(y_train) / (3 * class_counts)
print(f"\nClass weights (SELL/HOLD/BUY): {class_weights.round(3)}")


# ============================================================
# 4. DATALOADERS
# ============================================================

def to_loader(X, y, batch_size, shuffle):
    # .copy() para asegurar arrays writables (evita warning de torch)
    ds = TensorDataset(torch.from_numpy(X.copy()),
                       torch.from_numpy(y.copy()))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=(DEVICE == "cuda"))

train_loader = to_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
val_loader   = to_loader(X_val,   y_val,   BATCH_SIZE, shuffle=False)
test_loader  = to_loader(X_test,  y_test,  BATCH_SIZE, shuffle=False)


# ============================================================
# 5. MODELO
# ============================================================

class MLP(nn.Module):
    def __init__(self, in_dim, h1, h2, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(len(feature_cols), HIDDEN_1, HIDDEN_2, 3, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModelo creado. Parametros: {n_params:,}")
print(model)


# ============================================================
# 6. ENTRENAMIENTO
# ============================================================

weights_t = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights_t)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

def run_epoch(loader, train_mode):
    if train_mode:
        model.train()
    else:
        model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            total_correct += (logits.argmax(1) == yb).sum().item()
            total_n += xb.size(0)
    return total_loss / total_n, total_correct / total_n

print("\n" + "="*60)
print("ENTRENAMIENTO")
print("="*60)

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_loss = float("inf")
best_state = None
patience_counter = 0
t0 = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_loader, train_mode=True)
    va_loss, va_acc = run_epoch(val_loader,   train_mode=False)

    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)

    improved = va_loss < best_val_loss - 1e-5
    if improved:
        best_val_loss = va_loss
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        patience_counter = 0
        marker = " *"
    else:
        patience_counter += 1
        marker = ""

    print(f"  Epoch {epoch:3d}  "
          f"train_loss={tr_loss:.4f} acc={tr_acc:.3f}  |  "
          f"val_loss={va_loss:.4f} acc={va_acc:.3f}{marker}")

    if patience_counter >= PATIENCE:
        print(f"  Early stopping en epoch {epoch} (paciencia {PATIENCE})")
        break

elapsed = time.time() - t0
print(f"\nTiempo entrenamiento: {elapsed:.1f}s")

if best_state is None:
    raise RuntimeError("El entrenamiento no produjo ningun mejor estado. "
                       "Revisa los datos: probablemente loss=NaN persistio.")

print(f"Mejor val_loss: {best_val_loss:.4f}")
model.load_state_dict(best_state)


# ============================================================
# 7. EVALUACION EN TEST
# ============================================================

print("\n" + "="*60)
print("EVALUACION EN TEST")
print("="*60)

model.eval()
all_logits = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(DEVICE, non_blocking=True)
        all_logits.append(model(xb).cpu())
logits_test = torch.cat(all_logits)
probs_test = torch.softmax(logits_test, dim=1).numpy()
preds_test = probs_test.argmax(1)

acc = accuracy_score(y_test, preds_test)
f1_macro = f1_score(y_test, preds_test, average="macro")
print(f"\nArgmax simple:")
print(f"  Accuracy: {acc:.4f}  (baseline azar = 0.333)")
print(f"  F1 macro: {f1_macro:.4f}")
print("\nReporte por clase:")
print(classification_report(y_test, preds_test,
                            target_names=["SELL", "HOLD", "BUY"], digits=4))

cm = confusion_matrix(y_test, preds_test)
print("Matriz de confusion (filas=verdadero, cols=predicho):")
print("           SELL    HOLD    BUY")
for i, name in enumerate(["SELL", "HOLD", "BUY"]):
    print(f"  {name:5s}  {cm[i,0]:>6,}  {cm[i,1]:>6,}  {cm[i,2]:>6,}")


# ============================================================
# 8. BACKTEST DE PnL EN TEST
# ============================================================

def simulate_pnl(actions, prices):
    """Simula PnL con notional fijo, sin apalancamiento."""
    equity = INITIAL_CAPITAL
    position = 0
    entry_price = None
    n_trades = 0
    n_wins = 0
    total_fees = 0.0
    equity_curve = np.zeros(len(prices))

    for t in range(len(prices)):
        a = actions[t]
        price = prices[t]

        desired = position
        if a == "BUY":
            desired = +1
        elif a == "SELL":
            desired = -1

        if desired != position:
            if position != 0:
                pct = (price - entry_price) / entry_price
                gross = position * pct * POSITION_SIZE
                fee = 2 * FEE_TAKER * POSITION_SIZE
                net = gross - fee
                equity += net
                n_trades += 1
                if net > 0:
                    n_wins += 1
                total_fees += fee
            if desired != 0:
                entry_price = price
            position = desired

        equity_curve[t] = equity

    if position != 0:
        pct = (prices[-1] - entry_price) / entry_price
        gross = position * pct * POSITION_SIZE
        fee = 2 * FEE_TAKER * POSITION_SIZE
        net = gross - fee
        equity += net
        n_trades += 1
        if net > 0:
            n_wins += 1
        total_fees += fee
        equity_curve[-1] = equity

    return {
        "final_equity": equity,
        "pnl": equity - INITIAL_CAPITAL,
        "n_trades": n_trades,
        "win_rate": (n_wins / n_trades * 100) if n_trades > 0 else 0,
        "fees": total_fees,
        "equity_curve": equity_curve,
    }

print("\n" + "="*60)
print("BACKTEST DE PnL EN TEST")
print("="*60)

prices_test = test_df["close"].values
expert_actions_test = test_df["action_expert"].values

exp_res = simulate_pnl(expert_actions_test, prices_test)
print(f"\n[EXPERTO - TECHO TEORICO]")
print(f"  PnL: ${exp_res['pnl']:+,.2f}  Trades: {exp_res['n_trades']:,}  "
      f"WinRate: {exp_res['win_rate']:.2f}%  Fees: ${exp_res['fees']:,.2f}")

hold_actions = np.array(["HOLD"] * len(prices_test))
hold_res = simulate_pnl(hold_actions, prices_test)
print(f"\n[BASELINE - SIEMPRE HOLD]")
print(f"  PnL: ${hold_res['pnl']:+.2f}  Trades: {hold_res['n_trades']}")

print(f"\n[MODELO]")
print(f"  Periodo test: {(test_df['timestamp'].iloc[-1] - test_df['timestamp'].iloc[0]).days} dias")
print()
print(f"  {'Umbral':>8} {'Trades':>8} {'WinRate':>9} {'Fees':>10} {'PnL':>12} {'%Experto':>10}")
print(f"  {'-'*8} {'-'*8} {'-'*9} {'-'*10} {'-'*12} {'-'*10}")

results_by_threshold = {}
for thr in CONF_THRESHOLDS:
    if thr == 0.0:
        model_actions = np.array([INV_MAP[p] for p in preds_test])
    else:
        max_probs = probs_test.max(axis=1)
        chosen = preds_test.copy()
        chosen[max_probs < thr] = LABEL_MAP["HOLD"]
        model_actions = np.array([INV_MAP[p] for p in chosen])

    res = simulate_pnl(model_actions, prices_test)
    pct_of_expert = (res["pnl"] / exp_res["pnl"] * 100) if exp_res["pnl"] > 0 else 0
    results_by_threshold[thr] = res
    print(f"  {thr:>8.2f} {res['n_trades']:>8,} {res['win_rate']:>8.2f}% "
          f"${res['fees']:>9,.2f} ${res['pnl']:>+11,.2f} {pct_of_expert:>9.2f}%")


# ============================================================
# 9. PLOTS
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(history["train_loss"], label="train")
axes[0].plot(history["val_loss"], label="val")
axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(history["train_acc"], label="train")
axes[1].plot(history["val_acc"], label="val")
axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.png", dpi=110)
print(f"\nPlot guardado: training_curves.png")

best_thr = max(results_by_threshold, key=lambda t: results_by_threshold[t]["pnl"])
best_res = results_by_threshold[best_thr]

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df["timestamp"], exp_res["equity_curve"],
        label=f"Experto (techo) ${exp_res['pnl']:+,.0f}", color="green", linewidth=1)
ax.plot(test_df["timestamp"], best_res["equity_curve"],
        label=f"Modelo thr={best_thr} ${best_res['pnl']:+,.0f}", color="blue", linewidth=1)
ax.axhline(INITIAL_CAPITAL, color="black", linestyle="--", alpha=0.5)
ax.set_title("Equity en TEST: experto vs modelo")
ax.set_ylabel("Equity (USD)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "equity_test.png", dpi=110)
print(f"Plot guardado: equity_test.png")


# ============================================================
# 10. GUARDADO DE ARTIFACTS
# ============================================================

torch.save({
    "state_dict": model.state_dict(),
    "feature_cols": feature_cols,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "clip_lo": lo.tolist(),
    "clip_hi": hi.tolist(),
    "medians": medians.tolist(),
    "label_map": LABEL_MAP,
    "config": {
        "hidden_1": HIDDEN_1,
        "hidden_2": HIDDEN_2,
        "dropout": DROPOUT,
    },
}, OUT_DIR / "model.pt")
print(f"Modelo guardado: model.pt")

# Resumen JSON
summary = {
    "test_accuracy": float(acc),
    "test_f1_macro": float(f1_macro),
    "expert_pnl": float(exp_res["pnl"]),
    "expert_trades": int(exp_res["n_trades"]),
    "expert_winrate": float(exp_res["win_rate"]),
    "best_threshold": float(best_thr),
    "best_model_pnl": float(best_res["pnl"]),
    "best_model_trades": int(best_res["n_trades"]),
    "best_model_winrate": float(best_res["win_rate"]),
    "pct_of_expert": float(best_res["pnl"] / exp_res["pnl"] * 100) if exp_res["pnl"] > 0 else 0.0,
    "hold_baseline_pnl": float(hold_res["pnl"]),
}
with open(OUT_DIR / "training_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"Resumen guardado: training_summary.json")

print("\nListo.")
