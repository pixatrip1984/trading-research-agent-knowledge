"""
F1 de v8: triple-barrier vol-adjusted + MLP simple.

Objetivo:
  - aislar si el cambio de etiquetado ya mejora la frontera de trading
  - mantener arquitectura deliberadamente simple (MLP por vela)
  - dejar artefactos reutilizables para F2/F3
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from iteracion8f1_common import (
    DEVICE,
    LABEL_BUY,
    LABEL_HOLD,
    LABEL_NAMES,
    LABEL_SELL,
    RECENT_DAYS,
    TRAIN_END,
    VAL_END,
    SimpleStandardScaler,
    TripleBarrierMLP,
    build_f1_frame,
    macro_f1_from_preds,
    make_actions_from_probs,
    maybe_limit,
    predict_probs,
    selection_value,
    sweep_thresholds,
    simulate_pnl,
)


BASE_DIR = Path(__file__).parent
RUN_NAME = os.getenv("RUN_NAME", "v8f1_tb_mlp")
OUT_DIR = BASE_DIR / "imitation_results" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_START = os.getenv("DATA_START", "2022-01-01")
VOL_LOOKBACK = int(os.getenv("VOL_LOOKBACK", "288"))
TIMEOUT_BARS = int(os.getenv("TIMEOUT_BARS", "24"))
TP_MULT = float(os.getenv("TP_MULT", "2.0"))
SL_MULT = float(os.getenv("SL_MULT", "1.5"))
SIGMA_FLOOR = float(os.getenv("SIGMA_FLOOR", "0.0015"))
SIGMA_CAP = float(os.getenv("SIGMA_CAP", "0.0120"))

H1 = int(os.getenv("H1", "128"))
H2 = int(os.getenv("H2", "64"))
DROPOUT = float(os.getenv("DROPOUT", "0.10"))
EPOCHS = int(os.getenv("EPOCHS", "12"))
BS = int(os.getenv("BS", "512"))
LR = float(os.getenv("LR", "1e-3"))
WD = float(os.getenv("WD", "1e-5"))
RECENCY_LAMBDA = float(os.getenv("RECENCY_LAMBDA", "1.0"))
CLASS_BALANCE_POWER = float(os.getenv("CLASS_BALANCE_POWER", "0.50"))
HOLD_WEIGHT_MULT = float(os.getenv("HOLD_WEIGHT_MULT", "1.00"))
PRINT_EVERY = int(os.getenv("PRINT_EVERY", "1"))

THR_FROM = float(os.getenv("THR_FROM", "0.40"))
THR_TO = float(os.getenv("THR_TO", "0.85"))
THR_STEP = float(os.getenv("THR_STEP", "0.05"))
MIN_VAL_TRADES = int(os.getenv("MIN_VAL_TRADES", "20"))

LIMIT_TRAIN = int(os.getenv("LIMIT_TRAIN", "0"))
LIMIT_VAL = int(os.getenv("LIMIT_VAL", "0"))
LIMIT_TEST = int(os.getenv("LIMIT_TEST", "0"))

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE}")


class F1Dataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.w = torch.tensor(w, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.w[idx]


cfg = {
    "data_start": DATA_START,
    "vol_lookback": VOL_LOOKBACK,
    "timeout_bars": TIMEOUT_BARS,
    "tp_mult": TP_MULT,
    "sl_mult": SL_MULT,
    "sigma_floor": SIGMA_FLOOR,
    "sigma_cap": SIGMA_CAP,
}

print(f"\nConstruyendo frame F1 desde {DATA_START}...")
frame, FEATURE_COLS = build_f1_frame(DATA_START, cfg)
ts = pd.to_datetime(frame["timestamp"])
recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)

train_frame = maybe_limit(frame[ts <= TRAIN_END].reset_index(drop=True), LIMIT_TRAIN)
val_frame = maybe_limit(frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True), LIMIT_VAL)
test_frame = maybe_limit(frame[ts > VAL_END].reset_index(drop=True), LIMIT_TEST)
recent_frame = frame[ts >= recent_start].reset_index(drop=True)

print(
    f"Split F1: Train={len(train_frame):,} Val={len(val_frame):,} Test={len(test_frame):,} Recent={len(recent_frame):,}"
)

for split_name, split_df in [("train", train_frame), ("val", val_frame), ("test", test_frame), ("recent", recent_frame)]:
    counts = split_df["tb_label"].value_counts().sort_index()
    print(
        f"  {split_name:>6}: "
        + " | ".join(f"{LABEL_NAMES.get(cls, cls)}={int(counts.get(cls, 0)):,}" for cls in [LABEL_SELL, LABEL_HOLD, LABEL_BUY])
    )

scaler = SimpleStandardScaler()
X_train = scaler.fit_transform(train_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_val = scaler.transform(val_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_test = scaler.transform(test_frame[FEATURE_COLS].to_numpy(dtype=np.float32))
X_recent = scaler.transform(recent_frame[FEATURE_COLS].to_numpy(dtype=np.float32))

y_train = train_frame["tb_label"].to_numpy(dtype=np.int64)
y_val = val_frame["tb_label"].to_numpy(dtype=np.int64)
y_test = test_frame["tb_label"].to_numpy(dtype=np.int64)
y_recent = recent_frame["tb_label"].to_numpy(dtype=np.int64)

counts = np.bincount(y_train, minlength=3).astype(np.float32)
class_weights = np.power(counts.sum() / np.maximum(counts, 1.0), CLASS_BALANCE_POWER)
class_weights = class_weights / class_weights.mean()
class_weights[LABEL_HOLD] *= HOLD_WEIGHT_MULT
sample_weights = class_weights[y_train]
if RECENCY_LAMBDA > 0.0 and len(sample_weights) > 1:
    sample_weights = sample_weights * (1.0 + RECENCY_LAMBDA * np.linspace(0.0, 1.0, len(sample_weights), dtype=np.float32))

print(
    "Class weights: "
    + " | ".join(f"{LABEL_NAMES[i]}={class_weights[i]:.3f}" for i in range(3))
)

train_ds = F1Dataset(X_train, y_train, sample_weights.astype(np.float32))
train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True, num_workers=0)

model = TripleBarrierMLP(len(FEATURE_COLS), H1, H2, DROPOUT).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
thresholds = [round(x, 3) for x in np.arange(THR_FROM, THR_TO + 1e-9, THR_STEP)]

best_state = None
best_metric = -1e18
best_buy_thr = thresholds[0]
best_sell_thr = thresholds[0]
best_summary = None

for ep in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_n = 0
    for xb, yb, wb in train_dl:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        wb = wb.to(DEVICE)
        logits = model(xb)
        loss_raw = F.cross_entropy(logits, yb, reduction="none")
        loss = (loss_raw * wb).sum() / wb.sum().clamp_min(1e-6)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(xb)
        total_n += len(xb)

    probs_val = predict_probs(model, X_val)
    val_macro_f1 = macro_f1_from_preds(y_val, probs_val.argmax(axis=1))
    sweep_val = sweep_thresholds(probs_val, val_frame["close"].to_numpy(), thresholds)

    ep_best_metric = -1e18
    ep_best_buy = thresholds[0]
    ep_best_sell = thresholds[0]
    ep_best_val = None
    ep_best_test = None
    ep_best_recent = None
    probs_test = None
    probs_recent = None

    for buy_thr, sell_thr, val_res in sweep_val:
        metric = selection_value(val_res, MIN_VAL_TRADES)
        if metric > ep_best_metric:
            if probs_test is None:
                probs_test = predict_probs(model, X_test)
                probs_recent = predict_probs(model, X_recent)
            ep_best_metric = metric
            ep_best_buy = buy_thr
            ep_best_sell = sell_thr
            ep_best_val = val_res
            ep_best_test = simulate_pnl(make_actions_from_probs(probs_test, buy_thr, sell_thr), test_frame["close"].to_numpy())
            ep_best_recent = simulate_pnl(make_actions_from_probs(probs_recent, buy_thr, sell_thr), recent_frame["close"].to_numpy())

    if ep_best_metric > best_metric:
        best_metric = ep_best_metric
        best_buy_thr = ep_best_buy
        best_sell_thr = ep_best_sell
        best_state = copy.deepcopy(model.state_dict())
        best_summary = {
            "val": ep_best_val,
            "test": ep_best_test,
            "recent": ep_best_recent,
            "val_macro_f1": val_macro_f1,
        }

    if ep == 1 or ep % PRINT_EVERY == 0 or ep == EPOCHS:
        print(
            f"ep{ep:03d} loss={total_loss / max(total_n,1):.4f} "
            f"val_f1={val_macro_f1:.4f} best_thr=({ep_best_buy:.3f},{ep_best_sell:.3f}) "
            f"val_metric={ep_best_metric:.3f}"
        )

if best_state is None or best_summary is None:
    raise RuntimeError("No se pudo seleccionar un checkpoint válido en F1.")

model.load_state_dict(best_state)
probs_val = predict_probs(model, X_val)
probs_test = predict_probs(model, X_test)
probs_recent = predict_probs(model, X_recent)
pred_val = probs_val.argmax(axis=1)
pred_test = probs_test.argmax(axis=1)
pred_recent = probs_recent.argmax(axis=1)

summary = {
    "version": RUN_NAME,
    "best_buy_thr": float(best_buy_thr),
    "best_sell_thr": float(best_sell_thr),
    "feature_cols": FEATURE_COLS,
    "config": {
        **cfg,
        "h1": H1,
        "h2": H2,
        "dropout": DROPOUT,
        "recency_lambda": RECENCY_LAMBDA,
        "class_balance_power": CLASS_BALANCE_POWER,
        "hold_weight_mult": HOLD_WEIGHT_MULT,
    },
    "label_stats": {
        "train": {LABEL_NAMES[i]: int(np.sum(y_train == i)) for i in range(3)},
        "val": {LABEL_NAMES[i]: int(np.sum(y_val == i)) for i in range(3)},
        "test": {LABEL_NAMES[i]: int(np.sum(y_test == i)) for i in range(3)},
        "recent": {LABEL_NAMES[i]: int(np.sum(y_recent == i)) for i in range(3)},
    },
    "sigma_stats": {
        "train_mean": float(train_frame["tb_sigma_pct"].mean()),
        "train_median": float(train_frame["tb_sigma_pct"].median()),
        "val_mean": float(val_frame["tb_sigma_pct"].mean()),
        "test_mean": float(test_frame["tb_sigma_pct"].mean()),
    },
    "val_macro_f1": float(macro_f1_from_preds(y_val, pred_val)),
    "test_macro_f1": float(macro_f1_from_preds(y_test, pred_test)),
    "recent_macro_f1": float(macro_f1_from_preds(y_recent, pred_recent)),
    "val": best_summary["val"],
    "test": best_summary["test"],
    "recent": best_summary["recent"],
}

with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

torch.save(
    {
        "state_dict": best_state,
        "feature_cols": FEATURE_COLS,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "best_buy_thr": best_buy_thr,
        "best_sell_thr": best_sell_thr,
        "config": summary["config"],
        "label_stats": summary["label_stats"],
    },
    OUT_DIR / "model_final.pt",
)

print("\n" + "=" * 72)
print(f"EVALUACION FINAL {RUN_NAME}")
print("=" * 72)
print(
    f"{'Modelo':<18} {'ThrB':>6} {'ThrS':>6} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}"
)
print("-" * 92)
print(
    f"{RUN_NAME:<18} {best_buy_thr:>6.3f} {best_sell_thr:>6.3f} "
    f"${best_summary['test']['pnl']:>+8.2f} {best_summary['test']['n_trades']:>6} {best_summary['test']['win_rate']:>7.1f}% "
    f"${best_summary['recent']['pnl']:>+8.2f} {best_summary['recent']['n_trades']:>6}"
)
print(
    f"MacroF1  val={summary['val_macro_f1']:.4f} test={summary['test_macro_f1']:.4f} recent={summary['recent_macro_f1']:.4f}"
)
