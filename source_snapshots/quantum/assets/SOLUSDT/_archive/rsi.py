"""
Análisis RSI con regla RSI-1 (umbral fijo) para SOLUSDT 5min.
Misma metodología que Bollinger v2:
- Filtrado de extremos relevantes con varios theta.
- Búsqueda en grid con varias tolerancias Delta.
- Baseline trivial como vara de medir.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

CSV_PATH = "SOLUSDT_5min_full.csv"
OUT_DIR  = Path("rsi_results")
OUT_DIR.mkdir(exist_ok=True)

P_GRID = [5, 7, 9, 11, 14, 17, 21, 25, 30, 40, 50, 75]
U_UP_GRID = [60, 65, 70, 75, 80, 85, 90]
# u_down = 100 - u_up (simetría)

DELTAS = [0, 1, 3]
THETAS = [0.0, 0.005, 0.01, 0.02]
N_FORWARD = 12

TRAIN_FRAC = 0.80


# ============================================================
# 2. CARGA
# ============================================================

print("Cargando CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df["is_max_raw"] = (df["type"] == "max").astype(int)
df["is_min_raw"] = (df["type"] == "min").astype(int)
print(f"Velas: {len(df):,}")
print(f"Maxes crudos: {df['is_max_raw'].sum():,}  | Mins crudos: {df['is_min_raw'].sum():,}")


# ============================================================
# 3. FILTRADO DE EXTREMOS (idéntico a Bollinger v2)
# ============================================================

def filter_extremes(df_local, theta, n_fwd):
    close = df_local["close"].to_numpy()
    high  = df_local["high"].to_numpy()
    low   = df_local["low"].to_numpy()
    is_max = df_local["is_max_raw"].to_numpy().astype(bool)
    is_min = df_local["is_min_raw"].to_numpy().astype(bool)
    N = len(df_local)

    if theta == 0.0:
        return is_max.copy(), is_min.copy()

    max_filt = np.zeros(N, dtype=bool)
    min_filt = np.zeros(N, dtype=bool)
    for t in np.where(is_max)[0]:
        end = min(N, t + 1 + n_fwd)
        if end <= t + 1: continue
        if (close[t] - low[t+1:end].min()) / close[t] >= theta:
            max_filt[t] = True
    for t in np.where(is_min)[0]:
        end = min(N, t + 1 + n_fwd)
        if end <= t + 1: continue
        if (high[t+1:end].max() - close[t]) / close[t] >= theta:
            min_filt[t] = True
    return max_filt, min_filt


print("\nFiltrando extremos...")
for theta in THETAS:
    mx, mn = filter_extremes(df, theta, N_FORWARD)
    tag = f"{int(theta*1000):03d}"
    df[f"is_max_{tag}"] = mx.astype(int)
    df[f"is_min_{tag}"] = mn.astype(int)
    print(f"  theta={theta*100:.1f}%  ->  max={mx.sum():,}  min={mn.sum():,}")

split_idx = int(len(df) * TRAIN_FRAC)
df_train = df.iloc[:split_idx].copy().reset_index(drop=True)
df_test  = df.iloc[split_idx:].copy().reset_index(drop=True)
print(f"\nTrain: {len(df_train):,}  | Test: {len(df_test):,}")


# ============================================================
# 4. CÁLCULO DEL RSI (Wilder)
# ============================================================

def compute_rsi(close: pd.Series, p: int) -> pd.Series:
    """RSI clásico de Wilder con suavizado exponencial (alpha = 1/p)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Suavizado de Wilder = EMA con alpha = 1/p
    avg_gain = gain.ewm(alpha=1.0/p, adjust=False, min_periods=p).mean()
    avg_loss = loss.ewm(alpha=1.0/p, adjust=False, min_periods=p).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)  # neutral en velas iniciales


# ============================================================
# 5. REGLA DE DETECCIÓN RSI-1 (umbral fijo)
# ============================================================

def detect_events_rsi1(df_local, p, u_up):
    """
    Máximo: RSI[t] >= u_up
    Mínimo: RSI[t] <= 100 - u_up
    """
    rsi = compute_rsi(df_local["close"], p)
    u_down = 100 - u_up
    det_max = (rsi >= u_up).fillna(False).to_numpy()
    det_min = (rsi <= u_down).fillna(False).to_numpy()
    return det_max, det_min


# ============================================================
# 6. SUPRESIÓN, MÉTRICA, BASELINE (idéntico a v2)
# ============================================================

def suppress_consecutive(detections, window):
    suppressed = np.zeros_like(detections, dtype=bool)
    last_kept = -10**9
    for i in np.where(detections)[0]:
        if i - last_kept > window:
            suppressed[i] = True
            last_kept = i
    return suppressed


def evaluate(detections, truth, delta):
    det_idx = np.where(detections)[0]
    truth_idx = np.where(truth)[0]
    if len(det_idx) == 0 or len(truth_idx) == 0:
        return 0.0, 0.0, 0.0, len(det_idx), 0
    pos = np.searchsorted(truth_idx, det_idx)
    tp_mask = np.zeros(len(det_idx), dtype=bool)
    for j, i_det in enumerate(det_idx):
        lo = max(0, pos[j] - 1); hi = min(len(truth_idx), pos[j] + 1)
        candidates = truth_idx[lo:hi+1]
        if np.any(np.abs(candidates - i_det) <= delta):
            tp_mask[j] = True
    tp = int(tp_mask.sum())
    fp = len(det_idx) - tp
    pos2 = np.searchsorted(det_idx, truth_idx)
    recovered = 0
    for j, i_tru in enumerate(truth_idx):
        lo = max(0, pos2[j] - 1); hi = min(len(det_idx), pos2[j] + 1)
        candidates = det_idx[lo:hi+1]
        if np.any(np.abs(candidates - i_tru) <= delta):
            recovered += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = recovered / len(truth_idx)
    f1 = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0.0
    return precision, recall, f1, len(det_idx), tp


def trivial_baseline(truth, delta):
    det = np.ones(len(truth), dtype=bool)
    return evaluate(det, truth.astype(bool), delta)


# ============================================================
# 7. BÚSQUEDA EN GRID
# ============================================================

def grid_search(df_local, target, theta_tag, delta):
    truth = df_local[f"is_{target}_{theta_tag}"].to_numpy().astype(bool)
    if truth.sum() == 0:
        return None
    rows = []
    for p in P_GRID:
        for u_up in U_UP_GRID:
            det_max, det_min = detect_events_rsi1(df_local, p, u_up)
            det = det_max if target == "max" else det_min
            det = suppress_consecutive(det, window=delta if delta > 0 else 1)
            prec, rec, f1, n_det, tp = evaluate(det, truth, delta)
            rows.append({"p": p, "u_up": u_up, "u_down": 100-u_up,
                         "precision": prec, "recall": rec, "f1": f1,
                         "n_detections": n_det, "tp": tp})
    return pd.DataFrame(rows)


# ============================================================
# 8. EJECUCIÓN
# ============================================================

summary_rows = []

for theta in THETAS:
    tag = f"{int(theta*1000):03d}"
    n_max = df_train[f"is_max_{tag}"].sum()
    n_min = df_train[f"is_min_{tag}"].sum()
    print(f"\n{'='*60}")
    print(f"THETA = {theta*100:.1f}%  ->  maxes_train={n_max:,}  mins_train={n_min:,}")
    print('='*60)
    if n_max == 0 or n_min == 0: continue

    for delta in DELTAS:
        truth_max = df_train[f"is_max_{tag}"].to_numpy().astype(bool)
        truth_min = df_train[f"is_min_{tag}"].to_numpy().astype(bool)
        b_max = trivial_baseline(truth_max, delta)
        b_min = trivial_baseline(truth_min, delta)
        print(f"\n  Delta={delta}")
        print(f"    Baseline MAX: F1={b_max[2]:.4f}  | Baseline MIN: F1={b_min[2]:.4f}")

        for target in ["max", "min"]:
            res = grid_search(df_train, target, tag, delta)
            if res is None: continue
            best = res.loc[res["f1"].idxmax()]
            base_f1 = b_max[2] if target == "max" else b_min[2]
            lift = best["f1"] - base_f1
            print(f"    BEST {target.upper()}: p={int(best['p'])}  u_up={int(best['u_up'])}  "
                  f"F1={best['f1']:.4f}  (baseline={base_f1:.4f}  lift={lift:+.4f})  "
                  f"P={best['precision']:.3f}  R={best['recall']:.3f}  det={int(best['n_detections']):,}")

            test_truth = df_test[f"is_{target}_{tag}"].to_numpy().astype(bool)
            det_mx, det_mn = detect_events_rsi1(df_test, int(best["p"]), int(best["u_up"]))
            det = det_mx if target == "max" else det_mn
            det = suppress_consecutive(det, window=delta if delta > 0 else 1)
            t_prec, t_rec, t_f1, t_ndet, t_tp = evaluate(det, test_truth, delta)
            t_base = trivial_baseline(test_truth, delta)
            print(f"      TEST: F1={t_f1:.4f}  (baseline_test={t_base[2]:.4f}  "
                  f"lift={t_f1-t_base[2]:+.4f})  P={t_prec:.3f}  R={t_rec:.3f}")

            summary_rows.append({
                "theta_pct": theta*100, "delta": delta, "target": target,
                "p_opt": int(best["p"]), "u_up_opt": int(best["u_up"]),
                "f1_train": best["f1"], "f1_baseline_train": base_f1,
                "lift_train": lift,
                "f1_test": t_f1, "f1_baseline_test": t_base[2],
                "lift_test": t_f1 - t_base[2],
                "precision_test": t_prec, "recall_test": t_rec,
                "n_detections_test": t_ndet,
            })
            res.to_csv(OUT_DIR / f"grid_{target}_theta{tag}_delta{delta}.csv", index=False)


# ============================================================
# 9. RESUMEN Y VISUALIZACIÓN
# ============================================================

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT_DIR / "summary.csv", index=False)
print("\n\n" + "="*60)
print("RESUMEN FINAL (ordenado por lift_test)")
print("="*60)
print(summary.sort_values("lift_test", ascending=False).to_string(index=False))

# Heatmap lift_test vs (theta, delta)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, target in zip(axes, ["max", "min"]):
    sub = summary[summary["target"] == target]
    pivot = sub.pivot(index="theta_pct", columns="delta", values="lift_test")
    im = ax.imshow(pivot.values, aspect="auto", origin="lower",
                   cmap="RdYlGn", vmin=-0.3, vmax=0.3)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{t:.1f}%" for t in pivot.index])
    ax.set_xlabel("Delta")
    ax.set_ylabel("Theta")
    ax.set_title(f"Lift sobre baseline en TEST - {target.upper()}")
    plt.colorbar(im, ax=ax, label="lift")
    for yi in range(pivot.shape[0]):
        for xi in range(pivot.shape[1]):
            v = pivot.values[yi, xi]
            ax.text(xi, yi, f"{v:+.3f}", ha="center", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / "lift_summary.png", dpi=120)
print(f"\nVisualización guardada en {OUT_DIR/'lift_summary.png'}")
print("Listo.")
