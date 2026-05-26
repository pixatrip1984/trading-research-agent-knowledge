"""
Análisis de delta (volumen agresivo neto) para SOLUSDT 5min.
Cuatro variantes en un solo experimento:
  A1: ratio delta/volume con umbral fijo
  A2: ratio delta/volume con cruce desde extremo
  B1: z-score rolling del delta con umbral fijo
  B2: z-score rolling del delta con cruce desde extremo

Misma metodología que iteraciones anteriores.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

CSV_PATH = "SOLUSDT_5min_full.csv"
OUT_DIR  = Path("delta_results")
OUT_DIR.mkdir(exist_ok=True)

# Grid Opción A (ratio)
U_GRID_A = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]

# Grid Opción B (z-score)
P_GRID_B = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200]
K_GRID_B = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5]

DELTAS = [0, 1, 3]
THETAS = [0.0, 0.005, 0.01, 0.02]
N_FORWARD = 12
TRAIN_FRAC = 0.80


# ============================================================
# 2. CARGA Y FILTRADO
# ============================================================

print("Cargando CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df["is_max_raw"] = (df["type"] == "max").astype(int)
df["is_min_raw"] = (df["type"] == "min").astype(int)
print(f"Velas: {len(df):,}")
print(f"Maxes crudos: {df['is_max_raw'].sum():,}  | Mins crudos: {df['is_min_raw'].sum():,}")

# Sanity check delta
print(f"\nSanity check delta:")
print(f"  rango: [{df['delta'].min():.2f}, {df['delta'].max():.2f}]")
print(f"  media: {df['delta'].mean():.2f}  | std: {df['delta'].std():.2f}")
print(f"  velas con volume==0: {(df['volume']==0).sum():,}")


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
# 3. INDICADORES (cálculo)
# ============================================================

def compute_ratio(df_local):
    """Opción A: ratio = delta / volume, en [-1, +1]. Maneja volume=0."""
    vol = df_local["volume"].replace(0, np.nan)
    ratio = df_local["delta"] / vol
    return ratio.fillna(0.0)  # vela vacía = sin información = neutral

def compute_zscore(df_local, p):
    """Opción B: z-score rolling de delta con ventana p."""
    delta = df_local["delta"]
    mu = delta.rolling(window=p, min_periods=p).mean()
    sd = delta.rolling(window=p, min_periods=p).std(ddof=0)
    z = (delta - mu) / sd.replace(0, np.nan)
    return z.fillna(0.0)


# ============================================================
# 4. REGLAS DE DETECCIÓN
# ============================================================

def detect_A1(df_local, u):
    """Ratio fijo. Max: ratio >= u (compra agresiva = posible giro bajista).
       Min: ratio <= -u (venta agresiva = posible giro alcista)."""
    ratio = compute_ratio(df_local)
    det_max = (ratio >= u).fillna(False).to_numpy()
    det_min = (ratio <= -u).fillna(False).to_numpy()
    return det_max, det_min

def detect_A2(df_local, u):
    """Ratio cruce desde extremo."""
    ratio = compute_ratio(df_local)
    rp = ratio.shift(1)
    cond_max = (rp >= u) & (ratio < u)
    cond_min = (rp <= -u) & (ratio > -u)
    return cond_max.fillna(False).to_numpy(), cond_min.fillna(False).to_numpy()

def detect_B1(df_local, p, k):
    """Z-score umbral fijo."""
    z = compute_zscore(df_local, p)
    det_max = (z >= k).fillna(False).to_numpy()
    det_min = (z <= -k).fillna(False).to_numpy()
    return det_max, det_min

def detect_B2(df_local, p, k):
    """Z-score cruce desde extremo."""
    z = compute_zscore(df_local, p)
    zp = z.shift(1)
    cond_max = (zp >= k) & (z < k)
    cond_min = (zp <= -k) & (z > -k)
    return cond_max.fillna(False).to_numpy(), cond_min.fillna(False).to_numpy()


# ============================================================
# 5. SUPRESIÓN, MÉTRICA, BASELINE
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
# 6. BÚSQUEDA EN GRID (parametrizada por variante)
# ============================================================

def grid_search_A(df_local, target, theta_tag, delta, variant):
    """variant in {'A1', 'A2'}."""
    truth = df_local[f"is_{target}_{theta_tag}"].to_numpy().astype(bool)
    if truth.sum() == 0: return None
    detect_fn = detect_A1 if variant == "A1" else detect_A2
    rows = []
    for u in U_GRID_A:
        det_max, det_min = detect_fn(df_local, u)
        det = det_max if target == "max" else det_min
        det = suppress_consecutive(det, window=delta if delta > 0 else 1)
        prec, rec, f1, n_det, tp = evaluate(det, truth, delta)
        rows.append({"u": u, "precision": prec, "recall": rec, "f1": f1,
                     "n_detections": n_det, "tp": tp})
    return pd.DataFrame(rows)

def grid_search_B(df_local, target, theta_tag, delta, variant):
    """variant in {'B1', 'B2'}."""
    truth = df_local[f"is_{target}_{theta_tag}"].to_numpy().astype(bool)
    if truth.sum() == 0: return None
    detect_fn = detect_B1 if variant == "B1" else detect_B2
    rows = []
    for p in P_GRID_B:
        for k in K_GRID_B:
            det_max, det_min = detect_fn(df_local, p, k)
            det = det_max if target == "max" else det_min
            det = suppress_consecutive(det, window=delta if delta > 0 else 1)
            prec, rec, f1, n_det, tp = evaluate(det, truth, delta)
            rows.append({"p": p, "k": k, "precision": prec, "recall": rec,
                         "f1": f1, "n_detections": n_det, "tp": tp})
    return pd.DataFrame(rows)


# ============================================================
# 7. EJECUCIÓN
# ============================================================

summary_rows = []
VARIANTS = ["A1", "A2", "B1", "B2"]

for variant in VARIANTS:
    print(f"\n\n{'#'*60}")
    print(f"# VARIANTE {variant}")
    print('#'*60)
    grid_fn = grid_search_A if variant.startswith("A") else grid_search_B
    detect_fn = {"A1": detect_A1, "A2": detect_A2,
                 "B1": detect_B1, "B2": detect_B2}[variant]

    for theta in THETAS:
        tag = f"{int(theta*1000):03d}"
        n_max = df_train[f"is_max_{tag}"].sum()
        n_min = df_train[f"is_min_{tag}"].sum()
        print(f"\n--- theta={theta*100:.1f}%  (max={n_max:,}, min={n_min:,}) ---")
        if n_max == 0 or n_min == 0: continue

        for delta in DELTAS:
            truth_max = df_train[f"is_max_{tag}"].to_numpy().astype(bool)
            truth_min = df_train[f"is_min_{tag}"].to_numpy().astype(bool)
            b_max = trivial_baseline(truth_max, delta)
            b_min = trivial_baseline(truth_min, delta)

            for target in ["max", "min"]:
                res = grid_fn(df_train, target, tag, delta, variant)
                if res is None: continue
                best = res.loc[res["f1"].idxmax()]
                base_f1 = b_max[2] if target == "max" else b_min[2]
                lift = best["f1"] - base_f1

                # Test
                test_truth = df_test[f"is_{target}_{tag}"].to_numpy().astype(bool)
                if variant.startswith("A"):
                    det_mx, det_mn = detect_fn(df_test, best["u"])
                else:
                    det_mx, det_mn = detect_fn(df_test, int(best["p"]), best["k"])
                det = det_mx if target == "max" else det_mn
                det = suppress_consecutive(det, window=delta if delta > 0 else 1)
                t_prec, t_rec, t_f1, t_ndet, _ = evaluate(det, test_truth, delta)
                t_base = trivial_baseline(test_truth, delta)

                row = {
                    "variant": variant, "theta_pct": theta*100, "delta": delta, "target": target,
                    "f1_train": best["f1"], "f1_baseline_train": base_f1, "lift_train": lift,
                    "f1_test": t_f1, "f1_baseline_test": t_base[2],
                    "lift_test": t_f1 - t_base[2],
                    "precision_test": t_prec, "recall_test": t_rec,
                    "n_detections_test": t_ndet,
                }
                if variant.startswith("A"):
                    row["u_opt"] = best["u"]
                    row["p_opt"] = None; row["k_opt"] = None
                    desc = f"u={best['u']:.2f}"
                else:
                    row["p_opt"] = int(best["p"]); row["k_opt"] = best["k"]
                    row["u_opt"] = None
                    desc = f"p={int(best['p'])} k={best['k']:.2f}"
                summary_rows.append(row)

                print(f"  d={delta} {target.upper():3s} {desc:18s} "
                      f"F1_tr={best['f1']:.3f} (b={base_f1:.3f} L={lift:+.3f}) "
                      f"| F1_te={t_f1:.3f} (b={t_base[2]:.3f} L={t_f1-t_base[2]:+.3f}) "
                      f"P={t_prec:.2f} R={t_rec:.2f}")


# ============================================================
# 8. RESUMEN GLOBAL
# ============================================================

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT_DIR / "summary.csv", index=False)

print("\n\n" + "="*70)
print("TOP 15 POR LIFT_TEST (todas las variantes)")
print("="*70)
top = summary.sort_values("lift_test", ascending=False).head(15)
cols = ["variant", "theta_pct", "delta", "target",
        "u_opt", "p_opt", "k_opt",
        "f1_test", "lift_test", "precision_test", "recall_test"]
print(top[cols].to_string(index=False))

print("\n\n" + "="*70)
print("MEJOR LIFT_TEST POR VARIANTE")
print("="*70)
for v in VARIANTS:
    sub = summary[summary["variant"] == v]
    if len(sub) == 0: continue
    best = sub.loc[sub["lift_test"].idxmax()]
    print(f"  {v}: lift={best['lift_test']:+.4f}  "
          f"theta={best['theta_pct']:.1f}%  delta={int(best['delta'])}  "
          f"target={best['target']}  F1_test={best['f1_test']:.4f}")


# ============================================================
# 9. VISUALIZACIÓN: heatmap por variante
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for col, variant in enumerate(VARIANTS):
    for row, target in enumerate(["max", "min"]):
        ax = axes[row, col]
        sub = summary[(summary["variant"] == variant) & (summary["target"] == target)]
        if len(sub) == 0:
            ax.axis("off"); continue
        pivot = sub.pivot(index="theta_pct", columns="delta", values="lift_test")
        im = ax.imshow(pivot.values, aspect="auto", origin="lower",
                       cmap="RdYlGn", vmin=-0.3, vmax=0.3)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{t:.1f}%" for t in pivot.index])
        ax.set_xlabel("Delta")
        ax.set_ylabel("Theta")
        ax.set_title(f"{variant} - {target.upper()}")
        for yi in range(pivot.shape[0]):
            for xi in range(pivot.shape[1]):
                v = pivot.values[yi, xi]
                ax.text(xi, yi, f"{v:+.2f}", ha="center", va="center", fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "lift_summary_all_variants.png", dpi=110)
print(f"\nVisualización guardada en {OUT_DIR/'lift_summary_all_variants.png'}")
print("Listo.")
