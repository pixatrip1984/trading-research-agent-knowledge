"""
Iteración 2a: Construccion y validacion de features.

- Carga dataset con action_expert (generado por iteracion 1).
- Construye 27 features causales (sin look-ahead).
- Normaliza con z-score causal donde aplica.
- Analisis exploratorio: NaNs, distribuciones, correlacion con etiqueta.
- Guarda dataset listo para entrenar (parquet, mas eficiente que CSV).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURACION
# ============================================================

IN_CSV   = Path("imitation_results/dataset_with_expert.csv")
OUT_DIR  = Path("imitation_results")
OUT_DIR.mkdir(exist_ok=True)

# Ventanas usadas en features
RETURN_LAGS    = [1, 3, 6, 12, 24, 48, 96, 288]
VOL_WINDOWS    = [12, 48, 288]
ZSCORE_WINDOW  = 50
RANGE_WINDOW   = 288
DELTA_CUM_WIN  = 24
DELTA_PERS_WIN = 6


# ============================================================
# 2. CARGA
# ============================================================

print("Cargando dataset con expert labels...")
df = pd.read_csv(IN_CSV, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
print(f"  Velas: {len(df):,}")
print(f"  Columnas: {list(df.columns)}")

# Verificar que tenemos las columnas necesarias
required = {"timestamp", "open", "high", "low", "close", "volume",
            "trades", "delta", "action_expert"}
missing = required - set(df.columns)
if missing:
    # Tolerancia: tal vez 'trades' o 'delta' tengan otro nombre
    print(f"  AVISO: faltan columnas {missing}")
    print(f"  Columnas disponibles: {list(df.columns)}")
    # Mapeos comunes
    rename_map = {}
    if "delta" in missing and "taker_buy_volume" in df.columns:
        # delta = taker_buy - taker_sell
        if "taker_sell_volume" in df.columns:
            df["delta"] = df["taker_buy_volume"] - df["taker_sell_volume"]
            print("  -> delta calculado desde taker_buy/sell_volume")
            missing.discard("delta")
    if "trades" in missing and "n_trades" in df.columns:
        df = df.rename(columns={"n_trades": "trades"})
        missing.discard("trades")
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")


# ============================================================
# 3. CONSTRUCCION DE FEATURES
# ============================================================

print("\nConstruyendo features...")

feats = pd.DataFrame(index=df.index)

# --- Bloque A: Returns multi-escala (8 features) ---
print("  Bloque A: returns multi-escala")
log_close = np.log(df["close"])
for k in RETURN_LAGS:
    feats[f"ret_{k}"] = log_close.diff(k)

# --- Bloque B: Volatilidad realizada (3 features) ---
print("  Bloque B: volatilidad realizada")
ret_1 = feats["ret_1"]
for w in VOL_WINDOWS:
    feats[f"vol_{w}"] = ret_1.rolling(w, min_periods=w).std()

# --- Bloque C: Volumen y actividad (5 features) ---
print("  Bloque C: volumen y actividad")
def causal_zscore(s, w):
    """Z-score con ventana causal (no incluye t+1)."""
    mean = s.rolling(w, min_periods=w).mean()
    std  = s.rolling(w, min_periods=w).std()
    return (s - mean) / std.replace(0, np.nan)

feats["vol_z50"]        = causal_zscore(df["volume"], ZSCORE_WINDOW)
feats["trades_z50"]     = causal_zscore(df["trades"], ZSCORE_WINDOW)
feats["vol_ratio_288"]  = df["volume"] / df["volume"].rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).mean()
feats["avg_trade_size"] = df["volume"] / df["trades"].replace(0, np.nan)
feats["avg_trade_z50"]  = causal_zscore(feats["avg_trade_size"], ZSCORE_WINDOW)

# --- Bloque D: Order flow / delta (4 features) ---
print("  Bloque D: order flow / delta")
feats["delta_ratio"]    = df["delta"] / df["volume"].replace(0, np.nan)
feats["delta_z50"]      = causal_zscore(df["delta"], ZSCORE_WINDOW)
delta_cum = df["delta"].rolling(DELTA_CUM_WIN, min_periods=DELTA_CUM_WIN).sum()
feats["delta_cum_z50"]  = causal_zscore(delta_cum, ZSCORE_WINDOW)
feats["delta_persist"]  = np.sign(df["delta"]).rolling(DELTA_PERS_WIN, min_periods=DELTA_PERS_WIN).sum()

# --- Bloque E: Posicion y estructura del precio (4 features) ---
print("  Bloque E: posicion y estructura")
roll_max = df["high"].rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).max()
roll_min = df["low"].rolling(RANGE_WINDOW, min_periods=RANGE_WINDOW).min()
feats["price_pos_288"]  = (df["close"] - roll_min) / (roll_max - roll_min).replace(0, np.nan)
feats["dist_max_288"]   = np.log(df["close"] / roll_max)
feats["dist_min_288"]   = np.log(df["close"] / roll_min)
candle_range = (df["high"] - df["low"]).replace(0, np.nan)
feats["body_ratio"]     = (df["close"] - df["open"]).abs() / candle_range

# --- Bloque F: Indicadores tecnicos (3 features) ---
print("  Bloque F: indicadores tecnicos")

# RSI(14)
def rsi(close, period=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

feats["rsi_14"] = rsi(df["close"], 14) / 100.0

# MACD histogram normalizado por volatilidad
ema_12 = df["close"].ewm(span=12, adjust=False).mean()
ema_26 = df["close"].ewm(span=26, adjust=False).mean()
macd = ema_12 - ema_26
signal = macd.ewm(span=9, adjust=False).mean()
macd_hist = macd - signal
# Normalizamos por precio para hacerlo escala-independiente y luego por vol
feats["macd_hist_norm"] = (macd_hist / df["close"]) / feats["vol_48"].replace(0, np.nan)

# Bollinger position
sma_20 = df["close"].rolling(20, min_periods=20).mean()
std_20 = df["close"].rolling(20, min_periods=20).std()
feats["bb_pos"] = (df["close"] - sma_20) / (2 * std_20.replace(0, np.nan))

print(f"\nTotal features construidas: {feats.shape[1]}")
print(f"Features: {list(feats.columns)}")


# ============================================================
# 4. VALIDACION DE CAUSALIDAD
# ============================================================

print("\n" + "="*60)
print("VALIDACION DE CAUSALIDAD")
print("="*60)
# Test: cualquier feature en t debe poder calcularse usando solo
# datos hasta t (inclusive). Lo verificamos haciendo un calculo
# en df[:k] y comparando con feats[k-1].

def test_causality(sample_idx=300_000):
    """Recalcula features en df[:sample_idx+1] y compara con feats[sample_idx]."""
    sub = df.iloc[:sample_idx+1].copy()

    # Recalculamos un par de features representativas
    log_close_sub = np.log(sub["close"])
    ret_24_sub = log_close_sub.diff(24).iloc[-1]
    vol_48_sub = log_close_sub.diff(1).rolling(48).std().iloc[-1]
    rsi_sub = rsi(sub["close"], 14).iloc[-1] / 100.0

    # Comparamos
    checks = [
        ("ret_24", ret_24_sub, feats["ret_24"].iloc[sample_idx]),
        ("vol_48", vol_48_sub, feats["vol_48"].iloc[sample_idx]),
        ("rsi_14", rsi_sub,    feats["rsi_14"].iloc[sample_idx]),
    ]
    for name, recalc, stored in checks:
        match = np.isclose(recalc, stored, equal_nan=True)
        status = "OK" if match else "FAIL"
        print(f"  {name:15s} recalc={recalc:.6f} stored={stored:.6f} [{status}]")

test_causality()


# ============================================================
# 5. ANALISIS DE NaNs
# ============================================================

print("\n" + "="*60)
print("ANALISIS DE NaNs")
print("="*60)

nan_counts = feats.isna().sum().sort_values(ascending=False)
print("\nNaNs por feature (top 10):")
for name, n in nan_counts.head(10).items():
    print(f"  {name:20s} {n:>6,}  ({100*n/len(feats):5.2f}%)")

# Filas completamente validas (sin NaN en ninguna feature)
valid_mask = feats.notna().all(axis=1)
n_valid = valid_mask.sum()
first_valid = valid_mask.idxmax()
print(f"\nFilas validas (sin NaN): {n_valid:,} / {len(feats):,}  ({100*n_valid/len(feats):.2f}%)")
print(f"Primera fila valida:     indice {first_valid} ({df['timestamp'].iloc[first_valid]})")
print(f"Velas perdidas (warmup): {first_valid:,}")


# ============================================================
# 6. DISTRIBUCIONES
# ============================================================

print("\n" + "="*60)
print("ESTADISTICAS DE FEATURES (en filas validas)")
print("="*60)

valid_feats = feats[valid_mask]
desc = valid_feats.describe(percentiles=[0.01, 0.5, 0.99]).T
print(desc[["mean", "std", "1%", "50%", "99%"]].round(4))


# ============================================================
# 7. CORRELACION FEATURE -> ETIQUETA
# ============================================================

print("\n" + "="*60)
print("CORRELACION FEATURE -> ETIQUETA")
print("="*60)
# Convertimos accion a numerico: BUY=+1, HOLD=0, SELL=-1
action_num = df["action_expert"].map({"BUY": 1, "HOLD": 0, "SELL": -1})
valid_action = action_num[valid_mask]

corrs = valid_feats.corrwith(valid_action).abs().sort_values(ascending=False)
print("\nTop 15 features por |correlacion| con etiqueta:")
for name, c in corrs.head(15).items():
    print(f"  {name:20s} {c:.4f}")

print("\nBottom 5 features (menos informativas linealmente):")
for name, c in corrs.tail(5).items():
    print(f"  {name:20s} {c:.4f}")

# Nota: correlacion baja NO significa inutil, porque relaciones
# pueden ser no lineales y el MLP las captara igual.


# ============================================================
# 8. GUARDADO
# ============================================================

# Recortamos el dataset desde la primera fila valida
df_out = df.iloc[first_valid:].reset_index(drop=True)
feats_out = feats.iloc[first_valid:].reset_index(drop=True)

# Combinamos: timestamp + features + action_expert + close (para simular PnL despues)
final = pd.concat([
    df_out[["timestamp", "close", "action_expert"]],
    feats_out
], axis=1)

out_path = OUT_DIR / "dataset_features.parquet"
final.to_parquet(out_path, index=False)
print(f"\nDataset final guardado: {out_path}")
print(f"  Filas: {len(final):,}")
print(f"  Columnas: {final.shape[1]} ({feats_out.shape[1]} features + 3 meta)")

# Distribucion final de etiquetas
print("\nDistribucion de etiquetas en dataset final:")
final_counts = final["action_expert"].value_counts()
for k in ["BUY", "SELL", "HOLD"]:
    n = final_counts.get(k, 0)
    print(f"  {k:5s}: {n:>8,}  ({100*n/len(final):5.2f}%)")


# ============================================================
# 9. PLOTS
# ============================================================

# Histogramas de un par de features representativas
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
sample_feats = ["ret_24", "vol_48", "delta_ratio", "delta_z50",
                "price_pos_288", "rsi_14", "macd_hist_norm",
                "bb_pos", "body_ratio"]
for ax, fname in zip(axes.flat, sample_feats):
    data = valid_feats[fname]
    # Recortamos al percentil 1-99 para que no se vea aplastado
    lo, hi = data.quantile([0.01, 0.99])
    ax.hist(data.clip(lo, hi), bins=80, color="steelblue", alpha=0.8)
    ax.set_title(fname)
    ax.grid(alpha=0.3)
plt.tight_layout()
plot1 = OUT_DIR / "feature_distributions.png"
plt.savefig(plot1, dpi=110)
print(f"\nPlot guardado: {plot1}")

# Top correlaciones como bar chart
fig, ax = plt.subplots(figsize=(10, 8))
corrs.head(20).plot.barh(ax=ax, color="darkorange")
ax.invert_yaxis()
ax.set_xlabel("|corr| con etiqueta")
ax.set_title("Top 20 features por correlacion lineal con accion del experto")
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plot2 = OUT_DIR / "feature_correlations.png"
plt.savefig(plot2, dpi=110)
print(f"Plot guardado: {plot2}")

print("\nListo.")
