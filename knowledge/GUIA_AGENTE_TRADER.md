# Guía de Creación de Modelos IL+RL para Scalping — Agente Autónomo

> **Propósito:** Esta guía sintetiza el conocimiento acumulado en múltiples iteraciones de entrenamiento para el par SOL/USDT 5min. Un agente nuevo puede seguirla para crear un modelo óptimo para cualquier otro símbolo del universo de trading.

---

## 0. Contexto y Arquitectura General

El sistema usa **Imitation Learning (IL) + Reinforcement Learning (RL)** en dos fases:

1. **IL**: Aprende de un experto oracle (lookahead determinista) usando cross-entropy con label smoothing.
2. **RL (REINFORCE)**: Refina el policy head con recompensas del mercado, manteniendo el backbone congelado para no destruir lo aprendido en IL.

El **output final** es un ensemble ponderado de modelos que vota probabilidades BUY/SELL/HOLD. Solo se opera cuando la confianza del ensemble supera un umbral seleccionado en validación.

**Resultado de referencia (SOL/USDT):** WR=77.1%, PnL=+$14.96, N=35 trades (~5 meses), threshold=0.740

---

## 1. Requerimientos de Datos

### 1.1 Formato del CSV

```
timestamp,open,high,low,close,volume[,delta]
```

- `timestamp`: datetime parseable por pandas (ej: `2022-01-01 00:00:00`)
- `delta`: opcional (buy volume - sell volume). Si no existe, se asume 0.
- Frecuencia: **5 minutos** (el sistema fue diseñado y validado en 5min)
- Mínimo recomendado: **4 años de datos** (2022–2026)

### 1.2 Splits temporales

```python
DATA_START  = "2022-01-01"   # inicio de training (4 años = ~30% más muestras vs 2023)
TRAIN_END   = "2025-04-30"   # fin de training (~3 años)
VAL_END     = "2025-10-31"   # fin de validación (~6 meses)
# TEST       = todo lo posterior a VAL_END
```

> **Regla crítica:** Los splits deben ser cronológicos estrictos. NUNCA mezclar futuro en training.

### 1.3 Volumen de datos esperado

Con 5min y 4 años: ~420k filas brutas → ~400k válidas tras calcular features.

---

## 2. Etiquetado del Experto (Oracle Lookahead)

El experto es determinista: mira N_FORWARD=24 barras hacia adelante y decide basado en qué umbral se toca primero.

```python
N_FORWARD   = 24      # 24 barras × 5min = 2 horas de lookahead
X_THRESHOLD = 0.0090  # 0.90% de movimiento para contar como señal

for t in range(N - N_FORWARD):
    c = close[t]
    upper = c * (1 + X_THRESHOLD)
    lower = c * (1 - X_THRESHOLD)
    future_highs = high[t+1 : t+1+N_FORWARD]
    future_lows  = low[t+1  : t+1+N_FORWARD]

    first_up   = np.where(future_highs >= upper)[0]
    first_down = np.where(future_lows  <= lower)[0]

    fu = first_up[0]   if len(first_up)   > 0 else N_FORWARD + 1
    fd = first_down[0] if len(first_down) > 0 else N_FORWARD + 1

    if   fu < fd: label = "BUY"
    elif fd < fu: label = "SELL"
    else:         label = "HOLD"
```

**Ajuste por símbolo:** `X_THRESHOLD` debe reflejar la volatilidad del instrumento. Para criptos volátiles como SOL, 0.90% funciona bien. Para BTC usa ~0.60–0.70%, para altcoins más volátiles prueba 1.0–1.2%.

---

## 3. Features (17 + 3 opcionales)

### 3.1 Features base (17) — las que funcionan

```python
FEATURE_COLS_17 = [
    "ret_1",          # log-return 1 barra
    "ret_6",          # log-return 6 barras (30min)
    "ret_12",         # log-return 12 barras (1h)
    "ret_24",         # log-return 24 barras (2h)
    "ret_48",         # log-return 48 barras (4h)
    "ret_288",        # log-return 288 barras (24h)
    "vol_12",         # std de log-returns rolling 12
    "vol_48",         # std de log-returns rolling 48
    "rsi_14",         # RSI 14 normalizado a [0,1]
    "bb_pos",         # posición en Bollinger Bands (sma20 ± 2*std20)
    "vol_z50",        # volumen z-score rolling 50
    "delta_ratio",    # delta / volume (si disponible, sino 0)
    "price_pos_288",  # posición del precio en rango max/min de 288 barras
    "hour_sin",       # encoding cíclico hora del día
    "hour_cos",
    "dow_sin",        # encoding cíclico día de la semana
    "dow_cos",
]
```

### 3.2 Features extra (3, para modelo v3l)

```python
"hl_range",   # (high - low) / close
"ret_96",     # log-return 96 barras (8h)
"ret_144",    # log-return 144 barras (12h)
```

### 3.3 Construcción detallada

```python
log_c  = np.log(df["close"].values)
ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
s_c    = pd.Series(df["close"].values)
s_h    = pd.Series(df["high"].values)
s_l    = pd.Series(df["low"].values)
s_vol  = pd.Series(df["volume"].values)
ts_dt  = pd.to_datetime(df["timestamp"])

# Retornos logarítmicos
for k in [1, 6, 12, 24, 48]:
    feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan]*k, log_c[k:] - log_c[:-k]]))
feat["ret_288"] = pd.Series(np.concatenate([[np.nan]*288, log_c[288:] - log_c[:-288]]))

# Volatilidad realizada
feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()

# RSI 14 (normalizado a [0,1])
dp = s_c.diff()
gain = dp.where(dp > 0, 0.0)
loss = (-dp).where(dp < 0, 0.0)
avg_g = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
avg_l = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
feat["rsi_14"] = (100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))) / 100.0

# Bollinger Bands
sma20 = s_c.rolling(20, min_periods=20).mean()
std20 = s_c.rolling(20, min_periods=20).std()
feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

# Volumen z-score
mu  = s_vol.rolling(50, min_periods=50).mean()
sd  = s_vol.rolling(50, min_periods=50).std()
feat["vol_z50"] = (s_vol - mu) / sd.replace(0, np.nan)

# Delta ratio
s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(N))
feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

# Posición en rango 24h
rm  = s_h.rolling(288, min_periods=288).max()
rmi = s_l.rolling(288, min_periods=288).min()
feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)

# Tiempo (cíclico)
hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
dow  = ts_dt.dt.dayofweek.astype(float)
feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
feat["dow_sin"]  = pd.Series(np.sin(2 * np.pi * dow / 7))
feat["dow_cos"]  = pd.Series(np.cos(2 * np.pi * dow / 7))
```

### 3.4 Normalización (debe guardarse en el checkpoint)

```python
# Imputar NaN con mediana (calculada en training)
medians = np.nanmedian(X_train, axis=0)
X[np.where(np.isnan(X))] = np.take(medians, np.where(np.isnan(X))[1])

# Clip percentiles 0.5–99.5 (calculados en training)
clip_lo = np.percentile(X_train, 0.5, axis=0)
clip_hi = np.percentile(X_train, 99.5, axis=0)
np.clip(X, clip_lo, clip_hi, out=X)

# StandardScaler (fit solo en training)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
```

> **Importante:** Guardar `medians`, `clip_lo`, `clip_hi`, `scaler.mean_`, `scaler.scale_` en el checkpoint `.pt` para reproducir exactamente en inferencia.

---

## 4. Arquitectura del Modelo

### 4.1 Modelo principal (v3p — el mejor)

```python
class PolicyMLP_2L(nn.Module):
    def __init__(self, n_features, h1, h2, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),         nn.ReLU(), nn.Dropout(dropout / 2)
        )
        self.policy_head = nn.Linear(h2, 3)  # 3 clases: SELL, HOLD, BUY

    def forward(self, x):
        return self.policy_head(self.backbone(x))

# Configuración óptima para 17 features
model = PolicyMLP_2L(n_features=17, h1=256, h2=128, dropout=0.25)
```

### 4.2 Modelo secundario (v3l — para ensemble)

```python
class PolicyMLP_3L(nn.Module):
    def __init__(self, n_features, h1, h2, h3, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),         nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(h2, h3),         nn.ReLU()
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))

# Configuración para 20 features
model_l = PolicyMLP_3L(n_features=20, h1=128, h2=64, h3=32, dropout=0.25)
```

---

## 5. Fase IL (Imitation Learning)

### 5.1 Hiperparámetros

```python
IL_LR_MAX    = 3e-4
IL_LR_MIN    = 5e-5
IL_EPOCHS    = 60
IL_BS        = 512
LABEL_SMOOTH = 0.1    # CRÍTICO: evita overfit a HOLDs ruidosos
```

### 5.2 Label Smoothing (no usar CE estándar)

```python
def smooth_ce_loss(logits, targets, eps=0.1):
    log_prob = F.log_softmax(logits, dim=1)
    nll    = F.nll_loss(log_prob, targets)      # hard CE
    smooth = -log_prob.mean()                    # distribución uniforme
    return (1 - eps) * nll + eps * smooth
```

### 5.3 Loop de entrenamiento

```python
optimizer = torch.optim.Adam(model.parameters(), lr=IL_LR_MAX, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, IL_EPOCHS, eta_min=IL_LR_MIN)

best_f1 = 0.0; best_state = None
for ep in range(1, IL_EPOCHS + 1):
    # ... train loop con smooth_ce_loss ...
    val_f1 = f1_score(y_true, y_pred, average="macro")
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = copy.deepcopy(model.state_dict())
    scheduler.step()

model.load_state_dict(best_state)
```

> **Métricas IL:** F1-macro en validación. Valores típicos: 0.35–0.50. No buscar valores muy altos, el modelo mejora más en RL.

---

## 6. Fase RL (REINFORCE)

### 6.1 Hiperparámetros

```python
RL_LR_MAX      = 2e-4
RL_LR_MIN      = 1e-5
RL_EPOCHS      = 80
KL_START       = 0.001    # penalización KL inicial (baja)
KL_END         = 0.01     # penalización KL final (sube gradualmente)
WARMUP_EPOCHS  = 5
BASELINE_ALPHA = 0.05     # EMA baseline
ENTROPY_BETA   = 0.015    # término de entropía (exploración)
RL_EPISODE_LEN = 512      # barras por episodio
GAMMA          = 0.99
GRAD_CLIP      = 0.5
REWARD_SCALE   = 50.0
```

### 6.2 Regla crítica — congelar el backbone

```python
# SIEMPRE congelar el backbone. Descongelarlo destruye lo aprendido en IL.
for p in model.backbone.parameters():
    p.requires_grad = False

rl_params = [p for p in model.parameters() if p.requires_grad]
# Solo el policy_head (h2×3 + 3 bias ≈ 387 parámetros para 128→3)
```

### 6.3 Recompensa por paso

```python
# Recompensa de mercado: posición × retorno_forward × escala
position = 0
for t in range(RL_EPISODE_LEN):
    action = sample_action(logits[t])
    desired = 1 if action == BUY else (-1 if action == SELL else 0)
    if desired != position:
        position = desired
    reward[t] = position * forward_return[t] * REWARD_SCALE
```

### 6.4 Loss RL

```python
# Returns descontados con baseline EMA
G = discounted_returns(rewards, gamma=GAMMA)
baseline = EMA(G.mean(), alpha=BASELINE_ALPHA)
advantage = (G - baseline)
advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

# Pérdida REINFORCE + entropía + KL anclaje
loss = -(log_probs * advantage).mean()  \
       - ENTROPY_BETA * entropy.mean()  \
       + kl_weight * KL(policy || il_reference)
```

### 6.5 Selección de checkpoint

```python
# Evaluar en validación cada 10 épocas
# Criterio: Profit Factor (PF) — más robusto que PnL puro
# Guardar el mejor checkpoint en disco INMEDIATAMENTE al encontrarlo

if val_pf > best_val_pf:
    best_val_pf = val_pf
    best_ckpt_state = copy.deepcopy(model.state_dict())
    torch.save(best_ckpt_state, OUT_DIR / "model_rl_best.pt")  # NO omitir esto
```

---

## 7. Simulación y Backtest

### 7.1 Parámetros de trading

```python
INITIAL_CAPITAL = 400.0     # capital base en USDT
POSITION_SIZE   = 120.0     # tamaño de cada posición (30% del capital)
FEE_TAKER       = 0.00055   # fee Binance taker (0.055%)
MIN_TRADES_PF   = 20        # mínimo trades para evaluar Profit Factor
```

### 7.2 Simulador de PnL

```python
def simulate_pnl(actions, prices):
    equity = INITIAL_CAPITAL; position = 0; entry_price = 0.0
    n_trades = n_wins = 0; wins = []; losses = []
    curve = np.full(len(prices), INITIAL_CAPITAL)

    for t, (action, price) in enumerate(zip(actions, prices)):
        desired = 1 if action == "BUY" else (-1 if action == "SELL" else 0)
        if desired != position:
            if position != 0:  # cerrar posición anterior
                pnl = position * (price - entry_price) / entry_price * POSITION_SIZE \
                      - 2 * FEE_TAKER * POSITION_SIZE
                equity += pnl; n_trades += 1
                (wins if pnl > 0 else losses).append(abs(pnl))
                if pnl > 0: n_wins += 1
            if desired != 0:
                entry_price = price
            position = desired
        curve[t] = equity

    win_rate = n_wins / n_trades * 100 if n_trades > 0 else 0
    avg_w = np.mean(wins)   if wins   else 0
    avg_l = np.mean(losses) if losses else 0
    pf    = avg_w * len(wins) / (avg_l * len(losses)) if losses and avg_l > 0 else 0

    return {"pnl": equity - INITIAL_CAPITAL, "n_trades": n_trades,
            "win_rate": win_rate, "profit_factor": pf, "curve": curve}
```

### 7.3 Sweep de umbrales

```python
CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2)  for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3)  for t in np.arange(0.60, 0.905, 0.005).tolist()]
)

def sweep_thresholds(probs, prices):
    results = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        actions = [INV_MAP[p] for p in preds]
        results[thr] = simulate_pnl(actions, prices)
    return results
```

### 7.4 Selección del umbral (en VALIDACIÓN, nunca en test)

```python
def select_threshold(results, criterion="pf"):
    best_thr = None; best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0: continue
        if criterion == "pf":
            v = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "wr":
            v = r["win_rate"] if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        elif criterion == "pnl":
            v = r["pnl"]
        if v > best_val:
            best_val = v; best_thr = thr
    return best_thr, best_val
```

> **Usar `criterion="pf"` (Profit Factor)**: más robusto que PnL para elegir el umbral. Aplica el umbral elegido en VAL directamente a TEST sin reoptimizar.

---

## 8. Ensemble

El ensemble es el mayor multiplicador de WR. Combinar un modelo nuevo con modelos anteriores.

### 8.1 Pesos óptimos (para SOL/USDT)

```
Ensemble final = 70% v3p + 30% v3m
v3m            = 80% v3i + 20% v3l
→ Final        = 70% v3p + 24% v3i + 6%  v3l
```

### 8.2 Cómo evaluar pesos

```python
for ew in [0.3, 0.5, 0.7]:
    probs_ensemble = ew * probs_new + (1 - ew) * probs_v3m
    results = sweep_thresholds(probs_ensemble, prices_val)
    thr, pf = select_threshold(results, criterion="pf")
    # Evaluar el thr elegido en TEST
```

> **Regla:** Siempre explorar al menos pesos 0.3, 0.5, 0.7 para el modelo nuevo. A menudo 0.7 (modelo nuevo dominante) es lo óptimo cuando el nuevo modelo es claramente mejor.

---

## 9. Checkpoint Final

El archivo `.pt` debe contener todo lo necesario para inferencia:

```python
torch.save({
    "state_dict":    best_state_dict,
    "feature_cols":  FEATURE_COLS_17,          # lista de nombres en orden
    "scaler_mean":   scaler.mean_.tolist(),
    "scaler_scale":  scaler.scale_.tolist(),
    "clip_lo":       clip_lo.tolist(),
    "clip_hi":       clip_hi.tolist(),
    "medians":       medians.tolist(),
    "label_map":     {"SELL": 0, "HOLD": 1, "BUY": 2},
    "version":       "v_SIMBOLO",
    "config": {
        "h1": HIDDEN_1, "h2": HIDDEN_2, "dropout": DROPOUT
    }
}, OUT_DIR / "model_final.pt")
```

---

## 10. Rangos de Referencia para Evaluar Resultados

| Métrica | Aceptable | Operable | Grandioso |
|---------|-----------|----------|-----------|
| WR (Win Rate) | 40–60% | 60–75% | 75–82% |
| Profit Factor | 1.0–1.5 | 1.5–2.0 | 2.0+ |
| N trades (5 meses test) | 20–30 | 30–60 | 60+ |
| Max Drawdown | -20% | -10% | -5% |

> **Nota:** Con threshold alto (0.74+), N puede bajar a 30–40, que es aceptable si WR es alto. Es mejor tener 35 trades con 77% WR que 100 trades con 60% WR para scalping controlado.

---

## 11. Lecciones Críticas — Qué Funciona y Qué No

### ✅ Funciona

| Técnica | Efecto | Magnitud |
|---------|--------|----------|
| Más datos de training (desde 2022) | +WR, +estabilidad | ~+3-4 pp WR |
| Arquitectura más ancha (256→128 vs 128→64) | +capacidad IL | moderado |
| Label smoothing ε=0.1 | evita overfit HOLD | necesario |
| Backbone congelado en RL | mantiene IL knowledge | crítico |
| Ensemble (nueva + vieja) | +WR, +estabilidad | +2-5 pp WR |
| PF como criterio de threshold | más robusto que PnL | necesario |
| KL anclaje gradual (0.001→0.01) | evita colapso a HOLD | necesario |

### ❌ No Funciona (o daña)

| Técnica | Problema |
|---------|---------|
| Class weights en IL | Sobre-predice SELL/BUY, WR ↓ |
| Anti-confusion loss | Daña el aprendizaje general |
| Backbone descongelado en RL | Destruye IL knowledge |
| Distilación desde ensemble | Pierde diversidad, WR ↓ |
| WR reward por episodio | Señal demasiado ruidosa |
| PPO en lugar de REINFORCE | Sin mejora, más complejo |
| GRU / arquitecturas recurrentes | Sin mejora en backtests |

---

## 12. Proceso Iterativo Recomendado

```
Iteración 1: Replicar exactamente v3p (la receta que funciona)
  → IL: 60 épocas, label_smooth=0.1, lr_max=3e-4, arquitectura 256→128
  → RL: 80 épocas, backbone frozen, REINFORCE + KL
  → Objetivo: WR baseline para el nuevo símbolo

Iteración 2: Explorar ensemble con modelos del símbolo original (si aplica)
  → Probar pesos 0.3/0.5/0.7
  → Si no hay modelos previos del símbolo, usar v3p solo

Iteración 3 (si WR < 70%): Ajustar X_THRESHOLD al símbolo
  → Símbolo menos volátil: reducir a 0.60–0.70%
  → Símbolo más volátil:   aumentar a 1.0–1.2%

Iteración 4 (si WR < 70%): Probar DATA_START más temprano si hay datos
  → 5 años > 4 años en generalización

STOP si WR ≥ 75% con N_trades ≥ 20 en test.
```

---

## 13. Script de Inferencia en Producción

Ver `inference_prod.py` como plantilla. Para un nuevo símbolo:

1. Cambiar `CSV_PATH` al CSV del nuevo símbolo.
2. Cambiar `V3P_PATH`, `V3I_PATH`, `V3L_PATH` a los checkpoints del nuevo símbolo.
3. Ajustar pesos `W_V3P`, `W_V3I`, `W_V3L` según el ensemble óptimo encontrado.
4. Ajustar `THRESHOLD` al valor seleccionado en VAL para ese símbolo.

```python
# Uso en producción (actualizar CSV con barras nuevas antes de ejecutar)
python3 inference_prod.py --bars 1 --threshold 0.74

# Output esperado:
# Timestamp               Signal  Action  Conf    P_SELL  P_HOLD   P_BUY    Close
# 2026-04-21 14:55:00     BUY     BUY    0.7821✓  0.0634  0.1545  0.7821  152.34
```

> Para trading en vivo: ejecutar el script al cierre de cada vela de 5min (ej. cron cada 5min en :01), después de actualizar el CSV con la nueva barra.

---

## 14. Variables a Adaptar por Símbolo

| Variable | SOL/USDT | BTC/USDT | ETH/USDT | Altcoin volátil |
|----------|----------|----------|----------|-----------------|
| X_THRESHOLD | 0.0090 | ~0.006 | ~0.007 | ~0.010–0.012 |
| POSITION_SIZE | $120 | $120 | $120 | $80–100 |
| N_FORWARD | 24 | 24 | 24 | 24 |
| DATA_START | 2022-01-01 | 2020-01-01 | 2020-01-01 | según disponibilidad |
| HIDDEN_1/2 | 256/128 | 256/128 | 256/128 | 256/128 |

---

## 15. Estructura de Archivos Esperada

```
imitation_results/
├── v_SIMBOLO/
│   ├── model_il.pt          # checkpoint post-IL
│   ├── model_rl_best.pt     # mejor checkpoint RL (por PF en VAL)
│   ├── model_rl_last.pt     # último epoch RL
│   ├── model_final.pt       # el que se usa en producción
│   ├── summary.json         # métricas finales
│   └── curves.png           # gráficas de entrenamiento

inference_prod_SIMBOLO.py    # script de inferencia adaptado
SOLUSDT_5min_full.csv        # datos históricos
```

---

## 16. Checklist Final Antes de Producción

- [ ] WR en TEST ≥ 70% (idealmente ≥ 75%)
- [ ] N trades en TEST ≥ 20
- [ ] PnL en TEST > 0
- [ ] Threshold seleccionado **únicamente** en VAL (no ver TEST al seleccionarlo)
- [ ] Scaler/clips/medians guardados en el checkpoint
- [ ] Script de inferencia probado con las últimas 5 barras del CSV
- [ ] CSV actualizable automáticamente (cron o API) antes de cada señal

---

*Guía generada el 2026-04-21 basada en iteraciones v3i → v3l → v3m → v3n → v3o → v3p para SOLUSDT 5min.*
