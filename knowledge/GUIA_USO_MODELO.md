# Guía de Uso del Modelo — Scalping IL+RL

> Cómo pasar de un modelo entrenado a señales reales de trading.

---

## 1. Qué hace el modelo

El modelo recibe las últimas ~600 velas de 5 minutos de un par cripto y emite una señal:

| Señal | Significado |
|-------|-------------|
| **BUY** | El modelo predice que el precio subirá ≥ 0.9% antes de bajar 0.9% en las próximas 2 horas |
| **SELL** | El modelo predice que el precio bajará ≥ 0.9% antes de subir 0.9% |
| **HOLD** | No hay señal clara, o la confianza no supera el umbral → **no operar** |

La señal `action` es la que importa:
- `action = signal` cuando `confidence ≥ threshold` → operar
- `action = HOLD`  cuando `confidence < threshold`  → no operar, aunque `signal` diga BUY/SELL

---

## 2. Archivos necesarios

```
quantum/
├── live_signal.py                    ← módulo principal (todo en uno)
├── imitation_results/
│   ├── v3p/model_final.pt            ← modelo primario (70% del ensemble)
│   ├── v3i/model_final.pt            ← modelo secundario (24%)
│   └── v3l/model_final.pt            ← modelo terciario (6%)
└── SOLUSDT_5min_full.csv             ← datos históricos (opcional, para CSV mode)
```

Los checkpoints `.pt` contienen todo lo necesario para inferencia: pesos de la red, parámetros de normalización (media, escala, clips, medianas) y lista de features. No es necesario ningún archivo externo adicional.

---

## 3. Instalación

```bash
cd /home/dell/space/quantum

# Crear entorno virtual (si no existe)
python3 -m venv .venv
source .venv/bin/activate

# Instalar dependencias
pip install torch numpy pandas requests
# (websockets solo si vas a usar data_module.py por separado)
```

---

## 4. Uso desde línea de comandos

### 4.1 Señal actual (última vela)

```bash
# Conecta a Binance API y da la señal del último bar de SOL/USDT 5m
python3 live_signal.py

# Ejemplo de output:
# ═══════════════════════════════════════════════════════
#   Ensemble IL+RL  |  Binance API — SOL/USDT 5m
#   Threshold: 0.74  |  Modelos: ['v3p', 'v3i', 'v3l']
# ═══════════════════════════════════════════════════════
#
# Timestamp                  Signal Action   Conf   P_SELL  P_HOLD   P_BUY         Close
# ──────────────────────────────────────────────────────────────────────────────────────
#   2026-04-21 18:55:00      BUY    BUY    0.7821✓  0.0634  0.1545  0.7821      152.3400
#
#   Solo 'action' ≠ HOLD cuando confidence ≥ 0.74
```

### 4.2 Opciones disponibles

```bash
# Cambiar símbolo
python3 live_signal.py --symbol BTC
python3 live_signal.py --symbol ETH

# Ver las últimas 5 señales
python3 live_signal.py --bars 5

# Override del umbral (más permisivo = más trades, menor WR)
python3 live_signal.py --threshold 0.70

# Un solo modelo (sin ensemble)
python3 live_signal.py --model v3p

# Desde CSV local (sin conexión a internet)
python3 live_signal.py --csv SOLUSDT_5min_full.csv

# Output en JSON (para integrar con otros sistemas)
python3 live_signal.py --json
```

### 4.3 Interpretación del output

```
Timestamp                  Signal Action   Conf    P_SELL  P_HOLD   P_BUY      Close
2026-04-21 18:55:00        BUY    BUY    0.7821✓  0.0634  0.1545  0.7821   152.3400
2026-04-21 19:00:00        HOLD   HOLD   0.4210·  0.1234  0.4210  0.4556   153.1200
2026-04-21 19:05:00        SELL   HOLD   0.6100·  0.6100  0.2300  0.1600   151.9800
```

| Columna | Qué significa |
|---------|---------------|
| `Signal` | Clase de mayor probabilidad (BUY/SELL/HOLD) |
| `Action` | Lo que debes hacer: igual a Signal si `✓`, HOLD si `·` |
| `Conf` | Probabilidad de la clase ganadora |
| `✓` / `·` | `✓` = confidence ≥ threshold → operar; `·` = no operar |
| `P_SELL/HOLD/BUY` | Probabilidades individuales del ensemble |
| `Close` | Precio de cierre de esa vela |

---

## 5. Uso como módulo Python

```python
from live_signal import get_signal

# Señal simple del último bar
signals = get_signal("SOL")
s = signals[0]

print(s["action"])      # "BUY" | "SELL" | "HOLD"
print(s["confidence"])  # 0.7821
print(s["above_thr"])   # True (si confidence >= threshold)
print(s["close"])       # precio de cierre de ese bar
print(s["timestamp"])   # "2026-04-21 18:55:00+00:00"

# Solo actuar si above_thr es True
if s["above_thr"] and s["action"] == "BUY":
    print("→ Abrir LONG")
elif s["above_thr"] and s["action"] == "SELL":
    print("→ Abrir SHORT")
else:
    print("→ Sin señal, no operar")
```

### 5.1 Opciones avanzadas

```python
from live_signal import get_signal, load_ensemble, fetch_klines, run_inference

# Cargar modelos una sola vez (costoso) y reutilizarlos en loop
ensemble = load_ensemble()

# Fetch manual de datos
df = fetch_klines("SOL", interval="5m", limit=600)

# Inferencia con ensemble ya cargado
signals = run_inference(df, ensemble, threshold=0.74, n_bars=1)

# Pesos personalizados del ensemble
signals = run_inference(df, ensemble, threshold=0.74, weights={"v3p": 1.0, "v3i": 0.0, "v3l": 0.0})

# Solo modelos específicos
ensemble_v3p = load_ensemble(versions=["v3p"])
signals = run_inference(df, ensemble_v3p, threshold=0.74)
```

---

## 6. Flujo de trabajo en producción

### 6.1 Loop manual (cada cierre de vela)

Las velas de 5min cierran en :00, :05, :10, etc. La señal debe ejecutarse **justo después del cierre** de la vela, nunca durante.

```bash
# Ejecutar en el minuto :01 de cada 5 minutos
# (la vela ya cerró, el precio está confirmado)
python3 live_signal.py --symbol SOL
```

### 6.2 Cron job (automático)

```bash
# Editar crontab: crontab -e
# Ejecutar en minuto 1 de cada 5min (00:01, 00:06, 00:11, ...)
1,6,11,16,21,26,31,36,41,46,51,56 * * * * cd /home/dell/space/quantum && .venv/bin/python3 live_signal.py --json >> /tmp/signals.log 2>&1
```

### 6.3 Script de loop con registro

```python
import time
import json
from datetime import datetime, timezone
from live_signal import get_signal, load_ensemble, fetch_klines, run_inference

SYMBOL    = "SOL"
THRESHOLD = 0.740
LOG_FILE  = "/tmp/sol_signals.jsonl"

# Cargar ensemble una sola vez
ensemble = load_ensemble()

while True:
    try:
        df = fetch_klines(SYMBOL, limit=600)
        signals = run_inference(df, ensemble, threshold=THRESHOLD, n_bars=1)
        s = signals[0]

        # Registrar siempre
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(s) + "\n")

        # Mostrar solo señales accionables
        if s["above_thr"]:
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] "
                  f"SEÑAL: {s['action']} | conf={s['confidence']:.4f} | close={s['close']:.4f}")
        else:
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] "
                  f"HOLD ({s['signal']} conf={s['confidence']:.4f})")

    except Exception as e:
        print(f"ERROR: {e}")

    # Esperar al próximo cierre de vela (5min = 300s)
    # Se ejecuta en el segundo :05 después del cierre
    now = datetime.now(timezone.utc)
    seconds_to_next = 300 - (now.minute % 5) * 60 - now.second + 5
    time.sleep(seconds_to_next)
```

---

## 7. Seleccionar qué modelo usar

### 7.1 Ensemble completo (recomendado)

```bash
python3 live_signal.py
# Usa v3p (70%) + v3i (24%) + v3l (6%)
# WR histórico TEST: 77.1%  |  PnL: +$14.96  |  N=35 trades en 5 meses
```

### 7.2 Solo v3p (más rápido, levemente menor WR)

```bash
python3 live_signal.py --model v3p
```

### 7.3 Comparar modelos antes de elegir

```python
from live_signal import load_ensemble, fetch_klines, run_inference

df = fetch_klines("SOL", limit=600)

for version in ["v3p", "v3i", "v3l"]:
    ens = load_ensemble([version])
    s = run_inference(df, ens, threshold=0.74)[0]
    print(f"{version}: {s['signal']} conf={s['confidence']:.4f}")

# Ensemble completo
ens = load_ensemble()
s = run_inference(df, ens, threshold=0.74)[0]
print(f"Ensemble: {s['signal']} conf={s['confidence']:.4f}")
```

---

## 8. Ajustar el umbral (threshold)

El umbral controla el balance entre **frecuencia de señales** y **win rate**.

| Threshold | Efecto | Cuándo usar |
|-----------|--------|-------------|
| 0.60–0.65 | Más señales, menor WR (~65-70%) | Testeo, exploración |
| 0.70–0.74 | Balance óptimo (WR ~75-77%) | **Producción recomendada** |
| 0.75–0.80 | Pocas señales, WR muy alto (~80%+) | Muy selectivo |
| 0.80+     | Rarísimas señales (días sin nada) | No recomendado |

```bash
# Más señales (exploración)
python3 live_signal.py --threshold 0.65

# Producción estándar
python3 live_signal.py --threshold 0.74

# Ultra-selectivo
python3 live_signal.py --threshold 0.78
```

---

## 9. Modo sin conexión (CSV local)

Si no hay internet o quieres auditar señales históricas:

```bash
# Usar el CSV histórico completo
python3 live_signal.py --csv SOLUSDT_5min_full.csv

# Ver las últimas 10 señales del histórico
python3 live_signal.py --csv SOLUSDT_5min_full.csv --bars 10
```

Para mantener el CSV actualizado con nuevas barras puedes usar la API de Binance y hacer `append` al CSV antes de cada ejecución. Ejemplo mínimo:

```python
import pandas as pd
from live_signal import fetch_klines

CSV = "SOLUSDT_5min_full.csv"
hist = pd.read_csv(CSV, parse_dates=["timestamp"])
last_ts = hist["timestamp"].max()

new = fetch_klines("SOL", limit=50)
new = new[new["timestamp"] > last_ts]

if len(new) > 0:
    updated = pd.concat([hist, new]).drop_duplicates("timestamp").sort_values("timestamp")
    updated.to_csv(CSV, index=False)
    print(f"  +{len(new)} barras nuevas")
```

---

## 10. Verificar que los modelos están funcionando

```bash
# Test rápido: debe imprimir señal sin errores
python3 -c "
from live_signal import get_signal
s = get_signal('SOL', n_bars=3)
for r in s:
    print(r['timestamp'][:16], r['action'], r['confidence'])
"

# Output esperado (varía con el mercado actual):
# 2026-04-21 18:45 HOLD 0.3892
# 2026-04-21 18:50 HOLD 0.4123
# 2026-04-21 18:55 HOLD 0.4445
```

Si los checkpoints están bien, siempre retorna señales aunque todas sean HOLD (confianza baja). Si ves un error, revisa que existan los archivos `.pt`:

```bash
ls imitation_results/v3p/model_final.pt
ls imitation_results/v3i/model_final.pt
ls imitation_results/v3l/model_final.pt
```

---

## 11. Estructura del dict de señal

```python
{
    "timestamp":  "2026-04-21 18:55:00+00:00",  # cierre de la vela
    "signal":     "BUY",      # clase de mayor probabilidad
    "action":     "BUY",      # lo que debes ejecutar (HOLD si conf < thr)
    "confidence": 0.7821,     # max(p_sell, p_hold, p_buy)
    "p_sell":     0.0634,     # probabilidad SELL
    "p_hold":     0.1545,     # probabilidad HOLD
    "p_buy":      0.7821,     # probabilidad BUY
    "above_thr":  True,       # True = confidence >= threshold
    "close":      152.34      # precio de cierre de la vela
}
```

---

## 12. Referencia rápida de métricas históricas (SOL/USDT)

| Configuración | WR | PnL (5 meses) | N trades | Threshold |
|--------------|-----|--------------|----------|-----------|
| Ensemble completo, PF criterion | **77.1%** | +$14.96 | 35 | 0.740 |
| Ensemble completo, WR criterion | 78.1% | +$16.50 | 32 | ~0.745 |
| Solo v3p | ~74% | ~+$10 | ~30 | 0.740 |

> Capital base: $400 | Posición: $120 por trade | Fee taker: 0.055%

---

*Módulo: `quantum/live_signal.py` | Guía generada 2026-04-21*
