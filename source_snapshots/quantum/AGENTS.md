# AGENTS.md — Guía de navegación para agentes de IA

> Empieza aquí. Este archivo te orienta en el workspace antes de explorar cualquier otra cosa.

## ¿Qué es este proyecto?

Sistema de señales de trading algorítmico para criptomonedas. Arquitectura: deep learning (GRU + MoE) con pipeline de inferencia en vivo conectado a Binance. Objetivo: señales de alta precisión (WR ≥ 58%) a frecuencia operativa (1-2 señales / 12h) para cada activo.

## Estructura del workspace

```
quantum/
├── AGENTS.md                ← estás aquí
├── README.md                ← visión general del proyecto
├── assets/{SYMBOL}/         ← UN directorio por activo de trading
│   ├── FINDINGS.md          ← hallazgos y aprendizajes específicos del activo
│   ├── data/                ← datasets crudos (OHLCV)
│   ├── checkpoints/
│   │   ├── current/         ← modelo en producción (el mejor)
│   │   └── archive/         ← todas las versiones entrenadas
│   ├── scripts/
│   │   ├── train/           ← scripts de entrenamiento activos
│   │   ├── eval/            ← evaluación y backtesting
│   │   └── live/            ← inferencia en tiempo real
│   ├── research/            ← scripts exploratorios / one-off
│   ├── logs/                ← salida del live runner (señales, trades)
│   └── _archive/            ← iteraciones antiguas, supersedidas
├── shared/
│   ├── architectures/       ← definiciones de modelos reutilizables
│   ├── features/            ← feature builders compartidos
│   └── utils/               ← data loaders, backtest engine, helpers
└── dashboard/               ← dashboard web multi-activo
    └── app.py
```

## Activos activos

| Símbolo | Estado | Modelo actual | Script live |
|---------|--------|---------------|-------------|
| SOLUSDT | ✅ En producción | `v8f4_mfe70` (F4BilateralMoE) | `assets/SOLUSDT/scripts/live/live_f4_signal.py` |

## Modelo actual — SOLUSDT

- **Archivo**: `assets/SOLUSDT/checkpoints/current/` → apunta a `v8f4_mfe70`
- **Arquitectura**: `F4BilateralMoE` — MultiScale GRU encoder + MoE gate (N_REG_EXP=2, GATE_TEMP=0.75) + bilateral decoders (buy_dec / sell_dec) + vol_head auxiliar
- **Features**: 23 features base + 9 de régimen, SEQ_LEN=72 barras 5m
- **Umbrales operativos**: BUY ≥ 0.825, SELL ≥ 0.750
- **Métricas TEST**: n=218, WR=50.5%, PnL=+67.66 | RECENT=2
- **Baseline ref.**: `meta_v6bd_ctx_v1` → TEST WR=62.6%, PnL=+18.14 (131 trades, RECENT=7)

## Convenciones de nomenclatura de modelos

- `v3*` — familia PolicyMLP_2L / imitation learning pura
- `v4*` — v3 + RL sobre reward de PnL
- `v5*` — multi-task con predicción de extremos
- `v6*` — ensemble contextual (v3p + v3m baseline)
- `v7*` — ablaciones de régimen
- `v8f1` — triple-barrier + GRU baseline
- `v8f2` — + attention
- `v8f3` — bilateral decoder (buy/sell separados)
- `v8f4` — + MoE gate + curriculum learning ← **familia actual SOLUSDT**
- `v8f5` — temperatura scaling (diagnóstico, no mejoró)
- `v9*`  — **multi-símbolo BTC+ETH+SOL** — parallel SymbolEncoders + CrossSymbolAttention

## Reglas para agentes

1. **No ejecutar scripts de entrenamiento** a menos que se pida explícitamente. Entrenar tarda horas.
2. **El log vivo** está en `assets/SOLUSDT/logs/live_f4_signals.log` — es append-only, no borrar.
3. **El proceso live** corre como `nohup python3 ... &`. Antes de relanzar, comprobar con `ps aux | grep live_f4`.
4. **Datos**: el dataset principal es `assets/SOLUSDT/data/SOLUSDT_5min_full.csv` (94 MB, no regenerar sin motivo).
5. **Resultados de modelos** en `assets/SOLUSDT/checkpoints/archive/` — no borrar sin confirmar.
6. **Para nuevos activos**: copiar la estructura de `assets/SOLUSDT/` y adaptar `FINDINGS.md`.

## Familia v9 — Multi-símbolo

- **Script**: `assets/multi/scripts/v9_multisymbol_train.py`
- **Datos**: SOL 5min (local) + BTC/ETH 5min (descarga automática desde Binance Vision)
- **Features**: 22 SOL + 15 BTC + 15 ETH = 52 features/barra
- **Arquitectura**: `V9MultiSymbol` — `SymbolEncoder(MultiScaleGRU)` × 3 → `CrossSymbolAttention` (query=SOL, keys=BTC+ETH) → decoders bilaterales
- **Diseñado para GPU** (Google Colab T4/A100)
- **Hipótesis**: BTC y ETH contienen información de régimen/momentum que precede movimientos de SOL (lead-lag 5-20 min)
- **Checkpoints**: `assets/multi/checkpoints/{RUN_NAME}/`

## Dashboard

- URL: `http://localhost:8765`
- Cambia de símbolo vía parámetro `?symbol=BTCUSDT` (planificado)
- Código: `dashboard/app.py`

## Cómo empezar una nueva tarea

1. Leer `AGENTS.md` (este archivo)
2. Leer `assets/{SYMBOL}/FINDINGS.md` para contexto del activo
3. Inspeccionar `assets/{SYMBOL}/checkpoints/current/` para el modelo activo
4. Revisar `assets/{SYMBOL}/logs/` para estado del sistema en vivo
