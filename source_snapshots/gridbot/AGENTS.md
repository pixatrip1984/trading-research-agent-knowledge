# AGENTS.md — Grid Bots Dinámicos

> Empieza aquí. Este workspace es independiente de `/home/dell/space/quantum/`.

## ¿Qué es este proyecto?

Investigación y desarrollo de **grid bots dinámicos** para criptomonedas. Un grid bot dinámico coloca órdenes de compra/venta a intervalos fijos alrededor del precio actual, adaptando el espaciado y el rango a las condiciones del mercado (volatilidad, tendencia, régimen).

A diferencia de las señales direccionales (quantum/), los grid bots son **market-neutral por defecto**: ganan del movimiento lateral y gestionan el riesgo mediante inventory management.

## Estructura

```
gridbot/
├── AGENTS.md                ← estás aquí
├── README.md                ← visión y roadmap
├── strategies/              ← implementaciones de estrategias grid
│   └── dynamic_grid.py      ← grid dinámico con spacing adaptativo
├── backtest/                ← motor de backtesting para grids
│   └── engine.py            ← simula órdenes limit, fills, PnL
├── research/                ← scripts exploratorios / análisis
├── data/                    ← datasets de precios (compartidos con quantum si aplica)
└── results/                 ← resultados de backtest por estrategia y símbolo
```

## Conceptos clave de grid bots dinámicos

### Grid estático (baseline)
- N niveles equidistantes en rango [P_min, P_max]
- Spacing = (P_max - P_min) / N
- Cada ciclo grid completo (buy + sell) gana = spacing × lote
- Riesgo: si precio sale del rango, acumula posición sin cobertura

### Adaptación dinámica (objetivo)
1. **Spacing adaptativo**: función de ATR o BB width → mayor espaciado en alta vol
2. **Rango dinámico**: centrado en precio actual, ajustado cada N barras
3. **Inventory management**: limitar posición máxima (N_MAX_UNITS)
4. **Rebalanceo**: cierre parcial y recentrado cuando el precio sale del rango

### Métricas de evaluación de grids
- **Grid PnL**: suma de profits por ciclo completado
- **Inventory PnL**: mark-to-market de posición abierta
- **Total PnL** = Grid PnL + Inventory PnL
- **Cycles per day**: frecuencia de ciclos completos
- **Max inventory**: exposición máxima alcanzada
- **Sharpe / drawdown**: para comparar variantes

## Datos disponibles

- SOLUSDT 5m: `/home/dell/space/quantum/assets/SOLUSDT/data/SOLUSDT_5min_full.csv`
- Para otros activos: descargar vía Binance REST (`/api/v3/klines`)

## Reglas para agentes

1. **No ejecutar backtests largos** sin confirmar primero con el usuario — pueden tardar minutos.
2. **Los resultados** van en `results/{SYMBOL}/{strategy_name}/` con fecha en el nombre.
3. **Datos compartidos**: preferir leer del dataset de quantum antes de descargar datos nuevos.
4. **Estrategias**: cada archivo en `strategies/` debe ser auto-contenido con su documentación en el docstring.
