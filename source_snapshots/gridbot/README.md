# Grid Bots Dinámicos

Investigación y desarrollo de estrategias de grid trading adaptativas para criptomonedas.

## Motivación

Las señales direccionales (quantum/) requieren alta precisión y son escasas. Los grid bots son complementarios: operan en rangos laterales donde los modelos direccionales no señalizan, generando PnL continuo del bid-ask spread interno del grid.

## Objetivo

Diseñar un grid bot dinámico que:
- Adapte el espaciado del grid a la volatilidad actual (ATR / BB width)
- Gestione el inventario para limitar exposición direccional
- Se recentre automáticamente cuando el precio rompe el rango
- Sea backtesteable en datos históricos OHLCV 5m

## Roadmap

- [ ] Motor de backtesting para grids (simula fills de órdenes limit)
- [ ] Grid estático baseline (spacing fijo, rango fijo)
- [ ] Grid dinámico v1 (spacing = f(ATR))
- [ ] Grid dinámico v2 (rango recentrado + inventory cap)
- [ ] Optimización de parámetros (N_levels, spacing_mult, max_inventory)
- [ ] Dashboard de resultados

## Stack

- Python 3.12, pandas, numpy
- Datos: Binance REST o `/home/dell/space/quantum/assets/SOLUSDT/data/`
- Entorno: `/home/dell/space/.venv`
