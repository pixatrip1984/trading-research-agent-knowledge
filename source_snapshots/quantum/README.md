# Quantum — Sistema de señales de trading algorítmico

Sistema de señales basado en deep learning para criptomonedas. Soporta múltiples activos con arquitecturas independientes por símbolo.

## Inicio rápido

- **Para agentes de IA**: leer `AGENTS.md` primero.
- **Dashboard**: `python3 dashboard/app.py` → `http://localhost:8765`
- **Live runner SOLUSDT**: `nohup python3 assets/SOLUSDT/scripts/live/live_f4_signal.py >> assets/SOLUSDT/logs/live_f4_signals.log 2>&1 &`

## Activos

| Símbolo | Modelo | Estado |
|---------|--------|--------|
| [SOLUSDT](assets/SOLUSDT/FINDINGS.md) | v8f4_mfe70 (F4BilateralMoE) | ✅ Live |

## Arquitectura del sistema

```
Binance REST/WS → feature engineering → F4BilateralMoE → umbrales → señal
                                                              ↓
                                                    live_f4_signals.log
                                                              ↓
                                                    dashboard (localhost:8765)
```

## Stack

- Python 3.12, PyTorch 2.x, pandas, numpy
- Binance API (REST + WebSocket)
- Dashboard: http.server + Plotly.js
- Entorno: `/home/dell/space/.venv`
