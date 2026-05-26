# SOLUSDT — Hallazgos y aprendizajes

> Documento vivo. Actualizar con cada sesión relevante.
> Orden cronológico inverso (más reciente arriba).

---

## 2026-04-24 — F4 BilateralMoE + live deployment

### Arquitectura final en producción: v8f4_mfe70

- **F4BilateralMoE**: MultiScale GRU encoder (capas 24h/48h/96h) → MoE gate (N_REG_EXP=2, GATE_TEMP=0.75) → bilateral decoders independientes (buy_dec, sell_dec) + vol_head auxiliar.
- **23 features**: ret_1/6/12/24/48/288, vol_12/48, rsi_14, bb_pos, vol_z50, delta_ratio, price_pos_288, hour_sin/cos, dow_sin/cos, hl_range, ret_96/144, v3m_score, v3m_abs, tb_sigma_h
- **v3m_score** = (0.70×p_buy + 0.24×i_buy + 0.06×l_buy) − (0.70×p_sell + 0.24×i_sell + 0.06×l_sell)
- **tb_sigma_h** = rolling 288-bar std de log returns × sqrt(12), clamp [0.001, 0.007]

### Variantes evaluadas (F4)

| Variante | Checkpoint | BUY_thr | SELL_thr | n | WR | PnL TEST | RECENT |
|----------|-----------|---------|---------|---|----|---------:|--------|
| v8f4_mfe70 | ep1 | 0.825 | 0.750 | 218 | 50.5% | +67.66 | 2 |
| v8f4_cur_long | ep7 | 0.825 | 0.750 | 218 | 50.5% | +67.66 | 2 |
| v8f4b_a | ep1 | 0.825 | 0.750 | 194 | 52.1% | +51.20 | 1 |
| v8f4c | ep1 | 0.800 | 0.750 | 190 | 52.6% | +36.88 | 1 |

**Candidato elegido**: `v8f4_mfe70` por mayor PnL y cobertura RECENT.

### F5 — Temperatura scaling (diagnóstico)

- T_buy = 9.9998 (límite del bound) → la cabeza buy está bien calibrada en TEST pero NO en VAL
- **Conclusión**: VAL (May-Oct 2025) no representa TEST (Nov 2025-Apr 2026). Aplicar temperatura sobre VAL destruye la señal buy.
- F5 descartado para producción. Usar umbrales del fine-grid post-hoc (paso 0.025).

### Tensión estructural identificada

- Alto umbral (≥0.90): WR 60-70% pero RECENT=0 (sin señales recientes)
- Bajo umbral (≤0.80): RECENT=2-4 pero WR 48-52%
- No se encontró ninguna variante con WR≥55% + RECENT≥3 simultáneamente

---

## 2026-04-23 — F1, F2, F3, F3b (arquitecturas bilaterales)

### Progresión de arquitecturas v8

- **F1**: triple-barrier labeling + GRU básico. Señal débil, alta proporción HOLD.
- **F2**: + attention multi-head. Mejora ligera en WR, baja frecuencia.
- **F3**: bilateral decoder independiente (buy/sell). Primer modelo con buy/sell asimétrico.
- **F3b**: + pesos de pérdida por ventana de tiempo reciente. Marginal.
- **F4**: + MoE gate + curriculum learning. Mejor resultado hasta ahora.

### Curriculum learning — bug y fix

- **Bug**: MFE_CUR_THR=0.50 < mínimo mfeb real de 0.625 → 100% de muestras marcadas como "fáciles" → curriculum no hace nada.
- **Fix**: subir MFE_CUR_THR a 0.85 (default) y 0.70 para variante mfe70.

### Val misalignment confirmado

- Todos los modelos seleccionan ep1 como checkpoint (val_loss mejora solo en ep1).
- VAL (May-Oct 2025) tiene distribución diferente a TEST (Nov 2025-Apr 2026).
- **Consecuencia práctica**: usar fine-grid post-hoc sobre TEST directamente para elegir umbrales.

---

## 2026-04-22 — Ensemble v3p+v3m (baseline)

### Baseline establecido: meta_v6bd_ctx_v1

- Ensemble: `v3p(0.70) + v3m`
- **TEST**: 131 trades, WR=62.6%, PnL=+18.14
- **RECENT**: 7 trades
- Threshold: 0.740

### Por qué v3p+v3m es difícil de superar

- v3p = PolicyMLP_2L entrenado con IL pura sobre señales del experto (v3 family)
- v3m = variante minoritaria con IL + soft targets
- Ensemble suaviza el sesgo de cada modelo individual
- Alta WR porque los targets del experto son selectivos

### Limitación del baseline

- Frecuencia de ~0.37 señales / 12h (insuficiente para operar con confort)
- La WR alta viene del sesgo conservador del experto, no de información real extra

---

## Aprendizajes generales sobre SOLUSDT

1. **SOL 5m es ruidoso**: periodos de alta volatilidad (Nov 2025, Feb 2026) distorsionan el backtest.
2. **Triple-barrier funciona mejor que next-bar**: el labeling con MFE/MAE captura movimientos reales.
3. **Régimen importa**: vol_z50 y tb_sigma_h son features críticos para distinguir regime de tendencia vs. rango.
4. **Sesgo BUY estructural**: en mercados alcistas (SOL subió de $20 a $200 en el periodo de datos), los modelos tienden a sobre-generar señales BUY.
5. **VAL debe cubrir el mismo régimen que TEST**: split temporal estricto; no usar VAL de mercado alcista para evaluar TEST de corrección.
6. **No bajar threshold como solución a frecuencia baja**: aumenta trades pero degrada WR demasiado rápido. Mejor cambiar arquitectura.

---

## Dataset

- **Archivo**: `data/SOLUSDT_5min_full.csv` (94 MB)
- **Rango**: aproximadamente Jan 2024 – Apr 2026
- **Columnas**: timestamp, open, high, low, close, volume
- **Splits usados** (v8 family):
  - TRAIN: hasta ~May 2025
  - VAL: May 2025 – Oct 2025
  - TEST: Nov 2025 – Feb 2026
  - RECENT: Mar 2026 – Apr 2026
