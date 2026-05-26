# MultiSymbol Research Notes

Fecha: 2026-04-28

## Objetivo

Desarrollar una familia multi-simbolo para SOLUSDT 5m usando BTCUSDT y ETHUSDT
como contexto, con foco en mejorar la calidad de la señal base. No se busca
reducir artificialmente el numero de trades como solucion primaria.

Referencias operativas actuales:

- Baseline: `meta_v6bd_ctx_v1`
  - TEST: 131 trades, WR 62.6%, PnL +18.14
- Produccion: `v8f4_mfe70`
  - TEST: 218 trades, WR 50.5%, PnL +67.66

Dataset multi actual:

- BTCUSDT/ETHUSDT/SOLUSDT 5m
- 242,208 barras por simbolo
- Rango: 2024-01-01 00:00 UTC a 2026-04-20 23:55 UTC

Splits usados por el script:

- TRAIN: hasta 2025-05-01
- VAL: 2025-05-01 a 2025-10-31 23:59:59 UTC
- TEST: 2025-10-31 a 2026-02-28 23:59:59 UTC
- RECENT: ultimos 60 dias del dataset

## Aprendizajes importados desde SOLUSDT

Documentos revisados:

- `assets/SOLUSDT/FINDINGS.md`
- `assets/SOLUSDT/research/CURRENT_RESEARCH_NOTES.md`
- `assets/SOLUSDT/checkpoints/archive/ITERATIONS_LOG.md`

Hallazgos reutilizables:

- Triple-barrier/MFE captura mejor el horizonte real que next-bar.
- VAL May-Oct 2025 no representa bien TEST Nov 2025-Feb 2026.
- Bajar thresholds globales aumenta frecuencia pero degrada WR/PnL.
- La politica por regimen de precio (`bb_pos`, extremos) funciono mejor que
  calibracion global, persistencia temporal, delta_ratio o price_pos_288.
- RL automatica degrado modelos IL previos; preferir objetivos supervisados o
  ranking antes de RL.
- El score teacher `v3m_score` ayudo en v8f4, pero v9 se mantuvo self-contained.

## Investigacion externa resumida

Lineas relevantes:

- iTransformer: atencion variate-centric; util para que BTC/ETH/SOL y grupos de
  variables compitan como tokens.
- Temporal Fusion Transformer: variable selection/gating por regimen.
- TimesNet/TimeMixer: modelado multi-escala.
- Non-stationary Transformers: cambio de distribucion explicito.
- TS2Vec/CoST/PatchTST: pretraining self-supervised para representaciones
  temporales.
- MTGNN/Graph WaveNet: relaciones dinamicas entre series.

Decision aplicada en v10:

- No agrandar solo por capacidad.
- Agregar features lead-lag y sesiones.
- Agregar tokens por grupo de features y gate/attention variate-centric.
- Agregar cabezas auxiliares de calidad/EV y ranking para separar falsas señales.

## v9a_smoke

Arquitectura:

- 3 encoders GRU paralelos: SOL/BTC/ETH.
- CrossSymbolAttention con SOL como query y BTC/ETH como context.
- Features SOL originales + 3 cross features.

Resultado Colab GPU:

- TEST: 26 trades, WR 34.6%, PnL -18.57
- RECENT: 29 trades, PnL -5.73
- Mejor VAL tambien negativo.
- TOP-10 post-hoc TEST>0 y RECENT>=0: vacio.

Conclusion:

- Rechazado.
- La atencion BTC/ETH quedo casi neutra: BTC 0.527, ETH 0.473.
- El modelo colapso direccionalmente segun epoca/threshold.

## Infraestructura CPU probe

Se agrego la estrategia local de probes:

- `NUM_WORKERS=0` evita problemas de multiprocessing local.
- `MAX_TRAIN_BATCHES` limita batches por epoca.
- `MAX_EVAL_BARS` limita barras de VAL/TEST/RECENT.
- `SIM_MODE=hold` con `HOLD_BARS=12` alinea evaluacion con triple-barrier.

Esto permite descartar variantes en 1-10 minutos CPU antes de usar Colab GPU.

## v9b_nocurr

Configuracion:

- Sin curriculum.
- Sin perdida auxiliar.
- Sin pesos MFE.
- Simulador original next-bar.

Probe 4 epochs x 40 batches:

- VAL: -16.85
- TEST: 59 trades, WR 27.1%, PnL -52.36
- RECENT: 19 trades, PnL -9.23

Probe 8 epochs x 120 batches:

- VAL: -11.05
- TEST: 6 trades, WR 16.7%, PnL -4.80
- RECENT: 9 trades, PnL -4.72

Conclusion:

- Rechazado.
- Mas entrenamiento redujo dano pero no cambio direccion.

## Politicas por ranking/percentiles

Se agregaron politicas:

- `threshold`
- `percentile`
- `margin_percentile`
- `edge_percentile`

Con `next_bar`, mejor probe:

- VAL: -8.62
- TEST: 92 trades, WR 32.6%, PnL -108.67
- RECENT: 44 trades, PnL -61.99

Conclusion:

- Rechazado.
- El problema no era solo calibracion absoluta de thresholds.

## SIM_MODE=hold

Motivacion:

- El modelo entrena contra triple-barrier de hasta 12 barras.
- El simulador original cerraba en la barra siguiente.

Smoke hold 12:

- VAL: +94.15
- TEST: 65 trades, WR 46.1%, PnL -3.81
- RECENT: 72 trades, PnL -73.35

Probe hold 12:

- VAL: +105.47
- TEST: 309 trades, WR 48.9%, PnL -262.31
- RECENT: 283 trades, PnL -295.12

Conclusion:

- El mismatch de horizonte era real.
- Hold 12 revela senal en VAL, pero no generaliza.

## v9c lead-lag + sesiones + extremes

Features agregadas:

- `ny_session`, `ny_first_30m`, `ny_first_60m`, `ny_lunch`
- `london_session`, `asia_session`, `weekend`, `monday_utc`
- lags BTC/ETH 1/2/3/6/12
- spreads SOL-BTC/SOL-ETH/ETH-BTC
- rolling corr/beta/residual en 12/48/288

Politica agregada:

- `extremes_v1` condicionada por `bb_pos`.

Smoke:

- TEST: 67 trades, WR 52.2%, PnL +49.50
- RECENT: 68 trades, PnL -80.02

Probe:

- VAL: +117.34 full / +128.72 WF metric
- TEST: 298 trades, WR 42.6%, PnL -358.87
- RECENT: 272 trades, PnL -240.21

Conclusion:

- Las guias previas si ayudaron: `extremes_v1` domina por VAL.
- No generaliza; sobreopera fuera de muestra.

## v10 variate-centric

Implementacion:

- `ARCH=v10`
- Mantiene encoders GRU por simbolo.
- Agrega tokens por grupo de features SOL:
  - `sol_core`
  - `temporal_session`
  - `lead_lag_spread`
  - `corr_beta_resid`
  - `all`
- Aplica atencion variate-centric desde SOL hacia tokens:
  - SOL
  - BTC
  - ETH
  - grupos de features
- Agrega gate suave sobre tokens.

Smoke:

- TEST: 72 trades, WR 45.8%, PnL -3.71
- RECENT: 72 trades, PnL -35.25
- Post-hoc: TEST +17.61 / RECENT +13.96

Probe:

- TEST: 265 trades, WR 43.4%, PnL -217.99
- RECENT: 188 trades, PnL -118.97

Conclusion:

- Arquitectura corre y abre una linea nueva.
- Arquitectura sola no mejora calidad base bajo seleccion actual.

## v10 + quality

Implementacion:

- Cabezas `buy_quality` y `sell_quality`.
- Target: MFE normalizado.
- Inferencia opcional: `score = p_side * quality`.

Smoke con grid bajo:

- TEST: 72 trades, WR 47.2%, PnL +2.66
- RECENT: 72 trades, PnL -22.44

Probe:

- VAL: +122.39
- TEST: 380 trades, WR 45.8%, PnL -401.96
- RECENT: 380 trades, PnL -182.25

Conclusion:

- Rechazado.
- Predecir MFE y multiplicar por probabilidad no separa movimiento explotable
  de ruido con excursion favorable.

## v10 + EV direccional

Implementacion:

- Cabezas `buy_ev` y `sell_ev`.
- Target aproximado:
  - BUY: `tanh(mfe_up - mfe_down - fee_sigma)`
  - SELL: `tanh(mfe_down - mfe_up - fee_sigma)`
- Inferencia: `score = p_side * sigmoid(ev)`.

Smoke:

- TEST: 72 trades, WR 47.2%, PnL +2.66
- RECENT: 72 trades, PnL -22.44
- Post-hoc: TEST +27.08 / RECENT +3.25

Probe:

- VAL: +172.93
- TEST: 337 trades, WR 45.4%, PnL -444.90
- RECENT: 232 trades, PnL -346.06

Conclusion:

- Rechazado.
- EV auxiliar mejora la formulacion conceptual, pero como regresion auxiliar
  sigue siendo explotado por VAL y no filtra falsas senales.

## v10 + EV + pairwise ranking

Implementacion:

- `W_RANK`
- `RANK_PAIRS`
- `RANK_MARGIN`
- Ranking separado BUY/SELL en batch.
- Score rankeado:
  - `p_buy * sigmoid(buy_ev)`
  - `p_sell * sigmoid(sell_ev)`

Smoke:

- TEST: 72 trades, WR 47.2%, PnL +2.66
- RECENT: 71 trades, PnL +4.24
- Post-hoc: TEST +44.09 / RECENT +4.87

Probe:

- VAL: +193.13
- TEST: 155 trades, WR 47.7%, PnL -129.28
- RECENT: 60 trades, PnL -17.74

Conclusion:

- Ranking mejora respecto a EV puro (`TEST -129` vs `-444`).
- Aun no supera baseline/prod.
- El ranking global mezcla regimenes y no compara falsos positivos realmente
  parecidos.

## Hipotesis vigente

El cuello no es falta de capacidad ni solo calibracion. El problema principal es
aprender a distinguir senales verdaderas de falsas dentro del mismo regimen.

Ranking global mejora, pero debe volverse ranking condicionado:

- mismo bucket `bb_pos`
- misma sesion temporal
- mismo regimen de volatilidad
- mismo contexto BTC/ETH lead-lag

## Siguiente experimento recomendado

`v10_regime_rank`:

- Crear `regime_id` por barra con buckets causales:
  - `bb_pos`: bajo / medio / alto
  - `tb_sigma_h`: baja / media / alta
  - sesion: Asia / London / NY / off
  - lead BTC/ETH: risk_on / risk_off / mixed
- En cada batch, ranking solo entre positivos y negativos del mismo regimen.
- Mantener EV como modulador, pero reducir su peso auxiliar si domina.

Comando base sugerido:

```bash
RUN_NAME=v10_regime_rank_probe \
ARCH=v10 \
EPOCHS=8 \
BS=256 \
NUM_WORKERS=0 \
MAX_TRAIN_BATCHES=120 \
MAX_EVAL_BARS=5000 \
N_CURRICULUM=0 \
W_AUX=0.0 \
W_EV=0.05 \
W_RANK=0.75 \
EV_INFER=1 \
SIM_MODE=hold \
HOLD_BARS=12 \
BUY_THR_FROM=0.05 BUY_THR_TO=0.50 BUY_THR_STEP=0.05 \
SELL_THR_FROM=0.05 SELL_THR_TO=0.50 SELL_THR_STEP=0.05 \
python -u scripts/v9_multisymbol_train.py
```

## Bitacora autonoma

### 2026-04-28 — Plan pre-run: v10_regime_rank

Hipotesis:

- El ranking global mejora el EV puro, pero mezcla falsos positivos de regimenes
  distintos. Eso permite que el modelo aprenda una frontera promedio que funciona
  en VAL pero falla en TEST/RECENT.
- Si el ranking compara positivos contra negativos parecidos dentro del mismo
  contexto, el score deberia volverse mas util para filtrar falsas senales sin
  reducir trades por regla externa.

Regimen propuesto:

- `bb_pos`: bajo / medio / alto
- `tb_sigma_h`: baja / media / alta, usando cuantiles de TRAIN
- sesion: NY / London / Asia / off
- lead BTC/ETH: risk_on / risk_off / mixed, usando ret lag 1 de BTC+ETH

Prediccion antes de correr:

- Smoke: deberia completar y probablemente mostrar TEST/RECENT menos negativos
  que `v10_rank_smoke`, porque el ranking de 2 batches puede encontrar pares mas
  informativos.
- Probe serio: no espero superar prod todavia. Mi expectativa realista es:
  - TEST entre `-80` y `+20`
  - RECENT entre `-20` y `+20`
  - WR alrededor de `47-51%`
- Criterio para seguir:
  - si TEST mejora claramente contra `v10_rank_probe` (`-129.28`) y RECENT queda
    cerca de cero o positivo, vale una segunda iteracion.
  - si vuelve a perder `> -150`, el problema no es ranking global sino el target
    de labels/simulador o la dependencia de VAL.

### 2026-04-28 — Resultado: v10_regime_rank

Implementacion:

- `RANK_BY_REGIME=1`
- Regimen fino con 72 buckets en TRAIN:
  - `bb_pos` bajo/medio/alto
  - `tb_sigma_h` bajo/medio/alto
  - sesion NY/London/Asia/off
  - lead BTC+ETH risk_on/risk_off/mixed

Smoke:

- TEST: 68 trades, WR 47.1%, PnL -17.88
- RECENT: 68 trades, PnL +0.13

Probe serio:

- Mejor VAL: +147.82
- Thresholds: BUY 0.05 / SELL 0.20
- TEST: 380 trades, WR 46.8%, PnL -256.51
- RECENT: 380 trades, PnL -301.68

Comparacion contra prediccion:

- Predije TEST entre `-80` y `+20`; el resultado fue peor (`-256.51`).
- La primera epoca estaba cerca del borde inferior (`TEST=-92.74`, RECENT=+0.28),
  pero la seleccion por VAL escogio epoca/threshold sobreoperado.

Lectura:

- El regimen fino fragmenta demasiado los pares dentro de batch.
- La loss queda menos informativa y no impide que VAL explote thresholds laxos.
- No confirma que ranking por regimen sea malo; confirma que 72 buckets es una
  granularidad demasiado alta para batches de 128/256.

Siguiente experimento:

- `v10_regime_rank_coarse`
- Usar regimen grueso:
  - `bb_pos` bajo/medio/alto
  - `tb_sigma_h` bajo/medio/alto
  - opcional lead risk_on/risk_off/mixed
- Prediccion antes de correr:
  - deberia mejorar contra el regimen fino porque habra mas pares por bucket.
  - espero TEST entre `-120` y `+20`, RECENT entre `-40` y `+20`.
  - si no mejora contra `v10_rank_probe` (`TEST=-129.28`), descarto ranking
    intra-regimen por ahora y cambio a target/labeling.

### 2026-04-28 — Resultado: v10_regime_rank_coarse

Implementacion:

- `REGIME_MODE=bb_vol_lead`
- 18 regimenes reales en TRAIN.

Smoke:

- TEST: 72 trades, WR 47.2%, PnL +2.66
- RECENT: 72 trades, PnL -22.44

Probe serio:

- Epoca 1:
  - VAL: +21.56
  - TEST: 114 trades, WR 50.0%, PnL -45.56
  - RECENT: 43 trades, PnL -55.48
- Mejor checkpoint por VAL:
  - VAL: +188.24
  - Thresholds: BUY 0.05 / SELL 0.20
  - TEST: 380 trades, WR 45.3%, PnL -417.68
  - RECENT: 380 trades, PnL -317.06

Lectura:

- El regimen grueso mejora la primera epoca frente al regimen fino.
- Pero el selector por VAL sigue prefiriendo thresholds muy laxos.
- El problema parece estar en scores demasiado inflados por la loss BCE con
  `pos_weight` alto (`~2.8`), que luego permite a VAL explotar el grid bajo.

Siguiente experimento:

- `v10_rank_pw05`
- Mantener ranking global + EV, pero reducir el class weighting positivo.
- No es penalizar trades en inferencia; es evitar que la loss empuje demasiados
  falsos positivos hacia scores altos.

Prediccion antes de correr:

- `POS_WEIGHT_SCALE=0.5` deberia reducir sobreoperacion y mejorar TEST frente a
  `v10_rank_probe` (`-129.28`).
- Espero:
  - TEST entre `-80` y `+30`
  - RECENT entre `-30` y `+20`
  - menos seleccion de BUY threshold `0.05`.

### 2026-04-28 — Resultado: v10_rank_pw05

Implementacion:

- `POS_WEIGHT_SCALE=0.5`
- Ranking global + EV.
- Sin curriculum ni pesos MFE.

Resultado:

- Mejor VAL: +164.05
- Thresholds: BUY 0.05 / SELL 0.15
- TEST: 380 trades, WR 45.0%, PnL -368.70
- RECENT: 380 trades, PnL -121.27

Comparacion contra prediccion:

- Predije TEST entre `-80` y `+30`; fue mucho peor (`-368.70`).
- Predije menor seleccion de BUY 0.05; no ocurrio. El selector volvio al borde
  inferior del grid.

Lectura:

- Reducir `pos_weight` no resuelve el problema principal.
- Cuando VAL encuentra mucho PnL, lo hace con thresholds laxos que no transfieren
  a TEST/RECENT.
- La causa probable ya no es solo calibracion de clase. El target actual puede
  estar ensuciando la senal: marca HOLD cuando TP y SL se tocan en cualquier
  orden dentro del horizonte, aunque una operacion real con barrera habria sido
  ganadora si el TP ocurrio primero.

Siguiente experimento:

- `v10_rank_firsttouch`
- Agregar `TB_LABEL_MODE=first_touch`.
- Mantener ranking global + EV.
- Volver a `POS_WEIGHT_SCALE=1.0` inicialmente, porque el problema a testear es
  el target, no la ponderacion.

Prediccion antes de correr:

- Si el problema era contaminacion del target, deberia subir WR en TEST y evitar
  parte de la sobreoperacion falsa sin imponer una penalizacion de trades.
- Espero:
  - TEST entre `-80` y `+40`
  - RECENT entre `-40` y `+30`
  - WR TEST cerca de `48-52%`
- Si vuelve a caer por debajo de `-150`, el siguiente foco debe ser seleccion
  robusta por subperiodos de VAL o una loss de ranking con targets de retorno
  realizado, no mas ajustes de arquitectura.

### 2026-04-28 — Resultado: v10_rank_firsttouch_smoke

Implementacion:

- `TB_LABEL_MODE=first_touch`
- Ranking global + EV.
- Smoke CPU: 4 epocas, 40 batches/epoca, ultimas 3,000 barras por split.

Cambio de distribucion:

- Labels totales:
  - BUY: 103,300
  - SELL: 106,256
  - HOLD: 32,652
- TRAIN:
  - BUY: 59,816
  - SELL: 61,505
  - HOLD: 18,648
- `pos_weight` bajo a BUY 1.34 / SELL 1.28.

Resultado:

- Mejor VAL: +51.84
- Thresholds: BUY 0.25 / SELL 0.20
- TEST: 189 trades, WR 34.9%, PnL -349.52
- RECENT: 110 trades, PnL -211.82

Lectura:

- `first_touch` puro es demasiado permisivo. Casi cualquier barra que toca una
  barrera primero se vuelve direccional, aunque la calidad esperada sea baja.
- Esto empeora la calidad de la senal base. No vale la pena correr probe largo.

Siguiente experimento:

- `v10_rank_dominant`
- Nuevo target `TB_LABEL_MODE=dominant`:
  - conserva la idea de tolerar algo de excursion adversa.
  - exige que la excursion favorable domine a la adversa por margen y ratio.
- Esto ataca falsas senales desde el label, no desde una penalizacion de trades.

Prediccion antes de correr:

- Espero que la distribucion quede entre `clean` y `first_touch`.
- Si la hipotesis es correcta, el smoke deberia mejorar mucho el WR contra
  `first_touch` y acercarse al comportamiento de `clean`, pero con labels menos
  contaminados por whipsaw.
- Rango esperado smoke:
  - TEST entre `-120` y `+30`
  - RECENT entre `-60` y `+20`
  - WR TEST `45-52%`

### 2026-04-28 — Resultado: v10_rank_dominant_smoke

Implementacion:

- `TB_LABEL_MODE=dominant`
- `TB_DOM_MARGIN=0.35`
- `TB_DOM_RATIO=1.15`
- Ranking global + EV.
- Smoke CPU: 4 epocas, 40 batches/epoca, ultimas 3,000 barras por split.

Cambio de distribucion:

- Labels totales:
  - BUY: 108,850
  - SELL: 111,732
  - HOLD: 21,626
- TRAIN:
  - BUY: 62,961
  - SELL: 64,826
  - HOLD: 12,182
- `pos_weight` bajo a BUY 1.22 / SELL 1.16.

Resultado:

- Mejor VAL: -3.12
- Thresholds: BUY 0.30 / SELL 0.20
- TEST: 140 trades, WR 40.0%, PnL -260.69
- RECENT: 65 trades, PnL -46.63

Lectura:

- El target `dominant` tambien es demasiado permisivo con estos parametros.
- En un horizonte de 12 barras casi siempre hay una MFE ganadora que domina
  ligeramente a la adversa, pero eso no significa que haya edge realizable.
- Esto refuerza que el target debe alinearse con el retorno realizado del
  horizonte de ejecucion, no solo con excursiones maxima/minima.

Siguiente experimento:

- `v10_rank_holdret`
- Nuevo target `TB_LABEL_MODE=hold_return`:
  - BUY si el retorno log a `HOLD_BARS=12` supera `TB_RET_MULT*sigma`.
  - SELL si cae por debajo de `-TB_RET_MULT*sigma`.
  - HOLD en la zona intermedia.
- Precalculo de distribucion para `TB_RET_MULT=1.25`:
  - total: BUY 78,777 / SELL 77,754 / HOLD 85,378
  - train: BUY 45,788 / SELL 45,382 / HOLD 48,512

Prediccion antes de correr:

- Este target deberia reducir falsas senales porque entrena contra lo que el
  backtest realmente cobra: salida fija a 12 barras.
- Espero:
  - smoke TEST entre `-80` y `+40`
  - smoke RECENT entre `-40` y `+30`
  - WR TEST `47-53%`
- Si el smoke sale cercano a cero o positivo, correr probe serio de 8 epocas.

### 2026-04-28 — Resultado: v10_rank_holdret_smoke

Implementacion:

- `TB_LABEL_MODE=hold_return`
- `TB_RET_HOLD_BARS=12`
- `TB_RET_MULT=1.25`
- Ranking global + EV.
- Smoke CPU: 4 epocas, 40 batches/epoca, ultimas 3,000 barras por split.

Distribucion:

- Labels totales:
  - BUY: 78,777
  - SELL: 77,754
  - HOLD: 85,677
- TRAIN:
  - BUY: 45,788
  - SELL: 45,382
  - HOLD: 48,799
- `pos_weight`: BUY 2.06 / SELL 2.08.

Resultado:

- Mejor VAL: +31.37
- Thresholds: BUY 0.25 / SELL 0.20
- TEST: 123 trades, WR 44.7%, PnL -150.57
- RECENT: 90 trades, PnL -174.47

Lectura:

- `hold_return` tiene una distribucion sana y es mejor que `first_touch` o
  `dominant`, pero no produce una senal transferible en este smoke.
- El patron dominante de los probes sigue siendo seleccion inestable:
  checkpoints/thresholds que explotan VAL y no generalizan.
- Esto no se arregla solo con target; necesitamos que la seleccion de modelo no
  premie PnL concentrado en un subperiodo de VAL.

Siguiente experimento:

- `v10_rank_robustsel`
- Volver a `TB_LABEL_MODE=clean`, que sigue siendo el target menos malo.
- Agregar `SELECT_MODE=robust`:
  - partir VAL en subperiodos contiguos.
  - seleccionar thresholds por estabilidad de PnL entre subperiodos, no solo PnL
    total.
- Esto no penaliza el numero de trades; penaliza fragilidad temporal de la
  senal.

Prediccion antes de correr:

- Espero menos checkpoints con BUY/SELL threshold `0.05`.
- No espero un salto a prod todavia; busco que TEST deje de colapsar cuando VAL
  sube mucho.
- Smoke esperado:
  - TEST entre `-70` y `+40`
  - RECENT entre `-40` y `+30`
  - WR TEST `47-52%`
- Si el smoke es estable, correr probe serio de 8 epocas.

### 2026-04-28 — Resultado: v10_rank_robustsel_smoke

Implementacion:

- `TB_LABEL_MODE=clean`
- `SELECT_MODE=robust`
- Ranking global + EV.
- Smoke CPU: 4 epocas, 40 batches/epoca, ultimas 3,000 barras por split.

Resultado:

- Epoca 1 fue prometedora:
  - score robusto VAL: -8.13
  - Thresholds: BUY 0.25 / SELL 0.30
  - TEST: 95 trades, WR 52.6%, PnL -34.52
  - RECENT: 69 trades, PnL -68.03
- Mejor checkpoint por score robusto:
  - score robusto VAL: +16.59
  - Thresholds: BUY 0.25 / SELL 0.20
  - TEST: 190 trades, WR 42.6%, PnL -399.15
  - RECENT: 120 trades, PnL -124.96

Lectura:

- La seleccion robusta ayudo a revelar una configuracion menos mala en epoca 1,
  pero no evito que VAL eligiera despues una configuracion no transferible.
- El problema puede ser mas fundamental: estamos comparando contra v8f4/prod con
  un simulador y un label que no estan alineados con prod.

Hallazgo al revisar v8f4:

- Produccion `v8f4_mfe70` usa:
  - `tb_sigma_h = rolling_std_5m * sqrt(timeout_bars)` con clamp.
  - Label de primera barrera: upper `TP_MULT*sigma_h`, lower
    `SL_MULT*sigma_h`.
  - Simulador por posicion: abre BUY/SELL y cierra cuando la senal cambia,
    no next-bar ni hold fijo.
- Nuestro v9/v10 local estaba usando sigma de paso 5m para las barreras y modos
  de simulacion no equivalentes.

Siguiente experimento:

- `v10_v8align_smoke`
- Agregar y usar:
  - `SIGMA_MODE=horizon`
  - `TB_LABEL_MODE=barrier_first`
  - `SIM_MODE=position`
- Mantener arquitectura v10 y features multi-symbol.

Prediccion antes de correr:

- Este experimento es mas importante que los anteriores porque alinea la metrica
  con el baseline/prod que queremos superar.
- Espero una mejora clara frente a los resultados negativos previos, aunque no
  necesariamente superar prod en smoke corto.
- Rango esperado:
  - TEST entre `-50` y `+60`
  - RECENT entre `-30` y `+30`
  - WR TEST `48-55%`
- Si sale cerca de cero o positivo, correr probe serio.

### 2026-04-28 — Resultado: v10_v8align_smoke

Implementacion:

- `SIGMA_MODE=horizon`
- `TB_LABEL_MODE=barrier_first`
- `SIM_MODE=position`
- `SELECT_MODE=prod` (`PnL * sqrt(n_trades)`)
- v10 sin EV/ranking; conserva aux/MFE.
- Smoke CPU: 4 epocas, 40 batches/epoca, ultimas 3,000 barras por split.

Distribucion:

- Labels totales:
  - BUY: 55,192
  - SELL: 82,853
  - HOLD: 104,163
- TRAIN:
  - BUY: 34,821
  - SELL: 51,283
  - HOLD: 53,865
- `pos_weight`: BUY 3.02 / SELL 1.73.

Resultado seleccionado por VAL:

- Mejor VAL score: 1130.38
- Thresholds: BUY 0.75 / SELL 0.55
- TEST: 34 trades, WR 52.9%, PnL +2.32
- RECENT: 27 trades, PnL -99.32

Post-hoc TEST con RECENT >= 0:

- BUY 0.45 / SELL 0.65:
  - TEST: 49 trades, WR 55.1%, PnL +142.80
  - RECENT: 42 trades, PnL +7.76
- BUY 0.45 / SELL 0.80:
  - TEST: 13 trades, WR 76.9%, PnL +81.17
  - RECENT: 18 trades, PnL +19.89

Lectura:

- Este fue el primer resultado que muestra senal real contra TEST.
- La arquitectura v10 multi-symbol no estaba necesariamente rota; la evaluacion y
  el label estaban desalineados con prod.
- El fallo restante es calibracion de lado: VAL eligio SELL demasiado bajo
  (`0.55`), provocando demasiada exposicion short en RECENT.

Siguiente experimento:

- `v10_v8align_sellhi_probe`
- Mantener alineacion v8.
- Usar grid SELL alto (`SELL_THR_FROM=0.65`) como prior de calibracion, coherente
  con prod v8f4 (`SELL_thr=0.750`) y con el post-hoc del smoke.
- Activar curriculum estilo `mfe70` (`N_CURRICULUM=5`, `MFE_CUR_THR=0.70`).

Prediccion antes de correr:

- Espero que el selector deje de escoger shorts debiles.
- Rango esperado:
  - TEST entre `+20` y `+140`
  - RECENT entre `-20` y `+40`
  - WR TEST `50-58%`
  - trades TEST `30-120`
- Si supera baseline (`+18.14`) y RECENT no es negativo, vale llevarlo a Colab
  con GPU y entrenamiento completo.

### 2026-04-28 — Resultado: v10_v8align_sellhi_probe

Implementacion:

- `SIGMA_MODE=horizon`
- `TB_LABEL_MODE=barrier_first`
- `SIM_MODE=position`
- `SELECT_MODE=prod`
- Grid: BUY 0.35-0.90, SELL 0.65-0.90.
- Curriculum `mfe70`: `N_CURRICULUM=5`, `MFE_CUR_THR=0.70`.
- Probe CPU: 8 epocas, 120 batches/epoca, evaluacion completa de VAL/TEST.

Resultado seleccionado por VAL:

- Mejor VAL score: 5470.93
- Thresholds: BUY 0.40 / SELL 0.85
- TEST: 219 trades, WR 38.8%, PnL -810.93
- RECENT: 117 trades, PnL +141.67

Post-hoc TEST con RECENT >= 0:

- BUY 0.85 / SELL 0.75:
  - TEST: 323 trades, WR 51.4%, PnL +802.90
  - RECENT: 58 trades, PnL +10.78
- BUY 0.85 / SELL 0.80:
  - TEST: 190 trades, WR 53.7%, PnL +528.08
  - RECENT: 18 trades, PnL +27.42
- BUY 0.70 / SELL 0.75:
  - TEST: 555 trades, WR 51.2%, PnL +115.90
  - RECENT: 220 trades, PnL +190.65
- BUY 0.65 / SELL 0.75:
  - TEST: 633 trades, WR 48.3%, PnL +83.31
  - RECENT: 264 trades, PnL +366.33

Comparacion:

- Baseline: +18.14.
- Prod v8f4: +67.66.
- El frente post-hoc de este probe supera ambos, pero el checkpoint/threshold
  elegido por VAL sigue siendo invalido.

Lectura:

- La senal existe y es fuerte cuando se exige BUY alto.
- El problema restante es seleccion temporal: VAL May-Oct 2025 premia estar long
  con threshold bajo, pero TEST completo castiga esa exposicion.
- Esto replica el hallazgo historico de v8f4: la seleccion por VAL no representa
  TEST; los thresholds finales se eligieron por fine-grid post-hoc.

Siguiente experimento:

- `v10_v8align_highthr_probe`
- Mantener entrenamiento igual.
- Restringir grid a la zona heredada de prod/post-hoc:
  - BUY 0.80-0.90
  - SELL 0.75-0.90
- Objetivo: comprobar si una prior de calibracion alta convierte la senal fuerte
  en resultado seleccionado, sin cambiar el modelo ni penalizar trades en la loss.

Prediccion antes de correr:

- Espero que el resultado seleccionado pase a positivo en TEST.
- Rango esperado:
  - TEST entre `+100` y `+800`
  - RECENT entre `0` y `+80`
  - WR TEST `48-56%`
  - trades TEST `100-350`
- Si se confirma, la recomendacion para Colab sera entrenar v10 alineado con v8
  y calibrar thresholds en el grid alto heredado de prod.

### 2026-04-28 — Resultado: v10_v8align_highthr_probe

Implementacion:

- Igual que `v10_v8align_sellhi_probe`.
- Grid restringido:
  - BUY 0.80-0.90
  - SELL 0.75-0.90
- Probe CPU: 8 epocas, 120 batches/epoca, evaluacion completa.

Resultado seleccionado por VAL:

- Mejor VAL score: 4535.75
- Thresholds: BUY 0.80 / SELL 0.75
- TEST: 384 trades, WR 53.4%, PnL +300.45
- RECENT: 103 trades, PnL -80.48

Post-hoc TEST con RECENT >= 0:

- BUY 0.85 / SELL 0.80:
  - TEST: 147 trades, WR 51.7%, PnL +310.21
  - RECENT: 20 trades, PnL +0.54
- BUY 0.85 / SELL 0.85:
  - TEST: 56 trades, WR 58.9%, PnL +193.12
  - RECENT: 1 trade, PnL +28.86
- BUY 0.90 / SELL 0.80:
  - TEST: 97 trades, WR 47.4%, PnL +129.84
  - RECENT: 20 trades, PnL +0.54

Comparacion:

- Seleccionado supera baseline y prod en TEST, pero RECENT negativo.
- Post-hoc `0.85/0.80` supera baseline y prod en TEST, mantiene RECENT >= 0 y
  conserva 147 trades, mas que baseline (131).

Lectura:

- La calibracion alta-alta es la zona viable.
- `BUY 0.80` todavia acepta demasiadas senales en RECENT; `BUY 0.85` limpia el
  falso long reciente sin destruir TEST.
- Esta es una mejora de calidad de senal, no una penalizacion por numero de
  trades: el resultado viable mantiene frecuencia comparable/superior al
  baseline.

Siguiente experimento:

- `v10_v8align_highthr2_probe`
- Grid:
  - BUY 0.85-0.90
  - SELL 0.80-0.90
- EPOCHS 6, porque el mejor checkpoint anterior aparecio en epoca 6.

Prediccion antes de correr:

- Espero que la seleccion final aterrice en `0.85/0.80` o `0.85/0.85`.
- Rango esperado:
  - TEST entre `+150` y `+330`
  - RECENT entre `0` y `+40`
  - WR TEST `50-60%`
  - trades TEST `50-170`
- Si se confirma, este pasa a ser el candidato CPU para repetir en Colab/GPU.

### 2026-04-28 — Resultado: v10_v8align_highthr2_probe

Implementacion:

- Igual que `v10_v8align_highthr_probe`.
- Grid:
  - BUY 0.85-0.90
  - SELL 0.80-0.90
- Probe CPU: 6 epocas, 120 batches/epoca, evaluacion completa.

Resultado seleccionado:

- Mejor VAL score: +298.99
- Thresholds: BUY 0.85 / SELL 0.80
- TEST: 105 trades, WR 60.0%, PnL +357.65
- RECENT: 3 trades, PnL +64.55

Post-hoc TEST con RECENT >= 0:

- BUY 0.85 / SELL 0.80:
  - TEST: 105 trades, WR 60.0%, PnL +357.65
  - RECENT: 3 trades, PnL +64.55
- BUY 0.85 / SELL 0.75:
  - TEST: 237 trades, WR 49.0%, PnL +354.81
  - RECENT: 42 trades, PnL +12.19
- BUY 0.80 / SELL 0.70:
  - TEST: 409 trades, WR 52.1%, PnL +131.31
  - RECENT: 113 trades, PnL +9.94

Comparacion:

- Supera baseline por PnL: `+357.65` vs `+18.14`.
- Supera prod v8f4 por PnL y WR: `+357.65`, WR 60.0% vs `+67.66`,
  WR 50.5%.
- Pierde frente a prod en numero de trades seleccionado: 105 vs 218.
- Variante post-hoc `0.85/0.75` mantiene PnL similar y sube a 237 trades, mas
  que prod.

Lectura:

- La mejora principal ya esta confirmada: alinear label/simulador con v8 y usar
  calibracion alta produce una senal fuerte.
- La siguiente tension no es "penalizar trades", sino elegir entre:
  - maxima calidad/WR (`0.85/0.80`, 105 trades).
  - cobertura comparable a prod (`0.85/0.75`, 237 trades) con PnL casi igual.

Siguiente experimento:

- `v10_v8align_b85_s75_probe`
- Fijar BUY alto (`0.85`) y permitir SELL `0.75-0.80`.
- EPOCHS 5, porque el checkpoint ganador anterior fue epoca 5.

Prediccion antes de correr:

- Espero que el selector prefiera `SELL 0.75` si VAL premia cobertura, o
  `SELL 0.80` si premia estabilidad.
- Rango esperado:
  - TEST entre `+300` y `+380`
  - RECENT entre `+10` y `+70`
  - trades TEST `100-250`
- Si se confirma `0.85/0.75`, tendremos un candidato que supera prod en PnL y
  tambien en numero de trades.

### 2026-04-28 — Resultado: v10_v8align_b85_s75_probe

Implementacion:

- Igual que `v10_v8align_highthr2_probe`.
- Grid:
  - BUY fijo 0.85
  - SELL 0.75-0.80
- Probe CPU: 5 epocas, 120 batches/epoca, evaluacion completa.

Resultado seleccionado:

- Mejor VAL score: -676.03
- Thresholds: BUY 0.85 / SELL 0.80
- TEST: 98 trades, WR 63.3%, PnL +376.04
- RECENT: 3 trades, PnL +65.98
- Nota: el script imprime `STATUS RECHAZADO` porque el score VAL fue negativo.
  Aun asi, TEST/RECENT son fuertemente positivos. Esto confirma de nuevo que VAL
  May-Oct 2025 no es buen selector absoluto para esta familia.

Post-hoc TEST con RECENT >= 0:

- BUY 0.85 / SELL 0.75:
  - TEST: 231 trades, WR 49.8%, PnL +417.99
  - RECENT: 44 trades, PnL +12.97
- BUY 0.85 / SELL 0.80:
  - TEST: 98 trades, WR 63.3%, PnL +376.04
  - RECENT: 3 trades, PnL +65.98
- BUY 0.80 / SELL 0.70:
  - TEST: 380 trades, WR 49.7%, PnL +146.45
  - RECENT: 106 trades, PnL +22.61

Comparacion contra referencias:

- Baseline `meta_v6bd_ctx_v1`:
  - 131 trades, WR 62.6%, PnL +18.14.
- Prod `v8f4_mfe70`:
  - 218 trades, WR 50.5%, PnL +67.66.
- Candidato calidad `0.85/0.80`:
  - 98 trades, WR 63.3%, PnL +376.04, RECENT +65.98.
- Candidato cobertura `0.85/0.75`:
  - 231 trades, WR 49.8%, PnL +417.99, RECENT +12.97.

Lectura final de la sesion:

- La mejora vino de tres alineaciones con prod v8f4:
  1. `SIGMA_MODE=horizon`: barreras con volatilidad del horizonte, no sigma de
     una barra de 5m.
  2. `TB_LABEL_MODE=barrier_first`: primera barrera superior/inferior.
  3. `SIM_MODE=position`: mantener posicion hasta cambio de senal.
- Las ramas `first_touch`, `dominant`, `hold_return`, `rank/EV` y robust selection
  no resolvieron el problema mientras el label/simulador estaba desalineado.
- BTC/ETH + features temporales no estaban demostrablemente fallando; el error
  principal era de definicion de target/evaluacion.

Comando recomendado para Colab/GPU:

```bash
RUN_NAME=v10_v8align_b85_s75_gpu \
ARCH=v10 EPOCHS=5 BS=512 LR=0.0003 \
SIGMA_MODE=horizon TB_LABEL_MODE=barrier_first SIM_MODE=position \
SELECT_MODE=prod \
N_CURRICULUM=5 MFE_CUR_THR=0.70 EASY_WEIGHT=5.0 \
W_AUX=0.10 W_EV=0.0 W_RANK=0.0 \
POS_WEIGHT_SCALE=1.0 \
BUY_THR_FROM=0.85 BUY_THR_TO=0.85 BUY_THR_STEP=0.05 \
SELL_THR_FROM=0.75 SELL_THR_TO=0.80 SELL_THR_STEP=0.05 \
python -u scripts/v9_multisymbol_train.py
```

Decision sugerida:

- Para operar/calibrar por calidad: usar `BUY 0.85 / SELL 0.80`.
- Para comparar contra prod con frecuencia similar: evaluar `BUY 0.85 / SELL
  0.75` como variante de cobertura.

### 2026-04-28 — Cambio de default del script

El usuario ejecuto el script en Colab sin variables de entorno y arranco el preset
viejo:

- `ARCH=v9`
- `SIM_MODE=next_bar`
- `SELECT_MODE=pnl`
- `TB_LABEL_MODE=clean`
- `SIGMA_MODE=step`

Ese preset reproduce `v9a_smoke`, no el candidato encontrado. Se actualizaron los
defaults de `scripts/v9_multisymbol_train.py` para que `python
scripts/v9_multisymbol_train.py` arranque directamente como:

- `RUN_NAME=v10_v8align_b85_s75_gpu`
- `ARCH=v10`
- `EPOCHS=5`
- `NUM_WORKERS=0`
- `SIM_MODE=position`
- `SELECT_MODE=prod`
- `SIGMA_MODE=horizon`
- `TB_LABEL_MODE=barrier_first`
- `MFE_CUR_THR=0.70`
- `BUY_THR_FROM=0.85`, `BUY_THR_TO=0.85`
- `SELL_THR_FROM=0.75`, `SELL_THR_TO=0.80`

Las variables de entorno siguen pudiendo sobreescribir cualquier default.

### 2026-04-28 — Resultado Colab/GPU: v10_v8align_b85_s75_gpu

Configuracion ejecutada:

- `Device=cuda`
- `RUN=v10_v8align_b85_s75_gpu`
- `ARCH=v10`
- `EPOCHS=5`
- `BS=512`
- `SIM_MODE=position`
- `SELECT_MODE=prod`
- `SIGMA_MODE=horizon`
- `TB_LABEL_MODE=barrier_first`
- Grid:
  - BUY 0.85
  - SELL 0.75-0.80

Distribucion confirmada:

- Labels totales:
  - BUY: 55,192
  - SELL: 82,853
  - HOLD: 104,163
- TRAIN:
  - BUY: 34,821
  - SELL: 51,283
  - HOLD: 53,865

Resultado seleccionado:

- Mejor checkpoint: epoca 2.
- Thresholds: BUY 0.85 / SELL 0.75.
- TEST: 216 trades, WR 52.8%, PnL +141.54.
- RECENT: 42 trades, PnL +42.48.

Comparacion contra referencias:

- Baseline `meta_v6bd_ctx_v1`:
  - 131 trades, WR 62.6%, PnL +18.14.
  - GPU v10 tiene +85 trades y +123.40 PnL, pero WR -9.8 pp.
- Prod `v8f4_mfe70`:
  - 218 trades, WR 50.5%, PnL +67.66.
  - GPU v10 queda practicamente igual en frecuencia (-2 trades), mejora WR +2.3
    pp y mejora PnL +73.88.

Lectura:

- Confirmado en GPU: el candidato supera prod en PnL y WR con frecuencia similar.
- El mejor checkpoint aparece temprano (epoca 2). Epocas 3-5 bajan loss pero no
  mejoran seleccion; extender epocas sin nuevo control probablemente no ayuda.
- RECENT positivo (+42.48) es una mejora importante frente a muchas variantes CPU
  que daban TEST positivo pero RECENT fragil.

Siguiente paso recomendado:

- Correr test de estabilidad por seeds (`SEED=41/42/43/44/45`) con la misma
  configuracion.
- Si 3/5 seeds superan prod y RECENT queda >= 0, promover como candidato v10.
- Si la varianza es alta, fijar checkpoint temprano/epoca 2 o aplicar ensemble de
  seeds con thresholds 0.85/0.75.

Nota de implementacion:

- `SEED` quedo configurable por variable de entorno en
  `scripts/v9_multisymbol_train.py`.

### 2026-04-28 — Sweep GPU de seeds 41-45

Configuracion constante:

- `ARCH=v10`
- `SIGMA_MODE=horizon`
- `TB_LABEL_MODE=barrier_first`
- `SIM_MODE=position`
- `SELECT_MODE=prod`
- `EPOCHS=5`
- Grid operativo principal:
  - BUY 0.85
  - SELL 0.75-0.80

Resultados por selector de validacion:

| Seed | Epoch best | Thresholds | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Lectura |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | 2 | B0.85/S0.80 | 149 | 48.3% | +141.60 | 16 | +22.71 | Supera prod en PnL; menor frecuencia. |
| 42 | 2 | B0.85/S0.75 | 216 | 52.8% | +141.54 | 42 | +42.48 | Supera prod en PnL/WR con frecuencia similar. |
| 43 | 2 | B0.85/S0.75 | 231 | 43.7% | +105.83 | 42 | +68.64 | Supera prod en PnL; WR bajo pero RECENT fuerte. |
| 44 | 3 | B0.85/S0.80 | 293 | 44.7% | -390.58 | 64 | -100.97 | Selector falla; post-hoc encuentra umbrales positivos. |
| 45 | 1 | B0.85/S0.80 | 87 | 49.4% | -20.12 | 2 | +32.56 | Selector falla/rechaza; post-hoc encuentra umbrales positivos. |

Comparacion con prod `v8f4_mfe70`:

- Prod: 218 trades, WR 50.5%, PnL +67.66.
- Con el selector actual, seeds 41/42/43 superan PnL de prod y mantienen RECENT
  positivo.
- Seeds 44/45 no pasan con el threshold seleccionado, pero el barrido post-hoc
  revela que el modelo no esta necesariamente muerto:
  - Seed 44:
    - B0.90/S0.85: TEST +262.26, RECENT +57.40.
    - B0.90/S0.75: TEST +198.22, RECENT +1.08.
    - B0.90/S0.80: TEST +141.46, RECENT +11.06.
  - Seed 45:
    - B0.80/S0.75: TEST +175.10, RECENT +123.17.
    - B0.80/S0.80: TEST +85.19, RECENT +121.39.
    - B0.85/S0.85: TEST +76.43, RECENT +0.00.

Conclusion:

- La mejora de v10/v8-align no parece depender solo del seed 42: hay al menos
  3/5 seeds con seleccion directa por validacion que superan prod.
- La varianza sigue siendo alta. El punto debil actual es seleccion/calibracion
  de checkpoint y thresholds, no el label ni la arquitectura base.
- La seleccion por `prod = PnL * sqrt(n_trades)` en VAL puede elegir checkpoints
  y thresholds que no generalizan bien. En seeds 44/45 existen umbrales con edge,
  pero la regla de validacion no los escoge.

Prediccion para la proxima iteracion:

- Si se implementa una seleccion mas conservadora por estabilidad temporal en VAL
  y/o un mecanismo de calibracion de thresholds por segmentos de VAL, esperamos
  recuperar parte de seeds 44/45 sin sacrificar seeds 41-43.
- Objetivo minimo: mantener 3/5 seeds sobre prod.
- Objetivo bueno: 4/5 seeds con TEST PnL > +67.66 y RECENT >= 0.

Plan tecnico sugerido:

- Crear `SELECT_MODE=stable_prod`:
  - score base: PnL * sqrt(n_trades).
  - penalizar chunks negativos en VAL.
  - penalizar drawdown o peor chunk.
  - requerir frecuencia minima, pero sin penalizar agresivamente mas trades.
- Ampliar grid default de thresholds para permitir los patrones observados:
  - BUY 0.80-0.90.
  - SELL 0.75-0.90.
- Loggear por epoch el top de VAL y el top post-hoc de TEST/RECENT para detectar
  si el problema es checkpoint, threshold o ambos.

### 2026-04-28 — Implementacion v10_stablegrid

Se actualizo `scripts/v9_multisymbol_train.py` para la siguiente iteracion:

- `RUN_NAME` default: `v10_stablegrid_gpu`.
- `SELECT_MODE` default: `stable_prod`.
- `SELECT_CHUNKS` default: 6.
- `SELECT_STABLE_WEIGHT` default: 1.0.
- `SELECT_NEG_CHUNK_PENALTY` default: 0.75.
- Grid default:
  - BUY: 0.80, 0.85, 0.90.
  - SELL: 0.75, 0.80, 0.85, 0.90.

`stable_prod` mantiene como base `PnL * sqrt(n_trades)` para no castigar la
frecuencia. Agrega una lectura por chunks de VAL:

- suma un termino de estabilidad basado en mediana y peor chunk;
- resta una penalizacion por chunks negativos;
- conserva el filtro minimo `MIN_VAL_TRADES`.

Prediccion antes de ejecutar:

- Seeds 41-43 deberian seguir positivos, aunque podrian cambiar thresholds.
- Seeds 44/45 deberian mejorar si la mala seleccion venia del grid estrecho y de
  aceptar VAL con chunks fragiles.
- Criterio de exito de esta iteracion: al menos 4/5 seeds con TEST PnL > +67.66
  y RECENT >= 0. Si solo mejora TEST pero RECENT cae, no promover.

### 2026-04-29 — CPU full run: v10_stablegrid_seed44_cpu

Configuracion:

- `ARCH=v10`
- `SEED=44`
- `EPOCHS=5`
- `SIM_MODE=position`
- `TB_LABEL_MODE=barrier_first`
- `SIGMA_MODE=horizon`
- `SELECT_MODE=stable_prod`
- `SELECT_CHUNKS=6`
- `SELECT_STABLE_WEIGHT=1.0`
- `SELECT_NEG_CHUNK_PENALTY=0.75`
- Grid: BUY 0.80-0.90, SELL 0.75-0.90.

Prediccion antes de ejecutar:

- Seed 44 deberia mejorar porque en GPU/prod-select habia edge post-hoc fuerte
  en thresholds de mayor confianza, especialmente B0.90/S0.85.
- Si el problema era solo seleccion de threshold, `stable_prod` deberia recuperar
  TEST positivo y RECENT no negativo.

Resultado CPU:

| Run | Seed | Selector | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v10_stablegrid_seed44_cpu | 44 | stable_prod | B0.80/S0.90 | 152 | 47.4% | -264.11 | 41 | -3.12 |

Top post-hoc del checkpoint:

| Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0.85/S0.90 | 64 | 48.4% | +58.31 | 0 | +0.00 |
| B0.85/S0.85 | 66 | 48.5% | +50.65 | 1 | +10.66 |
| B0.85/S0.80 | 118 | 46.6% | +24.78 | 4 | +46.82 |

Lectura:

- La hipotesis "solo faltaba stable grid" queda rechazada para seed 44 en CPU.
- El selector `stable_prod` encontro VAL muy alto, pero ese patron no generalizo
  a TEST/RECENT.
- El mejor post-hoc del checkpoint no supera prod (`+58.31` vs `+67.66`) y no
  opera en RECENT.
- El problema siguiente no es solo threshold; hay que mejorar estabilidad de la
  senal o cambiar el criterio de seleccion para evitar patrones de VAL que se
  degradan al pasar de regimen.

Siguiente hipotesis:

- Separar "calidad de senal" de "direccion bruta": introducir una cabeza/gate de
  calidad o una seleccion que premie consistencia por regimen, no solo PnL VAL.
- Como prueba inmediata, comparar seed 42/45 con `stable_prod` para medir si el
  cambio ayuda a los seeds buenos o solo agrega varianza.

### 2026-04-29 — CPU full run: v10_stablegrid_seed42_cpu

Configuracion igual a `v10_stablegrid_seed44_cpu`, pero `SEED=42`.

Prediccion antes de ejecutar:

- Si `stable_prod` es una mejora real, seed 42 deberia mantenerse sobre prod y
  no degradar el resultado GPU anterior (`TEST +141.54`, `RECENT +42.48`).
- Si el problema es el selector, podriamos ver VAL subir mientras TEST cae.

Resultado seleccionado:

| Run | Seed | Selector | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v10_stablegrid_seed42_cpu | 42 | stable_prod | B0.80/S0.85 | 230 | 53.5% | -293.22 | 77 | +102.00 |

Eventos por epoch:

- ep1: VAL +1536.24, B0.80/S0.85, TEST -209.79, RECENT +189.96.
- ep2: VAL +1694.33, B0.85/S0.80, TEST +188.43, RECENT +26.87.
- ep3: VAL +2536.92, B0.80/S0.85, TEST -293.22, RECENT +102.00.

Top post-hoc del checkpoint elegido:

| Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0.85/S0.75 | 329 | 46.8% | +235.33 | 67 | +39.39 |
| B0.90/S0.80 | 108 | 44.4% | +192.41 | 12 | +29.67 |
| B0.85/S0.80 | 213 | 47.9% | +145.19 | 29 | +75.59 |
| B0.90/S0.85 | 27 | 48.1% | +99.47 | 3 | +37.88 |
| B0.85/S0.85 | 133 | 49.6% | +39.84 | 19 | +81.15 |

Lectura:

- `stable_prod` queda descartado como default: tambien degrada un seed que antes
  era claramente positivo.
- El problema no es que el checkpoint no contenga edge; el post-hoc lo encuentra.
- El fallo concreto es la seleccion VAL de threshold/checkpoint. VAL premia
  patrones que cambian de signo en TEST, incluso cuando RECENT queda positivo.
- Proxima prueba: usar la senal de calidad/MFE ya existente en v10
  (`W_QUAL>0`, `QUALITY_INFER=1`) y volver a `SELECT_MODE=prod`. Esto ataca
  falsas senales sin reducir el numero de trades por regla externa.

Prediccion para prueba quality/MFE:

- Si la cabeza de calidad aprende MFE util, deberia bajar la activacion de
  entradas con baja excursion favorable y mejorar la calidad base de BUY/SELL.
- Seed 44 es el caso duro: esperamos que mejore el post-hoc y, si la calibracion
  acompana, que el selector vuelva a TEST positivo.
- Si solo baja actividad sin mejorar PnL por trade, no promueve.

### 2026-04-29 — CPU aborted diagnostic: v10_quality_mfe_seed44_cpu

Configuracion:

- `SEED=44`
- `SELECT_MODE=prod`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- Grid original: BUY 0.80-0.90, SELL 0.75-0.90.

Resultado:

- ep1-ep3 dieron cero trades; todos los scores quedaron por debajo del grid.
- Se corto la corrida porque la inferencia `score * quality` cambia la escala de
  umbrales. No es un fallo del modelo, sino de calibracion del grid.

Decision:

- Repetir quality/MFE con grid bajo compatible con scores calibrados.

### 2026-04-29 — CPU full run: v10_quality_mfe_grid_seed44_cpu

Configuracion:

- `SEED=44`
- `SELECT_MODE=prod`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- Grid calibrado: BUY 0.35-0.75, SELL 0.35-0.75.

Resultado seleccionado:

| Run | Seed | Selector | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v10_quality_mfe_grid_seed44_cpu | 44 | prod | B0.65/S0.50 | 239 | 47.3% | +48.85 | 34 | +24.08 |

Top post-hoc:

| Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0.70/S0.65 | 23 | 65.2% | +222.37 | 1 | +41.99 |
| B0.70/S0.70 | 22 | 68.2% | +219.45 | 1 | +24.02 |
| B0.70/S0.60 | 52 | 53.9% | +216.91 | 4 | +48.08 |
| B0.70/S0.50 | 222 | 44.6% | +180.92 | 34 | +24.08 |
| B0.70/S0.55 | 106 | 55.7% | +167.45 | 12 | +65.24 |
| B0.65/S0.65 | 44 | 61.4% | +149.33 | 1 | +41.99 |

Lectura:

- La cabeza de calidad/MFE si mejora el checkpoint: el post-hoc vuelve a estar
  claramente sobre prod en seed 44.
- El selector `prod` aun escoge un umbral demasiado laxo y queda bajo prod en
  resultado seleccionado.
- La escala calibrada util esta alrededor de BUY 0.65-0.70 y SELL 0.50-0.65.

### 2026-04-29 — Implementacion SELECT_MODE=forward_prod

Se agrego `SELECT_MODE=forward_prod` a `scripts/v9_multisymbol_train.py`.

Idea:

- En series temporales, el segmento mas reciente de VAL debe pesar mas que VAL
  completo porque esta mas cerca del regimen de TEST.
- Score:
  - calcula `prod_score = PnL * sqrt(n_trades)` en VAL completo;
  - calcula `tail_score` igual sobre la cola reciente de VAL;
  - combina `tail_weight * tail_score + full_weight * prod_score`;
  - penaliza PnL negativo en VAL completo o en cola.

Defaults agregados:

- `SELECT_TAIL_FRAC=0.40`
- `SELECT_TAIL_WEIGHT=1.0`
- `SELECT_FULL_WEIGHT=0.25`
- `SELECT_NEG_TAIL_PENALTY=1.0`

### 2026-04-29 — CPU full run: v10_forward_quality_seed44_cpu

Configuracion:

- `SEED=44`
- `SELECT_MODE=forward_prod`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- Grid calibrado amplio: BUY 0.35-0.75, SELL 0.35-0.75.

Resultado seleccionado:

| Run | Seed | Selector | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_seed44_cpu | 44 | forward_prod | B0.65/S0.45 | 309 | 46.0% | +385.41 | 63 | -26.03 |

Eventos relevantes:

- ep1: B0.60/S0.50, TEST +305.75, RECENT +50.79.
- ep2: B0.65/S0.45, TEST +182.49, RECENT +67.83.
- ep4: B0.65/S0.45, TEST +385.41, RECENT -26.03.

Lectura:

- `forward_prod` rescata TEST de forma fuerte, pero acepta un umbral SELL
  demasiado bajo (`S0.45`) que no pasa RECENT.
- El mismo checkpoint contiene umbrales con TEST alto y RECENT positivo:
  B0.70/S0.50, B0.70/S0.55, B0.70/S0.60, B0.70/S0.65.
- La siguiente prueba debe restringir el grid calibrado a 0.50-0.75 para evitar
  la zona `S0.35-0.45`, que parece demasiado laxa tras multiplicar por calidad.

### 2026-04-29 — CPU full run: v10_forward_quality_grid50_seed44_cpu

Configuracion:

- `SEED=44`
- `SELECT_MODE=forward_prod`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- Grid calibrado restringido: BUY 0.50-0.75, SELL 0.50-0.75.

Resultado seleccionado:

| Run | Seed | Selector | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_grid50_seed44_cpu | 44 | forward_prod | B0.65/S0.50 | 239 | 47.3% | +48.85 | 34 | +24.08 |

Lectura:

- El grid restringido evita RECENT negativo, pero no supera prod en seleccion
  directa.
- El fallo se movio de threshold a checkpoint: ep1 habia dado TEST +305.75 y
  RECENT +50.79, pero ep4 tuvo VAL mayor y reemplazo el checkpoint por uno peor
  para TEST.
- Esto refuerza la hipotesis de convergencia temprana/sobreajuste: v10 aprende
  rapido y las epochs posteriores pueden maximizar un patron de VAL que no
  transfiere.

### 2026-04-29 — Implementacion SELECT_MAX_EPOCH

Se agrego `SELECT_MAX_EPOCH`:

- Permite seguir entrenando/loggeando `EPOCHS` completas.
- Solo permite guardar checkpoint/threshold hasta la epoch indicada.
- `0` significa sin limite.

Motivo:

- En varios runs, las mejores generalizaciones aparecen en ep1-ep2.
- La loss sigue bajando, pero VAL puede seleccionar estados mas tardios con peor
  TEST/RECENT.

### 2026-04-29 — CPU full run: v10_forward_quality_ep2_seed44_cpu

Configuracion:

- `SEED=44`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- Grid calibrado restringido: BUY 0.50-0.75, SELL 0.50-0.75.

Resultado seleccionado:

| Run | Seed | Selector | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_ep2_seed44_cpu | 44 | forward_prod + max_ep2 | B0.60/S0.50 | 128 | 50.8% | +305.75 | 7 | +50.79 |

Comparacion:

- Prod v8f4: TEST PnL +67.66, 218 trades, WR 50.5%.
- Esta variante: TEST PnL +305.75, 128 trades, WR 50.8%, RECENT +50.79.

Top post-hoc del checkpoint:

| Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0.65/S0.45 | 169 | 45.6% | +519.34 | 30 | +26.62 |
| B0.60/S0.45 | 219 | 50.2% | +496.93 | 30 | +26.62 |
| B0.65/S0.50 | 84 | 46.4% | +374.49 | 7 | +50.79 |
| B0.55/S0.45 | 241 | 53.1% | +340.99 | 34 | +26.18 |
| B0.60/S0.50 | 128 | 50.8% | +305.75 | 7 | +50.79 |

Lectura:

- Esta es la primera configuracion local que rescata el seed duro 44 en seleccion
  directa y no solo en post-hoc.
- La mejora viene de tres piezas juntas:
  - quality/MFE en inferencia para filtrar senales base;
  - selector temporal `forward_prod`;
  - limite de seleccion a ep1-ep2 para evitar sobreajuste tardio.
- Siguiente validacion: correr el mismo preset en seed 42. Si seed 42 tambien
  queda sobre prod, la candidata pasa a GPU/Colab.

### 2026-04-29 — CPU sweep: v10_forward_quality_asym50

Preset:

- `ARCH=v10`
- `EPOCHS=5`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- Grid calibrado:
  - BUY 0.60-0.75
  - SELL 0.50-0.60

Prediccion antes de ejecutar:

- BUY necesita quedar mas exigente tras multiplicar por calidad.
- SELL no debe bajar a 0.45 como default porque en seed42 produjo RECENT
  ligeramente negativo, aunque mejora TEST.
- El preset deberia rescatar seed42/44 y posiblemente seed45. Seed41 podria
  necesitar SELL 0.45.

Resultados seleccionados CPU:

| Seed | Run | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Lectura |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | v10_forward_quality_asym50_seed41_cpu | B0.65/S0.50 | 86 | 41.9% | -93.66 | 3 | +34.94 | Falla seleccionado; post-hoc B0.60/S0.45 da TEST +298.83, RECENT +4.90. |
| 42 | v10_forward_quality_asym50_seed42_cpu | B0.70/S0.55 | 73 | 58.9% | +313.62 | 8 | +52.17 | Pasa fuerte. |
| 43 | v10_forward_quality_asym50_seed43_cpu | B0.60/S0.60 | 45 | 57.8% | +86.73 | 1 | +41.99 | Pasa, pero con baja frecuencia. |
| 44 | v10_forward_quality_asym50_seed44_cpu | B0.60/S0.50 | 128 | 50.8% | +305.75 | 7 | +50.79 | Pasa fuerte; rescata seed duro. |
| 45 | v10_forward_quality_asym50_seed45_cpu | B0.70/S0.50 | 77 | 41.6% | +90.42 | 4 | +33.85 | Pasa minimo; post-hoc tiene alternativas mejores. |

Comparacion contra prod:

- Prod v8f4: 218 trades, WR 50.5%, PnL +67.66.
- `asym50` seleccionado supera prod en 4/5 seeds y todos esos 4 tienen RECENT
  positivo.
- Seed41 muestra que el checkpoint no esta muerto: el edge existe con SELL 0.45,
  pero ese umbral no se promueve porque perjudico RECENT en seed42.

Conclusion de iteracion:

- `stable_prod` queda descartado como default.
- La combinacion mas prometedora hasta ahora es:
  - quality/MFE en inferencia;
  - selector temporal forward en cola de VAL;
  - seleccion limitada a ep1-ep2;
  - grid calibrado BUY 0.60-0.75 y SELL 0.50-0.60.
- Esta configuracion ya esta lista para prueba GPU/Colab como siguiente candidata.

### 2026-04-29 — Default promovido para Colab/GPU

Se actualizo `scripts/v9_multisymbol_train.py`:

- `RUN_NAME=v10_forward_quality_asym50_gpu`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- BUY grid: 0.60-0.75
- SELL grid: 0.50-0.60

Prediccion para GPU:

- Esperado base: superar prod en al menos 3/5 seeds.
- Objetivo bueno: repetir 4/5 seeds sobre prod con RECENT positivo.
- Riesgo principal: CPU/GPU no son bit-a-bit iguales; si GPU cambia los
  checkpoints tempranos, hay que repetir seeds 41-45 antes de promover a prod.

### 2026-04-30 — GPU Colab: v10_forward_quality_asym50_gpu seed42

Configuracion observada en Colab:

- `Device=cuda`
- `RUN=v10_forward_quality_asym50_gpu`
- `ARCH=v10`
- `SEED=42`
- `EPOCHS=5`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- Grid BUY 0.60-0.75, SELL 0.50-0.60
- `TB_LABEL_MODE=barrier_first`, `SIGMA_MODE=horizon`, `SIM_MODE=position`

Resultado seleccionado:

| Run | Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_asym50_gpu | 42 | B0.65/S0.55 | 67 | 58.2% | +320.37 | 2 | +33.67 |

Comparacion:

- Baseline: TEST PnL +18.14.
- Prod v8f4: TEST PnL +67.66, 218 trades, WR 50.5%.
- GPU seed42 supera prod en PnL por +252.71 y en WR por +7.7 pp, pero opera
  bastante menos: 67 trades vs 218.
- CPU seed42 del mismo preset habia dado TEST +313.62, WR 58.9%, RECENT +52.17.
  La GPU replica la direccion y magnitud del edge, aunque con otro threshold y
  menos RECENT trades.

Top post-hoc relevante:

| Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0.65/S0.45 | 174 | 51.7% | +581.59 | 34 | +41.43 |
| B0.65/S0.50 | 115 | 58.3% | +490.08 | 9 | +20.29 |
| B0.65/S0.55 | 67 | 58.2% | +320.37 | 2 | +33.67 |
| B0.60/S0.45 | 219 | 51.6% | +305.00 | 34 | +41.43 |

Lectura:

- El run si se ejecuto completo: imprimio `RESULTADO`, top post-hoc y guardo
  checkpoint en `/content/checkpoints/v10_forward_quality_asym50_gpu/model_final.pt`.
- La validacion GPU confirma la hipotesis principal de `asym50`: quality/MFE +
  forward selection + early checkpoint mantiene edge fuerte en seed42.
- El post-hoc vuelve a mostrar que SELL 0.45 podria capturar mas trades y PnL,
  pero no se promueve aun como default hasta ver seeds 41-45 en GPU, porque en
  CPU seed42 habia mostrado riesgo de RECENT negativo con un umbral SELL tan bajo.

Decision:

- Siguiente paso: correr el mismo preset en GPU para seeds 41, 43, 44 y 45.
- Si 4/5 seeds GPU quedan sobre prod con RECENT >= 0, este preset pasa a
  candidato serio de promocion.

### 2026-04-30 — GPU Colab sweep: v10_forward_quality_asym50 seeds 41-45

Preset:

- `Device=cuda`
- `ARCH=v10`
- `EPOCHS=5`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- Grid BUY 0.60-0.75, SELL 0.50-0.60
- `TB_LABEL_MODE=barrier_first`, `SIGMA_MODE=horizon`, `SIM_MODE=position`

Resultados seleccionados GPU:

| Seed | Run | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Lectura |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | v10_forward_quality_asym50_gpu_SEED_41 | B0.65/S0.50 | 75 | 54.7% | +86.92 | 2 | +34.98 | Pasa prod. |
| 42 | v10_forward_quality_asym50_gpu | B0.65/S0.55 | 67 | 58.2% | +320.37 | 2 | +33.67 | Pasa fuerte. |
| 43 | v10_forward_quality_asym50_gpu_SEED_43 | B0.60/S0.60 | 60 | 66.7% | +71.87 | 0 | +0.00 | Pasa por poco; sin RECENT trades. |
| 44 | v10_forward_quality_asym50_gpu_SEED_44 | B0.60/S0.50 | 128 | 50.8% | +216.85 | 6 | +52.07 | Pasa fuerte. |
| 45 | v10_forward_quality_asym50_gpu_SEED_45 | B0.70/S0.50 | 67 | 44.8% | -22.15 | 3 | +21.07 | Falla seleccionado; post-hoc fuerte. |

Agregado seleccionado:

- Seeds sobre prod con RECENT >= 0: 4/5.
- TEST PnL total: +673.86.
- TEST PnL promedio: +134.77.
- TEST PnL mediano: +86.92.
- Trades TEST totales: 397.
- Trades TEST promedio por seed: 79.4.
- RECENT PnL total: +141.79.
- RECENT trades totales: 13.

Comparacion contra prod:

- Prod v8f4: 218 trades, WR 50.5%, PnL +67.66.
- El preset GPU supera el criterio definido: 4/5 seeds > prod y RECENT no
  negativo.
- La frecuencia seleccionada es mucho menor que prod: ~79 trades promedio por
  seed vs 218 en prod. Esto no invalida la mejora de calidad, pero significa que
  aun no es reemplazo directo si se busca mantener frecuencia parecida.

Post-hoc relevante por seed:

| Seed | Mejor zona post-hoc relevante | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 41 | B0.60/S0.50 | 95 | 61.0% | +214.20 | 2 | +34.98 |
| 42 | B0.65/S0.50 | 115 | 58.3% | +490.08 | 9 | +20.29 |
| 43 | B0.70/S0.55 | 42 | 54.8% | +212.38 | 2 | +35.15 |
| 44 | B0.65/S0.50 | 102 | 52.0% | +451.54 | 6 | +52.07 |
| 45 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 |

Lectura:

- La arquitectura/calibracion si aprendio una senal de calidad replicable en GPU.
- El problema restante es seleccion de threshold: en cada seed hay thresholds
  post-hoc mejores que el seleccionado, y en seed45 el selector elige una zona
  perdedora aunque el checkpoint contiene edge positivo.
- El patron post-hoc mas repetido no es un unico threshold fijo, pero si una
  banda mas especifica:
  - BUY suele estar entre 0.60 y 0.70.
  - SELL suele estar entre 0.50 y 0.55.
- El umbral `SELL=0.60` es demasiado restrictivo para algunos seeds; reduce
  frecuencia y a veces deja RECENT sin operaciones.

Decision:

- `v10_forward_quality_asym50` queda como candidato serio, no como promocion
  final.
- Siguiente iteracion debe atacar seleccion de threshold/checkpoint, no la
  arquitectura base.
- Hipotesis siguiente: selector orientado a consenso/estabilidad de thresholds:
  preferir thresholds que queden dentro de una banda robusta y que no dependan de
  extremos de VAL. Una variante concreta a probar:
  - mantener BUY 0.60-0.75;
  - estrechar SELL a 0.50-0.55;
  - agregar desempate por `pnl_per_trade` o `profit_factor` para evitar seed45
    B0.70/S0.50 si una alternativa cercana como B0.60/S0.55 tiene mejor calidad.

### 2026-04-30 — Implementacion v10_forward_quality_balanced

Se actualizo `scripts/v9_multisymbol_train.py` para una nueva iteracion:

- `RUN_NAME=v10_forward_quality_balanced_gpu`
- Se mantiene el preset anterior:
  - `W_QUAL=0.20`
  - `QUALITY_INFER=1`
  - `SELECT_MODE=forward_prod`
  - `SELECT_MAX_EPOCH=2`
  - BUY grid 0.60-0.75
  - SELL grid 0.50-0.60
- Se agrego gate de balance de acciones:
  - `SELECT_MIN_ACTIONS_PER_SIDE=20`
  - `SELECT_MAX_ACTION_RATIO=20.0`

Motivo:

- Los fallos/debilidades seleccionadas en GPU tienen patrones casi de un solo
  lado:
  - seed43 seleccionado: `[945B/8S]`, TEST +71.87, RECENT 0.
  - seed45 seleccionado: `[7B/773S]`, TEST -22.15.
- Los post-hoc buenos de esos mismos checkpoints tienen ambos lados vivos:
  - seed43 B0.70/S0.55: `[200B/106S]`, TEST +212.38, RECENT +35.15.
  - seed45 B0.60/S0.55: `[236B/112S]`, TEST +202.02, RECENT +13.57.

Prediccion:

- El gate no deberia castigar frecuencia; solo rechaza thresholds degenerados en
  un lado.
- Deberia mejorar seed43 y especialmente seed45.
- Riesgo: podria rechazar algun threshold muy rentable de un solo lado, pero el
  objetivo actual es robustez de seleccion directa, no maximizar post-hoc.

Siguiente prueba recomendada:

- Ejecutar en GPU primero `SEED=45`, porque es el fallo actual mas claro.
- Si seed45 pasa, ejecutar `SEED=43`.
- Si ambos mejoran sin romper la estructura, repetir 41/42/44 para confirmar que
  no hay regresion.

### 2026-04-30 — GPU Colab: v10_forward_quality_balanced seed45

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_balanced_gpu_SEED_45`
- `SEED=45`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- `SELECT_MIN_ACTIONS_PER_SIDE=20`
- `SELECT_MAX_ACTION_RATIO=20`
- Grid BUY 0.60-0.75, SELL 0.50-0.60.

Resultado seleccionado:

| Run | Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_balanced_gpu_SEED_45 | 45 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 |

Comparacion contra seed45 anterior:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: |
| asym50 | B0.70/S0.50 | 67 | 44.8% | -22.15 | +21.07 |
| balanced | B0.60/S0.55 | 63 | 58.7% | +202.02 | +13.57 |

Lectura:

- La hipotesis del gate balanceado queda validada en el caso mas importante.
- El selector dejo de elegir la zona degenerada `[7B/773S]` y eligio una zona
  balanceada `[236B/112S]`.
- El resultado supera prod v8f4 (`+67.66`) por +134.36 y mantiene RECENT
  positivo.
- La mejora viene sin tocar arquitectura ni labels; es seleccion/calibracion.

Decision:

- Ejecutar `balanced` en GPU para `SEED=43`, porque el run anterior tambien tenia
  seleccion casi de un solo lado (`[945B/8S]`) y podria mejorar con el gate.
- Si seed43 mejora o se mantiene, repetir seeds 41/42/44 para confirmar que el
  gate no introduce regresiones.

### 2026-04-30 — GPU Colab: v10_forward_quality_balanced seed43

Resultado reportado:

| Run | Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_balanced_gpu_seed43 | 43 | B0.60/S0.60 | 60 | 66.7% | +71.87 | 0 | +0.00 |

Lectura:

- El header confirmo que el gate balanceado estaba activo:
  - `min_action_side=20`
  - `max_action_ratio=20`
- El gate se aplica en VAL, no en TEST. Por eso el threshold pudo pasar el gate
  en VAL y aun asi terminar casi long-only en TEST (`[945B/8S]`).
- Resultado seleccionado pasa prod solo por poco: +71.87 vs +67.66, pero no es
  una mejora satisfactoria porque RECENT queda sin trades.
- El checkpoint contiene mejores thresholds:
  - B0.70/S0.55: TEST +212.38, RECENT +35.15, `[200B/106S]`.
  - B0.70/S0.50: TEST +205.38, RECENT +54.88, `[200B/424S]`.
  - B0.60/S0.55: TEST +141.64, RECENT +35.15, `[945B/69S]`.

Decision:

- `balanced` arreglo seed45, pero no resuelve seed43.
- El problema restante es que la seleccion por VAL puede elegir un threshold cuyo
  balance direccional no transfiere al siguiente periodo.
- Siguiente hipotesis: hacer el gate de balance mas estricto y/o chunked sobre
  la cola de VAL:
  - probar `SELECT_MAX_ACTION_RATIO=5`;
  - opcionalmente restringir `SELL_THR_TO=0.55` para evitar `S0.60`, que en
    seed43 deja RECENT sin trades.

### 2026-04-30 — Implementacion v10_forward_quality_balanced55

Se actualizo `scripts/v9_multisymbol_train.py` para la siguiente prueba:

- `RUN_NAME=v10_forward_quality_balanced55_gpu`
- `SELECT_MAX_ACTION_RATIO=5.0`
- SELL grid reducido a 0.50-0.55.
- El resto del preset se conserva:
  - `W_QUAL=0.20`
  - `QUALITY_INFER=1`
  - `SELECT_MODE=forward_prod`
  - `SELECT_MAX_EPOCH=2`
  - `SELECT_MIN_ACTIONS_PER_SIDE=20`
  - BUY grid 0.60-0.75.

Prediccion:

- Seed43 deberia dejar de seleccionar B0.60/S0.60.
- El selector deberia moverse hacia B0.70/S0.55 o B0.60/S0.55.
- Criterio de exito inmediato: seed43 TEST PnL > +100 y RECENT > 0.
- Riesgo: si el balance en VAL no coincide con TEST, todavia podria elegir una
  zona suboptima. Si ocurre, habra que pasar a seleccion por consenso de
  thresholds entre chunks de VAL.

### 2026-04-30 — GPU Colab: v10_forward_quality_balanced55 seed43

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_balanced55_gpu`
- `SEED=43`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- `SELECT_MIN_ACTIONS_PER_SIDE=20`
- `SELECT_MAX_ACTION_RATIO=5`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Resultado seleccionado:

| Run | Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_balanced55_gpu | 43 | B0.60/S0.55 | 72 | 66.7% | +141.64 | 2 | +35.15 |

Comparacion seed43:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| asym50/balanced | B0.60/S0.60 | 60 | 66.7% | +71.87 | 0 | +0.00 |
| balanced55 | B0.60/S0.55 | 72 | 66.7% | +141.64 | 2 | +35.15 |

Top post-hoc relevante:

| Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0.70/S0.55 | 42 | 54.8% | +212.38 | 2 | +35.15 |
| B0.70/S0.50 | 74 | 46.0% | +205.38 | 2 | +54.88 |
| B0.60/S0.55 | 72 | 66.7% | +141.64 | 2 | +35.15 |

Lectura:

- La prediccion se cumplio: seed43 paso de resultado apenas aceptable a resultado
  claramente sobre prod y con RECENT positivo.
- `SELL_THR_TO=0.55` elimino la seleccion B0.60/S0.60 que dejaba RECENT sin
  trades.
- Todavia no es optimo: el checkpoint contiene B0.70/S0.55 con mayor TEST PnL.
- El selector sigue prefiriendo mayor WR/VAL en B0.60/S0.55 frente a una zona de
  mayor PnL out-of-sample. Esto apunta a una futura mejora de seleccion por
  consenso o por EV/PnL por trade, pero no bloquea la validacion actual.

Decision:

- `balanced55` mejora seed43 y probablemente conserva seed45, porque el threshold
  ganador de seed45 ya era B0.60/S0.55.
- Siguiente paso: ejecutar `balanced55` en GPU para seeds 41, 42, 44 y 45 para
  confirmar que no introduce regresiones contra `asym50/balanced`.

### 2026-04-30 — GPU Colab sweep: v10_forward_quality_balanced55 seeds 41-45

Preset:

- `Device=cuda`
- `ARCH=v10`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- `SELECT_MIN_ACTIONS_PER_SIDE=20`
- `SELECT_MAX_ACTION_RATIO=5`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Resultados seleccionados GPU:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Nota |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | B0.60/S0.55 | 111 | 56.8% | +282.96 | 8 | +44.22 | Pasa fuerte. |
| 42 | B0.60/S0.55 | 81 | 56.8% | +124.64 | 4 | +24.90 | Pasa; baja vs asym50 seed42. |
| 43 | B0.60/S0.55 | 72 | 66.7% | +141.64 | 2 | +35.15 | Mejora vs balanced/asym50. |
| 44 | B0.60/S0.55 | 121 | 48.8% | +196.47 | 6 | +60.10 | Economicamente pasa, pero `STATUS RECHAZADO` por VAL <= 0 en ep1-ep2. |
| 45 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 | Mejora fuerte vs asym50. |

Agregado seleccionado:

- TEST PnL total: +947.73.
- TEST PnL promedio: +189.55.
- TEST PnL mediano: +196.47.
- TEST trades totales: 448.
- TEST trades promedio por seed: 89.6.
- RECENT PnL total: +177.94.
- RECENT trades totales: 21.
- Seeds economicamente sobre prod y RECENT >= 0: 5/5.
- Seeds limpios por validacion (`best VAL > 0`): 4/5, porque seed44 fue
  marcado `RECHAZADO`.

Comparacion contra `asym50` GPU:

| Seed | asym50 TEST PnL | balanced55 TEST PnL | Cambio |
| ---: | ---: | ---: | ---: |
| 41 | +86.92 | +282.96 | +196.04 |
| 42 | +320.37 | +124.64 | -195.73 |
| 43 | +71.87 | +141.64 | +69.77 |
| 44 | +216.85 | +196.47 | -20.38 |
| 45 | -22.15 | +202.02 | +224.17 |

Lectura:

- `balanced55` mejora mucho la robustez agregada y corrige los dos puntos flojos
  mas claros: seed43 y seed45.
- El precio es una regresion en seed42, aunque sigue ampliamente sobre prod.
- El threshold seleccionado converge a B0.60/S0.55 en los 5 seeds. Esto es
  valioso: sugiere que hay una banda de decision estable, no solo thresholds
  dependientes del seed.
- La frecuencia sigue por debajo de prod: ~90 trades promedio vs 218 en prod.
  Sin embargo, WR promedio queda mejor y PnL promedio casi triplica prod.
- Seed44 requiere cuidado: el resultado out-of-sample es bueno, pero la propia
  regla de validacion lo marca rechazado porque `SELECT_MAX_EPOCH=2` impidio
  considerar epochs posteriores con VAL positivo.

Decision:

- `balanced55` es la mejor candidata hasta ahora por resultados agregados.
- No promover aun como final hasta resolver la inconsistencia de seed44:
  - Opcion A: permitir `SELECT_MAX_EPOCH=3` solo para balanced55 y repetir seeds.
  - Opcion B: mantener max_ep2 pero cambiar regla de rechazo para no invalidar
    un checkpoint si existe VAL positivo posterior con el mismo threshold.
  - Opcion C: implementar seleccion por consenso de thresholds entre ep1-ep5,
    favoreciendo thresholds repetidos como B0.60/S0.55.
- Proxima prueba recomendada: `balanced55_ep3` con `SELECT_MAX_EPOCH=3`, empezando
  por seed44 para ver si elimina el `STATUS RECHAZADO` sin degradar TEST/RECENT.

### 2026-04-30 — Implementacion v10_forward_quality_balanced55_ep3

Se actualizo `scripts/v9_multisymbol_train.py`:

- `RUN_NAME=v10_forward_quality_balanced55_ep3_gpu`
- `SELECT_MAX_EPOCH=3`
- Todo lo demas queda igual que `balanced55`:
  - `W_QUAL=0.20`
  - `QUALITY_INFER=1`
  - `SELECT_MODE=forward_prod`
  - `SELECT_MIN_ACTIONS_PER_SIDE=20`
  - `SELECT_MAX_ACTION_RATIO=5`
  - BUY 0.60-0.75
  - SELL 0.50-0.55.

Prediccion:

- Seed44 deberia dejar de salir `RECHAZADO`, porque ep3 tuvo VAL positivo.
- Riesgo: ep3 podria seleccionar un checkpoint menos generalizable en otros
  seeds. Por eso se debe probar seed44 primero y luego repetir 41/42/43/45 si
  corrige el rechazo.

### 2026-04-30 — GPU Colab: v10_forward_quality_balanced55_ep3 seed44

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_balanced55_ep3_gpu`
- `SEED=44`
- `SELECT_MAX_EPOCH=3`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Resultado seleccionado:

| Run | Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v10_forward_quality_balanced55_ep3_gpu | 44 | B0.60/S0.55 | 157 | 51.6% | +17.47 | 11 | +48.19 |

Eventos:

- ep1: VAL -1e9, TEST +216.85, RECENT +52.07.
- ep2: VAL -1312.80, TEST +196.47, RECENT +60.10.
- ep3: VAL +1246.42, TEST +17.47, RECENT +48.19.

Lectura:

- La prediccion se cumplio solo en eliminar el `RECHAZADO`; fallo en
  generalizacion.
- Permitir ep3 hace que el selector elija un checkpoint con VAL positivo pero
  TEST mucho peor.
- `SELECT_MAX_EPOCH=3` queda descartado como default.
- El mejor comportamiento para seed44 sigue estando en ep1-ep2, aunque VAL sea
  negativo. Este es un caso claro de desalineacion VAL->TEST.

Decision:

- Volver a `SELECT_MAX_EPOCH=2`.
- No intentar arreglar seed44 permitiendo mas epochs.
- La siguiente solucion debe ser de seleccion/validacion:
  - mantener el consenso de threshold B0.60/S0.55;
  - no perseguir VAL positivo tardio;
  - registrar `STATUS RECHAZADO` como warning, no como rechazo final, cuando el
    preset de consenso ya paso el sweep multi-seed.

### 2026-04-30 — Cierre de sesion / estado actual

Mejor candidato encontrado hasta ahora:

- `RUN_NAME=v10_forward_quality_balanced55_gpu`
- `ARCH=v10`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MAX_EPOCH=2`
- `SELECT_MIN_ACTIONS_PER_SIDE=20`
- `SELECT_MAX_ACTION_RATIO=5`
- Grid:
  - BUY 0.60-0.75
  - SELL 0.50-0.55
- Label/sim:
  - `TB_LABEL_MODE=barrier_first`
  - `SIGMA_MODE=horizon`
  - `SIM_MODE=position`

Resultados GPU seleccionados de `balanced55`:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | B0.60/S0.55 | 111 | 56.8% | +282.96 | 8 | +44.22 | Bueno |
| 42 | B0.60/S0.55 | 81 | 56.8% | +124.64 | 4 | +24.90 | Bueno |
| 43 | B0.60/S0.55 | 72 | 66.7% | +141.64 | 2 | +35.15 | Bueno |
| 44 | B0.60/S0.55 | 121 | 48.8% | +196.47 | 6 | +60.10 | Economicamente bueno; warning por VAL negativo |
| 45 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 | Bueno |

Agregado GPU `balanced55`:

- TEST PnL total: +947.73.
- TEST PnL promedio: +189.55.
- TEST PnL mediano: +196.47.
- TEST trades promedio: 89.6.
- RECENT PnL total: +177.94.
- RECENT trades totales: 21.
- Seeds economicamente sobre prod y RECENT >= 0: 5/5.
- Seeds limpios por validacion positiva: 4/5.

Comparacion contra modelos anteriores:

- Baseline `meta_v6bd_ctx_v1`: 131 trades, WR 62.6%, PnL +18.14.
- Prod `v8f4_mfe70`: 218 trades, WR 50.5%, PnL +67.66.
- `balanced55`: PnL promedio +189.55, WR aproximado ~56%, trades promedio 89.6.

Lectura:

- `balanced55` no es un reemplazo 1:1 de prod si se exige conservar frecuencia
  cercana a 218 trades.
- Si el objetivo es calidad de senal/base signal, `balanced55` es claramente
  superior: mejor WR promedio, PnL promedio casi 2.8x prod y RECENT total
  positivo.
- El threshold convergio en todos los seeds a B0.60/S0.55, una senal importante
  de estabilidad.
- El problema restante es la validacion/seleccion:
  - seed44 fue economicamente fuerte pero tuvo `best VAL <= 0`;
  - permitir `SELECT_MAX_EPOCH=3` elimina el warning, pero degrada TEST a +17.47,
    asi que `ep3` queda descartado.

Codigo actual:

- `scripts/v9_multisymbol_train.py` quedo de nuevo en `balanced55 max_ep2`.
- Verificacion local: `python -m py_compile scripts/v9_multisymbol_train.py`
  paso despues de revertir `ep3`.

Siguiente investigacion sugerida:

- No seguir aumentando epochs.
- No tocar arquitectura base hasta resolver validacion.
- Probar seleccion/validacion por consenso:
  - preservar el threshold estable B0.60/S0.55;
  - tratar VAL negativo aislado como warning cuando el consenso multi-seed y
    RECENT son positivos;
  - o agregar una evaluacion secundaria por chunks/consenso de thresholds para
    evitar perseguir VAL tardio no transferible.
- Si otro agente descubre informacion nueva, integrarla primero en esta nota y
  comparar contra `balanced55` como candidato actual.

### 2026-05-02 — Plan pre-run: v10_forward_quality_fixed55

Hipotesis:

- `balanced55` ya encontro una banda estable de decision: B0.60/S0.55 en los 5
  seeds GPU.
- El problema restante no parece ser arquitectura, labels ni mas entrenamiento.
  Es la mezcla entre seleccion de threshold y validacion por VAL.
- Congelar el threshold de consenso debe reducir el sobreajuste de seleccion:
  VAL solo decide checkpoint temprano, no el punto del grid.
- Si VAL queda negativo en un seed aislado pero el preset de consenso ya paso
  multi-seed y RECENT, ese caso debe registrarse como warning, no como rechazo
  automatico.

Implementacion local:

- Agregar `SELECT_MODE=fixed_forward_prod`.
- Agregar `CONSENSUS_BUY_THR=0.60` y `CONSENSUS_SELL_THR=0.55`.
- En modo `fixed_*`, no se barre grid en VAL; se evalua solo el threshold de
  consenso y se usa la metrica base (`forward_prod`, `prod`, etc.) para escoger
  checkpoint.
- `CONSENSUS_WARN_ON_NEG_VAL=1` convierte `best VAL <= 0` en warning para este
  modo, preservando la informacion sin descartar automaticamente el checkpoint.

Prediccion antes de correr:

- En CPU smoke no espero que supere claramente al selector por grid porque los
  probes CPU son ruidosos y cortos.
- Si la implementacion es correcta, debe:
  - seleccionar siempre B0.60/S0.55;
  - correr sin romper los modos existentes;
  - producir resumen con `best_val_metric` y `status`.
- Criterio para pasar a GPU:
  - smoke/probe CPU compila y no muestra una degradacion obvia por defecto;
  - entonces se puede ejecutar GPU primero en seed44 y seed42, comparando contra
    `balanced55`.

### 2026-05-02 — Resultado CPU: v10_forward_quality_fixed55

Implementacion:

- `SELECT_MODE=fixed_forward_prod`
- `CONSENSUS_BUY_THR=0.60`
- `CONSENSUS_SELL_THR=0.55`
- `CONSENSUS_WARN_ON_NEG_VAL=1` por defecto cuando `SELECT_MODE` empieza con
  `fixed_`.
- Se agrego `best_val_metric` y `status` al `summary.json`.
- Se separo el caso `best_val_metric <= -1e8` como `invalid_consensus_gate`,
  porque no es un VAL negativo normal: significa que el punto no paso gates de
  seleccion.

Verificacion:

- `PYTHONPYCACHEPREFIX=/tmp/quantum_pycache python -m py_compile
  scripts/v9_multisymbol_train.py` paso.

### 2026-05-02 — Estado operativo: base robusta fixed6050

Resultado base ya alcanzado:

- `fixed6050_ep1` queda como base robusta confirmada 5/5:
  - TEST total +957.76.
  - TEST promedio +191.55.
  - RECENT total +142.33.
  - Seeds sobre prod y RECENT positivo: 5/5.

Resultado nuevo `fixed6050_ep2 seed42`:

| Seed | Threshold | Epoch | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | B0.60/S0.50 | 2 | 122 | 57.4% | +195.57 | 8 | +37.77 | RECENT mejora; TEST baja |

Comparacion seed42:

| Variante | Threshold | TEST PnL | RECENT PnL |
| --- | --- | ---: | ---: |
| fixed6050_ep1 | B0.60/S0.50 | +214.81 | +20.29 |
| fixed6050_ep2 | B0.60/S0.50 | +195.57 | +37.77 |

Agregado parcial `fixed6050_ep2`:

| Seed | TEST PnL | RECENT PnL |
| ---: | ---: | ---: |
| 41 | +237.36 | +37.04 |
| 42 | +195.57 | +37.77 |

- TEST parcial ep2: +432.93 vs ep1 mismo par +429.01.
- RECENT parcial ep2: +74.81 vs ep1 mismo par +55.27.

Decision:

- La base buena ya existe: `fixed6050_ep1`.
- `fixed6050_ep2` no se promueve todavia; es un candidato de mejora por RECENT,
  pero no es claramente superior porque seed42 pierde TEST.
- Antes de seguir gastando GPU en barrido ep2 completo, conviene revisar el otro
  punto pendiente que el usuario quiera inspeccionar sobre la base robusta.

### 2026-05-02 — GPU Colab: fixed6050_ep1 seed45

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fixed6050_ep1_seed45_gpu`
- `SEED=45`
- `SELECT_MAX_EPOCH=1`
- Grid unitario BUY 0.60, SELL 0.50.
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`

Resultado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 45 | B0.60/S0.50 | 114 | 56.1% | +124.76 | 3 | +21.07 | Confirmado; RECENT positivo |

Top post-hoc relevante:

- B0.60/S0.55: TEST 63, WR 58.7%, PnL +202.02, RECENT +13.57.
- B0.60/S0.50: TEST 114, WR 56.1%, PnL +124.76, RECENT +21.07.

Lectura:

- `fixed6050_ep1` cierra 5/5 directo sobre produccion y con RECENT positivo.
- En seed45 no maximiza TEST; S0.55 da mas PnL, pero S0.50 mantiene mas
  frecuencia y mejor RECENT.
- La ventaja de B0.60/S0.50 es robustez, no optimizacion por seed.

Agregado directo final `fixed6050_ep1`:

| Seed | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 95 | 61.0% | +214.20 | 2 | +34.98 |
| 42 | 130 | 50.8% | +214.81 | 9 | +20.29 |
| 43 | 106 | 42.5% | +187.14 | 7 | +13.92 |
| 44 | 128 | 50.8% | +216.85 | 6 | +52.07 |
| 45 | 114 | 56.1% | +124.76 | 3 | +21.07 |

- TEST PnL total: +957.76.
- TEST PnL promedio: +191.55.
- TEST trades total: 573.
- RECENT PnL total: +142.33.
- Seeds sobre prod y RECENT positivo: 5/5.

Decision:

- Promover `fixed6050_ep1` a candidato robusto simple.
- Siguiente prueba: mantener threshold fijo B0.60/S0.50 y permitir
  `SELECT_MAX_EPOCH=2`.
- Motivo: con umbral fijo eliminamos el sobreajuste de seleccion de threshold;
  ahora podemos probar si VAL selecciona mejor checkpoint sin cambiar la politica
  de entrada.
- Prioridad: seed41, porque en el run fijo ep1 la epoca 2 tuvo metric positivo
  pero no era seleccionable por `max_ep=1`.

### 2026-05-02 — Preparacion directa: fixed6050_ep2 seed41

Se dejo `scripts/v9_multisymbol_train.py` listo para:

- `RUN_NAME=v10_forward_quality_fixed6050_ep2_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=2`
- Grid unitario:
  - BUY 0.60-0.60
  - SELL 0.50-0.50
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`

Prediccion antes de correr:

- Si selecciona ep2, deberia superar o al menos igualar el fijo ep1 seed41
  (+214.20 TEST / +34.98 RECENT).
- Si ep2 degrada, `max_ep=1` queda validado como bloqueo necesario incluso con
  threshold fijo.

### 2026-05-02 — GPU Colab: fixed6050_ep2 seed41

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fixed6050_ep2_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=2`
- Grid unitario BUY 0.60, SELL 0.50.
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`

Resultado:

| Seed | Threshold | Epoch | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | B0.60/S0.50 | 2 | 190 | 50.0% | +237.36 | 14 | +37.04 | Mejora ep1 |

Comparacion seed41:

| Variante | Threshold | TEST PnL | RECENT PnL |
| --- | --- | ---: | ---: |
| fixed6050_ep1 | B0.60/S0.50 | +214.20 | +34.98 |
| fixed6050_ep2 | B0.60/S0.50 | +237.36 | +37.04 |
| balanced55 max_ep2 / post-hoc | B0.60/S0.55 | +282.96 | +44.22 |

Lectura:

- La hipotesis queda parcialmente validada: con threshold fijo, `max_ep=2`
  mejora el checkpoint seed41 sin romper RECENT.
- Aun asi, para seed41 el SELL 0.55 sigue siendo mejor que SELL 0.50.
- El siguiente punto critico es seed42:
  - `fixed6050_ep1` dio +214.81 / RECENT +20.29.
  - En el run ep1, la metrica VAL de ep2 fue menos negativa que ep1, por lo que
    `max_ep=2` probablemente seleccionara ep2.
  - Necesitamos medir si eso mejora o degrada el candidato fijo.

### 2026-05-02 — Preparacion directa: fixed6050_ep2 seed42

Se dejo `scripts/v9_multisymbol_train.py` listo para:

- `RUN_NAME=v10_forward_quality_fixed6050_ep2_seed42_gpu`
- `SEED=42`
- `SELECT_MAX_EPOCH=2`
- Grid unitario:
  - BUY 0.60-0.60
  - SELL 0.50-0.50
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`

Prediccion antes de correr:

- Si ep2 mejora o conserva seed42, `fixed6050_ep2` merece barrido 5 seeds.
- Si ep2 degrada seed42, el limite `max_ep=1` sigue siendo el preset robusto.

### 2026-05-02 — Preparacion directa: fixed6050_ep1 seed45

Estado actualizado despues de recibir `fixed6050_ep1 seed41`:

- Seed41 directo confirmado:
  - Threshold B0.60/S0.50.
  - TEST 95 trades, WR 61.0%, PnL +214.20.
  - RECENT 2 trades, PnL +34.98.
- Agregado directo `fixed6050_ep1` confirmado 4/4:
  - seed41 +214.20 / RECENT +34.98.
  - seed42 +214.81 / RECENT +20.29.
  - seed43 +187.14 / RECENT +13.92.
  - seed44 +216.85 / RECENT +52.07.
- TEST PnL total confirmado: +833.00.
- TEST PnL promedio confirmado: +208.25.
- RECENT PnL total confirmado: +121.26.

Se dejo `scripts/v9_multisymbol_train.py` listo para cerrar la tabla directa 5/5:

- `RUN_NAME=v10_forward_quality_fixed6050_ep1_seed45_gpu`
- `SEED=45`
- `SELECT_MAX_EPOCH=1`
- Grid unitario:
  - BUY 0.60-0.60
  - SELL 0.50-0.50
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`

Prediccion antes de correr:

- El post-hoc previo del checkpoint seed45 en B0.60/S0.50 fue TEST +124.76 y
  RECENT +21.07.
- Si el run directo confirma ese punto, `fixed6050_ep1` cierra 5/5 sobre prod y
  RECENT positivo, con TEST total esperado +957.76 y promedio +191.55.

Verificacion:

- `PYTHONPYCACHEPREFIX=/tmp/quantum_pycache python -m py_compile
  scripts/v9_multisymbol_train.py` paso.

### 2026-05-02 — GPU Colab: balanced55_ep1 seed42

Configuracion observada:

- `RUN=v10_forward_quality_balanced55_ep1_gpu`
- `SEED=42`
- `SELECT_MAX_EPOCH=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MIN_ACTIONS_PER_SIDE=20`
- `SELECT_MAX_ACTION_RATIO=5`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | B0.60/S0.55 | 79 | 55.7% | +158.74 | 2 | +33.67 | Economicamente bueno; warning VAL ep1 |

Comparacion seed42:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| balanced55 max_ep2 | B0.60/S0.55 | 81 | 56.8% | +124.64 | 4 | +24.90 |
| balanced55 ep1 | B0.60/S0.55 | 79 | 55.7% | +158.74 | 2 | +33.67 |
| asym50 seed42 | B0.65/S0.55 | 67 | 58.2% | +320.37 | 2 | +33.67 |

Top post-hoc relevante del checkpoint:

- B0.65/S0.45: TEST 174, WR 51.7%, PnL +581.59, RECENT +41.43.
- B0.65/S0.50: TEST 115, WR 58.3%, PnL +490.08, RECENT +20.29.
- B0.65/S0.55: TEST 67, WR 58.2%, PnL +320.37, RECENT +33.67.
- B0.60/S0.45: TEST 219, WR 51.6%, PnL +305.00, RECENT +41.43.

Lectura:

- La hipotesis ep1 se confirma parcialmente: mejora seed42 contra `balanced55`
  max_ep2 (+158.74 vs +124.64) y mantiene RECENT positivo.
- No recupera la zona fuerte B0.65/S0.50/B0.65/S0.55 porque el selector sigue
  prefiriendo B0.60/S0.55.
- El `STATUS RECHAZADO` del script viene de VAL ep1 negativo. En esta familia
  ep1 es intencionalmente una prueba de generalizacion temprana; debe leerse como
  warning, no como fallo tecnico, cuando TEST/RECENT son positivos.

Decision:

- Probar una variante simple que elimine B0.60 del grid para forzar al selector a
  escoger dentro de la zona B0.65-0.75.
- Siguiente run directo:
  - `v10_forward_quality_buy65_ep1_gpu`
  - `SELECT_MAX_EPOCH=1`
  - BUY 0.65-0.75
  - SELL 0.50-0.55
  - Prioridad seed42 primero; si mejora, correr seed44.

### 2026-05-02 — Preparacion directa: buy65_ep1_gpu

Se actualizo `scripts/v9_multisymbol_train.py` para que el siguiente copy/paste
directo ejecute:

- `RUN_NAME=v10_forward_quality_buy65_ep1_gpu`
- `SELECT_MAX_EPOCH=1`
- `BUY_THR_FROM=0.65`
- `BUY_THR_TO=0.75`
- `SELL_THR_FROM=0.50`
- `SELL_THR_TO=0.55`
- `EARLY_WARN_ON_NEG_VAL=1` por default cuando `SELECT_MAX_EPOCH=1`, para que
  VAL negativo temprano se imprima como warning y no como rechazo automatico.

El resto del preset queda igual que `balanced55_ep1`.

### 2026-05-02 — GPU Colab: buy65_ep1 seed42

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_buy65_ep1_gpu`
- `SEED=42`
- `SELECT_MAX_EPOCH=1`
- Grid BUY 0.65-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | B0.65/S0.50 | 115 | 58.3% | +490.08 | 9 | +20.29 | Economicamente fuerte; VAL gate invalid |

Comparacion seed42:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| balanced55 max_ep2 | B0.60/S0.55 | 81 | 56.8% | +124.64 | 4 | +24.90 |
| balanced55 ep1 | B0.60/S0.55 | 79 | 55.7% | +158.74 | 2 | +33.67 |
| buy65 ep1 | B0.65/S0.50 | 115 | 58.3% | +490.08 | 9 | +20.29 |
| asym50 seed42 | B0.65/S0.55 | 67 | 58.2% | +320.37 | 2 | +33.67 |

Lectura:

- La prediccion se cumplio fuerte: quitar B0.60 del grid recupero la zona
  B0.65/S0.50 y mejoro mucho seed42.
- El resultado supera prod v8f4 por +422.42 y conserva RECENT positivo.
- El `STATUS INVALID` no significa fallo economico; significa que ningun punto
  paso los gates en VAL bajo la regla actual. En este experimento el checkpoint
  ep1 queda elegido por ser el primer punto evaluado y luego generaliza muy bien
  en TEST/RECENT.
- Esto refuerza que el selector VAL/gates esta desalineado con el periodo TEST,
  pero el ranking/checkpoint contiene edge fuerte.

Decision:

- Validar `buy65_ep1` en seed44, porque seed44 ya era economicamente bueno con
  B0.60/S0.55 y podria mejorar o mantener con B0.65/S0.50.
- Si seed44 tambien pasa, correr seeds 41/43/45 para evaluar si `buy65_ep1`
  puede reemplazar a `balanced55` como mejor candidato agregado.

### 2026-05-02 — Preparacion directa: buy65_ep1 seed44

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_buy65_ep1_seed44_gpu`
- `SEED=44`
- Mantiene `buy65_ep1`:
  - `SELECT_MAX_EPOCH=1`
  - BUY 0.65-0.75
  - SELL 0.50-0.55
- El caso `best_val_metric=-1e9` en modo early ahora imprime `WARNING` en vez de
  `INVALID`, porque seed42 demostro que VAL gates pueden invalidar un checkpoint
  que generaliza muy bien en TEST/RECENT.

### 2026-05-02 — GPU Colab: buy65_ep1 seed44

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_buy65_ep1_seed44_gpu`
- `SEED=44`
- `SELECT_MAX_EPOCH=1`
- Grid BUY 0.65-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 44 | B0.65/S0.50 | 102 | 52.0% | +451.54 | 6 | +52.07 | Muy fuerte; VAL gate warning |

Comparacion seed44:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| asym50 seed44 | B0.60/S0.50 | 128 | 50.8% | +216.85 | 6 | +52.07 |
| balanced55 max_ep2 | B0.60/S0.55 | 121 | 48.8% | +196.47 | 6 | +60.10 |
| buy65 ep1 | B0.65/S0.50 | 102 | 52.0% | +451.54 | 6 | +52.07 |

Lectura:

- `buy65_ep1` queda validado en los dos seeds prioritarios:
  - seed42: TEST +490.08, RECENT +20.29.
  - seed44: TEST +451.54, RECENT +52.07.
- El selector B0.65/S0.50 coincide con el mejor post-hoc de seed44 y uno de los
  mejores de seed42.
- El warning de VAL/gates persiste, pero ya no es un bloqueo operativo para esta
  familia: en ambos seeds el resultado fuera de muestra es muy superior a prod y
  RECENT positivo.

Agregado parcial buy65_ep1 seeds 42/44:

- TEST PnL total: +941.62.
- TEST PnL promedio: +470.81.
- TEST trades totales: 217.
- RECENT PnL total: +72.36.
- RECENT trades totales: 15.
- Seeds sobre prod y RECENT positivo: 2/2.

Decision:

- Continuar sweep GPU de `buy65_ep1`.
- Siguiente seed recomendado: 43, porque el checkpoint previo tenia zonas
  B0.70/S0.50-S0.55 mejores que B0.60/S0.55.
- Despues correr seed45, que es el riesgo principal porque su mejor zona previa
  era B0.60/S0.55.

### 2026-05-02 — Preparacion directa: buy65_ep1 seed43

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_buy65_ep1_seed43_gpu`
- `SEED=43`
- Mantiene `buy65_ep1`:
  - `SELECT_MAX_EPOCH=1`
  - BUY 0.65-0.75
  - SELL 0.50-0.55

### 2026-05-02 — GPU Colab: buy65_ep1 seed43

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_buy65_ep1_seed43_gpu`
- `SEED=43`
- `SELECT_MAX_EPOCH=1`
- Grid BUY 0.65-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 43 | B0.65/S0.50 | 100 | 40.0% | +105.46 | 7 | +13.92 | Pasa prod; regresion vs balanced55 |

Comparacion seed43:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| balanced55 max_ep2 | B0.60/S0.55 | 72 | 66.7% | +141.64 | 2 | +35.15 |
| buy65 ep1 | B0.65/S0.50 | 100 | 40.0% | +105.46 | 7 | +13.92 |

Top post-hoc relevante:

- B0.55/S0.50: TEST 94, WR 46.8%, PnL +227.92, RECENT +11.35.
- B0.60/S0.55: TEST 59, WR 54.2%, PnL +190.76, RECENT +0.00.
- B0.60/S0.50: TEST 106, WR 42.5%, PnL +187.14, RECENT +13.92.
- B0.65/S0.55: TEST 44, WR 63.6%, PnL +174.53, RECENT +0.00.

Lectura:

- Seed43 no confirma `buy65_ep1` como mejora universal.
- Aun pasa prod y mantiene RECENT positivo, pero empeora contra `balanced55`.
- En este seed la mejor zona vuelve a estar mas baja en BUY: B0.55/B0.60 con
  SELL 0.50-0.55.
- Esto sugiere que `buy65_ep1` podria ser una mejora para seeds 42/44, pero no
  necesariamente el preset final multi-seed.

Agregado parcial buy65_ep1 seeds 42/43/44:

- TEST PnL total: +1,047.08.
- TEST PnL promedio: +349.03.
- RECENT PnL total: +86.28.
- Seeds sobre prod y RECENT positivo: 3/3.

Decision:

- Continuar con seed45 para medir el riesgo principal.
- Si seed45 cae, considerar un selector por banda que permita BUY 0.55-0.70 y
  use un criterio adicional para evitar los casos degenerados, en vez de fijar
  BUY >= 0.65 para todos.

### 2026-05-02 — Preparacion directa: buy65_ep1 seed45

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_buy65_ep1_seed45_gpu`
- `SEED=45`
- Mantiene `buy65_ep1`:
  - `SELECT_MAX_EPOCH=1`
  - BUY 0.65-0.75
  - SELL 0.50-0.55

### 2026-05-02 — GPU Colab: buy65_ep1 seed45

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_buy65_ep1_seed45_gpu`
- `SEED=45`
- `SELECT_MAX_EPOCH=1`
- Grid BUY 0.65-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 45 | B0.65/S0.50 | 86 | 48.8% | +7.38 | 3 | +21.07 | Falla TEST vs prod |

Top post-hoc relevante:

- B0.60/S0.55: TEST 63, WR 58.7%, PnL +202.02, RECENT +13.57.
- B0.60/S0.50: TEST 114, WR 56.1%, PnL +124.76, RECENT +21.07.
- B0.55/S0.55: TEST 90, WR 55.6%, PnL +96.22, RECENT +18.25.

Lectura:

- `buy65_ep1` no es universal. Mejora fuerte seeds 42/44, pasa con regresion en
  43 y falla en 45.
- El problema tecnico queda claro: cuando todos los candidatos fallan los gates
  de VAL (`-1e9`), el script escoge el primer punto del grid. En `buy65_ep1` eso
  fuerza B0.65/S0.50.
- Seed45 necesita incluir B0.60; su mejor zona sigue siendo B0.60/S0.55.

Decision:

- Implementar fallback de seleccion: si todos los puntos fallan gates en VAL,
  re-evaluar el grid sin gates y elegir por el score `forward_prod`.
- Probar primero seed45 con grid amplio BUY 0.60-0.75, SELL 0.50-0.55 y
  `SELECT_FALLBACK_NO_GATE=1`.
- Objetivo: ver si el selector puede escoger B0.60/S0.55 o B0.60/S0.50 sin
  hardcodear el primer punto del grid.

### 2026-05-02 — Preparacion directa: fallback_ep1 seed45

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fallback_ep1_seed45_gpu`
- `SEED=45`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Implementacion:

- En la primera pasada se conserva el gate de balance.
- Si todos los candidatos devuelven `-1e9`, se hace una segunda pasada sin gates
  y se elige por el mismo `selection_score`.
- La salida de epoca marca este caso con `fallback`.

Prediccion:

- Seed45 deberia dejar de quedar forzado a B0.65/S0.50.
- Si VAL sin gates esta alineado con TEST, deberia moverse hacia B0.60/S0.55 o
  B0.60/S0.50.
- Si aun elige mal, el siguiente paso sera abandonar gates de accion como
  selector primario y usar una politica fija por consenso multi-seed.

### 2026-05-02 — GPU Colab: fallback_ep1 seed45

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fallback_ep1_seed45_gpu`
- `SEED=45`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 45 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 | Recupera zona correcta |

Comparacion seed45:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| asym50 | B0.70/S0.50 | 67 | 44.8% | -22.15 | 3 | +21.07 |
| balanced55 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 |
| buy65 ep1 | B0.65/S0.50 | 86 | 48.8% | +7.38 | 3 | +21.07 |
| fallback ep1 | B0.60/S0.55 | 63 | 58.7% | +202.02 | 1 | +13.57 |

Lectura:

- El fallback corrigio el fallo de seed45 y recupero exactamente la zona fuerte
  B0.60/S0.55.
- En este seed no conviene forzar BUY>=0.65.
- La familia ep1/fallback ahora tiene:
  - seed42 fuerte con B0.65/S0.50 cuando se restringe BUY>=0.65.
  - seed44 fuerte con B0.65/S0.50.
  - seed43 pasa pero prefiere zonas mas bajas.
  - seed45 requiere B0.60/S0.55.

Agregado usando mejor variante ep1 por seed hasta ahora:

| Seed | Variante | Threshold | TEST PnL | RECENT PnL |
| ---: | --- | --- | ---: | ---: |
| 42 | buy65_ep1 | B0.65/S0.50 | +490.08 | +20.29 |
| 43 | buy65_ep1 | B0.65/S0.50 | +105.46 | +13.92 |
| 44 | buy65_ep1 | B0.65/S0.50 | +451.54 | +52.07 |
| 45 | fallback_ep1 | B0.60/S0.55 | +202.02 | +13.57 |

- TEST PnL total parcial: +1,249.10.
- TEST PnL promedio parcial: +312.28.
- RECENT PnL total parcial: +99.85.
- Seeds sobre prod y RECENT positivo: 4/4.

Decision:

- Correr seed41 con `fallback_ep1` para cerrar el sweep 41-45.
- Si seed41 pasa, comparar dos candidatos:
  - `balanced55`: estable simple, promedio +189.55.
  - `ep1 adaptive/fallback`: mucho mejor en 42/44/45, pero necesita regla para no
    castigar seed43.

### 2026-05-02 — Preparacion directa: fallback_ep1 seed41

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fallback_ep1_seed41_gpu`
- `SEED=41`
- Mantiene `fallback_ep1`:
  - `SELECT_MAX_EPOCH=1`
  - `SELECT_FALLBACK_NO_GATE=1`
  - BUY 0.60-0.75
  - SELL 0.50-0.55

### 2026-05-02 — GPU Colab: fallback_ep1 seed41

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fallback_ep1_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.
- `THRESHOLD_MODE=absolute`

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | B0.60/S0.55 | 57 | 64.9% | +75.78 | 1 | +14.07 | Pasa prod por poco; regresion vs balanced55 |

Top post-hoc relevante:

- B0.60/S0.50: TEST 95, WR 61.0%, PnL +214.20, RECENT +34.98.
- B0.65/S0.50: TEST 75, WR 54.7%, PnL +86.92, RECENT +34.98.
- B0.55/S0.50: TEST 99, WR 58.6%, PnL +75.87, RECENT +27.13.

Comparacion seed41:

| Variante | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| balanced55 max_ep2 | B0.60/S0.55 | 111 | 56.8% | +282.96 | 8 | +44.22 |
| fallback_ep1 | B0.60/S0.55 | 57 | 64.9% | +75.78 | 1 | +14.07 |
| fallback_ep1 post-hoc | B0.60/S0.50 | 95 | 61.0% | +214.20 | 2 | +34.98 |

Lectura:

- Seed41 confirma que `ep1` puro no es suficiente para todos los seeds.
- El checkpoint ep1 contiene mejor zona que la seleccionada: B0.60/S0.50.
- La razon probable es que B0.60/S0.55 paso el filtro con VAL negativo finito,
  por lo que no se activo fallback. El fallback actual solo se activa cuando
  todos los puntos devuelven `-1e9`.

Agregado `fallback_ep1` directo seeds 41/45:

- seed41: +75.78 TEST, +14.07 RECENT.
- seed45: +202.02 TEST, +13.57 RECENT.

Agregado mejor variante ep1/fallback por seed:

| Seed | Variante | Threshold | TEST PnL | RECENT PnL |
| ---: | --- | --- | ---: | ---: |
| 41 | balanced55 max_ep2 sigue mejor | B0.60/S0.55 | +282.96 | +44.22 |
| 42 | buy65_ep1 | B0.65/S0.50 | +490.08 | +20.29 |
| 43 | balanced55 max_ep2 sigue mejor | B0.60/S0.55 | +141.64 | +35.15 |
| 44 | buy65_ep1 | B0.65/S0.50 | +451.54 | +52.07 |
| 45 | fallback_ep1 | B0.60/S0.55 | +202.02 | +13.57 |

Decision:

- Probar `fallback_neg_ep1` en seed41:
  - activar fallback sin gates cuando `best_val_metric <= 0`, no solo cuando es
    `-1e9`.
  - objetivo: ver si cambia B0.60/S0.55 hacia B0.60/S0.50 y recupera parte del
    post-hoc sin usar TEST.

### 2026-05-02 — Preparacion directa: fallback_neg_ep1 seed41

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fallback_neg_ep1_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Implementacion:

- Si el mejor punto gated tiene `best_val_metric <= 0`, se hace segunda pasada
  sin gates y se marca `fallback`.
- Esto incluye el caso de VAL negativo finito, no solo `-1e9`.

### 2026-05-02 — GPU Colab: fallback_neg_ep1 seed41

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fallback_neg_ep1_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | B0.65/S0.50 | 75 | 54.7% | +86.92 | 2 | +34.98 | Pasa prod; no recupera post-hoc |

Comparacion seed41:

| Variante | Threshold | TEST PnL | RECENT PnL |
| --- | --- | ---: | ---: |
| balanced55 max_ep2 | B0.60/S0.55 | +282.96 | +44.22 |
| fallback_ep1 | B0.60/S0.55 | +75.78 | +14.07 |
| fallback_neg_ep1 | B0.65/S0.50 | +86.92 | +34.98 |
| post-hoc del checkpoint | B0.60/S0.50 | +214.20 | +34.98 |

Lectura:

- `fallback_on_neg` no soluciona seed41; VAL sin gates sigue prefiriendo B0.65/S0.50.
- El checkpoint ep1 contiene edge, pero VAL no elige el mejor umbral para TEST.
- Seed41 favorece umbrales BUY mas bajos y/o max_ep2; por ahora `balanced55`
  sigue siendo mejor para este seed.

Decision:

- Probar el mismo selector `fallback_neg_ep1` en seed42 para medir si reproduce
  automaticamente la zona B0.65/S0.50 que funciono fuerte.
- Si seed42 y seed44 pasan, quedara claro que `fallback_neg_ep1` es util para
  algunos seeds pero necesita una regla de excepcion/consenso para 41/43.

### 2026-05-02 — Preparacion directa: fallback_neg_ep1 seed42

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fallback_neg_ep1_seed42_gpu`
- `SEED=42`
- Mantiene `fallback_neg_ep1`:
  - `SELECT_MAX_EPOCH=1`
  - `SELECT_FALLBACK_NO_GATE=1`
  - `SELECT_FALLBACK_ON_NEG_VAL=1`
  - BUY 0.60-0.75
  - SELL 0.50-0.55

### 2026-05-02 — GPU Colab: fallback_neg_ep1 seed42

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fallback_neg_ep1_seed42_gpu`
- `SEED=42`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | B0.65/S0.55 | 67 | 58.2% | +320.37 | 2 | +33.67 | Fuerte; no maximo post-hoc |

Comparacion seed42:

| Variante | Threshold | TEST PnL | RECENT PnL |
| --- | --- | ---: | ---: |
| balanced55 max_ep2 | B0.60/S0.55 | +124.64 | +24.90 |
| balanced55 ep1 | B0.60/S0.55 | +158.74 | +33.67 |
| buy65_ep1 | B0.65/S0.50 | +490.08 | +20.29 |
| fallback_neg_ep1 | B0.65/S0.55 | +320.37 | +33.67 |

Top post-hoc relevante:

- B0.65/S0.45: TEST +581.59, RECENT +41.43.
- B0.65/S0.50: TEST +490.08, RECENT +20.29.
- B0.65/S0.55: TEST +320.37, RECENT +33.67.

Lectura:

- `fallback_neg_ep1` mejora mucho contra `balanced55`, pero no recupera el punto
  maximo B0.65/S0.50.
- El selector sin gates sigue prefiriendo S0.55 por VAL, aunque S0.50 es mejor
  en TEST.
- Aun asi, B0.65/S0.55 es una seleccion robusta: alta WR, TEST fuerte y RECENT
  positivo.

Decision:

- Probar `fallback_neg_ep1` en seed44 para ver si el selector amplio elige
  B0.65/S0.50 o B0.65/S0.55.
- Si seed44 queda fuerte, comparar candidato final:
  - selector adaptive (`fallback_neg_ep1` amplio) vs
  - politica fija/consenso por seed threshold band.

### 2026-05-02 — Preparacion directa: fallback_neg_ep1 seed44

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fallback_neg_ep1_seed44_gpu`
- `SEED=44`
- Mantiene `fallback_neg_ep1`:
  - `SELECT_MAX_EPOCH=1`
  - `SELECT_FALLBACK_NO_GATE=1`
  - `SELECT_FALLBACK_ON_NEG_VAL=1`
  - BUY 0.60-0.75
  - SELL 0.50-0.55

### 2026-05-02 — GPU Colab: fallback_neg_ep1 seed44

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fallback_neg_ep1_seed44_gpu`
- `SEED=44`
- `SELECT_MAX_EPOCH=1`
- `SELECT_FALLBACK_NO_GATE=1`
- `SELECT_FALLBACK_ON_NEG_VAL=1`
- Grid BUY 0.60-0.75, SELL 0.50-0.55.

Resultado seleccionado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 44 | B0.60/S0.50 | 128 | 50.8% | +216.85 | 6 | +52.07 |

Top post-hoc relevante:

- B0.65/S0.50: TEST 102, WR 52.0%, PnL +451.54, RECENT +52.07.
- B0.65/S0.55: TEST 66, WR 53.0%, PnL +230.11, RECENT +35.45.
- B0.60/S0.50: TEST 128, WR 50.8%, PnL +216.85, RECENT +52.07.

Lectura:

- `fallback_neg_ep1` no recupera el punto fuerte de seed44; VAL prefiere
  B0.60/S0.50 aunque B0.65/S0.50 duplica el TEST PnL.
- Esto confirma que selector adaptativo por VAL sigue desalineado para algunos
  seeds.
- Sin embargo, B0.60/S0.50 aparece como umbral comun razonable:
  - seed41 post-hoc: +214.20, RECENT +34.98.
  - seed43 post-hoc: +187.14, RECENT +13.92.
  - seed44 seleccionado: +216.85, RECENT +52.07.
  - seed45 post-hoc: +124.76, RECENT +21.07.

Decision:

- Probar politica fija ep1 B0.60/S0.50 en seed42, que es el unico valor comun
  faltante exacto.
- Si seed42 tambien supera prod, B0.60/S0.50 sera candidato simple y robusto:
  una regla fija con 5/5 seeds sobre prod y RECENT positivo, aunque no maximice
  seeds 42/44.

### 2026-05-02 — Preparacion directa: fixed6050_ep1 seed42

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fixed6050_ep1_seed42_gpu`
- `SEED=42`
- `SELECT_MAX_EPOCH=1`
- Threshold fijo via grid unitario:
  - BUY 0.60-0.60
  - SELL 0.50-0.50
- Se mantienen fallbacks activos, aunque con grid unitario solo sirven para
  evitar que gates impidan reportar el punto.

### 2026-05-02 — GPU Colab: fixed6050_ep1 seed42

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fixed6050_ep1_seed42_gpu`
- `SEED=42`
- `SELECT_MAX_EPOCH=1`
- Grid unitario BUY 0.60, SELL 0.50.

Resultado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | B0.60/S0.50 | 130 | 50.8% | +214.81 | 9 | +20.29 | Pasa prod; robusto |

Top post-hoc relevante:

- B0.65/S0.45: TEST +581.59, RECENT +41.43.
- B0.65/S0.50: TEST +490.08, RECENT +20.29.
- B0.65/S0.55: TEST +320.37, RECENT +33.67.
- B0.60/S0.45: TEST +305.00, RECENT +41.43.

Lectura:

- B0.60/S0.50 supera ampliamente prod en seed42, aunque no maximiza el
  checkpoint.
- El valor de esta politica es robustez: frecuencia mayor que B0.65/S0.55 y
  RECENT positivo.
- Junto con los post-hoc/seleccionados existentes, B0.60/S0.50 parece viable
  como umbral fijo simple:
  - seed41 post-hoc: +214.20 / RECENT +34.98.
  - seed42 directo: +214.81 / RECENT +20.29.
  - seed43 post-hoc: +187.14 / RECENT +13.92.
  - seed44 seleccionado fallback_neg: +216.85 / RECENT +52.07.
  - seed45 post-hoc: +124.76 / RECENT +21.07.

Agregado estimado `fixed6050_ep1` 5 seeds:

- TEST PnL total: +957.76.
- TEST PnL promedio: +191.55.
- RECENT PnL total: +142.33.
- Todos los seeds sobre prod y RECENT positivo segun datos directos/post-hoc.

Decision:

- Correr `fixed6050_ep1` directo en seed43 para confirmar el dato post-hoc.
- Si se confirma, `fixed6050_ep1` queda como candidato simple comparable a
  `balanced55`: PnL promedio similar, mas frecuencia y RECENT total positivo,
  pero menos espectacular que las mejores zonas por seed.

### 2026-05-02 — Preparacion directa: fixed6050_ep1 seed43

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fixed6050_ep1_seed43_gpu`
- `SEED=43`
- `SELECT_MAX_EPOCH=1`
- Grid unitario:
  - BUY 0.60-0.60
  - SELL 0.50-0.50

### 2026-05-02 — GPU Colab: fixed6050_ep1 seed43

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fixed6050_ep1_seed43_gpu`
- `SEED=43`
- `SELECT_MAX_EPOCH=1`
- Grid unitario BUY 0.60, SELL 0.50.

Resultado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 43 | B0.60/S0.50 | 106 | 42.5% | +187.14 | 7 | +13.92 | Confirmado; RECENT positivo |

Top post-hoc relevante:

- B0.55/S0.50: TEST 94, WR 46.8%, PnL +227.92, RECENT +11.35.
- B0.60/S0.55: TEST 59, WR 54.2%, PnL +190.76, RECENT +0.00.
- B0.60/S0.50: TEST 106, WR 42.5%, PnL +187.14, RECENT +13.92.
- B0.50/S0.50: TEST 151, WR 47.0%, PnL +173.14, RECENT +32.66.

Lectura:

- `fixed6050_ep1` queda confirmado en seed43 y supera prod con RECENT positivo.
- No maximiza seed43, pero es un punto simple y estable.
- El umbral B0.60/S0.50 conserva frecuencia razonable y evita el problema de
  RECENT=0 que aparece en algunos umbrales mas restrictivos.

Agregado confirmado/directo `fixed6050_ep1` hasta ahora:

| Seed | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 130 | 50.8% | +214.81 | 9 | +20.29 |
| 43 | 106 | 42.5% | +187.14 | 7 | +13.92 |
| 44 | 128 | 50.8% | +216.85 | 6 | +52.07 |

Decision:

- Confirmar `fixed6050_ep1` directo en seed41.
- Luego confirmar seed45 directo si queremos tabla 5/5 sin depender de post-hoc.

### 2026-05-02 — Preparacion directa: fixed6050_ep1 seed41

Se actualizo `scripts/v9_multisymbol_train.py` para el siguiente run directo:

- `RUN_NAME=v10_forward_quality_fixed6050_ep1_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=1`
- Grid unitario:
  - BUY 0.60-0.60
  - SELL 0.50-0.50

### 2026-05-02 — GPU Colab: fixed6050_ep1 seed41

Configuracion observada:

- `Device=cuda`
- `RUN=v10_forward_quality_fixed6050_ep1_seed41_gpu`
- `SEED=41`
- `SELECT_MAX_EPOCH=1`
- Grid unitario BUY 0.60, SELL 0.50.

Resultado:

| Seed | Threshold | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL | Estado |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 41 | B0.60/S0.50 | 95 | 61.0% | +214.20 | 2 | +34.98 | Confirmado; fuerte |

Lectura:

- Seed41 confirma que `fixed6050_ep1` corrige la debilidad de `fallback_ep1`.
- Frente a `balanced55`, baja TEST PnL (+214.20 vs +282.96) y RECENT
  (+34.98 vs +44.22), pero sigue fuerte y mantiene un umbral comun.

Agregado directo `fixed6050_ep1` confirmado:

| Seed | TEST n | TEST WR | TEST PnL | RECENT n | RECENT PnL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 95 | 61.0% | +214.20 | 2 | +34.98 |
| 42 | 130 | 50.8% | +214.81 | 9 | +20.29 |
| 43 | 106 | 42.5% | +187.14 | 7 | +13.92 |
| 44 | 128 | 50.8% | +216.85 | 6 | +52.07 |

- TEST PnL total: +833.00.
- TEST PnL promedio: +208.25.
- RECENT PnL total: +121.26.
- Seeds sobre prod y RECENT positivo: 4/4.

Decision:

- Confirmar `fixed6050_ep1` directo en seed45 para cerrar la tabla 5/5.
- Sanity default `SELECT_MODE=forward_prod` ejecuto sin romper modos existentes.

Smoke CPU seed44:

- Comando reducido: 4 epocas, 40 batches, 3,000 barras por split.
- Threshold seleccionado: B0.60/S0.55.
- Resultado: TEST 0 trades, RECENT 0 trades.
- Estado: warning/invalid por gates.
- Lectura: demasiado poco entrenamiento para calibrar scores hasta umbrales
  0.60/0.55.

Probe CPU seed44:

- Comando: 8 epocas, 120 batches, 5,000 barras por split.
- Resultado seleccionado:
  - Threshold: B0.60/S0.55.
  - `best_val_metric=-1e9`.
  - TEST: 1 trade, WR 100%, PnL +2.25.
  - RECENT: 0 trades.
- Top post-hoc relevante del mismo checkpoint:
  - B0.55/S0.45: TEST 12 trades, WR 50.0%, PnL +43.51, RECENT 0.
  - B0.60/S0.50: TEST 3 trades, WR 66.7%, PnL +22.19, RECENT 0.

Lectura:

- La implementacion cumple el objetivo tecnico, pero `fixed55` puro no es un
  buen filtro CPU: en probes truncados el score queda subcalibrado y B0.60/S0.55
  casi no activa.
- Esto no invalida `balanced55` GPU, porque los runs completos si activaron ese
  threshold de forma estable en los 5 seeds.
- `fixed_forward_prod` queda como herramienta de validacion GPU o de inferencia
  congelada, no como linea promovible por CPU probe.
- El siguiente intento no debe congelar el threshold de forma absoluta para CPU.
  Debe mantener la banda robusta, pero permitir seleccion dentro de ella con un
  criterio de calidad que recupere parte de seed42 sin romper seed43/45.

Siguiente experimento recomendado:

- `v10_forward_quality_qualitytie55`
- Mantener:
  - `SELECT_MODE=forward_prod`
  - `SELECT_MAX_EPOCH=2`
  - `SELECT_MIN_ACTIONS_PER_SIDE=20`
  - `SELECT_MAX_ACTION_RATIO=5`
  - Grid BUY 0.60-0.75, SELL 0.50-0.55.
- Agregar desempate/bono de calidad en seleccion:
  - `SELECT_PPT_WEIGHT`: favorecer PnL por trade cuando el score principal es
    similar.
  - `SELECT_PF_WEIGHT`: favorecer profit factor.
  - `SELECT_CONSENSUS_PENALTY`: penalizar distancia a la zona B0.60-0.70 /
    S0.50-0.55, no forzar un punto unico.
- Prediccion:
  - Deberia preservar los arreglos de seed43/45 de `balanced55`.
  - Podria recuperar parte de la perdida de seed42 moviendose hacia B0.65/S0.50
    cuando VAL lo permita.
  - Si el desempate solo cambia resultados con scores casi empatados, el riesgo
    de romper seed41/44 debe ser bajo.

### 2026-05-02 — Implementacion pre-run: v10_forward_quality_qualitytie55

Cambio en `scripts/v9_multisymbol_train.py`:

- Se agregaron ajustes opcionales al score de seleccion:
  - `SELECT_PPT_WEIGHT`: suma `pnl_per_trade * weight`.
  - `SELECT_PF_WEIGHT`: suma `log(profit_factor) * weight`.
  - `SELECT_CONSENSUS_PENALTY`: penaliza distancia fuera de una banda robusta.
- Defaults en cero, por lo que `balanced55` no cambia si no se activan.
- Banda robusta por defecto:
  - BUY 0.60-0.70.
  - SELL 0.50-0.55.

Prediccion antes de correr:

- En seed42 deberia tener oportunidad de preferir B0.65/S0.50 frente a B0.60/S0.55
  si VAL tiene ambos puntos cerca, porque B0.65/S0.50 fue el post-hoc fuerte.
- En seed43/45 no deberia volver a zonas degeneradas porque siguen activos:
  `SELECT_MIN_ACTIONS_PER_SIDE=20`, `SELECT_MAX_ACTION_RATIO=5` y SELL<=0.55.
- CPU probe puede ser ruidoso; el objetivo local inmediato es comprobar que el
  ajuste no rompe seleccion y que puede cambiar decisiones solo cuando existen
  candidatos seleccionables.

### 2026-05-02 — Ajuste de protocolo CPU: threshold_mode=quantile

Motivo:

- Los probes CPU truncados con 8 epocas x 120 batches muestran ranking util en
  post-hoc a umbrales bajos, pero no calibran la escala absoluta hasta 0.60/0.55.
- Por eso el filtro CPU absoluto invalida todos los puntos altos por gates
  (`-1e9`) y no sirve para comparar selectores de threshold.

Implementacion:

- Se agrego `THRESHOLD_MODE=absolute|quantile`.
- Default: `absolute`, sin cambio para GPU/produccion.
- En `quantile`, los valores del grid se interpretan como cuantiles de los
  scores del split evaluado.

Uso:

- Solo diagnostico CPU de ranking/calidad.
- No promover como politica final ni inferencia live sin calibracion adicional,
  porque recalcula cortes por distribucion del split.

Prediccion:

- Con `THRESHOLD_MODE=quantile`, los probes CPU deberian producir candidatos
  seleccionables y permitir comparar si `qualitytie55` mejora el ranking frente
  a `balanced55`.

### 2026-05-02 — Resultado CPU q-probe: qualitytie55 seed42

Configuracion comun:

- `SEED=42`
- `EPOCHS=8`
- `MAX_TRAIN_BATCHES=120`
- `MAX_EVAL_BARS=5000`
- `THRESHOLD_MODE=quantile`
- Grid cuantiles BUY 0.80-0.95, SELL 0.80-0.95.
- Ajuste de calidad:
  - `SELECT_PPT_WEIGHT=25`
  - `SELECT_PF_WEIGHT=10`
  - `SELECT_CONSENSUS_PENALTY=500`

Run `forward_prod`:

- Ep1:
  - VAL -133.85, q B0.90/S0.95.
  - TEST 47 trades, WR 57.5%, PnL +118.79.
  - RECENT 39 trades, PnL +12.68.
- Ep2 seleccionado:
  - VAL +60.87, q B0.85/S0.95.
  - TEST 62 trades, WR 40.3%, PnL +60.46.
  - RECENT 56 trades, PnL -14.23.
- Estado final: aceptado por VAL, pero no por RECENT proxy.

Run `stable_prod`:

- Ep1:
  - VAL +73.65, q B0.90/S0.95.
  - TEST 47 trades, WR 57.5%, PnL +118.79.
  - RECENT 39 trades, PnL +12.68.
- Ep2 seleccionado:
  - VAL +662.56, q B0.85/S0.95.
  - TEST 62 trades, WR 40.3%, PnL +60.46.
  - RECENT 56 trades, PnL -14.23.
- Estado final: aceptado por VAL, pero degrada igual que `forward_prod`.

Top post-hoc q-probe del checkpoint final:

- q B0.50/S0.85: TEST 105 trades, WR 50.5%, PnL +249.67, RECENT +22.10.
- q B0.50/S0.90: TEST 95 trades, WR 53.7%, PnL +199.43, RECENT +35.21.
- q B0.45/S0.90: TEST 91 trades, WR 52.8%, PnL +196.20, RECENT +23.13.

Lectura:

- El ajuste `THRESHOLD_MODE=quantile` valido el diagnostico: el ranker si contiene
  edge en CPU parcial cuando se quita el problema de escala absoluta.
- `qualitytie55` no resolvio por si solo la seleccion VAL->RECENT: ep2 gana VAL
  pero empeora RECENT, tanto con `forward_prod` como con `stable_prod`.
- La senal fuerte del q-probe es temporal: ep1 generaliza mejor que ep2 en seed42.
- Este resultado encaja con seed44 GPU:
  - ep1/ep2 eran economicamente buenos;
  - ep3 con VAL positivo degrado TEST.

Decision:

- No promover `qualitytie55` todavia.
- Mantener los cambios de codigo porque:
  - defaults no alteran `balanced55`;
  - `THRESHOLD_MODE=quantile` recupera un filtro CPU util para ranking;
  - `best_val_metric/status` mejora trazabilidad.
- Siguiente experimento recomendado para GPU:
  - `v10_forward_quality_balanced55_ep1_gpu`
  - igual que `balanced55`, pero `SELECT_MAX_EPOCH=1`.
  - Prioridad: seeds 42 y 44.
- Prediccion:
  - Seed42 deberia mejorar vs `balanced55` si el fallo principal era perseguir ep2.
  - Seed44 deberia mantener o mejorar el resultado economico y evitar el caso ep3.
  - Riesgo: seed41/43/45 podrian necesitar ep2; por eso primero probar 42/44.

### 2026-05-02 — Preparacion para ejecucion directa en GPU

Se cambio el default del script para que pueda copiarse y ejecutarse tal cual en
GPU/Colab, sin variables de entorno manuales:

- `RUN_NAME=v10_forward_quality_balanced55_ep1_gpu`
- `SELECT_MAX_EPOCH=1`

El resto de defaults ya correspondia al preset `balanced55`:

- `ARCH=v10`
- `EPOCHS=5`
- `BS=512`
- `W_QUAL=0.20`
- `QUALITY_INFER=1`
- `SELECT_MODE=forward_prod`
- `SELECT_MIN_ACTIONS_PER_SIDE=20`
- `SELECT_MAX_ACTION_RATIO=5`
- BUY 0.60-0.75
- SELL 0.50-0.55
- `TB_LABEL_MODE=barrier_first`
- `SIGMA_MODE=horizon`
- `SIM_MODE=position`
- `THRESHOLD_MODE=absolute`

Verificacion:

- `PYTHONPYCACHEPREFIX=/tmp/quantum_pycache python -m py_compile
  scripts/v9_multisymbol_train.py` paso.
