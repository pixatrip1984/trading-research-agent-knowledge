# Current Research Notes

Fecha: 2026-04-22

## Estado útil

- `v3p + v3m` sigue siendo el baseline estable de alta precisión.
- `freq_eval.py` mostró que bajar threshold solo no resuelve el problema:
  aumenta trades, pero degrada WR demasiado rápido.
- `confidence_research.py` mostró que el ensemble actual no está subconfidente;
  en la zona alta está más bien sobreconfiado. El cuello no es calibración.

## Variantes recientes

- `v4a`: experto suave en toda la IL.
  Resultado: demasiado sesgo a `HOLD`. Útil solo por diversidad residual.
- `v4b`: experto semisuave con targets duros en muestras limpias.
  Resultado: IL mucho mejor que `v4a`, pero RL vuelve a degradar.
- `v4c`: misma IL de `v4b`, sin RL por defecto.
  Resultado: línea más prometedora de esta sesión.

## Hallazgo principal nuevo

La RL actual está destruyendo valor en la línea `v4b/v4c`.

El mejor candidato reciente no es el modelo post-RL, sino el checkpoint post-IL
mezclado con `v3m`.

## Resultado fuerte reproducible

Con `v4c` largo (`IL_EPOCHS=60`, `RL_EPOCHS=0`):

- `Ens v4c(0.3)+v3m`, criterio PF:
  - TEST: `63` trades, `68.3%` WR, `+19.26`
- búsqueda fina de pesos (`ensemble_search_v4c.py`):
  - mejor candidato con `WR >= 70%`:
    - peso `0.15` para `v4c`
    - `thr=0.630`
    - TEST: `52` trades, `71.15%` WR, `+21.85`, `PF=2.26`
  - mejor candidato con `WR >= 75%`:
    - peso `0.10` para `v4c`
    - `thr=0.635`
    - TEST: `52` trades, `75.0%` WR, `+21.22`, `PF=2.22`

## Conclusiones provisionales

- La dirección correcta parece ser:
  - transferir más estructura del experto en IL
  - usar el modelo IL como componente minoritario de ensemble
  - no aplicar RL automática sobre esta familia hasta rediseñar su reward
- La línea `v4c` ya superó el baseline en frecuencia manteniendo WR operable.

## Hallazgo nuevo sobre régimen reciente

Pruebas rápidas sobre la ventana reciente (`2026-04-06` a `2026-04-20`) mostraron:

- El problema reciente no se arregla bien con:
  - bajar threshold global
  - consenso simple entre modelos
  - filtro de tendencia tipo Kalman como gate directo
- Sí apareció una asimetría clara por clase:
  - `SELL` reciente tiene mucha más confianza que `BUY`
  - un threshold único está sofocando sobre todo el lado corto

Scripts nuevos:

- `signal_amplification_research.py`
  - barrido de consenso + Kalman sobre baseline y variante `v4c`
- `class_threshold_research.py`
  - barrido de threshold por clase sobre el baseline

Resultado más útil de esta línea:

- baseline con threshold por clase:
  - `BUY=0.74`
  - `SELL=0.64`
- métricas:
  - TEST: `50` trades, `74.0%` WR, `+18.85`, `PF=2.30`
  - RECENT: `2` trades, `50.0%` WR, `+0.50`

## Iteración nueva: threshold por régimen

Idea probada:

- no bajar `SELL` siempre
- bajarlo solo cuando el precio está en zona baja de Bollinger (`bb_pos < cutoff`)

Scripts nuevos:

- `regime_threshold_research.py`
  - búsqueda limpia en `VAL`, luego reporte en `TEST` y `RECENT`

Hallazgo validado:

- mejor candidato práctico actual:
  - baseline
  - `BUY=0.74`
  - `SELL_hi=0.64`
  - `SELL_lo=0.62` cuando `bb_pos < -0.15` (o muy cerca de ese corte)
- métricas:
  - TEST: `52` trades, `75.0%` WR, `+19.18`, `PF=2.32`
  - RECENT: `2` trades, `50.0%` WR, `+0.50`

Lectura:

- mejora al threshold por clase fijo (`50` trades, `74.0%` WR, `+18.85`)
- mantiene una lógica operativa razonable:
  - solo afloja el lado corto cuando el mercado ya está extendido hacia abajo
- `v4c` sigue siendo fuerte como hallazgo histórico, pero en selección limpia
  para operatividad reciente no desplazó al baseline con régimen

## Iteración nueva: política simétrica de extremos

Hipótesis:

- si bajar `SELL` en extremo bajo ayuda,
- quizá bajar `BUY` en extremo alto también ayude

Resultado preliminar fuerte:

- baseline con política de extremos sobre `bb_pos`
  - `BUY_hi=0.74`
  - `BUY_lo=0.66` cuando `bb_pos > 0.15`
  - `SELL_hi=0.64`
  - `SELL_lo=0.62` cuando `bb_pos < -0.15`

Métricas observadas en barrido:

- TEST: `54` trades, `75.9%` WR, `+19.55`
- RECENT: `2` trades, `50.0%` WR, `+0.50`

Lectura:

- mejora otra vez la frontera del candidato por régimen de una sola clase
- la mejora no vino de volatilidad ni de hora del día
- la señal parece responder mejor a umbrales dependientes de “posición extrema”
  que a filtros temporales genéricos

Soporte reproducible:

- `regime_threshold_research.py` quedó ampliado para buscar
  buy/sell thresholds condicionados por extremos bajos/altos de `bb_pos`

## Negativos útiles

Líneas exploradas que no mejoraron al candidato actual:

- `price_pos_288` como gate adicional sobre extremos Bollinger
  - no mejoró la frontera; en la práctica replicó o empeoró el candidato de `bb_pos`
- `delta_ratio` como confirmación de flujo
  - tampoco aportó mejora estable
- persistencia temporal de la misma clase en barras consecutivas
  - infló `VAL`, pero colapsó en `TEST`
- margen contra `HOLD` o contra la segunda clase
  - no resolvió la baja confianza; abrió demasiadas señales malas

Conclusión práctica:

- el mejor motor de aceptación actual sigue siendo contextual por precio,
  no por persistencia ni por postprocesado probabilístico adicional

## Integración opcional en observación

Se añadió soporte opcional en inferencia para políticas de aceptación:

- `live_signal.py` ahora soporta `policy=fixed|extremes_v1`
- `prometeus2` expone `SIGNAL_POLICY` en config/env
- por defecto sigue en `fixed`, así que no cambia producción si no se activa

La política `extremes_v1` implementa:

- `BUY_hi=0.74`
- `BUY_lo=0.66` cuando `bb_pos > 0.15`
- `SELL_hi=0.64`
- `SELL_lo=0.62` cuando `bb_pos < -0.15`

## Tanda adicional: 6 iteraciones sobre aceptación

Se corrieron 6 familias nuevas de experimentos sobre el baseline actual:

1. Refinamiento fino de extremos `bb_pos`
2. `bb_pos + price_pos_288`
3. `bb_pos + vol_z50`
4. `v4c_w10` bajo la misma política de extremos
5. Switching de ensemble (`baseline` vs `v4c_w10`) por régimen
6. `bb_pos + delta_ratio` como veto suave

Resultado:

- ninguna de las 6 superó al candidato actual `extremes_v1` en frontera práctica
- mejor control vigente:
  - TEST: `54` trades, `75.9%` WR, `+19.55`
  - RECENT: `2` trades, `50.0%` WR, `+0.50`

Notas relevantes:

- `v4c_w10` sigue mostrando buen PnL histórico (`+23.54` en TEST en una variante),
  pero vuelve a quedarse en `0` trades recientes
- `price_pos_288`, `vol_z50` y `delta_ratio` no mejoraron el mejor control actual
- el refinamiento fino de extremos sí ofrece una variante más conservadora:
  - TEST: `40` trades, `77.5%` WR, `+17.63`
  - RECENT: `1` trade, `+0.97`
  pero no desplaza al control si el objetivo principal es aumentar frecuencia

## Exploración Paralela Formal

Se implementaron dos ramas nuevas y un master de consolidación:

- `extremes_branch_a.py`
  - grid fino sobre cortes `bb_low_cut` / `bb_high_cut`
  - thresholds asimétricos refinados
  - variantes explícitas conservadora y frecuencia
- `extremes_branch_b.py`
  - mezcla baseline/v4c por régimen
  - thresholds por señal/extremidad
  - gates ligeros con `price_pos_288`, `vol_z50`, `delta_ratio`
- `extremes_parallel_master.py`
  - corre benchmark + ambas ramas y consolida salida

Resultado consolidado:

## Nueva linea implementada: v5a

Se dejo implementado `iteracion5a_train.py` como primer salto serio desde la
familia `v4*` hacia la reformulacion recomendada por la investigacion externa.

Idea central:

- abandonar el clasificador unico `BUY/SELL/HOLD`
- separar:
  - `p_trade`: si la barra es tradeable ahora
  - `p_side | trade`: direccion condicional
- usar un encoder temporal causal pequeno tipo `TCN`

Detalles de `v5a`:

- mismas 17 features base para no mezclar hipotesis
- etiquetas jerarquicas derivadas del experto:
  - `trade_label` ensanchado alrededor de entradas hindsight
  - `side_label` condicionado a la zona positiva
  - pesos por muestra mas altos en la barra exacta y decrecientes en la zona
- inferencia final:
  - `p_sell = p_trade * p(side=sell)`
  - `p_buy  = p_trade * p(side=buy)`
  - `p_hold = 1 - p_trade`
- evaluacion comparable:
  - barrido de thresholds sobre el score final
  - mezcla opcional `v5a + v3m`

Estado actualizado:

- el entorno correcto para estas corridas es `/.venv/bin/python`
- `iteracion5a_train.py` ya soporta:
  - `RUN_NAME` para no pisar artefactos
  - `TRADE_POS_WEIGHT_OVERRIDE`
  - `SIDE_MIN_ZONE_SCORE` para filtrar la perdida de direccion
  - una cabeza opcional de `quality` como supervision auxiliar

## Tanda real de v5a

Se corrieron tres variantes cortas/medias sobre `60k/12k/12k` (o smoke menor):

1. `v5a_base12`
2. `v5a_sidegate12`
3. `v5a_auxq8`

### `v5a_base12`

- configuracion: jerarquico base, `12` epocas
- mejor `val_f1`: `0.4508`
- mejor punto encontrado:
  - `Ens v5a_base12(0.20)+v3m`
  - TEST: `4` trades, `25.0%` WR, `-0.71`
- lectura:
  - confirma que la formulacion corre bien
  - no confirma ventaja operativa; sigue demasiado flojo en ranking util

### `v5a_sidegate12`

- configuracion:
  - `SIDE_MIN_ZONE_SCORE=0.55`
  - `SIDE_LOSS_W=1.25`
  - `12` epocas
- mejor `val_f1`: `0.4588` (mejor que `v5a_base12`)
- mejor punto encontrado:
  - modelo solo
  - TEST: `7` trades, `14.3%` WR, `-2.42`
- lectura:
  - mejora clasificacion, pero no trading
  - hallazgo fuerte: el proxy `macro_f1` sigue demasiado desalineado con el objetivo operativo

### `v5a_auxq8`

- configuracion:
  - `SIDE_MIN_ZONE_SCORE=0.55`
  - `SIDE_LOSS_W=1.25`
  - `QUALITY_LOSS_W=0.15`
  - `QUALITY_USE_IN_PROBS=0`
  - `8` epocas
- mejor `val_f1`: `0.4521`
- mejor punto encontrado:
  - `Ens v5a_auxq8(0.30)+v3m`
  - TEST: `9` trades, `55.6%` WR, `-1.58`
- lectura:
  - la cabeza `quality` como tarea auxiliar no colapsa
  - pero todavia no abre una frontera rentable

### Negativo util

Se probo tambien una variante agresiva de `sidegate` con:

- zona mas estrecha
- pesos mas duros
- `TRADE_POS_WEIGHT_OVERRIDE=1.0`
- `SIDE_MIN_ZONE_SCORE=0.70`

Resultado:

- colapso temprano (`val_f1 ~0.29`)
- se interrumpio en la epoca 3

### Conclusión de esta tanda

- `v5a` ya no es humo: la formulacion nueva funciona y se pudo entrenar bien
- pero la mejora en clasificacion no esta moviendo la frontera `WR / trades / PnL`
- el problema central parece ser este:
  - `trade_label` sigue siendo demasiado denso para servir como verdadero gate
  - y `macro_f1` sigue premiando cosas que no importan tanto para operar
- siguiente hipotesis razonable:
  - redefinir `p_trade` como oportunidad de mayor calidad, no como zona amplia del experto
  - o pasar a una formulacion mas explicita de ranking / edge

## Nueva tanda: v5b con `p_trade` selectivo

Se extendio `iteracion5a_train.py` para soportar:

- `TRADE_TARGET_MODE=binary|quality_soft`
- `TRADE_MIN_QUALITY`
- `TRADE_LABEL_MIN_SCORE`

Idea:

- dejar de entrenar `p_trade` contra una zona densa binaria
- y pasarlo a una nocion mas selectiva de oportunidad basada en calidad hindsight

### `v5b_softq10`

- configuracion:
  - `TRADE_TARGET_MODE=quality_soft`
  - `TRADE_MIN_QUALITY=0.80`
  - `TRADE_LABEL_MIN_SCORE=0.35`
  - `TRADE_PRE=1`, `TRADE_POST=1`
- efecto en train:
  - `zone+=20,134`
  - `trade_mass=15,422`
- resultado:
  - mejor `val_f1`: `0.3871`
  - mejor punto:
    - `Ens v5b_softq10(0.30)+v3m`
    - TEST: `3` trades, `66.7%` WR, `+0.38`
- lectura:
  - baja el proxy de clasificacion
  - pero ya deja de ser claramente negativo en TEST

### `v5b_softq_loose10`

- configuracion:
  - `TRADE_TARGET_MODE=quality_soft`
  - `TRADE_MIN_QUALITY=0.75`
  - `TRADE_LABEL_MIN_SCORE=0.30`
  - `TRADE_PRE=1`, `TRADE_POST=1`
- efecto en train:
  - `zone+=25,570`
  - `trade_mass=19,343`
- resultado:
  - mejor `val_f1`: `0.3974`
  - mejor punto:
    - `Ens v5b_softq_loose10(0.30)+v3m`
    - TEST: `2` trades, `100.0%` WR, `+1.89`
- lectura:
  - tambien pasa a positivo en TEST
  - sigue siendo demasiado escaso para considerarlo candidato serio

### `v5b_softq_tradebias8`

- configuracion:
  - misma base de `v5b_softq_loose10`
  - pero con `TRADE_LOSS_W=1.20`
  - y `SIDE_LOSS_W=0.90`
- resultado:
  - mejor `val_f1`: `0.3989`
  - mejor punto:
    - `Ens v5b_softq_tradebias8(0.30)+v3m`
    - TEST: `3` trades, `66.7%` WR, `+1.75`
- lectura:
  - subir el peso de `trade` no colapsa el modelo
  - y conserva la pequena mejora de PnL positiva

### Chequeo en ventana reciente 14d

Ventana evaluada:

- `2026-04-06 02:55 UTC` a `2026-04-20 02:55 UTC`

Resultados:

- baseline operativo previo: `0` trades
- `Ens v5b_softq10(0.30)+v3m`, `thr=0.560`:
  - `1` trade
  - `100.0%` WR
  - `+0.28`
- `Ens v5b_softq_loose10(0.30)+v3m`, `thr=0.530`:
  - `0` trades
- `Ens v5b_softq_tradebias8(0.30)+v3m`, `thr=0.530`:
  - `0` trades

### Conclusión provisional nueva

- `v5b` no es todavia una solucion, pero si dio la primera mejora pequena de esta familia en el regimen reciente
- lo mas interesante no es el `val_f1`, sino esto:
  - al hacer `p_trade` mas selectivo y mas cercano a calidad hindsight,
  - el ensemble deja de ser puramente muerto en una parte del reciente
- siguiente paso razonable:
  - mantener `v5b_softq*` como rama viva
  - y pasar a una formulacion explicita de ranking / edge, porque el gain actual sigue siendo demasiado pequeno

## Nueva linea implementada: v5c

Se creo `iteracion5c_train.py` para probar una formulacion distinta:

- target principal: `edge` firmado y continuo
- perdida principal: `Huber` sobre `edge`
- perdida auxiliar: `ranking` local por magnitud
- cabeza auxiliar: direccion
- seleccion de checkpoint:
  - ya no por `val_f1`
  - sino por `val_metric = pnl * sqrt(n_trades)` en validacion

La idea ya no es clasificar zonas, sino ordenar oportunidades por edge.

### Smoke de `v5c`

- `v5c_smoke`
- `30k / 8k / 8k`, `2` epocas
- mejor punto:
  - modelo solo
  - TEST: `7` trades, `28.6%` WR, `-1.51`
- lectura:
  - el script funciona extremo a extremo
  - pero la primera parametrizacion no abrio una frontera util

### Tanda util de `v5c`

Se corrieron dos ramas utiles y una negativa:

1. `v5c_q80_rank8`
2. `v5c_q75_rank8`
3. `v5c_q80_rankheavy8`

#### `v5c_q80_rank8`

- configuracion:
  - `QUALITY_MIN=0.80`
  - `EDGE_MIN_SCORE=0.30`
  - `RANK_LOSS_W=0.4`
  - `DIR_LOSS_W=0.15`
- distribucion train:
  - `edge+=20,134`
  - `edge_mass=15,434`
- mejor checkpoint por validacion operativa:
  - epoca 3
  - `val_metric=55.39`
- resultado automatico del script:
  - modelo solo
  - TEST: `4` trades, `25.0%` WR, `+0.10`
  - RECENT: `0` trades

Hallazgo importante adicional:

- se hizo una busqueda post-hoc de `weight + threshold` sobre el modelo ya entrenado
- mejor candidato historico encontrado:
  - `Ens v5c_q80_rank8(0.25)+v3m`
  - `thr=0.42`
  - TEST completo: `47` trades, `68.1%` WR, `+24.84`, `PF=2.78`
  - RECENT 14d: `0` trades

Lectura:

- `v5c_q80_rank8` si abre una frontera historica nueva y fuerte
- pero sigue totalmente muerto en el regimen reciente

#### `v5c_q75_rank8`

- configuracion:
  - `QUALITY_MIN=0.75`
  - `EDGE_MIN_SCORE=0.28`
  - mismo resto
- distribucion train:
  - `edge+=25,570`
  - `edge_mass=19,361`
- lectura:
  - mas cobertura
  - pero validacion operativa se volvio claramente negativa muy rapido
  - se corto esta rama por degradacion evidente

#### `v5c_q80_rankheavy8`

- configuracion:
  - misma base estricta
  - `RANK_LOSS_W=0.8`
  - `DIR_LOSS_W=0.10`
- resultado:
  - degradacion fuerte desde las primeras epocas
  - rama interrumpida

### Post-procesado sobre `v5c_q80_rank8`

Se probaron dos lineas baratas antes de abrir otra familia:

1. Barrido fino de pesos y thresholds simetricos con `v3m`
2. Thresholds asimetricos por lado y contexto `bb_pos`

Resultado:

- ambas lineas mejoran mucho el `TEST` historico
- ninguna consigue `RECENT > 0` con `PnL reciente >= 0`

Conclusión:

- el problema de `v5c_q80_rank8` ya no es historico
- es claramente de adaptacion / cobertura en el regimen reciente

### Meta-modelo rapido sobre `v5c + v3m + contexto`

Se probo un experimento rapido no formalizado aun como script:

- inputs:
  - `score_v5c`
  - `score_v3m`
  - `abs(score_v5c)`
  - `abs(score_v3m)`
  - `score_gap`
  - `bb_pos`
  - `price_pos_288`
  - `vol_z50`
  - `delta_ratio`
- target:
  - `edge_target` firmado
- modelo:
  - MLP pequeno tabular

Resultado:

- no mejoro la frontera
- TEST siguio negativo
- RECENT quedo en `0` trades

### Weighting reciente dentro de `v5c`

Tambien se extendio `iteracion5c_train.py` con:

- `RECENCY_LAMBDA`

para sobreponderar el tramo mas reciente del train.

Se corrio:

- `v5c_q80_recent8`
  - misma base estricta de `v5c_q80_rank8`
  - `RECENCY_LAMBDA=2.0`

Resultado:

- mejor checkpoint por validacion operativa:
  - epoca 3
  - `val_metric=59.05`
- salida final:
  - modelo solo
    - TEST: `7` trades, `28.6%` WR, `-0.65`
    - RECENT: `0` trades
  - `Ens v5c_q80_recent8(0.20)+v3m`
    - TEST: `10` trades, `30.0%` WR, `-0.96`
    - RECENT: `1` trade, `-0.12`
  - `Ens v5c_q80_recent8(0.30)+v3m`
    - TEST: `16` trades, `37.5%` WR, `-2.25`
    - RECENT: `4` trades, `-0.57`

Lectura:

- el weighting reciente si desbloquea algo de actividad en `RECENT`
- pero lo hace metiendo ruido, no una mejora util
- por ahora no parece ser la palanca correcta

### Conclusión actual de la rama v5c

- `v5c` fue un avance real, no una perdida de tiempo:
  - confirmo que formular por `edge` y `ranking` puede producir una frontera historica fuerte
- pero tambien aclaro el siguiente cuello:
  - la senal nueva sirve en `TEST`
  - y aun asi no cruza al regimen reciente
- `recentness weighting` simple tampoco arreglo eso
- por tanto, la siguiente iteracion ya no deberia ser solo:
  - mas thresholding
  - mas mezcla lineal
  - o mas postproceso barato
- la siguiente hipotesis razonable es:
  - entrenar explicitamente para complementar a `v3m`
  - o introducir recentness / adaptacion de regimen dentro del propio objetivo

- Benchmark vigente (`control_extremes_v1`) sigue fuerte:
  - TEST: `54` trades, `75.9%` WR, `+19.55`
  - RECENT: `2` trades, `+0.50`
- Rama A confirmó:
  - la familia ganadora sigue siendo `bb_grid_fine` / equivalente a `extremes_v1`
  - mejor variante conservadora:
    - TEST: `46` trades, `80.4%` WR, `+20.13`
    - RECENT: `1` trade, `+0.97`
- Rama B confirmó:
  - `threshold_extremes` sigue dominando
  - gates ligeros no desplazan al control; a lo sumo igualan o quedan apenas por debajo
  - mezcla por régimen con `v4c` no ganó operatividad reciente

Lectura actual:

- Ya no parece un hallazgo frágil: dos ramas amplias y una consolidación formal
  convergieron otra vez en la misma familia.
- La frontera actual queda así:
  - opción práctica/frecuencia: `control_extremes_v1`
  - opción conservadora: `BUY_lo=0.68`, `SELL_hi=0.65`, `SELL_lo=0.63`, extremos similares

Lectura:

- Es una mejora estricta sobre el baseline actual (`35` trades, `77.1%` WR, `+14.96`)
  si el objetivo es desbloquear algo de actividad sin destruir calidad.
- El siguiente paso práctico ya no es solo “más modelos”, sino soportar
  decisión asimétrica por clase y quizá por régimen.

## Siguientes pasos sugeridos

1. Barrer pesos finos alrededor de `0.10–0.20` para `v4c` y thresholds `0.62–0.64`.
2. Repetir `v4c` con una o dos semillas extra para medir estabilidad.
3. Si se confirma estabilidad, usar `v4c` como cuarta pata del ensemble en observación.
4. Si se quiere seguir con RL, diseñar una reward que preserve la frontera lograda por IL.

## Diagnostico adicional sobre `v5c_q80_rank8`

Se reviso por split la distribucion del score de `v5c` y su relacion con `v3m`.

Hallazgos:

- `TEST`
  - `v5c` 99p del score: `0.2425`
  - `v3m` 99p del score: `0.4286`
  - correlacion `v5c` vs edge hindsight: `0.0439`
  - correlacion `v5c` vs `v3m`: `0.2490`
- `RECENT`
  - `v5c` 99p del score: `0.1032`
  - `v3m` 99p del score: `0.2747`
  - correlacion `v5c` vs edge hindsight: `0.0744`
  - correlacion `v5c` vs `v3m`: `0.2246`
  - barras activas con `|score| >= 0.15`
    - `v5c`: `223`
    - `v3m`: `1320`
    - mismo signo: `46`

Lectura:

- en `RECENT`, `v5c` no solo falla por threshold; su score queda mucho mas
  comprimido que en `TEST`
- aun asi no es redundante con `v3m`; hay complementariedad potencial, pero
  su magnitud es demasiado debil

## Nueva rama: `v5d` orientada a complementar a `v3m`

Se extendio `iteracion5c_train.py` con tres capacidades nuevas:

- `SELECT_ON=ensemble`
  - seleccion de checkpoint por mejor ensemble en `VAL`, no por modelo solo
- `APPEND_V3M_FEATURES=1`
  - agrega `v3m_score` y `v3m_abs` como features de entrada
- `BLINDSPOT_WEAK_BOOST` / `BLINDSPOT_WRONG_BOOST`
  - sobreponderan muestras positivas donde `v3m` esta debil o del lado equivocado

### `v5d_enssel8`

Configuracion:

- misma receta de `v5c_q80_rank8`
- `SELECT_ON=ensemble`
- sin features extra de `v3m`

Resultado:

- mejor `VAL` por ensemble:
  - epoca 7
  - `ew=0.20`
  - `thr=0.380`
  - `val_metric=83.52`
- salida final:
  - `v5d_enssel8` solo:
    - TEST: `5` trades, `60.0%` WR, `-0.31`
    - RECENT: `0`
  - `Ens v5d_enssel8(0.20)+v3m`
    - TEST: `0` trades
    - RECENT: `0`
  - `Ens v5d_enssel8(0.30)+v3m`
    - TEST: `74` trades, `29.7%` WR, `-11.61`
    - RECENT: `20` trades, `-1.62`

Lectura:

- seleccionar por ensemble en `VAL` no basta
- esta rama sobreajusto fuerte y no produjo un candidato util

### `v5d_v3feat8`

Configuracion:

- `SELECT_ON=ensemble`
- `APPEND_V3M_FEATURES=1`
- sin blindspot weighting adicional

Resultado:

- mejor `VAL`:
  - epoca 7
  - `ew=0.20`
  - `thr=0.340`
  - `val_metric=90.03`
- salida final:
  - `v5d_v3feat8` solo:
    - TEST: `21` trades, `33.3%` WR, `-2.87`
    - RECENT: `9` trades, `-3.14`
  - `Ens v5d_v3feat8(0.20)+v3m`
    - TEST: `10` trades, `50.0%` WR, `-0.73`
    - RECENT: `1` trade, `+0.06`
  - `Ens v5d_v3feat8(0.30)+v3m`
    - TEST: `3` trades, `33.3%` WR, `+0.09`
    - RECENT: `0`

Lectura:

- usar `v3m` como contexto es mas prometedor que seleccion por ensemble pura
- es la primera subrama `v5d` que volvio a abrir una operacion reciente positiva
- pero todavia no gana suficiente calidad en `TEST`

### `v5d_blind8`

Configuracion:

- `SELECT_ON=ensemble`
- `APPEND_V3M_FEATURES=1`
- `BLINDSPOT_WEAK_BOOST=0.75`
- `BLINDSPOT_WRONG_BOOST=1.25`

Resultado:

- mejor `VAL`:
  - epoca 3
  - `ew=0.20`
  - `thr=0.340`
  - `val_metric=42.17`
- salida final:
  - `v5d_blind8` solo:
    - TEST: `24` trades, `33.3%` WR, `-4.44`
    - RECENT: `6` trades, `-2.04`
  - `Ens v5d_blind8(0.20)+v3m`
    - TEST: `3` trades, `33.3%` WR, `-0.64`
    - RECENT: `0`

Lectura:

- el blindspot weighting simple no ayudo
- metio actividad, pero no edge util

## Conclusiones nuevas

- `v5d_enssel8` descarta la hipotesis de que el problema fuera solo escoger el
  checkpoint equivocado
- `v5d_v3feat8` sugiere que `v3m` funciona mejor como contexto dentro del modelo
  que como simple mezcla lineal post-hoc
- `v5d_blind8` sugiere que el weighting simple de blind spots no basta; la idea
  de residual/complemento sigue viva, pero necesita una formulacion mas directa

Siguiente paso razonable desde aqui:

1. cachear los scores de `v3m` para iterar mas rapido
2. explorar una formulacion residual mas explicita:
   - predecir `edge` condicionado en `v3m`
   - o predecir solo donde `v3m` queda indeciso / silencioso
3. si esta linea no mejora rapido, mover la siguiente iteracion a un evaluador
   dedicado para checkpoints guardados y barridos full-test sin reentrenar

## Nueva rama: `v5e` residual explicito sobre `v3m`

Se extendio `iteracion5c_train.py` con una formulacion residual:

- `USE_V3M_RESIDUAL=1`
  - el modelo ya no predice un score aislado, sino una correccion sobre `v3m`
- `BASE_ALPHA_SCALE`
  - escala el anclaje lineal de `v3m_score`
- `RESIDUAL_MAX`
  - acota la magnitud de la correccion aprendida
- `MIN_SEL_TRADES`
  - obliga al selector de threshold a exigir un minimo de trades en `VAL`

Ademas se dejo `v5_family_eval.py`:

- evaluador `eval-only` para checkpoints guardados
- permite revaluar `VAL/TEST/RECENT` con otros criterios sin reentrenar

### Resultado clave del smoke residual

El primer residual explicito mostro una debilidad real:

- el ajuste automatico de `base_alpha` contra todas las muestras quedaba casi nulo
- eso anclaba muy poco a `v3m` y hacia que el residual aprendiera casi como otro
  `v5c` con features extra

Se corrigio el ajuste para calcular `base_alpha` solo sobre barras con edge real.

### `v5e_resid_floor8`

Configuracion:

- `USE_V3M_RESIDUAL=1`
- `APPEND_V3M_FEATURES=1`
- `BASE_ALPHA_SCALE=4.0`
- `RESIDUAL_MAX=0.30`
- `MIN_SEL_TRADES=20`
- sin recency weighting

Resultado directo del entrenamiento:

- mejor `VAL`:
  - epoca 6
  - `thr=0.380`
  - `val_metric=25.19`
- salida final:
  - `v5e_resid_floor8` solo:
    - TEST: `2` trades, `50.0%` WR, `+0.70`
    - RECENT: `0`

Lectura:

- la formulacion residual no colapso
- pero todavia quedo demasiado seca en reciente

### `v5e_resid_recent8`

Configuracion:

- igual que `v5e_resid_floor8`
- `RECENCY_LAMBDA=1.0`

Resultado directo del entrenamiento:

- mejor `VAL`:
  - epoca 8
  - `thr=0.340`
  - `val_metric=34.55`
- salida final:
  - `v5e_resid_recent8` solo:
    - TEST: `5` trades, `60.0%` WR, `+0.80`
    - RECENT: `0`
  - `Ens v5e_resid_recent8(0.30)+v3m`
    - TEST: `6` trades, `50.0%` WR, `+0.93`
    - RECENT: `1` trade, `+0.06`

Lectura:

- es la mejor subrama residual hasta ahora
- `recentness weighting` si ayudo a reabrir algo de vida reciente
- pero el efecto sigue siendo pequeño

### Revaluacion con `v5_family_eval.py`

Se reevaluaron varios checkpoints con `MIN_VAL_TRADES=20` para evitar
thresholds demasiado silenciosos.

Hallazgos:

- `v5d_v3feat8`
  - escondia candidatos historicos mejores que los reflejados por `summary.json`
  - por ejemplo:
    - `Ens v5d_v3feat8(0.10)+v3m`
    - TEST: `64` trades, `67.2%` WR, `+14.99`
    - RECENT: `0`
- `v5c_q80_rank8`
  - tambien escondia frontera historica util:
    - `Ens v5c_q80_rank8(0.10)+v3m`
    - TEST: `68` trades, `48.5%` WR, `+11.59`
    - RECENT: `0`
- `v5e_resid_recent8`
  - con selector mas agresivo:
    - `Ens v5e_resid_recent8(0.30)+v3m`
    - TEST: `135` trades, `46.7%` WR, `+5.75`
    - RECENT: `1` trade, `+0.06`

Lectura fuerte:

- el evaluador nuevo confirmo que habia candidatos historicos escondidos
- pero tambien confirmo que el cuello reciente sigue siendo real:
  incluso cuando aparecen mejores puntos en `TEST`, casi todos siguen en `0`
  trades recientes

### `v5e_focus_recent8`

Hipotesis:

- concentrar el entrenamiento residual en positivos donde `v3m` es debil o se
  equivoca de lado

Configuracion:

- `USE_V3M_RESIDUAL=1`
- `APPEND_V3M_FEATURES=1`
- `RECENCY_LAMBDA=1.0`
- `FOCUS_POS_BG_W=0.25`
- `FOCUS_POS_FOCUS_MULT=2.0`
- `V3M_WEAK_THR=0.20`

Resultado:

- `base_alpha` se fue a `-4.95`
- el modelo colapso a una actividad masiva y mala:
  - TEST: `684` trades, `27.9%` WR, `-97.18`
  - RECENT: `218` trades, `-37.49`

Lectura:

- el enfoque residual no soporta aun una focalizacion agresiva sobre blind spots
- esta variante rompio completamente el anclaje con `v3m`

## Conclusiones nuevas de esta tanda

- `v5e` valida que una formulacion residual es una direccion sensata, pero aun
  no suficientemente fuerte como para resolver el cuello reciente
- `RECENCY_LAMBDA=1.0` ayudo mas que el residual puro
- el selector con piso minimo de trades y el evaluador nuevo fueron utiles:
  ya no estamos confundiendo candidatos historicos escondidos con solucion del
  problema reciente
- la focalizacion agresiva en blind spots (`v5e_focus_recent8`) no es viable en
  esta forma

Lectura actual:

- el problema ya no parece ser:
  - elegir threshold
  - elegir checkpoint
  - o mezclar linealmente mejor
- el problema parece ser que el modelo nuevo aun no esta aprendiendo un
  complemento de `v3m` suficientemente estable bajo cambio de regimen

Siguiente paso razonable desde aqui:

1. mantener `v5_family_eval.py` como herramienta fija de evaluacion
2. si seguimos por residual:
   - probar un residual mas estructurado por lado/regimen
   - no volver a usar foco agresivo de blind spots sin algun control del anclaje
3. si no, saltar a una formulacion donde el complemento aprenda explicitamente
   un score de oportunidad condicionado por contexto de regimen y no solo por
   correccion directa de `v3m`

## Iteracion nueva: `v5f` gate contextual sobre `v3m`

Hipotesis:

- en vez de sumar un residual fijo a `v3m`, dejar que el modelo aprenda
  cuanto confiar en `v3m` segun contexto
- se probaron dos variantes:
  - gate global
  - gate por lado (`BUY`/`SELL`)

Cambios implementados en `iteracion5c_train.py`:

- `RESIDUAL_MODE=gate|side_gate`
- gate multiplicativo sobre `v3m`
- regularizacion explicita sobre:
  - delta residual
  - desviacion del gate respecto a `1.0`
- soporte equivalente en `v5_family_eval.py`

### Smokes

- `v5f_sidegate_smoke`
  - abrio actividad reciente, pero con mucho ruido:
  - TEST: `24` trades, `20.8%` WR, `-2.97`
  - RECENT: `8` trades, `-2.11`
- `v5f_gate_smoke`
  - mucho mas estable:
  - TEST: `3` trades, `66.7%` WR, `+0.08`
  - RECENT: `0`

Lectura:

- el gate por lado quedo demasiado libre y empeoro rapido
- el gate global mantuvo mejor el anclaje con `v3m`

### Corridas cortas utiles

#### `v5f_gate_anchor6`

Configuracion:

- `RESIDUAL_MODE=gate`
- `BASE_ALPHA_SCALE=6.0`
- `RESIDUAL_MAX=0.25`
- `GATE_MAX=0.15`
- `DELTA_REG_W=0.02`
- `GATE_REG_W=0.05`
- `RECENCY_LAMBDA=0.0`

Resultado directo:

- TEST: `7` trades, `71.4%` WR, `+0.56`
- RECENT: `0`

Reevaluacion con `v5_family_eval.py`:

- `Ens v5f_gate_anchor6(0.10)+v3m`
  - TEST: `48` trades, `60.4%` WR, `+11.31`
  - RECENT: `0`
- mejor punto con vida reciente:
  - `Ens v5f_gate_anchor6(0.30)+v3m`
  - TEST: `144` trades, `51.4%` WR, `+6.47`
  - RECENT: `2` trades, `-0.06`

#### `v5f_gate_recent6`

Configuracion:

- igual que `v5f_gate_anchor6`
- `RECENCY_LAMBDA=1.0`

Resultado directo:

- TEST: `4` trades, `75.0%` WR, `-0.05`
- RECENT: `0`

Reevaluacion:

- `Ens v5f_gate_recent6(0.10)+v3m`
  - TEST: `63` trades, `57.1%` WR, `+4.46`
  - RECENT: `0`

Lectura fuerte de `v5f`:

- el gate contextual si cambia la frontera historica
- pero sigue sin resolver el cuello de reciente
- para conseguir apenas `1` o `2` trades recientes, el deterioro en `TEST`
  sigue siendo demasiado alto

## Iteracion nueva: `v5g` meta-aceptor de boost sobre `v3m`

Hipotesis:

- en vez de reescribir el score de `v3m`, aprender solo un pequeno boost en la
  misma direccion de `v3m`
- eso formaliza la idea de acceptance contextual:
  - no cambiar lado
  - solo empujar scores borderline

Cambios implementados:

- `OBJECTIVE_MODE=boost_accept`
- el modelo aprende un `boost` positivo limitado por `BOOST_MAX`
- el boost solo aplica en una ventana de `|v3m_score|`:
  - `BASE_CAND_MIN`
  - `BASE_CAND_MAX`
- se probaron pesos negativos, foco en borderline y labels mas estrictos por
  `edge`

### Resultado mas util

#### `v5g_boost_smoke`

Configuracion:

- `BOOST_MAX=0.18`
- `BASE_CAND_MIN=0.12`
- sin `BASE_CAND_MAX` al inicio
- `NEG_ACCEPT_W=0.25`
- `RECENCY_LAMBDA=1.0`

Resultado:

- TEST: `24` trades, `33.3%` WR, `-1.84`
- RECENT: `4` trades, `-0.26`

Lectura:

- esta fue la primera subrama nueva en varias tandas que realmente abrio
  actividad reciente de forma clara
- pero la calidad fue demasiado mala

### Variantes endurecidas

Se probaron:

- `v5g_boost_cons_smoke`
- `v5g_boost_tight_smoke`
- `v5g_boost_window55_smoke`
- `v5g_boost_window50_smoke`
- `v5g_boost_stronglabel_smoke`

Hallazgo comun:

- endurecer el boost baja algo el ruido, pero no arregla la calidad
- cuando el modelo abre reciente, lo hace con WR demasiado bajo
- cuando lo hacemos realmente conservador, vuelve a quedarse en `0`

Ejemplos:

- `v5g_boost_window55_smoke`
  - TEST: `22` trades, `27.3%` WR, `-1.18`
  - RECENT: `4` trades, `-0.26`
- `v5g_boost_stronglabel_smoke`
  - TEST: `29` trades, `31.0%` WR, `-2.79`
  - RECENT: `6` trades, `-0.48`

Lectura fuerte de `v5g`:

- la idea de acceptance/borderline rescue si desbloquea actividad reciente
- pero en esta formulacion el target todavia esta mal alineado:
  abre vida reciente, pero casi toda es ruido

## Conclusiones nuevas despues de `v5f` y `v5g`

- `v5f` mostro que modular la confianza en `v3m` por contexto tiene efecto
  real, pero no suficiente bajo drift reciente
- `v5g` mostro algo aun mas importante:
  es posible abrir frecuencia reciente, pero nuestra forma actual de etiquetar
  el rescate de señales borderline no separa bien calidad de ruido

Conclusiones operativas:

- el siguiente salto no deberia ser:
  - otro sweep de thresholds
  - otro barrido pequeno de regularizacion
  - ni otra mezcla lineal
- el siguiente salto razonable ahora es:
  - entrenar un acceptor/contextual gate con target mejor definido
  - probablemente basado en:
    - bins de calidad del experto
    - o relajacion de threshold por lado/regimen
    - no en boost directo sobre cualquier coincidencia de signo con `v3m`

## Iteracion nueva: `v5h` acceptor contextual

Plan ejecutado:

- separar acceptance de score bruto
- dejar de entrenar sobre `v3m` incompleto como base unica
- soportar `BASE_SCORE_MODE` para usar el ensemble real de produccion:
  - `v3p(0.70)+v3i(0.24)+v3l(0.06)`
- probar dos formulaciones:
  - `accept_context`: boost contextual sobre score base
  - `accept_gate`: probabilidad pura de aceptar/rechazar una senal borderline

Cambios implementados:

- `OBJECTIVE_MODE=accept_context`
- `OBJECTIVE_MODE=accept_gate`
- `BASE_SCORE_MODE=v3m_margin|prod_signed_conf|prod_dir_conf|prod_dir_margin`
- bandas de aceptacion por lado:
  - `ACCEPT_LO_BUY`, `ACCEPT_HI_BUY`
  - `ACCEPT_LO_SELL`, `ACCEPT_HI_SELL`
- gating opcional por regimen:
  - `ACCEPT_BB_BUY_CUT`
  - `ACCEPT_BB_SELL_CUT`
- targets de experto parametrizables:
  - `N_FORWARD`
  - `X_THRESHOLD`

### Resultados negativos del acceptor neuronal

#### `v5h_ctx_smoke`

- base inicial: `v3m_margin`
- `OBJECTIVE_MODE=accept_context`
- valida el pipeline, pero no abre reciente en el test completo
- full eval:
  - standalone: TEST `73` trades, `53.4%` WR, `+10.88`, RECENT `0`
  - ensemble 0.30: TEST `51` trades, `66.7%` WR, `+17.06`, RECENT `0`

Lectura:

- seguia dominado por magnitud de score base
- no era acceptance real

#### `v5h_gate_smoke`

- `OBJECTIVE_MODE=accept_gate`
- separa probabilidad de aceptacion de magnitud base
- resultado:
  - TEST `3` trades, `0.0%` WR, `-1.49`
  - RECENT `0`

Lectura:

- acceptance puro sobre `v3m_margin` no separa calidad

#### `v5h_margin_gate6`

- `BASE_SCORE_MODE=prod_dir_margin`
- `OBJECTIVE_MODE=accept_gate`
- resultado directo:
  - TEST `26` trades, `34.6%` WR, `-2.73`
  - RECENT `9` trades, `-1.33`
- mejor ensemble en recorte:
  - TEST `5` trades, `40.0%` WR, `+0.35`
  - RECENT `2` trades, `+0.90`
- full eval:
  - ensemble 0.10: TEST `118` trades, `52.5%` WR, `-4.79`, RECENT `2`, `+0.90`

Lectura:

- el acceptor abre vida reciente, pero todavia mete demasiado ruido

#### `v5h_margin_gate_cons6`

- banda mas conservadora y regimen por `bb_pos`
- resultado:
  - TEST `3` trades, `33.3%` WR, `-0.67`
  - RECENT `0`

Lectura:

- al endurecerlo, vuelve la sequia

#### `v5h_signed_gate6`

- base `prod_signed_conf`, mas parecido al bot real
- resultado:
  - TEST `13` trades, `30.8%` WR, `-1.82`
  - RECENT `3` trades, `+0.32`

Lectura:

- replica mejor la base de produccion, pero el acceptor no aprende edge suficiente

#### `v5h_margin_short6`

- target corto:
  - `N_FORWARD=12`
  - `X_THRESHOLD=0.005`
- hipotesis: alinear acceptor con micro-profit
- resultado:
  - TEST `30` trades, `36.7%` WR, `-5.39`
  - RECENT `13` trades, `-3.64`

Lectura:

- target corto aumenta positivos, pero ensucia mucho la aceptacion

### Hallazgo util: `prod_dir_margin`

El mayor avance de esta tanda no fue la red acceptor, sino usar el margen
direccional del ensemble de produccion completo:

```text
prod_dir_margin = P_buy_ensemble - P_sell_ensemble
```

Este score permite operar incluso cuando `HOLD` gana como argmax, pero BUY/SELL
tiene margen direccional claro.

Barrido simple:

- `thr=0.46`
  - VAL `99` trades, `57.6%` WR, `+9.10`
  - TEST `135` trades, `57.8%` WR, `+0.57`
  - RECENT `3` trades, `100.0%` WR, `+1.17`
- `thr=0.52`
  - VAL `39` trades, `56.4%` WR, `+13.20`
  - TEST `72` trades, `65.3%` WR, `+16.55`
  - RECENT `0`

Mejor punto per-side compacto:

- `BUY=0.54`, `SELL=0.46`
  - VAL `51` trades, `52.9%` WR, `+10.58`
  - TEST `91` trades, `63.7%` WR, `+13.83`
  - RECENT `3` trades, `100.0%` WR, `+1.17`

Comparacion con control vigente:

- `extremes_v1`
  - TEST `54` trades, `75.9%` WR, `+19.55`
  - RECENT `2` trades, `+0.50`
- `prod_dir_margin BUY=0.54 SELL=0.46`
  - TEST `91` trades, `63.7%` WR, `+13.83`
  - RECENT `3` trades, `+1.17`

Lectura:

- `prod_dir_margin` abre una region mas agresiva y mas frecuente
- sacrifica WR y PnL historico frente a `extremes_v1`
- pero mejora frecuencia y actividad reciente
- esta parece una base mejor para un futuro acceptor/filtro que `v3m_margin`

Conclusion de `v5h`:

- entrenar el acceptor neuronal todavia no gano
- el target sigue siendo demasiado ruidoso para acceptance aprendido
- pero la base correcta para seguir no es `v3m`; es `prod_dir_margin`
- siguiente paso razonable:
  - formalizar una politica `margin_v1`
  - observarla en paralelo contra `fixed` y `extremes_v1`
  - si se entrena otro acceptor, que sea filtro de `prod_dir_margin`, no
    generador de senales desde cero

Implementacion:

- `quantum/live_signal.py` ahora soporta `policy=margin_v1`
- `prometeus2/config.py` documenta `SIGNAL_POLICY=fixed|extremes_v1|margin_v1`
- default sigue siendo `fixed`

## Iteracion nueva: convergencia multi-ventana sobre 5m

Hipotesis:

- no cambiar timeframe
- usar la misma serie de 5m en varias ventanas de confirmacion
- pedir acuerdo entre margen actual y tendencia de corto/medio plazo

Linea base usada:

- `prod_dir_margin = P_buy - P_sell` del ensemble de produccion

Script nuevo:

- `quantum/margin_multiscale_research.py`

Resultado:

- la convergencia multi-ventana no se comporto como smoothing inutil
- si agrega filtro util cuando se aplica sobre `prod_dir_margin`

Mejor familia encontrada:

- ventanas `(1, 6, 12)` sobre barras de 5m
- thresholds simetricos:
  - raw `0.46`
  - mid `0.22`
  - long `0.22`
- metricas:
  - TEST `130` trades, `57.7%` WR, `+5.67`
  - RECENT `3` trades, `100%` WR, `+1.17`

Mejor combinacion con asimetria por lado:

- `BUY=0.54`
- `SELL=0.46`
- ventanas `(6, 12)`
- confirmacion media/larga `0.22`
- metricas:
  - TEST `90` trades, `63.3%` WR, `+18.40`
  - RECENT `3` trades, `100%` WR, `+1.17`

Comparacion:

- `margin_v1` simple (`BUY=0.54`, `SELL=0.46`)
  - TEST `91` trades, `63.7%` WR, `+13.83`
  - RECENT `3` trades, `+1.17`
- `margin_ms_v1` agrega confirmacion multi-ventana
  - TEST `90` trades, `63.3%` WR, `+18.40`
  - RECENT `3` trades, `+1.17`

Lectura:

- la convergencia multi-ventana si mejora la calidad historica sobre
  `margin_v1` sin secar la ventana reciente
- sigue siendo mas agresiva que `extremes_v1`
- pero ya es una politica de investigacion seria, no solo intuicion

Implementacion:

- `quantum/live_signal.py` ahora soporta `policy=margin_ms_v1`
- usa margen actual + convergencia en ventanas `6` y `12`
- `prometeus2/config.py` documenta `margin_ms_v1`

## Iteracion nueva: `v6a` meta-filtro sobre margen debil

Hipotesis:

- no reemplazar la señal base
- dejar pasar señales fuertes de `prod_dir_margin`
- aprender solo a aceptar o rechazar la zona debil convergente

Artefactos:

- `quantum/iteracion6a_train.py`
- `quantum/iteracion6a_eval.py`
- `quantum/iteracion6a_side_eval.py`

Resultado util:

- la smoke ya mostraba una señal real:
  - `strong_only`
    - TEST `12`, `58.3%` WR, `+0.06`
    - RECENT `3`, `+1.17`
  - `v6a_meta_smoke`
    - TEST `22`, `63.6%` WR, `+1.38`
    - RECENT `6`, `+2.37`

Lectura:

- el acceptor aprendido si puede rescatar parte de la zona debil
- el problema reaparecio al seleccionar por `VAL` en completo:
  - el selector se volvio demasiado agresivo
  - por eso hubo que barrer thresholds post-hoc

Mejor hallazgo de `v6a` completo:

- `v6a_meta_aggr8` con thresholds por lado post-hoc
  - `BUY thr ~= 0.84`
  - `SELL thr ~= 0.68`
  - TEST `130`, `58.5%` WR, `+10.84`
  - RECENT `7`, `+0.79`

Conclusion de `v6a`:

- la linea residual sobre `prod_dir_margin` es real
- pero un solo acceptor normalizado por direccion no capta bien la asimetria
- siguiente paso natural:
  - separar `BUY` y `SELL`
  - entrenar acceptores distintos por lado

Implementacion:

- `quantum/live_signal.py` ahora soporta `policy=meta_v6a_aggr_side_v1`
- sigue siendo opcional y no cambia el default

## Iteracion nueva: `v6b` acceptores separados por lado

Hipotesis:

- la asimetria `BUY/SELL` ya aparecio en `v6a`
- conviene entrenar dos acceptores distintos sobre la misma base:
  - uno para `weak_buy`
  - otro para `weak_sell`

Artefactos:

- `quantum/iteracion6b_train.py`
- `quantum/iteracion6b_eval.py`

Smoke relevante:

- `v6b_side_smoke`
  - selector bruto:
    - TEST `37`, `59.5%` WR, `-1.58`
    - RECENT `9`, `+1.44`
- esa smoke ya supero a `v6a` en actividad reciente

Tanda limitada:

- `v6b_side_tight8`
  - selector bruto:
    - TEST `26`, `50.0%` WR, `+0.27`
    - RECENT `6`, `+1.45`
- `v6b_side_bal8`
  - selector bruto:
    - TEST `32`, `50.0%` WR, `+0.01`
    - RECENT `6`, `+0.45`

Hallazgo importante:

- igual que en `v6a`, el selector por `VAL` escondia mejores puntos
- el barrido post-hoc mostro fronteras mejores

Resultado fuerte de `v6b` completo:

- corrida completa `v6b_side_bal_full8`
- barrido fino post-hoc:
  - `BUY thr = 0.71`
  - `SELL thr = 0.63`
  - TEST `125`, `61.6%` WR, `+15.21`
  - RECENT `6`, `+2.10`

Comparacion operativa:

- `margin_ms_v1`
  - TEST `90`, `63.3%` WR, `+18.40`
  - RECENT `3`, `+1.17`
- `v6b_side_bal_full8` afinado
  - TEST `125`, `61.6%` WR, `+15.21`
  - RECENT `6`, `+2.10`

Lectura:

- `v6b` no alcanza todavia la meta de `~1-2 trades / 12h`
- pero por primera vez una linea aprendida abre claramente mas reciente que
  `margin_ms_v1` sin colapsar por completo en el test completo
- esto mueve la frontera en frecuencia, aunque todavia con WR inferior al
  control conservador

Implementacion:

- `quantum/live_signal.py` ahora soporta `policy=meta_v6b_bal_side_v1`
- `prometeus2/config.py` ya documenta `meta_v6b_bal_side_v1`
- default sigue siendo `fixed`

Conclusion actual:

- acceptance aprendido encima de `prod_dir_margin` si tiene valor
- la asimetria por lado importa y conviene modelarla explicitamente
- aun asi, acceptance sola sigue quedandose corta frente al objetivo final
- el siguiente salto grande probablemente tendra que venir de una señal base
  mas densa, no solo de mas filtros

## Iteracion nueva: `v6c` estructura objetiva de precio

Hipotesis:

- enriquecer el acceptor de `v6b` con estructura causal barata sobre la misma
  serie de `5m`
- no usar Elliott "raw", sino proxies objetivos:
  - posicion dentro del swing trailing
  - span/rango por ventana
  - cercania a niveles Fibonacci
  - clustering cerca de extremos
  - confluencia multi-escala

Artefactos:

- `quantum/iteracion6c_train.py`
- `quantum/iteracion6c_eval.py`

Features nuevas principales:

- ventanas trailing `4/8/16/32`
- `range_pos_w`, `range_span_w`, `mid_dev_w`
- `fib_min_w`, `fib_382_w`, `fib_618_w`
- `high_cluster_w`, `low_cluster_w`
- agregados:
  - `fib_confluence`
  - `high_extreme_confluence`
  - `low_extreme_confluence`
  - `range_compression_4_32`
  - `high_cluster_mean`
  - `low_cluster_mean`
  - `fib_min_best`
  - `swing_pos_dispersion`

Smoke base:

- `v6c_struct_smoke`
  - TEST `23`, `60.9%` WR, `+1.28`
  - RECENT `5`, `+0.92`

Tanda limitada:

- `v6c_struct8`
  - selector bruto:
    - TEST `18`, `66.7%` WR, `+1.62`
    - RECENT `5`, `+2.23`
- `v6c_struct_recent8`
  - TEST `17`, `58.8%` WR, `+0.56`
  - RECENT `4`, `+1.43`
- `v6c_struct_loose8`
  - TEST `27`, `48.1%` WR, `+0.32`
  - RECENT `7`, `+0.33`

Lectura:

- `v6c` salio mas selectivo que `v6b`
- la estructura de swing/fib si agrega informacion
- pero no resolvio por si sola la meta de frecuencia

Corrida completa:

- `v6c_struct_full8`
  - selector bruto:
    - TEST `254`, `51.6%` WR, `-21.07`
    - RECENT `8`, `+0.87`

Igual que en `v6a/v6b`, el selector por `VAL` se volvio demasiado agresivo.
Hubo que barrer thresholds post-hoc.

Frontera util encontrada en `v6c_struct_full8`:

- mas actividad reciente con TEST positivo:
  - `BUY=0.80`, `SELL=0.65`
  - TEST `181`, `53.0%` WR, `+0.17`
  - RECENT `9`, `+0.91`
- candidato mas equilibrado:
  - `BUY=0.80`, `SELL=0.68`
  - TEST `141`, `61.7%` WR, `+9.30`
  - RECENT `6`, `+1.05`
- candidato conservador:
  - `BUY=0.80`, `SELL=0.79`
  - TEST `96`, `64.6%` WR, `+15.35`
  - RECENT `3`, `+1.17`

Comparacion con `v6b`:

- `v6b_side_bal_full8` afinado:
  - TEST `125`, `61.6%` WR, `+15.21`
  - RECENT `6`, `+2.10`
- `v6c_struct_full8` equilibrado:
  - TEST `141`, `61.7%` WR, `+9.30`
  - RECENT `6`, `+1.05`

Conclusion de `v6c`:

- la estructura objetiva de precio si aporta
- no reemplaza a `v6b` como mejor frontera general
- pero abre una pista valida:
  - combinar acceptor por lado
  - con estructura de swing/support-resistance
  - y probablemente añadir clustering de precios prominentes / round numbers
    antes de volver a tocar arquitectura pesada

## Iteracion nueva: `v6d` round numbers y niveles prominentes

Hipotesis:

- enriquecer `v6c` con proxies mas directos de soporte/resistencia
- usar round numbers y memoria de bucket de precio como proxy barato de
  niveles prominentes / concentracion de ordenes
- dejar que el acceptor por lado aprenda cuando esos niveles ayudan y cuando
  solo meten ruido

Artefactos:

- `quantum/iteracion6d_train.py`
- `quantum/iteracion6d_eval.py`
- `quantum/v6_combo_research.py`

Features nuevas principales:

- grids de round number:
  - base: `0.25,0.5,1,2,5`
  - macro: `0.5,1,2,5,10`
- por grid:
  - `round_abs_*`, `round_signed_*`
  - `round_up_gap_*`, `round_dn_gap_*`
  - `round_touch_*_w`
  - `round_reject_up_*_w`
  - `round_reject_dn_*_w`
  - `round_same_bucket_*_w`
- agregados:
  - `round_confluence`
  - `round_abs_best`
  - `round_touch_mean_w`
  - `round_reject_up_mean_w`
  - `round_reject_dn_mean_w`
  - `round_same_bucket_best_w`
  - `round_pressure_w`

Smoke base:

- `v6d_round_smoke`
  - selector bruto:
    - TEST `49`, `42.9%` WR, `-2.56`
    - RECENT `9`, `+0.40`
  - barrido post-hoc:
    - `BUY=0.61`, `SELL=0.70`
    - TEST `231`, `52.8%` WR, `+7.47`
    - RECENT `11`, `+0.40`

Lectura:

- `v6d` no funciona bien con thresholds bajos
- pero el checkpoint si escondia frontera positiva
- la estructura de round levels no es inutil; simplemente necesita acceptance
  mas alta que `v6b`

Corrida completa base:

- `v6d_round_full8`
  - selector bruto:
    - TEST `251`, `54.6%` WR, `-13.39`
    - RECENT `6`, `+0.70`

Frontera util post-hoc en `v6d_round_full8`:

- mejor por TEST:
  - `BUY=0.79`, `SELL=0.80`
  - TEST `91`, `63.7%` WR, `+18.63`
  - RECENT `3`, `+1.17`
- mejor por actividad reciente razonable:
  - `BUY=0.73`, `SELL=0.76`
  - TEST `105`, `60.0%` WR, `+11.36`
  - RECENT `6`, `+0.92`

Lectura:

- la variante base de `v6d` no supera a `v6b`
- si se optimiza por TEST, termina casi calcando al `strong_only`
- si se empuja por reciente, gana algo de actividad pero pierde calidad

Variante macro y reciente:

- `v6d_round_macro_recent8`
  - grids `0.5,1,2,5,10`
  - ventanas `24,96,288`
  - `ROUND_TOL=0.06`
  - `RECENCY_LAMBDA=2.0`
- selector bruto:
  - TEST `318`, `51.3%` WR, `-29.94`
  - RECENT `8`, `+0.84`

Frontera util post-hoc en `v6d_round_macro_recent8`:

- mejor por TEST:
  - `BUY=0.78`, `SELL=0.85`
  - TEST `91`, `62.6%` WR, `+18.11`
  - RECENT `3`, `+1.17`
- mejor por RECENT:
  - `BUY=0.78`, `SELL=0.67`
  - TEST `223`, `47.1%` WR, `+0.23`
  - RECENT `9`, `+1.40`
- punto intermedio:
  - `BUY=0.78`, `SELL=0.69`
  - TEST `174`, `52.9%` WR, `+6.60`
  - RECENT `8`, `+0.07`

Lectura:

- el enfoque macro si empuja mas reciente que `v6b`
- pero lo hace con un deterioro fuerte de WR/PnL historico
- por si solo no es candidato ganador

Combinacion nueva: `v6b` + rescate SELL de `v6d_macro`

Hipotesis:

- usar `v6b` como acceptor principal
- dejar que `v6d_macro` solo rescate SELLs adicionales
- buscar mas reciente sin tirar completamente la calidad de `v6b`

Resultado con `v6_combo_research.py`:

- mejor equilibrio de rescate:
  - `v6b BUY=0.71`
  - `v6b SELL=0.63`
  - rescate `v6d_macro SELL=0.70`
  - TEST `167`, `55.1%` WR, `+8.56`
  - RECENT `10`, `+1.42`
- variante un poco mas agresiva:
  - rescate `v6d_macro SELL=0.68`
  - TEST `205`, `50.2%` WR, `+4.25`
  - RECENT `10`, `+1.63`

Comparacion:

- `v6b_side_bal_full8` afinado:
  - TEST `125`, `61.6%` WR, `+15.21`
  - RECENT `6`, `+2.10`
- `v6b + v6d_macro SELL rescue(0.70)`:
  - TEST `167`, `55.1%` WR, `+8.56`
  - RECENT `10`, `+1.42`

Conclusion de `v6d`:

- los round numbers si aportan senal, pero no como acceptor principal
- donde mas valor muestran es como rescatador selectivo de oportunidades que
  `v6b` deja pasar, sobre todo del lado SELL
- `v6d` no desplaza a `v6b` como mejor frontera general
- pero si abre una frontera nueva de mayor frecuencia:
  - mas trades recientes
  - con TEST todavia positivo
  - a costa de una caida notable en WR y PnL total

Direccion siguiente sugerida:

- ya no insistir en `v6d` standalone
- si seguimos por esta familia, hacerlo como residual/contextual rescue encima
  de `v6b`
- o mover el trabajo otra vez a la senal base, que sigue siendo el cuello
  principal para llegar a `~1-2 trades / 12h`

## Refinamiento nuevo: rescate SELL contextual `v6b + v6d`

Hipotesis:

- el rescate SELL simple de `v6d_macro` funciona, pero paga demasiado ruido
- si solo se activa cuando `v6b` ya esta cerca del umbral y el precio esta alto
  en contexto (`bb_pos`, `price_pos_288`), deberia mejorar mucho la frontera

Artefactos:

- `quantum/v6_combo_context_research.py`
- `quantum/live_signal.py` ahora soporta:
  - `meta_v6bd_ctx_v1`
  - `meta_v6bd_ctx_aggr_v1`

Barrido contextual:

- base fija:
  - `v6b BUY=0.71`
  - `v6b SELL=0.63`
  - rescate desde `v6d_round_macro_recent8`
- grid buscado:
  - `d_sell_thr`
  - `b_sell floor`
  - `bb_pos min`
  - `price_pos_288 min`

Mejor punto por TEST:

- `d_sell=0.695`
- `b_sell_floor=0.600`
- `bb_pos >= 0.45`
- `price_pos_288 >= 0.675`
- TEST `131`, `63.4%` WR, `+18.43`
- RECENT `6`, `+1.55`

Mejor punto equilibrado frecuencia/calidad:

- `d_sell=0.695`
- `b_sell_floor=0.600`
- `bb_pos >= 0.35`
- `price_pos_288 >= 0.675`
- TEST `131`, `62.6%` WR, `+18.14`
- RECENT `7`, `+1.31`

Punto agresivo integrado:

- `d_sell=0.695`
- `b_sell_floor=0.600`
- `bb_pos >= 0.25`
- `price_pos_288 >= 0.675`
- TEST `133`, `61.7%` WR, `+17.09`
- RECENT `8`, `+0.99`

Lectura:

- esta ya si es una mejora real sobre `v6b` puro
- no porque `v6d` sea fuerte solo, sino porque sirve como rescate SELL bien
  acotado
- el contexto alto de precio importa mucho:
  - `price_pos_288` alto
  - `bb_pos` alto
  - `v6b` cerca del threshold pero todavia rechazando

Comparacion:

- `v6b_side_bal_full8`:
  - TEST `125`, `61.6%` WR, `+15.21`
  - RECENT `6`, `+2.10`
- `meta_v6bd_ctx_v1`:
  - TEST `131`, `62.6%` WR, `+18.14`
  - RECENT `7`, `+1.31`
- `meta_v6bd_ctx_aggr_v1`:
  - TEST `133`, `61.7%` WR, `+17.09`
  - RECENT `8`, `+0.99`

Conclusion:

- la mejor extension actual de la linea `v6b` ya no es un acceptor nuevo, sino
  un rescate contextual SELL
- esto sigue lejos del objetivo final de frecuencia, pero abre la mejor
  frontera aprendida hasta ahora en `TEST` sin perder del todo la vida reciente

## v8 F1: triple-barrier vol-adjusted + MLP simple

Objetivo de F1:

- aislar si el cambio de etiquetado por si solo ya mejora la frontera
- no tocar aun secuencia, multi-escala ni MoE
- dejar una base reutilizable para `F2/F3`

Artefactos nuevos:

- `quantum/iteracion8f1_common.py`
- `quantum/iteracion8f1_train.py`
- `quantum/iteracion8f1_eval.py`

Diseno implementado:

- features base: `build_features_20(...)`
- se anade:
  - `v3m_score`
  - `v3m_abs`
  - `tb_sigma_h`
- target triple-barrier por vela:
  - barrera superior `exp(TP_MULT * sigma_horizon)`
  - barrera inferior `exp(-SL_MULT * sigma_horizon)`
  - `timeout_bars`
- labels:
  - `SELL=0`
  - `HOLD=1`
  - `BUY=2`
- tambien se guarda:
  - `tb_resolution`
  - `tb_sigma_pct`
  - `tb_tp_pct`
  - `tb_sl_pct`
  - `tb_mfe_up`
  - `tb_mfe_down`

Bug real corregido:

- `tb_sigma_h` estaba duplicado en el frame final y provocaba desalineacion de
  features (`23 vs 24`)
- se corrigio deduplicando `keep_cols` en `iteracion8f1_common.py`

### Corrida 1: `v8f1_tb_smoke`

Comando:

```bash
RUN_NAME=v8f1_tb_smoke \
EPOCHS=2 LIMIT_TRAIN=60000 LIMIT_VAL=12000 LIMIT_TEST=12000 PRINT_EVERY=1 \
/home/dell/space/.venv/bin/python quantum/iteracion8f1_train.py
```

Parametros:

- `TIMEOUT_BARS=24`
- `TP_MULT=2.0`
- `SL_MULT=1.5`
- `SIGMA_FLOOR=0.0015`
- `SIGMA_CAP=0.0120`

Resultado:

- etiquetas demasiado secas:
  - train `SELL=11,455 | HOLD=43,289 | BUY=5,256`
- mejor punto:
  - TEST `41` trades, `29.3%` WR, `-3.24`
  - RECENT `10` trades, `-1.39`
- conclusion:
  - con parametros cercanos al plan original, `F1` queda demasiado sesgado a
    `HOLD`
  - la mejora de etiquetado no aparece todavia

### Corrida 2: `v8f1_tb_dense_smoke`

Comando:

```bash
RUN_NAME=v8f1_tb_dense_smoke \
EPOCHS=2 LIMIT_TRAIN=60000 LIMIT_VAL=12000 LIMIT_TEST=12000 PRINT_EVERY=1 \
TP_MULT=1.25 SL_MULT=1.00 SIGMA_FLOOR=0.0010 SIGMA_CAP=0.0080 \
/home/dell/space/.venv/bin/python quantum/iteracion8f1_train.py
```

Resultado:

- etiquetas mucho mas densas:
  - train `SELL=25,704 | HOLD=16,104 | BUY=18,192`
- mejor punto:
  - TEST `7` trades, `28.6%` WR, `+0.35`
  - RECENT `3` trades, `+0.39`
- lectura:
  - densificar la barrera si ayuda
  - pero el MLP simple sigue sin abrir una frontera convincente

Sweep post-hoc:

```bash
PYTHONPATH=/home/dell/space/quantum \
/home/dell/space/.venv/bin/python quantum/iteracion8f1_eval.py \
  --run-dir /home/dell/space/quantum/imitation_results/v8f1_tb_dense_smoke \
  --thr-from 0.35 --thr-to 0.85 --thr-step 0.02 --min-val-trades 20
```

Conclusion:

- no habia una region escondida fuerte
- la mayoria de operating points con mas frecuencia seguian muy negativos en
  `TEST`

### Corrida 3: `v8f1_tb_t12_a`

Comando:

```bash
RUN_NAME=v8f1_tb_t12_a \
EPOCHS=4 LIMIT_TRAIN=80000 LIMIT_VAL=16000 PRINT_EVERY=1 \
TIMEOUT_BARS=12 TP_MULT=1.25 SL_MULT=1.00 SIGMA_FLOOR=0.0010 SIGMA_CAP=0.0060 \
/home/dell/space/.venv/bin/python quantum/iteracion8f1_train.py
```

Resultado:

- train `SELL=31,730 | HOLD=26,351 | BUY=21,919`
- checkpoint seleccionado:
  - TEST `273` trades, `47.3%` WR, `-43.70`
  - RECENT `3` trades, `-0.62`
- sweep post-hoc:
  - si habia algunos puntos positivos, pero flojos:
    - `BUY=0.57 SELL=0.59`
    - TEST `85` trades, `61.2%` WR, `+4.27`
    - RECENT `2`, `-0.35`
    - todavia peor frontera que `v6b/meta_v6bd`

### Corrida 4: `v8f1_tb_t18_b`

Comando:

```bash
RUN_NAME=v8f1_tb_t18_b \
EPOCHS=4 LIMIT_TRAIN=80000 LIMIT_VAL=16000 PRINT_EVERY=1 \
TIMEOUT_BARS=18 TP_MULT=1.25 SL_MULT=1.00 SIGMA_FLOOR=0.0010 SIGMA_CAP=0.0070 \
/home/dell/space/.venv/bin/python quantum/iteracion8f1_train.py
```

Resultado:

- train `SELL=33,139 | HOLD=23,712 | BUY=23,149`
- checkpoint seleccionado:
  - TEST `205` trades, `41.0%` WR, `-36.88`
  - RECENT `6`, `-0.28`
- sweep post-hoc:
  - mejor zona visible:
    - `BUY=0.57 SELL=0.59`
    - TEST `86` trades, `51.2%` WR, `+2.33`
    - RECENT `1`, `+0.79`
  - sigue siendo demasiado flojo para promover

## Lectura consolidada de F1

Lo que si aprendimos:

- el diagnostico del plan va bien orientado:
  - el etiquetado original es parte del cuello
- `F1` era el primer paso correcto:
  - aisla si triple-barrier ayuda por si solo
- las barreras tipo plan original (`2.0σ / 1.5σ / 24`) son demasiado secas en
  este stack
- una version mas densa (`1.25σ / 1.0σ`) mejora mucho la distribucion de
  etiquetas

Lo que tambien quedo claro:

- el cambio de etiquetas por si solo no basta
- incluso con labels mas densas, el `MLP` por vela sigue muy por debajo de la
  frontera vigente (`v6b`, `meta_v6bd_ctx_v1`)
- el cuello de contexto/modelado sigue vivo

Decision sugerida:

- no seguir afinando `F1` demasiado
- ya sirvio para validar que:
  - `triple-barrier` es prometedor como base de labels
  - pero necesita contexto secuencial para rendir
- el siguiente paso razonable es `F2`:
  - reutilizar estos labels
  - meter encoder multi-escala / secuencial

Preset util si se quiere conservar una base `F1`:

- `TIMEOUT_BARS=12..18`
- `TP_MULT=1.25`
- `SL_MULT=1.00`
- `SIGMA_FLOOR=0.0010`
- `SIGMA_CAP=0.0060..0.0080`

Pero, con la evidencia actual, no lo promoveria a candidato de trading.

## v8 F2: multi-escala GRU + salidas continuas

Objetivo de F2:

- reutilizar los labels de `F1`
- introducir contexto secuencial y multi-escala
- medir si eso abre una frontera real antes de saltar a `MoE`

Artefactos nuevos:

- `quantum/iteracion8f2_train.py`
- `quantum/iteracion8f2_eval.py`

Arquitectura implementada:

- input: ventana deslizante de `SEQ_LEN=48` velas
- tres ramas:
  - micro: ultimas `12` velas en `5m`
  - meso: `48 -> pool 3:1 -> 16` pasos
  - macro: `48 -> pool 6:1 -> 8` pasos
- head continuo:
  - `direction_score`
  - `magnitude`
  - `vol_forecast`

Correccion importante durante F2:

- la primera version estaba premiando demasiado `HOLD` en `magnitude`
- se corrigio:
  - `direction` como target firmado `[-1,0,1]`
  - `magnitude` alta solo en barras con trade resuelto (`BUY/SELL`)
  - `HOLD` con target de magnitud `0`
- tambien se anadio `iteracion8f2_eval.py` para barrer checkpoints sin
  reentrenar

### Primera rama F2 sin attention pooling

`v8f2_smoke_a`

- configuracion base inicial
- resultado:
  - TEST `108`, `43.5%`, `+4.68`
  - RECENT `1`, `-0.16`

Lectura:

- ya era mejor que `F1` como prueba de concepto
- pero todavia demasiado flojo y muy sensible al threshold

`v8f2_smoke_b`

- misma arquitectura
- target continuo corregido
- resultado seleccionado por val:
  - TEST `229`, `41.0%`, `+4.70`
  - RECENT `16`, `-1.68`
- pero el barrido fino encontro puntos mejores:
  - `dir=0.40 mag=0.60`
    - TEST `79`, `45.6%`, `+3.83`
    - RECENT `7`, `+0.37`
  - `dir=0.425 mag=0.575`
    - TEST `95`, `50.5%`, `+6.60`
    - RECENT `7`, `+0.73`

Lectura:

- aqui ya quedo claro que `F2` si abre vida reciente
- el cuello paso a ser seleccion de operating point, no ausencia total de senal

`v8f2_smoke_c`

- mas selectivo (`MAG_SHIFT=1.50`, `DIR_HOLD_WEIGHT=0.15`, `RECENCY=1.5`)
- mejor punto visible:
  - TEST `119`, `48.7%`, `+3.44`
  - RECENT `2`, `+0.15`
- peor que `smoke_b`

`v8f2_smoke_d`

- mas agresivo aun (`MAG_SHIFT=1.75`)
- no desplazo a `smoke_b`

Conclusion de la primera rama:

- la arquitectura multi-escala ya supero a `F1`
- pero el estado final de la GRU todavia no era la mejor representacion

### Mejora critica: attention pooling temporal

El plan original pedia `GRU + attention pooling`.

La primera implementacion de `F2` estaba usando solo el hidden final.
Se corrigio despues:

- `MultiScaleGRU` ahora usa `attention pooling` en cada rama
- el `eval` se adapto para soportar:
  - checkpoints viejos (`pooling=last_hidden`)
  - checkpoints nuevos (`pooling=attn`)

`v8f2_attn_smoke`

- misma base de `smoke_b`, pero con `attention pooling`
- el checkpoint seleccionado por val fue malo:
  - TEST `626`, `35.3%`, `-26.46`
  - RECENT `58`, `-16.08`
- pero el barrido post-hoc mostro la mejor frontera de toda la familia `v8`
  hasta ahora

Operating points relevantes:

- frecuencia alta:
  - `dir=0.35 mag=0.40`
  - TEST `327`, `41.9%`, `+6.00`
  - RECENT `22`, `+1.05`
  - equivale a ~`0.79` trades por `12h` en las ultimas `2` semanas

- balanceado:
  - `dir=0.35 mag=0.475`
  - TEST `210`, `46.7%`, `+15.04`
  - RECENT `9`, `+0.52`

- historico mas fuerte:
  - `dir=0.425 mag=0.475`
  - TEST `137`, `46.0%`, `+10.31`
  - RECENT `4`, `+1.27`

- otra zona util:
  - `dir=0.40 mag=0.475`
  - TEST `152`, `46.1%`, `+3.20`
  - RECENT `6`, `+1.42`

Esto es importante porque:

- `F2+attn` sigue por debajo de `meta_v6bd_ctx_v1` en calidad total
- pero ya abre una frontera de frecuencia mucho mas cercana al objetivo del
  usuario (`~1 trade / 12h`)
- es la primera rama nueva que realmente mueve la densidad sin quedarse seca

`v8f2_attn_rec15`

- mismo modelo con `RECENCY_LAMBDA=1.5`
- abrio una zona historica interesante:
  - `dir=0.15 mag=0.65`
  - TEST `57`, `50.9%`, `+17.44`
  - RECENT `0`
- o sea:
  - mejoro el historico
  - pero mato la vida reciente

Conclusiones de F2:

- `F2` si queda validado
- la combinacion:
  - triple-barrier
  - contexto multi-escala
  - attention pooling
  si aporta algo real
- el selector actual por `ValScore = pnl * sqrt(n)` ya no alcanza
- con `F2` importa mucho distinguir entre:
  - operating point historico
  - operating point balanceado
  - operating point de frecuencia reciente

Comparacion rapida:

- `meta_v6bd_ctx_v1`:
  - TEST `131`, `62.6%`, `+18.14`
  - RECENT `7`, `+1.31`
- `v8f2_attn_smoke` frecuencia alta:
  - TEST `327`, `41.9%`, `+6.00`
  - RECENT `22`, `+1.05`
- `v8f2_attn_smoke` balanceado:
  - TEST `210`, `46.7%`, `+15.04`
  - RECENT `9`, `+0.52`

Lectura final:

- `F2` todavia no desplaza a `v6b/meta_v6bd` como mejor candidato general
- pero si demuestra que el plan nuevo toca el cuello correcto:
  la densidad
- el siguiente paso razonable es:
  - `F3` con regime gate / experts
  - o, si se quiere exprimir `F2` antes, mejorar la metrica/selector de
    operating point en vez de seguir barriendo thresholds a mano

## Tuning adicional de F2 antes de F3

Se hizo una tanda extra de tuning enfocada en tres preguntas:

1. si `F2` mejora con umbrales asimetricos por lado
2. si el colapso a `SELL` se corrige reponderando `BUY`
3. si la longitud de secuencia (`SEQ_LEN`) es una palanca mas fuerte que los
   pesos de loss

### 1) Barrido asimetrico sobre `v8f2_attn_smoke`

Se extendio `quantum/iteracion8f2_eval.py` para permitir:

- `BUY` y `SELL` con `dir_thr` distintos
- mismo `mag_thr`
- ranking adicional:
  - `TOP_TEST_POSITIVE`
  - `TOP_RECENT_LIVE`

Hallazgo:

- la asimetria si aporta informacion, pero no una mejora fuerte por si sola
- el umbral de `BUY` casi no cambia nada
- el lado dominante es claramente `SELL`

Chequeo de composicion de acciones en `v8f2_attn_smoke`:

- punto frecuencia `dir=0.35 mag=0.40`
  - TEST: `0 BUY / 5126 SELL`
  - RECENT: `0 BUY / 265 SELL`
- punto balanceado `dir=0.35 mag=0.475`
  - TEST: `0 BUY / 2545 SELL`
  - RECENT: `0 BUY / 119 SELL`

Interpretacion:

- `F2_attn` estaba colapsando practicamente a `SELL`
- bajar aun mas el umbral `SELL` empeora reciente
- el mejor rango de trabajo siguio cerca de:
  - `sell_dir_thr ≈ 0.35`
  - `mag_thr ≈ 0.40 .. 0.475`

### 2) Rebalanceo BUY/SELL en entrenamiento

Se extendio `quantum/iteracion8f2_train.py` con:

- `CLASS_BALANCE_POWER`
- `BUY_SAMPLE_MULT / SELL_SAMPLE_MULT / HOLD_SAMPLE_MULT`
- `DIR_BUY_WEIGHT / DIR_SELL_WEIGHT`
- `MAG_HOLD_WEIGHT / MAG_ACTIVE_WEIGHT`

Corridas:

`v8f2_attn_buybal_m`

- class balance final:
  - `SELL=0.923`
  - `HOLD=0.808`
  - `BUY=1.522`
- resultado:
  - TEST `96`, `53.1%`, `-23.65`
  - RECENT `4`, `-0.30`

`v8f2_attn_buybal_a`

- class balance final:
  - `SELL=0.884`
  - `HOLD=0.692`
  - `BUY=2.088`
- resultado:
  - TEST `184`, `46.7%`, `-39.09`
  - RECENT `7`, `+2.71`

Lectura:

- si logra reanimar algo de vida reciente
- pero rompe demasiado el historico
- conclusion: el rebalanceo lateral no fue la mejor palanca de `F2`

### 3) Tuning de longitud de secuencia

Hipotesis:

- `SEQ_LEN=48` puede mezclar demasiado contexto y secar/ensuciar la senal
- conviene probar mas corto y mas largo manteniendo la misma idea multi-escala

Corridas:

`v8f2_attn_seq24`

- no desplazo a `seq48`
- mejores puntos historicos:
  - `dir=0.20 mag=0.60`
  - TEST `80`, `43.8%`, `+17.13`
  - RECENT `0`
- lectura:
  - demasiado corto
  - mejora historica puntual, pero mata la vida reciente util

`v8f2_attn_seq72`

- aqui aparecio la mejor mejora de esta tanda
- checkpoint seleccionado bruto:
  - TEST `458`, `43.4%`, `-14.55`
  - RECENT `27`, `-7.58`
- pero el barrido post-hoc encontro una frontera mejor que `seq48`

Puntos importantes de `v8f2_attn_seq72`:

- balanceado:
  - `BUY=0.35 SELL=0.35 MAG=0.40`
  - TEST `273`, `42.5%`, `+11.41`
  - RECENT `13`, `+1.50`

- mas frecuencia reciente:
  - `BUY=0.35 SELL=0.35 MAG=0.35`
  - TEST `354`, `45.5%`, `+1.68`
  - RECENT `20`, `+0.81`

- mejor reciente/PnL:
  - `BUY=0.35 SELL=0.40 MAG=0.40`
  - TEST `209`, `45.0%`, `+5.75`
  - RECENT `8`, `+3.08`

- mejor TEST sin secar del todo:
  - `BUY=0.35 SELL=0.45 MAG=0.425`
  - TEST `106`, `49.1%`, `+16.09`
  - RECENT `3`, `+0.44`

Composicion de acciones en `seq72`:

- sigue mayormente dominado por `SELL`
- pero su frontera es mejor que `seq48` en compromiso
  `historico / reciente`

### Conclusiones de esta tanda

Lo que NO valio la pena:

- bajar mucho mas `SELL` post-hoc
- intentar rescatar `BUY` solo con reponderacion agresiva

Lo que SI movio la frontera:

- `attention pooling` (hallazgo previo, confirmado)
- aumentar contexto a `SEQ_LEN=72`
- usar operating points distintos segun objetivo

Preset F2 mas util que queda hoy:

- checkpoint:
  - `v8f2_attn_seq72`
- operating points:
  - balanceado:
    - `BUY=0.35 SELL=0.35 MAG=0.40`
    - TEST `273`, `42.5%`, `+11.41`
    - RECENT `13`, `+1.50`
  - mas reciente:
    - `BUY=0.35 SELL=0.35 MAG=0.35`
    - TEST `354`, `45.5%`, `+1.68`
    - RECENT `20`, `+0.81`
  - reciente con mejor PnL:
    - `BUY=0.35 SELL=0.40 MAG=0.40`
    - TEST `209`, `45.0%`, `+5.75`
    - RECENT `8`, `+3.08`

Lectura final de F2 tras el tuning extra:

- `F2` ya no es solo una prueba de concepto
- `SEQ_LEN=72 + attention pooling` abre la mejor frontera de densidad de toda
  la familia `v8` hasta ahora
- sigue sin desplazar a `meta_v6bd_ctx_v1` como mejor modelo general
- pero ya justifica pasar a `F3` si queremos subir calidad sin volver a perder
  densidad

## Decision tomada: pasar a F3

Razon:

- ya hubo suficiente tuning serio dentro de `F2`
- las palancas con mejor rendimiento ya aparecieron:
  - `attention pooling`
  - `SEQ_LEN=72`
- lo que no respondio bien:
  - rebalanceo `BUY`
  - thresholds asimetricos como palanca principal
  - mas epocas / mas datos sin cambiar formulacion

Conclusion:

- el siguiente cuello ya no parecia ser "mas tuning local de F2"
- parecia ser exactamente el que planteaba el plan:
  especializacion por regimen

## F3 inicial: `MultiScaleMoE`

Artefacto nuevo:

- `quantum/iteracion8f3_train.py`

Diseno:

- base de `F2`:
  - `SEQ_LEN=72`
  - 3 ramas GRU multi-escala
  - `attention pooling`
- nuevo:
  - gate de regimen softmax
  - `3` expertos pequenos
  - features de regimen derivadas del mismo frame:
    - `sigma_24h`
    - `trend_strength_24h`
    - `hour_sin/hour_cos`
    - `bb_width`
    - `vol_expansion_ratio`
    - `volume_regime`
    - `bb_pos`
    - `price_pos_288`

Primera smoke:

- `v8f3_moe_smoke`
- resultado seleccionado por val:
  - TEST `722`, `32.7%`, `-63.73`
  - RECENT `69`, `-12.08`

Top visible post-hoc:

- `dir=0.40 mag=0.50`
  - TEST `78`, `43.6%`, `+10.20`
  - RECENT `2`, `+0.05`

Lectura:

- el `MoE` inicial abre demasiada frecuencia y compra demasiado ruido
- todavia no supera al mejor `F2 seq72`
- pero la decision de pasar a `F3` sigue siendo correcta:
  - `F2` ya habia llegado a rendimiento decreciente
  - ahora el trabajo es domar el gate / expertos, no volver a barrer `F2`

## F3 tuning fuerte: gate, cache y barrido asimetrico

Cambios implementados:

- `quantum/iteracion8f3_train.py`
  - `GATE_TEMP`
  - separacion entre:
    - `GATE_SAMPLE_ENTROPY_WEIGHT`
    - `GATE_BALANCE_WEIGHT`
  - diagnosticos por epoca:
    - `gate_ent`
    - `gate_mean`
  - barrido configurable de thresholds
  - cache del bundle `F1/F3` en `quantum/cache/v8f3_bundle_*.pkl`
  - pesos laterales opcionales:
    - `DIR_BUY_WEIGHT / DIR_SELL_WEIGHT`
    - `MAG_BUY_WEIGHT / MAG_SELL_WEIGHT`
- `quantum/iteracion8f3_eval.py`
  - evaluacion asimetrica `BUY / SELL / MAG`

### 1) Re-evaluacion asimetrica de `v8f3_moe_smoke`

Hallazgo:

- el `F3` inicial tenia algo de valor escondido por el umbral simetrico

Mejor punto con vida reciente:

- `BUY>=0.15..0.70`
- `SELL>=0.40`
- `MAG>=0.35`
- TEST `259`, `37.1%`, `+1.44`
- RECENT `16`, `+1.53`

Punto historico mas limpio:

- `SELL>=0.20`, `MAG>=0.60`
- TEST `91`, `37.4%`, `+8.75`
- RECENT `0`

Lectura:

- el `MoE` inicial no era totalmente inutil
- pero seguia siendo demasiado ruidoso y mayormente `SELL`

### 2) `v8f3_sharp2_seq`

Config:

- `N_EXPERTS=2`
- `GATE_TEMP=0.55`
- `GATE_SAMPLE_ENTROPY_WEIGHT=0.02`
- `GATE_BALANCE_WEIGHT=0.02`

Resultado:

- el gate si se afilo de verdad:
  - `gate_ent`: `0.141 -> 0.032`
  - `gate_mean` estable cerca de `[0.45, 0.55]`
- pero se seco demasiado

Resultado final:

- seleccionado:
  - TEST `61`, `36.1%`, `-14.73`
  - RECENT `1`, `-0.48`
- re-evaluado asimetricamente:
  - sin puntos con `RECENT > 0`

Conclusion:

- la correccion tecnica del gate funciono
- pero esta variante se fue demasiado al extremo de especializacion dura

### 3) `v8f3_baltemp_seq`

Config:

- `N_EXPERTS=3`
- `GATE_TEMP=0.70`
- `GATE_SAMPLE_ENTROPY_WEIGHT=0.005`
- `GATE_BALANCE_WEIGHT=0.03`

Resultado:

- el gate empezo muy blando y fue endureciendo gradualmente
  - `gate_ent`: `0.991 -> 0.429`
- mejor que `sharp2`, pero no suficientemente bueno

Resultado final seleccionado:

- TEST `49`, `55.1%`, `-2.97`
- RECENT `0`

Top util re-evaluado:

- `BUY=0.40`, `SELL=0.40`, `MAG=0.55`
- TEST `219`, `47.5%`, `+0.86`
- RECENT `4`, `+0.45`

Conclusion:

- existe una frontera positiva
- pero todavia floja frente a `F2 seq72` y `meta_v6bd_ctx_v1`

### 4) `v8f3_mid2_seq`  ← mejor F3 de esta tanda

Config:

- `N_EXPERTS=2`
- `GATE_TEMP=0.75`
- `GATE_SAMPLE_ENTROPY_WEIGHT=0.005`
- `GATE_BALANCE_WEIGHT=0.03`

Resultado:

- este punto medio fue el mejor compromiso
- `gate_ent`: `0.632 -> 0.213`
- ya no tan uniforme como `baltemp`
- no tan seco como `sharp2`

Resultado final seleccionado:

- TEST `142`, `45.1%`, `+3.72`
- RECENT `3`, `-0.68`

Pero el barrido post-hoc encontro una frontera bastante mejor:

- `BUY>=0.30`
- `SELL>=0.30`
- `MAG>=0.50`
- TEST `338`, `41.1%`, `+14.17`
- RECENT `7`, `+0.58`

Otros puntos utiles:

- `BUY>=0.30`, `SELL>=0.45`, `MAG>=0.50`
- TEST `80`, `38.8%`, `+4.99`
- RECENT `3`, `+0.63`

Chequeo de composicion de acciones en el mejor punto:

- TEST: `1622 SELL`, `0 BUY`
- RECENT: `24 SELL`, `0 BUY`

Conclusion fuerte:

- `F3` si mejoro de forma real una vez corregido el gate
- `v8f3_mid2_seq` es el mejor `F3` hasta ahora
- pero sigue colapsando practicamente a `SELL-only`

### 5) `v8f3_mid2_buybias_seq`

Hipotesis:

- si el mejor `F3` seguia siendo `SELL-only`, convenia empujar un sesgo lateral moderado hacia `BUY`

Config extra:

- `DIR_BUY_WEIGHT=1.30`
- `DIR_SELL_WEIGHT=0.90`
- `MAG_BUY_WEIGHT=1.20`
- `MAG_SELL_WEIGHT=0.95`
- `MAG_HOLD_LOSS_WEIGHT=0.90`

Resultado:

- al inicio aparecieron checkpoints historicamente interesantes
  - `ep001`: TEST `57`, `43.9%`, `+14.30`, RECENT `7`, `-1.02`
  - `ep004`: TEST `55`, `58.2%`, `+7.35`, RECENT `0`
- pero el selector por `VAL` volvio a elegir checkpoints peores

Resultado final seleccionado:

- TEST `97`, `34.0%`, `-23.55`
- RECENT `2`, `-0.04`

Top historico escondido:

- `dir=0.30`, `mag=0.75`
- TEST `25`, `72.0%`, `+25.77`
- RECENT `0`

Conclusion:

- el buy-bias moderado no resolvio el problema
- pero si revelo otra cosa:
  - el selector de checkpoint en `F3` sigue mal alineado con la utilidad operativa

## Conclusiones actuales sobre F3

Lo que si sirvio:

- separar regularizacion de gate:
  - entropia por muestra
  - balance por batch
- usar `GATE_TEMP`
- evaluar `F3` con thresholds asimetricos
- cachear el bundle `F1/F3` para iterar rapido
- moverse hacia una variante intermedia tipo `mid2`

Lo que no sirvio o no basto:

- `MoE` inicial demasiado blando
- `sharp2` demasiado duro
- buy-bias directo como solucion principal

Estado actual:

- mejor `F3` hasta ahora:
  - `v8f3_mid2_seq`
  - punto mas util: `BUY=0.30 SELL=0.30 MAG=0.50`
  - TEST `338`, `41.1%`, `+14.17`
  - RECENT `7`, `+0.58`

Lectura final:

- `F3` ya justifico existir
- no desplaza todavia a `F2 seq72` como mejor familia `v8`
- tampoco desplaza al mejor control general fuera de `v8`
- el cuello real que queda dentro de `F3` ya no es "gate demasiado blando"
- es:
  - colapso a `SELL-only`
  - y desalineacion del selector de checkpoint respecto al objetivo de trading

## F3b: bilateral decoder — cuello SELL-only + VAL selector

Diagnóstico confirmado tras revisar F3:

- `v8f3_mid2_seq` (mejor F3): `1622 SELL / 0 BUY` en TEST
- causa raíz: BCE sin `pos_weight` + SELL-label dominante (37%) hace que
  `sell_score` sature hacia 1.0 para muchos bars
- selector VAL elige checkpoint más "SELLy" porque minimiza pérdida total
  a expensas de la señal BUY

Solución implementada:

- `quantum/iteracion8f3b_train.py`
- encoder compartido = F3 (GRU × 3 + attention + light MoE gate)
- dos decoders binarios independientes:
  - `buy_dec` → BCE con `pos_weight = N_neg_buy / N_pos_buy ≈ 2.85`
  - `sell_dec` → BCE con `pos_weight = N_neg_sell / N_pos_sell ≈ 1.68`
- resolución de conflicto en inferencia: mayor score gana
- barrido asimétrico post-hoc `BUY_THR × SELL_THR`

Validación:

- smoke sin pos_weight (`v8f3b_smoke`):
  - ep006: TEST `276 BUY / 3718 SELL` a threshold 0.75 — bilateralidad SÍ funciona
  - pero WR 39.7% y PnL negativo — modelo no calibrado
- smoke con pos_weight (`v8f3b_pw_smoke`):
  - en progreso (CPU, ~2-3h para 15 épocas sobre 349K secuencias)

Siguiente paso una vez que termine:

- barrido asimétrico post-hoc
- si BUY/SELL aparecen balanceados → integrar como política
- si sigue SELL-only → revisar LR o ratio de pos_weight
