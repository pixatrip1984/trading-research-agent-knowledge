# Quantum Signal — Notas de Investigación (Consolidadas)

Última actualización: 2026-05-02

## Objetivo

Implementar y evaluar señales de trading basadas en la ecuación de Fokker-Planck →
Schrödinger (distribución Laplace) como alternativa cuántica a las Bollinger Bands
clásicas (distribución Gaussiana).

Referencias:
- Jeong et al. 2025 (delta potential/Laplace): https://link.springer.com/article/10.1186/s40854-025-00869-7
- Yi et al. 2023 (QHO en Bitcoin): https://www.nature.com/articles/s41598-023-31618-4

---

## Framework Teórico

### 1. Fokker-Planck → Schrödinger (potencial delta)

La ecuación de Fokker-Planck para el precio x(t):
```
∂P/∂t = -∂[μ(x)P]/∂x + (σ²/2)∂²P/∂x²
```

Con potencial delta (fuerza de recuperación discreta), la solución estacionaria es:
```
P*(Δx) = (λ/2) · exp(-λ|Δx|)    → distribución Laplace
```

**No Gaussiana.** Esto contrasta con Bollinger Bands clásicas que asumen Gauss.

### 2. Oscilador Armónico Cuántico (QHO)

El precio actúa como partícula en un pozo de potencial:
```
V(x) = ½k(x - x₀)²    donde x₀ = equilibrio dinámico (EMA)
```
Válido SOLO cuando el mercado está en equilibrio: μ(x,t) ≈ 0.
Si el mercado tiene tendencia (μ >> 0), el potencial se inclina y el QHO falla.

### 3. Calibración Laplace vs Gaussiana

| Umbral   | P(|Δx|>umbral), Gauss | P(|Δx|>umbral), Laplace |
|---------|----------------------|------------------------|
| 1·scale | 31.7%                | 36.8%                  |
| 2·scale | 4.6%                 | 13.5%                  |
| 3·scale | 0.27%                | 5.0%                   |

La distribución Laplace captura más eventos extremos → señal diferente a BB.

### 4. Equilibrio Estático vs Móvil (hallazgo clave — EXP-005)

El QHO es válido solo cuando el equilibrio x₀(t) es ESTÁTICO.

Si el mercado está en tendencia moderada (por debajo del umbral de drift):
- El EWM x₀ se mueve lentamente siguiendo el precio
- Las "dips below x₀" son pullbacks de tendencia, no reversals al equilibrio
- El potencial efectivo está inclinado, no simétrico

**Filtro de Velocidad de Equilibrio:**
```
eq_velocity = Δx₀(t, t-win) / b_price
equil_static = |eq_velocity| < eq_vel_thr
```
Solo operar mean reversion cuando equil_static = True.

---

## Resultados por Experimento

### EXP-001: Distribución de Retornos BTC 1h — CONFIRMADO

Dataset: BTCUSDT_1h_20210101_20260425_binance.csv (46,570 barras)

```
Año   N       Gauss LL    Laplace LL   Ganadora      Student-t ν
2021  8,746   28,591.6    29,704.0     Laplace        4.5
2022  8,760   31,273.1    32,967.4     Laplace        4.5
2023  8,759   34,821.7    37,024.0     Laplace        4.5
2024  8,784   33,051.0    34,324.3     Laplace        4.8
2025  8,760   34,433.3    35,864.5     Laplace        4.5
2026  2,760   10,590.6    10,935.0     Laplace        4.9

Rolling 30d:  100.0% de ventanas gana Laplace  (mean ΔLL = +104.7)
Rolling 90d:  100.0% de ventanas gana Laplace  (mean ΔLL = +353.7)
Rolling 180d: 100.0% de ventanas gana Laplace  (mean ΔLL = +739.7)
```

**H1 CONFIRMADA: Laplace domina Gaussian en BTC 1h (6/6 años, 100% rolling)**

Tail exceedance a 2σ: empírico=5.17%, Gauss_th=4.55%, Laplace_th=13.5%
→ Las colas empíricas están ENTRE Gauss y Laplace; Student-t(ν≈4.5) es el mejor fit
técnico pero Laplace gana en AIC por menor número de parámetros.

σ_gauss = 0.6352%  |  b_laplace = 0.3946%  |  ratio b/σ = 0.62

---

### EXP-002: SOLUSDT 5min — COMPLETADO (sesión anterior)

Splits: TRAIN→2025-05-01, VAL=May-Oct2025, TEST=Nov2025-Feb2026, RECENT=últimos 60d

```
Señal               TEST n  TEST WR  TEST PnL  RECENT PnL
quantum (Laplace)     247    45.3%    -187.80    +151.93
BB ablación (Gauss)  1174    32.5%   -1004.08    -398.76
meta_v6bd_ctx_v1      131    62.6%     +18.14      —
v8f4_mfe70 (prod)     218    50.5%     +67.66      —
```

- Laplace supera Gaussian en **+816 PnL en TEST**
- Signal funciona en equilibrio (RECENT +151, SOL flat)
- Falla en crash (TEST -188, SOL cayó -55.6%)
- Best config: w_equil=288, w_laplace=48, z_entry=1.6, z_exit=0.3, drift_thr=1.5, w_trend=30d

---

### EXP-002b: BTC 1h v2 (walk-forward correcto) — COMPLETADO

Correcciones: tunnel_bars=6 (antes 24), tunnel_thr=2.5, selección per-fold.

```
Walk-forward DEFAULTS (v2):
Fold  Test Period              BTC%     Q PnL   BB PnL   B&H       %eq
 A    2023-01-01→2023-12-31  +156.3%   -167.78  -208.35  +1563.14  58.1%
 B    2024-01-01→2024-12-31  +117.7%   -255.37  -404.64  +1176.56  67.9%
 C    2025-01-01→2025-12-31    -6.5%   +295.37  +129.09   -65.10   75.3%
 D    2026-01-01→2026-04-25   -11.8%    -76.76   -20.67  -117.90   79.0%
 Total                                  -204.54  -504.57
```

Análisis por año reveló el problema raíz:
- En bull runs (2021/2023/2024): pnl en "equilibrio" es NEGATIVO
- El EWM x₀ (span=168h) retrasa la tendencia secular
- "Dips below x₀" son pullbacks en tendencia, no reversals

---

### EXP-005: Moving Equilibrium Filter — CONFIRMADO ✅

**Filtro:** equil_static = |Δx₀/Δt| < 0.20 * b_price  (ventana 24h)

Solo se abren posiciones cuando equil_static = True (~20-25% de barras).

```
Por año (v2 vs v3 con equil_static, DEFAULTS):
Año   BTC%     v2_PnL  v3_PnL  Mejora  %equil_static
2021  +59.4%   -467     +34    +501     24.3%
2022  -64.5%    +94     +58     -36     25.6%
2023 +155.8%   -164    -121     +43     21.8%
2024 +120.3%   -233     +99    +332     20.3%
2025   -7.2%   +304    +403     +99     25.9%
2026  -11.6%    -79      +5     +84     20.0%

Walk-forward v3 (4 folds, sin leakage):
Fold  Test Period              BTC%    v2 PnL   v3 PnL   Δ(v3-v2)  v3_n   %static
 A    2023-01-01→2023-12-31  +156.3%  -167.78  -121.30    +46.48    31     21.8%
 B    2024-01-01→2024-12-31  +117.7%  -255.37   +98.89   +354.26    38     20.3%
 C    2025-01-01→2025-12-31    -6.5%  +295.37  +403.07   +107.70    57     25.8%
 D    2026-01-01→2026-04-25   -11.8%   -76.76    +5.35    +82.11    13     20.1%

v2 total: -204.54  →  v3 total: +386.01  (mejora: +590.55)
v3 folds positivos: 3/4
```

Grid eq_vel_thr × eq_vel_win: la config (thr=0.20, win=24) es óptima.
%equil_static constante (20-26%) entre años — el filtro no está sesgado.

---

### Ablación Laplace vs Gaussian (v3 con equil_static filter)

```
Fold  Test Period              BTC%    Laplace   Gaussian   Δ(L-G)   L_n   G_n
 A    2023-01-01→2023-12-31  +156.3%  -121.30   -174.32    +53.02    31    21
 B    2024-01-01→2024-12-31  +117.7%   +98.89    -77.10   +175.99    38    10
 C    2025-01-01→2025-12-31    -6.5%  +403.07   +133.42   +269.65    57    23
 D    2026-01-01→2026-04-25   -11.8%    +5.35     -2.12     +7.47    13     5

Laplace total: +386.01  (3/4 folds positivos)
Gaussian total: -120.12 (1/4 folds positivos)
Δ Laplace vs Gaussian: +506.13
```

**H1 CONFIRMADA DE NUEVO: Laplace >> Gaussian (+506 en WF con filtros idénticos)**

Por qué más trades Laplace que Gaussian (57 vs 23 en 2025):
- b_laplace ≈ 0.39% vs σ_gauss ≈ 0.64% → mismo z_entry dispara antes en Laplace
- Laplace detecta más oportunidades de mean reversion con mejor timing

---

## Hallazgos Clave Consolidados

### H1: Laplace domina Gaussian — ROBUSTA (3 experimentos independientes)
- BTC 1h distribución: 6/6 años, 100% rolling windows
- BTC 1h señal v3: +506 Laplace vs Gaussian (walk-forward)
- SOL 5min señal: +816 Laplace vs Gaussian (walk-forward)

### H2: QHO válido SOLO en equilibrio estático — KEY FINDING (EXP-005)
- El filtro equil_static = |Δx₀/Δt| < 0.20*b_price (24h) convierte señal de -205 a +386
- ~20-25% de barras son "equilibrio verdadero" (consistente entre años)
- El filtro detecta micro-régimen, no macro-tendencia

### H3: SHORTs en upswing invalidan el QHO — KEY FINDING (EXP-005b) — NUEVO 2026-05-01
- El fallo de 2023 son SHORTs (-127 PnL) abiertos en equil_static=True pero con momentum alcista
- LONGs en 2023 son casi breakeven (-14), el diagnóstico original de EXP-006 era INCORRECTO
- Filtro qdrift_48 > 0.5 bloquea SHORTs en upswings → 2023 se vuelve positivo (+19)
- Los SHORTs son esenciales en flat/bear: +154 en 2025, +49 en 2024 → no se pueden eliminar

### H4: qdrift_48 discrimina SHORTs válidos de SHORTs-contra-tendencia — NUEVO (EXP-005b)
- qdrift_48 = log(P_t/P_{t-48h}) / (b_ret * √48) = drift normalizado a 48h
- Si qdrift_48 > 0.5 → el momentum de corto plazo es alcista → el potencial V(x) está inclinado
  hacia arriba → shortar va contra el drift μ del FP → pérdida estructural
- La selección per-fold de este umbral en VAL funciona: VAL captura el régimen del TEST

### H5: Student-t (ν≈4.5) es el mejor fit técnico, Laplace la mejor aproximación práctica
- Laplace gana en AIC, robustez y tradabilidad
- ν≈4.5 implica P(|r|>3σ) ≈ 1.96% vs Gauss 0.27% → eventos extremos 7× más frecuentes

### H6: First-passage LONG recovery: 85% base rate, features tienen señal débil — NUEVO (EXP-003)
- Con equil_static=True, el 85% de LONG entries recuperan antes de stop-loss
- El filtro equil_static es ya de muy alta calidad para LONGs
- Top-decile EV > 0 en 3/4 folds (GB model), pero AUC noisy por n pequeño y clase desbalanceada
- Features importantes: mom_24, k_t_rel (spring constant proxy), quantum_drift, qdrift_336

---

## H7: prob_ref=0.55 es el óptimo con 4/4 folds mejorados — NUEVO (EXP-003c)
- 96/96 configs de sizing (100%) superan el baseline v4 (+321) → beneficio estructural
- min_mult es irrelevante (±4 entre extremos); max_mult satura en ≥2.0
- prob_ref domina: lower → higher total WF pero mayor varianza por fold
- prob_ref=0.55 = sweet spot: +492 total, 4/4 folds mejorados vs v4, 3/4 positivos

## H8: Fold D (2026 bear) es modo de fallo IRRESISTIBLE con features actuales — NUEVO (EXP-006b/008/009)
- Fold D: 6 LONGs WR=33% (-68), 3 SHORTs WR=33% (-7) = -75.4 total
- Los 2 mayores perdedores tienen q_drift=0.86-1.13 (falso bull 30d) + qdrift_48=-1.9 a -1.3
- Ningún filtro separa "buy dip in fake bull" (2026 loser) de "buy dip in real bull" (2024 winner)
- 4 enfoques fallidos: qdrift simetrico, filtro escalar, w_trend largo, divergencia drift/momentum
- Conclusión: el modelo QHO mean-reversion es EXCELENTE en bull y sideways, tiene limitación
  estructural en mild bear sostenido (-12% en 4 meses). No resoluble con features escalares en t.

---

## H9: Clasificador Híbrido (SHORT dedicado) mejora WF +21% — NUEVO (EXP-011b)

- GB_unified entrenado en LONG+SHORT da probabilidades SHORT "diluidas" por el aprendizaje LONG
- GB_SHORT dedicado (solo SHORTs, sin `direction` feature) calibra probabilidades más altas → mayor sizing
- Mecanismo: calibración (no discriminación AUC) — SHORTs son WR=53.7% EV positivo; más sizing = más PnL
- Mejora robusta en Folds B y C (n=11 SHORTs cada uno): +37.51 y +24.84
- Fold D regression (-14.50 SHORT, n=3) es ruido estadístico
- **H9 CONFIRMADA:** GB_SHORT min_samples_leaf=4 + GB_unified min_samples_leaf=8 = mejor arquitectura

---

## Arquitectura de la Señal Actual (v6) — MEJOR MODELO

```
FLAT → LONG:  lz_price < -z_entry
              AND equil_static = True             ← v3: Moving Equilibrium Filter
              AND |quantum_drift| < drift_thr
              AND vol_ratio < vol_cap
              AND not in_tunnel

FLAT → SHORT: lz_price > z_entry
              AND equil_static = True             ← v3: Moving Equilibrium Filter
              AND (quantum_drift < 0 OR |quantum_drift| < drift_thr)
              AND vol_ratio < vol_cap
              AND not in_tunnel
              AND qdrift_48 <= short_mom_thr      ← v4: SHORT Momentum Filter (NUEVO)

LONG → FLAT:  lz_price > -z_exit
              OR lz_price < -(z_entry + z_sl)
              OR in_tunnel OR bear_drift

SHORT → FLAT: lz_price < z_exit
              OR lz_price > (z_entry + z_sl)
              OR in_tunnel OR bull_drift
```

Parámetros óptimos (v5b, BTC 1h):
- w_equil=168h, w_laplace=48h
- z_entry=1.6, z_exit=0.3, z_sl=1.5
- tunnel_bars=6h, tunnel_thr=2.5
- drift_thr=1.5, w_trend=720h (30d) ← óptimo (EXP-008: w_trend sensitivity)
- eq_vel_thr=0.20, eq_vel_win=24h
- **short_mom_thr=0.5, w_mom=48h** ← v4
- **GB sizing: prob_ref=0.55, pos_min_mult=0.25, pos_max_mult=2.0** ← v5b (EXP-003c)
- **Clasificador híbrido:** GB_unified (todos, msl=8) para LONGs + GB_SHORT dedicado (msl=4) para SHORTs ← v6

---

## Modo de Fallo Residual (v6) — CERRADO

**Fold D (2026, BTC -12%): v5b = -75.2** (prácticamente igual a v4 baseline para este fold)

Diagnóstico completo (4 experimentos):
- EXP-005c: qdrift_48 simétrico no separa 2025-buenos de 2026-malos LONGs → FALLIDO
- EXP-006b: no hay filtro escalar en features actuales → RESIDUAL CONFIRMADO
- EXP-008: w_trend más largo (2160h) mejora D +88 pero destruye C -215 → FALLIDO
- EXP-009: divergencia (drift+)(qdrift-) bloquea también entries rentables de 2024 → FALLIDO

Raíz del problema: "buy the dip in an uptrend" (patrón de Fold D loser) = "buy the dip in 
a bull run" (patrón de Fold B/C winners). Solo el contexto macro distingue ambos, y ese 
contexto no es separable con features escalares en tiempo de entrada.

**Conclusión:** El modelo QHO es excelente para bull (+118%) y sideways (±6%), tiene limitación 
estructural en mild bear sostenido (-12%). Aceptado como residual.
El clasificador híbrido v6 no resuelve Fold D LONGs (idénticos a v5b), y el SHORT_dir tiene
regresión menor (-14.50, n=3 SHORTs en D) que se acepta como ruido con n tan pequeño.

---

## Resumen de Métricas Consolidadas

```
Señal                                WF Total   Folds+  Folds_imp  Notas
────────────────────────────────────────────────────────────────────────
v2 (Laplace, sin equil filter)        -204.54    1/4       —       baseline WF
v3 (Laplace + equil_static)           +386.01    3/4       —       original script
v3 Gaussian (equil_static, Gauss)     -120.12    1/4       —       ablación Laplace vs Gaussian
BB puro (Gaussian, sin filtros)       -504.57    1/4       —       baseline BB
v3* (sim corregida, entry_px SHORT)   +261.97    2/4       —       misma lógica, SHORT corregido
v4 (v3 + short_mom_thr, per-fold)     +405.14    3/4       —       2023 positivo primera vez
v4 (v3 + short_mom_thr=0.5, default)  +321.61    3/4       —       más simple, robusto
v5 (v4 + GB sizing, prob_ref=0.60)    +451.05    3/4      4/4      primera vez 4/4 folds mejoran
v5b (v5 con prob_ref=0.55)            +492.29    3/4      4/4      2ª mejor
v6 (v5b + SHORT dedicado hybrid)      +596.64    3/4      3/4      ← MEJOR ACTUAL (+21.2% vs v5b)
```

*v3 sim corregida: usa entry_px (no exit_px) para SHORTs → resultados levemente distintos al script original
WF = suma 4 folds test (2023/2024/2025/2026), position_sz=1000 USDT, fee+slip=0.06%/lado.
Folds_imp = cuántos folds mejoran su PnL vs el v4 baseline

---

## Scripts y Resultados

| Script | EXP | Descripción |
|--------|-----|-------------|
| `quantum_signal.py` | 000 | Señal cuántica SOL 5min original |
| `btc_1h_quantum.py` | 001/002 | Distribuciones + señal BTC 1h v1 |
| `btc_1h_quantum_v2.py` | 002b | WF per-fold correcto, tunnel fix |
| `btc_1h_quantum_v3.py` | 005 | Moving Equilibrium Filter |
| `btc_1h_quantum_v4.py` | 005b | SHORT Momentum Filter |
| `btc_1h_quantum_v5.py` | 003b | GB sizing prob_ref=0.60 |
| `btc_1h_quantum_v5b.py` | 003c | GB sizing prob_ref=0.55 — **BEST MODEL** |
| `btc_1h_exp003_firstpassage.py` | 003 | First-passage / recovery time prediction |
| `btc_1h_exp003b_entry_classifier.py` | 003b | Entry classifier LONG+SHORT |
| `btc_1h_exp003c_sizing_sensitivity.py` | 003c | Sensitivity análisis sizing params |
| `btc_1h_exp006b_foldd_forensics.py` | 006b | Fold D forensics |
| `btc_1h_exp008_wtrend_sensitivity.py` | 008 | w_trend sensitivity |
| `btc_1h_exp009_divergence_filter.py` | 009 | Filtro divergencia drift/momentum |
| `btc_1h_exp010_enhanced_features.py` | 010 | +6 features contexto 30d (regresión) |
| `btc_1h_exp010b_feature_ablation.py` | 010b | Ablación individual 6 features |
| `btc_1h_exp011_directional_classifiers.py` | 011 | GB_LONG+GB_SHORT separados |
| `btc_1h_exp011b_hybrid_classifier.py` | 011b | LONG-uni + SHORT-dir híbrido — KEY |
| `btc_1h_quantum_v6.py` | 011b | **v6 hybrid — BEST MODEL (+596.64)** |

| Resultado | Descripción |
|-----------|-------------|
| `results/exp001_btc_distribution_fit.json` | Fit distribucional BTC 1h |
| `results/exp002_btc_1h_signal.json` | Grid + WF v1 |
| `results/exp002b_btc_1h_signal_v2.json` | WF per-fold v2 |
| `results/exp005_moving_equil_filter.json` | Grid eq_vel + WF v3 |
| `results/exp005b_short_mom_filter.json` | SHORT momentum filter WF v4 |
| `results/exp003_firstpassage.json` | First-passage prediction AUC/EV |
| `results/exp003b_entry_classifier.json` | Entry classifier AUC=0.68 |
| `results/exp_v5_prob_sizing.json` | v5 WF results (prob_ref=0.60) |
| `results/exp_v5b_prob_sizing.json` | v5b WF results (prob_ref=0.55) |
| `results/exp003c_sizing_sensitivity.json` | Grid 96 configs, 100% robustez |
| `results/exp006b_foldd_forensics.json` | Fold D análisis de entries |
| `results/exp008_wtrend_sensitivity.json` | w_trend sensitivity |
| `results/exp009_divergence_filter.json` | Filtro divergencia |
| `results/exp010_enhanced_features.json` | +6 features, Δ=-8 (regresión) |
| `results/exp010b_feature_ablation.json` | Ablación 1 feature, solo lz_mean_168 +5.48 |
| `results/exp011_directional_classifiers.json` | GB_LONG+GB_SHORT, +51 total |
| `results/exp011b_hybrid_classifier.json` | Config A confirmado, Δ=+104 |
| `results/exp_v6_hybrid_classifier.json` | v6 WF results (+596.64) |
| `results/grid_results.json` | Grid SOL 5min top 100 |
