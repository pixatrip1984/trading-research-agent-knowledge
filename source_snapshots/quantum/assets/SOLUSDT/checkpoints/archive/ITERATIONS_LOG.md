# Log de Iteraciones — IL+RL SOLUSDT 5min

Sesión autónoma. Capital base: $400. Notional: $120/trade. Fee taker: 0.055%/lado.
Experto (techo teórico): ~$3,067 PnL en test (~6 meses).

---

## v3a — Baseline IL+REINFORCE (2026-04-20)

**Archivo:** `iteracion3a_train.py`
**Features:** 13 (ret_1/6/12/24/48/288, vol_12/48, rsi_14, bb_pos, vol_z50, delta_ratio, price_pos_288)
**Modelo:** MLP 13→64→32→3, LayerNorm, Dropout 0.25
**IL:** CrossEntropy + class weights, Adam 1e-3, early stop paciencia 10

**Resultados IL test:**
- Accuracy: 52.52% | F1-macro: 0.4319
- Mejor PnL (thr=0.45): **$+55.29** (1.8% del experto)

**RL (REINFORCE):**
- Colapso a HOLD — reward hacking clásico (fees > gains esperados)
- Post-RL accuracy: 46% (F1-macro: 0.23, recall HOLD ~100%)
- Mejor PnL: $+62 (9 trades total)

**Problemas identificados:**
1. Reward dominado por fees → política aprende HOLD como óptimo
2. Rewards escalados ~1/POSITION_SIZE (muy pequeños → gradiente casi cero)
3. REINFORCE puro: alta varianza sin baseline
4. 13 features insuficientes (underfitting en IL)
5. `body_ratio` omitido por bug

---

## v3b — A2C + 16 features + reward escalado (2026-04-20)

**Archivo:** `iteracion3b_train.py`
**Cambios:**
- 16 features (+body_ratio, delta_z50, delta_persist, macd_hist_norm)
- Actor-Critic: backbone 16→128→64, policy head →3, value head →1
- IL: 150 épocas, paciencia 15, CosineAnnealing LR
- RL (A2C): reward = position × ret_t × SCALE + activity_bonus (SIN fees en training)
  - REWARD_SCALE = 500, ACTIVITY_BONUS = 0.02 (rompe equilibrio HOLD)
  - Advantage = G_t − V(s_t), entropy_beta = 0.05
  - 20 épocas RL, episode_len = 288 (24h)

**Resultados:** *(pendiente)*

---

## v3c — PPO + temporal features + expert tuning (2026-04-20)

**Archivo:** `iteracion3c_train.py`
**Cambios planeados:**
- Añadir features temporales: hora del día (sin/cos), día de semana (sin/cos)
- PPO con clip ratio ε=0.2 (más estable que A2C)
- Probar expert con N=12, X=0.006 (más señales, movimientos menores)
- Model: 20→256→128→64

**Resultados:** *(pendiente)*

---

## v3d — Hyperparameter sweep (2026-04-20)

**Archivo:** `iteracion3d_train.py`
**Cambios planeados:**
- Barrido: expert (N, X) = {(12,0.006), (24,0.009), (36,0.012)}
- Barrido: CONF_THRESHOLD fino {0.40..0.70 step 0.05}
- Usar mejor configuración de v3b/v3c como base

**Resultados:** *(pendiente)*

---

## v3e — Modelo final optimizado (2026-04-20)

**Archivo:** `iteracion3e_train.py`
**Cambios planeados:** *(depende de v3b-v3d)*

---

## v4d — IL Bayesiano + Expert Augmentation (2026-04-25)

**Archivo:** `assets/SOLUSDT/scripts/train/iteracion4d_bayes_il_train.py`
**Módulo:** `shared/utils/expert_augmenter.py`
**Baseline:** v3p+v3m ensemble (WR=77.1%, PnL=+$14.96, n=35, thr=0.740)

**Motivación:**
El experto entra exactamente en máximos/mínimos → pocas muestras únicas → el modelo
no puede hacer imitación robusta. Dos cambios simultáneos:

**Cambio 1 — Expert Augmentation:**
- Genera K=5 versiones del dataset del experto con entradas vecinas rentables.
- Para cada señal BUY/SELL en t, busca barras en [t-4, t+4] (±20min)
  donde el mismo trade produce PnL ≥ $0.20 (best_pnl sobre N_FORWARD horizon).
- Dataset de training = concatenación de las K versiones → ~2-5x más señales activas.
- Radio=4 barras, min_pnl_usd=0.20, n_versions=5.

**Cambio 2 — BayesianFeatureGate:**
- Capa multiplicativa sigma(alpha_i) aprendible antes del backbone.
- Inicializada en 0.5 (prior uniforme → P₀(H_i|E_i) = 0.5 para cada feature).
- Durante IL los pesos convergen hacia P(H_i|E_i) posterior bayesiano.
- Al finalizar, el vector de pesos revela la relevancia real de cada feature.

**Arquitectura:**
- BayesianFeatureGate(17) → MLP 256→128 → policy_head(3)
- Sin RL (lección v4c: RL degrada IL en esta familia)
- Label smoothing ε=0.1, CosineAnnealing, 70 épocas

**Hipótesis:**
Más variedad de contextos de entrada → mejor generalización del IL →
modelo capaz de generar más señales (mayor frecuencia) manteniendo WR alto.

**Resultados:** *(pendiente — ejecutar script)*

---
