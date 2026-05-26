# PENDING GPU — Experimentos bloqueados hasta evidencia CPU

> Solo agregar aquí si: hay comando reproducible, presupuesto estimado y evidencia CPU que lo justifica.

---

## G-003: MoE cuántico v4 — CANDIDATO ACTUALIZADO

**Estado:** CPU evidencia disponible — v4 WF +405 en 4 folds, 3/4 positivos (2023 por primera vez positivo).

**Actualización 2026-05-01:** Base cambiada de v3 a v4. La señal v4 agrega SHORT momentum filter
(short_mom_thr=0.5) que es el segundo hallazgo clave después del equil_static filter.

**Descripción:** Mixture of Experts con los expertos del framework cuántico v4:
- Experto 1: delta mean-reversion LONG (equil_static=True, drift≈0, lz < -z_entry)
- Experto 2: delta mean-reversion SHORT (equil_static=True, qdrift_48 ≤ 0.5, lz > z_entry)
- Experto 3: tilted trend (drift > thr, solo directional)
- Experto 4: high-temperature (vol elevado, no trade)

**Requisito adicional antes de GPU:**
- EXP-003b (SHORT first-passage) para mejorar discriminación de SHORTs
- EXP-007 (SOL 5min v4) para validar cross-asset

**Comando propuesto (pendiente de script):**
```bash
python3 quantum_moe_train.py --arch MoE_Quantum_v4 \
    --data BTCUSDT_1h --folds ABCD \
    --eq_vel_thr 0.20 --eq_vel_win 24 \
    --short_mom_thr 0.5 --w_mom 48 \
    --n_experts 4 --gpu colab_T4
```

**Presupuesto estimado:** ~2-4h Colab T4 para 5 seeds.

---

## G-001: CNN-TCN + features cuánticas — BLOQUEADO

**Bloqueante:** EXP-003 first-passage AUC ≥ 0.55 requerido.

**Descripción:** CNN + TCN con features cuánticas como input adicional (lz_price, eq_velocity,
quantum_drift, V_qho) para predecir régimen o first-passage en lugar de señal directa.

---

## G-002: Quantum Kernel (Qiskit) vs RBF-SVM — BLOQUEADO

**Bloqueante:** EXP-003 evidencia predictiva requerida.

**Descripción:** Quantum kernel en 4-8 features operator-derived (k_t_rel, T_t_rel, eq_velocity,
quantum_drift, lz_price). Target: régimen físico o P_recovery_before_stop.
Dataset pequeño: ≤2000 muestras balanceadas.

---

## Criterio de entrada

Para que un experimento pase de BLOQUEADO a CANDIDATO necesita:
- CPU edge demostrado en ≥3/4 folds walk-forward, O
- AUC ≥ 0.55 en TEST de first-passage / regime classification
- Comando reproducible + presupuesto estimado
