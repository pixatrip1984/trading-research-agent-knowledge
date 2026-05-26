---
type: agent-report
date: 2026-05-19
owner: Ramirez
status: closed
decision: cpu_probe_selected
evidence: local_code_and_data_verified
next_action: run_capped_v10_multisymbol_cpu_probe
---

# Ramirez Research Probe Selection

## Need

Montoya asked Ramirez to pick one high-leverage local research/technology opportunity and reduce it to a CPU-first probe plan or rejection. The downstream customer is Gutierrez, but this is research-only: no live trading, no deployment decision, no capital change.

## Result

Selected opportunity: the `quantum/assets/multi` v9/v10 multi-symbol BTC+ETH+SOL path.

Executable claim:

If the v10 multi-symbol model is rerun under capped CPU conditions with horizon-aligned `SIM_MODE=hold`, side-balance gates, and a small seed check, then we can decide whether BTC/ETH context is a robust SOL signal source or just threshold/seed overfit, because the repo already has local data, temporal splits, cached feature support, and TEST/RECENT reporting.

Rejected immediate alternative:

`/home/dell/space/PRUEBAS` SHSE is not the best immediate probe. The README and code confirm the Python path still uses fixed SHSE geometry only, while the trainable SHSE primitive lives in `test.js`; the current environment also lacks `torch_geometric`, and no local BTC parquet splits were present under `PRUEBAS/data`. That is a real research thread, but it needs dependency/data setup or a Python SHSE port before a fair CPU experiment.

## Evidence

Inspected paths:

- `/home/dell/space/quantum/AGENTS.md`
- `/home/dell/space/quantum/README.md`
- `/home/dell/space/quantum/assets/multi/scripts/v9_multisymbol_train.py`
- `/home/dell/space/quantum/assets/multi/data/BTCETHSOL_5min_2024_2026.csv`
- `/home/dell/space/quantum/assets/multi/checkpoints/*/summary.json`
- `/home/dell/space/PRUEBAS/README.md`
- `/home/dell/space/PRUEBAS/shse_encoder.py`
- `/home/dell/space/PRUEBAS/compare_models.py`

Local verification:

- `py_compile` passed for `v9_multisymbol_train.py`.
- Runtime stack available in `/home/dell/space/.venv`: `torch 2.11.0+cu130`, `pandas 3.0.2`, `numpy 2.4.4`; `torch.cuda.is_available()` returned `False`, so this must stay CPU-first.
- Dataset exists locally: `BTCETHSOL_5min_2024_2026.csv`, 84 MB, 726,624 rows.
- Dataset coverage: BTCUSDT, ETHUSDT, SOLUSDT; 242,208 rows per symbol; timestamps from `2024-01-01 00:00:00+00:00` through `2026-04-20 23:55:00+00:00`.
- Script supports CPU probe controls through environment variables: `NUM_WORKERS`, `MAX_TRAIN_BATCHES`, `MAX_EVAL_BARS`, `EPOCHS`, `SIM_MODE`, `HOLD_BARS`, threshold grid, and side-gate controls.
- Existing local summaries show signal but instability: examples include `v10_forward_quality_fixed6050_ep2_seed42_COLAB` with TEST `+237.3581`, 190 trades, WR 50.0%, RECENT `+37.0401`, 14 trades; and `v10_forward_quality_asym50_seed42_cpu` with TEST `+313.6246`, 73 trades, WR 58.9%, RECENT `+52.1685`, 8 trades. Other seeds/configs go negative or recent-negative, so robustness is the unresolved question.

## Minimal CPU Probe Design

Dataset/input:

- Use `/home/dell/space/quantum/assets/multi/data/BTCETHSOL_5min_2024_2026.csv`.
- Use the existing temporal split logic in `v9_multisymbol_train.py`: train to `2025-05-01`, validation to `2025-10-31`, test to `2026-02-28`, recent from the tail window.
- No network and no data regeneration.

Run shape:

- Three capped CPU seeds: `42`, `44`, `45`.
- One epoch per seed.
- `NUM_WORKERS=0` to avoid sandbox multiprocessing issues.
- `MAX_TRAIN_BATCHES=80` and `MAX_EVAL_BARS=25000` to keep runtime bounded while preserving temporal tail evaluation.
- `SIM_MODE=hold`, `HOLD_BARS=12`, and `TB_LABEL_MODE=hold_return` to align the label/evaluation horizon with held trades rather than next-bar churn.
- Keep side-balance gates on: require both BUY and SELL action presence and reject one-sided policies.

Command template:

```bash
RUN_NAME=ramirez_probe_v10_hold_seed42 \
OUT_DIR=/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed42 \
MULTI_CSV=/home/dell/space/quantum/assets/multi/data/BTCETHSOL_5min_2024_2026.csv \
EPOCHS=1 NUM_WORKERS=0 MAX_TRAIN_BATCHES=80 MAX_EVAL_BARS=25000 \
SIM_MODE=hold HOLD_BARS=12 TB_LABEL_MODE=hold_return TB_RET_HOLD_BARS=12 \
SELECT_MODE=forward_prod SELECT_MIN_ACTIONS_PER_SIDE=10 SELECT_MAX_ACTION_RATIO=3 \
BUY_THR_FROM=0.55 BUY_THR_TO=0.75 BUY_THR_STEP=0.05 \
SELL_THR_FROM=0.45 SELL_THR_TO=0.65 SELL_THR_STEP=0.05 \
/home/dell/space/.venv/bin/python /home/dell/space/quantum/assets/multi/scripts/v9_multisymbol_train.py
```

Repeat with `SEED=44` and `SEED=45`, changing `RUN_NAME`/`OUT_DIR` accordingly.

Success metric:

- Keep the line alive only if at least 2 of 3 seeds finish with TEST PnL greater than the current SOL v8f4 PnL reference `+67.66`, RECENT PnL `>= 0`, RECENT trades `>= 3`, and no side imbalance worse than the configured action ratio gate.
- Strong pass requires at least one seed to also beat the older baseline reference `WR=62.6%, PnL=+18.14` on PnL while avoiding a one-sided threshold solution.
- If TEST is positive but RECENT is sparse or negative, classify as research-only instability, not a paper/live candidate.

Expected runtime:

- 20-45 minutes total on CPU if cached feature pickles are reused.
- Stop and report if a single seed exceeds 60 minutes or if feature preparation unexpectedly rebuilds for too long.

Stop rule:

- No GPU/QPU escalation.
- No paid/network resources.
- No broad refactors.
- Stop immediately if the script cannot load the local CSV, if cache/data compatibility fails, if side gates reject all selected points, or if the first completed seed has negative TEST and negative RECENT under hold-mode evaluation.

## Risk

The existing summaries are not enough to promote anything: some configs look good on TEST but weaken on RECENT or differ sharply by seed. This probe is meant to kill or keep the multi-symbol branch as a research candidate, not to approve deployment.

## Decision

Decision: prototype/benchmark next, CPU-only.

The best immediate research leverage is not a new model family or external literature pass. It is a capped robustness probe of the executable v10 multi-symbol path, because it can answer a concrete question with local code and local data: whether BTC/ETH context survives horizon-aligned evaluation and side-balance constraints.

## Next Action

Run the three-seed CPU probe above and summarize the resulting `summary.json` files into a one-page decision: keep, narrow to regime router, or reject static multi-symbol v10.

Changed file paths:

- `/home/dell/space/company-vault/agents/ramirez/2026-05-19-research-probe-selection.md`
