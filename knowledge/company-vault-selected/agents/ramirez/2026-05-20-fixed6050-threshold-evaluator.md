---
type: agent-report
date: 2026-05-20
owner: ramirez
status: complete
decision: hand off to Gutierrez for paper/shadow audit only
evidence: local CPU evaluator, fixed6050 checkpoint, BTCETHSOL CSV, threshold sweep CSV and lab report
next_action: Gutierrez runs gated paper/shadow audit only after Contreras operational gates
scope: /home/dell/space/quantum/assets/multi lab/research
---

# fixed6050 Threshold Evaluator

## Executive Result

I built and ran the read-only `fixed6050` threshold evaluator on local CPU.
It loads the existing checkpoint, reconstructs the multi-symbol features from
the local BTC/ETH/SOL CSV, scores TEST and RECENT, sweeps absolute thresholds,
and writes a reproducible CSV plus report.

Bottleneck tested: trade scarcity is mainly threshold/selection-band scarcity,
not a total absence of multi-symbol score signal.

Falsifiable claim: if `fixed6050` has a usable activity band, then a local
score-trace sweep should find thresholds with TEST trades >= 100, RECENT trades
>= 10, TEST PnL >= 0, and RECENT PnL >= 0 without changing live thresholds.

Result: claim passed for 12 of 289 threshold pairs.

## Artifacts

- Evaluator script:
  `/home/dell/space/quantum/assets/multi/scripts/eval_existing_multisymbol_checkpoint.py`
- Sweep CSV:
  `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.csv`
- Lab report:
  `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.md`

## Evidence

Inspected:

- `/mnt/c/Users/DELL/.codex/skills/ramirez/SKILL.md`
- `/home/dell/space/quantum/AGENTS.md`
- `/home/dell/space/quantum/assets/multi/scripts/v9_multisymbol_train.py`
- `/home/dell/space/quantum/assets/multi/checkpoints/v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt`
- `/home/dell/space/quantum/assets/multi/data/BTCETHSOL_5min_2024_2026.csv`

Commands run:

```bash
cd /home/dell/space/quantum/assets/multi
/home/dell/space/.venv/bin/python -m py_compile scripts/eval_existing_multisymbol_checkpoint.py
NUM_WORKERS=0 /home/dell/space/.venv/bin/python scripts/eval_existing_multisymbol_checkpoint.py
```

CPU runtime: about 40 seconds for full TEST+RECENT scoring and 289 threshold
pairs.

Data span:

- BTC/ETH/SOL aligned bars: 242,208 per symbol.
- Range: `2024-01-01 00:00:00+00:00` to `2026-04-20 23:55:00+00:00`.
- TEST: `2025-11-01 00:00:00+00:00` to `2026-02-28 23:55:00+00:00`, 34,560 bars.
- RECENT: `2026-02-19 23:55:00+00:00` to `2026-04-20 23:55:00+00:00`, 17,281 bars.

Score distribution:

- TEST BUY max `0.7480`, p99 `0.6206`, median `0.2202`.
- TEST SELL max `0.7058`, p99 `0.5639`, median `0.2004`.
- RECENT BUY max `0.6112`, p99 `0.5008`, median `0.1840`.
- RECENT SELL max `0.6397`, p99 `0.4800`, median `0.1666`.

This explains live scarcity: deployed fixed thresholds are near the upper tail,
especially in RECENT.

## Baseline Comparison

| Line | TEST trades | TEST WR | TEST PnL | TEST PF | RECENT trades | RECENT WR | RECENT PnL | RECENT PF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production `v8f4_mfe70` reference | 218 | 50.5% | +67.66 | n/a | 2 | n/a | n/a | n/a |
| Saved `fixed6050` threshold B>=0.600 S>=0.500 | 190 | 50.00% | +237.36 | 1.30 | 14 | 50.00% | +37.04 | 1.80 |
| Best sweep row B>=0.600 S>=0.475 | 242 | 53.72% | +308.58 | 1.34 | 30 | 46.67% | +69.77 | 2.03 |

Gate used:

- TEST trades >= 100.
- RECENT trades >= 10.
- TEST PnL >= 0.
- RECENT PnL >= 0.

Gate result: pass, 12/289 threshold pairs.

Best candidate:

- BUY threshold: `0.600`
- SELL threshold: `0.475`
- TEST: `242` trades, `53.72%` WR, `+308.58` PnL, `1.34` PF.
- RECENT: `30` trades, `46.67%` WR, `+69.77` PnL, `2.03` PF.

## Decision

Hand off to Gutierrez for paper/shadow audit only.

Do not edit live runner thresholds from this Ramirez cycle. The next Gutierrez
test should replay or paper-run `fixed6050` at `B>=0.600`, `S>=0.475` with cost
floor, side-balance, and session freshness checks.

Stop rule for Gutierrez:

- Stop if paper/shadow RECENT-like activity falls below 10 trades over an
equivalent 60-day window.
- Stop if net PnL turns negative after the real cost/slippage floor.
- Stop if sell-side dominance remains unacceptable after side-balance review.
- No live capital, leverage, or allocation change without a separate approval.

## Touched Files

- `/home/dell/space/quantum/assets/multi/scripts/eval_existing_multisymbol_checkpoint.py`
- `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.csv`
- `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.md`
- `/home/dell/space/company-vault/agents/ramirez/2026-05-20-fixed6050-threshold-evaluator.md`
