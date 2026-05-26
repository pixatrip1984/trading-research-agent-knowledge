---
type: selection-diagnostic
date: 2026-05-20
owner: ramirez
scope: assets/multi
status: complete
decision: narrow; kill hold-mode probe as next candidate
---

# Signal Activity Selection Diagnostic

## Bottleneck

Signals are scarce because the current operational checkpoint uses an absolute
score scale that rarely reaches live thresholds, while the lab evidence says
edge exists only in narrow threshold and checkpoint-selection bands.

## Falsifiable Claim

If trade scarcity is mainly a threshold/selection problem, not a lack of
multi-symbol signal, then a CPU offline score-trace sweep of the current
`fixed6050` checkpoint over TEST and RECENT should find a lower-threshold band
that increases RECENT trades without destroying TEST edge.

Minimum pass gate for a candidate handoff:

- TEST PnL above production reference `+67.66`.
- TEST trades at least `100`.
- RECENT PnL `>= 0`.
- RECENT trades at least `10`.
- No reliance on live orders, paid data, GPU, or future leakage.

Kill rule:

- If no threshold band satisfies the gate, kill `fixed6050` as an activity
candidate and keep it only as a high-quality sparse research reference.

## Cheapest Decisive CPU Test

Add a read-only evaluator that loads an existing checkpoint, writes no live
state, scores the local dataset, and sweeps thresholds around the observed live
score scale:

```bash
cd /home/dell/space/quantum/assets/multi
NUM_WORKERS=0 THRESHOLD_MODE=absolute SIM_MODE=position \
  python scripts/eval_existing_multisymbol_checkpoint.py \
  --checkpoint checkpoints/v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt \
  --data data/BTCETHSOL_5min_2024_2026.csv \
  --buy-from 0.30 --buy-to 0.60 --buy-step 0.025 \
  --sell-from 0.35 --sell-to 0.55 --sell-step 0.025 \
  --out research/2026-05-20-fixed6050_threshold_sweep.csv
```

That evaluator does not exist yet. Building it is the next lab action if
Montoya wants another cycle. It is cheaper than training because it only runs
inference and a threshold sweep on CPU.

## Local Evidence Used

Dataset:

- `data/BTCETHSOL_5min_2024_2026.csv`
- Rows: `726,624`.
- Per symbol: `242,208` bars for BTCUSDT, ETHUSDT, and SOLUSDT.
- Range: `2024-01-01 00:00:00+00:00` to `2026-04-20 23:55:00+00:00`.

Current live/session artifact:

- `scripts/live_logs/live_v10_fixed6050_session.json`
- Checkpoint:
  `checkpoints/v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt`
- Live thresholds: BUY `0.60`, SELL `0.50`.
- Session window: `2026-05-03 16:20:00` to `2026-05-04 03:15:00`.
- Actions: `98 HOLD`, `0 BUY`, `0 SELL`.
- Trades: `0`.
- Buy score max: `0.3629`; buy p95: `0.3519`; threshold hits: `0`.
- Sell score max: `0.4549`; sell p95: `0.4447`; threshold hits: `0`.

This confirms the immediate scarcity mechanism: during that live sample, scores
were below the deployed absolute thresholds.

## Baseline Comparison

Reference production model from `quantum/AGENTS.md`:

| Model | TEST trades | TEST WR | TEST PnL | RECENT |
| --- | ---: | ---: | ---: | --- |
| `v8f4_mfe70` production | 218 | 50.5% | +67.66 | 2 trades |

Current operational multi-symbol checkpoint from the live session metadata:

| Model | Threshold | TEST trades | TEST WR | TEST PnL | RECENT trades | RECENT PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fixed6050_ep2` local summary | B0.60/S0.50 | 190 | 50.0% | +237.36 | 14 | +37.04 |
| Live sample of same checkpoint | B0.60/S0.50 | 0 live actions | n/a | 0.00 | n/a | 0.00 |

Interpretation: the checkpoint has historical edge and enough RECENT coverage in
stored evaluation, but the observed live slice had zero threshold hits. That is
not proof the model is dead; it is proof that live activity needs a score-trace
audit before Gutierrez can treat it as paper-ready.

Recent hold-mode probes:

| Run | Threshold | Status | TEST trades | TEST WR | TEST PnL | RECENT trades | RECENT PnL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ramirez_probe_v10_hold_seed42` | B0.55/S0.55 | accepted | 41 | 46.34% | +328.69 | 0 | 0.00 |
| `ramirez_probe_v10_hold_seed44` | B0.65/S0.55 | rejected | 18 | 44.44% | +2.39 | 0 | 0.00 |
| `ramirez_probe_v10_hold_seed45` | B0.55/S0.55 | accepted | 72 | 52.78% | -69.58 | 4 | +51.94 |

Decision on hold-mode probe: kill as Gutierrez handoff. It does not reduce
RECENT scarcity reliably, and one accepted seed is negative on TEST.

## Decision

Narrow, do not hand off a new trading candidate yet.

`fixed6050` remains the only useful multi-symbol candidate family in this lab,
but it needs a read-only CPU score-trace threshold sweep before it can help
Gutierrez with trade scarcity. The hold-mode probe is killed for handoff.

## Next Lab Action

Build exactly one evaluator/report in the next cycle:

- Load existing `v10` checkpoint.
- Recompute scores on `BTCETHSOL_5min_2024_2026.csv`.
- Sweep thresholds near the live score distribution.
- Report TEST and RECENT trade count, WR, PnL, PF, and worst drawdown.
- Keep it read-only and CPU-only.

Do not retrain, do not touch live code, and do not promote anything to
Gutierrez unless the pass gate above is met.
