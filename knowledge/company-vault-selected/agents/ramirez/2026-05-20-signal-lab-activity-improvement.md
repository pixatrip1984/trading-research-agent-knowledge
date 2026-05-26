---
type: agent-report
date: 2026-05-20
owner: ramirez
status: complete
decision: narrow; no Gutierrez handoff yet
evidence: multi-symbol lab notes, checkpoint summaries, live session JSON, dataset inventory
next_action: build read-only fixed6050 score-trace threshold evaluator on CPU
---

# Signal Lab Activity Improvement

## Need

Montoya asked Ramirez to improve the signal laboratory so Gutierrez gets either
a concrete next candidate or a killed hypothesis. Scope was local CPU only,
starting in `/home/dell/space/quantum/assets/multi`, with no live trading, no
capital changes, no paid compute, and no live-code edits.

## Result

I added one lab artifact:

- `/home/dell/space/quantum/assets/multi/research/2026-05-20-signal_activity_selection_diagnostic.md`

Bottleneck in one sentence: signals are scarce because the current operational
checkpoint uses an absolute score scale that rarely reaches live thresholds,
while the lab evidence says edge exists only in narrow threshold and
checkpoint-selection bands.

Killed hypothesis: the recent `hold`-mode probes are not a Gutierrez candidate.
They do not solve RECENT scarcity reliably, and one accepted seed is negative
on TEST.

## Evidence

Local setup read:

- `/mnt/c/Users/DELL/.codex/skills/ramirez/SKILL.md`
- Ramirez references: research discipline, org interface, reporting.
- `/home/dell/space/quantum/AGENTS.md`
- `/home/dell/space/quantum/assets/multi/research/MULTISYMBOL_RESEARCH_NOTES.md`

Commands/results summarized:

- Checkpoint summary aggregation over
  `/home/dell/space/quantum/assets/multi/checkpoints/*/summary.json`.
  Result: top local historical variants still show edge in `position` mode, but
  recent hold-mode probes are inconsistent.
- Live session score diagnostic on
  `scripts/live_logs/live_v10_fixed6050_session.json`.
  Result: `98 HOLD`, zero trades, buy max `0.3629` vs threshold `0.60`, sell max
  `0.4549` vs threshold `0.50`; no threshold hits.
- Dataset inventory on `data/BTCETHSOL_5min_2024_2026.csv`.
  Result: `726,624` rows, `242,208` bars each for BTCUSDT/ETHUSDT/SOLUSDT,
  from `2024-01-01` through `2026-04-20`.

Baseline comparison:

| Model/line | TEST trades | TEST WR | TEST PnL | RECENT trades | RECENT PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production `v8f4_mfe70` | 218 | 50.5% | +67.66 | 2 | not in AGENTS |
| Current `fixed6050` summary | 190 | 50.0% | +237.36 | 14 | +37.04 |
| Live sample of `fixed6050` | 0 actions | n/a | 0.00 | n/a | 0.00 |
| `hold` probe seed42 | 41 | 46.34% | +328.69 | 0 | 0.00 |
| `hold` probe seed44 | 18 | 44.44% | +2.39 | 0 | 0.00 |
| `hold` probe seed45 | 72 | 52.78% | -69.58 | 4 | +51.94 |

## Falsifiable Claim

If trade scarcity is mainly a threshold/selection problem, not a lack of
multi-symbol signal, then a CPU offline score-trace sweep of the current
`fixed6050` checkpoint over TEST and RECENT should find a lower-threshold band
that increases RECENT trades without destroying TEST edge.

Cheapest decisive CPU test:

- load the existing checkpoint;
- run inference on the existing local dataset;
- sweep thresholds around the observed live score scale;
- compare TEST/RECENT trades, WR, PnL, PF, and drawdown against production.

Pass gate:

- TEST PnL `> +67.66`;
- TEST trades `>= 100`;
- RECENT PnL `>= 0`;
- RECENT trades `>= 10`;
- no live orders, paid data, GPU, cloud, or future leakage.

Stop rule:

- If no threshold band satisfies that gate, kill `fixed6050` as an activity
candidate and keep it only as a sparse high-quality research reference.

## Risk

The current lab summaries are not a live PnL claim. They are historical local
simulation outputs and must still pass Gutierrez cost-floor discipline before
paper or shadow use.

The live session evidence is short and stale, but it is still useful for the
scarcity mechanism: scores did not reach deployed thresholds in that sample.

The proposed next evaluator does not yet exist; I did not edit live code or
training code in this cycle.

## Decision

Narrow. Do not hand off a multi-symbol paper candidate to Gutierrez yet.

Hand off only the killed hypothesis and the next lab test:

- Kill: `hold`-mode probes as activity candidates.
- Continue: `fixed6050` only through a read-only score-trace threshold audit.

## Next Action

Build one CPU-only evaluator/report in the next cycle:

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

Touched files:

- `/home/dell/space/quantum/assets/multi/research/2026-05-20-signal_activity_selection_diagnostic.md`
- `/home/dell/space/company-vault/agents/ramirez/2026-05-20-signal-lab-activity-improvement.md`
