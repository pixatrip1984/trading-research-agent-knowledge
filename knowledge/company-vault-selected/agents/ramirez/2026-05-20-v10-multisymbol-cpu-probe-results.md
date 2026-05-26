---
type: agent-report
date: 2026-05-20
owner: ramirez
status: open
decision: reject static v10 multi-symbol as paper/live candidate; keep only as research instability evidence
evidence: three capped CPU seeds completed under hold-mode evaluation and failed the 2-of-3 gate
next_action: narrow research to regime/router question or kill static threshold path
---

# V10 Multisymbol CPU Probe Results

## Need

The user authorized local CPU continuation. Ramirez's selected probe was the capped v10 BTC/ETH/SOL multi-symbol experiment using local data, `SIM_MODE=hold`, `HOLD_BARS=12`, and three seeds.

## Result

All three seeds completed on CPU:

| Seed | Status | TEST PnL | TEST trades | TEST WR | RECENT PnL | RECENT trades | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | accepted | `+328.6901` | `41` | `46.34%` | `+0.0` | `0` | fail: RECENT trades `< 3` |
| 44 | rejected | `+2.3904` | `18` | `44.44%` | `+0.0` | `0` | fail: rejected and RECENT trades `< 3` |
| 45 | accepted | `-69.5809` | `72` | `52.78%` | `+51.9368` | `4` | fail: TEST PnL below gate |

Gate required at least 2 of 3 seeds to beat SOL v8f4 PnL reference `+67.66`, have RECENT PnL `>= 0`, RECENT trades `>= 3`, and avoid side imbalance. Result: `0/3` clean passes.

## Evidence

Commands used the local CSV:

- `/home/dell/space/quantum/assets/multi/data/BTCETHSOL_5min_2024_2026.csv`

Run controls:

- `EPOCHS=1`
- `NUM_WORKERS=0`
- `MAX_TRAIN_BATCHES=80`
- `MAX_EVAL_BARS=25000`
- `SIM_MODE=hold`
- `HOLD_BARS=12`
- `TB_LABEL_MODE=hold_return`
- `TB_RET_HOLD_BARS=12`
- `SELECT_MIN_ACTIONS_PER_SIDE=10`
- `SELECT_MAX_ACTION_RATIO=3`

Artifacts:

- `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed42/summary.json`
- `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed44/summary.json`
- `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed45/summary.json`

The feature cache `v9_features_8dbd60b969.pkl` was created/reused by the script.

## Risk

The result shows classic instability:

- Seed 42 looks strong on TEST but has no RECENT trades.
- Seed 44 is rejected by validation and has no RECENT trades.
- Seed 45 has RECENT profit but negative TEST.

This is not a paper candidate. Promoting it would be threshold/seed overfit.

## Decision

Reject static v10 multi-symbol threshold deployment. Keep the evidence for research only.

The only defensible continuation is a narrower question: whether a regime/router can identify when multi-symbol context is useful, not whether this static v10 setup should trade.

## Next Action

No more broad v10 reruns under the same static threshold design.

If continued, next research must be smaller and falsifiable:

- compare static v10 against a regime-filtered or per-symbol gate variant;
- require RECENT trades and TEST robustness simultaneously;
- stop after one compact probe if the router cannot improve seed stability.
