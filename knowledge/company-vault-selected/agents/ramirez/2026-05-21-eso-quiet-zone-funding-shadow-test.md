---
type: agent-report
date: 2026-05-21
owner: ramirez
status: complete
decision: shadow-test parameterized quiet-zone exception; no live change
evidence: local CPU diagnostic artifact and funding live log inspection
next_action: Gutierrez reruns diagnostic and paper-shadows qualified quiet-zone exceptions only
scope: local CPU diagnostic, bybit-limit-order read-only inspection
---

# ESO Quiet-Zone Funding Shadow Test

## Decision

Keep the ESO quiet-zone gate live. Do not disable or relax it in production now.

Narrow the idea into a paper/shadow-only exception for funding candidates:

- side: `Buy`
- source: funding alts only
- funding ratio: `abs(funding) / threshold >= 2.0`
- EMA condition: `ema_gap_pct >= 0.0`
- blocked reason to study: `btc_vol_gate_quiet_zone`

This is not a live-trading recommendation. It is a falsifiable shadow test for
Gutierrez.

## Hypothesis

If an alt funding candidate is extreme and trend-aligned while BTC is in the
ESO quiet zone, then a paper-only quiet-zone exception may recover operator
frequency without paying the full drawdown cost of removing the gate.

Kill condition: if the first 5 closed shadow exceptions are net negative after
fee/slippage, or if fewer than 5 closed exceptions appear in 14 days, stop the
exception path.

## Artifact

Prototype diagnostic:

- `/home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py`

Outputs produced:

- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-eso-quiet-zone-shadow-diagnostic.csv`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-eso-quiet-zone-shadow-diagnostic.json`

Command run:

```bash
python3 -m py_compile /home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py
python3 /home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py
```

Runtime: sub-second local CPU. No network, no secrets, no live deployment.

Gutierrez can rerun:

```bash
python3 /home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py \
  --repo /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order \
  --log-glob 'funding_live_2026052*.log' \
  --min-ratio 2.0 \
  --min-ema-gap 0.0
```

## Evidence

Inspected code/artifacts:

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/AGENTS.md`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/run_funding.py`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/src/services/funding_rate_live.py`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/src/replay/funding_replay.py`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/replay/bybit_production_model.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/replay/param_sweep_eso_v1_summary.md`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/replay/param_sweep_eso_v2_rows.csv`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260520_185426.log`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260521_101715.log`

Interaction found:

- `run_funding.py --status` can show preliminary funding status such as
  `BUY OK` from funding threshold plus EMA.
- The full live engine then applies the ESO quiet-zone gate in
  `FundingRateLive._signal_candidates`.
- A `Buy` candidate is rejected with `btc_vol_gate_quiet_zone` when
  `_btc_vol_gate_enabled` is true and `_btc_vol_gate_allows` is false.
- The replay path has the same concept in `ReplayConfig.macro_btc_vol_gate` and
  `_btc_vol_allows_entry`, using causal BTC H4 `vol_20` against a percentile
  threshold.

Current live/log evidence:

- Latest session had open capacity: `pos=0/1`.
- SIGNUSDT was repeatedly top funding candidate:
  `-0.00040 / 0.00018 = 2.18x`, EMA gap about `+3.7%` to `+4.5%`.
- Full engine blocked those cycles as `btc_vol_gate_quiet_zone`.
- BTC Hamiltonian did not help: `z=-0.260`, `al_skew=1.113`,
  `curv=-0.254`, `eff=0.037`, rejected as `z_low`.
- Diagnostic over May 20-21 logs found `127` SIGNUSDT top-FR cycles:
  `59` were `buy_blocked_ema_down`; `68` were `btc_vol_gate_quiet_zone`.
- All `68` quiet-zone blocks were also preliminary BUY OK under ratio >= 2.0
  and EMA gap >= 0.0, so they are valid shadow-exception candidates.

Replay context:

| Variant | Windows positive | Total PnL | Trades | Avg trades/day | Max DD |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_cd2` | 4/7 | +370.14 | 366 | 1.091 | 78.82% |
| `vol_p30_ref` | 5/7 | +412.94 | 271 | 0.726 | 76.68% |

Interpretation: the quiet-zone gate improved historical robustness and PnL, but
cut frequency by about one third. That argues against removing it globally, and
for testing only a narrow high-ratio exception.

## Risk

- The replay gate evidence is historical and mostly P70-style validation; the
  current live engine is running P60. Exact P60+exception still needs paper or
  replay validation.
- The `68` cycles are not 68 independent trades; many are repeated 5-minute
  observations of the same unresolved SIGNUSDT opportunity.
- Bybit API rate limits appeared in the same logs. Shadow-test results must
  reject stale-data windows.
- Fee plus slippage floor remains about `0.13%` round trip. Any exception that
  cannot clear roughly `0.15%` gross edge per trade is dead.

## Handoff

Customer: Gutierrez.

Next test stage: paper/shadow only. Do not change live capital, leverage,
allocation, or production thresholds.

Recommended Gutierrez action:

1. Keep the live ESO quiet-zone gate unchanged.
2. Track hypothetical paper entries when the diagnostic marks
   `shadow_exception_candidate=True`.
3. Entry rule: use the live observed price/time for `SIGNUSDT` or another
   funding alt, only when ratio >= 2.0, EMA gap >= 0.0, side is `Buy`, and the
   only remaining blocker is `btc_vol_gate_quiet_zone`.
4. Close/evaluate using the funding strategy's normal paper exit rules and
   subtract fee/slippage.
5. Promote only to a replay-backed config proposal if the first 5 closed
   shadow candidates are net positive after costs and the signal is not just a
   stale/logging artifact.

Expected operator value: turns “0 signals” quiet-zone periods into a measured
paper queue, while preserving the current live safety gate.

Touched files:

- `/home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-eso-quiet-zone-shadow-diagnostic.csv`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-eso-quiet-zone-shadow-diagnostic.json`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/__pycache__/eso_quiet_zone_shadow_diagnostic.cpython-312.pyc`
- `/home/dell/space/company-vault/agents/ramirez/2026-05-21-eso-quiet-zone-funding-shadow-test.md`
