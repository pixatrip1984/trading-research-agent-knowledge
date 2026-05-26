---
type: agent-report
date: 2026-05-21
owner: ramirez
status: complete
decision: keep live rails; no Tier B live change
evidence: Tier B funding log inspection and quiet-zone shadow diagnostic outputs
next_action: Gutierrez keeps live gate unchanged and reruns rolling shadow diagnostic for qualified exceptions
scope: Tier B quiet-zone funding shadow diagnostic
---

# Tier B Quiet-Zone Funding Handoff

## Decision

No live change is recommended now.

Tier B has more room to use good signals, but the latest full-engine log does
not contain a paperable funding exception. The ESO quiet-zone gate is blocking,
but the current top funding names are neutral, not extreme. Gutierrez should
keep the live gate unchanged and only paper-shadow a narrow exception when the
diagnostic marks `shadow_exception_candidate=True`.

## Artifact

Updated diagnostic:

- `/home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py`

New Tier B outputs:

- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-tierb-quiet-zone-shadow-diagnostic.csv`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-tierb-quiet-zone-shadow-diagnostic.json`

Prior quiet-zone artifact inspected:

- `/home/dell/space/company-vault/agents/ramirez/2026-05-21-eso-quiet-zone-funding-shadow-test.md`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-eso-quiet-zone-shadow-diagnostic.json`

Commands run:

```bash
python3 -m py_compile /home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py

python3 /home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py \
  --repo /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order \
  --log-glob funding_live_20260521_230747.log \
  --output-stem 2026-05-21-tierb-quiet-zone-shadow-diagnostic \
  --min-ratio 2.0 \
  --min-ema-gap 0.0
```

Runtime: sub-second local CPU. No network, no secrets, no live execution edits.

## Evidence

Latest Tier B log inspected:

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260521_230747.log`

Tier B state from that log:

- Equity: `$74.68`
- Available: `$74.60`
- Positions: `0/2`
- Margin live: `$8.00/$4.00`
- Signals iniciales: `0`
- BTC Hamiltonian: active but no signal
- ESO vol gate: `BLOCK (quiet zone)` vs BTC H4 vol_20 P30

BTC Hamiltonian evidence:

- Rejected `z_low`
- `z=-0.694`
- `al_skew=0.945`
- `curv=-0.869`
- `eff=0.076`
- Price `$77407.50`, EMA34 `$77495.16`

Funding evidence from the Tier B diagnostic:

- Parsed top-FR items: `9`
- Signal cycles: `0`
- Shadow exception candidates: `0`
- Top symbols: `VVVUSDT`, `STGUSDT`, `NILUSDT`
- All current top-FR reasons: `fr_neutral`
- Current ratios were only `1.00x`; no funding candidate met ratio `>= 2.0`.

Current rows:

| Symbol | Ratio | Reason | EMA gap | Shadow? |
| --- | ---: | --- | ---: | --- |
| VVVUSDT | 1.00x | `fr_neutral` | +7.7% to +8.2% | no |
| STGUSDT | 1.00x | `fr_neutral` | -2.8% to -2.9% | no |
| NILUSDT | 1.00x | `fr_neutral` | +2.7% to +3.0% | no |

Prior artifact evidence still matters:

- Earlier May 21 logs had `68` SIGNUSDT quiet-zone blocks where funding ratio
  was `>= 2.0` and EMA gap was positive.
- That justified a paper-only exception rule, not a live gate change.
- The latest Tier B log does not currently recreate that exception condition.

Replay context from prior diagnostic:

| Variant | Windows positive | Total PnL | Trades | Avg trades/day | Max DD |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_cd2` | 4/7 | +370.14 | 366 | 1.091 | 78.82% |
| `vol_p30_ref` | 5/7 | +412.94 | 271 | 0.726 | 76.68% |

Interpretation: removing the quiet-zone gate globally is not justified. It
historically improved robustness while reducing frequency. Tier B should use a
shadow queue, not weakened live rails.

## Risk

- The current Tier B sample is short: only the startup and early cycles in one
  log. It is enough for a no-entry decision now, not enough to kill the whole
  exception idea.
- A 5-minute repeated candidate is not an independent trade. Gutierrez must
  collapse repeated rows from the same symbol/opportunity into one shadow case.
- The cost floor remains binding: Bybit taker fee plus slippage is about
  `0.13%` round trip. Any paper exception that cannot clear roughly `0.15%`
  gross edge is dead.
- API/rate-limit or stale-data periods must not be counted as valid shadow
  evidence.

## Handoff

Customer: Gutierrez.

Current action: no paper entry from the Tier B log. The top names are neutral.

Shadow rule to keep:

- Source: funding alts only.
- Side: `Buy`.
- Candidate must be blocked only by `btc_vol_gate_quiet_zone`.
- `abs(funding) / threshold >= 2.0`.
- `ema_gap_pct >= 0.0`.
- No API-rate-limit/stale-data warning around the candidate window.
- Collapse repeated 5-minute rows into one opportunity.

Rolling command for Gutierrez:

```bash
python3 /home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py \
  --repo /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order \
  --log-glob 'funding_live_2026052*.log' \
  --output-stem tierb-quiet-zone-shadow-rolling \
  --min-ratio 2.0 \
  --min-ema-gap 0.0
```

Success criteria:

- At least 5 independent closed shadow opportunities within 14 days.
- Net PnL after fee/slippage positive over those 5.
- Mean gross move clears `0.15%` per trade.
- No concentration in stale/rate-limited windows.

Kill criteria:

- Fewer than 5 independent closed shadow opportunities in 14 days.
- Net negative after costs over first 5 closed shadow opportunities.
- Shadow candidates appear only when funding ratio is neutral or data is stale.

Next stage if successful: ask Gutierrez to run a replay-backed parameterized
variant for the exception. No live promotion from this checkpoint.

## Touched Files

- `/home/dell/space/company-vault/agents/ramirez/artifacts/eso_quiet_zone_shadow_diagnostic.py`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-tierb-quiet-zone-shadow-diagnostic.csv`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/2026-05-21-tierb-quiet-zone-shadow-diagnostic.json`
- `/home/dell/space/company-vault/agents/ramirez/artifacts/__pycache__/eso_quiet_zone_shadow_diagnostic.cpython-312.pyc`
- `/home/dell/space/company-vault/agents/ramirez/2026-05-21-tierb-quiet-zone-shadow-handoff.md`
