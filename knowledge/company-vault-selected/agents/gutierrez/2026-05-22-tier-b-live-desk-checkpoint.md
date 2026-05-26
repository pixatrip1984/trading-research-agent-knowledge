---
type: live-status
date: 2026-05-22
owner: gutierrez
status: tier_b_active_no_full_signal
decision: keep controlled Tier B live runner active; no manual trade because full engine cycles show zero signals
evidence: watchdog_status.json decision ok at 2026-05-22T06:09:00+00:00; equity 74.68 available 74.60; funding runner 18652 -> 14664; one live log group data\logs\funding_live_20260521_230747.log; 2 cycles with 0 signals and pos=0/2
next_action: monitor next cycle and report immediately on fill, reject, watchdog non-ok, API verification failure, or runner PID/log-group change
---

# Tier B Live Desk Checkpoint

## Capital

- Minimum truth source: `/home/dell/space/company-vault/runtime/gutierrez/watchdog_status.json`
- Watchdog timestamp: `2026-05-22T06:09:00+00:00`
- Watchdog decision: `ok`
- UNIFIED account equity: `74.68 USDT`
- UNIFIED USDT equity: `74.68 USDT`
- Available: `74.60 USDT`
- Active tier: `Tier B`
- Rails: max `2` live positions, primary margin `8.00`, secondary margin `4.00`, no leverage increase.

## Activity

- Controlled funding runner: active.
- Funding owner tree: PID `18652`, child PID `14664`.
- Live log group: `data\logs\funding_live_20260521_230747.log`
- Latest live log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260521_230747.log`
- Latest stdout log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/gutierrez_funding_stdout_20260521_230747.log`
- Current position state: `pos=0/2`.

Duplicate-owner check:

- Windows process query shows one live funding owner tree only: `18652 -> 14664`.
- One live funding log group is present in watchdog: `data\logs\funding_live_20260521_230747.log`.
- Other Python processes are BTC paper-only: `13052 -> 10008`; they are not live owners.

## Problem

Current no-fill reason: no full-engine signal.

Counts from current Tier B log:

- Full-engine cycles observed: `2`.
- Cycles with `0 signals`: `2`.
- Live position cap/risk blocks: `0`; state remains `pos=0/2`.
- API/rate-limit errors in this log: `0`.
- Order/fill/reject attempt lines: `0`.
- ESO quiet-zone state logged: `1` at startup.
- BTC Hamiltonian rejection: `1`, reason `z_low`; current watchdog status also shows BTC no signal with `z=-0.694(low) al=0.945(OK) curv=-0.869(neg) eff=0.076(low)`.

Latest cycle evidence:

- `2026-05-21 23:08:15` local: `Ciclo: 0 senales | pos=0/2`, top funding names were neutral.
- `2026-05-21 23:10:09` local: `Ciclo: 0 senales | pos=0/2`, top funding names were still neutral.
- Watchdog status at `2026-05-22 06:08 UTC`: funding symbols neutral; BTC Hamiltonian no signal.

## Decision

Action: already running under controlled Tier B runner.

No duplicate live runner was started. No manual or ad hoc order path was used. No thresholds, leverage, rails, or symbol scope were changed.

If a valid full-engine signal appears, the existing controlled runner is allowed to execute under Tier B rails and must leave server-side TP/SL attached after fill.

## Next Action

- Continue watchdog monitoring.
- Report immediately on fill, reject, watchdog non-ok, API verification failure, TP/SL verification failure after any fill, or runner PID/log-group change.
- Otherwise update at the next material live cycle.
