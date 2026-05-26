---
type: live-status
date: 2026-05-21
owner: gutierrez
status: active_no_full_signal
decision: keep controlled Tier A live runner active; no forced trade because full engine gates show zero signals
evidence: watchdog_status.json decision ok at 2026-05-21T17:55:02+00:00; equity 20.44 available 20.42; funding runner 25468 -> 15508; latest live cycle 2026-05-21 10:55:11 local shows 0 signals and pos=0/1 due SIGNUSDT btc_vol_gate_quiet_zone
next_action: wait for next watchdog cycle around 2026-05-21T18:05Z or report immediately on fill/reject/API/runner change
---

# Live Activity Restore Checkpoint

## Capital

- Source of minimum truth: `/home/dell/space/company-vault/runtime/gutierrez/watchdog_status.json`
- Watchdog timestamp: `2026-05-21T17:55:02+00:00`
- Watchdog decision: `ok`
- Verified equity: `20.44 USDT`
- Verified available: `20.42 USDT`
- Deposit visibility: user-reported `50` is not visible in the operable UNIFIED runner balance. Montoya verified that FUND/SPOT asset reads are blocked by API permission `10005`; if the deposit is there, it is not currently visible or usable by `run_funding`.
- Tier: `Tier A`
- Tier B activation: not allowed; verified equity is below `60 USDT`.

## Activity

- Controlled live runner: active.
- Funding process tree: PID `25468`, child PID `15508`.
- Live log group: `data\logs\funding_live_20260521_101715.log`
- Latest live log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260521_101715.log`
- Latest stdout log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/gutierrez_funding_stdout_20260521_101715.log`
- Current live position state: `pos=0/1`; no open position reported by the live cycle.
- Current rails: max `1` live position, primary margin `6.00`, secondary margin `3.00`, leverage ceiling `10x`.

## Problem

Exact no-fill reason: no full-engine signal.

Evidence from latest live cycle:

- `2026-05-21 10:55:11` local: `Ciclo: 0 senales | pos=0/1`
- Closest funding candidate: `SIGNUSDT(-0.00040/0.00018=2.18x btc_vol_gate_quiet_zone ema=+4.5%)`
- BTC Hamiltonian remains rejected: `z=-0.260(low) al=1.113(OK) curv=-0.254(neg) eff=0.037(low)`

Classification:

- Not a duplicate-runner issue.
- Not a risk-rail position cap issue; there is no open position.
- Not a deposit/Tier B activation issue; capital remains Tier A.
- Not a current hard API failure; rate-limit errors `ErrCode: 10006` appeared at 10:30 and 10:45 local, then the runner recovered and continued producing data-loaded cycles.
- Primary blocker is the ESO BTC H4 volatility quiet-zone gate.

## Decision

Action: already running under the controlled Tier A runner.

No manual/ad hoc order path was used. No duplicate live runner was started. No thresholds, symbols, leverage, or rails were changed. If a valid full-engine signal appears, the controlled runner is already in position to act.

## Next Action

- Next checkpoint: next watchdog cycle, expected around `2026-05-21T18:05Z`.
- Immediate report triggers: fill, reject, API failure that prevents verification, runner PID/tree change, watchdog decision not `ok`, or deposit becoming visible and Tier B becoming eligible.
