---
type: live-status
date: 2026-05-21
owner: gutierrez
status: ok
decision: controlled Tier A live runner is active under watchdog; no duplicate live runner started by this agent
evidence: watchdog_status.json timestamp 2026-05-21T17:19:22+00:00 decision ok; equity 20.44 available 20.42; funding PID tree 25468 -> 15508; latest live log funding_live_20260521_101715.log
next_action: monitor through watchdog; do not start duplicate runner or alter rails
---

# Live Watchdog Status

## Capital

- Watchdog source: `/home/dell/space/company-vault/runtime/gutierrez/watchdog_status.json`
- Watchdog timestamp: `2026-05-21T17:19:22+00:00`
- Decision: `ok`
- Equity: `20.44 USDT`
- Available: `20.42 USDT`
- Active tier: `Tier A`
- Rails: max `1` live position, primary margin `6.0`, secondary margin `3.0`

## Activity

- Funding runner: active.
- Process tree: PID `25468`, child PID `15508`.
- Command group: `run_funding.py --log-file data\logs\funding_live_20260521_101715.log`
- Latest live log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260521_101715.log`
- Latest stdout log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/gutierrez_funding_stdout_20260521_101715.log`
- Position state from live log: `pos=0/1`.

## Signals

- Status output still shows a raw funding candidate: `SIGNUSDT BUY OK`.
- Full live engine gate rejected it through ESO BTC volatility quiet-zone block.
- Latest live cycle: `0 señales | pos=0/1`.
- BTC Hamiltonian: no signal, `z=-0.260(low) al=1.113(OK) curv=-0.254(neg) eff=0.037(low)`.

## Decision

Action: already running under controlled Tier A runner and watchdog.

No duplicate live runner was started. No rails, leverage, thresholds, or manual/ad hoc order path were changed.

## Next Action

Continue watchdog monitoring every 600s with controlled auto-recover. If watchdog decision changes from `ok`, remediate that specific blocker before any new live action.

Direct `tmux ls` from this sandbox returned `Operation not permitted`; use `watchdog_status.json` as the primary minimum-truth source per Montoya's rule.
