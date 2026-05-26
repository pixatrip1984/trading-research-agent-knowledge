---
type: agent-report
date: 2026-05-20
owner: gutierrez
status: open
decision: ETF-flow paper cadence restored for 2026-05-20 UTC; no paper position opened
evidence: dry-run and live paper runner used read-only Yahoo/Bybit data; state JSON updated with no fired signal
next_action: keep daily paper cadence after US ETF close until 10 closed trades or stop rule
---

# ETF Flow Paper Cadence Run

## Need

The user authorized paper-only continuation and read-only network/API if necessary for ETF-flow paper. No live orders, secrets exposure, funding restart, leverage, or capital changes were authorized.

## Result

Executed `scripts/etf_flow_papertrade.py` without `--notify`.

Result:

- ETF data date: `2026-05-19`
- 3-day flow sum: `-4006401229`
- z-score: `-1.162`
- threshold: `+/-1.5`
- direction: `NONE`
- fired: `false`
- open positions: `0`
- closed positions: `0`

The runner updated paper state only. No paper BTC position was opened.

## Evidence

Inspected and used:

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/scripts/etf_flow_papertrade.py`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`

Safety check:

- The script fetches Yahoo ETF daily data and Bybit BTC market price/ticker data.
- It writes only local paper state/logs.
- `--notify` was not used, so Telegram env vars/secrets were not touched.
- No live exchange order path was invoked.

State after run:

- `signal_log` contains `2026-05-16` and `2026-05-20`.
- latest `last_run`: `2026-05-20T06:50:47.047874+00:00`.
- `open_positions`: empty.
- `closed_positions`: empty.

## Risk

This is cadence restoration, not performance evidence. ETF-flow still has no closed paper trades. Deployment remains blocked until the 10-closed-trade gate.

The first non-escalated actual run failed to save state because `/mnt/c/...` was read-only under sandbox. It was rerun with explicit escalation limited to paper state/log writes and read-only market data.

## Decision

Continue ETF-flow paper only. No live deployment, no size change, no leverage change, no funding restart.

## Next Action

Run daily after US ETF close, around 21:30 UTC, with:

`python3 scripts/etf_flow_papertrade.py`

Do not use `--notify` unless the user explicitly wants Telegram notifications.

Stop rule remains:

- reject deployment if first 10 closed paper trades have `WR < 50%` or mean net per trade `< +0.30%`;
- diagnose infrastructure if two consecutive scheduled days are missed;
- stop immediately if the runner requires secrets, write/order API permission, capital change, or paid ETF data.
