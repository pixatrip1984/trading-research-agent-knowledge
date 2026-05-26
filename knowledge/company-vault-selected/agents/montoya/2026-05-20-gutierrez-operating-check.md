---
type: agent-report
date: 2026-05-20
owner: montoya
status: open
decision: Gutierrez is operating in paper-only mode; BTC sleeve loop is active and ETF-flow cadence is current until next ETF close
evidence: Windows process check, BTC paper state/logs, ETF-flow paper state/logs, Gutierrez snapshot
next_action: keep BTC paper loop running; run ETF-flow after today's ETF close; no live capital or funding restart
---

# Gutierrez Operating Check

## Need

The user clarified that Martinez was a mistake and asked Montoya to make sure Gutierrez is operating.

## Result

Gutierrez is operating, with boundaries intact:

- BTC sleeve paper loop is active in Windows as a detached process tree.
- BTC sleeve completed a verification cycle at `2026-05-20T09:36:07+00:00`.
- ETF-flow paper ran at `2026-05-20T06:50:47+00:00` and is not due again until after today's ETF close.
- Funding remains stopped.
- No live capital, leverage, allocation change, or funding restart occurred.

Important correction: Windows shows two Python PIDs for the BTC sleeve runner because it is a parent/child process tree launched from Windows. Treat this as one logical runner, not two independent strategy loops.

## Evidence

BTC sleeve:

- Process tree:
  - PID `13052`
  - child PID `10008`
  - command: `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`
- State path: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/btc_sleeve_papertrade_state.json`
- Log path: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/btc_sleeve_papertrade.log`
- Latest state `last_run`: `2026-05-20T09:36:07.459095+00:00`
- Latest verified signal bar: `2026-05-20T08:00:00+00:00`
- Open positions: `0`
- Closed positions: `2`
- Paper PnL: net about `-$0.530`
- Latest cycle result: no signal, Telegram sent.

ETF-flow:

- State path: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- Log path: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`
- Latest `last_run`: `2026-05-20T06:50:47.047874+00:00`
- Latest ETF data date: `2026-05-19`
- z-score: `-1.162`
- direction: `NONE`
- open positions: `0`
- closed positions: `0`

## Risk

BTC sleeve is operating but not investable: first two paper closes are both losses, net about `-$0.530`, WR `0%`.

ETF-flow is the preferred paper line, but still has no closed paper trades. It needs daily cadence and 10 closed paper trades before any deployment discussion.

The Windows process control check required explicit escalation for read-only process inspection and paper process management. No secrets were printed.

## Decision

Gutierrez is operational.

Keep:

- BTC sleeve paper loop for telemetry only.
- ETF-flow daily paper cadence.

Block:

- live capital,
- leverage/allocation changes,
- funding restart,
- BTC sleeve promotion.

## Next Action

At the next ETF-flow window after US ETF close, run:

`python3 scripts/etf_flow_papertrade.py`

Continue BTC sleeve loop as telemetry. If BTC sleeve keeps losing or spamming low-value signals, Contreras should narrow or stop it.
