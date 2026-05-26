---
type: agent-report
date: 2026-05-19
owner: gutierrez
status: complete
decision: observe paper runners; do not expand risk
evidence: local process checks, Bybit repo logs, paper state JSON, replay summaries, quantum live logs
next_action: restore disciplined ETF-flow paper cadence before considering any live deployment
---

# Operational Audit - Money-Facing State

## Need

Montoya asked for a bounded money-facing audit: inspect local trading state,
identify stale or broken areas, state visible capital/risk constraints, and
return one practical next paper/backtest/probe. No live trading, restarts,
allocation changes, leverage changes, production edits, paid APIs, or network
actions were authorized.

## Result

Funding live is stopped. BTC sleeve paper is active or recently active by log
evidence, but it is losing on the first two closed paper trades. ETF-flow paper
is the better money-relevant candidate from existing validation, but its paper
runner is stale: it only ran once after creation.

Decision: no risk expansion. Keep all trading lines paper-only. The next useful
move is to restore and verify ETF-flow paper cadence, not tune the funding
strategy and not promote BTC sleeve.

## Evidence

Inspected paths:

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/AGENTS.md`
- `/mnt/c/Users/DELL/.claude/projects/c--Users-DELL-Desktop-PYTHON-bybit-limit-order/memory/MEMORY.md`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/state/`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/btc_sleeve_papertrade_state.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/replay/etf_flow_v2_walkforward.csv`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/replay/btc_multi_strategy_lab_cycle_v2_rows.csv`
- `/home/dell/space/quantum/assets/SOLUSDT/logs/live_f4_signals.log`
- `/home/dell/space/quantum/assets/multi/scripts/live_logs/`

Process and observability:

- WSL `ps` found no known local runtimes for `run_funding.py`,
  `btc_sleeve_papertrade.py`, `etf_flow_papertrade.py`, `telegram_bot.py`,
  `monitor.py`, or `live_multisymbol_signal.py`.
- The Gutierrez control wrapper failed because it invokes `powershell`, which
  is not available under that name in this WSL shell.
- `cmd.exe tasklist` was blocked by WSL socket permission, so Windows process
  status could not be independently confirmed without escalation. I did not
  escalate.
- `.bot.lock` exists with PID `19528`, last modified 2026-05-12. Because
  Windows process inspection was blocked, treat this as a possible stale lock,
  not a confirmed active bot.
- `tmux ls` was blocked by sandbox permission, so tmux state is unknown. I did
  not escalate.

Funding live:

- Latest funding log:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260515_233354.log`
- Last write: 2026-05-18 03:08:24 local.
- Final log state: engine stopped cleanly.
- Snapshot counts: 620 cycles, 1 signal, 1 executed, 1 closed, 285 rate-limit
  events.
- Last visible balance line: equity `$19.83`, available `$19.82` at
  2026-05-18 03:05:53.
- Final session PnL: `$-0.5297`.

This is not a current account snapshot. It is the latest visible local capital
evidence only.

BTC sleeve paper:

- State:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/btc_sleeve_papertrade_state.json`
- Log:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/btc_sleeve_papertrade.log`
- Latest observed log cycle: 2026-05-20 03:17 UTC, signal bar
  2026-05-20 02:00 UTC.
- Open positions: 0.
- Closed positions: 2.
- Closed PnL: net `$-0.530`, WR `0.0%`.
- Both closed trades were `vol_expansion_momo_6h` SHORT paper trades:
  - 2026-05-16: net `-0.426%`, `$-0.213`
  - 2026-05-19: net `-0.635%`, `$-0.317`
- Existing 7-window lab rows show `vol_expansion_momo_6h` is not robust:
  only 3/7 positive windows in
  `btc_multi_strategy_lab_cycle_v2_rows.csv`.

ETF-flow paper:

- State:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- Log:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`
- Last run: 2026-05-16 00:52 UTC.
- Open positions: 0.
- Closed positions: 0.
- Last signal: z `-0.6316`, no action.
- Existing walk-forward result:
  `window=3d`, `threshold=1.5z`, `hold=3d`, `119` signals,
  `4/4` positive chunks, weighted mean signed return `0.00797`,
  verdict `VIABLE`.
- This runner is stale relative to its intended daily 21:30 UTC schedule.

Other local trading workspaces:

- `/home/dell/space/quantum/assets/SOLUSDT/logs/live_f4_signals.log`
  last write: 2026-04-25. Tail is all HOLD. Treat as stale.
- `/home/dell/space/quantum/assets/multi/scripts/live_logs/`
  last live session files: 2026-05-03. `state.json` shows `pos=0`,
  `realized_pnl=0.0`, `last_bar_ts=2026-05-04 03:15:00`. Treat as stale.

## Risk

Capital and exposure are not currently verified from exchange state because no
network/API query was authorized. The latest visible funding balance is stale:
`$19.83` equity and `$19.82` available from 2026-05-18.

Visible paper exposure is flat:

- BTC sleeve paper: 0 open positions.
- ETF-flow paper: 0 open positions.
- Quantum multi live state: `pos=0` in stale local state.

Cost floor remains the governing constraint: Bybit taker fee plus slippage is
about `0.13%` round trip, so intraday strategies need gross edge above `0.15%`
per trade before they deserve more time. BTC sleeve's first two paper closes
are below that bar and negative after costs.

## Decision

Do not restart or promote funding. It stopped cleanly and the repo handoff says
funding threshold tuning is a local optimum.

Do not promote BTC sleeve. It is useful as a paper telemetry feed only, and the
first two closed paper trades both lost after costs. The specific active family
seen in paper, `vol_expansion_momo_6h`, is weak in the existing 7-window lab.

Prioritize ETF-flow paper, because it has the strongest existing validation and
is stale only because cadence is missing.

## Next Action

Next test: restore ETF-flow paper cadence and collect 10 closed paper trades
before any live decision.

Owner: Gutierrez.

Test design:

- Run `scripts/etf_flow_papertrade.py --notify` once per day after the US ETF
  close, around 21:30 UTC.
- Keep notional paper-only at the current `$50` virtual notional.
- Keep frozen params: `flow_window=3d`, `threshold_z=1.5`, `hold=3d`,
  `asset=BTCUSDT`.
- Track open/closed positions in
  `data/etf_flow_papertrade_state.json` and the daily log in
  `data/logs/etf_flow_papertrade.log`.

Stop rule:

- Stop and reject deployment if the first 10 closed paper trades have
  `WR < 50%` or mean net per trade `< +0.30%`.
- Stop and diagnose infrastructure if there are 2 consecutive missed trading
  days after scheduler setup.
- Stop immediately if it requires paid ETF-flow data, live order placement,
  leverage/allocation change, or secrets exposure.

Current blocker:

- Running this now would require public network access and likely Windows
  scheduler/process visibility. That was outside this audit's authority, so I
  did not execute it.
