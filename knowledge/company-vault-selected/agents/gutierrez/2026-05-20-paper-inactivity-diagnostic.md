---
type: agent-report
date: 2026-05-20
owner: Gutierrez
status: closed
decision: paper_observe_and_restore_schedule
evidence: logs_and_state_inspected
next_action: verify_or_restore_etf_daily_task_and_keep_btc_hourly_paper_loop
---

# Paper Inactivity Diagnostic

## Cut

Local command time observed: `2026-05-20 12:30:38 UTC`.

Scope stayed paper-only. No live orders, no funding restart, no leverage/allocation change, no threshold relaxation, no secrets printed.

## Current Status

BTC sleeve paper:

- Status: operationally alive by state/log freshness, but no PID-confirmed process proof.
- Latest state: `data/btc_sleeve_papertrade_state.json`, `last_run=2026-05-20T11:36:20.782436+00:00`.
- Latest log: `data/logs/btc_sleeve_papertrade.log`, latest observed cycle at `2026-05-20 11:36:20 UTC`.
- Expected cadence: hourly loop.
- At the time inspected, latest BTC paper state was about 54 minutes old, inside the expected hourly cadence. Next expected cycle was around `12:36 UTC`.
- Open paper positions: `0`.
- Closed paper positions: `2`.
- Current paper PnL from state: 2 closed, both losers, total net about `-$0.530`.
- Recent no-trade cause: no signal, not infra failure. Last ten logged BTC H1 bars were all `fired=false, opened=false`.

ETF-flow paper:

- Status: not continuously alive; this is designed as a daily runner, not a loop.
- Latest state: `data/etf_flow_papertrade_state.json`, `last_run=2026-05-20T06:50:47.047874+00:00`.
- Latest log: `data/logs/etf_flow_papertrade.log`, latest observed run at `2026-05-20 06:50:47 UTC`.
- Latest ETF signal: `etf_data_date=2026-05-19`, `z=-1.162`, threshold `+/-1.5`, direction `NONE`, fired `false`.
- Prior ETF signal on `2026-05-16`: `z=-0.6316`, direction `NONE`.
- No-trade cause: valid no-signal under frozen threshold, plus likely missing schedule discipline. Repo handoff said Task Scheduler still needed setup for daily `21:30 UTC`; only two ETF signal-log dates exist: `2026-05-16` and `2026-05-20`.

Telegram/bot:

- Not relevant to the no-trade root cause except notification delivery.
- BTC sleeve log shows repeated `Telegram sent`, so notification plumbing worked during BTC paper cycles.
- I did not inspect or operate live Telegram/funding processes after the review-compression order.

Funding/live:

- Not touched.

## Commands And Results Summarized

- Read `/mnt/c/Users/DELL/.codex/skills/gutierrez/SKILL.md`.
- Read `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/AGENTS.md`.
- Ran `python3 /mnt/c/Users/DELL/.codex/skills/gutierrez/scripts/gutierrez_snapshot.py`.
  - Result: no WSL-visible Python processes; BTC snapshot missed the actual repo state path, so I used direct state/log inspection.
- Ran `python3 /mnt/c/Users/DELL/.codex/skills/gutierrez/scripts/gutierrez_control.py status`.
  - Blocked: helper expects `powershell`, which is unavailable in this WSL sandbox (`FileNotFoundError: powershell`).
- Ran WSL `pgrep` for known runners.
  - Result: no useful repo runner PID; output matched the sandbox command wrapper, not a real runner.
- A later `powershell.exe` process query required escalation and was interrupted by the user. Therefore Windows PID-level confirmation remains missing.
- Inspected:
  - `scripts/btc_sleeve_papertrade.py`
  - `scripts/etf_flow_papertrade.py`
  - `data/btc_sleeve_papertrade_state.json`
  - `data/etf_flow_papertrade_state.json`
  - `data/logs/btc_sleeve_papertrade.log`
  - `data/logs/etf_flow_papertrade.log`

## No-Trade Classification

BTC sleeve paper:

- Classification: mostly valid no-signal behavior.
- Evidence: repeated hourly cycles updated raw/cache/features and logged `No signal this H1 bar`; state signal log has `86` entries, latest ten all `fired=false`.
- Not a risk block: no open position and no logged risk rejection in recent cycles.
- Not data failure: raw BTC cache refreshed through `2026-05-20 10:00:00+00:00` in latest inspected cycle, and features were written.
- Not strategy-threshold change: no threshold edits made.
- Concern: paper sleeve has only two trades and both lost. Activity exists, but cadence is sparse because signal families are selective.

ETF-flow paper:

- Classification: valid no-signal under frozen ETF threshold, plus missing/uncertain daily scheduling.
- Evidence: `z=-1.162` on latest run, below `+/-1.5`; prior run `z=-0.6316`; no open/closed ETF paper trades.
- Operational issue: state shows only two daily logs over several days. The repo handoff already said Windows Task Scheduler was not yet created. That is likely why the user sees silence between manual runs.

## Authorized Paper Action Taken

No restart or code patch was completed before the compression order. I did not force trades and did not alter thresholds.

The useful action already observed in the logs is that BTC sleeve hourly paper was running recently and sending Telegram messages. ETF-flow was manually run on `2026-05-20`, but daily scheduling remains the missing operational step.

## Decision

This is not primarily an infra failure for BTC sleeve: BTC paper was recently alive and no-trade is explained by no-signal behavior.

This is partially an operations failure for ETF-flow: the strategy is daily and validly had no signal, but the cadence is not guaranteed unless the scheduled daily runner is installed or a supervised paper loop is started.

Do not loosen strategy thresholds to satisfy activity frustration. That fabricates churn, not edge.

## Next Paper-Only Action

Restore observable paper cadence without forcing trades:

1. Keep BTC sleeve paper hourly loop running; if the next expected BTC log after `12:36 UTC` does not appear, restart only the paper loop.
2. Install or verify the Windows daily scheduled task for ETF-flow paper at `21:30 UTC`, command equivalent:

```powershell
python scripts\etf_flow_papertrade.py --notify
```

3. If Windows task control is unavailable from WSL, run the next ETF-flow check manually after US close and report `z`, direction, and state timestamp.

Next manual paper-only command from repo:

```bash
python3 scripts/etf_flow_papertrade.py --notify
```

Next BTC status command from repo:

```bash
python3 scripts/btc_sleeve_papertrade.py --status
```

## Paths

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/btc_sleeve_papertrade_state.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/btc_sleeve_papertrade.log`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/scripts/btc_sleeve_papertrade.py`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/scripts/etf_flow_papertrade.py`

Changed file paths:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-paper-inactivity-diagnostic.md`
