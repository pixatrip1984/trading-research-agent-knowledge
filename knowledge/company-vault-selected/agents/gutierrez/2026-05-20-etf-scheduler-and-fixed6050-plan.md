---
type: agent-report
date: 2026-05-20
owner: Gutierrez
status: closed
decision: etf_scheduler_restored_fixed6050_plan_drafted_not_run
evidence: Windows scheduler query/create/run, BTC paper PID query, ETF/BTC state logs, Ramirez evaluator, Contreras gates
next_action: verify ETF automatic run on 2026-05-21 and clean duplicate BTC paper loop
---

# ETF Scheduler And fixed6050 Plan

## Result

ETF-flow paper cadence was restored at the scheduler level and manually run once
through the scheduled task. The fixed6050 audit remains a plan only. I did not
run fixed6050 paper/shadow and did not change any existing runner thresholds.

## ETF Scheduler Evidence

Task Scheduler initial state:

- Query: `schtasks.exe /Query /TN "Bybit ETF Flow PaperTrade" /FO LIST /V`
- Result: `El sistema no puede encontrar el archivo especificado.`
- Decision: task was absent.

Task created:

- Task name: `Bybit ETF Flow PaperTrade`
- Schedule: daily at `14:30` Windows local time.
- Action:
  `cmd.exe /c cd /d C:\Users\DELL\Desktop\PYTHON\bybit-limit-order && python scripts\etf_flow_papertrade.py 1>> data\logs\etf_flow_task_stdout.log 2>> data\logs\etf_flow_task_stderr.log`
- No `--notify`; no Telegram secrets touched.
- Creation result: success.

Task verified:

- State: `Listo`, `Habilitado`.
- Last run after manual trigger: `20/05/2026 03:33:21 p. m.`
- Last result: `0`.
- Next scheduled run shown by Windows: `21/05/2026 02:30:00 p. m.`
- Windows timezone: `Pacific Standard Time (Mexico)`.

Clock issue:

- Windows reported `2026-05-20T22:15:05Z` while the executive review context
  used an earlier UTC clock. Because Windows believed today's `14:30` slot had
  already passed, I manually ran the scheduled task once to avoid another missed
  paper cadence day.

Manual scheduled-task run:

- Command: `schtasks.exe /Run /TN "Bybit ETF Flow PaperTrade"`.
- Scheduler last result: `0`.
- Latest ETF state:
  `data/etf_flow_papertrade_state.json`
  `last_run=2026-05-20T22:33:37.301248+00:00`.
- Latest ETF log:
  `data/logs/etf_flow_papertrade.log`
  at `2026-05-20 22:33:37 UTC`.
- Task stdout:
  `data/logs/etf_flow_task_stdout.log`.
- Task stderr:
  `data/logs/etf_flow_task_stderr.log`, inspected tail empty.
- Signal: `etf_date=2026-05-19`, `z=-1.162`, threshold `+/-1.5`,
  direction `NONE`, fired `false`.
- Open ETF paper positions: `0`.
- Closed ETF paper positions: `0`.

## BTC Paper Process Evidence

BTC paper process proof was obtained:

- `PID 13052`, `python.exe`,
  `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`
- `PID 10008`, `python.exe`,
  `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`

BTC state/log passed cadence:

- `data/btc_sleeve_papertrade_state.json`
  `last_run=2026-05-20T21:38:30.120296+00:00`.
- Latest signal bar: `2026-05-20T20:00:00+00:00`.
- Current counts: `open=0`, `closed=2`, `signals=96`.
- Latest result: `fired=false`, `opened=false`.

Operational risk:

- Two BTC paper loops are running. I did not kill either because the BTC cadence
  gate passed and the directive only required restart if the cycle was missed.
  This should be narrowed to one process in a controlled maintenance action.

## fixed6050 Shadow Audit Plan

Status: plan only. Not run.

Source evidence:

- Ramirez evaluator:
  `/home/dell/space/company-vault/agents/ramirez/2026-05-20-fixed6050-threshold-evaluator.md`
- Contreras gates:
  `/home/dell/space/company-vault/agents/contreras/2026-05-20-second-cycle-final-audit.md`
- Checkpoint:
  `/home/dell/space/quantum/assets/multi/checkpoints/v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt`
- Ramirez artifacts:
  `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.csv`
  and `.md`

Frozen candidate:

- BUY threshold: `B>=0.600`
- SELL threshold: `S>=0.475`
- No threshold tuning after seeing paper/shadow results.

Ramirez local evaluator result:

- TEST: `242` trades, `53.72%` WR, `+308.58` PnL, PF `1.34`.
- RECENT: `30` trades, `46.67%` WR, `+69.77` PnL, PF `2.03`.

### Seven Contreras Gates

1. Operational cadence gate:
   BTC paper cadence is verified after the `12:36 UTC` checkpoint. ETF-flow
   scheduler is created and a post-close scheduled-task run completed with
   result `0`. Gate is operationally satisfied for planning.

2. Isolation gate:
   fixed6050 audit must write only to a new isolated artifact directory, proposed:
   `/home/dell/space/quantum/assets/multi/research/fixed6050_shadow_20260520/`.
   No edits to live runners, live thresholds, funding scripts, or production
   state files.

3. Frozen config gate:
   Use only checkpoint
   `v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt`,
   thresholds `B>=0.600`, `S>=0.475`, and named input data/source. Any alternate
   threshold is a new Ramirez/Contreras cycle.

4. Cost gate:
   Report gross and net results separately. Net results must include realistic
   fees/slippage/cost floor; intraday gross edge below the Bybit cost floor
   is not acceptable evidence.

5. Activity gate:
   Report trades/day, zero-trade periods, rejected/blocked actions, missing
   data, BUY/SELL side balance, and session freshness. Sparse activity must be
   explained as no-signal, data issue, risk block, or over-filtering.

6. Risk gate:
   Before first run, document paper notional, max concurrent paper positions,
   open paper exposure, stop path, and kill switch. No live exchange order path
   may be imported or called.

7. Stop rule:
   Stop if RECENT-like paper/shadow activity falls below 10 trades over an
   equivalent 60-day window, net PnL turns negative after costs, side dominance
   is unacceptable, session freshness fails, or any live-capital path is touched.

## Proposed Audit Shape

Smallest safe first step:

- Build or run only a shadow/paper wrapper that reads scores/signals and writes
  isolated artifacts.
- Do not modify `live_multisymbol_signal.py`.
- Do not alter the current BTC sleeve or ETF-flow paper runners.
- Do not send Telegram notifications unless separately authorized.

Proposed artifacts:

- `fixed6050_shadow_20260520/session.json`
- `fixed6050_shadow_20260520/events.jsonl`
- `fixed6050_shadow_20260520/signals.csv`
- `fixed6050_shadow_20260520/summary.md`

Required report fields:

- checkpoint path
- thresholds
- data/source window
- cost assumptions
- actions by side
- trades/day
- zero-trade spans
- net PnL after costs
- open paper exposure
- kill/continue decision

## Decision

ETF-flow cadence is restored enough to continue paper observation. BTC paper is
alive, but duplicate loops need cleanup.

fixed6050 is approved only as a future isolated shadow/paper audit plan. It was
not run in this cycle and must not run until the isolated artifact path, risk
parameters, cost model, and kill switch are explicitly set.

## Next Deadlines

- Verify ETF automatic scheduled run: `2026-05-21T21:45:00Z`.
- Clean BTC duplicate loop: next operations review before leaving it unattended
  long-term.
- fixed6050: no run until Contreras accepts the isolation/risk/cost setup.

Changed file paths:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-paper-cadence-reliability.md`
- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-etf-scheduler-and-fixed6050-plan.md`
