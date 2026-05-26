---
type: agent-report
date: 2026-05-20
owner: Gutierrez
status: blocked
decision: btc_cadence_verified_by_logs_scheduler_unverified
evidence: state_and_logs_verified_windows_query_interrupted
next_action: run_windows_query_then_create_etf_task_if_absent
---

# Paper Cadence Reliability

## Cut

UTC check time from WSL: `2026-05-20T12:44:04Z`.

Scope stayed inside `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order`. No live orders, no funding restart, no leverage/allocation change, no paid compute, no strategy threshold changes, no secrets printed.

## BTC Paper Cadence

BTC sleeve paper cadence is verified by state/log evidence.

- Latest BTC paper state file: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/btc_sleeve_papertrade_state.json`
- Latest observed `last_run`: `2026-05-20T12:36:28.016222+00:00`
- Latest observed log cycle: `2026-05-20 12:36:28 UTC`
- Latest observed Telegram line: `2026-05-20 12:36:29 UTC` with `Telegram sent`
- Latest signal bar processed: `2026-05-20T11:00:00+00:00`
- Current paper positions: `open=0`, `closed=2`
- Signal count in state: `87`
- Latest signal result: `fired=false`, `opened=false`, close `77351.2`, reason class `no signal this H1 bar`

The required post-`2026-05-20T12:36Z` cycle did happen. It updated raw BTC cache, wrote feature cache, wrote state, logged a no-signal decision, and sent notification.

Next expected BTC cycle:

- Due around `2026-05-20T13:36:28Z`.
- Verification deadline: `2026-05-20T13:45:00Z`.
- Pass condition: `data/btc_sleeve_papertrade_state.json` `last_run >= 2026-05-20T13:36:00Z` and a matching line in `data/logs/btc_sleeve_papertrade.log`.

Paste-ready BTC check:

```bash
python3 - <<'PY'
import json
from pathlib import Path
p = Path("data/btc_sleeve_papertrade_state.json")
d = json.loads(p.read_text())
print("last_run", d.get("last_run"))
print("open", len(d.get("open_positions", [])))
print("closed", len(d.get("closed_positions", [])))
print("signals", len(d.get("signal_log", [])))
print("last_signal", d.get("signal_log", [])[-1] if d.get("signal_log") else None)
PY
tail -20 data/logs/btc_sleeve_papertrade.log
```

## BTC PID Proof

PID proof was not obtained.

Exact blockers:

- `python3 /mnt/c/Users/DELL/.codex/skills/gutierrez/scripts/gutierrez_control.py status` failed because the helper calls `powershell`, which is not available in this WSL environment: `FileNotFoundError: [Errno 2] No such file or directory: 'powershell'`.
- WSL `pgrep` did not provide a trustworthy Windows PID; it only saw the sandbox wrapper/command context.
- A Windows `powershell.exe` query was attempted with escalation, but the user interrupted it before any output returned. Therefore I cannot claim PID proof.

Paste-ready PID query for Windows PowerShell:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'btc_sleeve_papertrade|etf_flow_papertrade' } |
  Select-Object ProcessId,Name,CreationDate,CommandLine |
  Format-List
```

## ETF-Flow Scheduler

Task Scheduler state was not verified.

Exact blocker:

- The escalated Windows command intended to query Task Scheduler and create the paper-only task if absent was interrupted by the user after running without returning output. It produced no confirmed result.
- Because that interrupted command included a create-if-absent branch, I do not assert whether the task exists or was created. Treat scheduler state as `unverified` until the explicit query below is run.

Latest ETF-flow paper evidence from state/log:

- State file: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- Latest `last_run`: `2026-05-20T06:50:47.047874+00:00`
- Latest log signal: `2026-05-20 06:50:47 UTC`
- Latest ETF data date: `2026-05-19`
- Latest signal: `z=-1.162`, threshold `+/-1.5`, direction `NONE`, fired `false`
- ETF state contains only two signal dates: `2026-05-16` and `2026-05-20`; that still points to missing or unreliable daily scheduling.

Paste-ready query-only command:

```powershell
schtasks.exe /Query /TN "Bybit ETF Flow PaperTrade" /FO LIST /V
```

Paste-ready create command if absent:

```powershell
$Repo = "C:\Users\DELL\Desktop\PYTHON\bybit-limit-order"
$TaskName = "Bybit ETF Flow PaperTrade"
$TaskRun = "cmd.exe /c cd /d `"$Repo`" && python scripts\etf_flow_papertrade.py >> data\logs\etf_flow_task_stdout.log 2>> data\logs\etf_flow_task_stderr.log"
schtasks.exe /Create /TN $TaskName /SC DAILY /ST 14:30 /TR $TaskRun /F
```

Note: `14:30` local America/Tijuana equals `21:30 UTC` on `2026-05-20`.

Paste-ready verify-after-create command:

```powershell
schtasks.exe /Query /TN "Bybit ETF Flow PaperTrade" /FO LIST /V
```

## Runner Changes

- No BTC paper runner restart was completed.
- No ETF paper runner restart was completed.
- No strategy thresholds were changed.
- No code files in the trading repo were edited.
- No live/funding process was touched.
- Task Scheduler change is unconfirmed because the Windows command was interrupted before output. Verify with the query-only command above before assuming task state.

## Decision

BTC paper cadence is reliable by direct log/state evidence as of `12:36Z`. The quiet behavior is no-signal behavior, not an observed BTC paper infra failure.

ETF-flow cadence is the unresolved operational gap. Signal logic is quiet because `z=-1.162` did not reach the frozen `+/-1.5` threshold, but scheduling reliability is unproven and likely incomplete.

## Next Deadline

- BTC cadence check deadline: `2026-05-20T13:45:00Z`.
- ETF scheduler check/create deadline: before `2026-05-20T21:30:00Z`.
- ETF first scheduled-run verification deadline: `2026-05-20T21:45:00Z`.

Changed file paths:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-paper-cadence-reliability.md`

---

## Standing Directive Update - 2026-05-20

UTC check time from WSL after the cadence gate work: `2026-05-20T22:34:21Z`.

### BTC 13:45 Gate

BTC paper passed the cadence gate.

- Required check: verify update after expected `2026-05-20T13:36Z` cycle.
- Latest observed state: `data/btc_sleeve_papertrade_state.json`
  `last_run=2026-05-20T21:38:30.120296+00:00`.
- Latest observed signal bar: `2026-05-20T20:00:00+00:00`.
- Latest state counts: `open=0`, `closed=2`, `signals=96`.
- Latest result: `fired=false`, `opened=false`, close `77679.6`.
- Decision: no BTC restart needed. This is no-signal behavior, not a missed
  cycle.

BTC PID proof was obtained through corrected Windows PowerShell query:

- `PID 13052`, `python.exe`,
  `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`
- `PID 10008`, `python.exe`,
  `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`

Operational note: there are two BTC paper loop processes. I did not terminate
either in this cycle because the requested restart condition was not met and the
cadence gate passed. This should be cleaned in a controlled paper-runner
maintenance step so only one hourly loop owns the state/log cadence.

### ETF Scheduler Gate

ETF-flow Task Scheduler was absent, then restored.

Initial query:

- Command: `schtasks.exe /Query /TN "Bybit ETF Flow PaperTrade" /FO LIST /V`
- Result: `El sistema no puede encontrar el archivo especificado.`
- Classification: task absent.

Created scheduled task:

- Task name: `Bybit ETF Flow PaperTrade`
- Schedule: daily at `14:30` Windows local time.
- Action:
  `cmd.exe /c cd /d C:\Users\DELL\Desktop\PYTHON\bybit-limit-order && python scripts\etf_flow_papertrade.py 1>> data\logs\etf_flow_task_stdout.log 2>> data\logs\etf_flow_task_stderr.log`
- No `--notify`, no secrets, no live orders.
- Creation result: `Correcto: se creo correctamente la tarea programada`.

Post-create verification:

- Task state: `Listo`, `Habilitado`.
- Last run after manual trigger: `20/05/2026 03:33:21 p. m.`
- Last result: `0`.
- Next scheduled run: `21/05/2026 02:30:00 p. m.`

Clock note:

- Windows timezone: `Pacific Standard Time (Mexico)`.
- Windows PowerShell reported `2026-05-20T15:15:05 local` and
  `2026-05-20T22:15:05Z`, while WSL/user review time earlier was materially
  different. Because Windows Task Scheduler believed the `14:30` slot had
  already passed today, the created task's next automatic run was tomorrow.
- To avoid missing today's paper cadence, I manually triggered the scheduled
  task once.

Manual ETF scheduled-task run:

- Command: `schtasks.exe /Run /TN "Bybit ETF Flow PaperTrade"`.
- Result: `CORRECTO: se ha intentado ejecutar la tarea programada`.
- Scheduler verification after run: last result `0`.
- Latest ETF state:
  `data/etf_flow_papertrade_state.json`
  `last_run=2026-05-20T22:33:37.301248+00:00`.
- Latest ETF log:
  `data/logs/etf_flow_papertrade.log`
  at `2026-05-20 22:33:37 UTC`.
- Task stdout log:
  `data/logs/etf_flow_task_stdout.log`
  contains the same paper run.
- Task stderr log:
  `data/logs/etf_flow_task_stderr.log`
  empty in the inspected tail.
- Signal: `etf_date=2026-05-19`, `z=-1.162`, threshold `+/-1.5`,
  direction `NONE`, fired `false`.

### Runner Changes In This Update

- Created paper-only ETF scheduled task.
- Manually ran the ETF scheduled task once because Windows clock showed today's
  scheduled slot had already passed.
- Did not restart BTC paper.
- Did not stop duplicate BTC paper PIDs.
- Did not change thresholds.
- Did not touch live capital, funding, leverage, allocation, paid compute, or
  secrets.

### Next Check Deadlines

- BTC duplicate-process cleanup decision: next Gutierrez/Montoya operations
  review; recommended before the next long unattended period.
- BTC next cadence check: after the next expected hourly state/log update.
- ETF next automatic scheduled run check: `2026-05-21T21:45:00Z`, accounting
  for Windows local scheduling at `14:30`.
