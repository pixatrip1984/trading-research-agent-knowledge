---
type: agent-report
date: 2026-05-20
owner: Gutierrez
status: final_with_windows_interop_blocker
decision: btc_and_etf_paper_fresh_by_state_logs_cleanup_deferred_until_fresh_windows_pid_proof
evidence: local_state_logs_cache_and_scheduler_history
next_action: obtain_windows_pid_scheduler_proof_then_clean_duplicate_btc_loop_or_run_gated_fixed6050_shadow_audit
---

# Operative Strategy Freshness Ledger

Partial report written at observed WSL UTC `2026-05-21T00:15:22Z`.

Scope stayed in `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order`. Authority stayed paper-only. No live orders, no funding restart, no leverage/allocation change, no paid compute, no threshold relaxation, and no secrets are reproduced here.

## BTC Sleeve Paper

- Strategy path: `scripts/btc_sleeve_papertrade.py`
- State path: `data/btc_sleeve_papertrade_state.json`
- Log path: `data/logs/btc_sleeve_papertrade.log`
- Latest observed state timestamp: `2026-05-20T23:38:41.731504+00:00`
- Latest observed log timestamp: `2026-05-20 23:38:42 UTC`
- Latest BTC raw data timestamp: `2026-05-20T22:00:00+00:00`
- Latest BTC feature timestamp: `2026-05-20T22:00:00+00:00`
- Latest signal timestamp: `2026-05-20T22:00:00+00:00`
- Paper positions: `open=0`, `closed=2`
- Signal count in state: `98`
- Recent signal count: last 10 signals all `fired=false`, `opened=false`
- Aggregate observed counts: `no_signal=91`, `fired=7`, `opened=2`, `rejected_or_not_opened=5`
- Current PID/process proof: not freshly obtained in this block. Last available Windows proof from the previous cadence cycle showed duplicate BTC paper loops at PIDs `13052` and `10008`, both running `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`. A fresh Windows process query failed from WSL with `UtilBindVsockAnyPort:307: socket failed 1`; the escalation retry was interrupted before output returned.
- Duplicate-loop status: duplicate-process risk remains unresolved. I did not kill either process because preserving one owner and verifying a post-cleanup state/log cycle could not be completed before this partial deadline.
- Freshness verdict: fresh by local state/log/cache as of the 23:38Z loop; no fresh PID proof in this block.
- No-trade cause: fresh no-signal behavior, with duplicate-process risk as an operational hygiene issue. Latest bars failed configured signal filters; there is no evidence here of live capital blockage, funding issue, or missing BTC data.
- Action decision: keep paper running; do not change thresholds. Next safe cleanup, after selecting a single owner PID, is to stop only the extra BTC paper PID and verify the next hourly state/log update.

Paste-ready cleanup pattern, after confirming current PIDs in Windows PowerShell:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'btc_sleeve_papertrade.py --loop' } |
  Select-Object ProcessId,CreationDate,CommandLine

# Stop only the duplicate PID after choosing the owner to preserve.
Stop-Process -Id <duplicate_pid>
```

## ETF-Flow Paper

- Strategy path: `scripts/etf_flow_papertrade.py`
- State path: `data/etf_flow_papertrade_state.json`
- Log path: `data/logs/etf_flow_papertrade.log`
- Scheduler task: `Bybit ETF Flow PaperTrade`
- Scheduler state: last verified in the prior cadence cycle as existing, enabled/ready, actioning `python scripts\etf_flow_papertrade.py` with stdout/stderr logs under `data\logs`. Fresh `schtasks` and `cmd.exe` queries in this block failed from WSL with `UtilBindVsockAnyPort:307: socket failed 1`; escalation retry was interrupted before output returned.
- Latest observed state timestamp: `2026-05-20T22:33:37.301248+00:00`
- Latest observed log timestamp: `2026-05-20 22:33:37 UTC`
- Latest task stdout timestamp: `2026-05-20 22:33:37 UTC`
- Latest task stderr status: empty in inspected tail
- Latest ETF signal run date: `2026-05-20`
- Latest ETF data date: `2026-05-19`
- Latest ETF signal: `z=-1.162`, threshold `+/-1.5`, direction `NONE`, `fired=false`
- Paper positions: `open=0`, `closed=0`
- Signal count in state: `2`
- Aggregate observed counts: `no_signal=2`, `fired=0`, `opened=0`, `rejected=0`
- Next automatic run time: expected `2026-05-21T21:30:00Z` / `2026-05-21 14:30 America/Tijuana`, assuming the previously verified Windows Task Scheduler entry remains enabled.
- Freshness verdict: fresh by daily ETF cadence after the manual scheduled-task run at 22:33Z; scheduler still needs fresh process-level verification.
- No-trade cause: fresh no-signal behavior. The ETF z-score did not cross the configured entry threshold; no evidence of rejected paper order or missing ETF data in the observed run.
- Action decision: keep scheduled. Do not run multiple daily ETF entries to fabricate activity. Refresh Task Scheduler proof before the 01:00Z review block.

## fixed6050 Shadow Candidate

- Candidate source: Ramirez/Contreras fixed6050 shadow plan, candidate thresholds `B>=0.600`, `S>=0.475`.
- Status: planned, not running, not scheduled, not an operative paper runner in this repo.
- Repo search result: no `fixed6050` or `shadow` files found in `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order` after excluding `.git`, `.venv`, replay cache, and replay outputs.
- Isolated shadow directory: `/home/dell/space/quantum/assets/multi/research/fixed6050_shadow_20260520/` does not exist.
- Existing lab artifacts outside this repo: threshold sweep CSV exists at `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.csv`; checkpoint exists at `/home/dell/space/quantum/assets/multi/checkpoints/v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt`.
- Latest state/log/data/signal timestamp: none under this repo because no fixed6050 shadow runner has been initialized here.
- Paper positions: none.
- No-trade cause: not actually operative; blocked pending isolated shadow inputs and Contreras gate satisfaction.
- Action decision: shadow audit only after the seven Contreras gates are satisfied. Do not run, schedule, or promote before the gate evidence exists.
- Remaining before paper/shadow run: identify source data path, create isolated input manifest/output directory, prove no live-order path, define CPU-only command, define success/stop metrics, and get Contreras gate clearance.

## Other Strategies Discovered So Far

Refined repo search found only two paper-trade runner scripts:

- `scripts/btc_sleeve_papertrade.py`
- `scripts/etf_flow_papertrade.py`

Other files found so far are research, backtest, live-capable, or manual tools, not active scheduled paper runners:

- `scripts/btc_multi_strategy_lab.py`: research/backtest lab; status manual/incomplete for operations; not running or scheduled as paper.
- `scripts/dynamic_grid_*.py`: grid research/backtest tooling; status manual/research; not verified as operative paper.
- `scripts/hamiltonian_*.py`: replay/research tooling; status manual/research; not verified as operative paper.
- `scripts/liq_cascade_*.py`: liquidation cascade research/backtest tooling; status manual/research; not verified as operative paper.
- `scripts/stat_arb_pairs_v1.py`: research/backtest tooling; status manual/research; not verified as operative paper.
- `telegram_bot.py` and `run_bot.bat`: live-capable Telegram/funding runtime; status out of scope for paper strategy restoration because live capital and funding restart are explicitly forbidden.
- `monitor.py`: position monitor/Telegram notifier; status not a paper strategy.
- `.claude/scheduled_tasks.lock`: Claude lock artifact with PID `7940`; not an operative paper strategy and not a Windows Task Scheduler proof.
- Funding-rate contrarian: live-capable strategy documented in `AGENTS.md`; status blocked for this directive. No restart, no live action.

## Updates Already Done

- No strategy thresholds were changed.
- No live orders, funding restart, leverage/allocation change, or paid compute were touched.
- BTC local state/log/cache were inspected and classified as fresh no-signal, with unresolved duplicate-loop risk.
- ETF local state/log/cache were inspected and classified as fresh no-signal after the last observed scheduled/manual run.
- ETF task stdout/stderr logs were inspected locally; stdout confirms the 22:33Z paper run and stderr tail is empty.
- Refined repo search found no additional operative/scheduled paper runners beyond BTC sleeve and ETF-flow.
- Confirmed fixed6050 is not initialized as a shadow runner in this repo and the proposed isolated shadow output directory does not exist.
- No duplicate BTC process was killed because current Windows PID proof and post-cleanup verification were not available inside this partial block.
- No fixed6050 shadow run was started.

## Remaining By 2026-05-21 01:00 UTC

- Refresh Windows process proof for BTC paper and classify whether duplicate PIDs still exist.
- Refresh Windows Task Scheduler proof for `Bybit ETF Flow PaperTrade`.
- If duplicate BTC PIDs still exist, either preserve one owner and stop only the duplicate with verification plan, or leave exact cleanup command and risk note if verification cannot be completed safely.
- Complete the other-strategy ledger by checking for any additional scheduled tasks, batch files, or runner docs that imply intended paper operation.
- Append final current status to this report before the 01:00Z review.

## Final Section Before 2026-05-21 01:00 UTC

Final section written after fresh WSL UTC check `2026-05-21T00:21:14Z`.

### 1. Fresh Windows PID Proof

Fresh Windows PID proof was not obtainable from this shell.

Attempted command:

```bash
timeout 10s /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $PSItem.CommandLine -match "btc_sleeve_papertrade|etf_flow_papertrade" } | Select-Object ProcessId,Name,CreationDate,CommandLine | ConvertTo-Json -Depth 3'
```

Result:

```text
<3>WSL (8 - ) ERROR: UtilBindVsockAnyPort:307: socket failed 1
```

Decision: current BTC runner liveness is supported by local state/log updates, not fresh Windows PID proof. Last available Windows PID proof remains the prior cadence-cycle evidence of two BTC paper loops, PIDs `13052` and `10008`, but I am treating those as stale until Windows can be queried again.

### 2. Fresh Task Scheduler Proof

Fresh Task Scheduler proof was not obtainable from this shell.

Attempted command:

```bash
timeout 10s /mnt/c/Windows/System32/schtasks.exe /Query /TN "Bybit ETF Flow PaperTrade" /FO LIST /V
```

Result:

```text
<3>WSL (8 - ) ERROR: UtilBindVsockAnyPort:307: socket failed 1
```

Decision: ETF-flow scheduler state is supported by the prior successful creation/verification report plus local task stdout from the 22:33Z paper run, not by a fresh scheduler query in this block.

### 3. Duplicate BTC Loop Decision

Cleanup deferred.

Reason: previous evidence showed duplicate BTC paper loops, but fresh Windows PID proof is blocked. Stopping stale PIDs from a prior report could kill the wrong process or leave no owner. I did not stop or restart any paper runner.

Safe cleanup command, to run only from Windows PowerShell after fresh listing confirms the current duplicate:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'btc_sleeve_papertrade.py --loop' } |
  Select-Object ProcessId,CreationDate,CommandLine |
  Format-Table -AutoSize

# Preserve the newest/known owner process, then stop only the duplicate PID.
Stop-Process -Id <duplicate_pid>
```

Verification after cleanup:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'btc_sleeve_papertrade.py --loop' } |
  Select-Object ProcessId,CreationDate,CommandLine
```

Then verify the next hourly paper cycle by checking:

```bash
python3 - <<'PY'
import json
from pathlib import Path
d = json.loads(Path("data/btc_sleeve_papertrade_state.json").read_text())
print(d.get("last_run"))
print("open", len(d.get("open_positions", [])), "closed", len(d.get("closed_positions", [])), "signals", len(d.get("signal_log", [])))
PY
tail -20 data/logs/btc_sleeve_papertrade.log
```

### 4. Final Operative List

Active paper runners:

- BTC sleeve paper: `scripts/btc_sleeve_papertrade.py`; status fresh by local state/log/cache, duplicate-loop risk unresolved by fresh PID proof, action `keep` until cleanup can be verified.
- ETF-flow paper: `scripts/etf_flow_papertrade.py`; status fresh by 22:33Z state/log/task stdout, scheduled by prior verified Task Scheduler creation, action `keep scheduled`.

Planned/blocked paper or shadow:

- fixed6050 shadow candidate: status planned, not running, not scheduled, no isolated shadow directory created, not in this repo. Existing external lab artifacts are the checkpoint and threshold sweep only. Action `shadow audit` only after Contreras gates are satisfied.

Research-only/manual scripts:

- `scripts/btc_multi_strategy_lab.py`
- `scripts/dynamic_grid_lab.py`, `scripts/dynamic_grid_iterate_v2.py`, `scripts/dynamic_grid_iterate_v3.py`
- `scripts/etf_flow_v1.py`, `scripts/etf_flow_v2_walkforward.py`, `scripts/etf_flow_v3_multi_asset.py`
- `scripts/funding_v32_freq.py`, `scripts/funding_v33_ema_buffer.py`, `scripts/funding_v35_btc_corr.py`, `scripts/funding_v36_execution_cost.py`
- `scripts/hamiltonian_*.py`
- `scripts/liq_cascade_v1.py`, `scripts/liq_cascade_v2_sweep.py`
- `scripts/param_sweep_10sym.py`, `scripts/param_sweep_eso_v2.py`
- `scripts/polymarket_*.py`
- `scripts/replay_autotune.py`, `scripts/replay_matrix.py`
- `scripts/stat_arb_pairs_v1.py`

Stopped/blocked live or funding paths under this directive:

- `telegram_bot.py`: live-capable Telegram/funding runtime; not touched.
- `run_bot.bat`: starts `telegram_bot.py`; not touched.
- `monitor.py`: monitor/notifier path; not a paper strategy and not touched.
- `src/services/funding_rate_live.py`: funding live glue; blocked because funding restart and live capital are forbidden.

### 5. Next Legitimate Activity Action

The next action that can plausibly create legitimate paper/shadow activity without threshold relaxation is to convert the fixed6050 plan into an isolated shadow audit, not to weaken BTC or ETF thresholds.

Allowed next step:

- Create a separate fixed6050 shadow artifact directory and manifest only after confirming Contreras gates: frozen `B>=0.600`, `S>=0.475`, fixed checkpoint, fixed dataset, explicit cost accounting, open exposure/kill switch, and no live-order path.

Not allowed:

- Lower BTC sleeve thresholds to force an hourly trade.
- Lower ETF-flow `z` threshold to force a daily paper entry.
- Restart funding or live Telegram trading.
- Use stale Windows PIDs for duplicate cleanup.

Final no-trade classification:

- BTC sleeve paper: fresh no-signal behavior, plus unresolved duplicate-process risk.
- ETF-flow paper: fresh no-signal behavior; scheduler proof fresh query blocked by WSL interop but prior task and 22:33Z stdout evidence exist.
- fixed6050: not actually operative yet; blocked until isolated shadow audit gates are complete.
- Other scripts: research-only/manual, not evidence of missed operative paper trades.
