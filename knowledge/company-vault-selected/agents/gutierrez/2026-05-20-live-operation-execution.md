---
type: agent-report
date: 2026-05-20
owner: Gutierrez
status: blocked
decision: blocked_by_bybit_dns_network_no_live_order
evidence: live_status_command_failed_to_resolve_api_bybit_com
next_action: run_live_status_with_working_network_then_start_controlled_funding_runner_only_if_signal_valid
---

# Live Operation Execution

Cut: `2026-05-21T00:49Z` from `run_funding.py --status`.

Scope: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order`.

User authorized live operation, but no live order was placed. Secrets omitted.

## Outcome

`BLOCKED`

Exact blocker: the live Bybit status path cannot resolve `api.bybit.com` from this environment, so current real balance, open positions, market data, and signal state cannot be verified safely.

Observed error class:

```text
NameResolutionError: Failed to resolve 'api.bybit.com'
```

## Account Snapshot

Fresh account snapshot: blocked.

- Equity: unavailable in current live check.
- Available balance: unavailable in current live check.
- Open positions: unavailable in current live check.
- Secrets/API keys: not printed.

Last historical funding log evidence, not current account truth:

- Log: `data/logs/funding_live_20260515_233354.log`
- Last balance line in that log: equity `$19.83`, available `$19.82` at `2026-05-18 03:05:53`
- Last engine stop: `2026-05-18 03:08:24`
- Historical result: `Trades: 1 colocados, 1 ejecutados, PnL: $-0.5297`

I am not treating that historical balance as current capital.

## Approved Live Strategy / Config

Approved live path from repo docs:

- Entry point: `run_funding.py`
- Engine: `src/services/funding_rate_live.py`
- Telegram/live runtime: `telegram_bot.py`
- Strategy: Funding-rate contrarian H4 / Bybit PP-AAA active v3, with existing Hamiltonian BTC/SOL/ETH modules inside the live engine.
- Config source: `data/replay/bybit_production_model.json` when present, fallback active v3 in `FundingRateLive`.
- Core gates documented in repo: P60 funding percentile, EMA gate, volatility/risk gates, existing max-position and sizing logic.

No leverage increase, allocation change, threshold relaxation, or live-order-path edit was made.

## Live Runner Status / Owner Process

Fresh Windows owner-process proof: blocked from this shell.

- Skill wrapper `gutierrez_control.py status` failed because `powershell` is not available in this WSL environment.
- Direct Windows interop commands previously failed with `UtilBindVsockAnyPort:307: socket failed 1`.
- Local WSL `pgrep` did not show a trustworthy live funding owner process; it only saw the sandbox command context.

Historical funding log shows the live funding engine stopped on `2026-05-18 03:08:24`. I did not start a new live owner process because account, open positions, and signal verification are blocked.

## Current Signal Decision

Fresh live signal decision: blocked.

Command run:

```bash
timeout 90s python3 run_funding.py --status
```

Result summary:

- Bybit server time check failed: DNS resolution failure for `api.bybit.com`.
- Wallet balance check failed: DNS resolution failure for `api.bybit.com`.
- All funding symbols failed market-data fetch for the same DNS reason.
- BTC Hamiltonian status failed market-data fetch for the same DNS reason.

Therefore the current signal state is not `NO_LIVE_SIGNAL`; it is `BLOCKED` because live data and account state are unavailable.

## Execution

No live order was submitted.

Reason: the controlled live path requires current account balance, current open positions, and a valid live signal. All three were blocked by Bybit DNS/network failure. Executing without those checks would bypass risk controls.

## Safe Paste-Ready Next Command

Run this only from an environment where Bybit DNS/network works and secrets are already configured; it performs status only and does not place orders:

```bash
cd /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order
timeout 90s python3 run_funding.py --status
```

If that returns real balance, open-position visibility, and a valid signal, then start the controlled live path with the existing config:

```bash
cd /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order
python3 /mnt/c/Users/DELL/.codex/skills/gutierrez/scripts/gutierrez_control.py --repo /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order start-funding
```

Stop path:

```bash
cd /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order
python3 /mnt/c/Users/DELL/.codex/skills/gutierrez/scripts/gutierrez_control.py --repo /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order stop-funding
```

Operational decision: live operation is authorized but blocked until Bybit network resolution and process ownership checks are available. No threshold relaxation, no leverage increase, no funding runner start, and no live order happened in this block.

## Network Recovery Attempt

Cut: `2026-05-21T01:10Z-01:55Z`.

Outcome: `FILL`

### Network Root Cause

The original blocker was not a Bybit outage and not credentials.

- Sandbox WSL DNS/HTTPS check failed: `curl: (6) Could not resolve host: api.bybit.com`.
- Outside sandbox, public Bybit HTTPS worked: `HTTP/2 200` from `https://api.bybit.com/v5/market/time`.
- Windows PowerShell interop worked when run outside sandbox/escalated.
- Root cause class: sandbox/WSL network restriction plus non-escalated Windows interop restriction.

### Account / Position Snapshot Before Execution

Read-only account check before live start:

- `testnet=False`
- Wallet retCode: `0`
- Equity: `19.82717527 USDT`
- Available: `19.81123422 USDT`
- Open positions: `0`

### Owner Process Before Execution

Fresh Windows process query found no active `run_funding.py`, `telegram_bot.py`, or `funding_rate_live` owner process before live start.

It did show the unrelated BTC paper duplicate loops:

- PID `13052`: `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`
- PID `10008`: `scripts\btc_sleeve_papertrade.py --loop --interval-min 60 --notify --notify-all`

I did not touch BTC paper loops during live execution.

### Live Signal

Controlled read-only status command:

```bash
timeout 120s python3 run_funding.py --status
```

Balance in status:

- Equity: `$19.83`
- Available: `$19.81`

Funding symbols:

- No funding-alt entry was valid.
- Closest funding case: `SIGNUSDT`, funding `-0.000231`, threshold `0.000183`, ratio `1.26x`, blocked by EMA (`BUY blocked EMA -0.9%`).

Valid live signal:

- Source: BTC Hamiltonian H1 inside `src/services/funding_rate_live.py`
- Symbol: `BTCUSDT`
- Side: `Sell`
- Values: `z=+1.720`, `al=1.012`, `curv=13.798`, `eff=0.309`
- Gate result: all OK.

### Execution

Started controlled live path:

```bash
C:\Users\DELL\Desktop\PYTHON\bybit-limit-order\.venv\Scripts\python.exe C:\Users\DELL\.codex\skills\gutierrez\scripts\gutierrez_control.py --repo C:\Users\DELL\Desktop\PYTHON\bybit-limit-order start-funding
```

First start:

- Started PID: `16156`
- Signal logged: `Sell BTCUSDT @ ~78013.0000`
- TP: `77334.2`
- SL: `78776.7`
- Qty: `0.001`
- Capital reserved: `$7.80`
- Exchange execution logged: `BTCUSDT Sell EJECUTADO`
- Order id: redacted here; full id remains only in local log.

Then the runner crashed after the fill due Windows `cp1252` encoding errors while printing/logging Unicode status text. The order had already filled before the crash.

### Operational Bug Fix And Recovery

Narrow patches applied to recover supervision without changing strategy thresholds, allocation, leverage, or order logic:

- `run_funding.py`: reconfigure stdout/stderr to UTF-8 with replacement errors before logging/printing, preventing Windows `cp1252` crash.
- `src/services/funding_rate_live.py`: `_sync_existing_positions()` now checks funding symbols plus `BTCUSDT` and quantum-alt symbols, so restart detects an existing BTC Hamiltonian position and does not duplicate it.

Verification:

- `run_funding.py` AST parse: OK.
- `src/services/funding_rate_live.py` AST parse: OK.
- `py_compile` was not usable in this sandbox because it attempted to write `__pycache__` and hit read-only filesystem.

Recovered live runner:

- Started PID: `6644`
- Child process: `31808`
- Command: `run_funding.py --log-file data\logs\funding_live_20260520_185426.log`
- Owner interpretation: one live owner tree, parent `6644` with child `31808`.
- Recovery log detected existing position: `Sell BTCUSDT qty=0.001 entry=78014.2000`
- Recovery initial cycle: `0 señales | pos=1/4`; no duplicate BTC order.

### Current Post-Recovery Snapshot

Read-only account/position check after recovery:

- Wallet retCode: `0`
- Equity: `19.97796746 USDT`
- Available: `12.13812519 USDT`
- Open position: `BTCUSDT`
- Side: `Sell`
- Size: `0.001`
- Average entry: `78014.2`
- Mark price at check: `77820.5`
- Position value: `77.8205`
- Unrealized PnL at check: `+0.1937 USDT`
- Leverage: `10`
- Take profit: `77334.2`
- Stop loss: `78776.7`
- TP/SL mode: `Full`

### Stop / Exit Path

Primary exit protection is server-side TP/SL:

- TP `77334.2`
- SL `78776.7`

Live runner is active and should monitor fills/profit guardian. Stop command if needed:

```bash
C:\Users\DELL\Desktop\PYTHON\bybit-limit-order\.venv\Scripts\python.exe C:\Users\DELL\.codex\skills\gutierrez\scripts\gutierrez_control.py --repo C:\Users\DELL\Desktop\PYTHON\bybit-limit-order stop-funding
```

Manual emergency close, only if the user/risk officer orders it or runner fails while risk must be flattened:

```python
client.place_order(category="linear", symbol="BTCUSDT", side="Buy", orderType="Market", qty="0.001", reduceOnly=True)
```

### Decision

Live authorization was executed through the existing controlled live path.

- Final outcome: `FILL`
- No secrets printed.
- No thresholds relaxed.
- No allocation changed manually.
- No live-order path bypassed.
- No extra duplicate BTC order after recovery.
- Remaining operational issue: duplicate BTC paper loops still exist and should be cleaned separately; they are paper-only and were not touched in this live cycle.

## Escalation Remediation

Cut: `2026-05-21T06:11Z-06:16Z`.

Outcome: `READY_EXECUTED`

### Reachability Tests

WSL sandbox check:

- DNS: `getent hosts api.bybit.com` returned no address.
- HTTPS: `curl -I https://api.bybit.com/v5/market/time` failed with `curl: (6) Could not resolve host: api.bybit.com`.
- Classification for this layer: `DNS_NETWORK` inside sandbox.

WSL outside sandbox / escalated check:

- HTTPS to `https://api.bybit.com/v5/market/time`: `HTTP/2 200`.
- Classification for this layer: network works outside sandbox.

Windows-side check:

- `Resolve-DnsName api.bybit.com` resolved via CloudFront.
- `Invoke-WebRequest https://api.bybit.com/v5/market/time`: `StatusCode=200`, Bybit payload `retCode=0`.
- Classification for this layer: Windows network works.

Root cause class: sandbox/WSL network restriction, not Bybit outage, not API auth, not repo env, not credentials.

### Live Status / Capital

Current read-only account snapshot:

- Wallet retCode: `0`
- Equity: `20.05526746 USDT`
- Available: `12.22250606 USDT`
- Open positions count: `1`

Open position:

- Symbol: `BTCUSDT`
- Side: `Sell`
- Size: `0.001`
- Average entry: `78014.2`
- Mark price at check: `77743.2`
- Position value: `77.7432`
- Unrealized PnL at check: `+0.271 USDT`
- Leverage: `10`
- Take profit: `77334.2`
- Stop loss: `78776.7`
- TP/SL mode: `Full`

### Live Strategy / Config

Active approved live strategy remains:

- Entry point: `run_funding.py`
- Engine: `src/services/funding_rate_live.py`
- Model/config: `funding_bybit_ppaaa_h4_active_v3`, with `data/replay/bybit_production_model.json` if present and fallback active-v3 config in the engine.
- Funding symbols: `DRIFTUSDT`, `GRASSUSDT`, `SIGNUSDT`, `NILUSDT`, `VVVUSDT`, `STGUSDT`, `GNOUSDT`, `ENSUSDT`, `POPCATUSDT`, `MORPHOUSDT`
- BTC Hamiltonian: active.
- Quantum alts: off.
- Existing risk settings unchanged: leverage `10x`, max positions `4`, P60 funding entry, EMA/risk gates, TP/SL and profit guardian from existing engine.

No leverage increase, no threshold relaxation, and no allocation override occurred.

### Runner Owner Process

Fresh Windows process proof:

- Live owner tree:
  - PID `6644`, parent `3148`, command `run_funding.py --log-file data\logs\funding_live_20260520_185426.log`
  - PID `31808`, parent `6644`, same command; treated as child process within the same owner tree, not a second independently-started live owner.
- Paper-only duplicate still present:
  - BTC paper PID `13052`
  - BTC paper child PID `10008`

I did not touch the BTC paper duplicate in this live remediation block.

### Current Signal / Execution State

The live execution already occurred in the previous recovery block:

- Valid signal then: `BTCUSDT Sell`, BTC Hamiltonian H1, `z=+1.720`, `al=1.012`, `curv=13.798`, `eff=0.309`.
- Result: `FILL`, real `BTCUSDT Sell 0.001`, entry average `78014.2`, TP `77334.2`, SL `78776.7`.

Current runner cycles after execution:

- Position state: `pos=1/4`.
- Current cycle decision: `0 señales` because the BTC position is already open and funding-alt entries remain blocked/neutral.
- Recent closest funding signal: `SIGNUSDT` funding `-0.00122`, threshold `0.00018`, ratio `6.67x`, rejected by EMA gate (`buy_blocked_ema_down`).

### Decision

The incident is remediated enough for live operation:

- Bybit network works from Windows and from WSL outside sandbox.
- Credentials are valid enough to read wallet/positions and operate.
- Controlled live path executed and filled one valid signal.
- Runner is active and supervising the open position.
- No ad hoc order path was used.

Next safe command if manual stop is needed:

```bash
C:\Users\DELL\Desktop\PYTHON\bybit-limit-order\.venv\Scripts\python.exe C:\Users\DELL\.codex\skills\gutierrez\scripts\gutierrez_control.py --repo C:\Users\DELL\Desktop\PYTHON\bybit-limit-order stop-funding
```

## Standing Monitoring Update

Cut: `2026-05-21T06:20Z` onward.

Standing order received: monitor the open live `BTCUSDT Sell 0.001`, report TP/SL, TP/SL detachment, runner changes/death, API verification failures, new orders/fills/rejects, SL-path risk, or profit guardian action. New live entries remain blocked until Contreras patch gate or explicit Montoya/user acceptance.

### Immediate Risk Action

The existing live runner could still open additional entries if new funding/BTC signals appeared. To enforce the no-new-entry order, I stopped the active live runner:

- Before stop: live owner tree `6644 -> 31808`, command `run_funding.py --log-file data\logs\funding_live_20260520_185426.log`.
- Stop command: controlled `gutierrez_control.py stop-funding`.
- Stop result: parent PID `6644` stopped; child PID `31808` reported failed by wrapper, but fresh Windows process query showed no `run_funding.py`, `telegram_bot.py`, or `funding_rate_live` process remaining.

Position snapshot before monitor-only recovery:

- Equity: `20.12904746 USDT`
- Available: `12.30345401 USDT`
- Open position: `BTCUSDT Sell 0.001`
- Average entry: `78014.2`
- Mark price: `77669.42`
- Unrealized PnL: `+0.34478 USDT`
- TP: `77334.2`
- SL: `78776.7`
- TP/SL mode: `Full`

### Monitor-Only Patch

`monitor.py` was not used because it depends on Anthropic/Telegram and would introduce paid/API/external notification surface.

Narrow live-runner patch:

- `run_funding.py`: added `--monitor-only`.
- `src/services/funding_rate_live.py`: added `monitor_only` config; in this mode initial entry check and signal loop are disabled, while position monitor, profit guardian, and existing-position sync remain active.
- `src/services/funding_rate_live.py`: existing-position sync now loads `takeProfit` and `stopLoss` from Bybit so profit guardian sees the real SL/TP after restart.
- AST verification passed for both files.

Monitor-only start:

- Started PID `29428`, child `30288`.
- Command: `run_funding.py --monitor-only --log-file data\logs\funding_live_monitor_20260520_2322.log`.
- Log confirmed: `Monitor-only: entradas nuevas desactivadas`.
- No entry signal loop was started.

### TP Hit / Position Closed

Follow-up account and closed-PnL check showed the position had closed:

- Wallet retCode: `0`
- Equity: `20.43561182 USDT`
- Available: `20.41640235 USDT`
- Open positions count: `0`
- Latest closed BTCUSDT PnL:
  - Symbol: `BTCUSDT`
  - Exit side reported by Bybit: `Buy`
  - Qty: `0.001`
  - Avg entry: `78014.2`
  - Avg exit: `77324.2`
  - Closed PnL: `+0.60843655 USDT`
  - Updated time: `1779359162079`

Classification: TP/exit hit. No SL hit. No TP/SL detachment was observed before close. No manual emergency close was submitted.

### Final Runner State

After the position closed, I stopped the monitor-only runner to avoid idle live processes:

- Stop command: controlled `gutierrez_control.py stop-funding`.
- Stop result: parent PID `29428` stopped; child PID `30288` reported failed by wrapper, but fresh Windows process query showed no `run_funding.py`, `telegram_bot.py`, or `funding_rate_live` process remaining.

Current state:

- Live position: none.
- Live runner: stopped.
- New live entries: still blocked pending Contreras patch gate or explicit Montoya/user acceptance.
- Remaining unrelated process issue: BTC paper duplicate loops still exist and remain paper-only.
