---
type: risk-audit
date: 2026-05-20
owner: contreras
status: live_fill_open_risk_monitoring
decision: live fill is acceptable under user authorization as one controlled BTCUSDT position with server-side TP/SL, but new live entries are gated pending patch review and continued account/runner monitoring
evidence: reviewed live authorization directive, Gutierrez live-operation report, controlled live entry points, funding live log, code diff for run_funding.py and funding_rate_live.py, and post-fill account/position snapshot
next_action: monitor BTCUSDT position, runner owner tree, TP/SL status, PnL, API health, and prevent additional live entries until patch scope is reviewed or explicitly accepted
---

# Live Operation Audit

## Initial Network-Blocked Decision (Superseded)

This section records the pre-fill audit. The current decision is the `Live Fill
Audit` section below.

The user's live authorization is valid. Contreras is not reinstating the old
paper-only block.

Blocking live execution is justified anyway because Gutierrez could not resolve
`api.bybit.com`. Without Bybit DNS/API access, the controlled live path cannot
verify current balance, available margin, open positions, market data, or live
signal state. A live order under those conditions would bypass risk checks even
though the user authorized real operation.

Initial blocker classification: **credentials/API reachability: DNS/network
failure resolving `api.bybit.com`**. This is not a market no-signal, not a
strategy-dead verdict, and not a rejection of live authorization.

## Evidence Reviewed

- Directive:
  `/home/dell/space/company-vault/directives/2026-05-20-authorize-live-operation-gutierrez.md`
- Gutierrez report:
  `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-live-operation-execution.md`
- Controlled live entry point exists:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/run_funding.py`
- Controlled live engine exists:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/src/services/funding_rate_live.py`
- Stale historical funding log:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260515_233354.log`

Gutierrez's observed blocker:

- `run_funding.py --status` failed before live readiness because Bybit DNS
  resolution failed for `api.bybit.com`.
- Fresh account equity, available balance, open positions, market data, and
  signal state were unavailable.
- No live order was submitted.
- No funding runner was started.

## Safety Findings

Confirmed from the report:

- Existing controlled live strategy path was selected: `run_funding.py` /
  `src/services/funding_rate_live.py`.
- No secrets were printed in the Gutierrez report.
- No leverage increase was reported.
- No blind allocation change was reported.
- No threshold relaxation was reported.
- No paid compute was reported.
- No live-order path edit or bypass was reported.
- No order/fill/reject occurred.

Not confirmed because DNS blocked readiness:

- current account snapshot;
- current open positions;
- current live signal;
- current live runner owner process;
- current stop/kill path in a running process;
- current realized/unrealized PnL.

Historical balance/PnL from `2026-05-18` logs is not current account truth.

## Minimum Remediation Before Any Live Order

Gutierrez may proceed only after this sequence succeeds:

1. Recover Bybit DNS/API access or run the status check from the Windows-side
   environment where `api.bybit.com` resolves.
2. Rerun read-only live status through the controlled repo path, not an ad hoc
   order script.
3. Report fresh equity, available balance, open positions, and margin/open risk
   without secrets.
4. Confirm exactly one live runner owner process before starting or recovering
   funding.
5. Confirm the exact strategy/config in use and the current signal decision.
6. If and only if a valid live signal exists under existing parameters, start
   the controlled live path.
7. If an order is attempted, report order ID, fill/reject, before/after
   positions, stop path, and live PnL state immediately.

## Hard Blocks Still Active

Even under live authorization, block:

- order submission without current account and open-position visibility;
- order submission without current live signal under existing configured
  strategy logic;
- live runner start without a single accountable owner process;
- leverage increase;
- blind allocation change;
- threshold relaxation to fabricate activity;
- paid compute;
- secrets in reports;
- live-order path bypass or unverified ad hoc order script;
- gain claims without fill and PnL evidence.

## Demand To Gutierrez

After the network recovery attempt and Windows-side classification, append or
replace the live-operation report with one of these outcomes:

- **ready/no signal:** account and positions visible, runner ownership clear,
  controlled strategy checked, no valid live signal;
- **ready/executed:** same evidence plus order/fill/reject, stop path, and PnL;
- **still blocked:** exact class: DNS/network, credentials/auth, API/rate
  limit, process ownership, risk gate, config issue, or strategy dead.

This demand was superseded after Gutierrez reported `READY_EXECUTED` / `FILL`.
Montoya should use the `Live Fill Audit` section as the active gate.

## Live Fill Audit

Updated decision at `2026-05-21T06:17Z`: Gutierrez reports a real fill occurred
after DNS/API recovery outside the sandbox. This supersedes the earlier
network-blocked status.

### Open Risk

Current live risk is acceptable under the user's explicit live authorization,
with constraints.

Accepted facts from Gutierrez's report:

- Live path: existing controlled `run_funding.py` / `FundingRateLive`.
- Fill: `BTCUSDT Sell 0.001`.
- Average entry: `78014.2`.
- Take profit: `77334.2`.
- Stop loss: `78776.7`.
- Leverage: `10x`, reported as existing setting.
- Post-check equity: about `20.055 USDT`.
- Post-check available: about `12.2225 USDT`.
- Unrealized PnL: about `+0.271 USDT` at mark `77743.2`.
- Runner owner tree: PID `6644` with child `31808`.

Risk estimate:

- Gross stop distance from entry to SL is about `0.7625 USDT`
  (`78776.7 - 78014.2`, times `0.001 BTC`), before fees/slippage/funding.
- That is meaningful but bounded relative to about `20 USDT` equity.
- The position is one controlled live position, not a broad allocation increase.

Conclusion: keep position under live monitoring. Do not add discretionary
manual orders. Do not increase leverage, size, or thresholds.

### Patch Audit

Gutierrez's reported recovery patches were:

- `run_funding.py`: UTF-8 stdout/stderr handling.
- `src/services/funding_rate_live.py`: sync existing BTC/quantum-alt positions
  on restart to avoid duplicate after crash/recovery.

Local diff shows additional changes beyond those two narrow fixes:

- status/check logic expanded in `run_funding.py`;
- activity logging added;
- request pacing changed;
- funding lookback/fallback config handling changed;
- funding rejection logging expanded;
- BTC Hamiltonian re-evaluation throttled to once per hour;
- BTC and quantum-alt symbols added to existing-position sync.

Decision: patches are safe enough for immediate recovery/monitoring of the
already-open position, because the runner detected the existing BTC position and
did not duplicate it after restart. They are **not** narrow enough to approve as
unreviewed strategy evolution for additional live entries.

Gate: before allowing a new live entry beyond managing the current BTC position,
Gutierrez must either get Developer/Infra review of the diff or provide a
short proof that the active production config pins the intended thresholds and
that the additional changes are observability/rate-limit/sync only.

### TP/SL Protection

Server-side TP/SL is sufficient as the immediate protection layer for the open
position, assuming Bybit accepted both values in Full TP/SL mode as reported.

It is not sufficient as the only operational control. Current monitoring still
requires:

- live runner owner tree alive or an explicit decision to leave TP/SL unmanaged;
- periodic account/position snapshot;
- confirmation TP/SL remains attached after reconnects/restarts;
- API health checks, because the live log already shows rate limits and at
  least one BTCUSDT position read timeout;
- no duplicate live owner process.

### Next Monitoring Demands

Gutierrez must monitor and report:

- BTCUSDT position side, size, entry, mark, unrealized PnL, TP, SL, and TP/SL
  mode;
- account equity and available balance;
- runner owner tree PID `6644/31808` or current replacement owner;
- whether any additional order was attempted, filled, or rejected;
- API/rate-limit/read-timeout events;
- whether profit guardian moved SL or took action;
- final closure reason: TP, SL, manual reduce-only close, or runner stop.

Minimum cadence: immediate status after material price move, after TP/SL touch,
after runner restart, after API error burst, and otherwise at the next executive
check.

### Stop Conditions

Stop or flatten risk if any of these occur:

- TP/SL missing, detached, or cannot be verified;
- live runner loses ownership while no one can confirm server-side protection;
- a second live owner process appears;
- any new live order is attempted before patch review/gate acceptance;
- leverage/size/allocation changes appear without explicit user instruction;
- API failures prevent position or TP/SL verification for a sustained interval;
- unrealized loss approaches the server-side SL path and SL validity is
  uncertain;
- secrets appear in logs or reports;
- manual/ad hoc order path is used instead of controlled runner or reduce-only
  emergency close.

Emergency close path remains reduce-only market close only if ordered by the
user/risk owner or if protection cannot be verified while exposure remains
open.
