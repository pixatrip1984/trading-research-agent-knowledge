---
type: risk-audit
date: 2026-05-21
owner: contreras
status: controlled_entries_approved_with_rails
decision: "approve controlled live entries under temporary verified-equity rails; reported capital injection is not sizing authority until exchange snapshot confirms it"
evidence: "reviewed prior live audit, Gutierrez live execution report, capital-injection directive, current read-only run_funding status, process status, production config, live logs, and current runner diff"
next_action: "Gutierrez may run controlled live entries immediately if account/position snapshot, owner proof, signal freshness, TP/SL, and these risk rails all pass"
---

# Capital Injection Live Risk Rails

## Decision

Approve controlled live operation under temporary rails. Do not slow-roll a
valid signal, but do not size from unverified capital.

Patch gate is narrowed, not left as an indefinite block:

- Current `run_funding.py` / `FundingRateLive` patches are approved for this
  controlled cycle only: UTF-8 crash fix, existing-position sync, monitor-only,
  status/logging, pacing, and rejection visibility.
- The approval does not cover more live-strategy edits, threshold relaxation,
  new symbols, leverage increase, or ad hoc order paths.
- Any new code diff before the next live entry reopens the patch gate.

Current evidence:

- Prior live trade closed by TP: `BTCUSDT Sell 0.001`, closed PnL
  `+0.60843655 USDT`, last reported equity `20.43561182 USDT`, open positions
  count `0`.
- Current read-only status at `2026-05-21T12:17Z`: equity about `20.44 USDT`,
  available about `20.42 USDT`.
- The user-reported `50` capital injection is not visible in the current
  status yet. It is not available for sizing until an exchange snapshot shows
  it.
- Current status tool showed `SIGNUSDT BUY OK` at the funding/EMA layer;
  treat this as a candidate only. The controlled engine must still apply the
  macro/ESO vol gate and all live risk checks before any order. `BTCUSDT`
  Hamiltonian has no signal (`z=+0.004`, efficiency low).
- Process status: no live funding runner shown; only duplicate BTC paper loops
  remain (`13052`, `10008`). They are hygiene debt, not a live-risk owner.

## Rails

Use verified exchange equity only.

Tier A, while verified equity is below `60 USDT`:

- Max live positions: `1` total.
- Sleeves: either one funding-alt position or one BTC Hamiltonian position, not
  both.
- Runner env cap: `FUNDING_LIVE_MAX_POSITIONS=1`,
  `FUNDING_LIVE_PRIMARY_MARGIN_USD=6`, `FUNDING_LIVE_SECONDARY_MARGIN_USD=3`.
- Max estimated loss to server-side SL, including expected fees/slippage:
  `0.80 USDT` and no more than `4%` of verified equity.
- Max aggregate open SL risk: `0.80 USDT`.

Tier B, only after exchange snapshot confirms verified equity at or above
`60 USDT`:

- Max live positions: `2` total.
- Sleeve cap: max one `BTCUSDT` Hamiltonian position and max one funding-alt
  position.
- Runner env cap: `FUNDING_LIVE_MAX_POSITIONS=2`,
  `FUNDING_LIVE_PRIMARY_MARGIN_USD=8`, `FUNDING_LIVE_SECONDARY_MARGIN_USD=4`.
- Max estimated loss to server-side SL per trade: `1.50 USDT`.
- Max aggregate open SL risk: `2.50 USDT`.
- Max total initial margin committed: `12 USDT`.

Global rails:

- Leverage posture: no increase. Existing `10x` is the ceiling. If any symbol is
  above `10x`, no new entry on that symbol until leverage is reduced to `10x` or
  below.
- Allowed live symbols: current production funding universe
  (`DRIFTUSDT`, `GRASSUSDT`, `SIGNUSDT`, `NILUSDT`, `VVVUSDT`, `STGUSDT`,
  `GNOUSDT`, `ENSUSDT`, `POPCATUSDT`, `MORPHOUSDT`) plus `BTCUSDT`.
- Blocked sleeves: quantum alts live, ETF-flow live, fixed6050 live, manual
  discretionary orders, and any new symbol not in the production config.
- Every entry must be placed by the controlled runner path and must attach
  server-side TP and SL on fill. No TP/SL, no trade.
- After any fill, Gutierrez must confirm side, size, average entry, TP, SL,
  TP/SL mode, mark price, equity, available balance, and runner owner within
  fifteen minutes.

## Blocks

Block or flatten if any condition appears:

- Account equity, available balance, or open positions cannot be verified before
  entry.
- A live runner is duplicated or ownership is unclear.
- Server-side TP/SL is missing, detached, or cannot be verified while exposure
  is open.
- API/network failures prevent position or TP/SL verification for more than one
  monitoring cycle.
- A new live order is attempted outside the controlled runner path.
- Leverage, thresholds, symbols, or allocation are changed outside these rails.
- Loss-to-SL or aggregate open risk exceeds the active tier.
- Realized plus unrealized drawdown from this cycle reaches `1.25 USDT` in
  Tier A or `3.00 USDT` in Tier B.
- Secrets, keys, tokens, or full order credentials appear in logs or reports.

If exposure remains open and protection cannot be verified, use reduce-only
flattening rather than waiting for another debate.

## Demands

Gutierrez may do immediately without returning to the user:

1. Run a fresh read-only account, open-position, process-owner, and signal
   snapshot through the existing repo path.
2. If the snapshot passes and `SIGNUSDT` or another configured signal remains
   valid after the controlled engine applies all gates, start the live runner
   under the active tier env caps.
3. Execute only the runner-generated order, only with TP/SL attached, and only
   inside the allowed symbol/sleeve set.
4. If no signal remains, report `ready/no signal` instead of forcing activity.
5. If a fill or reject occurs, report order outcome, position state, TP/SL, and
   PnL evidence immediately.

Minimum evidence owed after action:

- verified equity and available balance after any deposit;
- full open-position list before and after runner start;
- process tree proving a single live owner or stopped runner;
- signal timestamp and market/data timestamp;
- exact env caps used for max positions and margin;
- order/fill/reject ID redacted safely, with no secrets.

## Next Review

Next review is due after the first new live fill/reject/no-signal cycle, after
deposit verification appears, after any protection/owner/API failure, or by
`2026-05-21T18:00Z`, whichever comes first.

Montoya can treat the operation as unblocked for controlled entries, but not
for broad capital scaling.
