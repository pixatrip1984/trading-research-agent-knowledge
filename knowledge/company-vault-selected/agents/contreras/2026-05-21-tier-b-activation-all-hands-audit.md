---
type: risk-audit
date: 2026-05-21
owner: contreras
status: tier_b_active_watch
decision: "approve Tier B controlled live operation; keep Ramirez ESO exception as paper/shadow only; no live threshold, symbol, leverage, or allocation expansion beyond rails"
evidence: "reviewed Tier B directive, all-hands directive, watchdog_status.json, Gutierrez watchdog report, live funding log, Ramirez ESO quiet-zone shadow report and diagnostic JSON"
next_action: "Gutierrez continues Tier B controlled runner and event reporting; Ramirez handoff may feed paper/shadow tracking only; next Contreras review by 2026-05-22T07:00Z or sooner on any live event"
---

# Tier B Activation All-Hands Audit

## Decision

Tier B is active and approved for controlled operation.

Accepted capital evidence:

- UNIFIED `account_equity`: `74.68 USDT`.
- UNIFIED `usdt_equity`: `74.68 USDT`.
- Available: `74.60 USDT`.
- Open positions before relaunch: none.
- Watchdog decision: `ok`.

Gutierrez: **approve / continue**. The live desk is active under the controlled
runner and no concrete risk breach is visible.

Ramirez: **approve for paper/shadow only**. The ESO quiet-zone exception work is
causal, cheap, and operator-useful, but it is not live-deployment evidence.

No escalation to the user is required unless Montoya wants authority to relax
live gates, expand symbols, raise risk, or convert the ESO exception into a
production proposal.

## Rails

Tier B rails remain correct.

- Max live positions: `2`.
- Margin caps: primary `8 USDT`, secondary `4 USDT`.
- Max total initial margin committed: `12 USDT`.
- Max estimated loss to server-side SL: `1.50 USDT` per trade.
- Max aggregate open SL risk: `2.50 USDT`.
- Leverage ceiling: existing `10x`; no increase.
- Sleeve cap: max one `BTCUSDT` Hamiltonian position and max one funding-alt
  position unless Contreras explicitly revises this.
- Allowed live path: existing controlled funding runner only.
- Allowed live symbols: production funding universe plus `BTCUSDT`.
- Blocked live sleeves: quantum alts, ETF-flow, fixed6050, ESO exception,
  manual orders, ad hoc scripts, new symbols.

If a fill occurs, TP/SL must be server-side and verified immediately. No open
position exists in the inspected state, so there is no current TP/SL breach.

## Gutierrez Audit

Evidence accepted:

- Runner process tree: PID `18652`, child `14664`.
- One live funding log group:
  `data\logs\funding_live_20260521_230747.log`.
- Log confirms Tier B runtime: `Posiciones: 2`, `Margen live: $8.00/$4.00`,
  `Monitor-only: NO`, `TRADING EN VIVO`.
- Current full-engine state: `0 señales | pos=0/2`.
- BTC Hamiltonian: no signal, latest watchdog line
  `z=-0.694(low) al=0.945(OK) curv=-0.869(neg) eff=0.076(low)`.
- Latest funding candidates are neutral in the inspected Tier B cycle.

Classification: no-fill is currently a **strategy no-signal / filter outcome**,
not an operational failure. The desk is live, capital is operable, and the
runner is not duplicated by independent log group.

Weak evidence:

- Gutierrez's compact report still reports `Equity` and `Available` but should
  keep the `account_equity`, `usdt_equity`, and `available` split in the
  top-level report text, not only in watchdog/log tail.
- `Funding processes: 2` should be labeled as one owner tree
  (`18652 -> 14664`), not ambiguous duplicate risk.

Decision: continue. Do not force a trade while the full engine returns no
signal.

## Ramirez Audit

Accepted:

- The hypothesis is falsifiable: high-ratio, EMA-aligned funding buys blocked
  only by ESO quiet-zone may deserve paper/shadow measurement.
- The diagnostic is cheap and local CPU; no network, secrets, live edits, or
  capital changes.
- The causal bottleneck is correctly identified: `run_funding.py --status` can
  show preliminary `BUY OK`, while `FundingRateLive` blocks via
  `btc_vol_gate_quiet_zone`.
- The handoff is operator-usable: rule is funding alts only, side `Buy`,
  ratio `>= 2.0`, EMA gap `>= 0.0`, blocker `btc_vol_gate_quiet_zone`.

Limits:

- The 68 quiet-zone candidates are repeated 5-minute observations, not 68
  independent closed trades.
- Replay context supports keeping the ESO gate live; it does not prove the
  exception profitable.
- Current Tier B live cycle does not show an active SIGNUSDT exception candidate;
  it shows neutral funding candidates and BTC no-signal.

Decision: approve paper/shadow tracking only. No production gate change.

## Demands

Gutierrez must:

- keep the Tier B runner under one owner tree and one live log group;
- report account equity, USDT equity, available, open position count, active
  tier, and log path every watchdog/report cycle;
- classify every no-fill as no signal, ESO gate, API issue, risk rail, or code
  bug;
- report immediately on any fill, reject, TP/SL attach failure, runner restart,
  duplicate log group, API verification failure, or drawdown breach;
- if an order fills, provide side, size, average entry, TP, SL, TP/SL mode,
  mark, equity, available, estimated loss-to-SL, and aggregate open risk.

Ramirez/Gutierrez handoff:

- Ramirez's ESO exception remains paper/shadow only.
- Gutierrez may run the diagnostic and maintain a paper queue of qualified
  exceptions.
- Stop the exception line if fewer than 5 closed shadow exceptions appear in
  14 days, if the first 5 closed exceptions are net negative after costs, or if
  candidates cluster only in stale/API-rate-limited windows.

## Blocks

Block or flatten only on concrete breach:

- account or positions cannot be verified;
- duplicate independent live runner/log group appears;
- any open position lacks verified server-side TP/SL;
- loss-to-SL exceeds `1.50 USDT` on any trade;
- aggregate open SL risk exceeds `2.50 USDT`;
- total initial margin exceeds `12 USDT`;
- leverage rises above `10x`;
- live threshold/risk/symbol expansion appears without Contreras approval;
- ESO quiet-zone exception is used for live orders before paper/shadow evidence;
- manual/ad hoc order path is used outside reduce-only emergency flattening;
- watchdog decision becomes non-`ok`.

## Next Review

Next review is due at the first of:

- any fill, reject, TP/SL event, drawdown breach, runner restart, duplicate
  runner, API verification failure, or watchdog non-`ok`;
- Gutierrez's first Tier B event report or Ramirez/Gutierrez shadow queue
  handoff;
- `2026-05-22T07:00Z`.

Montoya can report: Tier B is live and controlled; no fill yet is honest
no-signal behavior, not a blocked desk.
