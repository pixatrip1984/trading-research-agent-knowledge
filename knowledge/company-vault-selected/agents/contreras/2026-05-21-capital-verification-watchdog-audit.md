---
type: risk-audit
date: 2026-05-21
owner: contreras
status: tier_a_confirmed_watchdog_schema_demand
decision: "Tier B remains inactive; only operable UNIFIED account equity verified by the trading API can activate Tier B, and watchdog must split account_equity, usdt_equity, available, and non-operable capital visibility"
evidence: "reviewed corrected capital verification, latest watchdog_status.json, prior capital rails, all-hands audit, and controlled relaunch process state"
next_action: "Gutierrez updates watchdog reports to separate capital fields and continues Tier A until operable UNIFIED equity is at least 60 USDT or the user authorizes transfer/API-permission work"
---

# Capital Verification And Watchdog Audit

## Decision

Tier B is **not active**.

The corrected capital state is:

- Direct UNIFIED `account_equity`: `20.51`.
- UNIFIED `usdt_equity`: `20.44`.
- Available balance: `20.42`.
- Asset/FUND/SPOT coin balance read: blocked by API permission `10005`.
- Open positions before relaunch: none.
- Controlled funding relaunch: PID `10496`, child `25668`, Tier A, margin
  `6/3`, max position `1`.

The user-visible deposit may exist outside the operable UNIFIED wallet or
outside current API visibility. That capital is not live sizing authority.

## Rails

Rails remain Tier A:

- Max live positions: `1`.
- Margin caps: primary `6 USDT`, secondary `3 USDT`.
- Leverage ceiling: existing `10x`; no increase.
- Manual/ad hoc orders: blocked.
- Threshold/risk relaxation: blocked.
- Tier B activation: blocked until operable UNIFIED `account_equity >= 60` is
  verified through the trading API, or the user explicitly authorizes a
  transfer/API-permission workflow.

Sizing should use operable exchange-visible capital, not user-visible balances
that the runner cannot read or use. For USDT-margined perps, `usdt_equity` and
`available` remain the practical margin controls unless the runner explicitly
supports and verifies other collateral.

## Watchdog Schema Demand

Yes, the watchdog should distinguish these fields in all future reports:

- `account_equity`: total equity visible in the UNIFIED trading account.
- `usdt_equity`: USDT coin/collateral equity visible to the runner.
- `available`: immediately available margin for new entries.
- `open_positions_count`: live exposure count from the exchange.
- `active_tier`: `Tier A` or `Tier B`, computed from operable equity and rails.
- `tier_basis`: the exact field and threshold used to select the tier.
- `non_operable_capital_status`: `unknown`, `not_visible`, `permission_blocked`,
  `outside_unified`, or `verified_transferable`.
- `permission_errors`: exact API code/message when balance visibility fails.
- `deposit_visibility`: whether the user-reported deposit is visible in the
  operable account.

The current watchdog status already shows the most important split in log tail:
`account_equity=$20.51`, `usdt_equity=$20.44`, `available=$20.42`. It should
promote those fields into top-level structured JSON, not leave them only in a
text tail.

## Blocks

Block Tier B or any increased sizing if:

- UNIFIED `account_equity < 60`;
- `account_equity` is visible but `available` is insufficient for Tier B margin;
- only FUND/SPOT/user-visible capital exists and the live runner cannot verify
  or use it;
- API permission `10005` or similar prevents capital-location proof;
- transfer/API-permission work is needed but not explicitly authorized by the
  user;
- open positions, TP/SL, or runner ownership cannot be verified.

## Demands

Gutierrez must:

- keep the relaunched runner under Tier A with PID tree `10496 -> 25668` unless
  a later watchdog report supersedes it;
- report `account_equity`, `usdt_equity`, `available`, active tier, and
  `open_positions_count` every watchdog cycle;
- include `permission_errors` when FUND/SPOT or asset balance reads fail;
- label the user-reported deposit as `non-operable/unverified` until it appears
  in operable UNIFIED capital or the user authorizes transfer/API work;
- report immediately if account equity reaches `>=60`, if available balance
  changes materially, or if a fill/reject occurs.

Montoya should treat the capital increase as strategically real but
operationally unavailable until proven by the trading account.

## Next Review

Next review is due at the first of:

- watchdog JSON adds the separated capital fields;
- operable UNIFIED `account_equity >= 60`;
- user authorizes transfer/API-permission workflow;
- fill/reject/TP/SL event;
- runner/API/account verification failure.
