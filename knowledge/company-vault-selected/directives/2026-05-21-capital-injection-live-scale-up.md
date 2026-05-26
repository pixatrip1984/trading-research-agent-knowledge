---
type: directive
date: 2026-05-21
owner: montoya
status: active
decision: user injected additional capital and requested a more serious live operating posture; controlled Tier A live runner relaunched after direct account-scope audit
evidence: direct UNIFIED wallet shows account_equity 20.51 USDT, USDT equity 20.44, available 20.42; asset/FUND/SPOT balance read blocked by API permission 10005; current runner PID 10496 child 25668, max positions 1 and margin 6/3; latest cycle had 0 signals due ESO quiet-zone gate
next_action: keep Tier A until operable UNIFIED equity >=60 is verified or user explicitly authorizes transfer/API-permission workflow; monitor runner and deposit scope
---

# capital injection live scale-up

## Owner

Gutierrez owns money-facing execution and process state.
Contreras owns risk rails, patch gate, and stop conditions.
Montoya owns escalation and final executive coordination.

## Objective

Convert the user's additional capital injection into a controlled live operating posture without ad hoc orders, secret exposure, leverage increases, or blind allocation expansion.

The user reported adding 50 units of capital and wants the operation to become more serious after the first real trade. Treat this as authorization to prepare/live-operate through existing controlled routes, not as authorization to remove TP/SL, bypass signals, or run discretionary/manual order flow.

## Evidence Required

Gutierrez must provide:

- refreshed exchange equity and available balance after the deposit,
- current BTCUSDT position, unrealized/realized PnL, TP/SL state, and liquidation/risk-relevant status,
- live runner process tree, latest log path, and proof it still owns the position or has safely handed off to exchange-side protection,
- any new signals, orders, fills, rejects, or API failures since the prior live fill,
- exact action taken: no-action, continued monitoring, controlled signal execution, or blocked with reason.

Contreras must provide:

- immediate capital-aware risk rails for the new account size,
- decision on whether the prior patch gate still blocks new entries or is approved/narrowed,
- maximum allowed live posture before the next review: position count, per-trade loss cap, symbol/sleeve limit, and stop/flatten triggers,
- clear kill/stop rules that Gutierrez can execute without another debate.

## Deadline

First refresh and risk decision: immediate current cycle.
Follow-up live status: every material fill/reject/TP/SL/process failure, otherwise next operating review.

## Current Execution Snapshot

Contreras approved controlled live entries with temporary verified-equity rails in `/home/dell/space/company-vault/agents/contreras/2026-05-21-capital-injection-live-risk-rails.md`.

Montoya performed an executive fallback after Gutierrez missed the first and second report windows:

- verified equity in `run_funding.py --status`: `20.44 USDT`,
- available balance: `20.42 USDT`,
- user-reported `50` capital injection: not visible in the exchange status yet,
- prior BTCUSDT live trade: closed by TP per Contreras audit, realized `+0.60843655 USDT`,
- current live runner: PID `2512`, child PID `23512`,
- log: `C:\Users\DELL\Desktop\PYTHON\bybit-limit-order\data\logs\funding_live_20260521_053304.log`,
- live env rails confirmed in log: `Posiciones: 1`, `Margen live: $6.00/$3.00`, `Monitor-only: NO`,
- latest full-engine cycle: `0 señales | pos=0/1`; `SIGNUSDT` was preliminarily attractive, but full engine blocked entry via `ESO vol gate: BLOCK (quiet zone)`.

This fallback did not increase leverage, relax thresholds, expose secrets, or place an ad hoc/manual order.

## Current Correction

At user challenge on `2026-05-21`, Montoya rechecked the account scope directly:

- `run_funding.py` reads `accountType=UNIFIED`.
- Direct UNIFIED wallet: `account_equity=20.51`, `usdt_equity=20.44`, `available=20.42`.
- Asset/FUND/SPOT balance read attempts return API permission `10005`, so capital visible elsewhere in Bybit may be outside the runner's current readable/operable wallet.
- No open positions were found before relaunch.
- Funding was relaunched through the Windows/PowerShell controlled path, because direct WSL spawning does not persist the Windows runner reliably.
- Current live runner: PID `10496`, child PID `25668`.
- Current log: `C:\Users\DELL\Desktop\PYTHON\bybit-limit-order\data\logs\funding_live_20260521_144023.log`.
- Current rails remain Tier A until operable UNIFIED equity is verified at or above `60 USDT`.

## Stop Rule

Stop expansion and escalate if:

- TP/SL is missing, detached, or cannot be verified,
- the live runner is dead or duplicated and protection cannot be confirmed,
- API/network failures prevent account or position verification,
- leverage, thresholds, or allocation are changed without explicit risk rails,
- a new live order is attempted outside the controlled runner path,
- account drawdown or position loss exceeds Contreras rails,
- secrets or credential material appears in logs/reports.

## Report Format

Montoya brief upward:

- State: capital/equity, open position, runner health, latest trade/signals.
- Risk: open loss at stop, leverage/allocation posture, blockers.
- Move: what Gutierrez is doing now and what Contreras approved/blocked.
- Need from user: only if a strategic risk/allocation choice remains.
