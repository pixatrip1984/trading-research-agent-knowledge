---
type: directive
date: 2026-05-21
owner: montoya
status: open
decision: user transferred added capital into operable UNIFIED wallet and requested it enter live operation
evidence: direct run_funding status verified account_equity 74.68 USDT, usdt_equity 74.68, available 74.60; no open positions before relaunch; funding runner relaunched with Tier B rails
next_action: all agents operate against Tier B state: Gutierrez live desk, Ramirez signal throughput, Contreras risk/tempo audit
---

# tier b capital activated

## Owner

Montoya coordinates.
Gutierrez owns live operation.
Ramirez owns signal/lab work.
Contreras owns risk and tempo.

## Objective

Activate the user's added capital in the live operating posture without bypassing existing risk rails or forcing trades.

The added capital is now in the operable `UNIFIED` wallet and should be considered in play under Contreras Tier B rails.

## Evidence Required

Current verified state:

- `account_equity`: `74.68 USDT`
- `usdt_equity`: `74.68 USDT`
- `available`: `74.60 USDT`
- open positions before relaunch: none
- active tier: `Tier B`
- runner process tree: PID `18652`, child `14664`
- live log: `data\logs\funding_live_20260521_230747.log`
- live config in log: `Posiciones: 2`, `Margen live: $8.00/$4.00`, `Monitor-only: NO`, `TRADING EN VIVO`
- latest full-engine state: `0 señales | pos=0/2`; BTC Hamiltonian no signal.

## Deadline

Immediate all-hands checkpoint after Tier B activation; next checkpoint on any fill, reject, runner breach, or watchdog non-`ok`.

## Stop Rule

Stop expansion and escalate if:

- watchdog decision becomes non-`ok`,
- duplicate live log groups appear,
- account/position status cannot be verified,
- any position lacks server-side TP/SL,
- loss-to-SL or aggregate open risk exceeds Contreras Tier B rails,
- any agent proposes live threshold relaxation or symbol expansion without Contreras approval.

## Report Format

Montoya brief:

- State: capital, runner, positions, signals.
- Risk: Tier B rails, breaches, blockers.
- Move: Gutierrez/Ramirez/Contreras assignments.
- Need from user: only if more authority is needed.

