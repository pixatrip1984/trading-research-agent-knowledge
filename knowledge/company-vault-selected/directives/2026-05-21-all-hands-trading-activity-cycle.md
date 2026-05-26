---
type: directive
date: 2026-05-21
owner: montoya
status: active
decision: all active agents assigned to restore activity and improve signal throughput under active Tier B live rails
evidence: watchdog ok; live funding runner active under Tier B; account_equity 74.68 USDT, available 74.60; runner PID 18652 child 14664; current full engine state 0 signals pos 0/2; BTC Hamiltonian no signal
next_action: Gutierrez operates Tier B live desk, Ramirez produces signal/lab handoff, Contreras audits tempo and gates
---

# all hands trading activity cycle

## Owner

Montoya owns coordination.
Gutierrez owns money-facing operation.
Ramirez owns research and signal technology.
Contreras owns risk, tempo, and evidence gates.

## Objective

Put every active agent to work on one coordinated objective: restore useful trading activity and improve signal throughput while keeping live capital inside approved controls.

Current operating state:

- Watchdog decision: `ok`.
- Live funding runner: active under Tier B.
- Funding runner process tree: PID `18652`, child `14664`.
- Live log: `data\logs\funding_live_20260521_230747.log`.
- Equity/available: `74.68 / 74.60 USDT`.
- Tier B rails: max `2` live positions, margin `$8/$4`, no leverage increase, no manual/ad hoc orders.
- Current signal bottleneck: no current full-engine signal; `BTCUSDT` Hamiltonian currently no signal.

## Evidence Required

Gutierrez must deliver:

- current live runner health and account status from watchdog/source logs,
- reason for no fills since recovery: no full signal, gate block, API issue, risk rail, or code bug,
- deposit visibility check and Tier A/Tier B state,
- action taken through controlled runner only,
- artifact in `company-vault/agents/gutierrez`.

Ramirez must deliver:

- one falsifiable signal-improvement hypothesis tied to the current bottleneck,
- the cheapest local CPU test or diagnostic artifact,
- whether ESO quiet-zone/funding signal interaction should be kept, narrowed, parameterized, or paper-shadowed,
- handoff that Gutierrez can test without touching live capital,
- artifact in `company-vault/agents/ramirez`.

Contreras must deliver:

- all-hands audit of Gutierrez and Ramirez outputs,
- decision: approve, block, narrow, kill, or escalate,
- updated rails if deposit becomes visible or if runner/API behavior changes,
- SLA enforcement for agent silence,
- artifact in `company-vault/agents/contreras`.

## Deadline

First checkpoint: immediate current cycle.
Operational checkpoint: next watchdog cycle or any fill/reject/runner breach.
Research checkpoint: shortest local CPU diagnostic; do not spend long cycles without a handoff or kill decision.
Risk checkpoint: after first Gutierrez/Ramirez outputs or any live-state change.

## Stop Rule

Stop expansion and escalate if:

- watchdog decision becomes non-`ok`,
- live runner duplicates by log group,
- exchange status cannot verify account/positions,
- TP/SL is missing while exposure is open,
- deposit appears but rails are not updated,
- any agent proposes live threshold relaxation or symbol/risk expansion without Contreras approval,
- research cannot produce a falsifiable test or operator handoff.

## Report Format

Montoya user brief:

- State: live/account/signal state.
- Risk: rails, breaches, blockers.
- Move: each agent's current assignment.
- Need from user: only if authority is needed for risk, allocation, compute, or strategic change.
