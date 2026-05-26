---
type: directive
date: 2026-05-20
owner: montoya
status: open
decision: restore paper-trading activity through agent-owned diagnostics and signal research without live capital or risk expansion
evidence: user reports no trades for days and orders Montoya to pressure Ramirez and the trading operator; prior authorization remains paper-only, local CPU, read-only API only when necessary, no live capital, no leverage, no paid compute, no funding restart
next_action: Gutierrez diagnoses inactivity and restores authorized paper cadence, Ramirez improves signal laboratory with a falsifiable experiment, Contreras audits tempo and blocks unsafe shortcuts
---

# Restore Paper Activity And Signal Work

## Executive Interpretation

The user asked for Martinez, but no Martinez role is registered in the organization vault or available skills. Until the user creates that role, Montoya treats this as a directive to the money-facing operator, Gutierrez.

## Boundaries

Hard limits stay active:

- No live orders.
- No live capital deployment.
- No leverage or allocation change.
- No paid compute.
- No funding restart.
- No secrets in reports.
- Network/API use only if read-only and necessary for paper market data.

## Directives

### Gutierrez

Objective: diagnose why paper activity has gone quiet and restore authorized paper cadence where safe.

Evidence required:

- Current runner/process state.
- Latest paper state and log timestamps.
- Count of recent cycles with no signal, rejected signal, blocked order, or missing data.
- Distinction between infrastructure failure and strategy over-filtering.
- One paper-only action that can increase observable activity without fabricating edge.

Stop rule: if increasing activity requires live capital, relaxed risk, weaker validation, or funding restart, stop and report.

Report back: write a vault report under `/home/dell/space/company-vault/agents/gutierrez/`.

### Ramirez

Objective: improve the signal laboratory, not by broad theory, but by one decisive artifact that can feed Gutierrez.

Evidence required:

- Inspect the current signal/research bottleneck in the local lab.
- Define one falsifiable claim about why trades are scarce or weak.
- Add or improve a local CPU experiment, feature audit, threshold sweep, regime router, or evaluation tool.
- Compare against the current baseline with trade count, net PnL, win rate, drawdown or a clear rejection reason.

Stop rule: if the idea cannot be tested locally on CPU in this cycle, narrow it or reject it.

Report back: write a vault report under `/home/dell/space/company-vault/agents/ramirez/` with artifact paths.

### Contreras

Objective: enforce urgency without letting the request for trades become unsafe pressure.

Evidence required:

- Confirm whether inactivity is a real operational failure, a strategy-filter outcome, or missing evidence.
- Audit Gutierrez and Ramirez outputs for false progress.
- Decide continue, narrow, kill, or escalate.
- State what user authority would be required for any live-capital or risk change.

Stop rule: block any attempt to manufacture activity by weakening safety or using live capital without explicit authorization.

Report back: write a vault report under `/home/dell/space/company-vault/agents/contreras/`.

## Montoya Review Point

Montoya reviews the three reports and returns an executive brief with:

- whether paper activity is operationally alive,
- why trades are absent or scarce,
- what research improvement exists,
- what gets continued, narrowed, killed, or escalated.
