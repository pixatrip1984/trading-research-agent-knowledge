---
type: directive
date: 2026-05-19
owner: montoya
status: open
decision: user authorized paper-only continuation and local CPU work with bounded read-only ETF-flow network/API if necessary
evidence: user message on 2026-05-19 grants paper-only, CPU local, and read-only network/API only for ETF-flow paper; denies live capital, leverage, paid compute, and funding restart
next_action: run only ETF-flow paper cadence checks and capped v10 multi-symbol CPU probe under Contreras gates
---

# Authorized Paper CPU Continuation

## Owner

Montoya owns scope control. Gutierrez owns ETF-flow paper cadence. Ramirez owns the v10 CPU probe. Contreras owns gates and stop rules.

## Objective

Continue the organization work without expanding risk:

- ETF-flow: paper-only, read-only network/API only if necessary, no live orders and no secrets exposed.
- v10 multi-symbol: local CPU only, capped runtime, no GPU/QPU or paid compute.
- Funding: no restart.
- Capital: no live trading, no leverage, no allocation change.

## Evidence Required

For ETF-flow:

- Command/script inspected before execution.
- Confirmation that any network/API use is read-only market/data access only.
- Paper state/log paths and result of the run or blocker.

For v10 CPU probe:

- Commands, seeds, output directories, and resulting `summary.json` files.
- Metrics against the gate from Montoya's cycle review.

For Contreras:

- Confirmation that the cycle stayed inside authorization.
- Continue/narrow/kill recommendation after artifacts exist.

## Deadline

Immediate next cycle. Stop or report blockers instead of expanding scope.

## Stop Rule

Hard blocks:

- live orders,
- live capital deployment,
- leverage or allocation changes,
- paid compute,
- funding restart,
- secrets exposure,
- network/API use unrelated to ETF-flow paper read-only needs.

Operational stop:

- If ETF-flow requires secrets or write/order permissions, stop and report.
- If a v10 seed exceeds 60 minutes, stop and report.
- If evidence is thin, narrow or kill rather than extend by habit.

## Report Format

Each owner writes a vault report with:

- inspected path/command,
- action taken,
- artifact path,
- metrics/result,
- gate decision,
- blocker if any.
