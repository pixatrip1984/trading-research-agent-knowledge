---
type: directive
date: 2026-05-19
owner: montoya
status: open
decision: launch one bounded work cycle across Gutierrez, Ramirez, and Contreras
evidence: each agent must produce one vault report with concrete findings or a kill/narrow recommendation
next_action: Montoya reviews reports and returns an executive brief to the user
---

# Multi Agent Work Cycle

## Owner

Montoya owns the cycle. Gutierrez, Ramirez, and Contreras each own one separate artifact.

## Objective

Put the organization back into motion without touching live capital or expanding risk. The cycle should produce useful evidence, not activity theater:

- Gutierrez audits money-facing operational state and identifies one practical next test.
- Ramirez selects one technical/research opportunity and reduces it to a CPU-first probe or rejection.
- Contreras audits risk, evidence quality, and tempo across both lines.

## Evidence Required

Minimum evidence before this cycle is considered useful:

- Gutierrez: current process/log/artifact state, capital/risk constraints, one next test with stop criteria.
- Ramirez: inspected code/data/docs path, candidate hypothesis or rejection, minimal CPU probe design.
- Contreras: explicit risk gates, weak-evidence flags, recommendation to continue, narrow, or kill each line.

Vault reports must live under:

- `/home/dell/space/company-vault/agents/gutierrez/`
- `/home/dell/space/company-vault/agents/ramirez/`
- `/home/dell/space/company-vault/agents/contreras/`

## Deadline

Initial reports due by the next user check-in, with a hard stop after one focused work cycle if evidence is thin.

## Stop Rule

No live trades, leverage changes, allocation changes, paid compute escalation, or broad refactors. If an agent cannot find executable evidence within the local workspaces, they must report that plainly and narrow the task.

## Report Format

Each report must answer:

- What was inspected?
- What changed or was learned?
- What evidence supports it?
- What should Montoya continue, narrow, kill, or escalate?
