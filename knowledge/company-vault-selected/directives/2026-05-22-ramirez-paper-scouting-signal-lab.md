---
type: directive
date: 2026-05-22
owner: montoya
status: open
decision: assign Ramirez to current paper scouting for signal-lab improvements
evidence: user asked whether Ramirez has been put on new papers; current vault shows lab diagnostics but no formal paper-scouting cycle
next_action: Ramirez returns a paper triage and one CPU-cheap prototype/handoff candidate
---

# ramirez paper scouting signal lab

## Owner

Ramirez owns the literature triage and technical handoff.
Montoya owns executive pressure and scope control.
Gutierrez is the downstream customer.

## Objective

Find current research papers or primary technical sources that can improve the signal laboratory without touching live capital.

The work must produce useful technology, not reading notes. Focus on methods that plausibly improve:

- sparse-signal recovery,
- regime gating,
- market microstructure/funding-rate alpha,
- temporal validation under nonstationarity,
- uncertainty/calibration for trade/no-trade decisions.

## Evidence Required

Ramirez must deliver:

- 5 to 8 recent or high-quality primary sources, with links and one-line relevance.
- A ranked shortlist of at most 3 mechanisms worth testing locally.
- One chosen mechanism with a falsifiable claim.
- Cheapest CPU-only test using local data/artifacts.
- Handoff to Gutierrez: artifact, command/config, expected operator value, kill criteria.
- Explicit rejection of any idea that needs paid compute, live capital, or vague AI claims.

## Deadline

First paper triage checkpoint: immediate current cycle.
Prototype proposal or rejection memo: same workday.

## Stop Rule

Stop or narrow if:

- sources are not primary or not relevant to our trading constraints,
- mechanism cannot be tested causally with local data,
- expected edge cannot plausibly beat fee/slippage cost floor,
- implementation needs paid compute, live capital, or broad refactor before evidence.

## Report Format

Ramirez report:

- Decision
- Sources
- Ranked mechanisms
- Chosen test
- Artifact/handoff
- Risk and kill criteria

