---
type: risk-audit
date: 2026-05-19
owner: contreras
status: provisional
decision: block risk expansion; continue one bounded evidence cycle only
evidence: inspected Montoya multi-agent directive, operating rhythm, Montoya charter, and current agent report folders
next_action: Montoya applies these gates when Gutierrez and Ramirez report back
---

# Risk Tempo Audit - Gutierrez/Ramirez Work Cycle

## Claim

Montoya launched one bounded work cycle across Gutierrez, Ramirez, and
Contreras. The cycle is valid only if it produces evidence, not activity:
Gutierrez must return money-facing operational facts and one practical next
test; Ramirez must return one falsifiable technical opportunity or rejection;
Contreras must define the gates Montoya uses when the user returns.

## Evidence Inspected

- `company-vault/directives/2026-05-19-multi-agent-work-cycle.md`
- `company-vault/process/operating-rhythm.md`
- `company-vault/agents/montoya/2026-05-19-charter.md`
- `company-vault/agents/` current report inventory

No Gutierrez or Ramirez report was present at audit time. This report is
therefore a provisional gate set, not a verdict on specialist output.

## Risk Register

| Risk | Current state | Gate |
| --- | --- | --- |
| Capital | No specialist capital snapshot yet. Live trades, allocation changes, leverage changes, and expanded symbol scope remain blocked. | Gutierrez must state capital/exposure or explicitly mark it unknown before any money-facing recommendation is accepted. |
| Evidence | Specialist reports are absent. Montoya has a directive but not the evidence it requires. | No continuation beyond this focused cycle without artifacts in the Gutierrez and Ramirez vault folders. |
| Trading | A process/log snapshot alone is not edge. A next test without fees, slippage, drawdown, rejects, stop path, and owner is weak evidence. | Gutierrez must provide process/log/state paths, risk constraints, cost reality, failure reasons, and one next test with stop criteria. |
| Research | A technical idea without inspected code/data path, baseline, leakage check, compute budget, and kill condition is not usable. | Ramirez must provide a falsifiable claim, downstream customer, cheapest CPU-first test, baseline, artifact path, and rejection rule. |
| Compute | Paid compute escalation is not authorized. Broad refactors are outside this cycle. | CPU-first only unless the user explicitly approves spend or strategic expansion. |
| Tempo | A cycle that produces no artifact, killed hypothesis, benchmark, risk reduction, or clearer decision is operating loss. | Hard stop at the next user check-in if evidence remains thin. |

## Weak Evidence Flags

- "We are working on it" without a file path, command, metric, or killed line.
- Gutierrez reports signals but omits fees, slippage, drawdown, rejects, stop
  path, or capital/exposure state.
- Ramirez reports theory but omits baseline, split, leakage/overfit controls,
  CPU budget, reproducible command, or kill condition.
- Either specialist proposes live capital, paid compute, broad refactor, or
  strategic pivot inside this bounded cycle.
- Any report that cannot answer: inspected what, learned what, supported by
  which evidence, next decision, owner, deadline, stop rule.

## Deployment, Compute, And Capital Blocks

Blocked until explicit user authority:

- live capital deployment;
- leverage increase;
- allocation increase;
- expanded live symbol scope;
- paid compute/API escalation;
- bypassing paper/shadow evidence;
- accepting a known major risk;
- changing core organization direction.

Blocked until evidence exists, even for internal continuation:

- trading line without cost-adjusted net result, drawdown awareness, and stop path;
- research line without falsifiable claim, baseline, and kill condition;
- process continuation without a vault artifact and named next owner.

## Recommendation Framework For Montoya

**Continue** only if both specialist reports arrive with concrete artifacts and
no blocked action: Gutierrez has operational state plus one constrained next
test; Ramirez has inspected evidence plus one CPU-first probe or rejection.

**Narrow** if only one line produces executable evidence, or if either line is
too broad to decide inside one more cycle. Montoya should narrow to the
smallest test that can produce a metric, killed hypothesis, or risk reduction.

**Kill** if a line lacks a local evidence path, baseline, stop rule, or
artifact after this cycle. Also kill if the line asks for more time without
buying profit, paper-measured improvement, risk reduction, bug fix, benchmark,
handoff, or clearer executive decision.

**Escalate** only if the next decision requires the user: live capital, paid
compute, major risk acceptance, priority change, allocation/leverage change, or
strategic pivot.

## Demands

Gutierrez must report to:
`/home/dell/space/company-vault/agents/gutierrez/`

Required artifact:

- current process/log/state inventory;
- capital, exposure, and risk constraints, or explicit unknowns;
- reason for inactivity or risk: no signal, weak signal, over-filtering, infra
  failure, risk lockout, data issue, or strategy expectancy failure;
- one practical next test with stop criteria, owner, and stop path;
- no live-capital request inside this cycle.

Ramirez must report to:
`/home/dell/space/company-vault/agents/ramirez/`

Required artifact:

- inspected code/data/docs path;
- falsifiable claim or rejection;
- downstream customer for the work;
- cheapest CPU-first probe design;
- baseline and leakage/overfit checks;
- compute/time budget;
- artifact or reproducible command;
- kill condition.

## Decision

Provisional decision: block risk expansion and continue only the bounded
evidence cycle Montoya already launched.

Contreras does not approve live capital, paid compute, allocation changes,
leverage changes, or strategic pivots from this cycle. Montoya should treat
missing reports at the next user check-in as failed tempo and either narrow the
work sharply or kill the line.
