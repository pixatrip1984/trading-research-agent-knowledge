---
type: risk-audit
date: 2026-05-20
owner: contreras
status: open
decision: cycle stayed inside authorization; continue ETF-flow paper, narrow or kill static v10
evidence: ETF-flow used read-only data and paper-state writes; v10 used local CPU and failed robustness gate
next_action: Montoya reports no deployment authority used and issues only narrow follow-up
---

# Authorized Paper CPU Cycle Audit

## Scope

User authorized:

- paper-only continuation;
- local CPU work;
- read-only network/API only if necessary for ETF-flow paper;
- no live capital;
- no leverage;
- no paid compute;
- no funding restart.

## Evidence

ETF-flow:

- `scripts/etf_flow_papertrade.py --dry-run` succeeded with read-only Yahoo/Bybit data.
- `scripts/etf_flow_papertrade.py` was executed without `--notify`.
- State/log paper artifacts were updated.
- Latest signal: z `-1.162`, direction `NONE`, no paper position opened.

v10 CPU:

- Seeds `42`, `44`, `45` completed locally on CPU.
- Output summaries exist under `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed*/summary.json`.
- The 2-of-3 robustness gate failed.

## Risk Finding

No evidence of live order placement, leverage/allocation change, funding restart, paid compute, or secrets exposure.

One operational issue occurred: writing ETF-flow paper state under `/mnt/c/...` needed explicit escalation because the sandbox mounted it read-only. This was within the user's authorized paper-only scope and did not grant live trading authority.

## Decision

Allow continued ETF-flow paper cadence.

Block static v10 multi-symbol from paper/live promotion. It may continue only if narrowed to a specific regime/router hypothesis with a new stop rule.

Funding remains blocked.

## Next Action

Montoya should tell the user:

- ETF-flow is alive again but has no trade yet.
- v10 static multi-symbol failed the gate.
- next useful work is either daily ETF-flow monitoring or one narrow router probe.

## Claim


## Evidence Inspected


## Gap


## Time Cost


## Capital Risk


## Decision


## Demand

