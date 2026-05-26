---
type: agent-report
date: 2026-05-19
owner: montoya
status: open
decision: continue ETF-flow paper cadence and capped v10 multi-symbol CPU probe; block all risk expansion
evidence: Gutierrez, Ramirez, and Contreras reports created under company-vault/agents
next_action: issue next-cycle directives only for paper cadence and CPU probe
---

# Multi Agent Cycle Review

## Need

The user returned after Montoya launched a bounded work cycle. Montoya must summarize what the agents produced, decide what continues, and keep capital/risk escalation blocked unless the user explicitly authorizes it.

## Result

The cycle produced useful evidence. All three agents created vault reports:

- Gutierrez audited money-facing operational state and found no basis for live promotion.
- Ramirez selected the executable v10 multi-symbol BTC/ETH/SOL CPU probe and rejected PRUEBAS/SHSE as the immediate next experiment.
- Contreras blocked risk expansion and supplied gates for continue, narrow, kill, or escalate.

This is enough to continue a narrow evidence cycle, not enough to deploy anything.

## Evidence

Authoritative reports:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-19-operational-audit.md`
- `/home/dell/space/company-vault/agents/ramirez/2026-05-19-research-probe-selection.md`
- `/home/dell/space/company-vault/agents/contreras/2026-05-19-risk-tempo-audit.md`

Key facts:

- Latest visible Bybit capital evidence is stale: equity `$19.83`, available `$19.82` from local funding log on 2026-05-18, not a current exchange snapshot.
- Funding live stopped cleanly; no restart recommended.
- BTC sleeve paper has 2 closed trades, 0 wins, net about `-$0.530`; no promotion.
- ETF-flow paper is stale since 2026-05-16 but has the best existing validation: 119 signals, 4/4 positive chunks, weighted mean signed return `0.00797`, verdict `VIABLE`.
- Multi-symbol v10 has local executable code and data: 726,624 rows across BTCUSDT, ETHUSDT, SOLUSDT, with CPU-only controls available.
- PRUEBAS/SHSE is not immediate because `torch_geometric` is missing and the trainable SHSE path is not in the Python pipeline.

## Risk

No live capital, leverage, allocation change, expanded symbol scope, paid compute, or broad refactor is authorized.

Current risks:

- Capital/exchange state is not current because no network/API check was authorized.
- ETF-flow has validation but no fresh paper cadence.
- BTC sleeve paper is negative in the first two closed paper trades.
- Multi-symbol v10 may still be seed/threshold overfit until the three-seed capped CPU probe resolves it.

## Decision

Continue only two lines:

1. Gutierrez: restore ETF-flow paper cadence and collect 10 closed paper trades before any live decision.
2. Ramirez: run the capped three-seed v10 multi-symbol CPU probe and summarize `summary.json` into keep, narrow, or reject.

Kill or freeze:

- No funding restart.
- No BTC sleeve promotion.
- No PRUEBAS/SHSE immediate probe until dependencies/data/Python trainable path are resolved.

Contreras remains gatekeeper for evidence quality and risk.

## Next Action

Next-cycle directives should be issued for:

- ETF-flow paper daily run after US ETF close around 21:30 UTC, paper-only, `$50` virtual notional, frozen params. Stop if first 10 closed trades have `WR < 50%` or mean net `< +0.30%`, or if two consecutive scheduled days are missed.
- v10 multi-symbol CPU probe seeds `42`, `44`, `45`, `EPOCHS=1`, `NUM_WORKERS=0`, `MAX_TRAIN_BATCHES=80`, `MAX_EVAL_BARS=25000`, `SIM_MODE=hold`, `HOLD_BARS=12`. Keep alive only if at least 2 of 3 seeds beat the SOL v8f4 PnL reference `+67.66`, have RECENT PnL `>= 0`, RECENT trades `>= 3`, and avoid side imbalance.

No user authority is needed to run these as paper/CPU evidence work. User authority is needed for network/process escalation, scheduler changes outside local scope, live capital, paid compute, or deployment.
