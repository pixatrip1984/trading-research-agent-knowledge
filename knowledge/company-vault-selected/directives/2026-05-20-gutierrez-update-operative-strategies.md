---
type: directive
date: 2026-05-20
owner: montoya
status: open
decision: pressure Gutierrez to update and verify every operative paper strategy because no trades have occurred
evidence: user reports no operations so far and suspects operative strategies are stale; recent reports show BTC paper alive but no-signal, ETF scheduler restored, fixed6050 only planned, and duplicate BTC loops unresolved
next_action: Gutierrez produces a full operative-strategy freshness ledger and performs safe paper-only updates before Montoya review
---

# Gutierrez Operative Strategy Update

## Executive Order

No more passive waiting for signals. Gutierrez must inspect every operative
strategy, update stale data/cadence/caches where safe, and prove each strategy
is either fresh and honestly no-signal or blocked by a named operational issue.

## Active Constraints

- Paper-only unless the user explicitly authorizes live deployment.
- No live orders.
- No leverage or allocation changes.
- No funding restart.
- No paid compute.
- No secrets in reports.
- No threshold relaxation just to manufacture trades.
- Read-only market/API access is allowed only when necessary for paper data
  freshness.

## Scope

Gutierrez owns the money-facing repo:

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order`

Strategies to classify at minimum:

- BTC sleeve paper runner.
- ETF-flow paper scheduler/runner.
- fixed6050 shadow/paper candidate from Ramirez.
- Any other currently operative, scheduled, or intended paper strategy found in
  the repo.
- Funding/live runners must be reported as stopped or blocked unless the user
  separately authorizes restart.

## Required Work

1. Build an operative-strategy ledger:
   - strategy name,
   - status: running, scheduled, manual, stopped, planned, blocked,
   - latest state timestamp,
   - latest market/data timestamp,
   - latest signal timestamp,
   - open/closed paper positions,
   - recent signal count,
   - fired/rejected/no-signal counts,
   - freshness verdict,
   - next action.

2. Update what is stale:
   - refresh paper data/caches,
   - run safe paper-only one-shot checks where applicable,
   - verify scheduler entries,
   - clean duplicate paper process only if a single safe owner can be preserved,
   - prepare isolated fixed6050 shadow audit inputs if gates are satisfied.

3. Explain no-trade cause per strategy:
   - no signal,
   - stale data,
   - scheduler miss,
   - duplicate process risk,
   - rejected order,
   - risk block,
   - missing dependency,
   - strategy not actually operative.

4. Produce a next move:
   - keep,
   - restart paper,
   - schedule,
   - shadow audit,
   - patch operational bug,
   - hand to Ramirez,
   - escalate to user,
   - kill.

## Deadline

Initial report due by `2026-05-21 01:00 UTC`.

If a long-running check is needed, Gutierrez must still report the partial
ledger and exact next verification time instead of staying silent.

## Stop Rule

Stop immediately and report if the next action requires:

- live capital,
- funding restart,
- leverage or allocation change,
- paid compute,
- secrets,
- lowering thresholds without backtest/paper evidence,
- modifying live-order paths.

## Report Back

Gutierrez must write:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-operative-strategy-freshness-ledger.md`

The report must distinguish "fresh no-signal" from "stale/blocked".
