---
type: risk-audit
date: 2026-05-20
owner: contreras
status: complete
decision: active paper no-trade is mostly fresh no-signal; fixed6050 may move to isolated setup only; live/risk activity remains blocked
evidence: reviewed Montoya directive, Gutierrez operative-strategy freshness ledger, BTC/ETF local state logs, ETF task stdout/stderr, and prior scheduler/fixed6050 report
next_action: require fresh Windows proof before BTC cleanup/supervision claims; require isolated fixed6050 setup packet before any shadow run
---

# Operative Strategy Freshness Audit

## Decision For Montoya

Current decision at `2026-05-21T00:26Z`: Gutierrez delivered a ledger that is
final enough for audit under the executive compression order. This is not tempo
failure. The remaining issue is evidence quality, not silence.

No-trade classification: **mostly fresh no-signal for the active paper
runners, incomplete evidence for process supervision, and blocked/not operative
for fixed6050**.

- BTC sleeve paper: fresh by state/log/cache through `2026-05-20 23:38 UTC`;
  no-trade is fresh no-signal. Process proof is incomplete because fresh Windows
  PID query failed; prior evidence of duplicate loops is stale but still a
  risk.
- ETF-flow paper: fresh by 22:33 UTC state/log/task stdout; no-trade is fresh
  no-signal under frozen `+/-1.5` threshold. Fresh scheduler query failed, so
  scheduler state is supported by prior creation/verification plus local task
  output, not a fresh Windows query.
- fixed6050: not operative. It is a planned shadow candidate only; no isolated
  output directory exists and no shadow run was started.
- Other scripts: Gutierrez inspected/discovered broad repo strategy scripts and
  classified them as research/manual/live-blocked rather than active paper
  runners. He updated/verified the currently operative paper strategies
  (`BTC sleeve` and `ETF-flow`) and inspected the current candidate
  (`fixed6050`). He did not execute or refresh every historical research script,
  and that is acceptable only because they are not operative paper strategies.

## Gutierrez Evidence Quality

Useful evidence:

- Required ledger exists:
  `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-operative-strategy-freshness-ledger.md`
- BTC ledger includes state timestamp, market/cache timestamp, signal timestamp,
  open/closed paper counts, signal counts, fired/opened/rejected/no-signal
  counts, freshness verdict, and next action.
- ETF ledger includes state/log/task stdout timestamps, ETF data date, z-score,
  fired flag, open/closed paper counts, aggregate no-signal counts, freshness
  verdict, and next action.
- fixed6050 is correctly marked planned/not operative, with no shadow runner,
  no isolated output directory, and no paper positions.
- Funding/live paths are treated as blocked under this directive.

Weak evidence:

- Fresh Windows PID proof failed from WSL. Duplicate BTC loop cleanup is not
  safe until current PIDs can be listed.
- Fresh Task Scheduler query failed from WSL. ETF cadence is supported by prior
  scheduler evidence and a 22:33 UTC task run, but not by a fresh scheduler
  query.
- The "other strategies" section is a classification/discovery pass, not proof
  that every research script has a runnable freshness state. That is acceptable
  only because the directive asked for operative/scheduled/intended paper
  strategies, not every backtest file.

## Duplicate BTC Loop

Decision: hygiene and reliability risk, not a blocker for no-trade
classification.

It is a blocker for claiming clean supervised operations and should be fixed
before leaving the system unattended long term or adding another paper/shadow
runner. Do not kill any PID from stale evidence. Cleanup is allowed only after a
fresh Windows process list identifies the duplicate and a single owner to
preserve.

Gate: after cleanup, BTC must produce the next hourly state/log update before
the cleanup is considered successful.

## fixed6050 Gate

Decision: allowed to move to **isolated shadow setup only**; still blocked from
paper/shadow run.

Allowed next action:

- create isolated artifact directory and manifest;
- freeze checkpoint and thresholds `B>=0.600`, `S>=0.475`;
- define source data, cost/slippage model, paper notional, max exposure,
  stop path, kill switch, and no-live-order import boundary.

Blocked until Contreras accepts setup evidence:

- running the fixed6050 shadow audit;
- scheduling it;
- editing live/paper thresholds;
- writing into production paper state;
- claiming gains.

## Hard Blocks

Still blocked:

- live capital;
- funding restart;
- leverage or allocation changes;
- paid compute;
- secrets in reports or commands;
- threshold relaxation to force trades;
- modifying live-order paths;
- claims of gains before cost-adjusted paper/shadow evidence.

## Final Gates

1. BTC duplicate loop: hygiene and supervision risk. It is not a blocker for
   no-trade classification, but it blocks claims of clean supervised operations.
   Do not kill any PID until a fresh Windows process list identifies the owner
   to preserve and the duplicate to stop. After cleanup, require the next hourly
   BTC state/log update.
2. ETF scheduler: sufficient for current no-trade classification because local
   task stdout and state/log prove a 22:33 UTC paper run. Still incomplete for
   durable scheduler assurance because fresh `schtasks` query failed through WSL
   interop. Next automatic-run proof remains due at `2026-05-21T21:45Z`.
3. fixed6050: may move to isolated shadow setup only. It may not run until
   Contreras sees a setup packet with manifest path, isolated output directory,
   frozen `B>=0.600` and `S>=0.475`, fixed checkpoint/data, cost model, max
   paper exposure, stop path, kill switch, and no live-order import boundary.
4. Scope: Gutierrez updated/verified current operative paper strategies, not
   every historical/research strategy. If Montoya wants deeper coverage, the
   next directive should be a research/replay inventory, not an activity
   freshness audit.
