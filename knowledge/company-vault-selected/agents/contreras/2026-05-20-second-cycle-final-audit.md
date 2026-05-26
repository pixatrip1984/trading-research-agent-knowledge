---
type: risk-audit
date: 2026-05-20
owner: contreras
status: complete
decision: activity partially back; accept Ramirez evaluator as lab improvement for paper/shadow audit only; keep ETF scheduling and live-risk changes blocked
evidence: reviewed Ramirez fixed6050 evaluator report/artifacts, Gutierrez paper cadence reliability report, prior Contreras addendum, BTC/ETF logs, and fixed6050 sweep outputs
next_action: Montoya may direct Gutierrez to run a gated paper/shadow audit after operational cadence proof; no live capital or threshold relaxation
---

# Second Cycle Final Audit

## Compact Decision

Activity is **partially back**.

BTC sleeve paper is alive by state/log evidence through `2026-05-20 12:36 UTC`.
That is enough to classify recent BTC no-trade behavior as strategy no-signal,
not observed infrastructure failure. It is not enough to claim durable process
supervision because PID proof is still missing.

ETF-flow is still the operational gap. The strategy can run manually and its
latest no-trade result is valid threshold filtering, but scheduler state is
unverified and only two ETF signal-log dates exist: `2026-05-16` and
`2026-05-20`.

Ramirez's `fixed6050` threshold evaluator is accepted as a useful lab
improvement and as a candidate for Gutierrez paper/shadow audit only. It is not
a deployment approval and not permission to edit live/paper runner thresholds
without a separate gated audit.

## Evidence Reviewed

- `/home/dell/space/company-vault/agents/ramirez/2026-05-20-fixed6050-threshold-evaluator.md`
- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-paper-cadence-reliability.md`
- `/home/dell/space/company-vault/agents/contreras/2026-05-20-activity-pressure-audit-addendum.md`
- `/home/dell/space/quantum/assets/multi/scripts/eval_existing_multisymbol_checkpoint.py`
- `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.csv`
- `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.md`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/btc_sleeve_papertrade.log`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`

Current audit time was `2026-05-20T12:57:59Z`, before Gutierrez's later
`13:45 UTC` BTC check and `21:30 UTC` ETF-flow scheduling gate were due.

## Ramirez Verdict

Acceptable as lab improvement: yes.

The evaluator is reproducible, local CPU, read-only against an existing
checkpoint and local CSV, and produced concrete artifacts. The reported best
row was confirmed in the CSV:

- BUY threshold `0.600`, SELL threshold `0.475`.
- TEST: `242` trades, `53.72%` WR, `+308.5833` PnL, PF `1.3373`.
- RECENT: `30` trades, `46.67%` WR, `+69.7654` PnL, PF `2.0282`.
- Gate pass count: `12/289` threshold pairs.

Risk: RECENT win rate is below 50%, and the best row is threshold selection on
historical score traces. It can justify a paper/shadow audit; it cannot justify
live capital, automatic runner edits, or claims of gains.

## Gutierrez Verdict

BTC paper:

- Operationally alive enough by logs/state.
- Latest verified cycle in this audit: `2026-05-20 12:36 UTC`.
- No-trade classification: strategy no-signal.
- Remaining weakness: PID/process supervision proof is still absent.

ETF-flow:

- Strategy no-signal classification is valid for the latest manual run:
  `z=-1.162` vs `+/-1.5`.
- Operational cadence is not fixed until the daily scheduler is verified or the
  `21:30 UTC` post-close run is observed.

## Gates Before Gutierrez Runs Any fixed6050 Paper/Shadow Candidate

Gutierrez may not run the `fixed6050` candidate as a paper/shadow candidate
until these gates are satisfied:

1. Operational cadence gate: BTC paper has the next expected hourly state/log
   update after `12:36 UTC`, and ETF-flow has either verified scheduler state
   or a completed post-close run at/after `21:30 UTC`.
2. Isolation gate: the `fixed6050` audit must write to a separate shadow/paper
   artifact path; no edits to live runners, live thresholds, funding scripts, or
   production state files.
3. Frozen config gate: thresholds are predeclared as `B>=0.600`, `S>=0.475`,
   checkpoint path is fixed, dataset/source is named, and no threshold tuning is
   allowed after seeing paper results.
4. Cost gate: results must include realistic fees/slippage/cost floor and net
   PnL after costs. Gross PnL is not evidence.
5. Activity gate: report trades/day, zero-trade periods, rejects, blocked
   orders, missing data, and side balance. Sparse activity must be classified,
   not hidden.
6. Risk gate: open paper exposure, max concurrent paper positions, stop path,
   and kill switch must be documented before the first run.
7. Stop rule: stop if RECENT-like paper/shadow activity falls below 10 trades
   over an equivalent 60-day window, net PnL turns negative after costs, side
   dominance is unacceptable, session freshness fails, or any live-capital path
   is touched.

## Still Blocked Before Trades/Gains Can Be Claimed Honestly

- Live capital, leverage, allocation changes, funding restart, paid compute,
  and secrets/notification expansion remain blocked.
- Activity manufactured by weakening thresholds or safety remains blocked.
- ETF-flow scheduler proof remains blocked/pending until the `21:30 UTC` run or
  task verification exists.
- BTC PID proof remains pending for durable supervision, though not for
  no-trade classification.
- BTC sleeve paper has `2` closed trades and both are losers; it is telemetry,
  not edge.
- ETF-flow has `0` closed paper trades; it has no paper expectancy yet.
- `fixed6050` is a shadow/paper audit candidate, not a gain claim, until
  Gutierrez produces cost-adjusted paper/shadow evidence under the gates above.

## Final Gate For Montoya

Continue the pressure cycle only as paper/local CPU.

Deadline: `2026-05-20 21:45 UTC`.

Pass condition:

- BTC shows the next hourly state/log update after `12:36 UTC`.
- ETF-flow scheduler is verified or a post-close paper run completes by
  `21:45 UTC`.
- Gutierrez submits a `fixed6050` paper/shadow audit plan satisfying the seven
  gates above before running it.

Fail condition:

- If ETF-flow misses the `21:30 UTC` cadence again, narrow Gutierrez to
  operations-only until cadence is reliable.
- If `fixed6050` is run without isolation, fixed thresholds, cost accounting,
  or stop rules, reject the result as false progress.
- If anyone asks for live capital or relaxed safety to satisfy the user's demand
  for trades, escalate to the user and block the action.
