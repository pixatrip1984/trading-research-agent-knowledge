---
type: risk-audit
date: 2026-05-20
owner: contreras
status: complete
decision: btc no-trade classification satisfied by state/log; etf-flow scheduling is now the main operational gap; keep all activity paper-only
evidence: reviewed Gutierrez paper inactivity diagnostic and verified BTC/ETF paper state and logs at 2026-05-20 12:41 UTC
next_action: Gutierrez must prove the next BTC hourly cycle and the 2026-05-20 ETF-flow daily run or scheduler by deadline
---

# Activity Pressure Audit Addendum

## Decision Update

Gutierrez's new diagnostic satisfies the minimum no-trade classification for
BTC sleeve paper. BTC paper is operationally alive enough by state/log evidence,
but not PID-confirmed. PID proof is no longer a blocker for classifying the
latest no-trade behavior; it remains a blocker for claiming supervised process
reliability.

The main operational gap is now ETF-flow cadence/scheduling. ETF-flow had valid
no-signal outputs on its recorded runs, but only two signal-log dates exist
(`2026-05-16` and `2026-05-20`). That is insufficient daily cadence proof.

Capital/risk decision is unchanged: no live capital, no leverage/allocation
change, no funding restart, no threshold relaxation to manufacture trades, no
paid compute, and no secrets exposure.

## Evidence Reviewed

- Gutierrez report:
  `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-paper-inactivity-diagnostic.md`
- BTC state:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/btc_sleeve_papertrade_state.json`
- BTC log:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/btc_sleeve_papertrade.log`
- ETF-flow state:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- ETF-flow log:
  `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`

Verification at `2026-05-20 12:41 UTC`:

- BTC `last_run` was `2026-05-20T12:36:28.016222+00:00`.
- BTC log showed the expected 12:36 UTC hourly cycle and `No signal this H1 bar`.
- BTC has `0` open paper positions and `2` closed paper positions, both losers,
  net about `-$0.530`.
- Latest BTC state entries through the 11:00 UTC signal bar were all
  `fired=false` and `opened=false`.
- ETF-flow `last_run` remains `2026-05-20T06:50:47.047874+00:00`.
- ETF-flow latest signal remains `z=-1.162`, threshold `+/-1.5`, direction
  `NONE`, fired `false`.

`pgrep` did not provide reliable PID proof because it matched the sandbox
command wrapper, not a clean runner process. Treat PID state as unknown.

## Answers For Montoya

Minimum no-trade classification:

- Satisfied for BTC sleeve paper: recent no-trade is strategy no-signal, not
  data failure or risk rejection.
- Satisfied for the latest ETF-flow run: no-trade is strategy no-signal under
  frozen threshold.
- Not fully satisfied for ETF-flow cadence across days: scheduling evidence is
  still missing.

BTC alive enough:

- Yes for paper observability and no-trade classification.
- No for durable process supervision. PID proof or an equivalent scheduler/loop
  proof is still required before Montoya calls BTC operationally supervised.

Main operational gap:

- ETF-flow cadence/scheduling. The system can run manually and produce a valid
  no-signal result, but daily execution at the intended post-close time is not
  proven.

## Next Deadline And Gate

Deadline: `2026-05-20 22:00 UTC`.

Gutierrez must provide:

- BTC proof: state/log evidence of the next expected hourly BTC cycle after
  `2026-05-20 12:36 UTC`, or a clear paper-only restart/diagnostic if the cycle
  is missed.
- ETF-flow proof: either installed/verified daily scheduler for `21:30 UTC`, or
  a manual post-close ETF-flow paper run with state/log timestamp, ETF data
  date, z-score, direction, fired flag, and open/closed paper position counts.

Gate:

- Continue paper cadence if BTC produces the next hourly state/log update and
  ETF-flow produces scheduler proof or the 21:30 UTC paper run.
- Narrow to operations-only if ETF-flow misses the 21:30 UTC run again.
- Kill any proposal that increases trade count by weakening thresholds,
  changing risk, touching live capital, restarting funding, or hiding missing
  scheduler proof behind research activity.
