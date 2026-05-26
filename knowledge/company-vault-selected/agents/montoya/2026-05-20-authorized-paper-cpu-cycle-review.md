---
type: agent-report
date: 2026-05-20
owner: montoya
status: open
decision: continue ETF-flow paper cadence; reject static v10 multi-symbol promotion
evidence: ETF-flow paper state updated and v10 three-seed CPU probe completed
next_action: monitor ETF-flow daily; only consider a narrow v10 regime/router probe
---

# Authorized Paper CPU Cycle Review

## Need

The user authorized paper-only work, local CPU, and read-only network/API only if necessary for ETF-flow paper. The user did not authorize live capital, leverage, paid compute, or funding restart.

## Result

The authorized cycle completed.

ETF-flow:

- Paper runner executed with read-only Yahoo/Bybit data.
- No Telegram notification was used.
- No live order path was used.
- Latest signal did not fire: z `-1.162`, direction `NONE`.
- Paper state now has two logged days and zero open/closed positions.

v10 multi-symbol:

- Seeds `42`, `44`, and `45` completed on local CPU.
- Gate failed: `0/3` clean passes.
- Static v10 multi-symbol is rejected as a paper/live candidate.

## Evidence

Reports:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-etf-flow-paper-cadence-run.md`
- `/home/dell/space/company-vault/agents/ramirez/2026-05-20-v10-multisymbol-cpu-probe-results.md`
- `/home/dell/space/company-vault/risk/2026-05-20-authorized-paper-cpu-cycle-audit.md`

ETF-flow artifacts:

- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/etf_flow_papertrade_state.json`
- `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/etf_flow_papertrade.log`

v10 artifacts:

- `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed42/summary.json`
- `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed44/summary.json`
- `/home/dell/space/quantum/assets/multi/checkpoints/ramirez_probe_v10_hold_seed45/summary.json`

## Risk

No live capital, leverage, allocation change, funding restart, paid compute, or secrets exposure occurred.

The v10 run created/reused a local feature cache at:

- `/home/dell/space/quantum/assets/multi/.cache/v9_features_8dbd60b969.pkl`

That cache is large and should remain a research artifact unless the user wants cleanup.

## Decision

Continue ETF-flow paper cadence. It is alive again, but has no trade evidence yet.

Reject static v10 multi-symbol as a paper/live candidate. The evidence is unstable by seed and fails RECENT/TEST robustness.

Do not restart funding.

## Next Action

Default next move:

- run ETF-flow paper daily after US ETF close;
- wait for actual closed paper trades;
- stop or review after 10 closed trades.

Optional research-only next move:

- one narrow v10 regime/router probe, not another broad static-threshold rerun.
