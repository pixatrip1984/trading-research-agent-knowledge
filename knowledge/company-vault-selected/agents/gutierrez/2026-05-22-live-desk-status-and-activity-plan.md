---
type: live-status
date: 2026-05-22
owner: gutierrez
status: tier_b_active_no_full_signal
decision: keep live Tier B runner active; prepare paper/shadow activity probes only, with no live promotion until gates pass
evidence: watchdog_status.json decision ok at 2026-05-22T11:19:33+00:00; read-only Bybit check at 2026-05-22T11:23:24Z; equity 74.67440585, available 74.59454384, open_positions_count 0; live runner 21556 -> 27748; current log has 5 cycles with 0 signals and pos=0/2 through 2026-05-22T11:25Z
next_action: monitor next live cycle around 2026-05-22T11:30Z; run paper/shadow probes before any strategy promotion
---

# Live Desk Status And Activity Plan

## Capital

- Minimum truth source: `/home/dell/space/company-vault/runtime/gutierrez/watchdog_status.json`
- Watchdog timestamp: `2026-05-22T11:19:33+00:00`
- Watchdog decision: `ok`
- Read-only Bybit check timestamp: `2026-05-22T11:23:24Z`
- UNIFIED account equity: `74.67440585 USDT`
- UNIFIED USDT equity: `74.67915532 USDT`
- Available: `74.59454384 USDT`
- Wallet balance: `74.59454384 USDT`
- Current unrealized PnL: `0`
- Current open positions: `0`
- Latest closed PnL row from Bybit: `BTCUSDT`, qty `0.001`, closed PnL `+0.3027435`, updated `2026-05-22T02:20:47.834Z`.

## Activity

- Active tier: `Tier B`
- Rails: max `2` live positions, primary margin `8.00`, secondary margin `4.00`, no leverage increase.
- Controlled live runner: active.
- Live runner process tree: PID `21556`, child PID `27748`.
- Live log group: `data\logs\funding_live_20260522_040915.log`
- Latest live log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260522_040915.log`
- Latest stdout log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/gutierrez_funding_stdout_20260522_040915.log`
- Current live state: `pos=0/2`.

Duplicate-owner check:

- One live funding owner tree is present: `21556 -> 27748`.
- One live funding log group is active: `data\logs\funding_live_20260522_040915.log`.
- Other Python process tree is BTC paper-only: `13052 -> 10008`.
- No live Telegram or alternate funding owner was found in the Windows process query.

## Problem

Current no-fill reason: no full-engine signal.

Current runner log evidence:

- Full-engine cycles in current log: `5`.
- Cycles with `0 senales`: `5`.
- Current position cap/risk blocks: `0`; state remains `pos=0/2`.
- API/rate-limit errors in current live log: `0`.
- Live order/fill/reject attempt lines in current live log: `0`.
- Funding top candidates are neutral: latest top group is `VVVUSDT`, `STGUSDT`, `POPCATUSDT`, all `fr_neutral`.
- BTC Hamiltonian rejected: `z=+0.017(low) al=0.966(OK) curv=19.828(OK) eff=0.033(low)`.
- ESO vol gate logged `BLOCK (quiet zone)` at startup; current funding candidates are neutral even before promotion.

Conclusion: this is valid no-signal behavior, not a runner failure, duplicate-process problem, risk-cap block, API failure, or missed valid signal.

## Activity Improvement Plan

These are paper/shadow/backtest-only improvements. No live promotion is allowed by pressure alone.

### 1. Live Funding Contrarian

Current state:

- Live under Tier B and functioning.
- No full-engine signal in current cycles.
- Strategy is a documented local optimum; no threshold relaxation or symbol expansion.

Reproducible improvement:

```bash
cd /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order
python3 scripts/replay_autotune.py --windows 7 --variant-set compact --skip-phase-a
```

Purpose: compare existing replay variants for activity and net edge without touching the live runner.

Gate:

- GO to shadow only if a variant increases trades/day while keeping net PnL positive after the 0.13% round-trip cost floor across walk-forward windows.
- NO-GO if activity improves but out-of-sample PnL, drawdown, or win rate deteriorates versus current baseline.
- Never promote by lowering P60/EMA/ESO gates in live just to create fills.

### 2. BTC Hamiltonian / BTC Sleeve

Current state:

- Live BTC Hamiltonian source is active inside funding runner, but no signal now.
- BTC paper sleeve is running hourly.
- BTC paper state: `0` open, `2` closed, `133` signal-log rows, latest signal bar `2026-05-22T09:00:00+00:00` did not fire.
- Paper PnL so far: `2` closed, `0.0%` WR, net `-0.530 USDT`.

Reproducible improvement:

```bash
cd /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order
python3 scripts/btc_sleeve_papertrade.py --status
python3 scripts/btc_sleeve_papertrade.py --refresh-features --no-cycle --notional-usd 80 --cost-bps 13
```

Purpose: keep BTC sleeve in paper/shadow and test Tier-B-sized notional accounting without live exposure.

Gate:

- GO to continued paper only while no live capital is touched.
- NO-GO for live promotion until at least `10` closed paper trades, WR `>= 50%`, mean net per trade `>= +0.30%`, and max adverse paper loss remains inside Tier B per-trade SL risk.
- Kill or narrow if the next `8` closed paper trades leave mean net below the cost floor or keep WR below `50%`.

### 3. ETF Flow Paper

Current state:

- Daily paper strategy remains scheduled/runnable.
- State: `0` open, `0` closed, `3` signal rows.
- Latest run: `2026-05-21T21:30:57.945643+00:00`.
- Latest signal: ETF date `2026-05-21`, z `+0.7004`, direction `NONE`, no paper position.

Reproducible improvement:

```bash
cd /mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order
python3 scripts/etf_flow_papertrade.py --dry-run
```

Purpose: keep daily ETF flow fresh and verify whether a multi-day BTC signal appears before considering live deployment.

Gate:

- GO to paper continuation while daily state/log updates after 21:30 UTC.
- NO-GO for live promotion until at least `10` closed paper trades, WR `>= 50%`, mean net per trade `>= +0.30%`, and no data-staleness failures.
- If the task misses the next daily run, fix scheduler before any research expansion.

### 4. fixed6050 Multi-Symbol Shadow

Current state:

- Research/shadow only, not a live Bybit runner.
- Prior local evidence says fixed6050 can generate activity only in narrow checkpoint/threshold bands.

Reproducible improvement:

```bash
cd /home/dell/space/quantum/assets/multi
python3 scripts/eval_existing_multisymbol_checkpoint.py \
  --buy-start 0.55 --buy-end 0.65 --buy-step 0.025 \
  --sell-start 0.45 --sell-end 0.55 --sell-step 0.025 \
  --max-eval-bars 20000 \
  --out-csv research/2026-05-22-fixed6050-shadow-activity.csv \
  --report research/2026-05-22-fixed6050-shadow-activity.md
```

Purpose: CPU shadow audit only; find whether Ramirez's fixed6050 candidate can produce enough legitimate shadow trades without degrading risk.

Gate:

- GO to shadow only if TEST and RECENT both pass the script gates for trade count and PnL.
- NO-GO for live until Contreras gates are explicitly satisfied and overlap with the live funding/BTC exposure is checked.
- Kill or narrow if activity comes only from lower thresholds with unstable RECENT performance.

## Decision

Live decision: GO to keep current Tier B runner active.

Trading decision: NO-GO for manual or forced trade. The controlled runner may execute only if a valid full-engine signal appears and server-side TP/SL is attached after fill.

Research/activity decision: GO for paper/shadow/backtest probes above; NO-GO for live promotion until their gates pass.

## Post-Checkpoint Cycle

The next live cycle arrived before close-out:

- `2026-05-22 04:24:39` local: balance refreshed, account equity `$74.68`, USDT equity `$74.68`, available `$74.59`.
- `2026-05-22 04:25:10` local / `2026-05-22T11:25:10Z`: `Ciclo: 0 senales | pos=0/2`.
- Latest top funding names remain `fr_neutral`.
- No fill, reject, API failure, or runner change was observed in that cycle.

## Next Action

- Monitor next live cycle around `2026-05-22T11:30Z`.
- Escalate immediately if watchdog becomes non-ok, runner PID/log group changes unexpectedly, account equity diverges materially, an open position appears outside rails, API verification fails, or a valid full-engine signal appears but does not execute.
