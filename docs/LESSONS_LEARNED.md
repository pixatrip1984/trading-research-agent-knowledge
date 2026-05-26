# Lessons Learned

## What To Preserve

- Prefer executable evidence over architecture descriptions.
- Keep branch hypotheses isolated until they pass their own gates.
- Report TEST and RECENT together.
- Preserve negative results; they prevent expensive loops.
- Use CPU probes before GPU runs whenever the change can be falsified cheaply.

## Machine Learning Lessons

- Imitation learning is useful, but expert labels are not enough. The expert can show
  huge theoretical PnL while the learned policy fails under realistic selection.
- Naive RL repeatedly damaged models that were promising after IL. Before trying RL
  again, redesign the reward around execution horizon, costs, drawdown, and activity.
- Threshold and acceptance policy matter as much as model architecture. Several useful
  gains came from contextual acceptance, not retraining.
- Validation windows can lie. VAL May-Oct 2025 did not reliably represent TEST
  Nov 2025-Feb 2026 in the SOLUSDT stack.
- Ranking/percentile policies did not rescue weak raw models by themselves.
- MFE prediction alone is not an EV model; favorable excursion can still be noise.

## Strategy Lessons

- Do not solve frequency by globally lowering thresholds.
- Price-regime context was the most useful acceptance dimension found in SOLUSDT 5m.
- `bb_pos` extremes beat several attempted gates: `delta_ratio`, `price_pos_288`,
  persistence, margin-vs-HOLD, and generic time filters.
- Multi-symbol context is promising only if it survives TEST and RECENT. BTC/ETH
  features improved some VAL behavior but generalization remained weak.
- For QHO/Laplace mean reversion, static equilibrium is a hard precondition, not a nice
  filter.

## Data And Evaluation Lessons

- Align labels and simulator horizon. A triple-barrier label cannot be judged with a
  next-bar close without distorting conclusions.
- Treat RECENT inactivity as a failure unless the strategy is explicitly intended to
  be rare.
- Separate expert performance from learned-policy performance in every report.
- When backtest logic changes, rerun comparable variants together and compare against
  a fixed gate.

## Operational Lessons

- Structured `session.json` and append-only JSONL logs are better than plain logs for
  live or paper loops.
- Colocate runtime artifacts with the script that creates them.
- Do not promote a model because it looks good in a single terminal stream; verify
  process state and persisted artifacts.

## Red Flags For Future Agents

- A README says a hypothesis is implemented, but code paths do not call it.
- A model improves VAL while TEST/RECENT get worse.
- A branch silently uses main-branch assumptions.
- A script depends on a checkpoint or data file that is not in the repo.
- A strategy only works after reducing trade count to almost zero.
