# Reproduction Policy

## Artifact Policy

Excluded on purpose:

- Model checkpoints: `.pt`, `.pth`
- Feature/data caches: `.pkl`, `.pickle`, `.npy`, `.npz`
- Downloadable market data: `.csv`, `.parquet`, `.zip`
- Runtime logs and large generated images

Included on purpose:

- Scripts
- Research notes
- Small JSON summaries/results
- Test files
- Configuration and runbooks

## Rebuild Order

1. Inspect the script for expected data paths and environment variables.
2. Regenerate or download data into local ignored `data/` folders.
3. Run CPU smoke probes before long training.
4. Save new outputs outside this repo or in ignored artifact folders.
5. Promote only compact summaries and notes back into the knowledge pack.

## Minimum Reporting Gate

Every future experiment should report:

- Symbol and timeframe
- Data range and split boundaries
- Label horizon and simulator horizon
- Fees/slippage assumptions
- TEST PnL, trades, WR, max drawdown, profit factor
- RECENT PnL, trades, WR
- Whether the result is learned-policy performance or expert-label performance
- Exact command or config needed to rerun

## Suggested Gates

For SOLUSDT 5m F4-like research, keep using this gate until intentionally replaced:

- `WR >= 55%`
- `TEST PnL > +10`
- `RECENT trades >= 3`

For exploratory branches:

- A negative CPU probe is enough to pause a line.
- A positive VAL-only result is not enough to escalate.
- GPU escalation requires a clear CPU-positive or theory-critical reason.
