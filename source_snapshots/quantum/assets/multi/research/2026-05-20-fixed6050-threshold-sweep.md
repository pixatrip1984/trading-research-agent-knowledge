# fixed6050 threshold evaluator

- Checkpoint: `/home/dell/space/quantum/assets/multi/checkpoints/v10_forward_quality_fixed6050_ep2_seed42_COLAB/model_final.pt`
- Data: `/home/dell/space/quantum/assets/multi/data/BTCETHSOL_5min_2024_2026.csv`
- Output CSV: `/home/dell/space/quantum/assets/multi/research/2026-05-20-fixed6050-threshold-sweep.csv`
- Architecture: `v10`
- CPU runtime: 39.6s
- Data span: 2024-01-01 00:00:00+00:00 -> 2026-04-20 23:55:00+00:00 (242,208 bars per symbol)
- Features: SOL=76 BTC=15 ETH=15
- TEST split: 2025-11-01 00:00:00+00:00 -> 2026-02-28 23:55:00+00:00 (34,560 bars)
- RECENT split: 2026-02-19 23:55:00+00:00 -> 2026-04-20 23:55:00+00:00 (17,281 bars)

## Gate

- Gate: TEST trades >= 100, RECENT trades >= 10, TEST PnL >= 0.0, RECENT PnL >= 0.0
- Passing thresholds: 12/289
- Decision: handoff_candidate

## Checkpoint fixed threshold

- Saved threshold: B>=0.600 S>=0.500
- Saved best_test: {'pnl': np.float64(237.3581), 'n_trades': 190, 'win_rate': 50.0, 'profit_factor': 1.3016}
- Saved best_recent: {'pnl': np.float64(37.0401), 'n_trades': 14, 'win_rate': 50.0, 'profit_factor': 1.7965}
- Recomputed: B>=0.600 S>=0.500 | TEST n=190 WR=50.00% PnL=+237.36 PF=1.30 | RECENT n=14 WR=50.00% PnL=+37.04 PF=1.80

## Best sweep row

- B>=0.600 S>=0.475 | TEST n=242 WR=53.72% PnL=+308.58 PF=1.34 | RECENT n=30 WR=46.67% PnL=+69.77 PF=2.03

## Score Distributions

### TEST

- BUY max=0.7480 p99=0.6206 p95=0.5166 p90=0.4594 median=0.2202
- SELL max=0.7058 p99=0.5639 p95=0.4792 p90=0.4297 median=0.2004

### RECENT

- BUY max=0.6112 p99=0.5008 p95=0.4424 p90=0.3988 median=0.1840
- SELL max=0.6397 p99=0.4800 p95=0.4039 p90=0.3538 median=0.1666

## Top 10 Rows

| buy_thr | sell_thr | test_n | test_wr | test_pnl | test_pf | recent_n | recent_wr | recent_pnl | recent_pf | gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.600 | 0.475 | 242 | 53.72 | +308.58 | 1.34 | 30 | 46.67 | +69.77 | 2.03 | True |
| 0.600 | 0.500 | 190 | 50.00 | +237.36 | 1.30 | 14 | 50.00 | +37.04 | 1.80 | True |
| 0.575 | 0.475 | 257 | 50.19 | +114.79 | 1.11 | 31 | 45.16 | +57.95 | 1.73 | True |
| 0.675 | 0.475 | 187 | 44.92 | +97.47 | 1.11 | 29 | 44.83 | +63.78 | 1.94 | True |
| 0.700 | 0.475 | 172 | 43.60 | +79.42 | 1.09 | 29 | 44.83 | +63.78 | 1.94 | True |
| 0.550 | 0.550 | 143 | 50.35 | +72.31 | 1.12 | 13 | 46.15 | +11.99 | 1.25 | True |
| 0.575 | 0.500 | 198 | 46.97 | +61.83 | 1.07 | 15 | 46.67 | +25.23 | 1.43 | True |
| 0.675 | 0.500 | 146 | 43.84 | +58.89 | 1.08 | 13 | 46.15 | +31.06 | 1.67 | True |
| 0.650 | 0.475 | 188 | 45.21 | +54.71 | 1.06 | 29 | 44.83 | +63.78 | 1.94 | True |
| 0.700 | 0.500 | 136 | 42.65 | +40.43 | 1.06 | 13 | 46.15 | +31.06 | 1.67 | True |

## Repro Command

```bash
NUM_WORKERS=0 /home/dell/space/.venv/bin/python scripts/eval_existing_multisymbol_checkpoint.py
```
