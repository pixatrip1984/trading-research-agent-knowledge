# Research Map

## SOLUSDT 5m Main Branch

Primary location:

- `source_snapshots/quantum/assets/SOLUSDT/`

Key files:

- `FINDINGS.md`
- `research/CURRENT_RESEARCH_NOTES.md`
- `scripts/train/iteracion8f4_train.py`
- `scripts/train/iteracion8f5_calibrate.py`
- `scripts/eval/regime_threshold_research.py`
- `scripts/eval/class_threshold_research.py`
- `scripts/live/live_f4_signal.py`
- `dashboard/app.py`

Useful discoveries:

- `v3p + v3m` was a stable high-precision baseline.
- `v4c` showed that a post-IL checkpoint mixed lightly with the older baseline can beat
  a pure new classifier.
- RL on the v4 family repeatedly degraded value. Do not add RL without redesigning the
  reward and proving it against TEST and RECENT.
- Global threshold lowering increases trades but harms WR too quickly.
- Contextual acceptance by price regime, especially Bollinger-position extremes, was
  more useful than calibration-only, persistence, `delta_ratio`, or `price_pos_288`.
- `extremes_v1` was the practical acceptance policy:
  `BUY_hi=0.74`, `BUY_lo=0.66` when `bb_pos > 0.15`,
  `SELL_hi=0.64`, `SELL_lo=0.62` when `bb_pos < -0.15`.

## Imitation Learning Results

Primary location:

- `artifacts/summaries/imitation_results/`
- `artifacts/summaries/imitation_results_ltf/`

Important evidence:

| Version | TEST PnL | TEST trades | TEST WR | RECENT PnL | RECENT trades | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v4f_full` | +8.27 | 135 | 48.15% | +1.55 | 20 | Full IL+Bayes+RL had activity but mediocre WR. |
| `v4f_bay` | +7.13 | 33 | 60.61% | 0.00 | 0 | Higher quality but no recent activity. |
| `v4g_r1` | +3.90 | 18 | 72.22% | 0.00 | 0 | Conservative, high WR, inactive recent. |
| `v4f_full_il_only` | -22.20 | 118 | 24.58% | -4.28 | 35 | IL alone was not enough in that setup. |
| `btc1h_v1` | -8.39 | 20 | 40.00% | +5.59 | 8 | BTC 1h result did not generalize on TEST. |
| `ltf_1m_n24_r4_hybrid` | -7.31 | 222 | 50.00% | -0.55 | 8 | 1m branch remains negative. |

Interpretation:

- Good-looking expert labels can create high expert PnL while learned policies fail.
- Treat expert PnL as upper bound or label-quality evidence, not as model performance.
- Always report TEST and RECENT together; several variants look acceptable on TEST but
  become inactive or weak in RECENT.

## Low-Timeframe SOLUSDT 1m Branch

Primary location:

- `source_snapshots/quantum/assets/SOLUSDT/scripts/train/lowtf/`
- `artifacts/summaries/imitation_results_ltf/`

Useful discoveries:

- Keep this branch isolated from 5m work.
- The interesting reframing is a discrete state machine: `BUY`, `SELL`, `HOLD`.
- Current 1m IL/RL summaries are negative on TEST and RECENT.
- The 1m branch may still be useful as a microstructure/state-model lab, not as a
  promoted trading strategy.

## Multi-Symbol BTC/ETH/SOL Branch

Primary location:

- `source_snapshots/quantum/assets/multi/`

Key files:

- `research/MULTISYMBOL_RESEARCH_NOTES.md`
- `scripts/v9_multisymbol_train.py`
- `scripts/eval_existing_multisymbol_checkpoint.py`
- `scripts/live_multisymbol_signal.py`

Useful discoveries:

- Align simulation horizon with labels. `SIM_MODE=hold` and `HOLD_BARS=12` exposed a
  real mismatch in earlier next-bar evaluation.
- CPU probes are valuable: `NUM_WORKERS=0`, `MAX_TRAIN_BATCHES`, `MAX_EVAL_BARS`.
- v9/v10 features and variate-centric attention opened a research path but did not yet
  generalize. Several probes showed positive VAL and negative TEST/RECENT.
- Quality heads based on MFE did not separate exploitable movement from noise.

## Schrodinger / Laplace / Quantum Signal Branch

Primary location:

- `source_snapshots/quantum/research/schrodinger/`

Key files:

- `SCHRODINGER_RESEARCH_NOTES.md`
- `EXPERIMENT_LOG.md`
- `quantum_signal.py`
- `btc_1h_quantum_v6.py`
- `btc_1h_exp011b_hybrid_classifier.py`

Useful discoveries:

- BTC 1h returns strongly favored Laplace over Gaussian across yearly and rolling fits.
- Student-t with low degrees of freedom may be the best technical fit, but Laplace was
  a practical approximation for trading logic.
- QHO-style mean reversion only works when the equilibrium is static.
- `equil_static = abs(delta equilibrium) < 0.20 * b_price` over 24h transformed the
  BTC 1h walk-forward signal from negative to positive in prior experiments.
- Short trades against upswing momentum were a structural failure; a dedicated SHORT
  classifier improved calibration.
- Mild bear regimes remained a failure mode for the current scalar features.

## PRUEBAS / ESO / SHSE

Primary location:

- `source_snapshots/PRUEBAS/`

Key files:

- `SHSE_agent_guide.md`
- `shse_encoder.py`
- `shse_fitter.py`
- `test.js`
- `compare_models.py`
- `eso/`

Useful discoveries:

- The Python pipeline did not fully implement the trainable SHSE story described in
  documentation.
- `shse_encoder.py` built fixed geometry/edges; the trainable SHSE prototype was in
  `test.js`.
- `btc_gnn_model.py` ignored `edge_attr` in the audited path.
- Use this lab as an audit target and idea source, not as proven SHSE evidence.

## Execution / Agent Operations

Primary locations:

- `source_snapshots/prometeus2/`
- `knowledge/company-vault-selected/`

Useful discoveries:

- Keep live state, session JSON, and logs colocated with the main runner when possible.
- `session.json` style artifacts are more useful than console tails for interruption
  recovery.
- Agent organization notes define a useful split: research, operator, risk/tempo, and
  executive summary roles.

## Market Data / Oracle

Primary location:

- `source_snapshots/oraculo-polymarket/`

Useful discoveries:

- For Polymarket open-market ingestion, filter with both `active=true` and `closed=false`.
- Use Obsidian/markdown memory as a research ledger, not as the source of truth.
