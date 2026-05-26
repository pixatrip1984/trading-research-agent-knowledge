# Next Research Agenda

## Priority 1: Make The Agent Read The Existing Evidence

Before writing new code, the agent should answer:

- Which branch am I working in?
- What is the current baseline?
- What previous negative results apply?
- What exact gate will decide success?
- What data/checkpoints must be regenerated?

## Priority 2: SOLUSDT 5m Practical Continuation

Best path:

- Start from F3/F4-style supervised or replay-compatible logic.
- Keep `extremes_v1` and class/regime thresholding as first-class baselines.
- Compare any new architecture against `v3p+v3m`, `v4c` ensemble findings, and F4
  production-like metrics.
- Do not reintroduce RL until reward design is explicitly improved.

Useful experiments:

- Rebuild hierarchical trade/no-trade plus side prediction with stricter walk-forward
  selection.
- Test EV/ranking models that include realized adverse excursion and cost, not only MFE.
- Try regime-conditioned calibration where `bb_pos` is a feature in acceptance policy,
  not just in the neural model.

## Priority 3: Schrodinger/Laplace Scientific Branch

Best path:

- Keep BTC 1h scope clean.
- Preserve Laplace vs Gaussian ablations.
- Focus on regime failure in mild bear markets.
- Investigate features that distinguish fake-bull dip-buy setups from real bull dip-buy
  setups.
- Keep SHORT modeling separate; the dedicated SHORT classifier was a real clue.

## Priority 4: Multi-Symbol

Best path:

- Reuse CPU probe controls before any long run.
- Keep horizon alignment fixed.
- Test whether BTC/ETH context contributes in a simple model before adding capacity.
- Prefer ablation tables over new architecture complexity.

## Priority 5: PRUEBAS / ESO / SHSE

Best path:

- First make the Python path match the intended SHSE hypothesis.
- Decide whether trainable SHSE belongs in Python or JS.
- Ensure `edge_attr` affects the model before claiming geometry value.
- Run dependency checks and smoke tests before interpreting results.

## Kill Criteria

Pause a line when:

- It only improves VAL.
- It loses on RECENT with enough trades to matter.
- It becomes active only by lowering thresholds globally.
- It depends on a documented feature that the executable path does not use.
- It cannot be rerun without undiscoverable local state.
