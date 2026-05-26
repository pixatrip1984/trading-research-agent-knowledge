---
type: agent-report
date: 2026-05-22
owner: ramirez
status: complete
decision: unified local branch created; pytest blocked by missing local pytest module
evidence: clean merge, py_compile pass, conflict-marker scan pass, pytest unavailable
next_action: install/enable pytest in the local PRUEBAS environment or run CI before any push/PR
scope: /home/dell/space/PRUEBAS integration branch only
---

# PRUEBAS Unified Branch

## Decision

Created local integration branch `integration/eso-shse-unified-20260522`
from `origin/exp/2d-ring-confirmation` and merged `origin/shse-fitter-v2`
without touching `main` and without pushing.

No merge conflicts occurred. Both lines are present in `HEAD`: the ESO
geometry/cycle lab under `eso/`, `experiments/`, and `tests/`; and SHSE fitter
v2 via `shse_fitter.py`, `README_V2_NOTES.md`, workflow additions, and updates
to BTC training/comparison files.

## Branch And Commits

Repository: `/home/dell/space/PRUEBAS`

- Base: `origin/exp/2d-ring-confirmation`
  `83bceed02be64eaa602412b5219e06d96dafb38b`
- Merged: `origin/shse-fitter-v2`
  `51264490bed5188e40514b801e3fb0358758c557`
- Local merge commit:
  `ab61aca538999df0ab943d78cea145c385c4ce41`

Local branch evidence:

```bash
git branch --list integration/eso-shse-unified-20260522 -vv
* integration/eso-shse-unified-20260522 ab61aca [origin/exp/2d-ring-confirmation: ahead 10] Merge shse-fitter-v2 into ESO 2D ring integration
```

Final status:

```bash
git status --short --branch
## integration/eso-shse-unified-20260522...origin/exp/2d-ring-confirmation [ahead 10]
```

## Merge Summary

Command:

```bash
git merge --no-ff origin/shse-fitter-v2 -m "Merge shse-fitter-v2 into ESO 2D ring integration"
```

Result: clean merge by `ort`; no conflicts and no manual conflict resolution.
Local repo-only git identity was set because the first merge attempt stopped
with missing committer identity:

```bash
git config user.name "Codex Ramirez"
git config user.email "codex-ramirez@local"
```

Files changed by the merge relative to the ESO base:

```bash
git diff --name-status HEAD^1 HEAD
A	.github/workflows/compare-models.yml
A	.github/workflows/shse-smoke.yml
A	README_V2_NOTES.md
M	btc_gnn_model.py
M	compare_models.py
A	shse_fitter.py
M	train_btc.py
```

Conflict-marker scan:

```bash
rg -n '<<<<<<<|=======|>>>>>>>' .
# no matches
```

## Validation

Python modules touched by the merge:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile btc_gnn_model.py compare_models.py shse_fitter.py train_btc.py
# pass, no output
```

Pytest:

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider
/bin/bash: line 1: pytest: command not found

PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider
/home/dell/space/.venv/bin/python3: No module named pytest
```

Blocker: `pytest` is absent from the active local Python environment. This is
an environment/dependency blocker, not a failing test assertion. No dependency
installation was attempted.

## Git Log Evidence

```bash
git log --graph --decorate --oneline --max-count=20
*   ab61aca (HEAD -> integration/eso-shse-unified-20260522) Merge shse-fitter-v2 into ESO 2D ring integration
|\  
| *   5126449 (origin/shse-fitter-v2) Merge branch 'shse-fitter-v2' of https://github.com/pixatrip1984/PRUEBAS into shse-fitter-v2
| |\  
| | * 318c523 Add manual workflow for compare_models experiments
| * | bc83157 reparado el error silencioso
| |/  
| * 59b860d Add GitHub Actions smoke test for SHSE v2
| * f9989c8 Document SHSE v2 integration
| * 342e078 Integrate SHSE fitter into BTC training
| * e789b97 Integrate SHSE fitter into model comparison
| * 92c1285 Update GNN input dimension for SHSE v2
| * 36cd80b Add trainable SHSE fitter v2
* | 83bceed (origin/exp/2d-ring-confirmation) Add Procrustes alignment to RollingCausalCycle; document rolling limitation
* | c07c855 Build final ML feature vector and update instrument documentation
* | 117a5cc Causal cycle validation: r_OOS=0.320 - signal confirmed out-of-sample
* | d948b5e Extract BTC cycle phase from S1 ring and measure predictive structure
* | 42f4a5a (origin/feat/nonlinear-projection) Add umap-learn to requirements; document 3-method ranking for ring detection
* | 37b2c2d Update autonomous agent skill with accumulated BTC geometry knowledge
* | 4585fb3 Add non-linear projection layer (UMAP/Isomap) and find ring structure in BTC
* | 456cec7 (origin/exp/s1r2-temporal-stability) Expand manifold catalogue to 17 types and add relative_to_flat metric
* | d85a46d Validate S1xR2 geometry across timeframes and market regimes
* | 29e075b (origin/feat/data-financial-features) Add Plane, sphere3/4, and ProductCylinderLine (S1xR2) manifolds
```

## Risks

- `pytest` has not run because the local environment lacks `pytest`.
- `py_compile` proves parse/import syntax for touched Python modules only; it
  does not validate model semantics, torch/torch_geometric availability, or the
  SHSE/ESO runtime interaction.
- The branch tracks `origin/exp/2d-ring-confirmation` and is ahead locally by
  the merged SHSE history plus the merge commit. No remote branch exists unless
  explicitly pushed later.

## Next Step

Before any push or PR, run the test suite in an environment with `pytest`
available. Minimum next command:

```bash
cd /home/dell/space/PRUEBAS
python3 -m pytest -q -p no:cacheprovider
```

If `torch_geometric` or another runtime dependency is missing after pytest is
available, report that exact missing module instead of forcing a cosmetic pass.
