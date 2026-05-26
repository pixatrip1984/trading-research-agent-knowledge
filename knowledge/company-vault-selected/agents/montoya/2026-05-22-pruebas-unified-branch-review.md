---
type: agent-report
date: 2026-05-22
owner: montoya
status: active
decision: PRUEBAS unified branch exists locally and remotely with ESO lab plus SHSE fitter v2 content integrated
evidence: branch integration/eso-shse-unified-20260522 published at 4232676; working tree tracks origin/integration/eso-shse-unified-20260522; py_compile passed; pytest unavailable because pytest is not installed
next_action: use integration/eso-shse-unified-20260522 as the forward working branch unless validation finds deeper incompatibility
---

# PRUEBAS Unified Branch Review

## Need

The user asked Montoya to have Ramirez organize the PRUEBAS lab into one branch for future work.

## Result

Local branch created:

`integration/eso-shse-unified-20260522`

Current published commit:

`4232676 Integrate ESO lab and SHSE fitter v2`

The branch contains the ESO geometry/cycle lab line and SHSE fitter v2 content in one remote branch:

- `origin/exp/2d-ring-confirmation`
- SHSE fitter v2 files from `origin/shse-fitter-v2`

## Evidence

Current branch status:

`## integration/eso-shse-unified-20260522...origin/integration/eso-shse-unified-20260522`

Integration size versus `main`:

`58 files changed, 6021 insertions(+), 429 deletions(-)`

SHSE v2 merge delta versus `origin/exp/2d-ring-confirmation`:

`7 files changed, 700 insertions(+), 250 deletions(-)`

Validation:

- `python3 -m py_compile` over changed Python files passed.
- `python3 -m pytest -q` could not run because local Python does not have `pytest` installed.

## Risk

The first local merge commit was replaced by a GitHub-created published integration commit with the same tree so local and remote do not diverge.

No `main` changes were made.

## Decision

Use `integration/eso-shse-unified-20260522` as the working branch for continued PRUEBAS lab work, subject to a full test run once dependencies are available.

## Next Action

Continue work from `integration/eso-shse-unified-20260522`. Install test dependencies or use CI before treating the branch as fully validated.
