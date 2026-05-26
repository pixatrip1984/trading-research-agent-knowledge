---
type: directive
date: 2026-05-22
owner: montoya
status: active
decision: Ramirez owns unifying PRUEBAS lab work into one integration branch
evidence: PRUEBAS main does not contain active branches; exp/2d-ring-confirmation is 61 commits ahead of main and contains ESO lab line; shse-fitter-v2 is separate and 9 commits ahead of main
next_action: Ramirez creates integration/eso-shse-unified-20260522 from exp/2d-ring-confirmation, merges shse-fitter-v2, validates, and reports
---

# PRUEBAS unified branch directive

## Owner

Ramirez owns the merge and validation.
Montoya owns executive pressure and escalation.

## Objective

Organize the PRUEBAS laboratory into one forward branch so future work has a single base.

Target branch:

`integration/eso-shse-unified-20260522`

Base:

`origin/exp/2d-ring-confirmation`

Merge source:

`origin/shse-fitter-v2`

## Evidence Required

Ramirez must provide:

- branch existence and current commit,
- `git status --short --branch`,
- recent graph with merged heads visible,
- merge conflicts and resolutions, if any,
- validation output from `python3 -m py_compile` on touched Python modules,
- `pytest` result if dependencies allow,
- explicit list of remaining risks.

## Stop Rule

Do not touch `main`.
Do not rewrite remote branches.
Do not push without explicit approval.
Do not discard either technical line: ESO geometry/cycle lab or SHSE fitter v2.
If validation fails from real code incompatibility, stop and report instead of hiding it.

## Report

Ramirez must write:

`/home/dell/space/company-vault/agents/ramirez/2026-05-22-pruebas-unified-branch.md`
