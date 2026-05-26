# Trading Research Agent Knowledge Pack

This repository is a curated research handoff from `/home/dell/space`.
It is meant for an agent doing trading strategy and data-analysis research.
It is not a raw backup.

The repo intentionally excludes model checkpoints, feature caches, Binance CSVs,
download archives, images, and other artifacts that can be regenerated.

## Fast Start For An Agent

1. Read `docs/RESEARCH_MAP.md` to understand the branches and where code lives.
2. Read `docs/LESSONS_LEARNED.md` before proposing new ML or imitation-learning work.
3. Use `docs/REPRODUCTION_POLICY.md` before running anything expensive.
4. Inspect `artifacts/summaries/` for small JSON evidence from prior runs.
5. Treat `source_snapshots/` as code references, not production-ready packages.

## What Is Included

- `source_snapshots/quantum/`: SOLUSDT/BTCUSDT research code, multi-symbol scripts,
  Schrodinger/Laplace experiments, dashboards, live signal scripts, and summaries.
- `source_snapshots/PRUEBAS/`: ESO/SHSE/GNN lab code and tests.
- `source_snapshots/gridbot/`: dynamic grid strategy and backtest skeleton.
- `source_snapshots/prometeus2/`: Bybit execution/paper-operation skeleton.
- `source_snapshots/oraculo-polymarket/`: public-market ingestion and Obsidian memory skill.
- `knowledge/company-vault-selected/`: selected agent-organization operating notes.
- `artifacts/summaries/`: compact JSON summaries from imitation-learning runs.

## Non-Goals

- Do not use this repo as a live trading bot.
- Do not assume checkpoints exist; retrain or point scripts to fresh artifacts.
- Do not trust README claims over executable code. Several labs intentionally preserve
  failed or partially implemented hypotheses because the failure is useful.

## Highest-Value Threads

- SOLUSDT 5m: strongest practical path is contextual thresholding and F3/F4-style
  supervised/replay evaluation, not blind RL.
- Imitation learning: IL plus careful ensembling produced useful candidates; naive RL
  often destroyed value.
- Low timeframe 1m: current evidence is negative; keep it isolated as a state-machine
  hypothesis until it earns promotion.
- Multi-symbol v9/v10: BTC/ETH context is useful as a research path, but early probes
  showed generalization failure and overtrading.
- Schrodinger/Laplace: Laplace/Student-t tail modeling and static-equilibrium filters
  are the most interesting scientific discovery.
- PRUEBAS/SHSE: the Python path and documented SHSE theory diverged; audit the actual
  execution path before using it as evidence.

## Current Status

Created on 2026-05-26 from local workspace `/home/dell/space`.
