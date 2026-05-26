# Oracle Analysis Playbook

Use this playbook after collecting source notes.

## Core Loop

1. Collect source records with `scripts/ingest_polymarket.py`.
2. Build a model context pack with `scripts/build_oracle_brief.py`.
3. Ask the model to propose relationships, mechanisms, and disconfirming checks.
4. Write durable hypotheses to `30-claims/` only when source notes support them.
5. Re-run ingestion later and mark claims as supported, contradicted, or stale.

## Relationship Types

- Direct geopolitical: actor A threatens, attacks, sanctions, negotiates with actor B.
- Military-market: kinetic event changes probabilities for ceasefire, escalation, leadership, or territorial markets.
- Resource chokepoint: conflict affects oil, gas, uranium, sulfur, fertilizer, grain, shipping, ports, or pipelines.
- Financial transmission: event affects USD, EUR, CNY, JPY, IRR, gold, Treasuries, equities, credit, BTC, ETH, or stablecoins.
- Information quality: market volume, liquidity, end date, and resolution ambiguity affect signal reliability.

## Evidence Rules

- Treat Polymarket prices as crowd-implied probabilities, not truth.
- Separate price moves from causal explanation unless another source confirms timing and mechanism.
- Prefer multiple independent source classes before escalating confidence: prediction market, government report, military statement, asset price, shipping data, satellite or OSINT.
- Penalize stale, illiquid, ambiguous, or low-volume markets.
- Include disconfirming checks in every claim note.

## User-Facing Output

When answering with oracle findings:

- State what was read from source notes.
- State what is inferred by the model.
- Mark confidence and missing data.
- Avoid investment advice phrasing unless the user explicitly asks for a trading/risk framework.
