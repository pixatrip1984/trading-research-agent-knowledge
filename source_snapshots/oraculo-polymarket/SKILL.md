---
name: oraculo-polymarket
description: Build and use an oracle memory workflow powered by public Polymarket market data and Obsidian. Use when Codex needs to collect Polymarket events or markets, normalize implied probabilities, write durable Obsidian source notes, generate model briefings, or analyze relationships between war, military attacks, geopolitical movements, government reports, global assets, commodities, resource demand, currencies, and cryptoassets.
---

# Oraculo Polymarket

## Core Workflow

Use this skill as a read-only intelligence and memory workflow. Treat Polymarket as one source of probabilistic signals and Obsidian as the oracle's durable memory bank.

1. Collect Polymarket records with `scripts/ingest_polymarket.py`.
2. Store normalized source notes and run snapshots in an Obsidian vault.
3. Build a compact context pack with `scripts/build_oracle_brief.py`.
4. Let the model reason over the brief, but write inferred relationships as claim notes, not source notes.
5. Re-ingest later and update claim status when evidence changes.

Default to public read endpoints only. Do not place orders, derive API keys, use private keys, or perform trading actions from this skill.

## Quick Commands

Initialize a vault layout:

```bash
python3 scripts/obsidian_memory.py init --vault ./oracle-vault
```

Ingest active markets/events related to a topic:

```bash
python3 scripts/ingest_polymarket.py --vault ./oracle-vault --query iran --query oil --limit 20
```

Fetch normalized records without writing Obsidian notes:

```bash
python3 scripts/polymarket_client.py events --active --open --limit 5
python3 scripts/polymarket_client.py search "Ukraine Russia" --limit 10
```

Build a model briefing from the vault:

```bash
python3 scripts/build_oracle_brief.py --vault ./oracle-vault --term oil --limit 20 --output ./oracle-vault/40-briefings/oil.md
```

## Script Roles

- `scripts/polymarket_client.py`: standard-library client for Gamma, Data, and public CLOB endpoints; normalizes events, markets, outcome prices, token IDs, and oracle themes.
- `scripts/obsidian_memory.py`: creates vault folders and writes source-event, source-market, run snapshot, and daily log artifacts.
- `scripts/ingest_polymarket.py`: orchestrates collection and persistence into Obsidian. It tries `public-search` for explicit queries and falls back to list scans.
- `scripts/build_oracle_brief.py`: reads Obsidian notes and emits a compact Markdown or JSON evidence index for model reasoning.

## References

Read only the reference needed for the current task:

- `references/polymarket-api.md`: source URLs, public endpoint map, data model, and read-only constraints.
- `references/obsidian-memory.md`: vault layout, source-note discipline, entity notes, and claim note schema.
- `references/oracle-analysis-playbook.md`: relationship types, evidence rules, and response discipline.

## Obsidian Memory Rules

Keep `10-sources/` notes source-faithful. Do not edit them to include model conclusions.

Put inferred relationships in `30-claims/` with:

- Source wikilinks.
- Status: `hypothesis`, `supported`, `contradicted`, or `stale`.
- Confidence: `low`, `medium`, or `high`.
- Evidence, inference, mechanism, counter-evidence, and next checks.

Use `20-entities/` only for entities that recur across sources or claims: countries, armed groups, commodities, resources, currencies, cryptoassets, companies, military units, or people.

## Analysis Discipline

Treat Polymarket prices as crowd-implied probabilities, not facts. Penalize stale, low-liquidity, ambiguous, or low-volume markets.

Separate:

- Evidence: what the source note says.
- Inference: what the model believes may connect events/assets/actors.
- Mechanism: why the relationship could exist.
- Missing checks: what data source should be added next.

Prefer explicit uncertainty over overfitted geopolitical narratives.

## Extending The Oracle

Add future data sources as new source-specific modules beside `polymarket_client.py`, then have `ingest_*` scripts write the same Obsidian schemas. Keep source collection deterministic and keep model reasoning in claim/briefing notes.
