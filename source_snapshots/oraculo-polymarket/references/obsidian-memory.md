# Obsidian Memory Model

Use Obsidian as the durable memory bank of the oracle. The scripts create the following vault layout:

- `00-inbox/`: daily logs and run snapshots.
- `00-inbox/runs/`: immutable JSON snapshots from ingestion runs.
- `10-sources/polymarket/events/`: one source note per normalized Polymarket event.
- `10-sources/polymarket/markets/`: one source note per normalized Polymarket market.
- `20-entities/`: actor, country, asset, resource, organization, and military unit notes created by the model when useful.
- `30-claims/`: model-authored hypotheses, claims, and relation notes.
- `40-briefings/`: synthesized briefings generated for a user or a later agent pass.
- `90-archive/`: stale or superseded artifacts.

## Note Discipline

- Keep `10-sources/` notes source-faithful. Do not rewrite source facts as conclusions.
- Put inferred relationships in `30-claims/`, not in source notes.
- Link claims back to source notes with Obsidian wikilinks.
- Add status to claims: `hypothesis`, `supported`, `contradicted`, or `stale`.
- Add confidence conservatively: `low`, `medium`, or `high`.
- Record missing evidence and disconfirming checks before making strategic claims.

## Entity Notes

Create entity notes only when the entity is reused across multiple claims or sources.

Recommended entity frontmatter:

```yaml
type: entity
entity_type: country|asset|resource|organization|person|military-unit|currency|cryptoasset
aliases:
  - alias
tags:
  - oracle/entity
```

## Claim Notes

Recommended claim frontmatter:

```yaml
type: claim
status: hypothesis
confidence: low
sources:
  - [[10-sources/polymarket/markets/example]]
tags:
  - oracle/claim
```

Use this body structure:

- Evidence: source-grounded observations.
- Inference: the model's proposed relationship.
- Mechanism: why the relationship might exist.
- Counter-evidence: what would weaken the claim.
- Next checks: sources to collect next.
