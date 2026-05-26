#!/usr/bin/env python3
"""Obsidian memory writer for oracle source notes."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

try:
    from polymarket_client import keyword_tags
except ImportError:  # pragma: no cover - useful when imported as a package.
    from .polymarket_client import keyword_tags


VAULT_DIRS = (
    "00-inbox/runs",
    "10-sources/polymarket/events",
    "10-sources/polymarket/markets",
    "20-entities",
    "30-claims",
    "40-briefings",
    "90-archive",
)


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(value: Any, fallback: str = "note") -> str:
    text = unicodedata.normalize("NFKD", str(value or fallback)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:96] or fallback


def ensure_vault(vault: str | Path) -> Path:
    root = Path(vault).expanduser().resolve()
    for relative in VAULT_DIRS:
        (root / relative).mkdir(parents=True, exist_ok=True)
    return root


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def frontmatter(metadata: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in metadata.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {_yaml_scalar(item)}")
        elif isinstance(value, dict):
            lines.append(f"{key}:")
            for child_key, child_value in value.items():
                lines.append(f"  {child_key}: {_yaml_scalar(child_value)}")
        else:
            lines.append(f"{key}: {_yaml_scalar(value)}")
    lines.append("---")
    return "\n".join(lines)


def write_note(path: Path, metadata: dict[str, Any], body: str, overwrite: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    content = f"{frontmatter(metadata)}\n\n{body.rstrip()}\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    return path


def market_note_path(vault: Path, market: dict[str, Any]) -> Path:
    identity = market.get("slug") or market.get("id") or market.get("title")
    return vault / "10-sources/polymarket/markets" / f"{slugify(identity, 'market')}.md"


def event_note_path(vault: Path, event: dict[str, Any]) -> Path:
    identity = event.get("slug") or event.get("id") or event.get("title")
    return vault / "10-sources/polymarket/events" / f"{slugify(identity, 'event')}.md"


def run_snapshot_path(vault: Path, run_id: str) -> Path:
    return vault / "00-inbox/runs" / f"{slugify(run_id, 'run')}.json"


def _format_probability_table(probabilities: dict[str, Any]) -> str:
    if not probabilities:
        return "_No normalized probabilities available._"
    rows = ["| Outcome | Implied probability |", "| --- | ---: |"]
    for outcome, probability in probabilities.items():
        if probability is None:
            rendered = ""
        else:
            rendered = f"{float(probability):.4f}"
        rows.append(f"| {outcome} | {rendered} |")
    return "\n".join(rows)


def _source_link(note: dict[str, Any]) -> str:
    source_url = note.get("source_url")
    return f"[Polymarket]({source_url})" if source_url else "Polymarket"


def render_market_note(market: dict[str, Any], run_id: str | None = None) -> tuple[dict[str, Any], str]:
    title = market.get("title") or market.get("slug") or market.get("id") or "Polymarket market"
    themes = sorted(set((market.get("oracle_themes") or []) + keyword_tags(title, market.get("description"))))
    metadata = {
        "type": "source-market",
        "source": "polymarket",
        "market_id": market.get("id"),
        "condition_id": market.get("condition_id"),
        "slug": market.get("slug"),
        "active": market.get("active"),
        "closed": market.get("closed"),
        "end_date": market.get("end_date"),
        "volume": market.get("volume"),
        "liquidity": market.get("liquidity"),
        "themes": themes,
        "tags": ["oracle/source/polymarket", *[f"oracle/theme/{theme}" for theme in themes]],
        "source_url": market.get("source_url"),
        "run_id": run_id,
        "updated_at": utc_now(),
    }
    body = f"""# {title}

## Source

- Source: {_source_link(market)}
- Market ID: `{market.get("id", "")}`
- Condition ID: `{market.get("condition_id", "")}`
- CLOB token IDs: `{", ".join(str(item) for item in market.get("clob_token_ids", []))}`

## Market State

- Active: `{market.get("active")}`
- Closed: `{market.get("closed")}`
- End date: `{market.get("end_date", "")}`
- Volume: `{market.get("volume", "")}`
- Liquidity: `{market.get("liquidity", "")}`

## Implied Probabilities

{_format_probability_table(market.get("probabilities") or {})}

## Oracle Reading Notes

- Hypothesis links:
- Related actors:
- Related assets/resources:
- Contradicting evidence:
- Next source to check:

## Raw Normalized Record

```json
{json.dumps(market, ensure_ascii=False, indent=2, sort_keys=True)}
```
"""
    return metadata, body


def render_event_note(event: dict[str, Any], run_id: str | None = None) -> tuple[dict[str, Any], str]:
    title = event.get("title") or event.get("slug") or event.get("id") or "Polymarket event"
    themes = sorted(set((event.get("oracle_themes") or []) + keyword_tags(title, event.get("description"))))
    market_lines = []
    for market in event.get("markets") or []:
        market_title = market.get("title") or market.get("slug") or market.get("id")
        market_slug = slugify(market.get("slug") or market.get("id") or market_title, "market")
        market_lines.append(f"- [[../markets/{market_slug}|{market_title}]]")
    if not market_lines:
        market_lines.append("- _No nested markets in this event payload._")

    metadata = {
        "type": "source-event",
        "source": "polymarket",
        "event_id": event.get("id"),
        "slug": event.get("slug"),
        "active": event.get("active"),
        "closed": event.get("closed"),
        "end_date": event.get("end_date"),
        "volume": event.get("volume"),
        "liquidity": event.get("liquidity"),
        "themes": themes,
        "tags": ["oracle/source/polymarket", *[f"oracle/theme/{theme}" for theme in themes]],
        "source_url": event.get("source_url"),
        "run_id": run_id,
        "updated_at": utc_now(),
    }
    body = f"""# {title}

## Source

- Source: {_source_link(event)}
- Event ID: `{event.get("id", "")}`

## Event State

- Active: `{event.get("active")}`
- Closed: `{event.get("closed")}`
- End date: `{event.get("end_date", "")}`
- Volume: `{event.get("volume", "")}`
- Liquidity: `{event.get("liquidity", "")}`

## Nested Markets

{chr(10).join(market_lines)}

## Oracle Reading Notes

- Core uncertainty:
- Possible causal drivers:
- Related actors:
- Related assets/resources:
- Contradicting evidence:
- Next source to check:

## Raw Normalized Record

```json
{json.dumps(event, ensure_ascii=False, indent=2, sort_keys=True)}
```
"""
    return metadata, body


def write_market_note(vault: str | Path, market: dict[str, Any], run_id: str | None = None) -> Path:
    root = ensure_vault(vault)
    metadata, body = render_market_note(market, run_id=run_id)
    return write_note(market_note_path(root, market), metadata, body)


def write_event_note(vault: str | Path, event: dict[str, Any], run_id: str | None = None) -> Path:
    root = ensure_vault(vault)
    metadata, body = render_event_note(event, run_id=run_id)
    return write_note(event_note_path(root, event), metadata, body)


def write_run_snapshot(vault: str | Path, run_id: str, payload: dict[str, Any]) -> Path:
    root = ensure_vault(vault)
    path = run_snapshot_path(root, run_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def append_daily_log(vault: str | Path, lines: list[str]) -> Path:
    root = ensure_vault(vault)
    today = dt.datetime.now(dt.UTC).date().isoformat()
    path = root / "00-inbox" / f"{today}.md"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {utc_now()}\n\n")
        for line in lines:
            handle.write(f"- {line}\n")
    return path


def _read_json_arg(path: str | None) -> Any:
    if not path or path == "-":
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write oracle memory notes into an Obsidian vault.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="Create the oracle vault folder layout.")
    init.add_argument("--vault", required=True)

    market = subparsers.add_parser("write-market", help="Write one normalized market JSON record.")
    market.add_argument("--vault", required=True)
    market.add_argument("--json", default="-")
    market.add_argument("--run-id")

    event = subparsers.add_parser("write-event", help="Write one normalized event JSON record.")
    event.add_argument("--vault", required=True)
    event.add_argument("--json", default="-")
    event.add_argument("--run-id")

    snapshot = subparsers.add_parser("write-snapshot", help="Write a run snapshot JSON document.")
    snapshot.add_argument("--vault", required=True)
    snapshot.add_argument("--run-id", required=True)
    snapshot.add_argument("--json", default="-")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        root = ensure_vault(args.vault)
        print(root)
        return 0
    if args.command == "write-market":
        print(write_market_note(args.vault, _read_json_arg(args.json), run_id=args.run_id))
        return 0
    if args.command == "write-event":
        print(write_event_note(args.vault, _read_json_arg(args.json), run_id=args.run_id))
        return 0
    if args.command == "write-snapshot":
        print(write_run_snapshot(args.vault, args.run_id, _read_json_arg(args.json)))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
