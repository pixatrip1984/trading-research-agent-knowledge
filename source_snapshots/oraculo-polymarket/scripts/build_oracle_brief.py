#!/usr/bin/env python3
"""Build a compact model briefing from Obsidian oracle memory notes."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any


FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def parse_frontmatter(text: str) -> dict[str, Any]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}
    data: dict[str, Any] = {}
    current_key: str | None = None
    for line in match.group(1).splitlines():
        if line.startswith("  - ") and current_key:
            data.setdefault(current_key, []).append(line[4:].strip().strip('"'))
            continue
        if line.startswith("  ") and current_key:
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not value:
            data[key] = []
            current_key = key
        else:
            data[key] = value.strip('"')
            current_key = None
    return data


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def note_records(vault: Path, terms: list[str]) -> list[dict[str, Any]]:
    roots = [
        vault / "10-sources/polymarket/events",
        vault / "10-sources/polymarket/markets",
        vault / "30-claims",
    ]
    records: list[dict[str, Any]] = []
    lowered_terms = [term.lower() for term in terms]
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            if lowered_terms and not all(term in text.lower() for term in lowered_terms):
                continue
            frontmatter = parse_frontmatter(text)
            records.append(
                {
                    "path": path,
                    "title": extract_title(text, path.stem),
                    "metadata": frontmatter,
                    "mtime": path.stat().st_mtime,
                    "text": text,
                }
            )
    return sorted(records, key=lambda item: item["mtime"], reverse=True)


def _metadata_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value in (None, ""):
        return []
    return [str(value)]


def build_brief(vault: Path, records: list[dict[str, Any]], limit: int) -> str:
    timestamp = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    selected = records[:limit]
    themes = sorted(
        {
            theme
            for record in selected
            for theme in _metadata_list(record["metadata"].get("themes"))
        }
    )
    lines = [
        f"# Oracle Briefing - {timestamp}",
        "",
        "## Scope",
        "",
        f"- Vault: `{vault}`",
        f"- Notes selected: `{len(selected)}`",
        f"- Themes present: `{', '.join(themes) if themes else 'none'}`",
        "",
        "## Evidence Index",
        "",
    ]

    for record in selected:
        rel = record["path"].relative_to(vault)
        metadata = record["metadata"]
        lines.extend(
            [
                f"### {record['title']}",
                "",
                f"- Path: `[[{rel.as_posix()}]]`",
                f"- Type: `{metadata.get('type', '')}`",
                f"- Source: `{metadata.get('source', '')}`",
                f"- Source URL: {metadata.get('source_url', '')}",
                f"- Active: `{metadata.get('active', '')}`",
                f"- Closed: `{metadata.get('closed', '')}`",
                f"- End date: `{metadata.get('end_date', '')}`",
                f"- Themes: `{', '.join(_metadata_list(metadata.get('themes')))}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Analysis Prompts For The Model",
            "",
            "- Separate evidence from inference. Do not treat Polymarket probability as ground truth.",
            "- Identify direct links, second-order links, and missing evidence between markets, actors, assets, resources, currencies, and cryptoassets.",
            "- Explicitly mark hypotheses that require another source before being promoted into `30-claims/`.",
            "- Consider base rates, market liquidity, market end date, and whether the event is tradable or stale.",
            "",
            "## Candidate Claim Template",
            "",
            "```markdown",
            "---",
            "type: claim",
            "status: hypothesis",
            "confidence: low",
            "sources:",
            "  - [[path/to/source-note]]",
            "tags:",
            "  - oracle/claim",
            "---",
            "",
            "# Claim title",
            "",
            "Evidence:",
            "",
            "Inference:",
            "",
            "Disconfirming checks:",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a compact briefing from oracle Obsidian notes.")
    parser.add_argument("--vault", default="./oracle-vault")
    parser.add_argument("--term", action="append", default=[], help="Require all terms to appear in selected notes.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", help="Write markdown to this path instead of stdout.")
    parser.add_argument("--json-index", action="store_true", help="Emit selected note metadata as JSON instead of markdown.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    vault = Path(args.vault).expanduser().resolve()
    records = note_records(vault, args.term)

    if args.json_index:
        payload = [
            {
                "path": str(record["path"]),
                "title": record["title"],
                "metadata": record["metadata"],
            }
            for record in records[: args.limit]
        ]
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    else:
        text = build_brief(vault, records, args.limit)

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(output)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
