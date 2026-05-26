#!/usr/bin/env python3
"""Create a company-vault note from a template."""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

NOTE_TYPES = {
    "daily": ("daily", "daily.md"),
    "decision": ("decisions", "executive-decision.md"),
    "directive": ("directives", "directive.md"),
    "agent-report": ("agents", "agent-report.md"),
    "handoff": ("handoffs", "handoff.md"),
    "risk-audit": ("risk", "risk-audit.md"),
}


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "note"


def render(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    return template


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("type", choices=sorted(NOTE_TYPES))
    parser.add_argument("title")
    parser.add_argument("--owner", default="montoya")
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--agent")
    parser.add_argument("--vault", type=Path, default=ROOT)
    args = parser.parse_args()

    folder_name, template_name = NOTE_TYPES[args.type]
    vault = args.vault.resolve()
    template_path = vault / "templates" / template_name
    if not template_path.exists():
        raise SystemExit(f"missing template: {template_path}")

    if args.type == "agent-report":
        if not args.agent:
            raise SystemExit("--agent is required for agent-report")
        target_dir = vault / folder_name / slugify(args.agent)
    else:
        target_dir = vault / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    slug = slugify(args.title)
    target = target_dir / f"{args.date}-{slug}.md"
    if target.exists():
        raise SystemExit(f"refusing to overwrite existing note: {target}")

    content = render(
        template_path.read_text(encoding="utf-8"),
        {
            "date": args.date,
            "title": args.title,
            "owner": args.owner,
            "slug": slug,
        },
    )
    target.write_text(content, encoding="utf-8")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
