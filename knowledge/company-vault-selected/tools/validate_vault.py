#!/usr/bin/env python3
"""Validate required frontmatter fields in company-vault notes."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"templates", "tools"}
REQUIRED = {"type", "date", "owner", "status", "decision", "evidence", "next_action"}


def frontmatter(path: Path) -> dict[str, str] | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        if ":" in line and not line.startswith(" "):
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    return None


def iter_notes(root: Path):
    for path in root.rglob("*.md"):
        rel = path.relative_to(root)
        if rel.parts[0] in SKIP_DIRS:
            continue
        yield path


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    errors: list[str] = []
    for path in iter_notes(root):
        fields = frontmatter(path)
        rel = path.relative_to(root)
        if fields is None:
            errors.append(f"{rel}: missing frontmatter")
            continue
        missing = sorted(key for key in REQUIRED if not fields.get(key))
        if missing:
            errors.append(f"{rel}: missing {', '.join(missing)}")

    if errors:
        for error in errors:
            print(error)
        return 1
    print("Vault is valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
