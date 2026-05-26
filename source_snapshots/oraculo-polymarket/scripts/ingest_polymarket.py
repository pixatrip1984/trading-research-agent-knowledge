#!/usr/bin/env python3
"""Collect Polymarket records and persist them as Obsidian oracle memory."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from obsidian_memory import append_daily_log, utc_now, write_event_note, write_market_note, write_run_snapshot
from polymarket_client import (
    PolymarketClient,
    PolymarketError,
    iter_search_results,
    filter_open_markets,
    keyword_tags,
    normalize_event,
    normalize_market,
)


def _matches_queries(item: dict[str, Any], queries: list[str]) -> bool:
    if not queries:
        return True
    blob = " ".join(
        str(value)
        for value in (
            item.get("title"),
            item.get("question"),
            item.get("description"),
            item.get("category"),
            item.get("slug"),
            " ".join(item.get("tags") or []),
        )
        if value
    ).lower()
    return any(query.lower() in blob for query in queries)


def _identity(kind: str, item: dict[str, Any]) -> tuple[str, str]:
    identity = item.get("id") or item.get("condition_id") or item.get("slug") or item.get("title")
    return kind, str(identity)


def _collect_via_search(
    client: PolymarketClient,
    queries: list[str],
    limit: int,
    active_only: bool,
) -> list[tuple[str, dict[str, Any]]]:
    collected: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for query in queries:
        payload = client.search(query, limit=limit)
        for kind, raw in iter_search_results(payload):
            item = normalize_event(raw) if kind == "event" else normalize_market(raw)
            if active_only:
                if item.get("active") is False or item.get("closed") is True:
                    continue
                if kind == "event":
                    item = filter_open_markets(item)
            identity = _identity(kind, item)
            if identity in seen:
                continue
            seen.add(identity)
            collected.append((kind, item))
            if len(collected) >= limit:
                return collected
    return collected


def _collect_via_listing(
    client: PolymarketClient,
    queries: list[str],
    limit: int,
    active_only: bool,
    scan_limit: int,
) -> list[tuple[str, dict[str, Any]]]:
    collected: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    filters = {"active": "true", "closed": "false"} if active_only else {}

    raw_events = client.list_events(limit=scan_limit, offset=0, **filters)
    for raw_event in raw_events:
        event = normalize_event(raw_event)
        if active_only:
            event = filter_open_markets(event)
        if not _matches_queries(event, queries):
            themes = keyword_tags(event.get("title"), event.get("description"), event.get("category"))
            if queries or not themes:
                continue
        identity = _identity("event", event)
        if identity in seen:
            continue
        seen.add(identity)
        collected.append(("event", event))
        for market in event.get("markets") or []:
            market_identity = _identity("market", market)
            if market_identity not in seen:
                seen.add(market_identity)
                collected.append(("market", market))
        if len(collected) >= limit:
            return collected[:limit]

    if len(collected) < limit:
        raw_markets = client.list_markets(limit=scan_limit, offset=0, **filters)
        for raw_market in raw_markets:
            market = normalize_market(raw_market)
            if not _matches_queries(market, queries):
                themes = keyword_tags(market.get("title"), market.get("description"), market.get("category"))
                if queries or not themes:
                    continue
            identity = _identity("market", market)
            if identity in seen:
                continue
            seen.add(identity)
            collected.append(("market", market))
            if len(collected) >= limit:
                return collected[:limit]

    return collected[:limit]


def collect_records(
    client: PolymarketClient,
    queries: list[str],
    limit: int,
    active_only: bool,
    scan_limit: int,
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    warnings: list[str] = []
    if queries:
        try:
            found = _collect_via_search(client, queries, limit=limit, active_only=active_only)
            if found:
                return found, warnings
            warnings.append("public-search returned no normalized events or markets; fell back to listings")
        except PolymarketError as exc:
            warnings.append(f"public-search failed; fell back to listings: {exc}")
    return _collect_via_listing(client, queries, limit=limit, active_only=active_only, scan_limit=scan_limit), warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest Polymarket records into an Obsidian oracle vault.")
    parser.add_argument("--vault", default="./oracle-vault", help="Obsidian vault path. Defaults to ./oracle-vault")
    parser.add_argument("--query", action="append", default=[], help="Search/filter query. Repeatable.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum normalized records to persist.")
    parser.add_argument("--scan-limit", type=int, default=100, help="Fallback list scan size.")
    parser.add_argument("--include-closed", action="store_true", help="Do not restrict fallback listings to active records.")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--run-id", help="Override run ID.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_id = args.run_id or f"polymarket-{utc_now()}"
    client = PolymarketClient(timeout=args.timeout)

    records, warnings = collect_records(
        client,
        queries=args.query,
        limit=args.limit,
        active_only=not args.include_closed,
        scan_limit=args.scan_limit,
    )

    written = []
    normalized = []
    for kind, record in records:
        if kind == "event":
            path = write_event_note(args.vault, record, run_id=run_id)
        else:
            path = write_market_note(args.vault, record, run_id=run_id)
        written.append(str(path))
        normalized.append(record)

    snapshot = {
        "run_id": run_id,
        "created_at": utc_now(),
        "source": "polymarket",
        "queries": args.query,
        "record_count": len(normalized),
        "warnings": warnings,
        "records": normalized,
        "written_notes": written,
    }
    snapshot_path = write_run_snapshot(args.vault, run_id, snapshot)
    log_path = append_daily_log(
        args.vault,
        [
            f"Polymarket ingest `{run_id}` wrote {len(written)} notes.",
            f"Snapshot: [[runs/{snapshot_path.stem}|{snapshot_path.stem}]]",
            *[f"Warning: {warning}" for warning in warnings],
        ],
    )

    summary = {
        "run_id": run_id,
        "record_count": len(normalized),
        "snapshot_path": str(snapshot_path),
        "daily_log_path": str(log_path),
        "written_notes": written,
        "warnings": warnings,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
