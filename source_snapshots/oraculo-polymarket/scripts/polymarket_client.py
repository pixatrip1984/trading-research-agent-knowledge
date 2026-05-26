#!/usr/bin/env python3
"""Public Polymarket API client and normalizers for oracle workflows.

This module intentionally uses only the Python standard library so another
Codex agent can run it from a skill folder without dependency setup.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable


GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
DATA_BASE_URL = "https://data-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"


class PolymarketError(RuntimeError):
    """Raised when a Polymarket HTTP request fails."""


def _json_loads_maybe(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def _as_decimal(value: Any) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    decimal_value = _as_decimal(value)
    if decimal_value is None:
        return None
    return float(decimal_value)


def _truthy(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return bool(value)


def _compact_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value not in (None, [], {}, "")}


def _extract_tags(raw: dict[str, Any]) -> list[str]:
    tags = raw.get("tags") or raw.get("Tags") or []
    parsed = _json_loads_maybe(tags, [])
    names: list[str] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                name = item.get("label") or item.get("name") or item.get("slug")
                if name:
                    names.append(str(name))
            elif item:
                names.append(str(item))
    return sorted(set(names), key=str.lower)


def _text_blob(*parts: Any) -> str:
    return " ".join(str(part) for part in parts if part).lower()


THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "war": ("war", "military", "army", "missile", "drone", "attack", "ceasefire", "invasion", "strike", "nato"),
    "geopolitics": ("sanction", "treaty", "summit", "election", "border", "diplomat", "government", "congress"),
    "middle-east": ("iran", "israel", "gaza", "hamas", "hezbollah", "houthi", "syria", "iraq", "lebanon"),
    "ukraine-russia": ("ukraine", "russia", "putin", "zelensky", "crimea", "donbas", "kursk"),
    "energy": ("oil", "brent", "wti", "opec", "gas", "lng", "pipeline", "refinery", "uranium"),
    "commodities": ("gold", "silver", "copper", "sulfur", "sulphur", "wheat", "grain", "fertilizer"),
    "fx": ("usd", "dollar", "euro", "eur", "yuan", "cny", "ruble", "ruble", "rial", "irr", "yen", "jpy"),
    "crypto": ("bitcoin", "btc", "ethereum", "eth", "solana", "sol", "crypto", "stablecoin"),
    "rates": ("fed", "rate", "inflation", "cpi", "treasury", "bond", "yield"),
}


def _term_matches(blob: str, term: str) -> bool:
    if len(term) <= 4 and term.replace("-", "").isalnum():
        pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        return re.search(pattern, blob) is not None
    return term in blob


def keyword_tags(*text_parts: Any) -> list[str]:
    """Return coarse oracle themes inferred from question/description text."""

    blob = _text_blob(*text_parts)
    matched = [theme for theme, terms in THEME_KEYWORDS.items() if any(_term_matches(blob, term) for term in terms)]
    return matched


def outcome_probability_map(outcomes: Any, outcome_prices: Any) -> dict[str, float | None]:
    parsed_outcomes = _json_loads_maybe(outcomes, [])
    parsed_prices = _json_loads_maybe(outcome_prices, [])
    if not isinstance(parsed_outcomes, list):
        return {}
    if not isinstance(parsed_prices, list):
        parsed_prices = []

    probabilities: dict[str, float | None] = {}
    for index, outcome in enumerate(parsed_outcomes):
        price = parsed_prices[index] if index < len(parsed_prices) else None
        probabilities[str(outcome)] = _as_float(price)
    return probabilities


def normalize_market(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Gamma market into the compact shape the oracle uses."""

    title = raw.get("question") or raw.get("title") or raw.get("name")
    description = raw.get("description") or raw.get("resolutionSource")
    outcomes = _json_loads_maybe(raw.get("outcomes"), [])
    outcome_prices = _json_loads_maybe(raw.get("outcomePrices"), [])
    clob_token_ids = _json_loads_maybe(raw.get("clobTokenIds"), [])
    probabilities = outcome_probability_map(outcomes, outcome_prices)

    normalized = {
        "kind": "market",
        "id": raw.get("id"),
        "condition_id": raw.get("conditionId") or raw.get("condition_id"),
        "question_id": raw.get("questionID") or raw.get("questionId") or raw.get("question_id"),
        "slug": raw.get("slug"),
        "title": title,
        "description": description,
        "category": raw.get("category"),
        "active": _truthy(raw.get("active")),
        "closed": _truthy(raw.get("closed")),
        "archived": _truthy(raw.get("archived")),
        "enable_order_book": _truthy(raw.get("enableOrderBook")),
        "end_date": raw.get("endDate") or raw.get("end_date_iso") or raw.get("endDateIso"),
        "volume": _as_float(raw.get("volume") or raw.get("volumeNum")),
        "liquidity": _as_float(raw.get("liquidity") or raw.get("liquidityNum")),
        "outcomes": outcomes if isinstance(outcomes, list) else [],
        "outcome_prices": outcome_prices if isinstance(outcome_prices, list) else [],
        "probabilities": probabilities,
        "clob_token_ids": clob_token_ids if isinstance(clob_token_ids, list) else [],
        "tags": _extract_tags(raw),
        "oracle_themes": keyword_tags(title, description, raw.get("category"), " ".join(_extract_tags(raw))),
        "source_url": f"https://polymarket.com/market/{raw.get('slug')}" if raw.get("slug") else None,
        "updated_at": raw.get("updatedAt"),
        "created_at": raw.get("createdAt"),
    }
    return _compact_dict(normalized)


def normalize_event(raw: dict[str, Any], include_markets: bool = True) -> dict[str, Any]:
    """Normalize a Gamma event and optionally its nested markets."""

    title = raw.get("title") or raw.get("question") or raw.get("name")
    description = raw.get("description")
    markets = raw.get("markets") or []
    normalized_markets = [normalize_market(market) for market in markets if isinstance(market, dict)]

    normalized = {
        "kind": "event",
        "id": raw.get("id"),
        "slug": raw.get("slug"),
        "title": title,
        "description": description,
        "category": raw.get("category"),
        "active": _truthy(raw.get("active")),
        "closed": _truthy(raw.get("closed")),
        "archived": _truthy(raw.get("archived")),
        "start_date": raw.get("startDate"),
        "end_date": raw.get("endDate"),
        "volume": _as_float(raw.get("volume") or raw.get("volumeNum")),
        "liquidity": _as_float(raw.get("liquidity") or raw.get("liquidityNum")),
        "tags": _extract_tags(raw),
        "oracle_themes": keyword_tags(title, description, raw.get("category"), " ".join(_extract_tags(raw))),
        "source_url": f"https://polymarket.com/event/{raw.get('slug')}" if raw.get("slug") else None,
        "markets": normalized_markets if include_markets else [],
        "updated_at": raw.get("updatedAt"),
        "created_at": raw.get("createdAt"),
    }
    return _compact_dict(normalized)


def filter_open_markets(event: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an event with only active, non-closed nested markets."""

    copied = dict(event)
    copied["markets"] = [
        market
        for market in event.get("markets") or []
        if market.get("active") is not False and market.get("closed") is not True
    ]
    return copied


def iter_search_results(payload: Any) -> Iterable[tuple[str, dict[str, Any]]]:
    """Yield (kind, item) pairs from known public-search response shapes."""

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                kind = str(item.get("type") or item.get("kind") or item.get("entityType") or "").lower()
                if kind in {"event", "events"}:
                    yield "event", item.get("event") if isinstance(item.get("event"), dict) else item
                elif kind in {"market", "markets"}:
                    yield "market", item.get("market") if isinstance(item.get("market"), dict) else item
                else:
                    if "markets" in item:
                        yield "event", item
                    elif "question" in item:
                        yield "market", item
        return

    if not isinstance(payload, dict):
        return

    for key in ("events", "event"):
        values = payload.get(key)
        if isinstance(values, dict):
            yield "event", values
        elif isinstance(values, list):
            for item in values:
                if isinstance(item, dict):
                    yield "event", item

    for key in ("markets", "market"):
        values = payload.get(key)
        if isinstance(values, dict):
            yield "market", values
        elif isinstance(values, list):
            for item in values:
                if isinstance(item, dict):
                    yield "market", item

    for key in ("results", "data"):
        values = payload.get(key)
        if isinstance(values, list):
            yield from iter_search_results(values)


@dataclass
class PolymarketClient:
    gamma_base_url: str = GAMMA_BASE_URL
    data_base_url: str = DATA_BASE_URL
    clob_base_url: str = CLOB_BASE_URL
    timeout: int = 20
    user_agent: str = "oraculo-polymarket/0.1"

    def request_json(
        self,
        base_url: str,
        path: str,
        params: dict[str, Any] | None = None,
        method: str = "GET",
        body: Any = None,
    ) -> Any:
        if not path.startswith("/"):
            path = f"/{path}"
        cleaned_params = {key: value for key, value in (params or {}).items() if value is not None}
        query = urllib.parse.urlencode(cleaned_params, doseq=True)
        url = f"{base_url.rstrip('/')}{path}"
        if query:
            url = f"{url}?{query}"

        data = None
        headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise PolymarketError(f"{method} {url} failed: HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise PolymarketError(f"{method} {url} failed: {exc.reason}") from exc

        if not raw.strip():
            return None
        return json.loads(raw)

    def gamma(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self.request_json(self.gamma_base_url, path, params=params)

    def data(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self.request_json(self.data_base_url, path, params=params)

    def clob(self, path: str, params: dict[str, Any] | None = None, method: str = "GET", body: Any = None) -> Any:
        return self.request_json(self.clob_base_url, path, params=params, method=method, body=body)

    def list_events(self, limit: int = 100, offset: int = 0, **filters: Any) -> list[dict[str, Any]]:
        payload = self.gamma("/events", {"limit": limit, "offset": offset, **filters})
        return payload if isinstance(payload, list) else payload.get("events", [])

    def list_markets(self, limit: int = 100, offset: int = 0, **filters: Any) -> list[dict[str, Any]]:
        payload = self.gamma("/markets", {"limit": limit, "offset": offset, **filters})
        return payload if isinstance(payload, list) else payload.get("markets", [])

    def get_event(self, event_id: str | int) -> dict[str, Any]:
        return self.gamma(f"/events/{event_id}")

    def get_market(self, market_id: str | int) -> dict[str, Any]:
        return self.gamma(f"/markets/{market_id}")

    def search(self, query: str, limit: int = 20, **filters: Any) -> Any:
        params = {"q": query, "query": query, "limit": limit, **filters}
        return self.gamma("/public-search", params)

    def price(self, token_id: str, side: str | None = None) -> Any:
        return self.clob("/price", {"token_id": token_id, "side": side})

    def midpoint(self, token_id: str) -> Any:
        return self.clob("/midpoint", {"token_id": token_id})

    def spread(self, token_id: str) -> Any:
        return self.clob("/spread", {"token_id": token_id})

    def book(self, token_id: str) -> Any:
        return self.clob("/book", {"token_id": token_id})

    def prices_history(self, token_id: str, **params: Any) -> Any:
        return self.clob("/prices-history", {"market": token_id, **params})


def _print_json(payload: Any) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")


def _filters_from_args(args: argparse.Namespace) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    for key in ("active", "closed", "archived"):
        value = getattr(args, key, None)
        if value is not None:
            filters[key] = str(value).lower()
    if getattr(args, "tag_id", None):
        filters["tag_id"] = args.tag_id
    return filters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read public Polymarket APIs.")
    parser.add_argument("--timeout", type=int, default=20)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_list_flags(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--limit", type=int, default=20)
        subparser.add_argument("--offset", type=int, default=0)
        subparser.add_argument("--tag-id")
        state = subparser.add_mutually_exclusive_group()
        state.add_argument("--active", dest="active", action="store_true")
        state.add_argument("--inactive", dest="active", action="store_false")
        closed = subparser.add_mutually_exclusive_group()
        closed.add_argument("--closed", dest="closed", action="store_true")
        closed.add_argument("--open", dest="closed", action="store_false")
        archived = subparser.add_mutually_exclusive_group()
        archived.add_argument("--archived", dest="archived", action="store_true")
        archived.add_argument("--not-archived", dest="archived", action="store_false")
        subparser.set_defaults(active=None, closed=None, archived=None)

    events = subparsers.add_parser("events", help="List Gamma events.")
    add_list_flags(events)
    events.add_argument("--raw", action="store_true")

    markets = subparsers.add_parser("markets", help="List Gamma markets.")
    add_list_flags(markets)
    markets.add_argument("--raw", action="store_true")

    event = subparsers.add_parser("event", help="Get one Gamma event.")
    event.add_argument("id")
    event.add_argument("--raw", action="store_true")

    market = subparsers.add_parser("market", help="Get one Gamma market.")
    market.add_argument("id")
    market.add_argument("--raw", action="store_true")

    search = subparsers.add_parser("search", help="Search events and markets.")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--raw", action="store_true")

    price = subparsers.add_parser("price", help="Get CLOB token price.")
    price.add_argument("token_id")
    price.add_argument("--side", choices=("BUY", "SELL"))

    book = subparsers.add_parser("book", help="Get CLOB token order book.")
    book.add_argument("token_id")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = PolymarketClient(timeout=args.timeout)

    if args.command == "events":
        raw = client.list_events(args.limit, args.offset, **_filters_from_args(args))
        normalized = [normalize_event(item) for item in raw]
        if args.closed is False:
            normalized = [filter_open_markets(item) for item in normalized]
        _print_json(raw if args.raw else normalized)
        return 0

    if args.command == "markets":
        raw = client.list_markets(args.limit, args.offset, **_filters_from_args(args))
        _print_json(raw if args.raw else [normalize_market(item) for item in raw])
        return 0

    if args.command == "event":
        raw = client.get_event(args.id)
        normalized = normalize_event(raw)
        if getattr(args, "closed", None) is False:
            normalized = filter_open_markets(normalized)
        _print_json(raw if args.raw else normalized)
        return 0

    if args.command == "market":
        raw = client.get_market(args.id)
        _print_json(raw if args.raw else normalize_market(raw))
        return 0

    if args.command == "search":
        raw = client.search(args.query, args.limit)
        if args.raw:
            _print_json(raw)
        else:
            normalized = []
            for kind, item in iter_search_results(raw):
                normalized.append(normalize_event(item) if kind == "event" else normalize_market(item))
            _print_json(normalized)
        return 0

    if args.command == "price":
        _print_json(client.price(args.token_id, args.side))
        return 0

    if args.command == "book":
        _print_json(client.book(args.token_id))
        return 0

    return 2


if __name__ == "__main__":
    started_at = time.monotonic()
    try:
        raise SystemExit(main())
    except PolymarketError as exc:
        elapsed = time.monotonic() - started_at
        print(f"polymarket error after {elapsed:.1f}s: {exc}", file=sys.stderr)
        raise SystemExit(1)
