# Polymarket API Reference For The Oracle

Use official public read APIs unless the user explicitly asks for authenticated trading work.

Source URLs checked on 2026-04-25:

- https://docs.polymarket.com/api-reference/introduction
- https://docs.polymarket.com/market-data/overview
- https://docs.polymarket.com/api-reference/clients-sdks

## API Surfaces

- Gamma API: `https://gamma-api.polymarket.com`
- Data API: `https://data-api.polymarket.com`
- CLOB API: `https://clob.polymarket.com`

The Gamma and Data APIs are public. CLOB has public market-data endpoints and authenticated trading endpoints. Keep this skill read-only by default.

## Useful Public Endpoints

- `GET /events`: list events with filtering and pagination.
- `GET /events/{id}`: get a single event.
- `GET /markets`: list markets with filtering and pagination.
- `GET /markets/{id}`: get a single market.
- `GET /public-search`: search events, markets, and profiles.
- `GET /tags`: list ranked tags and categories.
- `GET /series`: list grouped event series.
- `GET /price`, `GET /midpoint`, `GET /spread`, `GET /book`, `GET /prices-history`: public CLOB price and orderbook data for token IDs.

## Data Model

- Event: top-level object representing a question or topic; may contain multiple markets.
- Market: tradable binary outcome; maps to CLOB token IDs, market address, question ID, and condition ID.
- `outcomes` and `outcomePrices` map 1:1. Treat `outcomePrices` as implied probabilities, not facts.
- Markets are CLOB-tradable when `enableOrderBook` is true.

## Operational Notes

- Prefer `scripts/ingest_polymarket.py` for Obsidian memory writes.
- Use `scripts/polymarket_client.py` directly for spot checks or precise endpoint exploration.
- If an endpoint changes shape, patch `iter_search_results`, `normalize_event`, or `normalize_market` before changing downstream scripts.
- Preserve raw normalized JSON inside Obsidian notes so later agents can inspect original fields without another network call.
- Use both `active=true` and `closed=false` when the task needs live/open records; some old resolved records can still have `active=true`.
- Do not place orders, create API credentials, or use private keys from this skill unless a separate trading skill is intentionally created.
