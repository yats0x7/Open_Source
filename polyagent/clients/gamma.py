"""Gamma API client: market and event discovery.

Gamma is the metadata layer (questions, outcomes, event grouping, liquidity);
the CLOB is the pricing layer. Everything about *what* to look at comes from
here, everything about *price* comes from the CLOB.

The payload shape has drifted across Gamma versions -- some deployments return
``clobTokenIds`` and ``outcomes`` as JSON-encoded strings, others as real JSON
arrays, and the liquidity/volume fields appear under two spellings. The parser
below accepts all of these rather than pinning one, because a discovery layer
that hard-fails on a field rename takes the whole agent down with it.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import structlog

from polyagent.clients.ratelimit import MARKET_DATA_LIMITER
from polyagent.config import GAMMA_HOST
from polyagent.data.models import Market, Token

log = structlog.get_logger(__name__)


def _maybe_json_list(value: Any) -> list[Any]:
    """Gamma encodes some array fields as JSON strings. Accept either form."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        return parsed if isinstance(parsed, list) else [parsed]
    return [value]


def _first_float(raw: dict[str, Any], *keys: str) -> float:
    for key in keys:
        val = raw.get(key)
        if val in (None, ""):
            continue
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    return 0.0


def _event_id(raw: dict[str, Any]) -> str | None:
    """The grouping key for negative-risk baskets.

    Gamma nests events under the market; a market with no event is a standalone
    binary and can never be part of a basket arb.
    """
    events = raw.get("events")
    if isinstance(events, list) and events:
        first = events[0]
        if isinstance(first, dict):
            ident = first.get("id") or first.get("ticker") or first.get("slug")
            return str(ident) if ident is not None else None
    for key in ("eventId", "event_id", "groupItemThreshold"):
        if raw.get(key) not in (None, ""):
            return str(raw[key])
    return None


def parse_market(raw: dict[str, Any]) -> Market | None:
    """Convert one Gamma market payload into a :class:`Market`.

    Returns ``None`` for payloads we cannot price -- missing condition id or a
    token/outcome count mismatch. Those are skipped loudly rather than guessed at.
    """
    condition_id = raw.get("conditionId") or raw.get("condition_id")
    if not condition_id:
        return None

    token_ids = [str(t) for t in _maybe_json_list(raw.get("clobTokenIds") or raw.get("tokens"))]
    outcomes = [str(o) for o in _maybe_json_list(raw.get("outcomes"))]

    # Some payloads inline token objects instead of parallel arrays.
    if token_ids and all(isinstance(t, str) and t.startswith("{") for t in token_ids):
        token_ids = []

    if not token_ids:
        inline = raw.get("tokens")
        if isinstance(inline, list) and inline and isinstance(inline[0], dict):
            tokens = tuple(
                Token(token_id=str(t.get("token_id") or t.get("tokenId")), outcome=str(t.get("outcome", "")))
                for t in inline
                if t.get("token_id") or t.get("tokenId")
            )
        else:
            return None
    else:
        if len(outcomes) != len(token_ids):
            # Fall back to positional YES/NO for binaries, skip anything else.
            if len(token_ids) == 2:
                outcomes = ["Yes", "No"]
            else:
                log.warning(
                    "gamma.outcome_mismatch", condition_id=condition_id,
                    tokens=len(token_ids), outcomes=len(outcomes),
                )
                return None
        tokens = tuple(
            Token(token_id=tid, outcome=out) for tid, out in zip(token_ids, outcomes, strict=True)
        )

    if not tokens:
        return None

    return Market(
        condition_id=str(condition_id),
        question=str(raw.get("question") or raw.get("title") or ""),
        tokens=tokens,
        neg_risk=bool(raw.get("negRisk") or raw.get("neg_risk") or False),
        event_id=_event_id(raw),
        slug=raw.get("slug"),
        end_date=raw.get("endDate") or raw.get("end_date_iso"),
        liquidity_usd=_first_float(raw, "liquidityNum", "liquidity", "liquidityClob"),
        volume_usd=_first_float(raw, "volumeNum", "volume", "volumeClob"),
        category=raw.get("category") or raw.get("seriesSlug"),
        active=bool(raw.get("active", True)),
        closed=bool(raw.get("closed", False)),
        outcome_prices=_prices(raw),
    )


def _prices(raw: dict[str, Any]) -> tuple[float, ...]:
    """Final outcome prices, present once a market resolves."""
    values = _maybe_json_list(raw.get("outcomePrices") or raw.get("outcome_prices"))
    out: list[float] = []
    for value in values:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            return ()
    return tuple(out)


class GammaClient:
    def __init__(self, host: str = GAMMA_HOST, timeout: float = 20.0) -> None:
        self._client = httpx.AsyncClient(base_url=host, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> GammaClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def fetch_open_markets(
        self, limit: int = 400, min_liquidity: float = 0.0, page_size: int = 100
    ) -> list[Market]:
        """Page through open markets, most-traded first."""
        markets: list[Market] = []
        offset = 0
        while len(markets) < limit:
            await MARKET_DATA_LIMITER.acquire()
            params = {
                "limit": min(page_size, limit - len(markets)),
                "offset": offset,
                "active": "true",
                "closed": "false",
                "order": "volumeNum",
                "ascending": "false",
            }
            resp = await self._client.get("/markets", params=params)
            resp.raise_for_status()
            payload = resp.json()
            rows = payload if isinstance(payload, list) else payload.get("data", [])
            if not rows:
                break
            for raw in rows:
                market = parse_market(raw)
                if market is None or market.liquidity_usd < min_liquidity:
                    continue
                markets.append(market)
            offset += len(rows)
            if len(rows) < params["limit"]:
                break
        log.info("gamma.fetched", count=len(markets))
        return markets[:limit]

    async def fetch_by_condition_ids(self, condition_ids: list[str]) -> dict[str, Market]:
        """Look up specific markets, open or closed, to settle positions.

        Gamma's filter parameter for this has changed names across versions, so
        both known spellings are tried before giving up. Failing to find a
        market here is safe -- settlement simply does not happen this cycle and
        is retried next time -- whereas guessing would move money.
        """
        found: dict[str, Market] = {}
        for param in ("condition_ids", "conditionIds"):
            remaining = [cid for cid in condition_ids if cid not in found]
            if not remaining:
                break
            for chunk_start in range(0, len(remaining), 20):
                chunk = remaining[chunk_start : chunk_start + 20]
                await MARKET_DATA_LIMITER.acquire()
                try:
                    resp = await self._client.get("/markets", params=[(param, c) for c in chunk])
                    resp.raise_for_status()
                except httpx.HTTPError as exc:
                    log.warning("gamma.lookup_failed", param=param, error=str(exc))
                    break
                payload = resp.json()
                rows = payload if isinstance(payload, list) else payload.get("data", [])
                for raw in rows:
                    market = parse_market(raw)
                    if market is not None and market.condition_id in condition_ids:
                        found[market.condition_id] = market
        return found
