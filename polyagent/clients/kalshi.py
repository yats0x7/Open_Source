"""Kalshi client: a second opinion on the same questions.

Kalshi is a CFTC-regulated event exchange listing many of the questions
Polymarket lists. Its public endpoints (`/markets`, `/events`, orderbook) serve
unauthenticated reads, so this needs no key and costs nothing.

**What this is not.** The price gap between two venues is not an arbitrage for
this agent. Capturing it would mean holding both legs, and Kalshi is US-only --
the agent cannot trade there. So a divergence is *information*: evidence that
the Polymarket price is wrong, actionable only as a one-sided directional bet
on Polymarket. That makes it a forecast, not an arb, and it goes through the
calibration gate with everything else. Treating it as risk-free because the
word "arbitrage" is nearby is how you end up with a naked position.

Kalshi quotes in whole cents (1-99); Polymarket quotes in dollars (0.01-0.99).
Everything here converts to the dollar convention at the boundary so nothing
downstream has to remember which venue it came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
import structlog

log = structlog.get_logger(__name__)

KALSHI_HOST = "https://api.elections.kalshi.com"
API_PREFIX = "/trade-api/v2"

CENTS = 100.0


@dataclass(frozen=True, slots=True)
class KalshiMarket:
    ticker: str
    title: str
    yes_bid: float | None
    yes_ask: float | None
    last_price: float | None
    volume: float
    open_interest: float
    close_time: str | None
    status: str

    @property
    def yes_mid(self) -> float | None:
        if self.yes_bid is None or self.yes_ask is None:
            return self.last_price
        return (self.yes_bid + self.yes_ask) / 2

    @property
    def is_liquid(self) -> bool:
        """A quote with no two-sided market is not a second opinion."""
        return self.yes_bid is not None and self.yes_ask is not None and self.volume > 0


def _cents(raw: Any) -> float | None:
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    # A zero bid means "no bid", not "priced at zero".
    if value <= 0:
        return None
    return value / CENTS


def parse_market(raw: dict[str, Any]) -> KalshiMarket | None:
    ticker = raw.get("ticker")
    if not ticker:
        return None
    return KalshiMarket(
        ticker=str(ticker),
        title=str(raw.get("title") or raw.get("subtitle") or ""),
        yes_bid=_cents(raw.get("yes_bid")),
        yes_ask=_cents(raw.get("yes_ask")),
        last_price=_cents(raw.get("last_price")),
        volume=float(raw.get("volume") or 0),
        open_interest=float(raw.get("open_interest") or 0),
        close_time=raw.get("close_time"),
        status=str(raw.get("status", "")),
    )


class KalshiClient:
    def __init__(self, host: str = KALSHI_HOST, timeout: float = 20.0) -> None:
        self._client = httpx.AsyncClient(base_url=host + API_PREFIX, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch_open_markets(
        self, limit: int = 500, raise_on_error: bool = False
    ) -> list[KalshiMarket]:
        """Page through open markets. Cursor-paginated, unauthenticated.

        Swallows transport errors by default so one bad cycle cannot take the
        agent down. ``raise_on_error`` inverts that for preflight, where an
        empty list and a 403 mean very different things and reporting the
        former for the latter sends you looking for the wrong problem.
        """
        markets: list[KalshiMarket] = []
        cursor: str | None = None
        while len(markets) < limit:
            params: dict[str, Any] = {"status": "open", "limit": min(200, limit - len(markets))}
            if cursor:
                params["cursor"] = cursor
            try:
                resp = await self._client.get("/markets", params=params)
                resp.raise_for_status()
                payload = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                log.warning("kalshi.fetch_failed", error=str(exc))
                if raise_on_error and not markets:
                    raise
                break

            rows = payload.get("markets", [])
            if not rows:
                break
            for raw in rows:
                market = parse_market(raw)
                if market is not None:
                    markets.append(market)
            cursor = payload.get("cursor")
            if not cursor:
                break
        log.info("kalshi.fetched", count=len(markets))
        return markets
