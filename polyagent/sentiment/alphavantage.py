"""Alpha Vantage news sentiment.

Chosen over X because the economics are not close. The official X API moved to
pay-per-use at roughly $0.005 per post read in February 2026 with no free tier;
at any useful scan volume that one line item exceeds everything else the agent
spends and trips the die-switch on its own. Alpha Vantage's free tier covers a
daily sweep at no cost, and it returns something better than raw posts: per
article sentiment already scored, with a per-ticker relevance weight.

The binding constraint is **25 requests per day** (5 per minute) on the free
tier. That is a hard architectural limit, not a tuning parameter -- it means one
scheduled sweep of a handful of queries, cached, and never per-market polling.
The budget is persisted so a restart loop cannot burn the quota.

Two response quirks that matter:

* Alpha Vantage signals throttling with HTTP 200 and an ``Information`` key
  rather than an error status, so a naive client reads a rate-limit notice as
  an empty result and silently reports neutral sentiment forever.
* ``limit`` is advisory -- a request for 2 articles returned 50 in testing. The
  cap is applied here rather than trusted upstream.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import structlog

from polyagent.clients.budget import DailyRequestBudget
from polyagent.sentiment.base import SentimentReading

log = structlog.get_logger(__name__)

AV_HOST = "https://www.alphavantage.co"

#: Recency half-life. A week-old article carries half the weight of today's.
HALF_LIFE_SECONDS = 7 * 86_400


def _parse_timestamp(raw: str) -> float | None:
    """Alpha Vantage timestamps look like 20260906T101100."""
    try:
        return time.mktime(time.strptime(raw, "%Y%m%dT%H%M%S"))
    except (TypeError, ValueError):
        return None


def _weight(article: dict[str, Any], tickers: set[str], now: float) -> float:
    """Combine topical relevance with recency."""
    relevance = 1.0
    if tickers:
        scores = [
            float(entry.get("relevance_score", 0) or 0)
            for entry in article.get("ticker_sentiment", [])
            if str(entry.get("ticker", "")).upper() in tickers
        ]
        relevance = max(scores) if scores else 0.0
    published = _parse_timestamp(str(article.get("time_published", "")))
    recency = 1.0
    if published is not None:
        age = max(0.0, now - published)
        recency = 0.5 ** (age / HALF_LIFE_SECONDS)
    return relevance * recency


def _article_score(article: dict[str, Any], tickers: set[str]) -> float | None:
    """Prefer the per-ticker score over the article's overall mood."""
    if tickers:
        scores = [
            float(entry.get("ticker_sentiment_score", 0) or 0)
            for entry in article.get("ticker_sentiment", [])
            if str(entry.get("ticker", "")).upper() in tickers
        ]
        if scores:
            return sum(scores) / len(scores)
    raw = article.get("overall_sentiment_score")
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


class AlphaVantageSentiment:
    name = "alphavantage"

    def __init__(
        self,
        api_key: str,
        budget: DailyRequestBudget,
        host: str = AV_HOST,
        timeout: float = 25.0,
        max_articles: int = 50,
    ) -> None:
        self.enabled = bool(api_key)
        self._api_key = api_key
        self._budget = budget
        self._max_articles = max_articles
        self._client = httpx.AsyncClient(base_url=host, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def read(
        self, query: str, tickers: str = "", topics: str = ""
    ) -> SentimentReading | None:
        """One NEWS_SENTIMENT call, aggregated into a single reading."""
        if not self.enabled:
            return None
        if not self._budget.try_spend(1):
            log.info("alphavantage.budget_exhausted", query=query)
            return None

        params: dict[str, Any] = {
            "function": "NEWS_SENTIMENT",
            "apikey": self._api_key,
            "limit": self._max_articles,
            "sort": "LATEST",
        }
        if tickers:
            params["tickers"] = tickers
        if topics:
            params["topics"] = topics

        try:
            resp = await self._client.get("/query", params=params)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("alphavantage.fetch_failed", query=query, error=str(exc))
            return None

        # Throttling and key errors arrive as HTTP 200 with an advisory key.
        for key in ("Information", "Note", "Error Message"):
            if key in payload:
                log.warning(
                    "alphavantage.throttled_or_rejected",
                    key=key,
                    detail=str(payload[key])[:200],
                )
                return None

        feed = payload.get("feed", [])[: self._max_articles]
        if not feed:
            return None

        wanted = {t.strip().upper() for t in tickers.split(",") if t.strip()}
        now = time.time()
        weighted_total = 0.0
        weight_total = 0.0
        counted = 0
        headlines: list[str] = []

        for article in feed:
            score = _article_score(article, wanted)
            if score is None:
                continue
            weight = _weight(article, wanted, now)
            if weight <= 0:
                continue
            weighted_total += score * weight
            weight_total += weight
            counted += 1
            if len(headlines) < 3:
                headlines.append(str(article.get("title", ""))[:160])

        if weight_total <= 0 or counted == 0:
            return None

        reading = SentimentReading(
            query=query,
            score=max(-1.0, min(1.0, weighted_total / weight_total)),
            article_count=counted,
            source=self.name,
            as_of=now,
            top_headlines=tuple(headlines),
        )
        log.info(
            "alphavantage.read",
            query=query,
            score=round(reading.score, 4),
            articles=counted,
            budget_left=self._budget.remaining(),
        )
        return reading
