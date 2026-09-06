"""Reference data: request budgets, FRED, Kalshi, Alpha Vantage sentiment."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from polyagent.clients.budget import DailyRequestBudget
from polyagent.clients.fred import FredClient
from polyagent.clients.kalshi import KalshiClient, parse_market
from polyagent.data.store import Store
from polyagent.sentiment.alphavantage import AlphaVantageSentiment

DAY = 86_400


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def mock_client(base_url: str, handler):
    return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handler))


# --- daily request budget -------------------------------------------------


def test_budget_allows_up_to_the_limit(store):
    budget = DailyRequestBudget(store, "av", limit=3)
    assert all(budget.try_spend() for _ in range(3))
    assert not budget.try_spend()
    assert budget.remaining() == 0


def test_budget_rejects_an_oversized_reservation(store):
    budget = DailyRequestBudget(store, "av", limit=3)
    assert not budget.try_spend(4)
    assert budget.used() == 0, "a rejected reservation must not consume quota"


def test_budget_resets_on_the_next_utc_day(store):
    budget = DailyRequestBudget(store, "av", limit=2)
    now = time.time()
    assert budget.try_spend(2, now=now)
    assert not budget.try_spend(1, now=now)
    assert budget.try_spend(1, now=now + DAY)


def test_budget_survives_a_restart(tmp_path):
    """A crash loop must not be able to reset the counter and burn the quota."""
    budget = DailyRequestBudget(Store(tmp_path / "t.db"), "av", limit=2)
    budget.try_spend(2)
    reopened = DailyRequestBudget(Store(tmp_path / "t.db"), "av", limit=2)
    assert reopened.remaining() == 0
    assert not reopened.try_spend()


# --- FRED -----------------------------------------------------------------


def fred_payload(rows):
    return {"observations": rows}


def test_fred_parses_observations_newest_first(store):
    def handler(request):
        assert request.url.params["series_id"] == "CPIAUCSL"
        return httpx.Response(200, json=fred_payload([
            {"date": "2026-08-01", "value": "324.1"},
            {"date": "2026-07-01", "value": "323.0"},
        ]))

    client = FredClient(api_key="k")
    client._client = mock_client("https://fred", handler)
    obs = run(client.observations("CPIAUCSL"))
    assert [o.date for o in obs] == ["2026-08-01", "2026-07-01"]
    assert obs[0].value == pytest.approx(324.1)


def test_fred_skips_missing_values_rather_than_reading_them_as_zero(store):
    """FRED encodes a missing observation as '.', which is not a data point."""
    def handler(request):
        return httpx.Response(200, json=fred_payload([
            {"date": "2026-08-01", "value": "."},
            {"date": "2026-07-01", "value": "4.2"},
        ]))

    client = FredClient(api_key="k")
    client._client = mock_client("https://fred", handler)
    obs = run(client.observations("UNRATE"))
    assert len(obs) == 1
    assert obs[0].value == pytest.approx(4.2)


def test_fred_returns_nothing_without_a_key():
    assert run(FredClient(api_key="").observations("CPIAUCSL")) == []


def test_fred_survives_an_http_error():
    def handler(request):
        return httpx.Response(500)

    client = FredClient(api_key="k")
    client._client = mock_client("https://fred", handler)
    assert run(client.observations("CPIAUCSL")) == []


# --- Kalshi ---------------------------------------------------------------


def test_kalshi_converts_cents_to_dollars():
    market = parse_market({
        "ticker": "T1", "title": "Will X happen?",
        "yes_bid": 42, "yes_ask": 45, "last_price": 43,
        "volume": 500, "open_interest": 100, "status": "active",
    })
    assert market is not None
    assert market.yes_bid == pytest.approx(0.42)
    assert market.yes_ask == pytest.approx(0.45)
    assert market.yes_mid == pytest.approx(0.435)


def test_kalshi_zero_bid_means_no_bid_not_a_zero_price():
    market = parse_market({
        "ticker": "T1", "title": "x", "yes_bid": 0, "yes_ask": 45,
        "last_price": 44, "volume": 10, "status": "active",
    })
    assert market is not None
    assert market.yes_bid is None
    # With one side missing, the mid falls back to the last trade.
    assert market.yes_mid == pytest.approx(0.44)
    assert not market.is_liquid


def test_kalshi_market_without_ticker_is_dropped():
    assert parse_market({"title": "x"}) is None


def test_kalshi_liquidity_requires_two_sides_and_volume():
    liquid = parse_market({"ticker": "a", "title": "x", "yes_bid": 40,
                           "yes_ask": 42, "volume": 10, "status": "active"})
    no_volume = parse_market({"ticker": "b", "title": "x", "yes_bid": 40,
                              "yes_ask": 42, "volume": 0, "status": "active"})
    assert liquid.is_liquid
    assert not no_volume.is_liquid


def test_kalshi_pagination_follows_the_cursor():
    pages = {
        None: {"markets": [{"ticker": "a", "title": "x", "yes_bid": 40, "yes_ask": 42,
                            "volume": 5, "status": "active"}], "cursor": "next"},
        "next": {"markets": [{"ticker": "b", "title": "y", "yes_bid": 30, "yes_ask": 32,
                              "volume": 5, "status": "active"}], "cursor": None},
    }

    def handler(request):
        return httpx.Response(200, json=pages[request.url.params.get("cursor")])

    client = KalshiClient()
    client._client = mock_client("https://kalshi", handler)
    markets = run(client.fetch_open_markets(limit=10))
    assert [m.ticker for m in markets] == ["a", "b"]


# --- Alpha Vantage sentiment ---------------------------------------------


def av_article(title, published, overall, ticker_scores=None):
    return {
        "title": title,
        "time_published": published,
        "overall_sentiment_score": overall,
        "ticker_sentiment": [
            {"ticker": t, "relevance_score": str(r), "ticker_sentiment_score": str(s)}
            for t, r, s in (ticker_scores or [])
        ],
    }


def av_source(store, payload, limit=25):
    def handler(request):
        return httpx.Response(200, json=payload)

    source = AlphaVantageSentiment(
        "key", DailyRequestBudget(store, "av", limit=limit)
    )
    source._client = mock_client("https://av", handler)
    return source


def now_stamp(offset_days=0.0):
    return time.strftime("%Y%m%dT%H%M%S", time.localtime(time.time() - offset_days * DAY))


def test_sentiment_aggregates_articles(store):
    payload = {"feed": [
        av_article("a", now_stamp(), 0.5),
        av_article("b", now_stamp(), -0.1),
        av_article("c", now_stamp(), 0.3),
    ]}
    reading = run(av_source(store, payload).read("macro"))
    assert reading is not None
    assert reading.article_count == 3
    assert reading.score == pytest.approx((0.5 - 0.1 + 0.3) / 3, abs=1e-3)


def test_throttling_returns_none_rather_than_neutral(store):
    """Alpha Vantage signals a rate limit with HTTP 200 and an advisory key."""
    payload = {"Information": "Thank you for using Alpha Vantage! Our standard API "
                              "rate limit is 25 requests per day."}
    assert run(av_source(store, payload).read("macro")) is None


def test_recent_articles_outweigh_stale_ones(store):
    fresh = {"feed": [av_article("fresh", now_stamp(0), 1.0),
                      av_article("old", now_stamp(28), -1.0)]}
    reading = run(av_source(store, fresh).read("macro"))
    assert reading is not None
    # 28 days is four half-lives, so the negative article carries ~1/16 weight.
    assert reading.score > 0.8


def test_per_ticker_score_is_preferred_over_the_overall_mood(store):
    payload = {"feed": [
        av_article("a", now_stamp(), overall=-0.9,
                   ticker_scores=[("CRYPTO:BTC", 0.9, 0.5), ("TSLA", 0.9, -0.9)]),
    ]}
    reading = run(av_source(store, payload).read("btc", tickers="CRYPTO:BTC"))
    assert reading is not None
    assert reading.score == pytest.approx(0.5, abs=1e-6)


def test_irrelevant_articles_are_dropped_for_a_ticker_query(store):
    payload = {"feed": [
        av_article("unrelated", now_stamp(), overall=0.9,
                   ticker_scores=[("TSLA", 0.9, 0.9)]),
    ]}
    assert run(av_source(store, payload).read("btc", tickers="CRYPTO:BTC")) is None


def test_budget_blocks_the_call_entirely(store):
    payload = {"feed": [av_article("a", now_stamp(), 0.5)]}
    source = av_source(store, payload, limit=1)
    assert run(source.read("first")) is not None
    assert run(source.read("second")) is None


def test_thin_coverage_is_flagged_as_not_meaningful(store):
    payload = {"feed": [av_article("a", now_stamp(), 0.5)]}
    reading = run(av_source(store, payload).read("macro"))
    assert reading is not None
    assert not reading.is_meaningful, "one article is a mood, not a signal"


def test_disabled_without_a_key(store):
    source = AlphaVantageSentiment("", DailyRequestBudget(store, "av", 25))
    assert not source.enabled
    assert run(source.read("macro")) is None


def test_empty_feed_yields_nothing(store):
    assert run(av_source(store, {"feed": []}).read("macro")) is None
    assert run(av_source(store, json.loads("{}")).read("macro")) is None
