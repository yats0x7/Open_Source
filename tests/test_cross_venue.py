"""Cross-venue divergence.

The two things that can go wrong are matching the wrong question, and treating
a one-sided bet as if it were an arbitrage. Both get most of the attention here.
"""

from __future__ import annotations

import pytest

from polyagent.brain.calibration import CalibrationGate
from polyagent.clients.kalshi import parse_market
from polyagent.data.store import Store
from polyagent.strategies.cross_venue import CrossVenueStrategy, normalise, similarity
from polyagent.strategies.llm_forecast import LLMForecastStrategy
from tests.conftest import binary_market, book


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def calibrated(store):
    """Give the cross_venue category a record of beating the market."""
    for i in range(40):
        cid = f"0xc{i}"
        store.record_forecast(cid, f"yes{i}", "cross_venue", 0.9, 0.6, "kalshi")
        store.resolve_forecasts(cid, f"yes{i}")
    return CalibrationGate(store, min_samples=30)


def strategy(gate, **kwargs):
    return CrossVenueStrategy(LLMForecastStrategy(gate), **kwargs)


def kalshi(ticker="K1", title="Will it rain?", bid=40, ask=42, volume=5_000):
    return parse_market({
        "ticker": ticker, "title": title, "yes_bid": bid, "yes_ask": ask,
        "volume": volume, "open_interest": 100, "status": "active",
    })


def books_at(yes_ask=0.60, no_ask=0.42, yes_bid=0.58):
    return {
        "yes1": book("yes1", asks=[(yes_ask, 10_000)], bids=[(yes_bid, 10_000)]),
        "no1": book("no1", asks=[(no_ask, 10_000)], bids=[(no_ask - 0.02, 10_000)]),
    }


# --- title matching -------------------------------------------------------


def test_normalise_strips_filler_words():
    assert normalise("Will the Fed cut rates in March?") == "fed cut rates march"


def test_paraphrases_score_highly():
    assert similarity("Will the Fed cut rates in March?", "Will Fed cut rates in March") > 0.9


def test_different_questions_score_low():
    assert similarity("Will the Fed cut rates in March?", "Will Arsenal win the league?") < 0.5


def test_match_found_for_the_same_question(store):
    strat = strategy(CalibrationGate(store))
    pm = binary_market(question="Will the Fed cut rates in March?")
    pairs = strat.match([pm], [kalshi(title="Will Fed cut rates in March")])
    assert len(pairs) == 1
    assert pairs[0].similarity > 0.86


def test_unrelated_reference_is_not_matched(store):
    strat = strategy(CalibrationGate(store))
    pm = binary_market(question="Will the Fed cut rates in March?")
    assert strat.match([pm], [kalshi(title="Will Arsenal win the league?")]) == []


def test_ambiguous_match_is_dropped(store):
    """Two references this similar means we cannot tell which one is the question."""
    strat = strategy(CalibrationGate(store))
    pm = binary_market(question="Will the Fed cut rates in March?")
    references = [
        kalshi(ticker="A", title="Will Fed cut rates in March"),
        kalshi(ticker="B", title="Will the Fed cut rates in March"),
    ]
    assert strat.match([pm], references) == []


def test_illiquid_reference_is_not_a_second_opinion(store):
    strat = strategy(CalibrationGate(store))
    pm = binary_market(question="Will the Fed cut rates in March?")
    thin = kalshi(title="Will Fed cut rates in March", volume=0)
    assert strat.match([pm], [thin]) == []


def test_closed_market_is_skipped(store):
    strat = strategy(CalibrationGate(store))
    pm = binary_market(question="Will the Fed cut rates in March?", closed=True)
    assert strat.match([pm], [kalshi(title="Will Fed cut rates in March")]) == []


# --- signal generation ----------------------------------------------------


def matched(strat, pm_question="Will it rain?", **kw):
    pm = binary_market(question=pm_question)
    pairs = strat.match([pm], [kalshi(title=pm_question, **kw)])
    assert pairs, "fixture should match"
    return pairs[0]


def test_no_signal_while_cross_venue_is_uncalibrated(store):
    """A second venue disagreeing is still just an opinion until it is scored."""
    strat = strategy(CalibrationGate(store, min_samples=30))
    pair = matched(strat, bid=80, ask=82)  # Kalshi 0.81 vs Polymarket 0.60
    assert strat.build_signal(pair, books_at(), 1_000.0, {}) is None


def test_signal_once_calibrated(store):
    strat = strategy(calibrated(store))
    pair = matched(strat, bid=80, ask=82)
    signal = strat.build_signal(pair, books_at(yes_ask=0.60), 1_000.0, {})
    assert signal is not None
    assert signal.meta["category"] == "cross_venue"
    assert signal.cluster == "xv:K1"
    # Routed through the forecast path, so it is a belief, not an arb.
    assert signal.kind == "forecast"
    assert signal.confidence < 1.0


def test_small_divergence_is_ignored(store):
    strat = strategy(calibrated(store), min_divergence=0.05)
    # Kalshi 0.60 vs Polymarket midpoint 0.59 - well inside the floor.
    pair = matched(strat, bid=59, ask=61)
    assert strat.build_signal(pair, books_at(yes_ask=0.60, yes_bid=0.58), 1_000.0, {}) is None


def test_confidence_scales_with_reference_liquidity(store):
    strat = strategy(calibrated(store))
    deep = strat.build_signal(
        matched(strat, bid=80, ask=82, volume=5_000), books_at(), 1_000.0, {}
    )
    shallow = strat.build_signal(
        matched(strat, bid=80, ask=82, volume=50), books_at(), 1_000.0, {}
    )
    assert deep is not None and shallow is not None
    assert deep.confidence > shallow.confidence


def test_reference_without_a_usable_price_yields_nothing(store):
    strat = strategy(calibrated(store))
    pair = matched(strat, bid=80, ask=82)
    # No Polymarket book means no local price to compare against.
    assert strat.build_signal(pair, {}, 1_000.0, {}) is None


def test_fees_are_still_applied_on_the_cross_venue_path(store):
    """A thin divergence has to survive the fee, same as any other forecast."""
    strat = strategy(calibrated(store))
    # Kalshi 0.66 against a 0.60 ask: a 6-point edge, not a 21-point one.
    pair = matched(strat, bid=65, ask=67)
    books = books_at(yes_ask=0.60, yes_bid=0.58)
    assert strat.build_signal(pair, books, 1_000.0, {}) is not None
    # 1200bps on a 0.60 share costs 0.072, which exceeds the 0.06 edge.
    assert strat.build_signal(pair, books, 1_000.0, {"yes1": 1_200}) is None
