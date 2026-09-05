"""Structural arbitrage.

The asymmetry that shapes these tests: a missed arb costs nothing, a phantom
arb costs the whole position. So the false-positive cases get more attention
than the true-positive ones.
"""

from __future__ import annotations

import pytest

from polyagent.strategies.fees import FeeModel, taker_fee_usd
from polyagent.strategies.structural_arb import StructuralArbStrategy, plan_basket
from tests.conftest import binary_market, book, candidate_market


@pytest.fixture
def strat():
    return StructuralArbStrategy(min_profit_usd=0.10, min_edge_per_dollar=0.001)


# --- complete set ---------------------------------------------------------


def test_complete_set_arb_is_found_when_yes_plus_no_below_one(strat):
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.40, 100)]),
        "no1": book("no1", asks=[(0.55, 100)]),
    }
    sig = strat.scan_complete_set(m, books, fee_bps={})
    assert sig is not None
    assert sig.kind == "complete_set"
    assert sig.confidence == 1.0
    # Expected fill is 0.95 for a basket worth 1.00, but the quoted limits carry
    # a 2-tick buffer per leg, so the *guaranteed* edge is 100 * (1 - 0.954).
    assert sig.edge_usd == pytest.approx(4.6)
    assert sig.edge_per_dollar == pytest.approx(4.6 / 95.4)
    assert sig.meta["expected_edge_usd"] == pytest.approx(5.0)
    assert {leg.token_id for leg in sig.legs} == {"yes1", "no1"}
    assert all(leg.shares == pytest.approx(100) for leg in sig.legs)


def test_no_arb_when_basket_costs_a_dollar_or_more(strat):
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.50, 100)]),
        "no1": book("no1", asks=[(0.50, 100)]),
    }
    assert strat.scan_complete_set(m, books, fee_bps={}) is None


def test_fees_can_erase_a_marginal_arb(strat):
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.49, 100)]),
        "no1": book("no1", asks=[(0.50, 100)]),
    }
    # Gross edge is 1.00 USD on 100 shares. A 200bps fee on ~99 notional
    # exceeds that and the signal must disappear.
    assert strat.scan_complete_set(m, books, fee_bps={}) is not None
    killed = strat.scan_complete_set(m, books, fee_bps={"yes1": 200, "no1": 200})
    assert killed is None


def test_size_is_capped_by_the_thinner_leg(strat):
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.40, 1_000)]),
        "no1": book("no1", asks=[(0.50, 7)]),
    }
    sig = strat.scan_complete_set(m, books, fee_bps={})
    assert sig is not None
    assert all(leg.shares == pytest.approx(7) for leg in sig.legs)
    # 7 shares quoted at 0.402 + 0.502.
    assert sig.edge_usd == pytest.approx(7 * (1 - 0.904))


def test_optimum_stops_before_an_unprofitable_deeper_level(strat):
    """Taking the deeper level would turn a profit into a loss; size must stop."""
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.30, 50), (0.80, 500)]),
        "no1": book("no1", asks=[(0.50, 500)]),
    }
    sig = strat.scan_complete_set(m, books, fee_bps={})
    assert sig is not None
    # 50 shares: expected cost 0.80/share. Going deeper costs 1.30/share.
    assert all(leg.shares == pytest.approx(50) for leg in sig.legs)
    assert sig.meta["expected_edge_usd"] == pytest.approx(10.0)
    assert sig.edge_usd == pytest.approx(50 * (1 - 0.804))


def test_limit_price_is_the_worst_level_touched_plus_a_buffer(strat):
    """Quoting the expected fill exactly would mean never filling."""
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.30, 40), (0.35, 60)]),
        "no1": book("no1", asks=[(0.50, 100)]),
    }
    sig = strat.scan_complete_set(m, books, fee_bps={})
    assert sig is not None
    yes_leg = next(leg for leg in sig.legs if leg.token_id == "yes1")
    assert yes_leg.limit_price == pytest.approx(0.35 + 0.002)


def test_reported_edge_survives_paying_the_quoted_limit(strat):
    """The headline edge must be the floor, not the hope."""
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.40, 100)]),
        "no1": book("no1", asks=[(0.55, 100)]),
    }
    sig = strat.scan_complete_set(m, books, fee_bps={})
    assert sig is not None
    worst_cost = sum(leg.shares * leg.limit_price for leg in sig.legs)
    payout = sig.legs[0].shares
    assert sig.edge_usd == pytest.approx(payout - worst_cost)
    assert sig.edge_usd > 0


def test_edge_thinner_than_the_slippage_buffer_is_rejected(strat):
    """An arb that only exists if nothing moves is not an arb."""
    m = binary_market()
    books = {
        "yes1": book("yes1", asks=[(0.4985, 1_000)]),
        "no1": book("no1", asks=[(0.4985, 1_000)]),
    }
    # Gross 0.003/share, but 2 ticks on each of two legs costs 0.004/share.
    assert strat.scan_complete_set(m, books, fee_bps={}) is None


def test_missing_book_yields_no_signal(strat):
    m = binary_market()
    assert strat.scan_complete_set(m, {"yes1": book("yes1", asks=[(0.4, 10)])}, {}) is None


def test_closed_market_yields_no_signal(strat):
    m = binary_market(closed=True)
    books = {
        "yes1": book("yes1", asks=[(0.40, 100)]),
        "no1": book("no1", asks=[(0.50, 100)]),
    }
    assert strat.scan_complete_set(m, books, fee_bps={}) is None


# --- negative-risk baskets ------------------------------------------------


def _three_way_books(prices: tuple[float, float, float], size: float = 100.0):
    return {f"yes{i}": book(f"yes{i}", asks=[(p, size)]) for i, p in enumerate(prices, start=1)}


def test_neg_risk_basket_found_when_yes_prices_sum_below_one(strat):
    markets = [candidate_market(i) for i in (1, 2, 3)]
    books = _three_way_books((0.30, 0.30, 0.30))
    sig = strat.scan_neg_risk_basket("evt1", markets, books, fee_bps={})
    assert sig is not None
    assert sig.kind == "neg_risk_basket"
    assert len(sig.legs) == 3
    # 100 shares at an expected 0.90, quoted at 0.906 across three legs.
    assert sig.meta["expected_edge_usd"] == pytest.approx(10.0)
    assert sig.edge_usd == pytest.approx(100 * (1 - 0.906))


def test_neg_risk_basket_rejected_when_sum_is_at_least_one(strat):
    markets = [candidate_market(i) for i in (1, 2, 3)]
    books = _three_way_books((0.34, 0.33, 0.34))
    assert strat.scan_neg_risk_basket("evt1", markets, books, fee_bps={}) is None


def test_basket_rejected_when_a_leg_lacks_the_neg_risk_flag(strat):
    """Without the venue's mutual-exclusivity guarantee this is a naked bet."""
    markets = [candidate_market(1), candidate_market(2), candidate_market(3, neg_risk=False)]
    books = _three_way_books((0.30, 0.30, 0.30))
    assert strat.scan_neg_risk_basket("evt1", markets, books, fee_bps={}) is None


def test_basket_rejected_when_a_leg_is_closed(strat):
    markets = [candidate_market(1), candidate_market(2), candidate_market(3, closed=True)]
    books = _three_way_books((0.30, 0.30, 0.30))
    assert strat.scan_neg_risk_basket("evt1", markets, books, fee_bps={}) is None


def test_basket_rejected_when_legs_span_events(strat):
    markets = [candidate_market(1), candidate_market(2), candidate_market(3, event_id="other")]
    books = _three_way_books((0.30, 0.30, 0.30))
    assert strat.scan_neg_risk_basket("evt1", markets, books, fee_bps={}) is None


def test_basket_rejected_on_duplicate_market(strat):
    dup = candidate_market(1)
    books = _three_way_books((0.30, 0.30, 0.30))
    assert strat.scan_neg_risk_basket("evt1", [dup, dup], books, fee_bps={}) is None


def test_basket_rejected_with_a_single_leg(strat):
    assert strat.scan_neg_risk_basket("evt1", [candidate_market(1)], _three_way_books((0.3, 0.3, 0.3)), {}) is None


def test_basket_rejected_when_a_leg_has_no_offers(strat):
    markets = [candidate_market(i) for i in (1, 2, 3)]
    books = _three_way_books((0.30, 0.30, 0.30))
    books["yes3"] = book("yes3", asks=[])
    assert strat.scan_neg_risk_basket("evt1", markets, books, fee_bps={}) is None


# --- floors and driver ----------------------------------------------------


def test_dust_edges_are_filtered_by_the_profit_floor():
    strict = StructuralArbStrategy(min_profit_usd=1.00, min_edge_per_dollar=0.0)
    m = binary_market()
    books = {"yes1": book("yes1", asks=[(0.499, 10)]), "no1": book("no1", asks=[(0.50, 10)])}
    assert strict.scan_complete_set(m, books, fee_bps={}) is None


def test_scan_returns_signals_sorted_by_edge_per_dollar(strat):
    thin = binary_market("0xthin", yes_id="ty", no_id="tn")
    fat = binary_market("0xfat", yes_id="fy", no_id="fn")
    books = {
        "ty": book("ty", asks=[(0.49, 100)]),
        "tn": book("tn", asks=[(0.50, 100)]),
        "fy": book("fy", asks=[(0.30, 100)]),
        "fn": book("fn", asks=[(0.50, 100)]),
    }
    signals = strat.scan([thin, fat], books, fee_bps={})
    assert [s.condition_ids[0] for s in signals] == ["0xfat", "0xthin"]


def test_plan_basket_rejects_mismatched_fee_list():
    assert plan_basket([book("a", asks=[(0.4, 10)])], [0, 0]) is None


# --- fee model ------------------------------------------------------------


def test_notional_fee_model_is_never_cheaper_than_the_venue_formula():
    """The default model must be a conservative bound at every price."""
    for price in (0.01, 0.25, 0.5, 0.75, 0.99):
        notional = taker_fee_usd(200, price, 100, FeeModel.NOTIONAL)
        venue = taker_fee_usd(200, price, 100, FeeModel.POLYMARKET)
        assert notional >= venue - 1e-12, price


def test_zero_fee_rate_costs_nothing():
    assert taker_fee_usd(0, 0.5, 100) == 0.0
