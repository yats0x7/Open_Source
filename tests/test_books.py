"""Book-walking math. Every sizing and arb decision rests on these."""

from __future__ import annotations

import pytest

from polyagent.data.models import OrderBook, Side
from tests.conftest import book


def test_levels_are_sorted_regardless_of_input_order():
    b = OrderBook.from_api(
        "t",
        {
            "asks": [{"price": 0.6, "size": 10}, {"price": 0.4, "size": 5}],
            "bids": [{"price": 0.2, "size": 7}, {"price": 0.35, "size": 3}],
        },
    )
    assert b.best_ask == pytest.approx(0.4)
    assert b.best_bid == pytest.approx(0.35)
    assert [a.price for a in b.asks] == [0.4, 0.6]
    assert [x.price for x in b.bids] == [0.35, 0.2]


def test_zero_size_levels_are_dropped():
    b = book("t", asks=[(0.4, 0.0), (0.5, 10)])
    assert b.best_ask == pytest.approx(0.5)


def test_cost_to_buy_walks_multiple_levels():
    b = book("t", asks=[(0.40, 100), (0.45, 100)])
    fill = b.cost_to_buy(150)
    # 100 @ 0.40 + 50 @ 0.45 = 40 + 22.5
    assert fill.notional == pytest.approx(62.5)
    assert fill.avg_price == pytest.approx(62.5 / 150)
    assert fill.worst_price == pytest.approx(0.45)
    assert fill.levels_consumed == 2
    assert fill.complete


def test_cost_to_buy_is_incomplete_past_the_book():
    b = book("t", asks=[(0.40, 100)])
    fill = b.cost_to_buy(150)
    assert not fill.complete
    assert fill.shares == pytest.approx(100)


def test_shares_for_budget_inverts_cost_to_buy():
    b = book("t", asks=[(0.40, 100), (0.45, 100)])
    fill = b.shares_for_budget(62.5)
    assert fill.shares == pytest.approx(150)
    assert fill.notional == pytest.approx(62.5)


def test_shares_for_budget_stops_at_book_end():
    b = book("t", asks=[(0.50, 10)])
    fill = b.shares_for_budget(1_000)
    assert fill.shares == pytest.approx(10)
    assert fill.notional == pytest.approx(5.0)
    assert not fill.complete


def test_depth_at_or_better_ignores_far_levels():
    b = book("t", asks=[(0.40, 100), (0.60, 900)], bids=[(0.35, 50), (0.10, 900)])
    assert b.depth_at_or_better(0.45, Side.BUY) == pytest.approx(100)
    assert b.depth_at_or_better(0.60, Side.BUY) == pytest.approx(1000)
    assert b.depth_at_or_better(0.30, Side.SELL) == pytest.approx(50)


def test_empty_book_yields_empty_fill():
    b = book("t", asks=[])
    assert b.is_empty
    assert b.cost_to_buy(10).shares == 0
    assert b.shares_for_budget(10).shares == 0
