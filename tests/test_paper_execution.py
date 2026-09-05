"""Paper execution fidelity and portfolio accounting."""

from __future__ import annotations

import pytest

from polyagent.data.models import Fill, Side
from polyagent.data.store import Store
from polyagent.execution.paper import PaperExecutor
from polyagent.execution.portfolio import Portfolio
from polyagent.strategies.base import Leg, Signal
from tests.conftest import book


@pytest.fixture
def portfolio(tmp_path):
    return Portfolio(Store(tmp_path / "t.db"), starting_cash=1_000.0)


def make_signal(legs, edge=5.0):
    return Signal(
        strategy="structural_arb",
        kind="complete_set",
        legs=tuple(legs),
        edge_usd=edge,
        edge_per_dollar=0.05,
        confidence=1.0,
        cluster="cs:0xcond",
        rationale="test",
        condition_ids=("0xcond",),
    )


def buy_leg(token_id, shares, limit, fee_bps=0):
    return Leg(token_id, Side.BUY, shares, limit, fee_bps, condition_id="0xcond")


def test_fill_price_matches_the_book_walk_plus_latency_penalty(portfolio):
    ex = PaperExecutor(portfolio, latency_penalty_ticks=1, tick_size=0.001)
    b = book("yes1", asks=[(0.40, 50), (0.44, 50)])
    sig = make_signal([buy_leg("yes1", 100, 0.50)])

    result = await_(ex.execute(sig, {"yes1": b}))
    assert result.ok
    expected = b.cost_to_buy(100).avg_price + 0.001
    assert result.fills[0].price == pytest.approx(expected)


def test_zero_penalty_reproduces_the_book_walk_exactly(portfolio):
    ex = PaperExecutor(portfolio, latency_penalty_ticks=0)
    b = book("yes1", asks=[(0.40, 50), (0.44, 50)])
    sig = make_signal([buy_leg("yes1", 100, 0.50)])
    result = await_(ex.execute(sig, {"yes1": b}))
    assert result.fills[0].price == pytest.approx(b.cost_to_buy(100).avg_price)


def test_limit_breach_rejects_the_leg(portfolio):
    ex = PaperExecutor(portfolio, latency_penalty_ticks=0)
    b = book("yes1", asks=[(0.60, 100)])
    sig = make_signal([buy_leg("yes1", 100, 0.50)])
    result = await_(ex.execute(sig, {"yes1": b}))
    assert not result.ok
    assert "limit breached" in result.reason


def test_insufficient_depth_rejects(portfolio):
    ex = PaperExecutor(portfolio)
    sig = make_signal([buy_leg("yes1", 100, 0.50)])
    result = await_(ex.execute(sig, {"yes1": book("yes1", asks=[(0.40, 10)])}))
    assert not result.ok
    assert "insufficient depth" in result.reason


def test_insufficient_cash_rejects(portfolio):
    ex = PaperExecutor(portfolio)
    sig = make_signal([buy_leg("yes1", 10_000, 0.50)])
    result = await_(ex.execute(sig, {"yes1": book("yes1", asks=[(0.40, 20_000)])}))
    assert not result.ok
    assert "insufficient cash" in result.reason


def test_multi_leg_is_atomic_nothing_fills_when_one_leg_fails(portfolio):
    """A half-filled arbitrage is a naked bet, so none of it may commit."""
    ex = PaperExecutor(portfolio, latency_penalty_ticks=0)
    cash_before = portfolio.cash
    sig = make_signal([buy_leg("yes1", 100, 0.50), buy_leg("no1", 100, 0.50)])
    books = {
        "yes1": book("yes1", asks=[(0.40, 100)]),
        "no1": book("no1", asks=[(0.45, 10)]),  # too thin
    }
    result = await_(ex.execute(sig, books))
    assert not result.ok
    assert portfolio.cash == cash_before
    assert portfolio.open_positions() == []


def test_complete_set_arb_accounting_end_to_end(portfolio):
    ex = PaperExecutor(portfolio, latency_penalty_ticks=0)
    sig = make_signal([buy_leg("yes1", 100, 0.45), buy_leg("no1", 100, 0.60)])
    books = {
        "yes1": book("yes1", asks=[(0.40, 100)], bids=[(0.39, 100)]),
        "no1": book("no1", asks=[(0.55, 100)], bids=[(0.54, 100)]),
    }
    result = await_(ex.execute(sig, books))
    assert result.ok
    # Paid 40 + 55 = 95 for a basket that returns 100.
    assert portfolio.cash == pytest.approx(1_000.0 - 95.0)
    assert portfolio.deployed_usd() == pytest.approx(95.0)
    assert len(portfolio.open_positions()) == 2

    # Settle it: YES resolves true, NO to zero.
    yes = portfolio.positions["yes1"]
    no = portfolio.positions["no1"]
    portfolio.apply_fill(
        Fill("yes1", Side.SELL, yes.shares, 1.0, 0.0, 0.0), "0xcond", "settle", None, "paper"
    )
    portfolio.apply_fill(
        Fill("no1", Side.SELL, no.shares, 0.0, 0.0, 0.0), "0xcond", "settle", None, "paper"
    )
    assert portfolio.cash == pytest.approx(1_005.0)
    assert portfolio.realized_pnl() == pytest.approx(5.0)


def test_fees_are_charged_against_cash(portfolio):
    ex = PaperExecutor(portfolio, latency_penalty_ticks=0)
    sig = make_signal([buy_leg("yes1", 100, 0.50, fee_bps=100)])
    result = await_(ex.execute(sig, {"yes1": book("yes1", asks=[(0.40, 100)])}))
    assert result.ok
    # 40 notional + 1% of notional in fees.
    assert portfolio.cash == pytest.approx(1_000.0 - 40.0 - 0.40)


def test_positions_survive_a_restart(tmp_path):
    store = Store(tmp_path / "t.db")
    pf = Portfolio(store, starting_cash=500.0)
    pf.apply_fill(Fill("yes1", Side.BUY, 10, 0.40, 0.0, 0.0), "0xc", "arb", "cs:0xc", "paper")
    store.close()

    reopened = Portfolio(Store(tmp_path / "t.db"), starting_cash=500.0)
    assert reopened.cash == pytest.approx(496.0)
    assert reopened.positions["yes1"].shares == pytest.approx(10)
    # Starting bankroll must not be re-seeded on restart.
    assert reopened.starting_bankroll == pytest.approx(500.0)


def test_marks_use_the_bid_not_the_midpoint(portfolio):
    portfolio.apply_fill(
        Fill("yes1", Side.BUY, 10, 0.40, 0.0, 0.0), "0xc", "arb", "cs:0xc", "paper"
    )
    b = book("yes1", asks=[(0.60, 10)], bids=[(0.30, 10)])
    assert portfolio.marks({"yes1": b})["yes1"] == pytest.approx(0.30)


def await_(coro):
    """Run one coroutine to completion. The executor is async; these tests are not."""
    import asyncio

    return asyncio.run(coro)
