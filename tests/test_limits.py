"""Portfolio limits, including the property that caps are never exceeded."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from polyagent.data.models import Fill, Side
from polyagent.data.store import Store
from polyagent.execution.portfolio import Portfolio
from polyagent.risk.limits import LimitConfig, LimitEngine
from polyagent.risk.sizing import kelly_fraction, propose_stake
from polyagent.strategies.base import Leg, Signal
from tests.conftest import book

CFG = LimitConfig(
    max_position_pct=0.02,
    max_cluster_pct=0.06,
    max_deployed_pct=0.20,
    max_book_depth_pct=0.10,
)


@pytest.fixture
def portfolio(tmp_path):
    return Portfolio(Store(tmp_path / "t.db"), starting_cash=1_000.0)


def signal(shares=100.0, price=0.50, cluster="c1", token="yes1"):
    return Signal(
        strategy="s",
        kind="complete_set",
        legs=(Leg(token, Side.BUY, shares, price, 0, "0xc"),),
        edge_usd=5.0,
        edge_per_dollar=0.05,
        confidence=1.0,
        cluster=cluster,
        rationale="",
        condition_ids=("0xc",),
    )


def deep(token="yes1", price=0.50, size=100_000.0):
    return {token: book(token, asks=[(price, size)])}


# --- individual caps ------------------------------------------------------


def test_position_cap_scales_the_signal_down(portfolio):
    engine = LimitEngine(portfolio, CFG)
    # Wants 50 USD; 2% of a 1000 bankroll is 20.
    d = engine.evaluate(signal(shares=100, price=0.50), deep())
    assert d.approved
    assert d.signal.capital_required == pytest.approx(20.0)
    assert "position" in d.reason


def test_liquidity_cap_binds_when_the_book_is_thin(portfolio):
    engine = LimitEngine(portfolio, CFG)
    thin = {"yes1": book("yes1", asks=[(0.50, 50)])}
    d = engine.evaluate(signal(shares=100, price=0.50), thin)
    assert d.approved
    # 10% of 50 resting shares = 5 shares.
    assert d.signal.legs[0].shares == pytest.approx(5.0)
    assert "depth" in d.reason


def test_depth_beyond_the_limit_price_does_not_count(portfolio):
    engine = LimitEngine(portfolio, CFG)
    books = {"yes1": book("yes1", asks=[(0.50, 40), (0.90, 100_000)])}
    d = engine.evaluate(signal(shares=1_000, price=0.50), books)
    assert d.approved
    assert d.signal.legs[0].shares == pytest.approx(4.0)


def test_cluster_cap_accounts_for_existing_exposure(portfolio):
    portfolio.apply_fill(
        Fill("other", Side.BUY, 100, 0.55, 0.0, 0.0), "0xz", "s", "c1", "paper"
    )
    engine = LimitEngine(portfolio, CFG)
    # Cluster cap is 60 USD, 55 already used, so 5 remain.
    d = engine.evaluate(signal(shares=100, price=0.50, cluster="c1"), deep())
    assert d.approved
    assert d.signal.capital_required == pytest.approx(5.0)
    assert "cluster" in d.reason


def test_total_deployed_cap_binds(portfolio):
    portfolio.apply_fill(
        Fill("other", Side.BUY, 100, 1.95, 0.0, 0.0), "0xz", "s", "other", "paper"
    )
    engine = LimitEngine(portfolio, CFG)
    # 195 of a 200 deployed cap already used.
    d = engine.evaluate(signal(shares=100, price=0.50, cluster="fresh"), deep())
    assert d.approved
    assert d.signal.capital_required == pytest.approx(5.0)
    assert "deployed" in d.reason


def test_health_scale_shrinks_everything(portfolio):
    engine = LimitEngine(portfolio, CFG)
    full = engine.evaluate(signal(), deep())
    halved = engine.evaluate(signal(), deep(), health_scale=0.5)
    assert halved.signal.capital_required == pytest.approx(full.signal.capital_required * 0.5)


def test_zero_health_scale_rejects(portfolio):
    engine = LimitEngine(portfolio, CFG)
    d = engine.evaluate(signal(), deep(), health_scale=0.0)
    assert not d.approved
    assert "halted" in d.reason


def test_dust_is_rejected_rather_than_traded(portfolio):
    engine = LimitEngine(portfolio, CFG)
    tiny = {"yes1": book("yes1", asks=[(0.50, 1)])}
    d = engine.evaluate(signal(shares=100, price=0.50), tiny)
    assert not d.approved
    assert "below" in d.reason


def test_missing_book_rejects(portfolio):
    engine = LimitEngine(portfolio, CFG)
    assert not engine.evaluate(signal(), {}).approved


# --- basket invariant -----------------------------------------------------


def test_multi_leg_scaling_stays_uniform(portfolio):
    """The arb guarantee only holds with equal shares on every leg."""
    engine = LimitEngine(portfolio, CFG)
    sig = Signal(
        strategy="s",
        kind="neg_risk_basket",
        legs=(
            Leg("a", Side.BUY, 300.0, 0.30, 0, "0xa"),
            Leg("b", Side.BUY, 300.0, 0.30, 0, "0xb"),
            Leg("c", Side.BUY, 300.0, 0.30, 0, "0xc"),
        ),
        edge_usd=30.0,
        edge_per_dollar=0.1,
        confidence=1.0,
        cluster="nr:evt",
        rationale="",
    )
    books = {
        "a": book("a", asks=[(0.30, 100_000)]),
        "b": book("b", asks=[(0.30, 4_000)]),  # thinnest leg
        "c": book("c", asks=[(0.30, 100_000)]),
    }
    d = engine.evaluate(sig, books)
    assert d.approved
    sizes = {leg.shares for leg in d.signal.legs}
    assert len(sizes) == 1, "legs drifted apart; basket is no longer hedged"


# --- Kelly ----------------------------------------------------------------


def test_kelly_is_zero_without_edge():
    assert kelly_fraction(0.50, 0.50) == 0.0
    assert kelly_fraction(0.40, 0.60) == 0.0


def test_kelly_matches_the_closed_form():
    # p=0.6, c=0.4 -> (0.6-0.4)/(1-0.4)
    assert kelly_fraction(0.6, 0.4) == pytest.approx(0.2 / 0.6)


def test_kelly_handles_degenerate_prices():
    assert kelly_fraction(0.9, 0.0) == 0.0
    assert kelly_fraction(0.9, 1.0) == 0.0


def test_propose_stake_respects_the_edge_floor():
    p = propose_stake(0.52, 0.50, bankroll=1_000, min_edge=0.04)
    assert p.stake_usd == 0.0
    assert "below floor" in p.reason


def test_propose_stake_applies_the_kelly_multiplier():
    p = propose_stake(0.60, 0.40, bankroll=1_000, kelly_multiplier=0.25, min_edge=0.04)
    assert p.kelly_used == pytest.approx(p.kelly_full * 0.25)
    assert p.stake_usd == pytest.approx(p.kelly_used * 1_000)


# --- property: no approved trade may ever breach a cap --------------------


@hyp_settings(max_examples=250, deadline=None)
@given(
    shares=st.floats(min_value=1.0, max_value=100_000.0),
    price=st.floats(min_value=0.01, max_value=0.99),
    depth=st.floats(min_value=1.0, max_value=1_000_000.0),
    health=st.floats(min_value=0.01, max_value=1.0),
    existing=st.floats(min_value=0.0, max_value=150.0),
)
def test_approved_signals_never_exceed_any_cap(tmp_path_factory, shares, price, depth, health, existing):
    store = Store(tmp_path_factory.mktemp("lim") / "t.db")
    pf = Portfolio(store, starting_cash=1_000.0)
    if existing > 0:
        pf.apply_fill(
            Fill("pre", Side.BUY, existing, 1.0, 0.0, 0.0), "0xpre", "s", "c1", "paper"
        )

    engine = LimitEngine(pf, CFG)
    books = {"yes1": book("yes1", asks=[(price, depth)])}
    d = engine.evaluate(signal(shares=shares, price=price, cluster="c1"), books, health)
    if not d.approved:
        return

    capital = d.signal.capital_required
    bankroll = pf.starting_bankroll
    tol = 1e-6

    assert capital <= CFG.max_position_pct * bankroll + tol
    assert pf.cluster_exposure("c1") + capital <= CFG.max_cluster_pct * bankroll + tol
    assert pf.deployed_usd() + capital <= CFG.max_deployed_pct * bankroll + tol
    assert capital <= pf.cash + tol
    usable = books["yes1"].depth_at_or_better(price, Side.BUY) * CFG.max_book_depth_pct
    assert d.signal.legs[0].shares <= usable + tol
    assert d.signal.legs[0].shares <= shares * health + tol
