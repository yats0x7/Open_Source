"""End-to-end wiring: discovery -> books -> arb -> limits -> paper fill.

Uses stub clients so the whole path runs offline. This is the test that catches
integration mistakes the unit tests cannot see -- a strategy that never receives
fee data, a limit engine wired to the wrong bankroll, a signal that is found but
never executed.
"""

from __future__ import annotations

import asyncio

import pytest

from polyagent.config import Settings
from polyagent.data.models import Market, Token
from polyagent.main import Agent
from polyagent.risk.treasury import HealthTier
from tests.conftest import book


class StubGamma:
    def __init__(self, markets):
        self._markets = markets
        self._resolved = []
        self.calls = 0

    async def fetch_open_markets(self, **_):
        self.calls += 1
        return self._markets

    async def fetch_by_condition_ids(self, condition_ids):
        return {m.condition_id: m for m in self._resolved if m.condition_id in condition_ids}

    def resolve(self, markets):
        self._resolved = markets

    async def aclose(self):
        return None


class StubClob:
    def __init__(self, books, fees=None):
        self._books = books
        self._fees = fees or {}

    async def get_books(self, token_ids):
        return {t: b for t, b in self._books.items() if t in token_ids}

    async def get_fee_bps(self, token_id):
        return self._fees.get(token_id, 0)


def arb_market():
    return Market(
        condition_id="0xc1",
        question="Will X happen?",
        tokens=(Token("yes1", "Yes"), Token("no1", "No")),
        liquidity_usd=50_000.0,
        volume_usd=100_000.0,
    )


def arb_books():
    return {
        "yes1": book("yes1", asks=[(0.40, 5_000)], bids=[(0.39, 5_000)]),
        "no1": book("no1", asks=[(0.55, 5_000)], bids=[(0.54, 5_000)]),
    }


@pytest.fixture
def agent(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        starting_bankroll_usd=1_000.0,
        telegram_bot_token="",
        telegram_chat_id="",
        scan_interval_seconds=5,
    )
    a = Agent(settings)
    a.gamma = StubGamma([arb_market()])
    a.clob = StubClob(arb_books())
    return a


def run(coro):
    return asyncio.run(coro)


def test_full_cycle_finds_and_executes_an_arb(agent):
    run(agent._scan_cycle())

    assert agent.gamma.calls == 1
    assert len(agent.portfolio.open_positions()) == 2
    # Position cap is 2% of 1000 = 20 USD; the raw arb wanted far more.
    assert agent.portfolio.deployed_usd() == pytest.approx(20.0, abs=0.5)
    assert agent._trades == 1
    assert agent.portfolio.cash < 1_000.0


def test_positions_are_equal_sized_so_the_hedge_holds(agent):
    run(agent._scan_cycle())
    shares = {round(p.shares, 6) for p in agent.portfolio.open_positions()}
    assert len(shares) == 1


def test_no_trade_when_the_basket_is_not_mispriced(tmp_path):
    settings = Settings(data_dir=tmp_path, starting_bankroll_usd=1_000.0)
    a = Agent(settings)
    a.gamma = StubGamma([arb_market()])
    a.clob = StubClob(
        {
            "yes1": book("yes1", asks=[(0.50, 5_000)], bids=[(0.49, 5_000)]),
            "no1": book("no1", asks=[(0.52, 5_000)], bids=[(0.51, 5_000)]),
        }
    )
    run(a._scan_cycle())
    assert a.portfolio.open_positions() == []
    assert a._trades == 0
    assert a.portfolio.cash == pytest.approx(1_000.0)


def test_halted_agent_does_not_trade(agent):
    agent.treasury.halt("test")
    run(agent._scan_cycle())
    assert agent.portfolio.open_positions() == []
    assert agent._trades == 0


def test_dead_agent_does_not_trade_and_announces_once(agent, monkeypatch):
    from polyagent.risk import treasury as treasury_mod

    monkeypatch.setattr(treasury_mod.Treasury, "is_dead", property(lambda _self: True))
    sent: list[str] = []

    async def capture(text, markdown=True):
        sent.append(text)

    agent.telegram.send = capture

    run(agent._scan_cycle())
    run(agent._scan_cycle())

    assert agent.portfolio.open_positions() == []
    assert len(sent) == 1, "death should be announced exactly once"
    assert "shut itself down" in sent[0]


def test_books_are_snapshotted_for_later_replay(agent):
    run(agent._scan_cycle())
    stored = agent.store.latest_book("yes1")
    assert stored is not None
    assert stored.best_ask == pytest.approx(0.40)


def test_equity_snapshot_is_written_each_cycle(agent):
    run(agent._scan_cycle())
    assert agent.store.latest_equity() is not None


def test_cycle_survives_a_client_failure(agent):
    class Broken:
        async def get_books(self, _):
            raise RuntimeError("upstream down")

        async def get_fee_bps(self, _):
            return 0

    agent.clob = Broken()
    # The supervising loop swallows and logs; the cycle itself may raise.
    with pytest.raises(RuntimeError):
        run(agent._scan_cycle())
    assert agent.portfolio.cash == pytest.approx(1_000.0)


def _fresh_agent(tmp_path):
    settings = Settings(data_dir=tmp_path, starting_bankroll_usd=1_000.0)
    a = Agent(settings)
    a.gamma = StubGamma([arb_market()])
    a.clob = StubClob(arb_books())
    return a


def test_health_scale_from_treasury_reaches_sizing(tmp_path):
    """A soft drawdown must halve the position the limits would otherwise allow."""
    healthy = _fresh_agent(tmp_path / "healthy")
    run(healthy._scan_cycle())
    full = healthy.portfolio.deployed_usd()
    assert full > 0

    # Separate data dir: sharing one would let the first agent's positions
    # count against the second's deployed-capital limit.
    impaired = _fresh_agent(tmp_path / "impaired")
    original = impaired.treasury.assess
    impaired.treasury.assess = lambda equity, now=None: original(880.0, now)  # -12%

    run(impaired._scan_cycle())
    assert impaired.treasury.assess(880.0).tier is HealthTier.SOFT_DRAWDOWN
    assert impaired.portfolio.deployed_usd() == pytest.approx(full * 0.5, rel=0.05)


# --- settlement -----------------------------------------------------------


def resolved_market(winner_price=1.0):
    m = arb_market()
    return Market(
        condition_id=m.condition_id,
        question=m.question,
        tokens=m.tokens,
        closed=True,
        active=False,
        outcome_prices=(winner_price, 1.0 - winner_price),
    )


def test_settlement_realises_the_arb_profit(agent):
    run(agent._scan_cycle())
    deployed = agent.portfolio.deployed_usd()
    assert deployed > 0

    agent.gamma.resolve([resolved_market(winner_price=1.0)])
    run(agent._settle_cycle())

    assert agent.portfolio.open_positions() == []
    # The basket returns $1 per share regardless of which side won.
    assert agent.portfolio.realized_pnl() > 0
    assert agent.portfolio.cash > 1_000.0


def test_settlement_is_side_agnostic_for_a_complete_set(agent):
    """The whole point of the hedge: the losing leg does not matter."""
    run(agent._scan_cycle())
    agent.gamma.resolve([resolved_market(winner_price=0.0)])  # NO wins instead
    run(agent._settle_cycle())
    assert agent.portfolio.open_positions() == []
    assert agent.portfolio.cash > 1_000.0


def test_ambiguous_resolution_is_left_alone(agent):
    """Two winners, or none, must not settle anything automatically."""
    run(agent._scan_cycle())
    before = agent.portfolio.deployed_usd()
    ambiguous = Market(
        condition_id="0xc1",
        question="Will X happen?",
        tokens=arb_market().tokens,
        closed=True,
        outcome_prices=(1.0, 1.0),
    )
    agent.gamma.resolve([ambiguous])
    run(agent._settle_cycle())
    assert agent.portfolio.deployed_usd() == pytest.approx(before)
    assert len(agent.portfolio.open_positions()) == 2


def test_open_market_does_not_settle(agent):
    run(agent._scan_cycle())
    agent.gamma.resolve([arb_market()])  # still open
    run(agent._settle_cycle())
    assert len(agent.portfolio.open_positions()) == 2


def test_settlement_scores_open_forecasts(agent):
    agent.store.record_forecast("0xc1", "yes1", "politics", 0.8, 0.5, "m")
    run(agent._scan_cycle())
    agent.gamma.resolve([resolved_market(winner_price=1.0)])
    run(agent._settle_cycle())

    scores = agent.store.calibration_by_category(min_samples=1)
    assert "politics" in scores
    model_brier, market_brier, n = scores["politics"]
    assert n == 1
    assert model_brier == pytest.approx(0.04)   # (0.8 - 1)^2
    assert market_brier == pytest.approx(0.25)  # (0.5 - 1)^2


# --- streaming and REST fallback ------------------------------------------


class CountingClob(StubClob):
    """Records which tokens actually went out over REST."""

    def __init__(self, books, fees=None):
        super().__init__(books, fees)
        self.rest_calls: list[list[str]] = []

    async def get_books(self, token_ids):
        self.rest_calls.append(sorted(token_ids))
        return await super().get_books(token_ids)


def stream_snapshot(token, bid, ask):
    return {
        "event_type": "book",
        "asset_id": token,
        "bids": [{"price": str(bid), "size": "5000"}],
        "asks": [{"price": str(ask), "size": "5000"}],
    }


def test_fresh_stream_books_avoid_the_rest_call(agent):
    agent.clob = CountingClob(arb_books())
    now = __import__("time").time()
    agent.stream.handle_payload(stream_snapshot("yes1", 0.39, 0.40), now=now)
    agent.stream.handle_payload(stream_snapshot("no1", 0.54, 0.55), now=now)

    run(agent._scan_cycle())

    assert agent.clob.rest_calls == [], "everything was fresh; nothing needed re-fetching"
    assert agent._streamed == 2


def test_stale_stream_books_fall_back_to_rest(agent):
    agent.clob = CountingClob(arb_books())
    stale = __import__("time").time() - 3_600
    agent.stream.handle_payload(stream_snapshot("yes1", 0.39, 0.40), now=stale)
    agent.stream.handle_payload(stream_snapshot("no1", 0.54, 0.55), now=stale)

    run(agent._scan_cycle())

    assert agent.clob.rest_calls == [["no1", "yes1"]], "stale books must be re-fetched"
    assert agent._streamed == 0
    # And the cycle still worked off the REST data.
    assert len(agent.portfolio.open_positions()) == 2


def test_partial_stream_coverage_fetches_only_the_gap(agent):
    agent.clob = CountingClob(arb_books())
    now = __import__("time").time()
    agent.stream.handle_payload(stream_snapshot("yes1", 0.39, 0.40), now=now)

    run(agent._scan_cycle())

    assert agent.clob.rest_calls == [["no1"]]
    assert agent._streamed == 1


def test_streaming_can_be_disabled(tmp_path):
    settings = Settings(
        data_dir=tmp_path, starting_bankroll_usd=1_000.0, enable_websocket=False
    )
    a = Agent(settings)
    a.gamma = StubGamma([arb_market()])
    a.clob = CountingClob(arb_books())
    now = __import__("time").time()
    a.stream.handle_payload(stream_snapshot("yes1", 0.39, 0.40), now=now)

    run(a._scan_cycle())

    assert a.clob.rest_calls == [["no1", "yes1"]], "disabled means REST for everything"
    assert a._streamed == 0
