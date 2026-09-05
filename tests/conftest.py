from __future__ import annotations

import pytest

from polyagent.data.models import Market, OrderBook, Token


def book(token_id: str, asks: list[tuple[float, float]], bids: list[tuple[float, float]] | None = None) -> OrderBook:
    """Build an OrderBook from (price, size) tuples."""
    return OrderBook.from_api(
        token_id,
        {
            "asks": [{"price": p, "size": s} for p, s in asks],
            "bids": [{"price": p, "size": s} for p, s in (bids or [])],
        },
        timestamp=1_700_000_000.0,
    )


def binary_market(
    condition_id: str = "0xcond",
    yes_id: str = "yes1",
    no_id: str = "no1",
    **kwargs,
) -> Market:
    defaults = dict(
        question="Will it rain?",
        tokens=(Token(yes_id, "Yes"), Token(no_id, "No")),
        neg_risk=False,
        event_id=None,
        active=True,
        closed=False,
        liquidity_usd=10_000.0,
    )
    defaults.update(kwargs)
    return Market(condition_id=condition_id, **defaults)


def candidate_market(idx: int, event_id: str = "evt1", **kwargs) -> Market:
    """One leg of a mutually exclusive (negative-risk) event."""
    defaults = dict(
        question=f"Will candidate {idx} win?",
        tokens=(Token(f"yes{idx}", "Yes"), Token(f"no{idx}", "No")),
        neg_risk=True,
        event_id=event_id,
        active=True,
        closed=False,
        liquidity_usd=10_000.0,
    )
    defaults.update(kwargs)
    return Market(condition_id=f"0xc{idx}", **defaults)


@pytest.fixture
def make_book():
    return book


@pytest.fixture
def make_binary():
    return binary_market


@pytest.fixture
def make_candidate():
    return candidate_market
