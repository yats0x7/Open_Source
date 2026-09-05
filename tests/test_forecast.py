"""Forecast strategy and the calibration gate.

The gate is the interesting part: being accurate is easy on a prediction
market, because agreeing with the price is usually right. These tests pin down
that the agent only gets to trade a category once it has out-scored the price
itself.
"""

from __future__ import annotations

import pytest

from polyagent.brain.calibration import CalibrationGate
from polyagent.brain.thesis import Verdict
from polyagent.data.store import Store
from polyagent.strategies.llm_forecast import LLMForecastStrategy
from tests.conftest import binary_market, book


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def seed(store, n, p_model_fn, p_market_fn, outcome_fn, category="politics"):
    """Record n resolved forecasts with chosen model/market probabilities."""
    for i in range(n):
        cid = f"0xc{i}"
        store.record_forecast(cid, f"yes{i}", category, p_model_fn(i), p_market_fn(i), "m")
        winner = f"yes{i}" if outcome_fn(i) else f"no{i}"
        store.resolve_forecasts(cid, winner)


# --- calibration gate -----------------------------------------------------


def test_gate_blocks_with_no_history(store):
    gate = CalibrationGate(store)
    assert not gate.allows_trading("politics")
    assert "no resolved forecasts" in gate.status("politics").reason


def test_gate_blocks_below_the_sample_floor(store):
    # Perfect forecasts, but only five of them.
    seed(store, 5, lambda i: 1.0, lambda i: 0.5, lambda i: True)
    gate = CalibrationGate(store, min_samples=30)
    status = gate.status("politics")
    assert not status.calibrated
    assert "need 30" in status.reason


def test_gate_blocks_a_model_that_merely_matches_the_market(store):
    """Agreeing with the price is not an edge, however accurate it looks."""
    seed(store, 40, lambda i: 0.9, lambda i: 0.9, lambda i: True)
    gate = CalibrationGate(store, min_samples=30)
    status = gate.status("politics")
    assert not status.calibrated
    assert status.model_brier == pytest.approx(status.market_brier)


def test_gate_blocks_a_model_worse_than_the_market(store):
    seed(store, 40, lambda i: 0.5, lambda i: 0.9, lambda i: True)
    gate = CalibrationGate(store, min_samples=30)
    status = gate.status("politics")
    assert not status.calibrated
    assert status.edge < 0


def test_gate_allows_a_model_that_beats_the_market(store):
    # Market says 0.6, model says 0.9, and YES always happens.
    seed(store, 40, lambda i: 0.9, lambda i: 0.6, lambda i: True)
    gate = CalibrationGate(store, min_samples=30)
    status = gate.status("politics")
    assert status.calibrated
    assert status.edge == pytest.approx(0.16 - 0.01)
    assert gate.allows_trading("politics")


def test_gate_is_per_category(store):
    seed(store, 40, lambda i: 0.9, lambda i: 0.6, lambda i: True, category="politics")
    gate = CalibrationGate(store, min_samples=30)
    assert gate.allows_trading("politics")
    assert not gate.allows_trading("crypto")


# --- forecast strategy ----------------------------------------------------


def calibrated_gate(store):
    seed(store, 40, lambda i: 0.9, lambda i: 0.6, lambda i: True)
    return CalibrationGate(store, min_samples=30)


def verdict(p=0.75, confidence=0.8):
    return Verdict(p, confidence, ("factor",), "low", "because")


def books_at(yes_ask=0.60, no_ask=0.42, depth=10_000):
    return {
        "yes1": book("yes1", asks=[(yes_ask, depth)], bids=[(yes_ask - 0.01, depth)]),
        "no1": book("no1", asks=[(no_ask, depth)], bids=[(no_ask - 0.01, depth)]),
    }


def test_no_signal_while_the_category_is_uncalibrated(store):
    strat = LLMForecastStrategy(CalibrationGate(store, min_samples=30))
    sig = strat.build_signal(
        binary_market(), verdict(), books_at(), 1_000.0, "politics", None, {}
    )
    assert sig is None


def test_signal_produced_once_calibrated(store):
    strat = LLMForecastStrategy(calibrated_gate(store))
    sig = strat.build_signal(
        binary_market(), verdict(p=0.75), books_at(yes_ask=0.60), 1_000.0, "politics", None, {}
    )
    assert sig is not None
    assert sig.kind == "forecast"
    assert sig.legs[0].token_id == "yes1"
    assert sig.confidence == pytest.approx(0.8)
    assert not sig.atomic


def test_the_cheaper_side_is_chosen(store):
    """Model says 25% YES, so NO at 0.42 is the trade, priced off the NO book."""
    strat = LLMForecastStrategy(calibrated_gate(store))
    sig = strat.build_signal(
        binary_market(), verdict(p=0.25), books_at(yes_ask=0.60, no_ask=0.42),
        1_000.0, "politics", None, {},
    )
    assert sig is not None
    assert sig.legs[0].token_id == "no1"
    assert sig.meta["p_model"] == pytest.approx(0.75)
    assert sig.meta["ask"] == pytest.approx(0.42)


def test_edge_is_measured_against_the_ask_not_the_midpoint(store):
    """A wide spread can swallow an edge that looks real at the midpoint."""
    strat = LLMForecastStrategy(calibrated_gate(store), min_edge=0.04)
    wide = {
        "yes1": book("yes1", asks=[(0.60, 10_000)], bids=[(0.40, 10_000)]),  # mid 0.50
        "no1": book("no1", asks=[(0.60, 10_000)], bids=[(0.40, 10_000)]),
    }
    # p=0.58 beats the 0.50 midpoint by 8 points but loses to the 0.60 ask.
    assert strat.build_signal(
        binary_market(), verdict(p=0.58), wide, 1_000.0, "politics", None, {}
    ) is None


def test_edge_below_the_floor_is_rejected(store):
    strat = LLMForecastStrategy(calibrated_gate(store), min_edge=0.10)
    assert strat.build_signal(
        binary_market(), verdict(p=0.65), books_at(yes_ask=0.60), 1_000.0, "politics", None, {}
    ) is None


def test_low_confidence_is_rejected(store):
    strat = LLMForecastStrategy(calibrated_gate(store), min_confidence=0.6)
    assert strat.build_signal(
        binary_market(), verdict(p=0.90, confidence=0.3), books_at(), 1_000.0, "politics", None, {}
    ) is None


def test_fees_can_erase_a_thin_forecast_edge(store):
    strat = LLMForecastStrategy(calibrated_gate(store), min_edge=0.04)
    marginal = verdict(p=0.65)
    assert strat.build_signal(
        binary_market(), marginal, books_at(yes_ask=0.60), 1_000.0, "politics", None, {}
    ) is not None
    assert strat.build_signal(
        binary_market(), marginal, books_at(yes_ask=0.60), 1_000.0, "politics", None,
        {"yes1": 2_000},
    ) is None


def test_stake_follows_quarter_kelly(store):
    strat = LLMForecastStrategy(calibrated_gate(store), kelly_multiplier=0.25)
    sig = strat.build_signal(
        binary_market(), verdict(p=0.75), books_at(yes_ask=0.60), 1_000.0, "politics", None, {}
    )
    assert sig is not None
    # f* = (0.75-0.60)/(1-0.60) = 0.375; quarter of that on a 1000 bankroll.
    expected_stake = 0.25 * 0.375 * 1_000
    assert sig.legs[0].shares * 0.60 == pytest.approx(expected_stake, rel=0.02)
