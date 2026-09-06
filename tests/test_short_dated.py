"""Short-dated targeting: the calibration accelerator.

The gate needs graded forecasts, and a forecast is only graded once its market
settles. Spending the analysis budget on markets that settle in hours rather
than months is what turns a two-month wait into a few days — without lowering
the statistical bar. These tests pin down that the selection actually does
that, and that it never guesses a date it does not have.
"""

from __future__ import annotations

import time

import pytest

from polyagent.data.models import Market, Token

NOW = 1_800_000_000.0
HOUR = 3600.0


def market(end_date, condition_id="0xc", liquidity=1_000.0):
    return Market(
        condition_id=condition_id,
        question="q",
        tokens=(Token("yes", "Yes"), Token("no", "No")),
        end_date=end_date,
        liquidity_usd=liquidity,
    )


def iso(offset_hours: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + offset_hours * HOUR))


# --- date parsing ---------------------------------------------------------


def test_parses_the_iso_z_form_gamma_usually_sends():
    assert market("2026-09-08T12:00:00Z").resolves_at is not None


def test_parses_an_explicit_offset():
    assert market("2026-09-08T12:00:00+00:00").resolves_at is not None


def test_parses_a_bare_date():
    assert market("2026-09-08").resolves_at is not None


def test_a_naive_datetime_is_read_as_utc():
    with_tz = market("2026-09-08T12:00:00Z").resolves_at
    naive = market("2026-09-08T12:00:00").resolves_at
    assert with_tz == pytest.approx(naive)


def test_parses_the_compact_iso_basic_form():
    """`20260908` is valid ISO 8601, and fromisoformat accepts it."""
    assert market("20260908").resolves_at is not None


def test_unparseable_and_missing_dates_yield_nothing():
    for value in ("", None, "next tuesday", "soon", "2026-13-45"):
        assert market(value).resolves_at is None, value


# --- short-dated selection ------------------------------------------------


def test_hours_to_resolution_is_measured_from_now():
    assert market(iso(10)).hours_to_resolution(NOW) == pytest.approx(10, abs=0.02)


def test_a_market_inside_the_window_is_short_dated():
    assert market(iso(10)).is_short_dated(72, NOW)


def test_a_market_beyond_the_window_is_not():
    assert not market(iso(200)).is_short_dated(72, NOW)


def test_an_unknown_date_is_treated_as_long_dated():
    """Guessing a near date would put a market in the fast path on no evidence."""
    assert not market(None).is_short_dated(72, NOW)
    assert not market("garbage").is_short_dated(72, NOW)


def test_an_already_passed_date_is_excluded():
    assert not market(iso(-5)).is_short_dated(72, NOW)


def test_the_boundary_is_inclusive():
    assert market(iso(72)).is_short_dated(72, NOW)
    assert not market(iso(72.1)).is_short_dated(72, NOW)


# --- ordering -------------------------------------------------------------


def test_soonest_first_with_liquidity_breaking_ties():
    """A thin market settling tonight grades faster than a deep one next year."""
    candidates = [
        market(iso(200), "far", liquidity=100_000.0),
        market(iso(2), "soon", liquidity=100.0),
        market(iso(2), "soon_deep", liquidity=50_000.0),
        market(None, "undated", liquidity=90_000.0),
    ]
    candidates.sort(
        key=lambda m: (m.hours_to_resolution(NOW) or float("inf"), -m.liquidity_usd)
    )
    assert [m.condition_id for m in candidates] == ["soon_deep", "soon", "far", "undated"]


def test_filtering_keeps_only_the_gradeable_soon():
    candidates = [market(iso(1), "a"), market(iso(500), "b"), market(None, "c")]
    kept = [m for m in candidates if m.is_short_dated(72, NOW)]
    assert [m.condition_id for m in kept] == ["a"]
