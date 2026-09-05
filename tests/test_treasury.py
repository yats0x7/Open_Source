"""The die-switch.

These tests exist to pin down exactly when the agent kills itself. Both failure
directions are expensive: dying on noise wastes a working strategy, and never
dying defeats the entire premise.
"""

from __future__ import annotations

import time

import pytest

from polyagent.config import Settings
from polyagent.data.store import Store
from polyagent.risk.treasury import DAY, HealthTier, Treasury

WINDOW = 30 * DAY


@pytest.fixture
def settings(tmp_path):
    return Settings(
        data_dir=tmp_path,
        starting_bankroll_usd=500.0,
        infra_monthly_usd=4.5,
        grace_period_days=60,
        death_windows=2,
        soft_drawdown_pct=0.10,
        hard_drawdown_pct=0.25,
        llm_monthly_budget_usd=12.0,
    )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    s.set_state("starting_bankroll", 500.0)
    return s


def age(store, days: float, now: float) -> None:
    store.set_state("agent_started_at", now - days * DAY)


def seed_equity(store, now: float, points: list[tuple[float, float]]) -> None:
    """points = [(days_ago, equity)]"""
    for days_ago, equity in points:
        store.record_equity(equity, 0.0, 0.0, 0.0, ts=now - days_ago * DAY)


def seed_costs(store, now: float, per_window: float, windows: int) -> None:
    """Spread cost evenly across the last ``windows`` 30-day windows."""
    for w in range(windows):
        for d in range(30):
            store.record_cost(
                "infra", per_window / 30.0, ts=now - (w * 30 + d + 0.5) * DAY
            )


# --- cost accrual ---------------------------------------------------------


def test_infra_accrual_is_idempotent_within_a_day(store, settings):
    t = Treasury(store, settings)
    now = time.time()
    first = t.accrue_infra(now)
    second = t.accrue_infra(now + 3600)
    assert first > 0
    assert second == 0.0
    assert store.costs_since(0) == pytest.approx(first)


def test_infra_accrual_resumes_the_next_day(store, settings):
    t = Treasury(store, settings)
    now = time.time()
    t.accrue_infra(now)
    t.accrue_infra(now + DAY + 60)
    assert store.costs_since(0) == pytest.approx(2 * settings.infra_monthly_usd / 30.44)


def test_daily_burn_uses_actual_age_for_a_young_agent(store, settings):
    now = time.time()
    age(store, 2, now)
    t = Treasury(store, settings)
    store.record_cost("llm", 4.0, ts=now - DAY)
    # Two days old with 4 USD spent is 2 USD/day, not 4/30.
    assert t.daily_burn(now) == pytest.approx(2.0)


def test_llm_budget_tracks_remaining_spend(store, settings):
    t = Treasury(store, settings)
    now = time.time()
    t.record_llm_spend(5.0, "triage")
    assert t.llm_budget_remaining(now) == pytest.approx(7.0)
    t.record_llm_spend(20.0, "thesis")
    assert t.llm_budget_remaining(now) == 0.0


# --- the death condition --------------------------------------------------


def test_no_death_inside_the_grace_period(store, settings):
    now = time.time()
    age(store, 30, now)  # grace is 60
    seed_equity(store, now, [(60, 500.0), (30, 480.0), (0, 460.0)])
    seed_costs(store, now, per_window=5.0, windows=2)
    assessment = Treasury(store, settings).assess(460.0, now)
    assert assessment.tier is not HealthTier.DEAD


def test_death_after_grace_when_every_window_fails_to_cover_cost(store, settings):
    now = time.time()
    age(store, 90, now)
    # Flat trading P&L, real costs: net negative in both windows.
    seed_equity(store, now, [(61, 500.0), (30, 500.0), (0, 500.0)])
    seed_costs(store, now, per_window=5.0, windows=2)

    t = Treasury(store, settings)
    assessment = t.assess(500.0, now)
    assert assessment.tier is HealthTier.DEAD
    assert assessment.scale == 0.0
    assert not assessment.can_trade
    assert "consecutive" in assessment.reason


def test_one_profitable_window_keeps_it_alive(store, settings):
    now = time.time()
    age(store, 90, now)
    # Older window loses, most recent window earns more than it costs.
    seed_equity(store, now, [(61, 500.0), (30, 495.0), (0, 530.0)])
    seed_costs(store, now, per_window=5.0, windows=2)

    assessment = Treasury(store, settings).assess(530.0, now)
    assert assessment.tier is not HealthTier.DEAD
    assert assessment.windows[0].net > 0


def test_earning_exactly_the_cost_is_not_death(store, settings):
    """Break-even is survival. Only a strictly negative net counts against it."""
    now = time.time()
    age(store, 90, now)
    seed_equity(store, now, [(61, 500.0), (30, 505.0), (0, 510.0)])
    seed_costs(store, now, per_window=5.0, windows=2)
    assessment = Treasury(store, settings).assess(510.0, now)
    assert assessment.tier is not HealthTier.DEAD


def test_no_death_without_enough_equity_history(store, settings):
    """Missing history is not evidence of failure."""
    now = time.time()
    age(store, 90, now)
    seed_equity(store, now, [(5, 500.0), (0, 500.0)])  # nothing 30+ days back
    seed_costs(store, now, per_window=5.0, windows=2)
    assessment = Treasury(store, settings).assess(500.0, now)
    assert assessment.tier is not HealthTier.DEAD
    assert any(not w.complete for w in assessment.windows)


def test_death_survives_a_restart(store, settings, tmp_path):
    now = time.time()
    age(store, 90, now)
    seed_equity(store, now, [(61, 500.0), (30, 500.0), (0, 500.0)])
    seed_costs(store, now, per_window=5.0, windows=2)
    Treasury(store, settings).assess(500.0, now)
    store.close()

    reopened = Store(tmp_path / "t.db")
    revived = Treasury(reopened, settings)
    assert revived.is_dead
    assert revived.assess(500.0, now).tier is HealthTier.DEAD


def test_revive_clears_death_and_restarts_the_grace_period(store, settings):
    now = time.time()
    age(store, 90, now)
    seed_equity(store, now, [(61, 500.0), (30, 500.0), (0, 500.0)])
    seed_costs(store, now, per_window=5.0, windows=2)
    t = Treasury(store, settings)
    assert t.assess(500.0, now).tier is HealthTier.DEAD

    t.revive()
    assert not t.is_dead
    after = t.assess(500.0, now)
    assert after.tier is not HealthTier.DEAD
    assert after.age_days < 1


# --- drawdown tiers -------------------------------------------------------


def test_healthy_account_trades_at_full_size(store, settings):
    assessment = Treasury(store, settings).assess(500.0)
    assert assessment.tier is HealthTier.HEALTHY
    assert assessment.scale == 1.0


def test_soft_drawdown_halves_sizing(store, settings):
    assessment = Treasury(store, settings).assess(440.0)  # -12%
    assert assessment.tier is HealthTier.SOFT_DRAWDOWN
    assert assessment.scale == 0.5


def test_hard_drawdown_blocks_new_positions(store, settings):
    assessment = Treasury(store, settings).assess(370.0)  # -26%
    assert assessment.tier is HealthTier.HARD_DRAWDOWN
    assert assessment.scale == 0.0
    assert not assessment.can_trade


def test_manual_halt_and_resume(store, settings):
    t = Treasury(store, settings)
    t.halt("user asked")
    assert t.assess(500.0).tier is HealthTier.HALTED
    t.resume()
    assert t.assess(500.0).tier is HealthTier.HEALTHY


def test_runway_reflects_burn(store, settings):
    now = time.time()
    age(store, 30, now)
    store.record_cost("infra", 30.0, ts=now - DAY)
    t = Treasury(store, settings)
    assessment = t.assess(500.0, now)
    assert assessment.daily_burn == pytest.approx(1.0)
    assert assessment.runway_days == pytest.approx(500.0)


def test_post_mortem_names_the_windows(store, settings):
    now = time.time()
    age(store, 90, now)
    seed_equity(store, now, [(61, 500.0), (30, 500.0), (0, 500.0)])
    seed_costs(store, now, per_window=5.0, windows=2)
    t = Treasury(store, settings)
    text = t.post_mortem(t.assess(500.0, now))
    assert "Post-mortem" in text
    assert "30-day windows" in text
    assert "Lifetime cost by category" in text
