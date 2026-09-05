"""Treasury: the agent pays for itself or it stops.

The rule this implements is literal. The agent has a real, measurable cost of
existing -- a VM, tokens spent on reasoning, any paid data -- and it is expected
to out-earn that cost. If it does not, it turns itself off rather than quietly
burning money while producing charts about how it might do better next month.

The accounting keeps two quantities strictly separate:

* **Trading P&L** -- the change in mark-to-market equity over a window. This is
  the only thing the strategies influence.
* **Running cost** -- infrastructure amortised daily, plus measured LLM and data
  spend. Paid from a different pocket than the trading balance (a card, not the
  wallet), so it is never deducted from equity; it is subtracted at assessment
  time instead.

Net result over a window is ``trading P&L - running cost``. The death condition
is that net figure being negative across ``death_windows`` consecutive 30-day
windows, evaluated only after a grace period long enough for the number to mean
something.

The same rule runs in paper mode, where "trading P&L" is simulated but the cost
is real. That is the point: if a simulated edge cannot cover a real bill, live
capital would only have lost money faster.

Death is persisted. A dead agent that gets restarted is still dead -- resurrection
is a deliberate human act (``/revive`` from the control plane), not a side effect
of the process coming back up.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

import structlog

from polyagent.config import Settings
from polyagent.data.store import Store

log = structlog.get_logger(__name__)

DAY = 86_400.0
WINDOW_DAYS = 30.0
DAYS_PER_MONTH = 30.44

STATE_STARTED_AT = "agent_started_at"
STATE_DEAD = "treasury_dead"
STATE_DEATH_REASON = "treasury_death_reason"
STATE_LAST_INFRA_ACCRUAL = "last_infra_accrual_day"
STATE_HALTED = "manually_halted"


class HealthTier(StrEnum):
    HEALTHY = "healthy"
    SOFT_DRAWDOWN = "soft_drawdown"
    HARD_DRAWDOWN = "hard_drawdown"
    DEAD = "dead"
    HALTED = "halted"


#: Multiplier applied to every proposed position size at each tier.
TIER_SCALE: dict[HealthTier, float] = {
    HealthTier.HEALTHY: 1.0,
    HealthTier.SOFT_DRAWDOWN: 0.5,
    HealthTier.HARD_DRAWDOWN: 0.0,
    HealthTier.DEAD: 0.0,
    HealthTier.HALTED: 0.0,
}


@dataclass(frozen=True, slots=True)
class WindowResult:
    start: float
    end: float
    trading_pnl: float
    cost: float
    complete: bool
    """False when equity history does not cover the window."""

    @property
    def net(self) -> float:
        return self.trading_pnl - self.cost


@dataclass
class HealthAssessment:
    tier: HealthTier
    scale: float
    reason: str
    equity: float
    starting_equity: float
    daily_burn: float
    runway_days: float
    age_days: float
    windows: list[WindowResult] = field(default_factory=list)

    @property
    def drawdown_pct(self) -> float:
        if self.starting_equity <= 0:
            return 0.0
        return max(0.0, 1.0 - self.equity / self.starting_equity)

    @property
    def can_trade(self) -> bool:
        return self.scale > 0


class Treasury:
    def __init__(self, store: Store, settings: Settings) -> None:
        self._store = store
        self._s = settings
        if store.get_state(STATE_STARTED_AT) is None:
            store.set_state(STATE_STARTED_AT, time.time())

    # --- cost recording --------------------------------------------------

    def accrue_infra(self, now: float | None = None) -> float:
        """Book one day of infrastructure cost. Idempotent per UTC day.

        Amortising monthly hosting daily keeps the 30-day windows comparable to
        each other; charging it in a lump on the first of the month would make
        one window look artificially bad.
        """
        now = now if now is not None else time.time()
        today = datetime.fromtimestamp(now, UTC).date().isoformat()
        if self._store.get_state(STATE_LAST_INFRA_ACCRUAL) == today:
            return 0.0
        daily = self._s.infra_monthly_usd / DAYS_PER_MONTH
        if daily > 0:
            self._store.record_cost("infra", daily, detail=today)
        self._store.set_state(STATE_LAST_INFRA_ACCRUAL, today)
        return daily

    def record_llm_spend(self, usd: float, detail: str = "") -> None:
        if usd > 0:
            self._store.record_cost("llm", usd, detail or None)

    def record_data_spend(self, usd: float, detail: str = "") -> None:
        if usd > 0:
            self._store.record_cost("data", usd, detail or None)

    def llm_spend_this_month(self, now: float | None = None) -> float:
        now = now if now is not None else time.time()
        start = datetime.fromtimestamp(now, UTC).replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )
        return self._store.costs_by_category(start.timestamp()).get("llm", 0.0)

    def llm_budget_remaining(self, now: float | None = None) -> float:
        return max(0.0, self._s.llm_monthly_budget_usd - self.llm_spend_this_month(now))

    def daily_burn(self, now: float | None = None, lookback_days: float = 30.0) -> float:
        now = now if now is not None else time.time()
        spent = self._store.costs_since(now - lookback_days * DAY)
        age = self.age_days(now)
        # Before the agent is ``lookback_days`` old, divide by its actual age so
        # a two-day-old agent is not credited with a 30-day denominator.
        divisor = max(min(lookback_days, age), 1.0)
        return spent / divisor

    # --- lifecycle -------------------------------------------------------

    def age_days(self, now: float | None = None) -> float:
        now = now if now is not None else time.time()
        started = float(self._store.get_state(STATE_STARTED_AT, now))
        return max(0.0, (now - started) / DAY)

    @property
    def is_dead(self) -> bool:
        return bool(self._store.get_state(STATE_DEAD, False))

    @property
    def is_halted(self) -> bool:
        return bool(self._store.get_state(STATE_HALTED, False))

    def halt(self, reason: str = "manual") -> None:
        self._store.set_state(STATE_HALTED, True)
        log.warning("treasury.halted", reason=reason)

    def resume(self) -> None:
        self._store.set_state(STATE_HALTED, False)
        log.info("treasury.resumed")

    def revive(self) -> None:
        """Undo a death. Deliberately manual: the agent cannot revive itself."""
        self._store.set_state(STATE_DEAD, False)
        self._store.set_state(STATE_DEATH_REASON, "")
        self._store.set_state(STATE_STARTED_AT, time.time())
        log.warning("treasury.revived", msg="grace period restarted")

    def death_reason(self) -> str:
        return str(self._store.get_state(STATE_DEATH_REASON, "") or "")

    # --- assessment ------------------------------------------------------

    def windows(self, now: float | None = None) -> list[WindowResult]:
        """Most recent 30-day windows, newest first."""
        now = now if now is not None else time.time()
        out: list[WindowResult] = []
        for i in range(self._s.death_windows):
            end = now - WINDOW_DAYS * DAY * i
            start = end - WINDOW_DAYS * DAY
            eq_start = self._store.equity_at_or_before(start)
            eq_end = self._store.equity_at_or_before(end)
            cost = self._store.costs_since(start) - self._store.costs_since(end)
            complete = eq_start is not None and eq_end is not None
            out.append(
                WindowResult(
                    start=start,
                    end=end,
                    trading_pnl=(eq_end - eq_start) if complete else 0.0,
                    cost=cost,
                    complete=complete,
                )
            )
        return out

    def assess(self, equity: float, now: float | None = None) -> HealthAssessment:
        now = now if now is not None else time.time()
        starting = float(self._store.get_state("starting_bankroll", equity) or equity)
        burn = self.daily_burn(now)
        runway = equity / burn if burn > 0 else float("inf")
        age = self.age_days(now)

        def build(tier: HealthTier, reason: str, windows: list[WindowResult]) -> HealthAssessment:
            return HealthAssessment(
                tier=tier,
                scale=TIER_SCALE[tier],
                reason=reason,
                equity=equity,
                starting_equity=starting,
                daily_burn=burn,
                runway_days=runway,
                age_days=age,
                windows=windows,
            )

        if self.is_dead:
            return build(HealthTier.DEAD, self.death_reason() or "previously halted", [])
        if self.is_halted:
            return build(HealthTier.HALTED, "manually halted", [])

        windows = self.windows(now)

        # The death test: has it failed to pay for itself, repeatedly, for long
        # enough that the result is not noise?
        if age >= self._s.grace_period_days:
            complete = [w for w in windows if w.complete]
            if len(complete) == self._s.death_windows and all(w.net < 0 for w in complete):
                total_net = sum(w.net for w in complete)
                reason = (
                    f"failed to cover costs across {len(complete)} consecutive "
                    f"30-day windows (net {total_net:+.2f} USD)"
                )
                self._store.set_state(STATE_DEAD, True)
                self._store.set_state(STATE_DEATH_REASON, reason)
                log.error("treasury.death", reason=reason)
                return build(HealthTier.DEAD, reason, windows)

        drawdown = 1.0 - (equity / starting) if starting > 0 else 0.0
        if drawdown >= self._s.hard_drawdown_pct:
            return build(
                HealthTier.HARD_DRAWDOWN,
                f"drawdown {drawdown:.1%} at or beyond hard limit "
                f"{self._s.hard_drawdown_pct:.0%}; no new positions",
                windows,
            )
        if drawdown >= self._s.soft_drawdown_pct:
            return build(
                HealthTier.SOFT_DRAWDOWN,
                f"drawdown {drawdown:.1%} at or beyond soft limit "
                f"{self._s.soft_drawdown_pct:.0%}; sizing halved",
                windows,
            )
        return build(HealthTier.HEALTHY, "within limits", windows)

    # --- reporting -------------------------------------------------------

    def post_mortem(self, assessment: HealthAssessment) -> str:
        """Human-readable account of why the agent stopped."""
        lines = [
            "*Post-mortem*",
            f"Reason: {assessment.reason}",
            f"Age: {assessment.age_days:.0f} days",
            f"Equity: {assessment.equity:.2f} USD "
            f"(started {assessment.starting_equity:.2f}, "
            f"drawdown {assessment.drawdown_pct:.1%})",
            f"Daily burn: {assessment.daily_burn:.3f} USD",
            "",
            "30-day windows (newest first):",
        ]
        for i, w in enumerate(assessment.windows):
            if not w.complete:
                lines.append(f"  #{i + 1}: insufficient equity history")
                continue
            lines.append(
                f"  #{i + 1}: trading {w.trading_pnl:+.2f}, cost {w.cost:.2f}, "
                f"net {w.net:+.2f} USD"
            )
        costs = self._store.costs_by_category(0.0)
        if costs:
            lines.append("")
            lines.append("Lifetime cost by category:")
            for category, usd in sorted(costs.items(), key=lambda kv: -kv[1]):
                lines.append(f"  {category}: {usd:.2f} USD")
        brier = self._store.brier_by_category(min_samples=5)
        if brier:
            lines.append("")
            lines.append("Forecast calibration (Brier, lower is better):")
            for category, (score, n) in sorted(brier.items(), key=lambda kv: kv[1][0]):
                lines.append(f"  {category}: {score:.4f} (n={n})")
        return "\n".join(lines)
