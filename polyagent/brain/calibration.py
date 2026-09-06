"""Calibration gate.

A forecast is only allowed to size a position once the model has *earned* the
right, and the bar is not "is it accurate". Accuracy is trivially achievable on
a prediction market: agree with the price and you will look excellent, because
the price is already good. The bar is whether the model beats the price it
would be trading against, measured by Brier score over the same resolved
questions, within the same category.

Until a category clears that bar, forecasts there are recorded and scored but
never traded. That is the whole point of the paper period: the agent spends
sixty days finding out whether it actually knows anything before it is allowed
to act on the belief that it does.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from polyagent.data.store import Store

log = structlog.get_logger(__name__)

#: Resolved forecasts needed in a category before its score means anything.
DEFAULT_MIN_SAMPLES = 30

#: The model must beat the market's Brier by at least this margin, so a
#: rounding-error win does not unlock real capital.
DEFAULT_MIN_MARGIN = 0.01


@dataclass(frozen=True, slots=True)
class CalibrationStatus:
    category: str
    model_brier: float
    market_brier: float
    samples: int
    calibrated: bool
    reason: str

    @property
    def edge(self) -> float:
        """How much better than the market, in Brier points. Positive is good."""
        return self.market_brier - self.model_brier


class CalibrationGate:
    def __init__(
        self,
        store: Store,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        min_margin: float = DEFAULT_MIN_MARGIN,
    ) -> None:
        self._store = store
        self.min_samples = min_samples
        self.min_margin = min_margin

    def status(self, category: str | None) -> CalibrationStatus:
        key = category or "uncategorised"
        scores = self._store.calibration_by_category(min_samples=1)
        entry = scores.get(key)
        if entry is None:
            return CalibrationStatus(key, 0.0, 0.0, 0, False, "no resolved forecasts yet")
        model_brier, market_brier, n = entry
        if n < self.min_samples:
            return CalibrationStatus(
                key, model_brier, market_brier, n, False,
                f"only {n} resolved forecasts, need {self.min_samples}",
            )
        margin = market_brier - model_brier
        if margin < self.min_margin:
            return CalibrationStatus(
                key, model_brier, market_brier, n, False,
                f"beats the market by {margin:+.4f} Brier, needs {self.min_margin:+.4f}",
            )
        return CalibrationStatus(
            key, model_brier, market_brier, n, True,
            f"beats the market by {margin:+.4f} Brier over {n} forecasts",
        )

    def allows_trading(self, category: str | None) -> bool:
        status = self.status(category)
        if not status.calibrated:
            log.debug("calibration.blocked", category=status.category, reason=status.reason)
        return status.calibrated

    def summary(self) -> str:
        scores = self._store.calibration_by_category(min_samples=1)
        if not scores:
            return (
                "_No resolved forecasts yet._\n"
                f"Each category needs {self.min_samples} graded forecasts before "
                f"it can trade."
            )
        lines = ["*Calibration* (model vs market Brier, lower is better)"]
        for category, (model_brier, market_brier, n) in sorted(scores.items()):
            status = self.status(category)
            mark = "✅" if status.calibrated else "⏳"
            # Show distance from the gate, not just the score: the useful
            # question while bootstrapping is "how much longer", and the answer
            # is either more samples or a better score, so name which.
            if n < self.min_samples:
                progress = f"{n}/{self.min_samples} graded"
            else:
                margin = market_brier - model_brier
                progress = (
                    f"n={n}, beats market by {margin:+.4f} "
                    f"(needs {self.min_margin:+.4f})"
                )
            lines.append(
                f"{mark} `{category}`: {model_brier:.4f} vs {market_brier:.4f} — {progress}"
            )
        return "\n".join(lines)
