"""Sentiment source interface.

Sentiment is a *feature*, never a trigger. Nothing here produces a signal on
its own; readings are attached to the forecaster's context and the calibration
gate decides whether the resulting forecasts have earned the right to trade.

Deliberately narrow so the expensive sources stay swappable: the whole reason X
is not the default is that its pricing changed underneath the design, and an
interface this small means the next repricing costs one adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SentimentReading:
    query: str
    score: float
    """Aggregate sentiment in [-1, 1]. Positive favours the bullish/YES reading."""
    article_count: int
    """How much evidence sits behind the score. A score from two articles is noise."""
    source: str
    as_of: float
    top_headlines: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_meaningful(self) -> bool:
        """Below this, the aggregate is one journalist's mood, not a signal."""
        return self.article_count >= 5

    def summary(self) -> str:
        label = "positive" if self.score > 0.15 else "negative" if self.score < -0.15 else "neutral"
        return (
            f"{self.source}: {label} ({self.score:+.3f}) across "
            f"{self.article_count} articles"
        )


class SentimentSource(Protocol):
    name: str

    async def read(self, query: str) -> SentimentReading | None:
        """Return a reading for ``query``, or None when unavailable."""
        ...
