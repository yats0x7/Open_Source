"""Cross-venue divergence: Polymarket vs Kalshi.

When two venues price the same question differently, one of them is wrong. The
tempting framing is arbitrage -- buy the cheap side, sell the dear side, collect
the spread. That framing does not apply here, for a reason worth being blunt
about: capturing it requires holding both legs, and this agent cannot trade on
Kalshi at all. What is actually available is a one-sided bet on Polymarket,
taken because a second market disagrees with it.

That is a forecast. So it is treated as one -- routed through
:class:`~polyagent.strategies.llm_forecast.LLMForecastStrategy` under its own
category, which means it inherits the calibration gate, quarter-Kelly sizing,
the edge floor measured against the ask, the fee check and every portfolio
limit. It earns the right to trade only once "cross_venue" has beaten the
market's own Brier score over a real sample, exactly like the LLM's opinions do.
Nothing here is treated as risk-free.

The other hazard is matching. Two questions with similar titles can settle on
materially different criteria -- different cut-off times, different sources,
different definitions of the same event. A false match does not produce a
slightly worse trade, it produces a confident bet on a question the reference
price was never about. Hence the deliberately strict matcher below, and hence
the fact that a near-miss is dropped rather than traded at lower size.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

import structlog

from polyagent.brain.thesis import Verdict
from polyagent.clients.kalshi import KalshiMarket
from polyagent.data.models import Market, OrderBook
from polyagent.strategies.base import Signal
from polyagent.strategies.llm_forecast import LLMForecastStrategy

log = structlog.get_logger(__name__)

CATEGORY = "cross_venue"

#: Title similarity required to call two listings the same question. High on
#: purpose: the cost of a false match is a naked directional position.
DEFAULT_MIN_SIMILARITY = 0.86

#: Minimum price gap worth acting on, before the edge floor is even applied.
DEFAULT_MIN_DIVERGENCE = 0.05

_NOISE = re.compile(r"\b(will|the|a|an|be|is|are|to|of|in|on|by|for|at|and|or)\b")
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def normalise(title: str) -> str:
    """Strip filler so two phrasings of one question compare on their content."""
    text = title.lower()
    text = _PUNCT.sub(" ", text)
    text = _NOISE.sub(" ", text)
    return " ".join(text.split())


def similarity(a: str, b: str) -> float:
    left, right = normalise(a), normalise(b)
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


@dataclass(frozen=True, slots=True)
class MatchedPair:
    market: Market
    reference: KalshiMarket
    similarity: float

    @property
    def reference_price(self) -> float | None:
        return self.reference.yes_mid


class CrossVenueStrategy:
    name = "cross_venue"

    def __init__(
        self,
        forecast: LLMForecastStrategy,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        min_divergence: float = DEFAULT_MIN_DIVERGENCE,
    ) -> None:
        self._forecast = forecast
        self.min_similarity = min_similarity
        self.min_divergence = min_divergence

    def match(
        self, markets: list[Market], references: list[KalshiMarket]
    ) -> list[MatchedPair]:
        """Pair each Polymarket market with at most one Kalshi listing.

        Best match only, and only above the threshold. A market with two
        plausible matches is ambiguous by definition, so the runner-up being
        close is a reason for suspicion rather than confidence.
        """
        usable = [r for r in references if r.is_liquid and r.status == "active"]
        pairs: list[MatchedPair] = []
        for market in markets:
            if not market.is_binary or market.closed:
                continue
            best: tuple[float, KalshiMarket] | None = None
            runner_up = 0.0
            for reference in usable:
                score = similarity(market.question, reference.title)
                if best is None or score > best[0]:
                    runner_up = best[0] if best else 0.0
                    best = (score, reference)
                elif score > runner_up:
                    runner_up = score
            if best is None or best[0] < self.min_similarity:
                continue
            # Two references this close to each other means we cannot tell which
            # question the price belongs to.
            if runner_up >= best[0] - 0.02:
                log.debug("cross_venue.ambiguous_match", question=market.question[:80])
                continue
            pairs.append(MatchedPair(market=market, reference=best[1], similarity=best[0]))
        log.info("cross_venue.matched", pairs=len(pairs), candidates=len(usable))
        return pairs

    def build_signal(
        self,
        pair: MatchedPair,
        books: dict[str, OrderBook],
        bankroll: float,
        fee_bps: dict[str, int],
    ) -> Signal | None:
        reference_price = pair.reference_price
        if reference_price is None:
            return None

        market_book = books.get(pair.market.tokens[0].token_id)
        local_price = market_book.midpoint if market_book else None
        if local_price is None:
            return None
        if abs(reference_price - local_price) < self.min_divergence:
            return None

        # Confidence scales with how well the questions matched and how liquid
        # the reference is. A thin Kalshi book is a weak second opinion.
        liquidity_factor = min(1.0, pair.reference.volume / 1_000.0)
        confidence = min(0.9, pair.similarity * (0.5 + 0.5 * liquidity_factor))

        verdict = Verdict(
            probability=reference_price,
            confidence=confidence,
            key_factors=(
                f"Kalshi {pair.reference.ticker} prices this at {reference_price:.3f}",
                f"Polymarket midpoint {local_price:.3f}",
                f"title match {pair.similarity:.2f}",
            ),
            resolution_risk=(
                "Cross-venue: the two listings may settle on different criteria, "
                "which would make the reference price inapplicable."
            ),
            rationale=(
                f"Kalshi prices this at {reference_price:.3f} against Polymarket's "
                f"{local_price:.3f}, a {abs(reference_price - local_price):+.3f} gap. "
                f"Not an arbitrage -- the Kalshi leg is not tradeable here -- so this "
                f"is a one-sided bet on the reference being the better price."
            ),
        )

        # Reuse the forecast path wholesale: calibration gate, Kelly, edge floor
        # against the ask, fee check. Nothing about this deserves its own sizing.
        return self._forecast.build_signal(
            market=pair.market,
            verdict=verdict,
            books=books,
            bankroll=bankroll,
            category=CATEGORY,
            cluster=f"xv:{pair.reference.ticker}",
            fee_bps=fee_bps,
        )
