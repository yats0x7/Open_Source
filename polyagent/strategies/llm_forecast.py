"""Forecast-driven trades.

Ranked last among the strategies for a reason. Structural arbitrage is provable;
this is a belief, and beliefs about prediction markets are usually worth less
than the price already on the screen. So it carries three gates the arb path
does not:

1. The category must have beaten the market's own Brier score over a real
   sample (:mod:`polyagent.brain.calibration`). Until then forecasts are
   recorded and scored, never traded.
2. The edge must exceed a floor, measured against the price actually payable
   (the ask), not the midpoint. A four-point edge against the midpoint can be
   nothing at all once the spread is crossed.
3. Size comes from fractional Kelly and is then cut by every portfolio limit.

The side is chosen by comparing the model's probability for each token against
that token's own ask. Buying NO at 0.40 when the model says 35% is the same
trade as thinking YES is expensive, but it is priced from the NO book, which is
where the fill actually happens.
"""

from __future__ import annotations

import structlog

from polyagent.brain.calibration import CalibrationGate
from polyagent.brain.thesis import Verdict
from polyagent.data.models import Market, OrderBook, Outcome, Side
from polyagent.risk.sizing import propose_stake
from polyagent.strategies.base import Leg, Signal
from polyagent.strategies.fees import taker_fee_usd

log = structlog.get_logger(__name__)


class LLMForecastStrategy:
    name = "llm_forecast"

    def __init__(
        self,
        gate: CalibrationGate,
        kelly_multiplier: float = 0.25,
        min_edge: float = 0.04,
        min_confidence: float = 0.5,
    ) -> None:
        self._gate = gate
        self.kelly_multiplier = kelly_multiplier
        self.min_edge = min_edge
        self.min_confidence = min_confidence

    def build_signal(
        self,
        market: Market,
        verdict: Verdict,
        books: dict[str, OrderBook],
        bankroll: float,
        category: str | None,
        cluster: str | None,
        fee_bps: dict[str, int],
    ) -> Signal | None:
        if verdict.confidence < self.min_confidence:
            return None
        if not self._gate.allows_trading(category):
            return None
        if not market.is_binary:
            return None

        yes = market.token_for(Outcome.YES)
        no = market.token_for(Outcome.NO)
        if yes is None or no is None:
            return None

        # Evaluate both sides against their own ask and take the better one.
        candidates = []
        for token, p_token in ((yes, verdict.probability), (no, 1.0 - verdict.probability)):
            book = books.get(token.token_id)
            if book is None or book.best_ask is None:
                continue
            ask = book.best_ask
            edge = p_token - ask
            if edge >= self.min_edge:
                candidates.append((edge, token, p_token, ask, book))

        if not candidates:
            return None
        edge, token, p_token, ask, book = max(candidates, key=lambda c: c[0])

        proposal = propose_stake(
            p_model=p_token,
            price=ask,
            bankroll=bankroll,
            kelly_multiplier=self.kelly_multiplier,
            min_edge=self.min_edge,
        )
        if proposal.stake_usd <= 0:
            return None

        fill = book.shares_for_budget(proposal.stake_usd)
        if fill.shares <= 0:
            return None

        bps = fee_bps.get(token.token_id, 0)
        expected_value = fill.shares * (p_token - fill.avg_price) - taker_fee_usd(
            bps, fill.avg_price, fill.shares
        )
        if expected_value <= 0:
            return None

        leg = Leg(
            token_id=token.token_id,
            side=Side.BUY,
            shares=fill.shares,
            limit_price=min(fill.worst_price + 0.002, 0.999),
            fee_bps=bps,
            condition_id=market.condition_id,
        )
        log.info(
            "forecast.signal",
            condition_id=market.condition_id,
            outcome=token.outcome,
            p_model=round(p_token, 4),
            ask=round(ask, 4),
            edge=round(edge, 4),
        )
        return Signal(
            strategy=self.name,
            kind="forecast",
            legs=(leg,),
            edge_usd=expected_value,
            edge_per_dollar=expected_value / fill.notional if fill.notional else 0.0,
            confidence=verdict.confidence,
            cluster=cluster or f"fc:{market.condition_id}",
            condition_ids=(market.condition_id,),
            rationale=(
                f"Model {p_token:.3f} on {token.outcome} vs ask {ask:.3f} "
                f"(edge {edge:+.3f}). {verdict.rationale[:400]}"
            ),
            atomic=False,
            meta={
                "category": category,
                "p_model": p_token,
                "ask": ask,
                "key_factors": list(verdict.key_factors),
                "resolution_risk": verdict.resolution_risk,
            },
        )
