"""Portfolio limits.

Every signal passes through here before it can reach an executor, and this is
the only place allowed to decide how large a trade actually gets. Strategies
propose; limits dispose.

Signals are scaled *uniformly* across their legs. That matters for basket
arbitrage: the guarantee "one of these resolves to $1" only holds if you own
the same number of shares of every leg, so a limit that trimmed one leg would
silently convert a hedged position into a directional one. Uniform scaling
preserves the invariant -- and when a signal cannot be scaled down far enough
to fit, it is rejected outright rather than reshaped.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import structlog

from polyagent.data.models import OrderBook
from polyagent.execution.portfolio import Portfolio
from polyagent.strategies.base import Signal

log = structlog.get_logger(__name__)

# Below this, a trade is not worth its own row in the ledger.
MIN_TRADE_USD = 1.0


@dataclass(frozen=True, slots=True)
class LimitDecision:
    signal: Signal | None
    approved: bool
    reason: str
    scale: float = 0.0

    @classmethod
    def reject(cls, reason: str) -> LimitDecision:
        return cls(signal=None, approved=False, reason=reason)


@dataclass(frozen=True, slots=True)
class LimitConfig:
    max_position_pct: float = 0.02
    max_cluster_pct: float = 0.06
    max_deployed_pct: float = 0.20
    max_book_depth_pct: float = 0.10
    min_trade_usd: float = MIN_TRADE_USD


class LimitEngine:
    def __init__(self, portfolio: Portfolio, config: LimitConfig) -> None:
        self._pf = portfolio
        self._cfg = config

    def evaluate(
        self,
        signal: Signal,
        books: dict[str, OrderBook],
        health_scale: float = 1.0,
    ) -> LimitDecision:
        """Return the largest version of ``signal`` that satisfies every limit.

        ``health_scale`` comes from the treasury and shrinks (or zeroes) sizing
        as the account draws down.
        """
        if health_scale <= 0:
            return LimitDecision.reject("trading halted by treasury")

        bankroll = self._pf.starting_bankroll
        if bankroll <= 0:
            return LimitDecision.reject("no bankroll")

        required = signal.capital_required
        if required <= 0:
            return LimitDecision.reject("signal requires no capital")

        # Each hard limit yields the fraction of the proposed size it permits;
        # the binding one is simply the smallest.
        scales: dict[str, float] = {
            "position": (self._cfg.max_position_pct * bankroll) / required,
            "cash": self._pf.cash / required if required > 0 else 0.0,
        }

        cluster_room = self._cfg.max_cluster_pct * bankroll - self._pf.cluster_exposure(
            signal.cluster
        )
        scales["cluster"] = max(cluster_room, 0.0) / required

        deployed_room = self._cfg.max_deployed_pct * bankroll - self._pf.deployed_usd()
        scales["deployed"] = max(deployed_room, 0.0) / required

        # Liquidity: never take more than a slice of what is resting inside the
        # limit price. This is usually the constraint that actually bites.
        for leg in signal.legs:
            book = books.get(leg.token_id)
            if book is None:
                return LimitDecision.reject(f"no book for {leg.token_id}")
            usable = book.depth_at_or_better(leg.limit_price, leg.side) * self._cfg.max_book_depth_pct
            if leg.shares <= 0:
                return LimitDecision.reject(f"leg {leg.token_id} has no size")
            scales[f"depth:{leg.token_id}"] = usable / leg.shares

        binding = min(scales, key=lambda k: scales[k])
        # Health is a risk-appetite haircut applied on top of the hard limits,
        # not another limit competing with them: a 50% haircut must halve
        # whatever the caps allow, even when a cap is already tighter than 50%.
        scale = min(1.0, scales[binding]) * health_scale

        if scale <= 0:
            return LimitDecision.reject(f"blocked by {binding} limit")
        if health_scale < 1.0:
            binding = f"{binding} x health {health_scale:.2f}"

        scaled = _scale_signal(signal, scale)
        if scaled.capital_required < self._cfg.min_trade_usd:
            return LimitDecision.reject(
                f"scaled to {scaled.capital_required:.2f} USD, below "
                f"{self._cfg.min_trade_usd:.2f} floor (binding: {binding})"
            )

        log.debug(
            "limits.approved",
            strategy=signal.strategy,
            scale=round(scale, 4),
            binding=binding,
            capital=round(scaled.capital_required, 2),
        )
        return LimitDecision(signal=scaled, approved=True, reason=f"binding: {binding}", scale=scale)


def _scale_signal(signal: Signal, scale: float) -> Signal:
    """Shrink every leg by the same factor, preserving the basket invariant."""
    if scale >= 1.0:
        return signal
    legs = tuple(replace(leg, shares=leg.shares * scale) for leg in signal.legs)
    return replace(
        signal,
        legs=legs,
        edge_usd=signal.edge_usd * scale,
        # edge_per_dollar is a ratio and is unchanged by uniform scaling.
    )
