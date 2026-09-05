"""Structural arbitrage.

This is the engine that is supposed to pay the bills, and it is the only
strategy here where "mispriced" is provable rather than believed. Both forms
reduce to the same statement:

    If a set of tokens partitions the outcome space -- exactly one of them will
    resolve to $1 and the rest to $0 -- then buying n shares of every token in
    the set returns exactly n dollars at resolution. Whenever the total cost of
    assembling that basket is below n dollars net of fees, the difference is
    locked in regardless of what actually happens in the world.

Two partitions exist on Polymarket:

* **Complete set** -- the YES and NO tokens of a single binary market. These are
  redeemable together for $1 through the CTF contract, so the relationship holds
  by construction.
* **Negative-risk basket** -- the YES tokens across a group of mutually
  exclusive markets sharing an event (one winner among k candidates). Polymarket
  marks these with a per-token ``neg_risk`` flag and settles them through a
  dedicated adapter contract.

The dangerous case is the second one. If the basket is *not* actually
exhaustive -- a missing candidate, a "none of the above" outcome that is not
listed, a market that has been added to the event since discovery -- then buying
every listed YES is not an arbitrage, it is a large naked directional bet
wearing an arbitrage's clothing. Every guard in :meth:`_validate_basket` exists
because of that failure mode, and none of them should be relaxed for yield.
"""

from __future__ import annotations

import structlog

from polyagent.data.models import Market, OrderBook, Outcome, Side
from polyagent.strategies.base import Leg, Signal
from polyagent.strategies.fees import taker_fee_usd

log = structlog.get_logger(__name__)

# A basket that returns $1 costs at most $1; anything cheaper is the edge. These
# floors keep dust out of the ledger -- a $0.03 edge is not worth the gas, the
# fill risk, or the line in the report.
DEFAULT_MIN_PROFIT_USD = 0.50
DEFAULT_MIN_EDGE_PER_DOLLAR = 0.005  # 0.5% on capital deployed
PAYOUT_PER_SHARE = 1.0

#: Ticks of headroom added to every leg's limit price.
#:
#: A limit set exactly at the expected fill is a limit that never fills: the
#: book moves between the scan and the order, and by one tick is enough. So we
#: quote a slightly worse price -- and then insist the basket is *still*
#: profitable at that worse price. The edge a signal reports is therefore the
#: guaranteed floor, not the optimistic case, which is what makes it safe for
#: the treasury to treat a filled arb as booked profit.
DEFAULT_SLIPPAGE_TICKS = 2
DEFAULT_TICK_SIZE = 0.001


class BasketPlan:
    """Sizing result for one partition."""

    __slots__ = ("shares", "profit_usd", "cost_usd", "fills")

    def __init__(self, shares: float, profit_usd: float, cost_usd: float, fills: dict) -> None:
        self.shares = shares
        self.profit_usd = profit_usd
        self.cost_usd = cost_usd
        self.fills = fills

    @property
    def edge_per_dollar(self) -> float:
        return self.profit_usd / self.cost_usd if self.cost_usd > 0 else 0.0


def _breakpoints(books: list[OrderBook]) -> list[float]:
    """Candidate basket sizes at which the marginal cost changes.

    Total cost as a function of size is piecewise linear and convex (each book
    is consumed best-price-first), while the payout is linear. So profit is
    concave and its maximum sits exactly on one of these breakpoints -- no
    search needed, just evaluate them all. The count is small: a few dozen
    levels per book.
    """
    ceiling = min((sum(lvl.size for lvl in b.asks) for b in books), default=0.0)
    if ceiling <= 0:
        return []
    points: set[float] = {ceiling}
    for book in books:
        cumulative = 0.0
        for level in book.asks:
            cumulative += level.size
            if cumulative >= ceiling:
                break
            points.add(cumulative)
    return sorted(p for p in points if p > 0)


def plan_basket(
    books: list[OrderBook],
    fee_bps: list[int],
    max_shares: float | None = None,
) -> BasketPlan | None:
    """Find the profit-maximising number of shares to buy across the partition."""
    if not books or len(books) != len(fee_bps):
        return None
    if any(not book.asks for book in books):
        # A leg with no offers means the basket cannot be assembled at all.
        return None

    best: BasketPlan | None = None
    for size in _breakpoints(books):
        if max_shares is not None and size > max_shares:
            size = max_shares
        cost = 0.0
        fills = {}
        feasible = True
        for book, bps in zip(books, fee_bps, strict=True):
            fill = book.cost_to_buy(size)
            if not fill.complete:
                feasible = False
                break
            cost += fill.notional + taker_fee_usd(bps, fill.avg_price, fill.shares)
            fills[book.token_id] = fill
        if not feasible:
            continue
        profit = size * PAYOUT_PER_SHARE - cost
        if best is None or profit > best.profit_usd:
            best = BasketPlan(shares=size, profit_usd=profit, cost_usd=cost, fills=fills)
        if max_shares is not None and size >= max_shares:
            break

    if best is None or best.profit_usd <= 0:
        return None
    return best


class StructuralArbStrategy:
    """Scans for complete-set and negative-risk basket mispricings."""

    name = "structural_arb"

    def __init__(
        self,
        min_profit_usd: float = DEFAULT_MIN_PROFIT_USD,
        min_edge_per_dollar: float = DEFAULT_MIN_EDGE_PER_DOLLAR,
        require_neg_risk_flag: bool = True,
        slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
        tick_size: float = DEFAULT_TICK_SIZE,
    ) -> None:
        self.min_profit_usd = min_profit_usd
        self.min_edge_per_dollar = min_edge_per_dollar
        self.require_neg_risk_flag = require_neg_risk_flag
        self.slippage_buffer = slippage_ticks * tick_size

    def _worst_case(
        self, plan: BasketPlan, token_ids: list[str], fee_bps: list[int]
    ) -> tuple[list[float], float, float] | None:
        """Price the basket at the limits we will actually quote.

        Returns ``(limit_prices, worst_case_cost, worst_case_profit)``, or
        ``None`` if paying the buffered price would cost more than the dollar
        the basket returns -- in which case there was never enough edge to
        survive contact with a moving book.
        """
        limits: list[float] = []
        cost = 0.0
        for token_id, bps in zip(token_ids, fee_bps, strict=True):
            fill = plan.fills[token_id]
            limit = min(fill.worst_price + self.slippage_buffer, 1.0)
            limits.append(limit)
            cost += limit * plan.shares + taker_fee_usd(bps, limit, plan.shares)
        profit = plan.shares * PAYOUT_PER_SHARE - cost
        if profit <= 0:
            return None
        return limits, cost, profit

    # --- complete set ----------------------------------------------------

    def scan_complete_set(
        self, market: Market, books: dict[str, OrderBook], fee_bps: dict[str, int]
    ) -> Signal | None:
        """YES + NO of one binary market, which redeem together for exactly $1."""
        if not market.is_binary or market.closed or not market.active:
            return None
        yes = market.token_for(Outcome.YES)
        no = market.token_for(Outcome.NO)
        if yes is None or no is None or yes.token_id == no.token_id:
            return None
        leg_books = [books.get(yes.token_id), books.get(no.token_id)]
        if any(b is None for b in leg_books):
            return None

        token_ids = [yes.token_id, no.token_id]
        bps = [fee_bps.get(yes.token_id, 0), fee_bps.get(no.token_id, 0)]
        plan = plan_basket(leg_books, bps)  # type: ignore[arg-type]
        if plan is None:
            return None
        priced = self._worst_case(plan, token_ids, bps)
        if priced is None:
            return None
        limits, cost, profit = priced
        if not self._clears_floor(profit, cost):
            return None

        legs = tuple(
            Leg(
                token_id=token_id,
                side=Side.BUY,
                shares=plan.shares,
                limit_price=limit,
                fee_bps=bps_i,
                condition_id=market.condition_id,
            )
            for token_id, limit, bps_i in zip(token_ids, limits, bps, strict=True)
        )
        expected_price = sum(plan.fills[t].avg_price for t in token_ids)
        return Signal(
            strategy=self.name,
            kind="complete_set",
            legs=legs,
            edge_usd=profit,
            edge_per_dollar=profit / cost if cost > 0 else 0.0,
            confidence=1.0,
            cluster=f"cs:{market.condition_id}",
            condition_ids=(market.condition_id,),
            rationale=(
                f"YES+NO assemble for {expected_price:.4f} on {plan.shares:.1f} shares "
                f"and redeem for 1.0000. Quoting {sum(limits):.4f} to allow for "
                f"movement, which still locks {profit:.2f} USD."
            ),
            meta={
                "question": market.question,
                "expected_basket_price": expected_price,
                "quoted_basket_price": sum(limits),
                "expected_edge_usd": plan.profit_usd,
            },
        )

    # --- negative-risk basket -------------------------------------------

    def scan_neg_risk_basket(
        self,
        event_id: str,
        markets: list[Market],
        books: dict[str, OrderBook],
        fee_bps: dict[str, int],
    ) -> Signal | None:
        """YES across every outcome of a mutually exclusive event."""
        problem = self._validate_basket(event_id, markets)
        if problem is not None:
            log.debug("arb.basket_rejected", event_id=event_id, reason=problem)
            return None

        yes_tokens = []
        for market in markets:
            token = market.token_for(Outcome.YES)
            if token is None:
                return None
            yes_tokens.append((market, token))

        leg_books = []
        for _, token in yes_tokens:
            book = books.get(token.token_id)
            if book is None:
                return None
            leg_books.append(book)

        token_ids = [token.token_id for _, token in yes_tokens]
        bps = [fee_bps.get(token_id, 0) for token_id in token_ids]
        plan = plan_basket(leg_books, bps)
        if plan is None:
            return None
        priced = self._worst_case(plan, token_ids, bps)
        if priced is None:
            return None
        limits, cost, profit = priced
        if not self._clears_floor(profit, cost):
            return None

        legs = tuple(
            Leg(
                token_id=token.token_id,
                side=Side.BUY,
                shares=plan.shares,
                limit_price=limit,
                fee_bps=bps_i,
                condition_id=market.condition_id,
            )
            for (market, token), limit, bps_i in zip(yes_tokens, limits, bps, strict=True)
        )
        expected_price = sum(plan.fills[t].avg_price for t in token_ids)
        return Signal(
            strategy=self.name,
            kind="neg_risk_basket",
            legs=legs,
            edge_usd=profit,
            edge_per_dollar=profit / cost if cost > 0 else 0.0,
            confidence=1.0,
            cluster=f"nr:{event_id}",
            condition_ids=tuple(m.condition_id for m, _ in yes_tokens),
            rationale=(
                f"{len(legs)} mutually exclusive YES legs assemble for "
                f"{expected_price:.4f} on {plan.shares:.1f} shares; exactly one "
                f"resolves to 1.0000. Quoting {sum(limits):.4f}, which still "
                f"locks {profit:.2f} USD."
            ),
            meta={
                "event_id": event_id,
                "legs": len(legs),
                "expected_basket_price": expected_price,
                "quoted_basket_price": sum(limits),
                "expected_edge_usd": plan.profit_usd,
            },
        )

    # --- guards ----------------------------------------------------------

    def _validate_basket(self, event_id: str, markets: list[Market]) -> str | None:
        """Reject any basket we cannot prove is a genuine partition.

        Returns a reason string when the basket must be skipped, ``None`` when
        it is safe. Every condition here has cost real money for someone.
        """
        if len(markets) < 2:
            return "fewer than two outcomes"
        if self.require_neg_risk_flag and not all(m.neg_risk for m in markets):
            # Without the venue's own mutual-exclusivity guarantee we have no
            # basis for claiming the outcomes partition anything.
            return "not all legs carry the neg_risk flag"
        if not all(m.event_id == event_id for m in markets):
            return "legs span more than one event"
        if any(m.closed or not m.active for m in markets):
            # A settled leg no longer pays $1 on the same schedule as the rest.
            return "basket contains a closed or inactive leg"
        if not all(m.is_binary for m in markets):
            return "non-binary leg in basket"
        if len({m.condition_id for m in markets}) != len(markets):
            return "duplicate market in basket"
        token_ids = [t.token_id for m in markets for t in m.tokens]
        if len(set(token_ids)) != len(token_ids):
            return "duplicate token across legs"
        return None

    def _clears_floor(self, profit_usd: float, cost_usd: float) -> bool:
        edge_per_dollar = profit_usd / cost_usd if cost_usd > 0 else 0.0
        return profit_usd >= self.min_profit_usd and edge_per_dollar >= self.min_edge_per_dollar

    # --- driver ----------------------------------------------------------

    def scan(
        self,
        markets: list[Market],
        books: dict[str, OrderBook],
        fee_bps: dict[str, int],
    ) -> list[Signal]:
        signals: list[Signal] = []
        for market in markets:
            signal = self.scan_complete_set(market, books, fee_bps)
            if signal is not None:
                signals.append(signal)

        by_event: dict[str, list[Market]] = {}
        for market in markets:
            if market.event_id and market.neg_risk:
                by_event.setdefault(market.event_id, []).append(market)
        for event_id, group in by_event.items():
            signal = self.scan_neg_risk_basket(event_id, group, books, fee_bps)
            if signal is not None:
                signals.append(signal)

        signals.sort(key=lambda s: s.edge_per_dollar, reverse=True)
        return signals
