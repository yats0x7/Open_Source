"""Domain model.

Deliberately independent of ``py-clob-client`` so that every strategy and risk
decision can be exercised offline against recorded fixtures. The client layer
converts SDK/API payloads into these types at the boundary and nothing below
that boundary knows the SDK exists.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Self

# Polymarket prices are probabilities in (0, 1) quoted in USDC with a tick size
# of either 0.01 or 0.001 depending on the market.
MIN_PRICE = 0.0
MAX_PRICE = 1.0


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class Outcome(StrEnum):
    YES = "YES"
    NO = "NO"


@dataclass(frozen=True, slots=True)
class BookLevel:
    price: float
    size: float

    @classmethod
    def parse(cls, raw: Any) -> Self:
        if isinstance(raw, dict):
            return cls(price=float(raw["price"]), size=float(raw["size"]))
        # py-clob-client returns OrderSummary objects with the same attributes.
        return cls(price=float(raw.price), size=float(raw.size))


@dataclass(frozen=True, slots=True)
class FillEstimate:
    """Result of walking a book. ``shares`` may be less than requested."""

    shares: float
    notional: float
    avg_price: float
    worst_price: float
    levels_consumed: int
    complete: bool
    """False when the book ran out before the request was satisfied."""


@dataclass(frozen=True)
class OrderBook:
    token_id: str
    bids: tuple[BookLevel, ...]
    """Best (highest) first."""
    asks: tuple[BookLevel, ...]
    """Best (lowest) first."""
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def from_api(cls, token_id: str, raw: Any, timestamp: float | None = None) -> Self:
        """Build from a ``/book`` payload or an SDK ``OrderBookSummary``.

        Polymarket's ordering has changed before, so both sides are sorted here
        rather than trusted. Sorting a handful of levels costs nothing and makes
        every downstream price comparison safe.
        """
        bids_raw = raw.get("bids") if isinstance(raw, dict) else getattr(raw, "bids", None)
        asks_raw = raw.get("asks") if isinstance(raw, dict) else getattr(raw, "asks", None)
        bids = [BookLevel.parse(b) for b in (bids_raw or [])]
        asks = [BookLevel.parse(a) for a in (asks_raw or [])]
        return cls(
            token_id=token_id,
            bids=tuple(sorted((b for b in bids if b.size > 0), key=lambda x: -x.price)),
            asks=tuple(sorted((a for a in asks if a.size > 0), key=lambda x: x.price)),
            timestamp=timestamp if timestamp is not None else time.time(),
        )

    # --- top of book -----------------------------------------------------

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def midpoint(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def is_empty(self) -> bool:
        return not self.bids or not self.asks

    # --- walking ---------------------------------------------------------

    def cost_to_buy(self, shares: float) -> FillEstimate:
        """Marketable cost of buying ``shares``, consuming asks best-first."""
        return _walk(self.asks, shares)

    def proceeds_to_sell(self, shares: float) -> FillEstimate:
        """Proceeds from selling ``shares`` into bids, best-first."""
        return _walk(self.bids, shares)

    def shares_for_budget(self, usd: float) -> FillEstimate:
        """Largest position buyable for ``usd``, consuming asks best-first.

        This is the inverse of :meth:`cost_to_buy` and is what sizing actually
        needs: risk decides a dollar stake, the book decides how many shares
        that buys.
        """
        if usd <= 0:
            return _empty_fill()
        shares = 0.0
        spent = 0.0
        worst = 0.0
        levels = 0
        for level in self.asks:
            affordable = (usd - spent) / level.price
            if affordable <= 0:
                break
            take = min(level.size, affordable)
            if take <= 0:
                break
            shares += take
            spent += take * level.price
            worst = level.price
            levels += 1
            if math.isclose(spent, usd, rel_tol=1e-9) or take < level.size:
                break
        if shares <= 0:
            return _empty_fill()
        return FillEstimate(
            shares=shares,
            notional=spent,
            avg_price=spent / shares,
            worst_price=worst,
            levels_consumed=levels,
            complete=spent >= usd - 1e-9,
        )

    def depth_at_or_better(self, limit_price: float, side: Side) -> float:
        """Shares available without paying worse than ``limit_price``.

        The liquidity cap is expressed against this rather than total book size,
        because size sitting five cents away is not liquidity you can use.
        """
        if side is Side.BUY:
            return sum(lvl.size for lvl in self.asks if lvl.price <= limit_price + 1e-12)
        return sum(lvl.size for lvl in self.bids if lvl.price >= limit_price - 1e-12)


def _walk(levels: Iterable[BookLevel], shares: float) -> FillEstimate:
    if shares <= 0:
        return _empty_fill()
    remaining = shares
    notional = 0.0
    worst = 0.0
    consumed = 0
    for level in levels:
        take = min(level.size, remaining)
        if take <= 0:
            break
        notional += take * level.price
        remaining -= take
        worst = level.price
        consumed += 1
        if remaining <= 1e-9:
            break
    filled = shares - remaining
    if filled <= 0:
        return _empty_fill()
    return FillEstimate(
        shares=filled,
        notional=notional,
        avg_price=notional / filled,
        worst_price=worst,
        levels_consumed=consumed,
        complete=remaining <= 1e-9,
    )


def _empty_fill() -> FillEstimate:
    return FillEstimate(0.0, 0.0, 0.0, 0.0, 0, False)


@dataclass(frozen=True, slots=True)
class Token:
    token_id: str
    outcome: str
    """Raw outcome label from the venue, e.g. "Yes", "No", or a candidate name."""


@dataclass(frozen=True)
class Market:
    condition_id: str
    question: str
    tokens: tuple[Token, ...]
    neg_risk: bool = False
    event_id: str | None = None
    """Groups mutually exclusive markets. The basket arb operates on this."""
    slug: str | None = None
    end_date: str | None = None
    liquidity_usd: float = 0.0
    volume_usd: float = 0.0
    category: str | None = None
    active: bool = True
    closed: bool = False
    fee_bps: int = 0
    outcome_prices: tuple[float, ...] = ()
    """Final prices once resolved, parallel to ``tokens``. Empty while open."""

    @property
    def winning_token(self) -> Token | None:
        """The token that resolved to 1, or None if not cleanly resolved.

        Deliberately strict: settlement moves money, so anything ambiguous --
        a length mismatch, no clear winner, or more than one winner -- returns
        None and the position is left alone for a human to look at.
        """
        if not self.closed or len(self.outcome_prices) != len(self.tokens):
            return None
        winners = [
            token
            for token, price in zip(self.tokens, self.outcome_prices, strict=True)
            if price >= 0.99
        ]
        if len(winners) != 1:
            return None
        return winners[0]

    @property
    def resolves_at(self) -> float | None:
        """End date as a UTC timestamp, or None if unparseable.

        Gamma has served several shapes for this field, so all the known ones
        are accepted. An unparseable date returns None and the market is then
        treated as long-dated -- guessing a near date would push a market into
        the fast-feedback path on no evidence at all.
        """
        raw = (self.end_date or "").strip()
        if not raw:
            return None
        candidate = raw.replace("Z", "+00:00")
        for parse in (
            datetime.fromisoformat,
            lambda v: datetime.strptime(v, "%Y-%m-%d"),
            lambda v: datetime.strptime(v, "%Y-%m-%dT%H:%M:%S"),
        ):
            try:
                parsed = parse(candidate)
            except (TypeError, ValueError):
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.timestamp()
        return None

    def hours_to_resolution(self, now: float | None = None) -> float | None:
        """Hours until this market settles. None when the date is unknown."""
        resolves_at = self.resolves_at
        if resolves_at is None:
            return None
        now = now if now is not None else time.time()
        return (resolves_at - now) / 3600.0

    def is_short_dated(self, within_hours: float, now: float | None = None) -> bool:
        """True for markets that settle soon enough to grade quickly.

        This is what makes the calibration gate reachable in days rather than
        months. A forecast on a year-out election teaches you nothing until the
        election happens; a forecast on tonight's close is scored tonight. Same
        statistical bar, far shorter clock.

        A market whose date is unknown or already passed is excluded.
        """
        hours = self.hours_to_resolution(now)
        return hours is not None and 0 < hours <= within_hours

    @property
    def is_binary(self) -> bool:
        return len(self.tokens) == 2

    def token_for(self, outcome: Outcome) -> Token | None:
        """Best-effort YES/NO lookup for binary markets."""
        if not self.is_binary:
            return None
        wanted = outcome.value.lower()
        for token in self.tokens:
            if token.outcome.strip().lower() == wanted:
                return token
        # Some markets label outcomes with the proposition itself; fall back to
        # positional convention (Polymarket lists the YES token first).
        return self.tokens[0] if outcome is Outcome.YES else self.tokens[1]


@dataclass(frozen=True, slots=True)
class Fill:
    token_id: str
    side: Side
    shares: float
    price: float
    fee_usd: float
    timestamp: float

    @property
    def notional(self) -> float:
        return self.shares * self.price

    @property
    def cash_delta(self) -> float:
        """Signed effect on cash: negative when buying."""
        if self.side is Side.BUY:
            return -(self.notional + self.fee_usd)
        return self.notional - self.fee_usd


@dataclass
class Position:
    token_id: str
    condition_id: str
    shares: float = 0.0
    cost_basis: float = 0.0
    """Total USD paid for the shares currently held, including fees."""
    realized_pnl: float = 0.0
    cluster: str | None = None
    strategy: str = "unknown"

    @property
    def avg_price(self) -> float:
        return self.cost_basis / self.shares if self.shares else 0.0

    def apply(self, fill: Fill) -> None:
        if fill.side is Side.BUY:
            self.shares += fill.shares
            self.cost_basis += fill.notional + fill.fee_usd
            return
        if self.shares <= 0:
            # Selling without inventory is a short; Polymarket has no shorting,
            # it is expressed as buying the complementary token. Guard anyway.
            raise ValueError(f"sell of {fill.shares} with no inventory in {self.token_id}")
        sold = min(fill.shares, self.shares)
        basis = self.avg_price * sold
        self.realized_pnl += (fill.price * sold - fill.fee_usd) - basis
        self.shares -= sold
        self.cost_basis -= basis

    def unrealized_pnl(self, mark: float) -> float:
        return self.shares * mark - self.cost_basis
