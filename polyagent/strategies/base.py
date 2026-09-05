"""Strategy interface.

A strategy turns market state into :class:`Signal` objects. It never sizes
against the bankroll, never checks limits, and never touches execution -- those
belong to ``risk`` and ``execution`` respectively. The separation matters
because it means every strategy can be tested against a recorded book with no
account, no capital and no network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from polyagent.data.models import OrderBook, Side


@dataclass(frozen=True, slots=True)
class Leg:
    """One order within a signal. All legs of a signal must fill or none should."""

    token_id: str
    side: Side
    shares: float
    limit_price: float
    """Worst price we will accept. Derived from the book walk, not the top of book."""
    fee_bps: int
    condition_id: str = ""

    @property
    def notional(self) -> float:
        return self.shares * self.limit_price


@dataclass(frozen=True)
class Signal:
    strategy: str
    kind: str
    legs: tuple[Leg, ...]
    edge_usd: float
    """Expected profit in dollars at the proposed size, net of fees."""
    edge_per_dollar: float
    """Profit per dollar deployed. The comparable number across signals."""
    confidence: float
    """1.0 for a deterministic arb; a calibrated probability for a forecast."""
    cluster: str
    rationale: str
    condition_ids: tuple[str, ...] = ()
    atomic: bool = True
    """True when partial execution changes the risk profile (all arbs are atomic)."""
    meta: dict = field(default_factory=dict)

    @property
    def capital_required(self) -> float:
        return sum(leg.notional for leg in self.legs)


class Strategy(Protocol):
    name: str

    def scan(self, books: dict[str, OrderBook]) -> list[Signal]:
        """Return candidate signals given the current book state."""
        ...
