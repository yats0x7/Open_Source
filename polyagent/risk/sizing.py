"""Position sizing.

Kelly gives the growth-optimal stake for a known edge. Two things about it
matter more than the formula:

* It assumes your probability estimate is *correct*. It is not. Kelly is
  brutally sensitive to overestimated edge -- betting full Kelly on a p that is
  five points too high is worse than betting a flat fraction. Everyone who has
  run this in production ends up at a fraction of Kelly; we default to a
  quarter.
* On Polymarket it is almost never the binding constraint. Book depth is. A
  quarter-Kelly stake of $40 is meaningless when there are $12 of offers inside
  your limit, so :mod:`polyagent.risk.limits` gets the last word.
"""

from __future__ import annotations

from dataclasses import dataclass


def kelly_fraction(p: float, price: float) -> float:
    """Full-Kelly stake as a fraction of bankroll for buying YES at ``price``.

    Buying a share at ``price`` pays 1 if the event happens and 0 otherwise, so
    the odds received are ``(1 - price) / price`` and Kelly reduces to::

        f* = (p - price) / (1 - price)

    Returns 0 when there is no edge, which is the common case.
    """
    if not 0.0 < price < 1.0:
        return 0.0
    if not 0.0 <= p <= 1.0:
        return 0.0
    edge = p - price
    if edge <= 0:
        return 0.0
    return min(edge / (1.0 - price), 1.0)


@dataclass(frozen=True, slots=True)
class SizeProposal:
    stake_usd: float
    kelly_full: float
    kelly_used: float
    reason: str = ""


def propose_stake(
    p_model: float,
    price: float,
    bankroll: float,
    kelly_multiplier: float = 0.25,
    min_edge: float = 0.04,
) -> SizeProposal:
    """Fractional-Kelly stake, before any portfolio limits are applied."""
    if bankroll <= 0:
        return SizeProposal(0.0, 0.0, 0.0, "no bankroll")
    edge = p_model - price
    if edge < min_edge:
        return SizeProposal(0.0, 0.0, 0.0, f"edge {edge:.3f} below floor {min_edge:.3f}")
    full = kelly_fraction(p_model, price)
    if full <= 0:
        return SizeProposal(0.0, full, 0.0, "no Kelly edge")
    used = full * kelly_multiplier
    return SizeProposal(stake_usd=used * bankroll, kelly_full=full, kelly_used=used)
