"""Fee modelling.

Polymarket charges a per-market taker fee quoted in basis points. The venue's
published formula is symmetric around 0.50 -- ``rate * min(p, 1-p) * shares`` --
which makes a fee on a 0.95 share much smaller than a naive fee on notional.

We default to the *notional* model anyway, and that is a deliberate choice.
The two models are identical below 0.50 and the notional one is strictly larger
above it, so it is a conservative bound on the true fee. Overestimating fees
loses you marginal trades; underestimating them manufactures arbitrage that
does not exist and loses you money on every one. Given the whole premise is
"pay for yourself or die", the asymmetry only points one way.

Set ``POLYAGENT_FEE_MODEL=polymarket`` to use the venue formula once you have
reconciled predicted against actual fees on real fills.
"""

from __future__ import annotations

import os
from enum import StrEnum


class FeeModel(StrEnum):
    NOTIONAL = "notional"
    POLYMARKET = "polymarket"


def active_model() -> FeeModel:
    raw = os.environ.get("POLYAGENT_FEE_MODEL", FeeModel.NOTIONAL.value).strip().lower()
    try:
        return FeeModel(raw)
    except ValueError:
        return FeeModel.NOTIONAL


def taker_fee_usd(
    fee_bps: int, price: float, shares: float, model: FeeModel | None = None
) -> float:
    """Fee in USD for taking ``shares`` at average ``price``."""
    if fee_bps <= 0 or shares <= 0:
        return 0.0
    rate = fee_bps / 10_000.0
    chosen = model or active_model()
    if chosen is FeeModel.POLYMARKET:
        return rate * min(price, 1.0 - price) * shares
    return rate * price * shares
