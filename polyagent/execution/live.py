"""Live execution.

Disabled unless ``trading_mode=live`` and the acknowledgement in
:mod:`polyagent.config` is set. Read that module before enabling anything here.

**The honest caveat about "risk-free" arbitrage.** The strategy is riskless at
*settlement*; it is not riskless at *execution*. Polymarket has no atomic
multi-order primitive, so a two- or five-leg basket is placed as separate
orders and the world can change between them. A basket that half-fills is not a
smaller arbitrage, it is an unhedged directional position that nobody decided
to take.

Three mitigations, in order of importance:

1. **Fill-or-kill on every leg.** A leg either fills completely and immediately
   or it does not exist. Nothing rests on the book waiting to be picked off.
2. **Thinnest leg first.** Legs are sorted by available depth relative to the
   size needed, so the one most likely to fail is attempted while nothing else
   is exposed. Failing on the first leg costs nothing at all.
3. **Immediate unwind.** If a later leg fails, the legs already filled are sold
   straight back into the bid. That realises the spread as a loss, which is the
   correct trade: a known small loss now beats an unplanned directional bet
   held to resolution.

Unwinds are counted, not just logged. A rising unwind rate means the sizing is
too aggressive for the book depth available and the caller should hear about it.
"""

from __future__ import annotations

import time

import structlog
from py_clob_client.clob_types import OrderArgs, OrderType

from polyagent.clients.polymarket import PolymarketClient
from polyagent.data.models import Fill, OrderBook, Side
from polyagent.execution.base import ExecutionResult
from polyagent.execution.portfolio import Portfolio
from polyagent.strategies.base import Leg, Signal
from polyagent.strategies.fees import taker_fee_usd

log = structlog.get_logger(__name__)


class LiveExecutor:
    mode = "live"

    def __init__(self, client: PolymarketClient, portfolio: Portfolio) -> None:
        self._client = client
        self._portfolio = portfolio
        self.unwind_count = 0
        self.attempt_count = 0

    async def execute(self, signal: Signal, books: dict[str, OrderBook]) -> ExecutionResult:
        self.attempt_count += 1
        ordered = self._riskiest_first(signal.legs, books)
        filled: list[tuple[Leg, Fill]] = []

        for leg in ordered:
            try:
                fill = await self._place(leg)
            except Exception as exc:  # noqa: BLE001 - any failure triggers unwind
                log.warning("live.leg_failed", token_id=leg.token_id, error=str(exc))
                fill = None

            if fill is None:
                if not filled:
                    # Nothing exposed yet: the cheapest possible failure.
                    return ExecutionResult(
                        signal, ok=False, reason=f"first leg unfilled ({leg.token_id})"
                    )
                unwound = await self._unwind(filled, books)
                self.unwind_count += 1
                return ExecutionResult(
                    signal,
                    ok=False,
                    fills=[f for _, f in filled],
                    reason=f"leg {leg.token_id} failed after {len(filled)} filled",
                    unwound=unwound,
                )

            filled.append((leg, fill))
            self._portfolio.apply_fill(
                fill,
                condition_id=leg.condition_id,
                strategy=signal.strategy,
                cluster=signal.cluster,
                mode=self.mode,
            )

        log.info("live.executed", strategy=signal.strategy, kind=signal.kind, legs=len(filled))
        return ExecutionResult(signal, ok=True, fills=[f for _, f in filled])

    # --- helpers ---------------------------------------------------------

    @staticmethod
    def _riskiest_first(legs: tuple[Leg, ...], books: dict[str, OrderBook]) -> list[Leg]:
        """Sort by depth headroom, thinnest first."""

        def headroom(leg: Leg) -> float:
            book = books.get(leg.token_id)
            if book is None:
                return 0.0
            available = book.depth_at_or_better(leg.limit_price, leg.side)
            return available / leg.shares if leg.shares > 0 else 0.0

        return sorted(legs, key=headroom)

    async def _place(self, leg: Leg) -> Fill | None:
        args = OrderArgs(
            token_id=leg.token_id,
            price=round(leg.limit_price, 4),
            size=round(leg.shares, 2),
            side=leg.side.value,
            fee_rate_bps=leg.fee_bps,
        )
        resp = await self._client.place_order(args, OrderType.FOK)
        if not _is_filled(resp):
            return None
        price = _resp_float(resp, "price", default=leg.limit_price)
        shares = _resp_float(resp, "size_matched", default=leg.shares)
        if shares <= 0:
            return None
        return Fill(
            token_id=leg.token_id,
            side=leg.side,
            shares=shares,
            price=price,
            fee_usd=taker_fee_usd(leg.fee_bps, price, shares),
            timestamp=time.time(),
        )

    async def _unwind(
        self, filled: list[tuple[Leg, Fill]], books: dict[str, OrderBook]
    ) -> bool:
        """Sell filled legs straight back into the bid. Best effort, loudly reported."""
        all_ok = True
        for leg, fill in filled:
            book = books.get(leg.token_id)
            floor = 0.0
            if book is not None and book.best_bid is not None:
                # Accept a few ticks through the bid; getting flat matters more
                # than the last cent.
                floor = max(book.best_bid - 0.01, 0.001)
            exit_leg = Leg(
                token_id=leg.token_id,
                side=Side.SELL,
                shares=fill.shares,
                limit_price=floor,
                fee_bps=leg.fee_bps,
                condition_id=leg.condition_id,
            )
            try:
                exit_fill = await self._place(exit_leg)
            except Exception as exc:  # noqa: BLE001
                log.error("live.unwind_failed", token_id=leg.token_id, error=str(exc))
                all_ok = False
                continue
            if exit_fill is None:
                log.error("live.unwind_unfilled", token_id=leg.token_id, shares=fill.shares)
                all_ok = False
                continue
            self._portfolio.apply_fill(
                exit_fill,
                condition_id=leg.condition_id,
                strategy="unwind",
                cluster=None,
                mode=self.mode,
            )
        log.warning("live.unwound", legs=len(filled), clean=all_ok)
        return all_ok


def _is_filled(resp: object) -> bool:
    if not isinstance(resp, dict):
        return False
    if resp.get("success") is False:
        return False
    status = str(resp.get("status", "")).lower()
    if status in {"unmatched", "cancelled", "canceled", "expired"}:
        return False
    return _resp_float(resp, "size_matched", default=0.0) > 0 or status == "matched"


def _resp_float(resp: object, key: str, default: float) -> float:
    if not isinstance(resp, dict):
        return default
    value = resp.get(key)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
