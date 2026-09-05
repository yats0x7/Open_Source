"""Paper execution.

Fills are simulated by walking the same recorded book the strategy saw, using
the same code path (:meth:`OrderBook.cost_to_buy`) that mirrors the venue's own
``calculate_market_price``. That is what makes paper results worth anything:
the simulated fill pays the real spread and the real depth, not the midpoint.

Two deliberate pessimisms on top:

* **Limit discipline.** If the walked average would breach the leg's limit
  price, the leg is rejected, exactly as a real limit order would be.
* **Latency.** The book moves between the scan and the order arriving. A
  configurable tick penalty shifts every fill against us so paper results do
  not quietly assume instant execution.

Multi-leg signals are all-or-nothing: every leg is priced first and the trade
is only committed if all of them clear. A half-filled arbitrage is not a
cheaper arbitrage, it is a naked directional bet.
"""

from __future__ import annotations

import time

import structlog

from polyagent.data.models import Fill, OrderBook, Side
from polyagent.execution.base import ExecutionResult
from polyagent.execution.portfolio import Portfolio
from polyagent.strategies.base import Signal
from polyagent.strategies.fees import taker_fee_usd

log = structlog.get_logger(__name__)


class PaperExecutor:
    mode = "paper"

    def __init__(
        self,
        portfolio: Portfolio,
        latency_penalty_ticks: int = 1,
        tick_size: float = 0.001,
    ) -> None:
        self._portfolio = portfolio
        self._penalty = latency_penalty_ticks * tick_size

    async def execute(self, signal: Signal, books: dict[str, OrderBook]) -> ExecutionResult:
        planned: list[Fill] = []
        now = time.time()

        for leg in signal.legs:
            book = books.get(leg.token_id)
            if book is None:
                return ExecutionResult(signal, ok=False, reason=f"no book for {leg.token_id}")

            fill = (
                book.cost_to_buy(leg.shares)
                if leg.side is Side.BUY
                else book.proceeds_to_sell(leg.shares)
            )
            if not fill.complete:
                return ExecutionResult(
                    signal,
                    ok=False,
                    reason=f"insufficient depth on {leg.token_id}: "
                    f"{fill.shares:.2f}/{leg.shares:.2f}",
                )

            price = (
                fill.avg_price + self._penalty
                if leg.side is Side.BUY
                else fill.avg_price - self._penalty
            )
            if leg.side is Side.BUY and price > leg.limit_price + 1e-9:
                return ExecutionResult(
                    signal,
                    ok=False,
                    reason=f"limit breached on {leg.token_id}: "
                    f"{price:.4f} > {leg.limit_price:.4f}",
                )
            if leg.side is Side.SELL and price < leg.limit_price - 1e-9:
                return ExecutionResult(
                    signal,
                    ok=False,
                    reason=f"limit breached on {leg.token_id}: "
                    f"{price:.4f} < {leg.limit_price:.4f}",
                )

            planned.append(
                Fill(
                    token_id=leg.token_id,
                    side=leg.side,
                    shares=fill.shares,
                    price=price,
                    fee_usd=taker_fee_usd(leg.fee_bps, price, fill.shares),
                    timestamp=now,
                )
            )

        cash_needed = -sum(f.cash_delta for f in planned if f.side is Side.BUY)
        if cash_needed > self._portfolio.cash + 1e-9:
            return ExecutionResult(
                signal,
                ok=False,
                reason=f"insufficient cash: need {cash_needed:.2f}, have {self._portfolio.cash:.2f}",
            )

        # Every leg cleared; commit them together.
        for leg, fill in zip(signal.legs, planned, strict=True):
            self._portfolio.apply_fill(
                fill,
                condition_id=leg.condition_id,
                strategy=signal.strategy,
                cluster=signal.cluster,
                mode=self.mode,
            )

        log.info(
            "paper.executed",
            strategy=signal.strategy,
            kind=signal.kind,
            legs=len(planned),
            cost=round(cash_needed, 2),
            expected_edge=round(signal.edge_usd, 2),
        )
        return ExecutionResult(signal, ok=True, fills=planned)
