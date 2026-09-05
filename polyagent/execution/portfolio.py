"""Portfolio state: cash, positions, and mark-to-market.

Loaded from the store at startup and written back after every fill, so a
restart -- planned or from the VM rebooting under us -- resumes with the same
book of business it had a second earlier.
"""

from __future__ import annotations

import structlog

from polyagent.data.models import Fill, OrderBook, Position, Side
from polyagent.data.store import Store

log = structlog.get_logger(__name__)


class Portfolio:
    def __init__(self, store: Store, starting_cash: float) -> None:
        self._store = store
        self.positions: dict[str, Position] = {p.token_id: p for p in store.positions()}
        cash = store.get_state("cash")
        if cash is None:
            cash = starting_cash
            store.set_state("cash", cash)
            store.set_state("starting_bankroll", starting_cash)
        self.cash: float = float(cash)
        self.starting_bankroll: float = float(
            store.get_state("starting_bankroll", starting_cash)
        )

    # --- mutation --------------------------------------------------------

    def apply_fill(
        self,
        fill: Fill,
        condition_id: str,
        strategy: str,
        cluster: str | None,
        mode: str,
    ) -> None:
        pos = self.positions.get(fill.token_id)
        if pos is None:
            pos = Position(
                token_id=fill.token_id,
                condition_id=condition_id,
                cluster=cluster,
                strategy=strategy,
            )
            self.positions[fill.token_id] = pos
        pos.apply(fill)
        self.cash += fill.cash_delta
        self._store.record_fill(fill, condition_id, strategy, mode)
        self._store.save_position(pos)
        self._store.set_state("cash", self.cash)
        log.info(
            "portfolio.fill",
            token_id=fill.token_id,
            side=fill.side.value,
            shares=round(fill.shares, 4),
            price=round(fill.price, 4),
            fee=round(fill.fee_usd, 4),
            cash=round(self.cash, 2),
        )

    # --- valuation -------------------------------------------------------

    def marks(self, books: dict[str, OrderBook]) -> dict[str, float]:
        """Mark positions at the price we could actually exit into.

        Midpoint flatters a book with a wide spread, and on Polymarket that is
        most of them. Marking at the bid is the honest number for a long, and
        this portfolio is long-only by construction (there is no shorting; a
        short is expressed as owning the complementary token).
        """
        out: dict[str, float] = {}
        for token_id in self.positions:
            book = books.get(token_id)
            if book is None:
                continue
            out[token_id] = book.best_bid if book.best_bid is not None else 0.0
        return out

    def positions_value(self, marks: dict[str, float]) -> float:
        return sum(p.shares * marks.get(p.token_id, 0.0) for p in self.open_positions())

    def equity(self, marks: dict[str, float]) -> float:
        return self.cash + self.positions_value(marks)

    def unrealized_pnl(self, marks: dict[str, float]) -> float:
        return sum(
            p.unrealized_pnl(marks.get(p.token_id, 0.0)) for p in self.open_positions()
        )

    def realized_pnl(self) -> float:
        return sum(p.realized_pnl for p in self.positions.values())

    def deployed_usd(self) -> float:
        return sum(p.cost_basis for p in self.open_positions())

    def cluster_exposure(self, cluster: str) -> float:
        return sum(p.cost_basis for p in self.open_positions() if p.cluster == cluster)

    def open_positions(self) -> list[Position]:
        return [p for p in self.positions.values() if p.shares > 1e-9]

    def snapshot(self, books: dict[str, OrderBook]) -> None:
        marks = self.marks(books)
        self._store.record_equity(
            cash=self.cash,
            positions_value=self.positions_value(marks),
            realized=self.realized_pnl(),
            unrealized=self.unrealized_pnl(marks),
        )


__all__ = ["Portfolio", "Side"]
