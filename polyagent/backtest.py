"""Replay of recorded order books through the live scanners.

The agent writes a book snapshot for every token it looks at, every cycle. That
history is the only cheap way to answer the question that decides whether this
project is worth running at all: *how often does a provable mispricing actually
show up, and how big is it when it does?* Waiting for the answer in live time
costs a day per day. Replaying the recorded books costs seconds.

What a replay can tell you
--------------------------
It counts distinct opportunities and sums the edge the scanner claimed on each
one, using the same :mod:`polyagent.strategies` code path that trades live. If
the replay finds nothing over a fortnight of history, the strategy is dead and
no amount of execution work will revive it. That negative result is the main
reason this module exists.

What a replay cannot tell you -- read this before quoting the number
--------------------------------------------------------------------
The total edge reported here is an **UPPER BOUND, not an expectation**, and the
gap between the two is not small:

* **Fill assumption.** Every recorded opportunity is counted as if all legs
  filled at the recorded price. In reality an arb is only booked when the
  *last* leg fills; a basket that fills three legs of four is a naked
  directional bet, and the replay never charges for that.
* **Competition.** A snapshot taken once per cycle cannot see who else was
  looking at the same book. Structural arbs are exactly the trade every other
  bot on the venue is also scanning for, and the ones that survive long enough
  to appear in two consecutive snapshots are the ones nobody wanted -- often
  because the book was stale, the market was about to resolve, or the size was
  unfillable. ``Opportunity.buckets_visible`` is reported precisely so a
  suspiciously long-lived edge can be treated with suspicion.
* **Market impact.** Our own order is missing from the replayed book. Taking
  the offers we are pricing against moves the price we would have paid.
* **Snapshot resolution.** An opportunity that opened and closed between two
  snapshots is invisible; one that existed for a millisecond inside a snapshot
  is counted in full.
* **Survivorship.** Market metadata (``active``, ``closed``, ``neg_risk``,
  fees) is read as it stands *today*, not as it stood at the replayed instant.
  Markets that have since closed are dropped from the whole replay, and a
  ``neg_risk`` flag set after the fact is applied retroactively.

Treat a positive replay as permission to run a paper deployment, never as a
P&L forecast.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from polyagent.data.models import Market, OrderBook
from polyagent.data.store import Store, _book_from_row
from polyagent.strategies.base import Signal

#: One minute matches the live scan cadence closely enough that the replay sees
#: roughly the book the agent would have seen.
DEFAULT_BUCKET_SECONDS = 60.0

SECONDS_PER_DAY = 86400.0

CAVEAT_LINES = (
    "THIS IS AN UPPER BOUND, NOT AN EXPECTATION.",
    "  - assumes every leg would have filled at the recorded price",
    "  - ignores competition: faster bots take the real ones first",
    "  - ignores impact: our own order would have moved the book",
    "  - opportunities between snapshots are invisible; long-lived ones are suspect",
)


class ScanningStrategy(Protocol):
    """The scanner shape the replay drives, matching ``StructuralArbStrategy``."""

    name: str

    def scan(
        self, markets: list[Market], books: dict[str, OrderBook], fee_bps: dict[str, int]
    ) -> list[Signal]: ...


@dataclass(slots=True)
class Opportunity:
    """One distinct mispricing, recorded the first bucket it became visible."""

    ts: float
    kind: str
    edge_usd: float
    capital_required: float
    token_ids: tuple[str, ...]
    cluster: str = ""
    buckets_visible: int = 1
    """Consecutive buckets the same opportunity stayed on the book.

    High values are a warning, not a bonus: a provable arb that nobody took for
    twenty minutes is usually one that could not actually be taken.
    """


@dataclass(slots=True)
class BacktestResult:
    buckets_examined: int
    opportunities: list[Opportunity] = field(default_factory=list)
    first_ts: float | None = None
    last_ts: float | None = None
    bucket_seconds: float = DEFAULT_BUCKET_SECONDS
    strategy_name: str = ""

    # Derived rather than stored: the deduplicated opportunity list is the only
    # source of truth for how much edge the replay found, and a cached copy of
    # its totals could disagree with it.

    @property
    def distinct_opportunities(self) -> int:
        return len(self.opportunities)

    @property
    def total_edge_usd(self) -> float:
        return sum(o.edge_usd for o in self.opportunities)

    @property
    def mean_edge_usd(self) -> float:
        return self.total_edge_usd / len(self.opportunities) if self.opportunities else 0.0

    @property
    def span_days(self) -> float:
        if self.first_ts is None or self.last_ts is None:
            return 0.0
        return (self.last_ts - self.first_ts) / SECONDS_PER_DAY

    @property
    def opportunities_per_day(self) -> float:
        """Zero-span windows report per-day as 0: one bucket proves no rate."""
        return self.distinct_opportunities / self.span_days if self.span_days > 0 else 0.0

    def summary(self) -> str:
        lines = [
            f"Backtest replay: {self.strategy_name or 'unknown strategy'}",
            f"Window: {_stamp(self.first_ts)} -> {_stamp(self.last_ts)} "
            f"({self.span_days:.2f} days)",
            f"Buckets examined: {self.buckets_examined} at {self.bucket_seconds:.0f}s",
        ]
        if not self.opportunities:
            lines.append("Distinct opportunities: 0 -- the strategy found nothing in this history.")
        else:
            lines.append(
                f"Distinct opportunities: {self.distinct_opportunities} "
                f"({self.opportunities_per_day:.2f}/day)"
            )
            lines.append(
                f"Total edge: {self.total_edge_usd:,.2f} USD "
                f"(mean {self.mean_edge_usd:,.2f} USD per opportunity)"
            )
            lines.append(f"Capital required at peak: {self._peak_capital():,.2f} USD")
            for kind, count in sorted(self._by_kind().items()):
                lines.append(f"  {kind}: {count}")
            longest = max(self.opportunities, key=lambda o: o.buckets_visible)
            lines.append(
                f"Longest-lived: {longest.buckets_visible} consecutive buckets ({longest.kind})"
            )
        lines.append("")
        lines.extend(CAVEAT_LINES)
        return "\n".join(lines)

    def _by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for opp in self.opportunities:
            counts[opp.kind] = counts.get(opp.kind, 0) + 1
        return counts

    def _peak_capital(self) -> float:
        return max((o.capital_required for o in self.opportunities), default=0.0)


def snapshot_window(store: Store) -> tuple[float | None, float | None]:
    """Earliest and latest recorded snapshot timestamps, or ``(None, None)``."""
    with store.tx() as conn:
        row = conn.execute(
            "SELECT MIN(ts) AS first_ts, MAX(ts) AS last_ts FROM book_snapshots"
        ).fetchone()
    if row is None or row["first_ts"] is None:
        return None, None
    return float(row["first_ts"]), float(row["last_ts"])


def iter_book_buckets(
    store: Store, start_ts: float, end_ts: float, bucket_seconds: float
) -> Iterator[tuple[float, dict[str, OrderBook]]]:
    """Yield ``(bucket_ts, {token_id: book})`` in timestamp order.

    Snapshots are recorded per token whenever the agent happens to look at that
    token, so no two tokens share a timestamp and there is no instant at which
    the whole market is written down. Reconstructing "what everything looked
    like at time T" therefore means forward-filling: each bucket carries the
    most recent snapshot at or before its own time for every token seen so far.

    Only snapshots inside ``[start_ts, end_ts]`` are used. A book recorded
    before the window is deliberately *not* carried into it -- the point of
    choosing a window is to exclude what is outside it, and a book from before
    the window is by definition older than the window is long.

    Buckets with no book state at all are skipped rather than yielded empty; a
    bucket the agent recorded nothing in is not evidence that there was no
    opportunity in it.
    """
    if bucket_seconds <= 0:
        raise ValueError(f"bucket_seconds must be positive, got {bucket_seconds}")
    if end_ts < start_ts:
        return

    with store.tx() as conn:
        rows = conn.execute(
            """SELECT token_id, ts, bids_json, asks_json FROM book_snapshots
               WHERE ts >= ? AND ts <= ? ORDER BY ts, id""",
            (start_ts, end_ts),
        ).fetchall()

    books: dict[str, OrderBook] = {}
    cursor = 0
    index = 0
    while True:
        bucket_ts = start_ts + index * bucket_seconds
        if bucket_ts > end_ts:
            return
        while cursor < len(rows) and rows[cursor]["ts"] <= bucket_ts:
            row = rows[cursor]
            # The store's own decoder, so replay and live paths cannot diverge
            # in how a stored book is interpreted.
            books[row["token_id"]] = _book_from_row(row)
            cursor += 1
        if books:
            yield bucket_ts, dict(books)
        index += 1


def replay(
    store: Store,
    strategy: ScanningStrategy,
    start_ts: float | None = None,
    end_ts: float | None = None,
    bucket_seconds: float = DEFAULT_BUCKET_SECONDS,
    markets: list[Market] | None = None,
    fee_bps: dict[str, int] | None = None,
) -> BacktestResult:
    """Replay recorded books through ``strategy`` and count distinct signals.

    ``start_ts``/``end_ts`` default to the full recorded history. ``markets``
    defaults to the store's open markets and ``fee_bps`` to the per-market fee
    recorded alongside them, which is the closest stand-in available for the
    fees that were live at the time.

    The deduplication is the whole reason this is not a for-loop over buckets:
    a mispricing that sits untouched for an hour appears in every one of those
    sixty buckets, and summing them would report sixty profits for a single
    trade. An opportunity is keyed on ``(kind, sorted token ids)`` and counted
    once, at the bucket it first appeared; it can only be counted again after a
    bucket in which it was *not* visible.
    """
    scan_markets = markets if markets is not None else store.open_markets()
    fees = fee_bps if fee_bps is not None else _fees_from_markets(scan_markets)

    first_recorded, last_recorded = snapshot_window(store)
    window_start = start_ts if start_ts is not None else first_recorded
    window_end = end_ts if end_ts is not None else last_recorded
    result = BacktestResult(
        buckets_examined=0,
        bucket_seconds=bucket_seconds,
        strategy_name=getattr(strategy, "name", type(strategy).__name__),
    )
    if window_start is None or window_end is None or not scan_markets:
        return result

    open_keys: dict[tuple[str, tuple[str, ...]], Opportunity] = {}
    for bucket_ts, books in iter_book_buckets(store, window_start, window_end, bucket_seconds):
        result.buckets_examined += 1
        if result.first_ts is None:
            result.first_ts = bucket_ts
        result.last_ts = bucket_ts

        still_open: dict[tuple[str, tuple[str, ...]], Opportunity] = {}
        for signal in strategy.scan(scan_markets, books, fees):
            key = _signal_key(signal)
            carried = open_keys.get(key)
            if carried is not None:
                # Same opportunity, still there. Age it; do not book it twice.
                carried.buckets_visible += 1
                still_open[key] = carried
                continue
            opportunity = Opportunity(
                ts=bucket_ts,
                kind=signal.kind,
                edge_usd=signal.edge_usd,
                capital_required=signal.capital_required,
                token_ids=key[1],
                cluster=signal.cluster,
            )
            result.opportunities.append(opportunity)
            still_open[key] = opportunity
        open_keys = still_open

    return result


def _signal_key(signal: Signal) -> tuple[str, tuple[str, ...]]:
    """Identity of an opportunity across buckets.

    Size and price move between snapshots as the book is nibbled at, so neither
    can be part of the key; the set of tokens being assembled is what makes two
    sightings the same trade.
    """
    return signal.kind, tuple(sorted(leg.token_id for leg in signal.legs))


def _fees_from_markets(markets: list[Market]) -> dict[str, int]:
    return {token.token_id: market.fee_bps for market in markets for token in market.tokens}


def _stamp(ts: float | None) -> str:
    if ts is None:
        return "n/a"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%SZ")


__all__ = [
    "BacktestResult",
    "Opportunity",
    "ScanningStrategy",
    "iter_book_buckets",
    "replay",
    "snapshot_window",
]
