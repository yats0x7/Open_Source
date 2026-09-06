"""Live order book streaming from the CLOB WebSocket.

Polling the batch REST endpoint every 45 seconds is correct but slow, and
structural arbitrage is contested: by the time a poll notices a basket priced
below a dollar, the fill is usually gone. This maintains live books instead.

**The dangerous part of this optimisation is not the socket, it is the
staleness.** A stream that silently stops delivering leaves a book in memory
that looks perfectly well-formed and is minutes out of date -- which is far
worse than polling, because the agent will act on it with confidence. So the
contract here is: :meth:`BookStream.get` returns ``None`` once a book is older
than ``stale_after``, and the caller falls back to REST. A book is either
demonstrably fresh or it is not offered at all.

State is built from a ``book`` snapshot plus ``price_change`` deltas. A delta
arriving before any snapshot for that asset is dropped rather than treated as
a starting point -- half a book looks like a book with a huge spread, and a
huge spread looks like an arbitrage.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from polyagent.data.models import BookLevel, OrderBook

log = structlog.get_logger(__name__)

CLOB_WS_MARKET = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

#: A book older than this is not offered to callers at all.
DEFAULT_STALE_AFTER = 20.0

#: Reconnect backoff, seconds. Capped so a long outage still retries steadily.
BACKOFF_START = 1.0
BACKOFF_MAX = 60.0


@dataclass
class LiveBook:
    """Mutable book state for one asset, rebuilt from snapshots and deltas."""

    token_id: str
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    updated_at: float = 0.0
    has_snapshot: bool = False

    def apply_snapshot(self, bids: list[Any], asks: list[Any], now: float) -> None:
        self.bids = _levels(bids)
        self.asks = _levels(asks)
        self.has_snapshot = True
        self.updated_at = now

    def apply_change(self, price: float, side: str, size: float, now: float) -> bool:
        """Apply one delta. Returns False if it could not be applied."""
        if not self.has_snapshot:
            # Deltas without a base would compose a fictional book.
            return False
        book = self.bids if side.upper() in ("BUY", "BID") else self.asks
        if size <= 0:
            book.pop(price, None)
        else:
            book[price] = size
        self.updated_at = now
        return True

    def to_order_book(self) -> OrderBook:
        return OrderBook(
            token_id=self.token_id,
            bids=tuple(
                BookLevel(price=p, size=s)
                for p, s in sorted(self.bids.items(), key=lambda kv: -kv[0])
                if s > 0
            ),
            asks=tuple(
                BookLevel(price=p, size=s)
                for p, s in sorted(self.asks.items(), key=lambda kv: kv[0])
                if s > 0
            ),
            timestamp=self.updated_at,
        )


def _levels(raw: list[Any]) -> dict[float, float]:
    out: dict[float, float] = {}
    for entry in raw or []:
        try:
            if isinstance(entry, dict):
                price, size = float(entry["price"]), float(entry["size"])
            else:
                price, size = float(entry[0]), float(entry[1])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if size > 0:
            out[price] = size
    return out


class BookStream:
    def __init__(
        self,
        url: str = CLOB_WS_MARKET,
        stale_after: float = DEFAULT_STALE_AFTER,
    ) -> None:
        self.url = url
        self.stale_after = stale_after
        self._books: dict[str, LiveBook] = {}
        self._token_ids: list[str] = []
        self._task: asyncio.Task | None = None
        self._stopping = asyncio.Event()
        self.connected = False
        self.last_message_at = 0.0
        self.reconnects = 0
        self.dropped_deltas = 0

    # --- message handling (pure; the socket is elsewhere) ----------------

    def handle_payload(self, payload: Any, now: float | None = None) -> int:
        """Process one decoded frame. Returns how many books it updated.

        The venue sends both single objects and arrays of them, so both are
        accepted rather than assuming one shape.
        """
        now = now if now is not None else time.time()
        messages = payload if isinstance(payload, list) else [payload]
        updated = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            if self._handle_message(message, now):
                updated += 1
        if updated:
            self.last_message_at = now
        return updated

    def _handle_message(self, message: dict, now: float) -> bool:
        event = str(message.get("event_type") or message.get("type") or "")
        token_id = str(message.get("asset_id") or message.get("assetId") or "")
        if not token_id:
            return False

        if event == "book":
            book = self._books.setdefault(token_id, LiveBook(token_id))
            book.apply_snapshot(message.get("bids", []), message.get("asks", []), now)
            return True

        if event == "price_change":
            book = self._books.get(token_id)
            if book is None or not book.has_snapshot:
                self.dropped_deltas += 1
                return False
            applied = False
            for change in message.get("changes", []):
                try:
                    price = float(change["price"])
                    size = float(change["size"])
                    side = str(change.get("side", "BUY"))
                except (KeyError, TypeError, ValueError):
                    continue
                applied |= book.apply_change(price, side, size, now)
            return applied

        # tick_size_change, last_trade_price and anything new: not book state.
        return False

    # --- access ----------------------------------------------------------

    def get(self, token_id: str, now: float | None = None) -> OrderBook | None:
        """Return a live book, or None if missing or stale.

        Returning None on staleness is the whole safety property: the caller
        falls back to REST rather than acting on a book that stopped updating.
        """
        book = self._books.get(token_id)
        if book is None or not book.has_snapshot:
            return None
        now = now if now is not None else time.time()
        if now - book.updated_at > self.stale_after:
            return None
        return book.to_order_book()

    def fresh_books(self, token_ids: list[str], now: float | None = None) -> dict[str, OrderBook]:
        out: dict[str, OrderBook] = {}
        for token_id in token_ids:
            book = self.get(token_id, now)
            if book is not None:
                out[token_id] = book
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "tracked": len(self._books),
            "reconnects": self.reconnects,
            "dropped_deltas": self.dropped_deltas,
            "age": round(time.time() - self.last_message_at, 1)
            if self.last_message_at
            else None,
        }

    # --- socket ----------------------------------------------------------

    async def start(self, token_ids: list[str]) -> None:
        self._token_ids = list(token_ids)
        if self._task is None or self._task.done():
            self._stopping.clear()
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stopping.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.connected = False

    async def _run(self) -> None:
        import websockets

        backoff = BACKOFF_START
        while not self._stopping.is_set():
            try:
                async with websockets.connect(
                    self.url, ping_interval=10, ping_timeout=20, close_timeout=5
                ) as socket:
                    self.connected = True
                    backoff = BACKOFF_START
                    # Note the venue's spelling: "assets_ids", not "asset_ids".
                    await socket.send(
                        json.dumps({"assets_ids": self._token_ids, "type": "market"})
                    )
                    log.info("ws.subscribed", assets=len(self._token_ids))
                    async for raw in socket:
                        if self._stopping.is_set():
                            break
                        try:
                            self.handle_payload(json.loads(raw))
                        except json.JSONDecodeError:
                            continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - always reconnect
                log.warning("ws.disconnected", error=str(exc)[:200])
            finally:
                self.connected = False

            if self._stopping.is_set():
                break
            self.reconnects += 1
            # Books keep ageing while we are away, so `get` starts refusing
            # them and the caller falls back to REST on its own.
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX)
