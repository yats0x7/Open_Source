"""Client-side rate limiting.

Polymarket enforces its limits through Cloudflare *throttling* rather than 429s:
over-limit requests are queued, not rejected. That means an overrun shows up as
creeping latency instead of an error, and a naive client will happily degrade
itself without ever noticing. So we budget requests ourselves.

Published ceilings we stay well inside (per 10s): ~1500 for single book/price
queries, ~500 for the batch variants, ~3500 for order placement.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass


@dataclass
class TokenBucket:
    """Classic token bucket. ``rate`` is tokens per second."""

    rate: float
    capacity: float
    _tokens: float = 0.0
    _last: float = 0.0

    def __post_init__(self) -> None:
        self._tokens = self.capacity
        self._last = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def time_until(self, tokens: float = 1.0) -> float:
        self._refill()
        if self._tokens >= tokens:
            return 0.0
        return (tokens - self._tokens) / self.rate


class RateLimiter:
    """Async wrapper that serialises waiters on a bucket."""

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        self._bucket = TokenBucket(rate=rate, capacity=capacity if capacity is not None else rate)
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        async with self._lock:
            while not self._bucket.try_acquire(tokens):
                await asyncio.sleep(max(self._bucket.time_until(tokens), 0.005))


# Conservative defaults: roughly a third of the published ceilings, which leaves
# headroom for bursts without ever entering the throttled regime.
MARKET_DATA_LIMITER = RateLimiter(rate=50.0, capacity=100.0)
BATCH_LIMITER = RateLimiter(rate=15.0, capacity=30.0)
ORDER_LIMITER = RateLimiter(rate=5.0, capacity=10.0)
