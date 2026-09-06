"""Persisted daily request budgets.

Alpha Vantage's free tier allows 25 requests per day. A counter held in memory
would reset every time the process restarts, and a crash-loop would burn the
whole quota in minutes without anyone noticing, so the count lives in SQLite
and survives restarts.

Budgets are keyed per UTC day. Yesterday's count is not carried forward and not
refunded -- an unspent quota simply expires, which is how the provider treats
it too.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import structlog

from polyagent.data.store import Store

log = structlog.get_logger(__name__)


def _today(now: float | None = None) -> str:
    return datetime.fromtimestamp(now if now is not None else time.time(), UTC).date().isoformat()


class DailyRequestBudget:
    def __init__(self, store: Store, name: str, limit: int) -> None:
        self._store = store
        self._key = f"request_budget:{name}"
        self.name = name
        self.limit = limit

    def _state(self, now: float | None = None) -> dict:
        state = self._store.get_state(self._key) or {}
        if state.get("day") != _today(now):
            state = {"day": _today(now), "used": 0}
        return state

    def used(self, now: float | None = None) -> int:
        return int(self._state(now).get("used", 0))

    def remaining(self, now: float | None = None) -> int:
        return max(0, self.limit - self.used(now))

    def try_spend(self, count: int = 1, now: float | None = None) -> bool:
        """Reserve ``count`` requests. Returns False if that would overrun.

        Reserved *before* the call, not after: a request that fails still
        consumed quota at the provider, so counting on success would let a
        failing endpoint loop past the limit.
        """
        if count <= 0:
            return True
        state = self._state(now)
        if state["used"] + count > self.limit:
            log.info(
                "budget.exhausted", budget=self.name, used=state["used"], limit=self.limit
            )
            return False
        state["used"] += count
        self._store.set_state(self._key, state)
        return True
