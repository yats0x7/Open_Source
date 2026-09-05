"""CLOB client wrapper.

``py-clob-client`` is synchronous and this agent is an asyncio program, so every
call is pushed to a worker thread. The wrapper also does three things the raw
SDK does not:

* normalises payloads into :class:`~polyagent.data.models.OrderBook`;
* caches per-market fee and neg-risk lookups, which are effectively static but
  cost a request each and are needed on every arb evaluation;
* distinguishes a Cloudflare edge challenge from a genuine API error, because
  the two demand completely different responses (change egress IP vs. fix code).

Auth levels, per the SDK: L0 needs only the host and serves public market data;
L1 adds a private key; L2 adds API credentials and is required to trade. Paper
mode runs at L0 and never sees a private key.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import ApiCreds, BookParams

from polyagent.clients.ratelimit import BATCH_LIMITER, MARKET_DATA_LIMITER, ORDER_LIMITER
from polyagent.config import CLOB_HOST, POLYGON_CHAIN_ID, Settings
from polyagent.data.models import OrderBook

log = structlog.get_logger(__name__)


class EdgeChallengeError(RuntimeError):
    """Cloudflare interposed a challenge instead of serving the API.

    Almost always means the egress IP is flagged rather than anything wrong with
    the request. Datacenter ranges (Hetzner included) get this periodically; the
    fix is a different egress, not a retry loop.
    """


class PolymarketClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        creds = None
        if settings.is_live:
            creds = ApiCreds(
                api_key=settings.clob_api_key,
                api_secret=settings.clob_api_secret,
                api_passphrase=settings.clob_api_passphrase,
            )
            self._client = ClobClient(
                CLOB_HOST,
                chain_id=POLYGON_CHAIN_ID,
                key=settings.private_key,
                creds=creds,
                signature_type=settings.signature_type,
                funder=settings.funder_address or None,
            )
        else:
            # Level 0: public data only. No key is even constructed in paper mode.
            self._client = ClobClient(CLOB_HOST, chain_id=POLYGON_CHAIN_ID)
        self._fee_cache: dict[str, int] = {}
        self._neg_risk_cache: dict[str, bool] = {}

    # --- internals -------------------------------------------------------

    async def _call(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - classified and re-raised below
            if _looks_like_challenge(exc):
                raise EdgeChallengeError(str(exc)) from exc
            raise

    # --- market data -----------------------------------------------------

    async def get_book(self, token_id: str) -> OrderBook | None:
        await MARKET_DATA_LIMITER.acquire()
        raw = await self._call(self._client.get_order_book, token_id)
        if raw is None:
            return None
        return OrderBook.from_api(token_id, raw)

    async def get_books(self, token_ids: list[str]) -> dict[str, OrderBook]:
        """Batch book fetch. Falls back to singles if the batch call is unavailable."""
        if not token_ids:
            return {}
        await BATCH_LIMITER.acquire()
        params = [BookParams(token_id=t) for t in token_ids]
        try:
            raws = await self._call(self._client.get_order_books, params)
        except EdgeChallengeError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("clob.batch_books_failed", error=str(exc), count=len(token_ids))
            results = await asyncio.gather(
                *(self.get_book(t) for t in token_ids), return_exceptions=True
            )
            return {
                t: b
                for t, b in zip(token_ids, results, strict=True)
                if isinstance(b, OrderBook)
            }

        books: dict[str, OrderBook] = {}
        for raw in raws or []:
            token_id = raw.get("asset_id") if isinstance(raw, dict) else getattr(raw, "asset_id", None)
            if token_id is None:
                continue
            books[str(token_id)] = OrderBook.from_api(str(token_id), raw)
        return books

    async def get_fee_bps(self, token_id: str) -> int:
        """Per-market taker fee in basis points, cached.

        Fees are not uniform across Polymarket markets and an arb that ignores
        them is not an arb. The SDK reads ``base_fee`` from ``/fee-rate``.
        """
        if token_id in self._fee_cache:
            return self._fee_cache[token_id]
        await MARKET_DATA_LIMITER.acquire()
        try:
            fee = int(await self._call(self._client.get_fee_rate_bps, token_id) or 0)
        except Exception as exc:  # noqa: BLE001
            log.warning("clob.fee_lookup_failed", token_id=token_id, error=str(exc))
            # Unknown fee is treated as the worst plausible fee, never as zero:
            # guessing low here manufactures phantom arbitrage.
            fee = 200
        self._fee_cache[token_id] = fee
        return fee

    async def is_neg_risk(self, token_id: str) -> bool:
        if token_id in self._neg_risk_cache:
            return self._neg_risk_cache[token_id]
        await MARKET_DATA_LIMITER.acquire()
        try:
            flag = bool(await self._call(self._client.get_neg_risk, token_id))
        except Exception as exc:  # noqa: BLE001
            log.warning("clob.neg_risk_lookup_failed", token_id=token_id, error=str(exc))
            flag = False
        self._neg_risk_cache[token_id] = flag
        return flag

    async def server_time(self) -> int:
        """Venue clock. Used to detect local clock drift, which silently breaks
        EIP-712 order signing long before it breaks anything visible."""
        return int(await self._call(self._client.get_server_time))

    # --- trading (live only) --------------------------------------------

    async def place_order(self, order_args: Any, order_type: str = "FOK") -> dict[str, Any]:
        """Sign and post one order.

        ``create_and_post_order`` in the SDK hardcodes GTC, but multi-leg
        arbitrage needs fill-or-kill: a resting leg that fills minutes later,
        after its partner already filled, is the exact exposure the strategy
        exists to avoid. So we build and post in two steps to choose the type.
        """
        if not self._settings.is_live:
            raise RuntimeError("place_order called while in paper mode")
        await ORDER_LIMITER.acquire()
        order = await self._call(self._client.create_order, order_args)
        return await self._call(self._client.post_order, order, order_type)

    async def cancel_order(self, order_id: str) -> Any:
        if not self._settings.is_live:
            return None
        await ORDER_LIMITER.acquire()
        return await self._call(self._client.cancel, order_id)

    async def cancel_all(self) -> Any:
        if not self._settings.is_live:
            return None
        await ORDER_LIMITER.acquire()
        return await self._call(self._client.cancel_all)


_CHALLENGE_MARKERS = (
    "just a moment",
    "cf-chl",
    "cloudflare",
    "attention required",
    "enable javascript and cookies",
    "403 forbidden",
)


def _looks_like_challenge(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _CHALLENGE_MARKERS)
