"""Chooses the executor. One place decides whether real money can move."""

from __future__ import annotations

import structlog

from polyagent.clients.polymarket import PolymarketClient
from polyagent.config import Settings
from polyagent.execution.base import Executor
from polyagent.execution.live import LiveExecutor
from polyagent.execution.paper import PaperExecutor
from polyagent.execution.portfolio import Portfolio

log = structlog.get_logger(__name__)


def build_executor(
    settings: Settings, portfolio: Portfolio, client: PolymarketClient | None
) -> Executor:
    if not settings.is_live:
        log.info("executor.paper", bankroll=settings.starting_bankroll_usd)
        return PaperExecutor(portfolio)
    if client is None:
        raise ValueError("live mode requires a PolymarketClient")
    log.warning("executor.live", msg="LIVE TRADING ENABLED - real funds at risk")
    return LiveExecutor(client, portfolio)
