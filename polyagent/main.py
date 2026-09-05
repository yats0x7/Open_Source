"""Agent supervisor.

One asyncio process runs three concurrent loops:

* **scan** -- refresh books for tracked markets, run strategies, size, execute;
* **control** -- long-poll Telegram so the agent can be inspected or stopped
  from a phone;
* **housekeeping** -- accrue infrastructure cost, snapshot equity, prune old
  snapshots, and send the daily report.

Everything is restart-safe. Positions, cash, cost history and the death flag all
live in SQLite, so the VM rebooting mid-cycle costs one scan interval and
nothing else.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import time
from datetime import UTC, datetime

import structlog

from polyagent.clients.gamma import GammaClient
from polyagent.clients.polymarket import EdgeChallengeError, PolymarketClient
from polyagent.config import Settings, get_settings
from polyagent.control.reports import nightly_report, positions_block, status_line
from polyagent.control.telegram import TelegramControl
from polyagent.data.models import Market, OrderBook
from polyagent.data.store import Store
from polyagent.execution.portfolio import Portfolio
from polyagent.execution.router import build_executor
from polyagent.logging_setup import configure as configure_logging
from polyagent.risk.limits import LimitConfig, LimitEngine
from polyagent.risk.treasury import HealthTier, Treasury
from polyagent.strategies.structural_arb import StructuralArbStrategy

log = structlog.get_logger(__name__)

MARKET_REFRESH_SECONDS = 900
HOUSEKEEPING_SECONDS = 300
REPORT_HOUR_UTC = 1  # ~06:30 IST
SNAPSHOT_RETENTION_DAYS = 14


class Agent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self.portfolio = Portfolio(self.store, settings.starting_bankroll_usd)
        self.treasury = Treasury(self.store, settings)
        self.clob = PolymarketClient(settings)
        self.gamma = GammaClient()
        self.executor = build_executor(settings, self.portfolio, self.clob)
        self.limits = LimitEngine(
            self.portfolio,
            LimitConfig(
                max_position_pct=settings.max_position_pct,
                max_cluster_pct=settings.max_cluster_pct,
                max_deployed_pct=settings.max_deployed_pct,
                max_book_depth_pct=settings.max_book_depth_pct,
            ),
        )
        self.arb = StructuralArbStrategy()
        self.telegram = TelegramControl(settings.telegram_bot_token, settings.telegram_chat_id)
        self._register_commands()

        self._markets: list[Market] = self.store.open_markets(
            settings.min_market_liquidity_usd, settings.max_markets_tracked
        )
        self._books: dict[str, OrderBook] = {}
        self._fee_bps: dict[str, int] = {}
        self._last_market_refresh = 0.0
        self._last_report_day: str | None = self.store.get_state("last_report_day")
        self._stopping = asyncio.Event()

        # Counters reset by the daily report.
        self._scanned = 0
        self._signals_found = 0
        self._trades = 0

    # --- control commands ------------------------------------------------

    def _register_commands(self) -> None:
        tg = self.telegram

        @tg.command("status")
        async def _status(_: list[str]) -> str:
            assessment = self.treasury.assess(self.portfolio.equity(self._marks()))
            return status_line(assessment, self.settings.trading_mode.value)

        @tg.command("positions")
        async def _positions(_: list[str]) -> str:
            return positions_block(self.portfolio, self._marks())

        @tg.command("report")
        async def _report(_: list[str]) -> str:
            return self._build_report()

        @tg.command("halt")
        async def _halt(args: list[str]) -> str:
            self.treasury.halt(" ".join(args) or "manual")
            return "⏸ Halted. No new positions will be opened. `/resume` to restart."

        @tg.command("resume")
        async def _resume(_: list[str]) -> str:
            if self.treasury.is_dead:
                return "⚰️ Agent is dead, not halted. Use `/revive` if you mean it."
            self.treasury.resume()
            return "▶️ Resumed."

        @tg.command("revive")
        async def _revive(args: list[str]) -> str:
            if not self.treasury.is_dead:
                return "Agent is not dead; nothing to revive."
            if "confirm" not in args:
                return (
                    "This agent shut itself down for failing to cover its costs:\n\n"
                    f"_{self.treasury.death_reason()}_\n\n"
                    "Reviving restarts the grace period without fixing the strategy. "
                    "Send `/revive confirm` if that is what you want."
                )
            self.treasury.revive()
            return "↩️ Revived. Grace period restarted."

        @tg.command("costs")
        async def _costs(_: list[str]) -> str:
            by_cat = self.store.costs_by_category(0.0)
            if not by_cat:
                return "No costs recorded yet."
            lines = ["*Lifetime costs*"]
            for cat, usd in sorted(by_cat.items(), key=lambda kv: -kv[1]):
                lines.append(f"{cat}: `{usd:.2f}` USD")
            lines.append(f"\nDaily burn: `{self.treasury.daily_burn():.3f}` USD")
            return "\n".join(lines)

        @tg.command("help")
        async def _help(_: list[str]) -> str:
            return (
                "*polyagent*\n"
                "`/status` health, equity, runway\n"
                "`/positions` open positions\n"
                "`/report` full daily report\n"
                "`/costs` cost breakdown\n"
                "`/halt` stop opening positions\n"
                "`/resume` undo a halt\n"
                "`/revive` undo a death (needs `confirm`)"
            )

    # --- helpers ---------------------------------------------------------

    def _marks(self) -> dict[str, float]:
        return self.portfolio.marks(self._books)

    def _build_report(self) -> str:
        marks = self._marks()
        assessment = self.treasury.assess(self.portfolio.equity(marks))
        return nightly_report(
            self.portfolio,
            self.treasury,
            assessment,
            marks,
            self.settings.trading_mode.value,
            self._scanned,
            self._signals_found,
            self._trades,
        )

    # --- loops -----------------------------------------------------------

    async def _refresh_markets(self) -> None:
        markets = await self.gamma.fetch_open_markets(
            limit=self.settings.max_markets_tracked,
            min_liquidity=self.settings.min_market_liquidity_usd,
        )
        if not markets:
            log.warning("markets.empty_refresh")
            return
        self.store.upsert_markets(markets)
        self._markets = markets
        self._last_market_refresh = time.time()
        log.info("markets.refreshed", count=len(markets))

    async def _refresh_books(self) -> None:
        token_ids = [t.token_id for m in self._markets for t in m.tokens]
        if not token_ids:
            return
        self._books = await self.clob.get_books(token_ids)
        self._scanned = len(self._markets)
        for book in self._books.values():
            self.store.record_book(book)

    async def _refresh_fees(self) -> None:
        """Fees are effectively static per market, so only new tokens are fetched."""
        unknown = [
            t.token_id
            for m in self._markets
            for t in m.tokens
            if t.token_id not in self._fee_bps
        ]
        for token_id in unknown[:50]:  # spread the cost across cycles
            self._fee_bps[token_id] = await self.clob.get_fee_bps(token_id)

    async def _scan_cycle(self) -> None:
        if time.time() - self._last_market_refresh > MARKET_REFRESH_SECONDS:
            await self._refresh_markets()
        await self._refresh_books()
        await self._refresh_fees()

        marks = self._marks()
        equity = self.portfolio.equity(marks)
        assessment = self.treasury.assess(equity)

        if assessment.tier is HealthTier.DEAD:
            await self._announce_death(assessment)
            return
        if not assessment.can_trade:
            log.info("scan.not_trading", tier=assessment.tier.value, reason=assessment.reason)
            return

        signals = self.arb.scan(self._markets, self._books, self._fee_bps)
        self._signals_found += len(signals)

        for signal in signals:
            decision = self.limits.evaluate(signal, self._books, assessment.scale)
            if not decision.approved or decision.signal is None:
                log.debug("scan.signal_rejected", kind=signal.kind, reason=decision.reason)
                continue
            result = await self.executor.execute(decision.signal, self._books)
            if not result.ok:
                log.info("scan.execution_failed", kind=signal.kind, reason=result.reason)
                if result.unwound is False and result.fills:
                    await self.telegram.send(
                        f"⚠️ Partial fill left exposure on `{signal.kind}`: {result.reason}"
                    )
                continue
            self._trades += 1
            await self.telegram.send(
                f"✅ `{signal.kind}` · {len(result.fills)} legs · "
                f"cost `{result.cost_usd:.2f}` · expected edge "
                f"`{decision.signal.edge_usd:.2f}` USD\n_{signal.rationale}_"
            )
            # The book we scanned is now stale for anything sharing a leg.
            break

        self.portfolio.snapshot(self._books)

    async def _announce_death(self, assessment) -> None:
        if self.store.get_state("death_announced"):
            return
        self.store.set_state("death_announced", True)
        text = "⚰️ *The agent has shut itself down.*\n\n" + self.treasury.post_mortem(assessment)
        await self.telegram.send(text)
        log.error("agent.dead", reason=assessment.reason)

    async def _housekeeping(self) -> None:
        self.treasury.accrue_infra()
        self.portfolio.snapshot(self._books)

        now = datetime.now(UTC)
        today = now.date().isoformat()
        if now.hour >= REPORT_HOUR_UTC and self._last_report_day != today:
            await self.telegram.send(self._build_report())
            self._last_report_day = today
            self.store.set_state("last_report_day", today)
            self._scanned = self._signals_found = self._trades = 0
            removed = self.store.prune_snapshots(SNAPSHOT_RETENTION_DAYS)
            if removed:
                log.info("housekeeping.pruned", rows=removed)

    async def _loop(self, fn, interval: float, name: str) -> None:
        while not self._stopping.is_set():
            try:
                await fn()
            except EdgeChallengeError as exc:
                log.error("loop.edge_challenge", loop=name, error=str(exc))
                await self.telegram.send(
                    "🚧 Polymarket's edge is challenging this IP rather than serving "
                    "the API. This is an egress reputation problem, not a code bug — "
                    "the VM likely needs a different IP."
                )
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("loop.failed", loop=name)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopping.wait(), timeout=interval)

    async def run(self) -> None:
        await self.telegram.send(
            f"🤖 polyagent started in *{self.settings.trading_mode.value}* mode "
            f"with `{self.portfolio.cash:,.2f}` USD cash. `/help` for commands."
        )
        tasks = [
            asyncio.create_task(self._loop(self._scan_cycle, self.settings.scan_interval_seconds, "scan")),
            asyncio.create_task(self._loop(self._housekeeping, HOUSEKEEPING_SECONDS, "housekeeping")),
            asyncio.create_task(self.telegram.poll_forever()),
        ]
        try:
            await self._stopping.wait()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.shutdown()

    async def shutdown(self) -> None:
        log.info("agent.shutdown")
        await self.gamma.aclose()
        await self.telegram.aclose()
        self.store.close()

    def stop(self) -> None:
        self._stopping.set()


async def amain() -> None:
    settings = get_settings()
    configure_logging()
    agent = Agent(settings)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, agent.stop)

    await agent.run()


def cli() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    cli()
