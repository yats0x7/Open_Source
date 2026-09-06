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

from polyagent.brain.calibration import CalibrationGate
from polyagent.brain.client import BrainClient, BrainUnavailable, BudgetExhausted
from polyagent.brain.thesis import ThesisBrain
from polyagent.brain.triage import TriageBrain
from polyagent.clients.budget import DailyRequestBudget
from polyagent.clients.fred import FredClient
from polyagent.clients.gamma import GammaClient
from polyagent.clients.kalshi import KalshiClient
from polyagent.clients.polymarket import EdgeChallengeError, PolymarketClient
from polyagent.clients.ws import BookStream
from polyagent.config import Settings, get_settings
from polyagent.control.reports import nightly_report, positions_block, status_line
from polyagent.control.telegram import TelegramControl
from polyagent.data.models import Fill, Market, OrderBook, Outcome, Side
from polyagent.data.store import Store
from polyagent.execution.portfolio import Portfolio
from polyagent.execution.router import build_executor
from polyagent.logging_setup import configure as configure_logging
from polyagent.risk.limits import LimitConfig, LimitEngine
from polyagent.risk.treasury import HealthTier, Treasury
from polyagent.sentiment.alphavantage import AlphaVantageSentiment
from polyagent.strategies.cross_venue import CrossVenueStrategy
from polyagent.strategies.llm_forecast import LLMForecastStrategy
from polyagent.strategies.structural_arb import StructuralArbStrategy
from polyagent.tools.browser import Browser
from polyagent.tools.shell import Shell

log = structlog.get_logger(__name__)

MARKET_REFRESH_SECONDS = 900
HOUSEKEEPING_SECONDS = 300
FORECAST_SECONDS = 3_600
CROSS_VENUE_SECONDS = 1_800
#: Reference data refresh. Alpha Vantage allows 25 requests a day, so this is
#: a scheduled sweep, never per-market polling.
REFERENCE_SECONDS = 21_600  # 6h
#: Deep analyses per forecast cycle. The binding constraint is the LLM budget,
#: not time, so this stays small and the shortlist is worked through gradually.
THESIS_PER_CYCLE = 4
#: Do not pay to re-analyse the same market more often than this.
REANALYSIS_COOLDOWN = 86_400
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

        # Reasoning layer. Everything here is optional: with no API key the
        # agent still runs structural arbitrage, which needs no model at all.
        self.brain = BrainClient(settings, self.treasury)
        self.calibration = CalibrationGate(self.store)
        self.triage = TriageBrain(self.brain, settings.triage_model)
        self.browser = Browser()
        self.shell = Shell(settings.data_dir / "work")
        self.thesis = ThesisBrain(
            self.brain, settings.thesis_model, browser=self.browser, shell=self.shell
        )
        self.forecast = LLMForecastStrategy(
            self.calibration,
            kelly_multiplier=settings.kelly_fraction,
            min_edge=settings.min_edge,
        )

        # Reference data. Kalshi is free and needs no key; FRED needs a free
        # key; Alpha Vantage is capped at 25 requests a day on the free tier.
        self.stream = BookStream(stale_after=settings.ws_stale_after_seconds)
        self.kalshi = KalshiClient()
        self.fred = FredClient(settings.fred_api_key)
        self.sentiment = AlphaVantageSentiment(
            settings.alphavantage_api_key,
            DailyRequestBudget(
                self.store, "alphavantage", settings.alphavantage_daily_requests
            ),
        )
        self.cross_venue = CrossVenueStrategy(
            self.forecast, min_similarity=settings.cross_venue_min_similarity
        )

        self.telegram = TelegramControl(settings.telegram_bot_token, settings.telegram_chat_id)
        self._register_commands()

        self._markets: list[Market] = self.store.open_markets(
            settings.min_market_liquidity_usd, settings.max_markets_tracked
        )
        self._books: dict[str, OrderBook] = {}
        self._fee_bps: dict[str, int] = {}
        self._last_market_refresh = 0.0
        self._last_report_day: str | None = self.store.get_state("last_report_day")
        self._assessments: dict[str, object] = {}
        self._analysed: dict[str, float] = dict(self.store.get_state("analysed_at", {}) or {})
        self._reference: dict[str, str] = dict(self.store.get_state("reference_data", {}) or {})
        self._stopping = asyncio.Event()

        # Counters reset by the daily report.
        self._scanned = 0
        self._signals_found = 0
        self._trades = 0
        self._streamed = 0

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

        @tg.command("stream")
        async def _stream(_: list[str]) -> str:
            stats = self.stream.stats()
            if not self.settings.enable_websocket:
                return "Streaming disabled; books come from REST polling."
            age = stats["age"]
            return (
                f"*Book stream*\n"
                f"connected: `{stats['connected']}`\n"
                f"tracked: `{stats['tracked']}` · reconnects: `{stats['reconnects']}`\n"
                f"last message: `{age if age is not None else 'never'}`s ago\n"
                f"live last scan: `{self._streamed}` books, rest fell back to REST"
            )

        @tg.command("calibration")
        async def _calibration(_: list[str]) -> str:
            return self.calibration.summary()

        @tg.command("help")
        async def _help(_: list[str]) -> str:
            return (
                "*polyagent*\n"
                "`/status` health, equity, runway\n"
                "`/positions` open positions\n"
                "`/report` full daily report\n"
                "`/costs` cost breakdown\n"
                "`/calibration` forecast score vs the market\n"
                "`/stream` book stream health\n"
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

        if self.settings.enable_websocket:
            await self.stream.start([t.token_id for m in markets for t in m.tokens])

    async def _refresh_books(self) -> None:
        """Take live books from the stream; fetch the rest over REST.

        The stream only offers books it can prove are fresh, so this is not a
        preference between two sources -- anything it withholds genuinely needs
        re-fetching. When the socket is healthy that is nothing; when it has
        dropped, this degrades to exactly the old polling behaviour.
        """
        token_ids = [t.token_id for m in self._markets for t in m.tokens]
        if not token_ids:
            return

        books: dict[str, OrderBook] = {}
        if self.settings.enable_websocket:
            books = self.stream.fresh_books(token_ids)

        missing = [t for t in token_ids if t not in books]
        if missing:
            books.update(await self.clob.get_books(missing))

        self._books = books
        self._scanned = len(self._markets)
        self._streamed = len(token_ids) - len(missing)
        for book in books.values():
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

        # Named `candidate`, not `signal`: the stdlib `signal` module is imported
        # at the top of this file for the shutdown handlers.
        for candidate in signals:
            decision = self.limits.evaluate(candidate, self._books, assessment.scale)
            if not decision.approved or decision.signal is None:
                log.debug("scan.signal_rejected", kind=candidate.kind, reason=decision.reason)
                continue
            result = await self.executor.execute(decision.signal, self._books)
            if not result.ok:
                log.info("scan.execution_failed", kind=candidate.kind, reason=result.reason)
                if result.unwound is False and result.fills:
                    await self.telegram.send(
                        f"⚠️ Partial fill left exposure on `{candidate.kind}`: {result.reason}"
                    )
                continue
            self._trades += 1
            await self.telegram.send(
                f"✅ `{candidate.kind}` · {len(result.fills)} legs · "
                f"cost `{result.cost_usd:.2f}` · expected edge "
                f"`{decision.signal.edge_usd:.2f}` USD\n_{candidate.rationale}_"
            )
            # The book we scanned is now stale for anything sharing a leg.
            break

        self.portfolio.snapshot(self._books)

    # --- forecasting -----------------------------------------------------

    def _yes_prices(self) -> dict[str, float]:
        """Best YES ask per market, for triage context."""
        prices: dict[str, float] = {}
        for market in self._markets:
            token = market.token_for(Outcome.YES)
            if token is None:
                continue
            book = self._books.get(token.token_id)
            if book is not None and book.best_ask is not None:
                prices[market.condition_id] = book.best_ask
        return prices

    def _due_for_analysis(self, condition_id: str, now: float) -> bool:
        last = self._analysed.get(condition_id, 0.0)
        return now - last > REANALYSIS_COOLDOWN

    async def _forecast_cycle(self) -> None:
        """Triage everything cheaply, then think hard about a few markets.

        Runs even when drawdown limits block trading: forecasts are how the
        calibration gate accumulates evidence, and that evidence is worth more
        than the small amount of budget it costs. It does not run when the agent
        is dead -- a dead agent spends nothing.
        """
        if not self.brain.enabled or not self._markets:
            return
        assessment = self.treasury.assess(self.portfolio.equity(self._marks()))
        if assessment.tier is HealthTier.DEAD:
            return
        if self.treasury.llm_budget_remaining() <= 0:
            log.info("forecast.budget_exhausted")
            return

        try:
            assessments = await self.triage.assess(self._markets, self._yes_prices())
        except (BudgetExhausted, BrainUnavailable) as exc:
            log.info("forecast.triage_skipped", reason=str(exc))
            return
        self._assessments.update(assessments)

        now = time.time()
        by_id = {m.condition_id: m for m in self._markets}
        shortlist = [
            by_id[cid]
            for cid, a in assessments.items()
            if a.worth_analysis and cid in by_id and self._due_for_analysis(cid, now)
        ]

        # A forecast teaches you nothing until its market settles, so spend the
        # analysis budget where the answer arrives soonest. This is what makes
        # the calibration gate reachable in days rather than months; it lowers
        # no statistical bar, it just stops waiting on year-out elections.
        if self.settings.forecast_max_hours > 0:
            near = [
                m for m in shortlist
                if m.is_short_dated(self.settings.forecast_max_hours, now)
            ]
            skipped = len(shortlist) - len(near)
            shortlist = near
            if skipped:
                log.info("forecast.long_dated_skipped", count=skipped)

        if self.settings.prefer_short_dated:
            # Soonest first, with liquidity breaking ties: a thin market that
            # settles tonight still grades faster than a deep one next year.
            shortlist.sort(
                key=lambda m: (m.hours_to_resolution(now) or float("inf"), -m.liquidity_usd)
            )
        else:
            shortlist.sort(key=lambda m: m.liquidity_usd, reverse=True)

        for market in shortlist[:THESIS_PER_CYCLE]:
            try:
                verdict = await self.thesis.analyse(market, context=self._reference_context())
            except (BudgetExhausted, BrainUnavailable) as exc:
                log.info("forecast.analysis_stopped", reason=str(exc))
                break
            self._analysed[market.condition_id] = time.time()
            self.store.set_state("analysed_at", self._analysed)
            if verdict is None:
                continue

            info = self._assessments.get(market.condition_id)
            category = info.category if info else None
            cluster = info.cluster if info else None
            yes = market.token_for(Outcome.YES)
            yes_book = self._books.get(yes.token_id) if yes else None
            p_market = yes_book.best_ask if yes_book and yes_book.best_ask else 0.5

            # Recorded whether or not it is tradeable: this is the sample the
            # calibration gate will eventually be judged on.
            self.store.record_forecast(
                condition_id=market.condition_id,
                token_id=yes.token_id if yes else "",
                category=category,
                p_model=verdict.probability,
                p_market=p_market,
                model=self.settings.thesis_model,
                rationale=verdict.rationale[:2_000],
            )

            if not assessment.can_trade:
                continue
            signal = self.forecast.build_signal(
                market, verdict, self._books, self.portfolio.starting_bankroll,
                category, cluster, self._fee_bps,
            )
            if signal is None:
                continue
            decision = self.limits.evaluate(signal, self._books, assessment.scale)
            if not decision.approved or decision.signal is None:
                continue
            result = await self.executor.execute(decision.signal, self._books)
            if result.ok:
                self._trades += 1
                await self.telegram.send(
                    f"🧠 `forecast` on _{market.question[:80]}_\n"
                    f"cost `{result.cost_usd:.2f}` · EV `{decision.signal.edge_usd:.2f}` USD\n"
                    f"{signal.rationale[:300]}"
                )

    # --- reference data --------------------------------------------------

    async def _reference_cycle(self) -> None:
        """Refresh macro series and news sentiment on a schedule.

        Deliberately infrequent. Alpha Vantage's free tier is 25 requests a
        day, so this sweeps a handful of broad queries and caches the result
        for the forecaster rather than asking per market.
        """
        context: dict[str, str] = {}

        if self.fred.enabled:
            snapshot = await self.fred.snapshot()
            for name, observation in snapshot.items():
                # The observation date matters as much as the value: monthly
                # series can be six weeks stale by publication.
                context[f"fred:{name}"] = f"{observation.value} (as of {observation.date})"

        if self.sentiment.enabled:
            for label, tickers, topics in (
                ("crypto", "CRYPTO:BTC,CRYPTO:ETH", ""),
                ("macro", "", "economy_macro,financial_markets"),
            ):
                reading = await self.sentiment.read(label, tickers=tickers, topics=topics)
                if reading is not None and reading.is_meaningful:
                    context[f"sentiment:{label}"] = reading.summary()

        if context:
            self._reference = context
            self.store.set_state("reference_data", context)
            log.info("reference.refreshed", entries=len(context))

    def _reference_context(self) -> str:
        if not self._reference:
            return ""
        return "\n".join(f"- {k}: {v}" for k, v in sorted(self._reference.items()))

    # --- cross-venue -----------------------------------------------------

    async def _cross_venue_cycle(self) -> None:
        """Compare Polymarket against Kalshi and act on real disagreements."""
        if not self.settings.enable_cross_venue or not self._markets:
            return
        assessment = self.treasury.assess(self.portfolio.equity(self._marks()))
        if not assessment.can_trade:
            return

        references = await self.kalshi.fetch_open_markets()
        if not references:
            return
        pairs = self.cross_venue.match(self._markets, references)

        for pair in pairs:
            signal = self.cross_venue.build_signal(
                pair, self._books, self.portfolio.starting_bankroll, self._fee_bps
            )
            if signal is None:
                continue
            decision = self.limits.evaluate(signal, self._books, assessment.scale)
            if not decision.approved or decision.signal is None:
                continue
            # Recorded like any other forecast so the cross_venue category
            # accumulates its own calibration record.
            yes = pair.market.token_for(Outcome.YES)
            book = self._books.get(yes.token_id) if yes else None
            self.store.record_forecast(
                condition_id=pair.market.condition_id,
                token_id=yes.token_id if yes else "",
                category="cross_venue",
                p_model=pair.reference_price or 0.5,
                p_market=(book.best_ask if book and book.best_ask else 0.5),
                model=f"kalshi:{pair.reference.ticker}",
                rationale=signal.rationale[:2_000],
            )
            result = await self.executor.execute(decision.signal, self._books)
            if result.ok:
                self._trades += 1
                await self.telegram.send(
                    f"🔀 `cross_venue` on _{pair.market.question[:70]}_\n"
                    f"Kalshi `{pair.reference_price:.3f}` vs Polymarket · "
                    f"cost `{result.cost_usd:.2f}` USD"
                )

    # --- settlement ------------------------------------------------------

    async def _settle_cycle(self) -> None:
        """Realise P&L on resolved markets and score the forecasts they close.

        Without this the treasury never sees a completed trade: equity stays
        marked at stale bids and the die-switch has nothing real to judge.
        """
        held = {p.condition_id for p in self.portfolio.open_positions() if p.condition_id}
        if not held:
            return
        resolved = await self.gamma.fetch_by_condition_ids(sorted(held))
        for condition_id, market in resolved.items():
            winner = market.winning_token
            if winner is None:
                continue
            self.store.resolve_forecasts(condition_id, winner.token_id)
            for position in self.portfolio.open_positions():
                if position.condition_id != condition_id:
                    continue
                payout = 1.0 if position.token_id == winner.token_id else 0.0
                self.portfolio.apply_fill(
                    Fill(position.token_id, Side.SELL, position.shares, payout, 0.0, time.time()),
                    condition_id=condition_id,
                    strategy="settlement",
                    cluster=position.cluster,
                    mode=self.executor.mode,
                )
            log.info("settle.resolved", condition_id=condition_id, winner=winner.outcome)
            await self.telegram.send(
                f"🏁 Settled _{market.question[:80]}_ → *{winner.outcome}*\n"
                f"Realized P&L now `{self.portfolio.realized_pnl():+,.2f}` USD"
            )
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
            asyncio.create_task(
                self._loop(
                    self._settle_cycle, self.settings.settle_interval_seconds, "settle"
                )
            ),
            asyncio.create_task(self._loop(self._forecast_cycle, FORECAST_SECONDS, "forecast")),
            asyncio.create_task(self._loop(self._reference_cycle, REFERENCE_SECONDS, "reference")),
            asyncio.create_task(
                self._loop(self._cross_venue_cycle, CROSS_VENUE_SECONDS, "cross_venue")
            ),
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
        await self.stream.stop()
        await self.gamma.aclose()
        await self.kalshi.aclose()
        await self.fred.aclose()
        await self.sentiment.aclose()
        await self.browser.aclose()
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
    """Entry point. ``polyagent`` runs the agent; ``polyagent preflight`` checks
    the configuration by calling every configured service once."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="polyagent")
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=("run", "preflight"),
        help="run the agent (default), or verify configuration and exit",
    )
    args = parser.parse_args()

    if args.command == "preflight":
        from polyagent.preflight import main as preflight_main

        sys.exit(preflight_main())
    asyncio.run(amain())


if __name__ == "__main__":
    cli()
