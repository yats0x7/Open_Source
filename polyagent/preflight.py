"""Preflight: prove the configuration actually works before trusting it.

Every client in this agent fails soft. A wrong Alpha Vantage key returns no
articles, a bad FRED key returns an empty series, Telegram logs a warning and
carries on. That is the right behaviour for a process meant to run unattended
for months -- one dead dependency must not take the whole agent down -- but it
makes misconfiguration invisible: a typo looks exactly like a quiet news day.

So this does the opposite. It calls each configured service once, insists on a
real response, and reports plainly. Run it after editing .env and before
deploying; a green board here means the agent's silence later is real silence,
not a broken key.

Two things it deliberately does *not* do: it never places an order, and it never
touches a private key. It is safe to run against a live-mode config.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from polyagent.brain.client import BrainClient
from polyagent.clients.budget import DailyRequestBudget
from polyagent.clients.fred import SERIES, FredClient
from polyagent.clients.gamma import GammaClient
from polyagent.clients.kalshi import KalshiClient
from polyagent.clients.polymarket import EdgeChallengeError, PolymarketClient
from polyagent.config import Settings
from polyagent.control.telegram import TelegramControl
from polyagent.data.store import Store
from polyagent.risk.treasury import Treasury
from polyagent.sentiment.alphavantage import AlphaVantageSentiment

OK = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    #: True when the agent cannot trade at all without this.
    required: bool = False
    notes: list[str] = field(default_factory=list)


async def _guard(name: str, required: bool, coro) -> Check:
    """Run one probe, converting any failure into a reportable result."""
    try:
        detail, notes = await coro
        return Check(name, OK, detail, required, notes)
    except EdgeChallengeError as exc:
        return Check(
            name, FAIL,
            "Cloudflare challenged this IP instead of serving the API",
            required,
            [
                "This is egress reputation, not a bad key.",
                "Datacenter ranges get this; try a different VM or provider.",
                f"({exc})".replace("\n", " ")[:120],
            ],
        )
    except Exception as exc:  # noqa: BLE001 - every failure is a finding
        return Check(name, FAIL, f"{type(exc).__name__}: {exc}"[:200], required)


# --- individual probes ----------------------------------------------------


async def _check_gamma(settings: Settings) -> tuple[str, list[str]]:
    client = GammaClient()
    try:
        markets = await client.fetch_open_markets(limit=3, min_liquidity=0)
        if not markets:
            raise RuntimeError("reachable but returned no open markets")
        return f"{len(markets)} markets, e.g. {markets[0].question[:60]!r}", []
    finally:
        await client.aclose()


async def _check_clob(settings: Settings) -> tuple[str, list[str]]:
    client = PolymarketClient(settings)
    gamma = GammaClient()
    try:
        markets = await gamma.fetch_open_markets(limit=1, min_liquidity=0)
        if not markets:
            raise RuntimeError("no market to price")
        token = markets[0].tokens[0]
        book = await client.get_book(token.token_id)
        if book is None or book.is_empty:
            return "reachable, but that market has an empty book", ["Not an error."]
        fee = await client.get_fee_bps(token.token_id)
        return f"book bid {book.best_bid} / ask {book.best_ask}, fee {fee}bps", []
    finally:
        await gamma.aclose()


async def _check_kalshi(settings: Settings) -> tuple[str, list[str]]:
    client = KalshiClient()
    try:
        markets = await client.fetch_open_markets(limit=5, raise_on_error=True)
        if not markets:
            raise RuntimeError("reachable but returned no markets")
        return f"{len(markets)} markets, e.g. {markets[0].ticker}", []
    finally:
        await client.aclose()


async def _check_fred(settings: Settings) -> tuple[str, list[str]]:
    client = FredClient(settings.fred_api_key)
    try:
        observation = await client.latest(SERIES["fed_funds"], raise_on_error=True)
        if observation is None:
            raise RuntimeError("no observation returned - check the key is valid")
        return f"fed funds {observation.value} as of {observation.date}", []
    finally:
        await client.aclose()


async def _check_alphavantage(settings: Settings, store: Store) -> tuple[str, list[str]]:
    budget = DailyRequestBudget(store, "alphavantage", settings.alphavantage_daily_requests)
    source = AlphaVantageSentiment(settings.alphavantage_api_key, budget)
    try:
        reading = await source.read("preflight", topics="financial_markets")
        if reading is None:
            raise RuntimeError(
                "no reading - an invalid key, an exhausted quota, or throttling "
                "(Alpha Vantage returns HTTP 200 with an 'Information' key for all three)"
            )
        return (
            reading.summary(),
            [f"Used 1 request; {budget.remaining()} of "
             f"{settings.alphavantage_daily_requests} left today."],
        )
    finally:
        await source.aclose()


async def _check_anthropic(settings: Settings, store: Store) -> tuple[str, list[str]]:
    treasury = Treasury(store, settings)
    brain = BrainClient(settings, treasury)
    before = treasury.llm_spend_this_month()
    response = await brain.create(
        model=settings.triage_model,
        purpose="preflight",
        max_tokens=16,
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
    )
    spent = treasury.llm_spend_this_month() - before
    return (
        f"{settings.triage_model} responded, stop_reason={response.stop_reason}",
        [f"Cost ${spent:.6f}. Monthly budget left: "
         f"${treasury.llm_budget_remaining():.2f}."],
    )


async def _check_telegram(settings: Settings) -> tuple[str, list[str]]:
    control = TelegramControl(settings.telegram_bot_token, settings.telegram_chat_id)
    try:
        me = await control.get_me()
        username = me.get("username", "?")
        await control.send("✅ polyagent preflight: this chat is wired up correctly.")
        return (
            f"bot @{username}, test message sent",
            ["If no message arrived, the chat id is wrong - open a chat with the "
             "bot and press Start first."],
        )
    finally:
        await control.aclose()


# --- runner ---------------------------------------------------------------


async def run_preflight(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    store = Store(settings.db_path)

    try:
        # Local state first: no point probing the network if we cannot persist.
        checks.append(
            Check(
                "config",
                OK,
                f"mode={settings.trading_mode.value}, "
                f"bankroll=${settings.starting_bankroll_usd:,.2f}, "
                f"data={settings.data_dir}",
                required=True,
                notes=(
                    []
                    if not settings.is_live
                    else ["LIVE MODE: real funds will move once this agent runs."]
                ),
            )
        )
        store.set_state("preflight_at", time.time())
        checks.append(
            Check("database", OK, f"{settings.db_path} writable", required=True)
        )

        checks.append(await _guard("polymarket gamma", True, _check_gamma(settings)))
        checks.append(await _guard("polymarket clob", True, _check_clob(settings)))

        if settings.enable_cross_venue:
            checks.append(await _guard("kalshi", False, _check_kalshi(settings)))
        else:
            checks.append(Check("kalshi", SKIP, "cross-venue disabled"))

        if settings.fred_api_key:
            checks.append(await _guard("fred", False, _check_fred(settings)))
        else:
            checks.append(
                Check("fred", SKIP, "no key - macro series unavailable to the forecaster")
            )

        if settings.alphavantage_api_key:
            checks.append(
                await _guard("alpha vantage", False, _check_alphavantage(settings, store))
            )
        else:
            checks.append(Check("alpha vantage", SKIP, "no key - news sentiment disabled"))

        if settings.anthropic_api_key:
            checks.append(
                await _guard("anthropic", False, _check_anthropic(settings, store))
            )
        else:
            checks.append(
                Check(
                    "anthropic", SKIP,
                    "no key - triage, forecasting and cross-venue are all dormant; "
                    "structural arbitrage still runs",
                )
            )

        if settings.telegram_bot_token and settings.telegram_chat_id:
            checks.append(await _guard("telegram", False, _check_telegram(settings)))
        else:
            checks.append(
                Check(
                    "telegram", SKIP,
                    "not configured - you will have no visibility and no /halt",
                )
            )
    finally:
        store.close()

    return checks


def render(checks: list[Check]) -> str:
    icons = {OK: "✅", FAIL: "❌", SKIP: "⏭️ "}
    width = max(len(c.name) for c in checks)
    lines = ["", "polyagent preflight", "=" * 60]
    for check in checks:
        lines.append(f"{icons[check.status]} {check.name.ljust(width)}  {check.detail}")
        for note in check.notes:
            lines.append(f"{' ' * (width + 5)}{note}")
    lines.append("=" * 60)

    failed_required = [c for c in checks if c.status == FAIL and c.required]
    failed_optional = [c for c in checks if c.status == FAIL and not c.required]
    skipped = [c for c in checks if c.status == SKIP]

    if failed_required:
        lines.append(
            f"BLOCKED: {', '.join(c.name for c in failed_required)} must work before "
            f"the agent can trade anything."
        )
    elif failed_optional:
        lines.append(
            f"USABLE, DEGRADED: {', '.join(c.name for c in failed_optional)} failed. "
            f"The agent will run without them and will not tell you again."
        )
    else:
        lines.append("All configured services responded.")
    if skipped:
        lines.append(f"Not configured: {', '.join(c.name for c in skipped)}.")
    lines.append("")
    return "\n".join(lines)


def exit_code(checks: list[Check]) -> int:
    if any(c.status == FAIL and c.required for c in checks):
        return 2
    if any(c.status == FAIL for c in checks):
        return 1
    return 0


async def amain(settings: Settings) -> int:
    checks = await run_preflight(settings)
    print(render(checks))
    return exit_code(checks)


def main() -> int:
    from polyagent.config import get_settings
    from polyagent.logging_setup import configure

    configure(level="WARNING")  # keep the board readable
    return asyncio.run(amain(get_settings()))
