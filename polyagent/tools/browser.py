"""A browser the agent drives itself.

Many things that decide a prediction market have no API: a resolution source
page, an election board's results table, a court docket, an official
announcement. The agent needs to be able to open one and read it.

Playwright is an optional dependency and imported lazily, so the trading loop
runs on a box with no browser installed. Two guards are not optional:

* **Domain allowlist.** The agent chooses URLs from model output, and model
  output can be influenced by text it read on the last page. An allowlist means
  a prompt injection on some forum cannot redirect it to an internal address.
* **No private networks.** Even an allowlisted hostname is re-checked after DNS
  resolution, because a hostname that resolves into link-local or RFC1918 space
  is the classic SSRF pivot.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

import structlog

log = structlog.get_logger(__name__)

DEFAULT_ALLOWED_DOMAINS = (
    "polymarket.com",
    "gamma-api.polymarket.com",
    "clob.polymarket.com",
    "kalshi.com",
    "elections.ap.org",
    "reuters.com",
    "apnews.com",
    "bbc.co.uk",
    "bbc.com",
    "en.wikipedia.org",
    "federalreserve.gov",
    "bls.gov",
    "sec.gov",
)

MAX_CHARS = 20_000


class BrowserUnavailable(RuntimeError):
    """Playwright is not installed in this environment."""


@dataclass(frozen=True, slots=True)
class PageResult:
    url: str
    title: str
    text: str
    truncated: bool


def _host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def is_allowed(url: str, allowed: tuple[str, ...]) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = _host_of(url)
    if not host:
        return False
    return any(host == d or host.endswith(f".{d}") for d in allowed)


def resolves_to_public_address(host: str) -> bool:
    """Reject hosts that resolve into private, loopback or link-local space."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return False
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    return True


class Browser:
    def __init__(
        self,
        allowed_domains: tuple[str, ...] = DEFAULT_ALLOWED_DOMAINS,
        timeout_ms: int = 20_000,
    ) -> None:
        self.allowed_domains = allowed_domains
        self.timeout_ms = timeout_ms
        self._playwright = None
        self._browser = None

    async def start(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise BrowserUnavailable(
                "playwright is not installed; install the 'browser' extra"
            ) from exc
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=True)

    async def aclose(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None

    async def read(self, url: str) -> PageResult:
        """Open a page and return its visible text."""
        if not is_allowed(url, self.allowed_domains):
            raise PermissionError(f"domain not allowlisted: {_host_of(url) or url}")
        if not resolves_to_public_address(_host_of(url)):
            raise PermissionError(f"host does not resolve to a public address: {_host_of(url)}")
        if self._browser is None:
            await self.start()

        assert self._browser is not None
        page = await self._browser.new_page()
        try:
            await page.goto(url, timeout=self.timeout_ms, wait_until="domcontentloaded")
            title = await page.title()
            text = await page.inner_text("body")
        finally:
            await page.close()

        truncated = len(text) > MAX_CHARS
        log.info("browser.read", url=url, chars=len(text), truncated=truncated)
        return PageResult(url=url, title=title, text=text[:MAX_CHARS], truncated=truncated)
