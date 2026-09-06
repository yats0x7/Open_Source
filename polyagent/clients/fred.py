"""FRED client: macroeconomic series from the St. Louis Fed.

A meaningful share of Polymarket questions resolve on a published number --
"will CPI come in above 3%", "will the Fed cut by March", "will unemployment
print below 4%". For those the agent should be reading the series, not forming
an opinion about it. FRED is free, has no meaningful daily cap, and is the
primary source rather than a commentary layer.

Note the release-lag trap: FRED serves the *published* series, so the latest
observation for a monthly series can be six weeks old. Anything reasoning about
"the next print" must look at the observation date, not assume the newest value
is current. :meth:`latest` returns the date alongside the value for exactly
that reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
import structlog

log = structlog.get_logger(__name__)

FRED_HOST = "https://api.stlouisfed.org"

#: Series that map onto recurring prediction-market questions.
SERIES = {
    "cpi": "CPIAUCSL",           # CPI, all urban consumers
    "core_cpi": "CPILFESL",      # CPI less food and energy
    "fed_funds": "DFF",          # effective federal funds rate, daily
    "unemployment": "UNRATE",
    "payrolls": "PAYEMS",        # total nonfarm
    "treasury_10y": "DGS10",
    "treasury_2y": "DGS2",
    "gdp": "GDPC1",
    "recession_prob": "RECPROUSM156N",
}


@dataclass(frozen=True, slots=True)
class Observation:
    date: str
    value: float


class FredClient:
    def __init__(self, api_key: str, host: str = FRED_HOST, timeout: float = 20.0) -> None:
        self.enabled = bool(api_key)
        self._api_key = api_key
        self._client = httpx.AsyncClient(base_url=host, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def observations(
        self, series_id: str, limit: int = 24, raise_on_error: bool = False
    ) -> list[Observation]:
        """Most recent observations, newest first.

        Empty on failure by default, so a FRED outage degrades the forecaster's
        context rather than stopping the agent. ``raise_on_error`` is for
        preflight: there, "empty" and "your key is wrong" must not look alike.
        """
        if not self.enabled:
            return []
        params = {
            "series_id": series_id,
            "api_key": self._api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": limit,
        }
        try:
            resp = await self._client.get("/fred/series/observations", params=params)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("fred.fetch_failed", series_id=series_id, error=str(exc))
            if raise_on_error:
                raise
            return []

        out: list[Observation] = []
        for row in payload.get("observations", []):
            raw = row.get("value")
            # FRED encodes a missing observation as "."; it is not zero.
            if raw in (None, "", "."):
                continue
            try:
                out.append(Observation(date=str(row.get("date", "")), value=float(raw)))
            except (TypeError, ValueError):
                continue
        return out

    async def latest(
        self, series_id: str, raise_on_error: bool = False
    ) -> Observation | None:
        obs = await self.observations(series_id, limit=1, raise_on_error=raise_on_error)
        return obs[0] if obs else None

    async def snapshot(self) -> dict[str, Observation]:
        """One reading per tracked series, for the forecaster's context."""
        out: dict[str, Observation] = {}
        for name, series_id in SERIES.items():
            observation = await self.latest(series_id)
            if observation is not None:
                out[name] = observation
        log.info("fred.snapshot", series=len(out))
        return out
