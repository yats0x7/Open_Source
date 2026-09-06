"""Central configuration.

Everything the agent needs to run is read from the environment (or a .env file)
exactly once, at startup, into a frozen settings object. The one setting that
deserves special attention is ``trading_mode``: it defaults to ``paper`` and
promoting it to ``live`` deliberately takes more than flipping one string.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Polygon mainnet. The CLOB only settles here; there is no testnet worth using
# because the interesting property (real order flow) does not exist on Amoy.
POLYGON_CHAIN_ID = 137

CLOB_HOST = "https://clob.polymarket.com"
GAMMA_HOST = "https://gamma-api.polymarket.com"
DATA_HOST = "https://data-api.polymarket.com"
CLOB_WS = "wss://ws-subscriptions-clob.polymarket.com/ws"


class TradingMode(StrEnum):
    PAPER = "paper"
    LIVE = "live"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="POLYAGENT_", extra="ignore", frozen=True
    )

    # --- mode ------------------------------------------------------------
    trading_mode: TradingMode = TradingMode.PAPER
    live_ack: str = ""
    """Must equal ``I ACCEPT LIVE TRADING RISK`` before live mode will start.

    Two independent settings are required so that neither a stray shell export
    nor a copied .env can put real money at risk on its own.
    """

    # --- capital ---------------------------------------------------------
    starting_bankroll_usd: float = Field(default=500.0, gt=0)
    """Paper bankroll, or the real deposited amount when live."""

    # --- credentials (only needed for live) ------------------------------
    private_key: str = ""
    clob_api_key: str = ""
    clob_api_secret: str = ""
    clob_api_passphrase: str = ""
    funder_address: str = ""
    signature_type: int = 1
    """0 = EOA, 1 = email/magic proxy wallet, 2 = browser wallet proxy."""

    # --- brain -----------------------------------------------------------
    anthropic_api_key: str = ""
    triage_model: str = "claude-haiku-4-5"
    thesis_model: str = "claude-opus-5"
    llm_monthly_budget_usd: float = Field(default=12.0, ge=0)

    # --- control plane ---------------------------------------------------
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # --- costs (the denominator of the die-switch) -----------------------
    infra_monthly_usd: float = Field(default=4.5, ge=0)
    """Amortised daily by the treasury. Hetzner CX22 is ~EUR 3.79/mo."""

    # --- streaming -------------------------------------------------------
    enable_websocket: bool = True
    """Live book stream. Falls back to REST per-token whenever it is stale."""
    ws_stale_after_seconds: float = Field(default=20.0, gt=0)

    # --- scanning --------------------------------------------------------
    scan_interval_seconds: int = Field(default=45, ge=5)
    max_markets_tracked: int = Field(default=400, ge=1)
    min_market_liquidity_usd: float = Field(default=500.0, ge=0)

    # --- risk knobs (see risk/limits.py for how these compose) -----------
    kelly_fraction: float = Field(default=0.25, gt=0, le=1)
    max_position_pct: float = Field(default=0.02, gt=0, le=1)
    max_cluster_pct: float = Field(default=0.06, gt=0, le=1)
    max_deployed_pct: float = Field(default=0.20, gt=0, le=1)
    max_book_depth_pct: float = Field(default=0.10, gt=0, le=1)
    min_edge: float = Field(default=0.04, ge=0)
    """Minimum |model - market| before a forecast trade is considered."""

    # --- forecast targeting (this is the calibration accelerator) ---------
    prefer_short_dated: bool = True
    """Analyse the soonest-resolving markets first.

    The calibration gate needs resolved forecasts, and a forecast only teaches
    you something once its market settles. Prioritising markets that settle in
    hours rather than months is what turns a two-month wait into a few days,
    without lowering the statistical bar at all.
    """

    forecast_max_hours: float = Field(default=72.0, ge=0)
    """Skip markets resolving further out than this. 0 disables the filter.

    Raise it once the categories you care about are calibrated; the short-dated
    restriction is a bootstrapping tool, not a permanent strategy.
    """

    settle_interval_seconds: int = Field(default=600, ge=60)
    """How often to check for resolved markets. Short-dated forecasting is only
    fast if settlement is checked often enough to grade them promptly."""

    # --- treasury --------------------------------------------------------
    grace_period_days: int = Field(default=60, ge=0)
    death_windows: int = Field(default=2, ge=1)
    soft_drawdown_pct: float = Field(default=0.10, gt=0, lt=1)
    hard_drawdown_pct: float = Field(default=0.25, gt=0, lt=1)

    # --- sentiment and reference data ------------------------------------
    alphavantage_api_key: str = ""
    alphavantage_daily_requests: int = Field(default=25, ge=0)
    """Free tier is 25/day, 5/min. A hard provider limit, not a tuning knob."""

    fred_api_key: str = ""
    """Free from the St. Louis Fed. No meaningful daily cap."""

    enable_cross_venue: bool = True
    """Kalshi comparison. Public read, no key, no cost."""
    cross_venue_min_similarity: float = Field(default=0.86, gt=0, le=1)

    enable_x_sentiment: bool = False
    x_monthly_budget_usd: float = Field(default=0.0, ge=0)
    x_api_bearer: str = ""

    # --- paths -----------------------------------------------------------
    data_dir: Path = Path("./var")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "polyagent.db"

    @property
    def is_live(self) -> bool:
        return self.trading_mode is TradingMode.LIVE

    @model_validator(mode="after")
    def _guard_live_mode(self) -> Settings:
        if self.trading_mode is not TradingMode.LIVE:
            return self
        if self.live_ack.strip() != "I ACCEPT LIVE TRADING RISK":
            raise ValueError(
                "trading_mode=live requires POLYAGENT_LIVE_ACK='I ACCEPT LIVE TRADING RISK'. "
                "Live trading moves real funds on an offshore venue; confirm you have "
                "checked that this is lawful for you before enabling it."
            )
        missing = [
            name
            for name in ("private_key", "clob_api_key", "clob_api_secret", "clob_api_passphrase")
            if not getattr(self, name)
        ]
        if missing:
            raise ValueError(f"trading_mode=live is missing credentials: {', '.join(missing)}")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
