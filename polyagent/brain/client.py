"""Budget-enforcing wrapper around the Anthropic client.

Every call is priced from ``response.usage`` and booked to the treasury before
the result is returned, and the monthly budget is checked before the call is
made. An agent whose whole purpose is to out-earn its costs must not be able to
think its way past its own spending limit.
"""

from __future__ import annotations

from typing import Any

import structlog

from polyagent.brain.pricing import cost_usd
from polyagent.config import Settings
from polyagent.risk.treasury import Treasury

log = structlog.get_logger(__name__)


class BudgetExhausted(RuntimeError):
    """The monthly LLM budget is spent. Reasoning stops until it resets."""


class BrainUnavailable(RuntimeError):
    """No API key configured, so the reasoning layer is switched off."""


class BrainClient:
    def __init__(self, settings: Settings, treasury: Treasury) -> None:
        self._settings = settings
        self._treasury = treasury
        self._client: Any | None = None
        self.enabled = bool(settings.anthropic_api_key)

    def _ensure(self) -> Any:
        if not self.enabled:
            raise BrainUnavailable("POLYAGENT_ANTHROPIC_API_KEY is not set")
        if self._client is None:
            import anthropic

            self._client = anthropic.AsyncAnthropic(api_key=self._settings.anthropic_api_key)
        return self._client

    async def create(self, *, model: str, purpose: str, **kwargs: Any) -> Any:
        """One Messages API call, priced and booked."""
        client = self._ensure()
        remaining = self._treasury.llm_budget_remaining()
        if remaining <= 0:
            raise BudgetExhausted(
                f"monthly LLM budget of {self._settings.llm_monthly_budget_usd:.2f} USD is spent"
            )

        response = await client.messages.create(model=model, **kwargs)
        spend = cost_usd(model, getattr(response, "usage", None))
        self._treasury.record_llm_spend(spend, f"{purpose}:{model}")
        log.info(
            "brain.call",
            purpose=purpose,
            model=model,
            usd=round(spend, 5),
            budget_left=round(remaining - spend, 4),
        )
        return response


def text_of(response: Any) -> str:
    """Concatenate the text blocks of a response, ignoring thinking and tool use."""
    parts = [
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    return "".join(parts).strip()
