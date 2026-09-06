"""Thesis: deep analysis of one shortlisted market.

This is the only place the expensive model runs, and the only place the agent
uses its own browser and terminal. It gets server-side web search plus the two
local tools, works the question, and then produces a probability.

Two design choices worth stating:

* **The tool loop and the verdict are separate calls.** The research turn is
  free-form; a second, short call with a strict schema extracts the number.
  Asking one call to both use tools and honour an output schema is a way to get
  neither reliably.
* **The market price is withheld during research.** Anchoring on the price is
  exactly the failure that makes a forecasting agent worthless -- it produces a
  number a hair away from the market, which never clears the edge threshold and
  never adds information. The price only enters afterwards, when the edge is
  computed.

Whatever this returns is *still* not tradeable until the calibration gate says
the category has beaten the market over a real sample.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import structlog

from polyagent.brain.client import BrainClient, text_of
from polyagent.data.models import Market
from polyagent.tools.browser import Browser, BrowserUnavailable
from polyagent.tools.shell import Shell

log = structlog.get_logger(__name__)

MAX_TOOL_ROUNDS = 8

SYSTEM = """You are a forecaster. Given a prediction-market question, research it
and reach a calibrated probability.

You have web search, a browser for pages worth reading in full, and a restricted
shell for arithmetic over files you have saved.

Work like a forecaster, not a pundit:
- Start from a base rate before looking at the specifics.
- Identify what would have to be true for each side, and check the cheapest of
  those first.
- Weight primary sources (official results, filings, statements) over commentary.
- Note the resolution criteria precisely. Many apparent mispricings are just a
  misreading of what the market actually settles on.
- Say what would change your mind.

You will not be shown the market price. Reach your own number."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "key_factors": {"type": "array", "items": {"type": "string"}},
        "resolution_risk": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": [
        "probability", "confidence", "key_factors", "resolution_risk", "rationale",
    ],
    "additionalProperties": False,
}

BROWSER_TOOL = {
    "name": "browser_read",
    "description": (
        "Open a URL in a headless browser and return the page's visible text. "
        "Only allowlisted domains are reachable."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "Absolute http(s) URL"}},
        "required": ["url"],
        "additionalProperties": False,
    },
}

SHELL_TOOL = {
    "name": "shell",
    "description": (
        "Run one allowlisted command in a sandboxed working directory. No pipes, "
        "redirection or shell operators: arguments are passed literally."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
        "additionalProperties": False,
    },
}

WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 6}


@dataclass(frozen=True, slots=True)
class Verdict:
    probability: float
    confidence: float
    key_factors: tuple[str, ...]
    resolution_risk: str
    rationale: str

    def edge_against(self, market_price: float) -> float:
        """Signed edge on the YES side. Negative means NO looks cheap."""
        return self.probability - market_price


class ThesisBrain:
    def __init__(
        self,
        client: BrainClient,
        model: str,
        browser: Browser | None = None,
        shell: Shell | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._browser = browser
        self._shell = shell

    def _tools(self) -> list[dict]:
        tools: list[dict] = [WEB_SEARCH_TOOL]
        if self._browser is not None:
            tools.append(BROWSER_TOOL)
        if self._shell is not None:
            tools.append(SHELL_TOOL)
        return tools

    async def _run_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Execute one local tool. Returns (result text, is_error)."""
        try:
            if name == "browser_read" and self._browser is not None:
                page = await self._browser.read(str(args.get("url", "")))
                suffix = "\n\n[truncated]" if page.truncated else ""
                return f"# {page.title}\n{page.text}{suffix}", False
            if name == "shell" and self._shell is not None:
                result = await self._shell.run(str(args.get("command", "")))
                body = result.stdout or "(no output)"
                if result.stderr:
                    body += f"\n[stderr] {result.stderr}"
                if result.timed_out:
                    body += "\n[timed out]"
                return body, result.exit_code != 0
            return f"tool {name} is not available", True
        except (PermissionError, ValueError, BrowserUnavailable) as exc:
            # Refusals are fed back as tool errors, not raised: the model should
            # see that a URL or command was rejected and choose another route.
            return f"refused: {exc}", True
        except Exception as exc:  # noqa: BLE001
            log.warning("thesis.tool_failed", tool=name, error=str(exc))
            return f"failed: {exc}", True

    async def analyse(self, market: Market, context: str = "") -> Verdict | None:
        question = (
            f"Question: {market.question}\n"
            f"Resolves: {market.end_date or 'unspecified'}\n"
            f"Outcomes: {', '.join(t.outcome for t in market.tokens)}"
        )
        if context:
            # Reference data the agent already holds -- macro prints, news
            # sentiment. Supplied so the model does not spend a web search
            # rediscovering a number that is already on disk. Still no market
            # price: that omission is the point.
            question += f"\n\nReference data already gathered:\n{context}"
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]

        for _round in range(MAX_TOOL_ROUNDS):
            response = await self._client.create(
                model=self._model,
                purpose="thesis",
                max_tokens=16_000,
                system=SYSTEM,
                messages=messages,
                tools=self._tools(),
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
            )

            if response.stop_reason == "refusal":
                log.warning("thesis.refused", condition_id=market.condition_id)
                return None

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                # Server tool needs another round trip; resume with no new input.
                continue
            if response.stop_reason != "tool_use":
                break

            calls = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            local = [c for c in calls if c.name in ("browser_read", "shell")]
            if not local:
                break

            results = []
            for call in local:
                text, is_error = await self._run_tool(call.name, dict(call.input or {}))
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": text,
                        "is_error": is_error,
                    }
                )
            # All results for one assistant turn go back in a single user message.
            messages.append({"role": "user", "content": results})
        else:
            log.info("thesis.tool_rounds_exhausted", condition_id=market.condition_id)

        return await self._extract(messages, market)

    async def _extract(self, messages: list[dict], market: Market) -> Verdict | None:
        """Second, cheap call: turn the research into a schema-valid number."""
        response = await self._client.create(
            model=self._model,
            purpose="thesis_verdict",
            max_tokens=4_000,
            system=SYSTEM,
            messages=[
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Give your final probability for YES, as JSON matching the "
                        "required schema. Confidence is how much weight you would "
                        "put on this estimate, not the probability itself."
                    ),
                },
            ],
            output_config={"format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        )
        try:
            data = json.loads(text_of(response))
        except json.JSONDecodeError:
            log.warning("thesis.unparseable_verdict", condition_id=market.condition_id)
            return None
        try:
            return Verdict(
                probability=float(data["probability"]),
                confidence=float(data["confidence"]),
                key_factors=tuple(str(f) for f in data.get("key_factors", [])),
                resolution_risk=str(data.get("resolution_risk", "")),
                rationale=str(data.get("rationale", "")),
            )
        except (KeyError, TypeError, ValueError):
            log.warning("thesis.malformed_verdict", condition_id=market.condition_id)
            return None
