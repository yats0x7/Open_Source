"""Triage: cheap first pass over every open market.

Deep analysis costs real money, and most markets do not deserve any. Haiku
reads a compact listing and answers one question per market: is this worth
paying Opus to think about? It also assigns a category (which the calibration
gate scores against) and a correlation cluster (which the risk limits use to
stop the agent from taking the same bet ten times in different clothes).

Cost discipline is the point. At Haiku rates a few hundred markets in one call
costs a fraction of a cent; the same markets sent to Opus individually would
exhaust a month's budget in an afternoon.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import structlog

from polyagent.brain.client import BrainClient, text_of
from polyagent.data.models import Market

log = structlog.get_logger(__name__)

BATCH_SIZE = 60

SYSTEM = """You triage prediction markets for a trading agent.

For each market decide whether a careful analyst, given news and web access,
could plausibly reach a probability that differs materially from the current
market price. Be strict: the market price is usually right, and saying "yes"
costs real money in downstream analysis.

Answer no when the market is essentially a coin flip with no resolvable
information edge, when it resolves on something unknowable, when it is near
0.02 or 0.98 (little room to be usefully wrong), or when it turns on private
information nobody outside the situation has.

Prefer questions that resolve soon. A question settling in hours is worth more
to us than an equally good one settling next year, because a forecast only
teaches us anything once it has been graded.

Also assign:
- category: a stable, coarse label for scoring calibration over time
  (politics, economics, crypto, sports, tech, geopolitics, entertainment, other)
- cluster: an identifier shared by markets whose outcomes are correlated, so
  positions in them are not treated as independent bets. Use the underlying
  driver, not the wording -- every market about one election belongs to one
  cluster."""

SCHEMA = {
    "type": "object",
    "properties": {
        "assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "condition_id": {"type": "string"},
                    "worth_analysis": {"type": "boolean"},
                    "category": {
                        "type": "string",
                        "enum": [
                            "politics", "economics", "crypto", "sports",
                            "tech", "geopolitics", "entertainment", "other",
                        ],
                    },
                    "cluster": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["condition_id", "worth_analysis", "category", "cluster", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["assessments"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Assessment:
    condition_id: str
    worth_analysis: bool
    category: str
    cluster: str
    reason: str


def _describe(market: Market, price: float | None) -> dict:
    return {
        "condition_id": market.condition_id,
        "question": market.question[:300],
        "price": round(price, 4) if price is not None else None,
        "ends": market.end_date,
        "liquidity_usd": round(market.liquidity_usd),
    }


class TriageBrain:
    def __init__(self, client: BrainClient, model: str) -> None:
        self._client = client
        self._model = model

    async def assess(
        self, markets: list[Market], prices: dict[str, float]
    ) -> dict[str, Assessment]:
        """Triage markets in batches. Returns assessments keyed by condition id."""
        out: dict[str, Assessment] = {}
        for start in range(0, len(markets), BATCH_SIZE):
            batch = markets[start : start + BATCH_SIZE]
            payload = [_describe(m, prices.get(m.condition_id)) for m in batch]
            response = await self._client.create(
                model=self._model,
                purpose="triage",
                max_tokens=8_000,
                system=SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": "Triage these markets:\n"
                        + json.dumps(payload, separators=(",", ":")),
                    }
                ],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            )
            try:
                parsed = json.loads(text_of(response))
            except json.JSONDecodeError:
                log.warning("triage.unparseable_response", batch=start // BATCH_SIZE)
                continue
            for item in parsed.get("assessments", []):
                try:
                    assessment = Assessment(
                        condition_id=str(item["condition_id"]),
                        worth_analysis=bool(item["worth_analysis"]),
                        category=str(item["category"]),
                        cluster=str(item["cluster"]),
                        reason=str(item.get("reason", "")),
                    )
                except (KeyError, TypeError):
                    continue
                out[assessment.condition_id] = assessment

        shortlisted = sum(1 for a in out.values() if a.worth_analysis)
        log.info("triage.done", assessed=len(out), shortlisted=shortlisted)
        return out
