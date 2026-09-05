"""Token cost accounting.

The treasury needs real dollars, not token counts, so every API response is
priced from ``response.usage`` and booked immediately. Rates are per million
tokens, from the Claude API pricing table.
"""

from __future__ import annotations

from typing import Any

#: model -> (input $/MTok, output $/MTok)
RATES: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
}

#: Cache reads bill at ~0.1x the input rate, cache writes at ~1.25x.
CACHE_READ_MULTIPLIER = 0.10
CACHE_WRITE_MULTIPLIER = 1.25

#: Used when a model is not in the table, so an unknown model can never be
#: mistaken for a free one.
FALLBACK_RATE = (5.00, 25.00)


def _get(usage: Any, name: str) -> int:
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return int(value or 0)


def cost_usd(model: str, usage: Any) -> float:
    """Dollar cost of one API call from its reported usage."""
    if usage is None:
        return 0.0
    rate_in, rate_out = RATES.get(model, FALLBACK_RATE)
    million = 1_000_000.0
    total = _get(usage, "input_tokens") * rate_in / million
    total += _get(usage, "output_tokens") * rate_out / million
    total += _get(usage, "cache_read_input_tokens") * rate_in * CACHE_READ_MULTIPLIER / million
    total += (
        _get(usage, "cache_creation_input_tokens") * rate_in * CACHE_WRITE_MULTIPLIER / million
    )
    return total
