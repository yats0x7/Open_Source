"""Execution interface shared by the paper and live paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from polyagent.data.models import Fill, OrderBook
from polyagent.strategies.base import Signal


@dataclass
class ExecutionResult:
    signal: Signal
    ok: bool
    fills: list[Fill] = field(default_factory=list)
    reason: str = ""
    unwound: bool = False
    """True when some legs filled, the rest failed, and we exited the remainder."""

    @property
    def cost_usd(self) -> float:
        return sum(f.notional + f.fee_usd for f in self.fills if f.side.value == "BUY")


class Executor(Protocol):
    mode: str

    async def execute(self, signal: Signal, books: dict[str, OrderBook]) -> ExecutionResult: ...
