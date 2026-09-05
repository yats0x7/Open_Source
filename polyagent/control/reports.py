"""Report rendering for the control plane."""

from __future__ import annotations

from polyagent.execution.portfolio import Portfolio
from polyagent.risk.treasury import HealthAssessment, HealthTier, Treasury

TIER_ICON = {
    HealthTier.HEALTHY: "🟢",
    HealthTier.SOFT_DRAWDOWN: "🟡",
    HealthTier.HARD_DRAWDOWN: "🔴",
    HealthTier.DEAD: "⚰️",
    HealthTier.HALTED: "⏸",
}


def _runway(days: float) -> str:
    if days == float("inf"):
        return "unbounded (no measured burn)"
    if days > 3650:
        return "10y+"
    return f"{days:.0f}d"


def status_line(assessment: HealthAssessment, mode: str) -> str:
    icon = TIER_ICON.get(assessment.tier, "")
    return (
        f"{icon} *{assessment.tier.value}* ({mode})\n"
        f"Equity: `{assessment.equity:,.2f}` USD "
        f"(start `{assessment.starting_equity:,.2f}`, dd `{assessment.drawdown_pct:.1%}`)\n"
        f"Burn: `{assessment.daily_burn:.3f}`/day · Runway: `{_runway(assessment.runway_days)}`\n"
        f"Age: `{assessment.age_days:.0f}`d · {assessment.reason}"
    )


def positions_block(portfolio: Portfolio, marks: dict[str, float]) -> str:
    open_positions = portfolio.open_positions()
    if not open_positions:
        return "_No open positions._"
    lines = ["*Open positions*"]
    for pos in sorted(open_positions, key=lambda p: -p.cost_basis):
        mark = marks.get(pos.token_id, 0.0)
        pnl = pos.unrealized_pnl(mark)
        lines.append(
            f"`{pos.token_id[:10]}…` {pos.shares:,.1f}sh @ `{pos.avg_price:.3f}` "
            f"→ `{mark:.3f}` ({pnl:+.2f})  _{pos.strategy}_"
        )
    return "\n".join(lines)


def nightly_report(
    portfolio: Portfolio,
    treasury: Treasury,
    assessment: HealthAssessment,
    marks: dict[str, float],
    mode: str,
    scanned: int,
    signals_found: int,
    trades_executed: int,
) -> str:
    """The one message worth waking up to."""
    window = assessment.windows[0] if assessment.windows else None
    parts = [
        "*Daily report*",
        status_line(assessment, mode),
        "",
        f"Realized P&L: `{portfolio.realized_pnl():+,.2f}` · "
        f"Unrealized: `{portfolio.unrealized_pnl(marks):+,.2f}`",
        f"Cash: `{portfolio.cash:,.2f}` · Deployed: `{portfolio.deployed_usd():,.2f}`",
        f"Today: scanned `{scanned}` markets, `{signals_found}` signals, "
        f"`{trades_executed}` trades",
    ]
    if window is not None and window.complete:
        verdict = "covering costs" if window.net >= 0 else "NOT covering costs"
        parts.append(
            f"30d: trading `{window.trading_pnl:+.2f}` − cost `{window.cost:.2f}` = "
            f"`{window.net:+.2f}` ({verdict})"
        )
    else:
        parts.append("30d: not enough history yet")

    budget = treasury.llm_budget_remaining()
    parts.append(f"LLM budget left this month: `{budget:.2f}` USD")
    parts.append("")
    parts.append(positions_block(portfolio, marks))
    return "\n".join(parts)
