"""SQLite persistence.

One file, WAL mode, synchronous API. The data volume here is small (hundreds of
markets, thousands of book snapshots per day) and a single process owns it, so
anything heavier than SQLite would be operational cost with no return. Callers
on the async path wrap these in ``asyncio.to_thread``.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from polyagent.data.models import Fill, Market, OrderBook, Position, Side, Token

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    condition_id TEXT PRIMARY KEY,
    question     TEXT NOT NULL,
    tokens_json  TEXT NOT NULL,
    neg_risk     INTEGER NOT NULL DEFAULT 0,
    event_id     TEXT,
    slug         TEXT,
    end_date     TEXT,
    liquidity    REAL NOT NULL DEFAULT 0,
    volume       REAL NOT NULL DEFAULT 0,
    category     TEXT,
    active       INTEGER NOT NULL DEFAULT 1,
    closed       INTEGER NOT NULL DEFAULT 0,
    fee_bps      INTEGER NOT NULL DEFAULT 0,
    updated_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_markets_event ON markets(event_id);
CREATE INDEX IF NOT EXISTS idx_markets_open ON markets(active, closed);

CREATE TABLE IF NOT EXISTS book_snapshots (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    token_id  TEXT NOT NULL,
    ts        REAL NOT NULL,
    bids_json TEXT NOT NULL,
    asks_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snap_token_ts ON book_snapshots(token_id, ts);

CREATE TABLE IF NOT EXISTS fills (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    token_id     TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    side         TEXT NOT NULL,
    shares       REAL NOT NULL,
    price        REAL NOT NULL,
    fee_usd      REAL NOT NULL DEFAULT 0,
    strategy     TEXT NOT NULL DEFAULT 'unknown',
    mode         TEXT NOT NULL DEFAULT 'paper',
    order_ref    TEXT
);
CREATE INDEX IF NOT EXISTS idx_fills_ts ON fills(ts);

CREATE TABLE IF NOT EXISTS positions (
    token_id     TEXT PRIMARY KEY,
    condition_id TEXT NOT NULL,
    shares       REAL NOT NULL DEFAULT 0,
    cost_basis   REAL NOT NULL DEFAULT 0,
    realized_pnl REAL NOT NULL DEFAULT 0,
    cluster      TEXT,
    strategy     TEXT NOT NULL DEFAULT 'unknown',
    updated_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS costs (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    category TEXT NOT NULL,
    usd      REAL NOT NULL,
    detail   TEXT
);
CREATE INDEX IF NOT EXISTS idx_costs_ts ON costs(ts);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    ts               REAL PRIMARY KEY,
    cash             REAL NOT NULL,
    positions_value  REAL NOT NULL,
    equity           REAL NOT NULL,
    realized_pnl     REAL NOT NULL,
    unrealized_pnl   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS forecasts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    condition_id TEXT NOT NULL,
    token_id     TEXT NOT NULL,
    category     TEXT,
    p_model      REAL NOT NULL,
    p_market     REAL NOT NULL,
    model        TEXT NOT NULL,
    rationale    TEXT,
    resolved     INTEGER NOT NULL DEFAULT 0,
    outcome      INTEGER,
    brier        REAL
);
CREATE INDEX IF NOT EXISTS idx_forecasts_cat ON forecasts(category, resolved);

CREATE TABLE IF NOT EXISTS state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # --- markets ---------------------------------------------------------

    def upsert_markets(self, markets: list[Market]) -> None:
        rows = [
            (
                m.condition_id,
                m.question,
                json.dumps([{"token_id": t.token_id, "outcome": t.outcome} for t in m.tokens]),
                int(m.neg_risk),
                m.event_id,
                m.slug,
                m.end_date,
                m.liquidity_usd,
                m.volume_usd,
                m.category,
                int(m.active),
                int(m.closed),
                m.fee_bps,
                time.time(),
            )
            for m in markets
        ]
        with self.tx() as c:
            c.executemany(
                """INSERT INTO markets (condition_id, question, tokens_json, neg_risk, event_id,
                       slug, end_date, liquidity, volume, category, active, closed, fee_bps, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(condition_id) DO UPDATE SET
                       question=excluded.question, tokens_json=excluded.tokens_json,
                       neg_risk=excluded.neg_risk, event_id=excluded.event_id,
                       slug=excluded.slug, end_date=excluded.end_date,
                       liquidity=excluded.liquidity, volume=excluded.volume,
                       category=excluded.category, active=excluded.active,
                       closed=excluded.closed, fee_bps=excluded.fee_bps,
                       updated_at=excluded.updated_at""",
                rows,
            )

    def open_markets(self, min_liquidity: float = 0.0, limit: int | None = None) -> list[Market]:
        sql = """SELECT * FROM markets WHERE active=1 AND closed=0 AND liquidity >= ?
                 ORDER BY volume DESC"""
        params: list[Any] = [min_liquidity]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [_market_from_row(r) for r in self._conn.execute(sql, params)]

    def markets_by_event(self, event_id: str) -> list[Market]:
        rows = self._conn.execute("SELECT * FROM markets WHERE event_id = ?", (event_id,))
        return [_market_from_row(r) for r in rows]

    # --- book snapshots --------------------------------------------------

    def record_book(self, book: OrderBook) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO book_snapshots (token_id, ts, bids_json, asks_json) VALUES (?,?,?,?)",
                (
                    book.token_id,
                    book.timestamp,
                    json.dumps([[b.price, b.size] for b in book.bids]),
                    json.dumps([[a.price, a.size] for a in book.asks]),
                ),
            )

    def latest_book(self, token_id: str) -> OrderBook | None:
        row = self._conn.execute(
            "SELECT * FROM book_snapshots WHERE token_id=? ORDER BY ts DESC LIMIT 1",
            (token_id,),
        ).fetchone()
        return _book_from_row(row) if row else None

    def prune_snapshots(self, older_than_days: float = 14.0) -> int:
        cutoff = time.time() - older_than_days * 86400
        with self.tx() as c:
            cur = c.execute("DELETE FROM book_snapshots WHERE ts < ?", (cutoff,))
        return cur.rowcount

    # --- fills and positions ---------------------------------------------

    def record_fill(
        self, fill: Fill, condition_id: str, strategy: str, mode: str, order_ref: str | None = None
    ) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO fills (ts, token_id, condition_id, side, shares, price, fee_usd,
                                      strategy, mode, order_ref)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    fill.timestamp,
                    fill.token_id,
                    condition_id,
                    fill.side.value,
                    fill.shares,
                    fill.price,
                    fill.fee_usd,
                    strategy,
                    mode,
                    order_ref,
                ),
            )

    def save_position(self, pos: Position) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO positions (token_id, condition_id, shares, cost_basis,
                                          realized_pnl, cluster, strategy, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(token_id) DO UPDATE SET
                       shares=excluded.shares, cost_basis=excluded.cost_basis,
                       realized_pnl=excluded.realized_pnl, cluster=excluded.cluster,
                       strategy=excluded.strategy, updated_at=excluded.updated_at""",
                (
                    pos.token_id,
                    pos.condition_id,
                    pos.shares,
                    pos.cost_basis,
                    pos.realized_pnl,
                    pos.cluster,
                    pos.strategy,
                    time.time(),
                ),
            )

    def positions(self, include_flat: bool = False) -> list[Position]:
        sql = "SELECT * FROM positions"
        if not include_flat:
            sql += " WHERE shares > 1e-9"
        return [
            Position(
                token_id=r["token_id"],
                condition_id=r["condition_id"],
                shares=r["shares"],
                cost_basis=r["cost_basis"],
                realized_pnl=r["realized_pnl"],
                cluster=r["cluster"],
                strategy=r["strategy"],
            )
            for r in self._conn.execute(sql)
        ]

    def get_position(self, token_id: str) -> Position | None:
        row = self._conn.execute(
            "SELECT * FROM positions WHERE token_id=?", (token_id,)
        ).fetchone()
        if row is None:
            return None
        return Position(
            token_id=row["token_id"],
            condition_id=row["condition_id"],
            shares=row["shares"],
            cost_basis=row["cost_basis"],
            realized_pnl=row["realized_pnl"],
            cluster=row["cluster"],
            strategy=row["strategy"],
        )

    # --- costs and equity ------------------------------------------------

    def record_cost(
        self, category: str, usd: float, detail: str | None = None, ts: float | None = None
    ) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO costs (ts, category, usd, detail) VALUES (?,?,?,?)",
                (ts if ts is not None else time.time(), category, usd, detail),
            )

    def costs_since(self, since_ts: float) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(usd), 0) AS total FROM costs WHERE ts >= ?", (since_ts,)
        ).fetchone()
        return float(row["total"])

    def costs_by_category(self, since_ts: float) -> dict[str, float]:
        rows = self._conn.execute(
            "SELECT category, SUM(usd) AS total FROM costs WHERE ts >= ? GROUP BY category",
            (since_ts,),
        )
        return {r["category"]: float(r["total"]) for r in rows}

    def record_equity(
        self,
        cash: float,
        positions_value: float,
        realized: float,
        unrealized: float,
        ts: float | None = None,
    ) -> None:
        """``ts`` is overridable so history can be backfilled and tested."""
        with self.tx() as c:
            c.execute(
                """INSERT OR REPLACE INTO equity_snapshots
                   (ts, cash, positions_value, equity, realized_pnl, unrealized_pnl)
                   VALUES (?,?,?,?,?,?)""",
                (
                    ts if ts is not None else time.time(),
                    cash,
                    positions_value,
                    cash + positions_value,
                    realized,
                    unrealized,
                ),
            )

    def equity_at_or_before(self, ts: float) -> float | None:
        row = self._conn.execute(
            "SELECT equity FROM equity_snapshots WHERE ts <= ? ORDER BY ts DESC LIMIT 1", (ts,)
        ).fetchone()
        return float(row["equity"]) if row else None

    def latest_equity(self) -> float | None:
        row = self._conn.execute(
            "SELECT equity FROM equity_snapshots ORDER BY ts DESC LIMIT 1"
        ).fetchone()
        return float(row["equity"]) if row else None

    # --- forecasts -------------------------------------------------------

    def record_forecast(
        self,
        condition_id: str,
        token_id: str,
        category: str | None,
        p_model: float,
        p_market: float,
        model: str,
        rationale: str | None = None,
    ) -> int:
        with self.tx() as c:
            cur = c.execute(
                """INSERT INTO forecasts (ts, condition_id, token_id, category, p_model,
                                          p_market, model, rationale)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (time.time(), condition_id, token_id, category, p_model, p_market, model, rationale),
            )
        return int(cur.lastrowid)

    def resolve_forecasts(self, condition_id: str, outcome_token_id: str) -> int:
        """Score every open forecast on a market once it resolves."""
        with self.tx() as c:
            cur = c.execute(
                """UPDATE forecasts
                   SET resolved = 1,
                       outcome = CASE WHEN token_id = ? THEN 1 ELSE 0 END,
                       brier = (p_model - (CASE WHEN token_id = ? THEN 1.0 ELSE 0.0 END)) *
                               (p_model - (CASE WHEN token_id = ? THEN 1.0 ELSE 0.0 END))
                   WHERE condition_id = ? AND resolved = 0""",
                (outcome_token_id, outcome_token_id, outcome_token_id, condition_id),
            )
        return cur.rowcount

    def calibration_by_category(self, min_samples: int = 1) -> dict[str, tuple[float, float, int]]:
        """Model Brier vs the market's own Brier on the same resolved forecasts.

        Accuracy alone proves nothing here: a market priced at 0.95 that resolves
        YES makes any model that says "probably" look good. The only question
        that matters is whether the model beats the price it would have traded
        against, so both scores are computed over the identical sample.

        Returns ``{category: (model_brier, market_brier, n)}``; lower is better.
        """
        rows = self._conn.execute(
            """SELECT COALESCE(category, 'uncategorised') AS cat,
                      AVG(brier) AS model_brier,
                      AVG((p_market - CAST(outcome AS REAL)) *
                          (p_market - CAST(outcome AS REAL))) AS market_brier,
                      COUNT(*) AS n
               FROM forecasts
               WHERE resolved = 1 AND brier IS NOT NULL AND outcome IS NOT NULL
               GROUP BY cat HAVING n >= ?""",
            (min_samples,),
        )
        return {
            r["cat"]: (float(r["model_brier"]), float(r["market_brier"]), int(r["n"]))
            for r in rows
        }

    def brier_by_category(self, min_samples: int = 1) -> dict[str, tuple[float, int]]:
        rows = self._conn.execute(
            """SELECT COALESCE(category, 'uncategorised') AS cat,
                      AVG(brier) AS mean_brier, COUNT(*) AS n
               FROM forecasts WHERE resolved = 1 AND brier IS NOT NULL
               GROUP BY cat HAVING n >= ?""",
            (min_samples,),
        )
        return {r["cat"]: (float(r["mean_brier"]), int(r["n"])) for r in rows}

    # --- key/value state -------------------------------------------------

    def set_state(self, key: str, value: Any) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO state (key, value) VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self._conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default


def _market_from_row(row: sqlite3.Row) -> Market:
    tokens = tuple(
        Token(token_id=t["token_id"], outcome=t["outcome"]) for t in json.loads(row["tokens_json"])
    )
    return Market(
        condition_id=row["condition_id"],
        question=row["question"],
        tokens=tokens,
        neg_risk=bool(row["neg_risk"]),
        event_id=row["event_id"],
        slug=row["slug"],
        end_date=row["end_date"],
        liquidity_usd=row["liquidity"],
        volume_usd=row["volume"],
        category=row["category"],
        active=bool(row["active"]),
        closed=bool(row["closed"]),
        fee_bps=row["fee_bps"],
    )


def _book_from_row(row: sqlite3.Row) -> OrderBook:
    return OrderBook.from_api(
        row["token_id"],
        {
            "bids": [{"price": p, "size": s} for p, s in json.loads(row["bids_json"])],
            "asks": [{"price": p, "size": s} for p, s in json.loads(row["asks_json"])],
        },
        timestamp=row["ts"],
    )


__all__ = ["Store", "Side"]
