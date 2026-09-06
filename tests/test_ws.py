"""Live book streaming.

The socket itself is not the risk. The risk is a stream that quietly stops
delivering, leaving a well-formed but stale book in memory that the agent then
acts on with confidence. Most of these tests are about that.
"""

from __future__ import annotations

import pytest

from polyagent.clients.ws import BookStream, LiveBook

T = "yes1"


def snapshot(bids, asks, token=T):
    return {
        "event_type": "book",
        "asset_id": token,
        "bids": [{"price": str(p), "size": str(s)} for p, s in bids],
        "asks": [{"price": str(p), "size": str(s)} for p, s in asks],
    }


def change(price, side, size, token=T):
    return {
        "event_type": "price_change",
        "asset_id": token,
        "changes": [{"price": str(price), "side": side, "size": str(size)}],
    }


@pytest.fixture
def stream():
    return BookStream(stale_after=10.0)


# --- snapshots and deltas -------------------------------------------------


def test_snapshot_builds_a_book(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    book = stream.get(T, now=1_000.0)
    assert book is not None
    assert book.best_bid == pytest.approx(0.40)
    assert book.best_ask == pytest.approx(0.45)


def test_levels_are_sorted_best_first(stream):
    stream.handle_payload(
        snapshot([(0.30, 10), (0.40, 10)], [(0.60, 10), (0.50, 10)]), now=1_000.0
    )
    book = stream.get(T, now=1_000.0)
    assert [lvl.price for lvl in book.bids] == [0.40, 0.30]
    assert [lvl.price for lvl in book.asks] == [0.50, 0.60]


def test_delta_updates_a_level(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    stream.handle_payload(change(0.45, "SELL", 50), now=1_001.0)
    book = stream.get(T, now=1_001.0)
    assert book.asks[0].size == pytest.approx(50)


def test_zero_size_delta_removes_the_level(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200), (0.46, 10)]), now=1_000.0)
    stream.handle_payload(change(0.45, "SELL", 0), now=1_001.0)
    book = stream.get(T, now=1_001.0)
    assert book.best_ask == pytest.approx(0.46)


def test_delta_adds_a_new_level(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    stream.handle_payload(change(0.44, "SELL", 30), now=1_001.0)
    book = stream.get(T, now=1_001.0)
    assert book.best_ask == pytest.approx(0.44)


def test_delta_before_any_snapshot_is_dropped(stream):
    """Half a book has a huge spread, and a huge spread looks like arbitrage."""
    stream.handle_payload(change(0.45, "SELL", 50), now=1_000.0)
    assert stream.get(T, now=1_000.0) is None
    assert stream.dropped_deltas == 1


def test_snapshot_replaces_rather_than_merges(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    stream.handle_payload(snapshot([(0.10, 5)], [(0.90, 5)]), now=1_001.0)
    book = stream.get(T, now=1_001.0)
    assert book.best_bid == pytest.approx(0.10)
    assert book.best_ask == pytest.approx(0.90)
    assert len(book.bids) == 1


# --- staleness, the actual safety property --------------------------------


def test_a_stale_book_is_withheld_not_returned(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    assert stream.get(T, now=1_009.0) is not None
    assert stream.get(T, now=1_011.0) is None, "must refuse rather than serve stale prices"


def test_deltas_refresh_the_staleness_clock(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    stream.handle_payload(change(0.45, "SELL", 60), now=1_008.0)
    assert stream.get(T, now=1_015.0) is not None


def test_fresh_books_filters_out_stale_entries(stream):
    stream.handle_payload(snapshot([(0.40, 1)], [(0.45, 1)], token="a"), now=1_000.0)
    stream.handle_payload(snapshot([(0.40, 1)], [(0.45, 1)], token="b"), now=1_050.0)
    fresh = stream.fresh_books(["a", "b"], now=1_055.0)
    assert set(fresh) == {"b"}


def test_unknown_asset_returns_nothing(stream):
    assert stream.get("never-seen") is None


# --- payload tolerance ----------------------------------------------------


def test_array_payloads_are_accepted(stream):
    updated = stream.handle_payload(
        [snapshot([(0.40, 1)], [(0.45, 1)], token="a"),
         snapshot([(0.30, 1)], [(0.35, 1)], token="b")],
        now=1_000.0,
    )
    assert updated == 2
    assert stream.get("a", now=1_000.0) is not None
    assert stream.get("b", now=1_000.0) is not None


def test_unrelated_events_are_ignored_without_error(stream):
    stream.handle_payload(snapshot([(0.40, 1)], [(0.45, 1)]), now=1_000.0)
    assert stream.handle_payload(
        {"event_type": "tick_size_change", "asset_id": T}, now=1_001.0
    ) == 0
    assert stream.get(T, now=1_001.0) is not None


def test_malformed_entries_do_not_break_the_book(stream):
    payload = snapshot([(0.40, 100)], [(0.45, 200)])
    payload["asks"].append({"price": "not-a-number", "size": "5"})
    stream.handle_payload(payload, now=1_000.0)
    book = stream.get(T, now=1_000.0)
    assert book is not None
    assert len(book.asks) == 1


def test_message_without_an_asset_id_is_ignored(stream):
    assert stream.handle_payload({"event_type": "book", "bids": [], "asks": []}) == 0


def test_bid_side_aliases_are_handled(stream):
    stream.handle_payload(snapshot([(0.40, 100)], [(0.45, 200)]), now=1_000.0)
    stream.handle_payload(change(0.41, "BID", 25), now=1_001.0)
    assert stream.get(T, now=1_001.0).best_bid == pytest.approx(0.41)


# --- live book unit -------------------------------------------------------


def test_live_book_rejects_deltas_until_it_has_a_snapshot():
    book = LiveBook("t")
    assert not book.apply_change(0.5, "BUY", 10, now=1.0)
    book.apply_snapshot([], [], now=1.0)
    assert book.apply_change(0.5, "BUY", 10, now=2.0)


def test_stats_report_stream_health(stream):
    stream.handle_payload(change(0.45, "SELL", 1), now=1_000.0)
    stats = stream.stats()
    assert stats["dropped_deltas"] == 1
    assert stats["connected"] is False
