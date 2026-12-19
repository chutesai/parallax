"""A relay may serve fewer records per fetch page than the client asks for. The client must not take
such a page for the last one.

Found on the trial merge of the security lane: a relay that holds registered home keys serves at most
16 records per page (each proof carries two signatures), whatever the caller asks for. A client without
a trunk auth object (the kit's reader for its independent oracle, any plain reader) asks for 24, gets
16, and took "fewer than I asked for" as "no more": every fragment was read as 16 records however long
its chain was (24 fragments x 16 = the 384 updates of both failed kit tiers), and the oracle reported
the learners' receipts for version 17 and above as missing from the home.

The head the relay sends with every page says how far its chain goes; the client now goes on while the
head is above the last record it got.
"""
from __future__ import annotations

import json
import threading
import types

from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.trunk_auth import RECORD_PROOFS_TRAILER
from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport


def _records(n: int, *, fid: int = 9):
    out, prev = [], "0" * 32
    for v in range(1, n + 1):
        dig = f"{v:032x}"
        rec = {
            "run_epoch": 0, "fragment_id": fid, "version": v, "term": 1, "kind": th.UPDATE,
            "prev_digest": prev, "digest": dig, "blob_cid": f"cid{v:016x}", "blob_bytes": 128,
            "created_at": 1000.0 + v, "contributors": [], "admitted_offers": [], "stats": {},
        }
        out.append({
            "kind": th.UPDATE, "version": v, "record_hash": th.blake(th.canonical_json(rec)),
            "blob_cid": rec["blob_cid"], "blob_available": False, "blob_bytes": 128, "blob": None,
            "record": rec,
        })
        prev = dig
    return out


class _Stream:
    def __init__(self, items, proofs_json):
        self._items, self._proofs_json = list(items), proofs_json

    def __iter__(self):
        return iter(self._items)

    def trailing_metadata(self):
        return [(RECORD_PROOFS_TRAILER, self._proofs_json)]


def _transport(stub):
    """The real client code of poll_records and _poll_records_page over a stub relay; no auth object,
    as the kit's reader has none."""
    tr = object.__new__(RelayLearnerTransport)
    tr.run_id = "r" * 32
    tr._auth = None
    tr._receipt_log_dir = None
    tr._last_stream_call = threading.local()
    tr._last_head = None
    tr._metrics_lock = threading.Lock()
    tr._record_proofs = {}
    counters: dict[str, float] = {}
    tr._record = lambda name, value=1.0: counters.__setitem__(name, counters.get(name, 0.0) + float(value))
    tr._to_type = lambda _name, d: types.SimpleNamespace(**d)

    def _blob_stream(fn, req, what=""):
        st = fn(req)
        tr._last_stream_call.value = st
        return st

    tr._blob_stream = _blob_stream
    tr._call_sharded = lambda fn, what="", fragment_id=0: fn(stub)
    return tr, counters


class _RelayThatCapsAPage:
    """Serves at most ``cap`` records per page whatever the caller asks for, and the true head."""

    def __init__(self, all_recs, cap, *, head_version=None, with_head_version=True):
        self.all_recs, self.cap, self.calls = all_recs, int(cap), []
        self.head_version = len(all_recs) if head_version is None else int(head_version)
        self.with_head_version = with_head_version

    def TrunkFetchVersion(self, req, timeout=None, metadata=None):
        self.calls.append((int(req.since_version), int(req.max_records)))
        sub = [r for r in self.all_recs
               if int(req.since_version) < int(r["record"]["version"]) <= self.head_version]
        limit = min(int(req.max_records), self.cap) if int(req.max_records) > 0 else self.cap
        sub = sub[:limit]
        head = {"known": True, "version": self.head_version, "digest": f"{self.head_version:032x}",
                "term": 1, "stale": False}
        items = th.version_items(sub, head)
        return _Stream(items, json.dumps({}))


def test_a_page_the_relay_cut_short_is_not_taken_for_the_last(monkeypatch):
    monkeypatch.delenv("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", raising=False)
    relay = _RelayThatCapsAPage(_records(80), cap=16)
    tr, counters = _transport(relay)
    got = tr.poll_records(9, 0, max_records=0, include_blobs=False)
    # before the fix: [1..16], one call
    assert [int(r.version) for r, _ in got] == list(range(1, 81))
    # the client asked for its own page size each time and followed the relay's head to the end,
    # with no extra call after the page that reached the head
    assert relay.calls == [(0, 24), (16, 24), (32, 24), (48, 24), (64, 24)]
    assert counters.get("poll_pages_cut_short_by_relay") == 4.0
    assert counters.get("records_polled") == 80.0


def test_a_bounded_ask_is_still_bounded_and_complete(monkeypatch):
    monkeypatch.delenv("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", raising=False)
    relay = _RelayThatCapsAPage(_records(80), cap=16)
    tr, _ = _transport(relay)
    got = tr.poll_records(9, 10, max_records=40, include_blobs=False)
    assert [int(r.version) for r, _ in got] == list(range(11, 51))
    assert relay.calls == [(10, 24), (26, 24), (42, 8)]


def test_a_short_page_at_the_relays_head_ends_the_fetch_without_another_call(monkeypatch):
    monkeypatch.delenv("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", raising=False)
    # the relay's chain ends at 10 (a mirror behind its home, or simply the head): one call, as before
    relay = _RelayThatCapsAPage(_records(80), cap=16, head_version=10)
    tr, counters = _transport(relay)
    got = tr.poll_records(9, 0, max_records=0, include_blobs=False)
    assert [int(r.version) for r, _ in got] == list(range(1, 11))
    assert relay.calls == [(0, 24)]
    assert "poll_pages_cut_short_by_relay" not in counters


def test_one_record_at_a_time_makes_one_call(monkeypatch):
    monkeypatch.delenv("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", raising=False)
    relay = _RelayThatCapsAPage(_records(80), cap=16)
    tr, _ = _transport(relay)
    got = tr.poll_records(9, 30, max_records=1, include_blobs=False)
    assert [int(r.version) for r, _ in got] == [31]
    assert relay.calls == [(30, 1)]
