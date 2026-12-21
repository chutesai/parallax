"""Multi-validator spool: a validator must read journal segments from requests already answered by another
validator (moved from `req/` to `done/`), and must not re-serve a request in the same pass after its own
followed-learner partial deferred.

Root cause of the `tests/guards/test_validators_shared.py` failure (reproduced on both commit
`c4f4ec33b` and head `654ca1e41`):
1. Validator 0 answers request r1 on turn 0, moving `r1.json` from `req/` to `done/`. Validator 1 runs on
   turn 1 and scans only `spool.pending()` (`req/`), permanently missing r1's signed envelopes. When
   validator 1 follows a learner whose bridging segment was in r1, its chain stalls at a permanent journal
   gap and defers every later request of that learner until `defer_s` expires.
2. When a follower's `only_node` partial defers, `serve_once` still fell through to claim and re-serve the
   same request a second time in the same pass.
"""
from __future__ import annotations

import json
from pathlib import Path

from mesh.guards.reference_queue import ReferenceSpool
from mesh.guards import spot_validator as V
from mesh.guards.spot_chain import Defer


class _StubBackend:
    name = "stub"

    def __init__(self, *, follow_node: int | None = None, require_noted: str = "") -> None:
        self._follow = follow_node
        self._require = require_noted
        self.noted: list[str] = []
        self.serve_calls = 0

    def chain_node(self) -> int | None:
        return self._follow

    def end_chain(self, why: str) -> None:
        self._follow = None

    def note_envelope(self, env) -> None:
        self.noted.append(str(env.offer_id))


class _StubValidator:
    def __init__(self, backend: _StubBackend, *, defer_until_noted: str = "") -> None:
        self.backend = backend
        self._defer_until = defer_until_noted
        self.serve_calls: list[int | None] = []
        self.stats: dict = {}

    def note_request(self, body) -> None:
        for u in body.get("units") or ():
            env = u.get("envelope") or {}
            oid = str(env.get("offer_id") or "")
            if oid and oid not in self.backend.noted:
                self.backend.noted.append(oid)

    def serve(self, body, *, only_node=None, partials=None):
        self.serve_calls.append(only_node)
        if self._defer_until and self._defer_until not in self.backend.noted:
            return {"defer": True, "ok": True}
        if only_node is not None:
            return {"ok": True, "partial": {str(u["offer_id"]): {"offer_id": str(u["offer_id"]), "result": "match"} for u in body.get("units") or () if int(u["node_id"]) == int(only_node)}}
        return {"ok": True, "verdicts": [], "verdict_ids": [], "units": len(body.get("units") or ())}


def _req_body(fid: int, ver: int, node_id: int, offer_id: str) -> dict:
    return {
        "run_id": "22" * 16,
        "fragment_id": fid,
        "record_version": ver,
        "offer_source": "relay",
        "blobs_dir": "/unused",
        "units": [{"node_id": node_id, "offer_id": offer_id, "envelope": {"offer_id": offer_id, "node_id": node_id}}],
    }


def test_follower_reads_journal_segments_from_done_requests(tmp_path: Path) -> None:
    spool = ReferenceSpool(tmp_path / "home-0" / "spot")
    spool.submit("spot-f1-v1-b", "spot_units", _req_body(1, 1, 7, "bridge-oid"))
    spool.submit("spot-f2-v2-b", "spot_units", _req_body(2, 2, 7, "later-oid"))

    # Validator 0 answers r1 before validator 1 ever polls, moving r1 from req/ to done/.
    v0 = _StubValidator(_StubBackend(follow_node=None))
    assert V.serve_once(tmp_path, v0, claim_ttl_s=3600.0, limit=1) == 1
    assert spool.counts()["done"] == 1 and spool.counts()["req"] == 1

    # Validator 1 follows learner 7 and needs bridge-oid from r1 to answer r2.
    v1 = _StubValidator(_StubBackend(follow_node=7), defer_until_noted="bridge-oid")
    answered = V.serve_once(tmp_path, v1, claim_ttl_s=3600.0, limit=3)
    assert "bridge-oid" in v1.backend.noted, "validator missed envelope in already-answered done/ request"
    assert answered == 1 and spool.counts()["req"] == 0


def test_deferred_partial_does_not_re_serve_same_request_in_same_pass(tmp_path: Path) -> None:
    spool = ReferenceSpool(tmp_path / "home-0" / "spot")
    spool.submit("spot-f2-v2-b", "spot_units", _req_body(2, 2, 7, "later-oid"))

    v1 = _StubValidator(_StubBackend(follow_node=7), defer_until_noted="never-arrives")
    answered = V.serve_once(tmp_path, v1, claim_ttl_s=3600.0, limit=3)
    assert answered == 0
    assert v1.serve_calls == [7], f"expected one partial attempt only, got {v1.serve_calls}"


def test_advert_updates_immediately_when_validator_starts_following(tmp_path: Path) -> None:
    """When a validator starts following a learner during serve_once, its chains/<pid>.json advert must
    update before serve_once returns so the next validator does not start a duplicate chain on the same learner."""
    spool = ReferenceSpool(tmp_path / "home-0" / "spot")
    spool.submit("spot-f1-v1-b", "spot_units", _req_body(1, 1, 7, "anchor-oid"))

    class _StartingValidator(_StubValidator):
        def serve(self, body, *, only_node=None, partials=None):
            res = super().serve(body, only_node=only_node, partials=partials)
            self.backend._follow = 7
            return res

    v0 = _StartingValidator(_StubBackend(follow_node=None))
    assert V.serve_once(tmp_path, v0, claim_ttl_s=3600.0, limit=1) == 1
    adverts = list((tmp_path / "chains").glob("*.json"))
    assert len(adverts) == 1
    doc = json.loads(adverts[0].read_text())
    assert doc["node"] == 7, f"advert still stale after starting chain: {doc}"


def test_written_partial_is_delivered_even_after_follower_ends_chain_on_mismatch(tmp_path: Path) -> None:
    """When a follower judges a chained unit as `mismatch`, writes partial/<rid>/<node>.json, and
    immediately ends its chain (so chains/<pid>.json becomes node=None), the validator that answers
    the request MUST still pick up partial/<rid>/<node>.json instead of discarding the mismatch."""
    import os

    spool = ReferenceSpool(tmp_path / "home-0" / "spot")
    body = {
        "run_id": "22" * 16,
        "fragment_id": 1,
        "record_version": 2,
        "offer_source": "relay",
        "blobs_dir": "/unused",
        "units": [
            {"node_id": 7, "offer_id": "cheat-oid", "envelope": {"offer_id": "cheat-oid", "node_id": 7}},
            {"node_id": 8, "offer_id": "honest-oid", "envelope": {"offer_id": "honest-oid", "node_id": 8}},
        ],
    }
    spool.submit("spot-f1-v2-b", "spot_units", body)

    class _FollowerEndingOnMismatch(_StubValidator):
        def serve(self, body, *, only_node=None, partials=None):
            if only_node == 7:
                # Judges cheat-oid as mismatch and immediately ends the chain (as RunReplay.after_verdict does).
                self.backend._follow = None
                return {"ok": True, "partial": {"cheat-oid": {"offer_id": "cheat-oid", "result": "mismatch", "reason": "altered"}}}
            return {"ok": True, "verdicts": [], "verdict_ids": [], "units": 2}

    class _AnsweringValidator(_StubValidator):
        def __init__(self, backend):
            super().__init__(backend)
            self.seen_partials = None

        def serve(self, body, *, only_node=None, partials=None):
            self.seen_partials = partials
            verdicts = []
            for u in body["units"]:
                nid, oid = int(u["node_id"]), str(u["offer_id"])
                if partials and nid in partials and isinstance(partials[nid], dict) and oid in partials[nid]:
                    verdicts.append(partials[nid][oid])
                else:
                    verdicts.append({"offer_id": oid, "result": "could_not_replay", "reason": "not_followed_by_this_validator"})
            return {"ok": True, "verdicts": verdicts, "verdict_ids": [v["offer_id"] for v in verdicts], "units": len(verdicts)}

    real_pid = os.getpid
    try:
        # Another free validator advertises itself first so the follower leaves the multi-node request to it.
        os.getpid = lambda: 2001
        V.os.getpid = os.getpid
        v_free = _AnsweringValidator(_StubBackend(follow_node=None))
        V._followed_elsewhere(tmp_path, v_free)

        # Follower (pid 2000) writes the mismatch partial for node 7 and ends its chain (node=None).
        os.getpid = lambda: 2000
        V.os.getpid = os.getpid
        v_fol = _FollowerEndingOnMismatch(_StubBackend(follow_node=7))
        # In serve_once, v_fol writes partial/7.json, updates its advert to node=None, and leaves the
        # multi-node request to the free validator (or if v_fol itself answers it, it must STILL deliver 7's partial!).
        V.serve_once(tmp_path, v_fol, claim_ttl_s=3600.0, limit=1)

        if spool.counts()["req"] > 0:
            os.getpid = lambda: 2001
            V.os.getpid = os.getpid
            assert V.serve_once(tmp_path, v_free, claim_ttl_s=3600.0, limit=1) == 1
    finally:
        os.getpid = real_pid
        V.os.getpid = real_pid

    results = [doc for doc, _ in spool.take_results()]
    assert len(results) == 1
    by_oid = {v["offer_id"]: v for v in results[0]["verdicts"]}
    assert by_oid["cheat-oid"]["result"] == "mismatch", f"mismatch partial was lost! got: {by_oid}"


