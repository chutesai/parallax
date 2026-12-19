"""TRUNK_LANE_REDESIGN v7, Stage A pins (ae66 postmortem).

The ae66 death class: a lagging box mass-fenced rounds its peers were
about to commit while its own tombstoned boundaries answered NOT_READY
forever. Stage A: fences on live rounds answer FENCE_WAIT; terminal
outcomes are SERVED with reasons; the client pump is oldest-first,
contiguous, and never destroys shared state.
"""

from __future__ import annotations

import os
import tempfile
import time

from mesh.runtime.backbone.server import (
    BackboneConfig,
    BackboneServicer,
    CsrdaAccumulator,
    Member,
    Round,
)
from mesh.runtime.backbone.store import BackboneStore


def _solo_servicer(store_path: str = "") -> BackboneServicer:
    return BackboneServicer(
        BackboneConfig(
            region="solo",
            self_endpoint="127.0.0.1:1",
            peers=(),
            store_path=store_path,
        )
    )


def _live_round(key: str = "csrda-testgen-f0b1") -> Round:
    now = time.monotonic()
    acc = CsrdaAccumulator(
        fragment_id=0,
        boundary_index=1,
        block_size=8,
        geometry_hash=1,
        semantic_hash=1,
        topology_digest=1,
        key_shapes=[(8, 0)],
        allocate=False,
    )
    return Round(
        round_key=key,
        numel=acc.numel,
        dtype="opaque",
        created_at=now,
        deadline=now + 300.0,
        local=acc,
        merge="csrda",
    )


# --- store: terminal reasons -------------------------------------------


def test_store_terminal_reasons_round_trip(tmp_path) -> None:
    store = BackboneStore(str(tmp_path / "s.db"))
    try:
        assert store.put_tombstone(
            run_id="r", round_key="csrda-g-f0b1", fenced_at=time.time(),
            reason="empty",
        )
        assert (
            store.round_terminal_reason(run_id="r", round_key="csrda-g-f0b1")
            == "empty"
        )
        # Legacy bare tombstones stay readable as a safe skip.
        assert store.put_tombstone(
            run_id="r", round_key="csrda-g-f0b2", fenced_at=time.time(),
        )
        assert (
            store.round_terminal_reason(run_id="r", round_key="csrda-g-f0b2")
            == "legacy"
        )
        # round_status collapses both for legacy callers.
        assert (
            store.round_status(run_id="r", round_key="csrda-g-f0b1")
            == "tombstone"
        )
    finally:
        store.close()


def test_store_commit_beats_terminal_and_vice_versa(tmp_path) -> None:
    store = BackboneStore(str(tmp_path / "s.db"))
    try:
        # Terminal first -> commit loses (returns None).
        assert store.put_tombstone(
            run_id="r", round_key="k1", fenced_at=time.time(),
            reason="retired_age",
        )
        assert (
            store.put_round(
                run_id="r", round_key="k1", dtype="f32", payload=b"x",
                weight=1.0, contributors=1, committed_at=time.time(),
            )
            is None
        )
        # Commit first -> terminal loses (returns False).
        assert (
            store.put_round(
                run_id="r", round_key="k2", dtype="f32", payload=b"y",
                weight=1.0, contributors=1, committed_at=time.time(),
            )
            == b"y"
        )
        assert not store.put_tombstone(
            run_id="r", round_key="k2", fenced_at=time.time(),
            reason="retired_age",
        )
        assert store.round_terminal_reason(run_id="r", round_key="k2") is None
    finally:
        store.close()


# --- server: FENCE_WAIT ------------------------------------------------


def test_fence_on_live_round_answers_wait(tmp_path) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        state = svc._run("run")
        rnd = _live_round("router-g0-testgen-f0r1")
        rnd.merge = "mean"
        state.rounds[rnd.round_key] = rnd
        frame = pb.Frame(
            header=pb.Header(
                run_id="run",
                round_key=rnd.round_key,
                composer_id=100,
                node_id=0,
                merge="fence",
                kind="mean",
            )
        )
        ack = svc.Contribute(iter([frame]), None)
        assert ack.committed is False
        assert int(ack.inclusion) == 4, "live round must answer FENCE_WAIT"
        assert not ack.error
        # The round survives untouched.
        assert rnd.fenced is False
        assert rnd.round_key in state.rounds
        assert (
            svc._metrics.get("fences_deferred_open_round", 0.0) >= 1.0
        )
    finally:
        svc.shutdown()


def test_fence_on_expired_round_still_terminates(tmp_path) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        state = svc._run("run")
        rnd = _live_round("router-g0-testgen-f0r2")
        rnd.merge = "mean"
        # Test shim: the mean-lane fence path releases payloads; the
        # csrda accumulator fixture only has release_arrays.
        rnd.local.release_payloads = rnd.local.release_arrays
        # Past deadline AND past the 180s+extend grace headroom the fence
        # guard adds when live grace was never installed (Review #2).
        rnd.deadline = time.monotonic() - 400.0
        rnd.live_grace_until = 0.0
        state.rounds[rnd.round_key] = rnd
        frame = pb.Frame(
            header=pb.Header(
                run_id="run",
                round_key=rnd.round_key,
                composer_id=100,
                node_id=0,
                merge="fence",
                kind="mean",
            )
        )
        ack = svc.Contribute(iter([frame]), None)
        assert ack.committed is False
        assert int(ack.inclusion) != 4
        assert (
            svc.store.round_status(run_id="run", round_key=rnd.round_key)
            == "tombstone"
        )
    finally:
        svc.shutdown()


# --- server: terminal serving via FetchResult --------------------------


def test_fetch_serves_terminal_reason(tmp_path) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        svc.store.put_tombstone(
            run_id="run", round_key="csrda-g-f0b7", fenced_at=time.time(),
            reason="empty",
        )
        req = pb.ResultRequest(
            run_id="run", round_key="csrda-g-f0b7", composer_id=100,
            wait_ms=100,
        )
        chunks = list(svc.FetchResult(req, None))
        assert chunks, "terminal must be SERVED, not NOT_READY-forever"
        head = chunks[0].header
        assert head.dtype == "terminal:empty"
        assert chunks[0].status == pb.ResultChunk.READY
        assert chunks[0].payload == b""
    finally:
        svc.shutdown()


def test_fetch_serves_legacy_tombstone_as_terminal(tmp_path) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        svc.store.put_tombstone(
            run_id="run", round_key="csrda-g-f0b8", fenced_at=time.time(),
        )
        req = pb.ResultRequest(
            run_id="run", round_key="csrda-g-f0b8", composer_id=100,
            wait_ms=100,
        )
        chunks = list(svc.FetchResult(req, None))
        assert chunks and chunks[0].header.dtype == "terminal:legacy"
    finally:
        svc.shutdown()


# --- client: ordered contiguous consume --------------------------------


def _pump_client():
    """A minimal client shell exercising settle_missed's consume logic."""
    from mesh.runtime.backbone.csrda_client import BackboneCsrdaMerge

    client = object.__new__(BackboneCsrdaMerge)
    import threading

    client._lock = threading.Lock()
    client._settled = {}
    client._settled_wall = {}
    client._replay_only = {}
    client._metrics = {}
    client.fatal_error = None
    client.replay_horizon = 4
    client.round_ttl_s = 21600.0
    client.fetch_chain_s = 1.0
    client.fence_grace_s = 1.0

    def _record(name, value=1.0):
        client._metrics[name] = client._metrics.get(name, 0.0) + value

    client._record = _record
    import types as _types

    client._ns = "testgen"
    client._rank = 0
    client._fence_clock = _types.SimpleNamespace(
        excluded_since=lambda a, b: 0.0,
        in_quiesce=lambda: False,
    )
    return client


def test_settle_consume_stops_at_unresolved(monkeypatch) -> None:
    from mesh.runtime.backbone import csrda_client as mod

    client = _pump_client()
    client._settled[0] = 0
    outcomes = {
        1: "R1",
        2: mod._TERMINAL_SKIP,
        3: "R3",
        4: mod._UNRESOLVED,
        # 5 would be fetched next pass; horizon capped it out anyway.
    }

    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "round_context",
        lambda self: (0, 6),
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_verify_home_relay_digest",
        lambda self: None,
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_settle_one",
        lambda self, fragment, boundary, expectations, current_boundary=None,
        head=False, head_age_s=0.0: outcomes.get(boundary, mod._UNRESOLVED),
    )
    results, skip = client.settle_missed(
        current_boundary=6, expectations={}
    )
    # The pass ends at the trailing terminal after R1: the cursor cannot
    # cover 2 until R1's confirm lands, and continuing to R3 would let a
    # later confirm jump the cursor over a boundary this pass never
    # proved decided.
    assert results == ["R1"]
    assert skip is False
    assert client._metrics.get("csrda_replayed_rounds", 0.0) == 1.0
    assert client._settled[0] == 0
    # After R1's confirm (cursor 1) the terminal at 2 is a decided prefix
    # inside the SAME pass that yields R3.
    client._settled[0] = 1
    results, _ = client.settle_missed(current_boundary=6, expectations={})
    assert results == ["R3"]
    assert client._metrics.get("csrda_replay_fenced", 0.0) == 1.0
    assert client._metrics.get("csrda_replay_unresolved", 0.0) == 1.0


def test_settle_terminal_tail_advances_cursor(monkeypatch) -> None:
    from mesh.runtime.backbone import csrda_client as mod

    client = _pump_client()
    client._settled[0] = 0
    outcomes = {1: mod._TERMINAL_SKIP, 2: mod._TERMINAL_SKIP}
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge, "round_context", lambda self: (0, 3)
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_verify_home_relay_digest",
        lambda self: None,
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_settle_one",
        lambda self, fragment, boundary, expectations, current_boundary=None,
        head=False, head_age_s=0.0: outcomes.get(boundary, mod._UNRESOLVED),
    )
    results, _ = client.settle_missed(current_boundary=3, expectations={})
    assert results == []
    assert client._settled[0] == 2, (
        "an all-terminal decided prefix must advance the cursor directly"
    )
    assert 0 in client._settled_wall


def test_settle_never_fences_nonhead(monkeypatch) -> None:
    """The ae66 killer: overflow mass-fencing. The only fence left is the
    bounded HEAD closure; non-head boundaries must never fence."""
    from mesh.runtime.backbone import csrda_client as mod

    client = _pump_client()
    client._settled[0] = 0
    fenced: list = []
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge, "round_context", lambda self: (0, 40)
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_verify_home_relay_digest",
        lambda self: None,
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_fence",
        lambda self, key: fenced.append(key) or False,
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_fetch",
        lambda self, key, wait_s, allow_not_ready, **kw: (None, ""),
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_decode_result",
        lambda self, *a, **k: (_ for _ in ()).throw(
            AssertionError("decode must not run")
        ),
    )
    results, _ = client.settle_missed(current_boundary=40, expectations={})
    assert results == []
    # 39 missing boundaries, horizon 4 fetched, and exactly ONE fence --
    # the HEAD-hole closure (safe: the server FENCE_WAITs live rounds).
    # The ae66 killer was ~one fence per missing boundary per pass.
    assert fenced == [client.round_key(0, 1)], fenced
    assert client._metrics.get("csrda_horizon_catchup", 0.0) == 39.0
    assert client._metrics.get("csrda_horizon_deferred", 0.0) == 35.0


# --- fix D pin: committed-then-terminal must not jump the cursor --------


def test_settle_committed_then_terminal_keeps_cursor(monkeypatch) -> None:
    """Review #4: with b1 committed and b2 terminal, the pass must hand b1
    back for live apply WITHOUT writing cursor 2 — a cancellation that
    discards b1's result must leave it re-fetchable."""
    from mesh.runtime.backbone import csrda_client as mod

    client = _pump_client()
    client._settled[0] = 0
    outcomes = {1: "R1", 2: mod._TERMINAL_SKIP}
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge, "round_context", lambda self: (0, 3)
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_verify_home_relay_digest",
        lambda self: None,
    )
    monkeypatch.setattr(
        mod.BackboneCsrdaMerge,
        "_settle_one",
        lambda self, fragment, boundary, expectations, current_boundary=None,
        head=False, head_age_s=0.0: outcomes.get(boundary, mod._UNRESOLVED),
    )
    results, _ = client.settle_missed(current_boundary=3, expectations={})
    assert results == ["R1"]
    assert client._settled[0] == 0, (
        "cursor advance is the confirm seam's job; a direct write here "
        "suppresses b1 forever if its apply is cancelled"
    )


# --- store: maintenance preserves terminal reasons ----------------------


def test_maintenance_preserves_terminal_reasons(tmp_path) -> None:
    """Review #8: budget/TTL passes must never rewrite a reasoned terminal
    marker (a safe skip) into fatal 'expired' (NO_VALID_BASE)."""
    store = BackboneStore(str(tmp_path / "s.db"), round_ttl_s=0.05)
    store.csrda_round_budget_bytes = 64  # force the budget pass to work
    try:
        old = time.time() - 3600.0
        store.put_tombstone(
            run_id="r", round_key="csrda-g-f0b1", fenced_at=old,
            reason="empty",
        )
        store.put_tombstone(
            run_id="r", round_key="csrda-g-f0b2", fenced_at=old,
            reason="ref_disagreement",
        )
        store.put_round(
            run_id="r", round_key="csrda-g-f0b3", dtype="hq4",
            payload=b"x" * 4096, weight=1.0, contributors=4,
            committed_at=old,
        )
        store.cleanup()
        assert (
            store.round_terminal_reason(run_id="r", round_key="csrda-g-f0b1")
            == "empty"
        )
        assert (
            store.round_terminal_reason(run_id="r", round_key="csrda-g-f0b2")
            == "ref_disagreement"
        )
    finally:
        store.close()


# --- server: cross-relay pulls ------------------------------------------


def _fake_peer_stub(chunks):
    class _Stub:
        def FetchResult(self, req, timeout=None):
            return iter(chunks)

    return _Stub()


def test_pull_committed_mirrors_terminal(tmp_path) -> None:
    """Review #8: a non-committer pulling a terminal from the authority
    must MIRROR it (durably) so its own clients stop seeing
    NOT_READY-forever."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        state = svc._run("run")
        chunk = pb.ResultChunk(
            header=pb.Header(dtype="terminal:empty"),
            status=pb.ResultChunk.READY,
            payload=b"",
        )
        svc._peer_stub = lambda ep: _fake_peer_stub([chunk])
        assert svc._pull_committed(state, "csrda-g-f0b9", "peer:1") is True
        assert (
            svc.store.round_terminal_reason(
                run_id="run", round_key="csrda-g-f0b9"
            )
            == "empty"
        )
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key="csrda-g-f0b9",
                    composer_id=100, wait_ms=100,
                ),
                None,
            )
        )
        assert served and served[0].header.dtype == "terminal:empty"
    finally:
        svc.shutdown()


def test_pull_committed_carries_inclusion_blob(tmp_path) -> None:
    """Review #6: the generic pull must persist AND serve the authority's
    included_digests — a dropped blob makes every downstream client
    fail-closed on a round that really included it."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        state = svc._run("run")
        blob = b"D" * 32
        chunk = pb.ResultChunk(
            header=pb.Header(
                dtype="f32", weight=2.0, partial_contributors=2
            ),
            status=pb.ResultChunk.READY,
            payload=b"PAYLOAD",
            included_digests=blob,
        )
        svc._peer_stub = lambda ep: _fake_peer_stub([chunk])
        key = "router-g0-g-f0r5"
        assert svc._pull_committed(state, key, "peer:1") is True
        row = svc.store.load_round(run_id="run", round_key=key)
        assert bytes(row.get("included_digests") or b"") == blob
        # The client-visible seam: FetchResult (store fallback) must
        # serve the blob with the bytes.
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key=key, composer_id=100,
                    wait_ms=100,
                ),
                None,
            )
        )
        assert served
        assert b"".join(c.payload for c in served) == b"PAYLOAD"
        got = b"".join(bytes(c.included_digests) for c in served)
        assert got == blob
    finally:
        svc.shutdown()


def test_pull_adoption_takes_winner_inclusion(tmp_path) -> None:
    """Review #6 (loser-adoption): when a local row already won the INSERT,
    the pull must adopt the winner's inclusion blob WITH its bytes — never
    publish the loser's blob under the winner's payload."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = _solo_servicer(str(tmp_path / "s.db"))
    try:
        state = svc._run("run")
        key = "router-g0-g-f0r6"
        svc.store.put_round(
            run_id="run", round_key=key, dtype="u8", payload=b"WINNER",
            weight=3.0, contributors=3, committed_at=time.time(),
            included_digests=b"W" * 32,
        )
        chunk = pb.ResultChunk(
            header=pb.Header(
                dtype="f32", weight=1.0, partial_contributors=1
            ),
            status=pb.ResultChunk.READY,
            payload=b"LOSER",
            included_digests=b"L" * 32,
        )
        svc._peer_stub = lambda ep: _fake_peer_stub([chunk])
        assert svc._pull_committed(state, key, "peer:1") is True
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key=key, composer_id=100,
                    wait_ms=100,
                ),
                None,
            )
        )
        assert served
        assert served[0].header.dtype == "u8"
        assert b"".join(c.payload for c in served) == b"WINNER"
        got = b"".join(bytes(c.included_digests) for c in served)
        assert got == b"W" * 32
    finally:
        svc.shutdown()


# --- lanes: no offer-while-behind machinery -----------------------------


def test_csrda_lane_has_no_contribute_only() -> None:
    """Review #3: offering while the settle cursor is behind violates
    exactly-once offer ownership. The csrda lane must not expose the
    primitive at all (the gdn2c gather lane's contribute_only is a
    different, legitimate mechanism)."""
    from mesh.runtime.backbone.csrda_client import BackboneCsrdaMerge

    assert not hasattr(BackboneCsrdaMerge, "contribute_only")
