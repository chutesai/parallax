"""ae85 trunk-islanding pins: mirror pull-through under SINGLE_HOME.

The ae85 death class (2026-08-25): under SINGLE_HOME `_is_committer` is
True for every key on every relay, which silently disabled BOTH the v37
eager prefetch and the shell-less demand pull -- mirrors never hydrated,
a box behind at genesis could never catch up from its region relay, and
no-offer-while-behind then kept it from ever contributing: n0/n1 were
trunk-islanded from step 0 while relay_m committed rounds 2/4.

Pins: a relay serving a csrda fetch it cannot satisfy locally MUST
pull-through from its peers regardless of SINGLE_HOME, trying the hash
pick first then every other peer (ownership is not derivable from the
key hash under SINGLE_HOME), never dialing itself, and NOT pulling
while a local shell is still accumulating (we are that round's live
owner; peers cannot have decided it).
"""

from __future__ import annotations

import time

from mesh.runtime.backbone.server import (
    BackboneConfig,
    BackboneServicer,
)

from tests.runtime.test_trunk_lane_stage_a import _live_round


def _mirror_servicer(store_path: str) -> BackboneServicer:
    return BackboneServicer(
        BackboneConfig(
            region="mirror",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2", "127.0.0.1:3"),
            store_path=store_path,
        )
    )


def _ready_chunk(payload: bytes = b"COMMITTED"):
    from mesh.runtime.backbone import backbone_pb2 as pb

    return pb.ResultChunk(
        header=pb.Header(dtype="f32", weight=4.0, partial_contributors=4),
        status=pb.ResultChunk.READY,
        payload=payload,
    )


def _not_ready_chunk():
    from mesh.runtime.backbone import backbone_pb2 as pb

    return pb.ResultChunk(status=pb.ResultChunk.NOT_READY)


class _RecordingPeers:
    """Fake _peer_stub: per-endpoint canned chunks, dials recorded."""

    def __init__(self, by_endpoint):
        self.by_endpoint = by_endpoint
        self.dialed: list[str] = []

    def __call__(self, endpoint):
        self.dialed.append(endpoint)
        chunks = self.by_endpoint.get(endpoint, [_not_ready_chunk()])

        class _Stub:
            def FetchResult(_s, req, timeout=None):
                return iter(chunks)

        return _Stub()


def test_mirror_pulls_through_under_single_home(tmp_path, monkeypatch) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        assert svc._is_committer("csrda-g-f7b1"), "precondition: SINGLE_HOME"
        svc._run("run")
        peers = _RecordingPeers(
            {
                "127.0.0.1:2": [_ready_chunk()],
                "127.0.0.1:3": [_ready_chunk()],
            }
        )
        svc._peer_stub = peers
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key="csrda-g-f7b1",
                    composer_id=100, wait_ms=200,
                ),
                None,
            )
        )
        assert served and served[0].status == pb.ResultChunk.READY
        assert b"".join(c.payload for c in served) == b"COMMITTED"
        assert peers.dialed, "the mirror must dial a peer under SINGLE_HOME"
        assert "127.0.0.1:1" not in peers.dialed, "never dial self"

        # Durability seam: a second fetch is served from the local store
        # with no further peer dial (the pull-through is a CACHE).
        dialed_before = len(peers.dialed)
        again = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key="csrda-g-f7b1",
                    composer_id=101, wait_ms=200,
                ),
                None,
            )
        )
        assert again and b"".join(c.payload for c in again) == b"COMMITTED"
        assert len(peers.dialed) == dialed_before
    finally:
        svc.shutdown()


def test_mirror_falls_back_to_second_peer(tmp_path, monkeypatch) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        key = "csrda-g-f9b2"
        # Exactly ONE peer holds the committed result; whichever order the
        # hash pick induces, the pull must reach it.
        peers = _RecordingPeers(
            {
                "127.0.0.1:2": [_not_ready_chunk()],
                "127.0.0.1:3": [_ready_chunk(b"FROM3")],
            }
        )
        svc._peer_stub = peers
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key=key,
                    composer_id=100, wait_ms=200,
                ),
                None,
            )
        )
        assert served and served[0].status == pb.ResultChunk.READY
        assert b"".join(c.payload for c in served) == b"FROM3"
        assert "127.0.0.1:3" in peers.dialed
        assert "127.0.0.1:1" not in peers.dialed
    finally:
        svc.shutdown()


def test_wait_ms_zero_never_dials_peers(tmp_path, monkeypatch) -> None:
    """Review issue 2: peer pulls use wait_ms=0 -- a relay answering one
    must NOT fan out to ITS peers, or every pull becomes a mesh-wide
    probe (real clients always long-poll with wait_ms > 0)."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        peers = _RecordingPeers({"127.0.0.1:2": [_ready_chunk()]})
        svc._peer_stub = peers
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key="csrda-g-f13b1",
                    composer_id=100, wait_ms=0,
                ),
                None,
            )
        )
        assert served and served[-1].status == pb.ResultChunk.NOT_READY
        assert peers.dialed == []
    finally:
        svc.shutdown()


def test_peer_terminal_deferred_behind_payload(tmp_path, monkeypatch) -> None:
    """Review issue 1: a non-owner's expired/poison marker must NOT be
    cached while another peer holds the committed payload -- first-READY
    is only authoritative when the single hashed committer is the only
    peer dialed."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    for expired_ep, payload_ep in (
        ("127.0.0.1:2", "127.0.0.1:3"),
        ("127.0.0.1:3", "127.0.0.1:2"),
    ):
        svc = _mirror_servicer(str(tmp_path / f"s-{payload_ep[-1]}.db"))
        try:
            svc._run("run")
            key = "csrda-g-f17b4"
            expired = pb.ResultChunk(
                header=pb.Header(dtype="expired"),
                status=pb.ResultChunk.READY,
                payload=b"",
            )
            peers = _RecordingPeers(
                {
                    expired_ep: [expired],
                    payload_ep: [_ready_chunk(b"REAL")],
                }
            )
            svc._peer_stub = peers
            served = list(
                svc.FetchResult(
                    pb.ResultRequest(
                        run_id="run", round_key=key,
                        composer_id=100, wait_ms=300,
                    ),
                    None,
                )
            )
            assert served and served[0].status == pb.ResultChunk.READY
            assert b"".join(c.payload for c in served) == b"REAL", (
                f"expired@{expired_ep} shadowed the payload@{payload_ep}"
            )
            row = svc.store.load_round(run_id="run", round_key=key)
            assert row is not None and row["dtype"] != "expired"
        finally:
            svc.shutdown()


def test_all_peers_terminal_persists_diagnosis(tmp_path, monkeypatch) -> None:
    """Review issue 5: after the FULL walk produced no payload, the owner's
    terminal must be mirrored -- NOT_READY-forever on a legitimately
    fenced round is the ae66 spiral."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        key = "csrda-g-f19b5"
        term = pb.ResultChunk(
            header=pb.Header(dtype="terminal:empty"),
            status=pb.ResultChunk.READY,
            payload=b"",
        )
        peers = _RecordingPeers(
            {"127.0.0.1:2": [term], "127.0.0.1:3": [term]}
        )
        svc._peer_stub = peers
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key=key,
                    composer_id=100, wait_ms=300,
                ),
                None,
            )
        )
        assert served and served[0].status == pb.ResultChunk.READY
        assert served[0].header.dtype == "terminal:empty"
        assert len(peers.dialed) == 2, "both peers walked before persisting"
    finally:
        svc.shutdown()


def test_rpc_error_falls_through_to_next_peer(tmp_path, monkeypatch) -> None:
    """Review issue 4: a dead hash pick must not stop the walk -- the true
    owner may be the NEXT peer."""
    import grpc

    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")

    class _DeadStub:
        def FetchResult(self, req, timeout=None):
            raise grpc.RpcError("unreachable")

    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        key = "csrda-g-f23b6"
        class _AliveStub:
            def FetchResult(self, req, timeout=None):
                return iter([_ready_chunk(b"ALIVE")])

        def _stub(endpoint):
            if endpoint == "127.0.0.1:2":
                return _DeadStub()
            return _AliveStub()

        svc._peer_stub = _stub
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key=key,
                    composer_id=100, wait_ms=300,
                ),
                None,
            )
        )
        assert served and served[0].status == pb.ResultChunk.READY
        assert b"".join(c.payload for c in served) == b"ALIVE"
    finally:
        svc.shutdown()


def test_pull_rate_capped_per_key(tmp_path, monkeypatch) -> None:
    """Review issue 2: the shell-less wait loop spins at 0.05s; without the
    0.5s per-key cap a 200ms park would walk peers four times."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        svc._run("run")
        peers = _RecordingPeers({})  # every peer answers NOT_READY
        svc._peer_stub = peers
        served = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run", round_key="csrda-g-f29b7",
                    composer_id=100, wait_ms=250,
                ),
                None,
            )
        )
        assert served and served[-1].status == pb.ResultChunk.NOT_READY
        assert len(peers.dialed) <= 2, (
            f"one 0.5s-capped walk = at most 2 dials, saw {peers.dialed}"
        )
    finally:
        svc.shutdown()


def test_live_local_shell_suppresses_pull(tmp_path, monkeypatch) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb

    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = _mirror_servicer(str(tmp_path / "s.db"))
    try:
        state = svc._run("run")
        # Review issue 3: the skip must hold deadline or NOT -- after the
        # deadline the sweeper is about to commit our contributors, and a
        # peer's diagnosis imported here would retire our accumulator.
        for key, past_deadline in (
            ("csrda-g-f11b3", False),
            ("csrda-g-f11b4", True),
        ):
            rnd = _live_round(key)
            assert rnd.committed is None
            if past_deadline:
                rnd.deadline = time.monotonic() - 5.0
            with state.lock:
                state.rounds[key] = rnd
            peers = _RecordingPeers({"127.0.0.1:2": [_ready_chunk()]})
            svc._peer_stub = peers
            served = list(
                svc.FetchResult(
                    pb.ResultRequest(
                        run_id="run", round_key=key,
                        composer_id=100, wait_ms=150,
                    ),
                    None,
                )
            )
            if past_deadline:
                # The owner DECIDES its own past-deadline shell: the
                # zero-content round is tombstoned locally (terminal,
                # client-consumable) -- never resolved via a peer.
                assert served
                assert served[0].header.dtype.startswith("terminal:")
            else:
                assert (
                    served
                    and served[-1].status == pb.ResultChunk.NOT_READY
                )
            assert peers.dialed == [], (
                "an uncommitted local shell is OURS to decide (deadline "
                f"or not, past_deadline={past_deadline}); no dial"
            )
    finally:
        svc.shutdown()
