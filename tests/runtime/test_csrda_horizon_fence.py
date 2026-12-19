"""Horizon is a fetch cap, not a local skip (ae16 ref_hash_fork).

Also pins the ae17 empty-round live-grace skip: Fetch/fence minting a
zero-contributor csrda shell used to burn LIVE_COMMIT_GRACE (180s) with
missing=[0,1,2,3] before tombstone. Box-id arrival is the other half —
composer ids in `members` are not the same axis as csrda box ids.
"""

import time

from mesh.runtime.backbone.csrda_client import split_replay_horizon
from mesh.runtime.backbone.csrda_merge import CsrdaAccumulator
from mesh.runtime.backbone.server import (
    BackboneConfig,
    BackboneServicer,
    Member,
    Round,
)


def test_split_keeps_the_newest_horizon_and_fences_the_rest() -> None:
    overflow, kept = split_replay_horizon([1, 2, 3], 2)
    assert overflow == [1]
    assert kept == [2, 3]


def test_split_is_a_no_op_when_inside_the_horizon() -> None:
    overflow, kept = split_replay_horizon([1, 2], 2)
    assert overflow == []
    assert kept == [1, 2]


def test_split_zero_horizon_fences_everything() -> None:
    overflow, kept = split_replay_horizon([1, 2, 3], 0)
    assert overflow == [1, 2, 3]
    assert kept == []


def test_split_empty() -> None:
    overflow, kept = split_replay_horizon([], 2)
    assert overflow == []
    assert kept == []


def test_settle_missed_is_bandwidth_capped_never_fencing() -> None:
    """REWRITTEN for TRUNK_LANE_REDESIGN v7 (ae66): the horizon is a pure
    bandwidth cap -- settle fetches the OLDEST horizon-many boundaries and
    defers the rest; catch-up NEVER mass-fences (the old
    csrda_horizon_fenced path was the ae66 fleet-killer). The only client
    fence left is the single HEAD-hole closure inside _settle_one."""
    import inspect

    from mesh.runtime.backbone.csrda_client import BackboneCsrdaMerge

    src = inspect.getsource(BackboneCsrdaMerge.settle_missed)
    assert "csrda_horizon_deferred" in src
    assert "csrda_horizon_fenced" not in src
    assert "_fence(" not in src, "settle_missed must never fence"
    one = inspect.getsource(BackboneCsrdaMerge._settle_one)
    assert one.count("self._fence(") == 1, "exactly the head closure"


def _solo_servicer() -> BackboneServicer:
    return BackboneServicer(
        BackboneConfig(
            region="solo",
            self_endpoint="127.0.0.1:1",
            peers=(),
            store_path="",
        )
    )


def _four_live_nodes(state) -> None:
    now = time.monotonic()
    for node in range(4):
        state.members[100 + node] = Member(
            composer_id=100 + node,
            node_id=node,
            weight=1.0,
            region="solo",
            last_seen=now,
            live=True,
        )
    state.node_count = 4
    state.world_size = 4


def _empty_csrda_round(*, expired: bool) -> Round:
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
        round_key="csrda-testgen-f0b1",
        numel=acc.numel,
        dtype="opaque",
        created_at=now - 30.0,
        deadline=now - 1.0 if expired else now + 60.0,
        local=acc,
        merge="csrda",
    )


def test_empty_expired_round_skips_live_grace(monkeypatch) -> None:
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180")
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_SHORT_S", "20")
    svc = _solo_servicer()
    try:
        state = svc._run("run")
        _four_live_nodes(state)
        rnd = _empty_csrda_round(expired=True)
        state.rounds[rnd.round_key] = rnd
        committed = svc._try_commit(state, rnd)
        assert committed is False
        assert rnd.live_grace_used is False
        assert rnd.fenced is True
        assert rnd.round_key not in state.rounds
        assert svc._metrics.get("rounds_tombstoned_empty", 0.0) >= 1.0
    finally:
        svc.shutdown()


def test_straggler_round_still_takes_live_grace(monkeypatch) -> None:
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180")
    svc = _solo_servicer()
    try:
        state = svc._run("run")
        _four_live_nodes(state)
        rnd = _empty_csrda_round(expired=True)
        rnd.local._boxes[0] = (1.0, 1, 1)
        rnd.local._composers.add(100)
        state.rounds[rnd.round_key] = rnd
        committed = svc._try_commit(state, rnd)
        assert committed is False
        assert rnd.live_grace_used is True
        assert rnd.fenced is False
        assert rnd.round_key in state.rounds
        assert svc._metrics.get("rounds_tombstoned_empty", 0.0) == 0.0
    finally:
        svc.shutdown()


def test_contributor_boxes_count_as_arrived() -> None:
    svc = _solo_servicer()
    try:
        state = svc._run("run")
        _four_live_nodes(state)
        rnd = _empty_csrda_round(expired=True)
        for box in range(4):
            rnd.local._boxes[box] = (1.0, 1, 1)
        missing = svc._missing_live_contributor_nodes(state, rnd)
        assert missing == []
    finally:
        svc.shutdown()


def test_composer_only_arrival_used_to_look_empty() -> None:
    svc = _solo_servicer()
    try:
        state = svc._run("run")
        _four_live_nodes(state)
        rnd = _empty_csrda_round(expired=True)
        # Composers 100-103 are in members, but csrda tracks boxes.
        # Without contributor_boxes this looked like missing=[0,1,2,3].
        rnd.local._composers.update({100, 101, 102, 103})
        missing_without_boxes = svc._missing_live_contributor_nodes(state, rnd)
        # composers map through members -> node_ids, so this path is also
        # sufficient when the composer is already registered.
        assert missing_without_boxes == []
        rnd.local._composers.clear()
        missing_empty = svc._missing_live_contributor_nodes(state, rnd)
        assert missing_empty == [0, 1, 2, 3]
    finally:
        svc.shutdown()


def test_peer_partial_boxes_count_as_arrived() -> None:
    svc = _solo_servicer()
    try:
        state = svc._run("run")
        _four_live_nodes(state)
        rnd = _empty_csrda_round(expired=True)
        partial = CsrdaAccumulator(
            fragment_id=0,
            boundary_index=1,
            block_size=8,
            geometry_hash=1,
            semantic_hash=1,
            topology_digest=1,
            key_shapes=[(8, 0)],
            allocate=False,
        )
        for box in (0, 1, 3):
            partial._boxes[box] = (1.0, 1, 1)
        rnd.peer_partials["relay_d"] = partial
        missing = svc._missing_live_contributor_nodes(state, rnd)
        assert missing == [2]
    finally:
        svc.shutdown()


def test_empty_peer_partial_shell_skips_live_grace(monkeypatch) -> None:
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180")
    svc = _solo_servicer()
    try:
        state = svc._run("run")
        _four_live_nodes(state)
        rnd = _empty_csrda_round(expired=True)
        rnd.peer_partials["relay_d"] = CsrdaAccumulator(
            fragment_id=0,
            boundary_index=1,
            block_size=8,
            geometry_hash=1,
            semantic_hash=1,
            topology_digest=1,
            key_shapes=[(8, 0)],
            allocate=False,
        )
        committed = svc._try_commit(state, rnd)
        assert committed is False
        assert rnd.live_grace_used is False
        assert rnd.fenced is True
        assert svc._metrics.get("rounds_tombstoned_empty", 0.0) >= 1.0
    finally:
        svc.shutdown()


def test_csrda_region_complete_counts_boxes_across_member_region(
    monkeypatch,
) -> None:
    """ae31: 3-peer digest set + MESH_BACKBONE_REGION=relay_d made relay_c
    expect zero CSRDA contributors, so have_all never fired."""
    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    svc = BackboneServicer(
        BackboneConfig(
            region="relay_c",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2",),
            store_path="",
        )
    )
    try:
        state = svc._run("run")
        now = time.monotonic()
        for node in range(4):
            state.members[100 + node] = Member(
                composer_id=100 + node,
                node_id=node,
                weight=1.0,
                region="relay_d",
                last_seen=now,
                live=True,
            )
        state.node_count = 4
        state.world_size = 4
        rnd = _empty_csrda_round(expired=False)
        rnd.deadline = time.monotonic() + 60.0
        for box in range(4):
            rnd.local._boxes[box] = (1.0, 1, 1)
        assert svc._region_complete(state, rnd) is True
        rnd.merge = "mean"
        # Dest-split home owns mean/tree planes too (ae32 300s timeouts
        # were hashed committer skip, not a region-filter miss).
        assert svc._region_complete(state, rnd) is True
    finally:
        svc.shutdown()


def test_csrda_single_home_have_all_does_not_wait_for_peer_partials(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", "1")
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    svc = BackboneServicer(
        BackboneConfig(
            region="relay_c",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2",),
            store_path="",
        )
    )
    try:
        state = svc._run("run")
        now = time.monotonic()
        for node in range(4):
            state.members[100 + node] = Member(
                composer_id=100 + node,
                node_id=node,
                weight=1.0,
                region="relay_d",
                last_seen=now,
                live=True,
            )
        state.node_count = 4
        rnd = _empty_csrda_round(expired=False)
        rnd.deadline = time.monotonic() + 60.0
        for box in range(4):
            rnd.local._boxes[box] = (1.0, 1, 1)
            rnd.local._composers.add(100 + box)
        state.rounds[rnd.round_key] = rnd
        # Without SINGLE_HOME, 2 backbones + no peer partials => not have_all.
        # With it, 4 local boxes complete the dest-split home.
        assert svc._region_complete(state, rnd) is True
        hashed_peer = None
        for boundary in range(1, 64):
            key = f"csrda-testgen-f0b{boundary}"
            if svc.committer_for(key) != svc.self_endpoint:
                hashed_peer = key
                break
        assert hashed_peer is not None
        # ae32: hashed committer skip let fences forward UNKNOWN and
        # tree planes 300s-timeout. Plane home is always the committer.
        assert svc._is_committer(hashed_peer) is True
        assert svc._is_committer("router-g0-ae32-f1r4") is True
    finally:
        svc.shutdown()


def test_fetch_result_store_lock_is_not_ready(monkeypatch, tmp_path):
    """ae35: sqlite 'database is locked' in load_round used to escape the
    gRPC handler as StatusCode.UNKNOWN and latch the CSRDA hard-failure
    budget. Serve NOT_READY so the client retries."""
    monkeypatch.setenv("MESH_BACKBONE_PLANE_HOME", "1")
    from mesh.runtime.backbone import backbone_pb2 as pb

    store_path = str(tmp_path / "state.db")
    svc = BackboneServicer(
        BackboneConfig(
            region="relay_d",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2",),
            store_path=store_path,
        )
    )
    try:
        def _boom(**_kwargs):
            raise RuntimeError("database is locked")

        svc.store.load_round = _boom  # type: ignore[method-assign]
        chunks = list(
            svc.FetchResult(
                pb.ResultRequest(
                    run_id="run",
                    round_key="csrda-ae35-f0b1",
                    wait_ms=0,
                ),
                None,
            )
        )
        assert chunks
        assert chunks[0].status == pb.ResultChunk.NOT_READY
    finally:
        svc.shutdown()


def test_dest_split_register_does_not_block_on_peer_propagate(monkeypatch) -> None:
    monkeypatch.setenv("MESH_BACKBONE_PLANE_HOME", "1")
    from mesh.runtime.backbone import backbone_pb2 as pb

    svc = BackboneServicer(
        BackboneConfig(
            region="relay_c",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2",),
            store_path="",
        )
    )
    try:
        ack = svc.Register(
            pb.MembershipRequest(
                run_id="run",
                composer_id=100,
                node_id=0,
                weight=1.0,
                region="relay_d",
                world_size=4,
                node_count=4,
            ),
            None,
        )
        assert ack.accepted is True
    finally:
        svc.shutdown()


def test_dest_split_fanout_stores_for_relay_d_region_members(monkeypatch) -> None:
    """ae38: relay_c owner home saw 4 JOINs all region=relay_d, then
    `_accept_fanout` filtered them out (member.region != relay_c) and
    Relora quorum stayed nodes=1/4."""
    monkeypatch.setenv("MESH_BACKBONE_PLANE_HOME", "1")
    monkeypatch.setenv("MESH_BACKBONE_NODE_LEVEL_STATE", "1")
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.server import _FANOUT_ALL_SLOT

    svc = BackboneServicer(
        BackboneConfig(
            region="relay_c",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2",),
            store_path="",
        )
    )
    try:
        now = time.monotonic()
        for node in range(4):
            cid = node * 8
            svc._run("run").members[cid] = Member(
                composer_id=cid,
                node_id=node,
                weight=1.0,
                region="relay_d",
                last_seen=now,
                live=True,
            )
        payload = b"fold-state"
        ack = svc.Deliver(
            iter(
                [
                    pb.Frame(
                        header=pb.Header(
                            run_id="run",
                            composer_id=0,
                            dest_composer=_FANOUT_ALL_SLOT,
                            kind="state",
                            total_bytes=len(payload),
                            dtype="opaque",
                            idempotency_key="s1",
                        ),
                        payload=payload,
                    )
                ]
            ),
            None,
        )
        assert ack.accepted, ack.error
        # sender node 0 excluded; 3 other node leaders stored
        assert ack.sequence == 3, ack.sequence
    finally:
        svc.shutdown()


def _peered_relay_c(*, fabric_bus=None):
    svc = BackboneServicer(
        BackboneConfig(
            region="relay_c",
            self_endpoint="127.0.0.1:1",
            peers=("127.0.0.1:2",),
            store_path="",
        )
    )
    svc.fabric_bus = fabric_bus
    now = time.monotonic()
    svc._run("run").members[5] = Member(
        composer_id=5,
        node_id=0,
        weight=1.0,
        region="relay_d",
        last_seen=now,
        live=True,
    )
    return svc


def _deliver_evidence(svc):
    from mesh.runtime.backbone import backbone_pb2 as pb

    payload = b"cross-node-evidence"
    relayed = []

    def _relay(header, payload, region):
        relayed.append(region)
        return pb.DeliverAck(accepted=True, sequence=99)

    svc._relay = _relay
    ack = svc.Deliver(
        iter(
            [
                pb.Frame(
                    header=pb.Header(
                        run_id="run",
                        composer_id=12,
                        dest_composer=5,
                        kind="evidence_batch",
                        total_bytes=len(payload),
                        dtype="opaque",
                        idempotency_key="ev-ae47",
                    ),
                    payload=payload,
                )
            ]
        ),
        None,
    )
    return ack, relayed, payload


def test_fabric_evidence_stays_on_owner_home_when_member_region_is_relay_d(
    monkeypatch,
) -> None:
    """ae47: Poll hits CHANNEL_PEERS owner home; region-relay must not
    move evidence to relay_d just because every trainer JOINed as relay_d.
    PLANE_HOME unset is the relay-respawn default — fabric_bus is enough.
    """
    monkeypatch.delenv("MESH_BACKBONE_PLANE_HOME", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", raising=False)
    svc = _peered_relay_c(fabric_bus=object())
    try:
        ack, relayed, payload = _deliver_evidence(svc)
        assert ack.accepted, ack.error
        assert relayed == []
        box = svc._run("run").mailbox(5)
        assert len(box.items) == 1
        assert list(box.items.values())[0].payload == payload
    finally:
        svc.shutdown()


def test_grpc_era_evidence_still_region_relays_without_fabric_bus(
    monkeypatch,
) -> None:
    monkeypatch.delenv("MESH_BACKBONE_PLANE_HOME", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_CSRDA_SINGLE_HOME", raising=False)
    svc = _peered_relay_c(fabric_bus=None)
    try:
        ack, relayed, _payload = _deliver_evidence(svc)
        assert ack.accepted, ack.error
        assert relayed == ["relay_d"]
        assert len(svc._run("run").mailbox(5).items) == 0
    finally:
        svc.shutdown()
