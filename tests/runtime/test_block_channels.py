"""Isolated block lanes: ctl / ckpt / 32 owner shards."""

from __future__ import annotations

from mesh.runtime.fabric.channels import (
    CKPT,
    CTL,
    OWNER,
    owner_index,
    route_block_push,
)


def test_owner_index_wraps_at_thirty_two():
    assert owner_index(0) == 0
    assert owner_index(31) == 31
    assert owner_index(32) == 0
    assert owner_index(47) == 15


def test_gdn2c_and_tree_ride_control():
    assert route_block_push(kind="contribute") == (CTL, None)
    assert route_block_push(kind="") == (CTL, None)


def test_csrda_rides_ckpt_home():
    assert route_block_push(kind="csrda") == (CKPT, None)
    assert route_block_push(merge="csrda") == (CKPT, None)
    assert route_block_push(round_key="csrda-gen-f0b1") == (CKPT, None)
    assert route_block_push(kind="csrda_topo:abc") == (CKPT, None)


def test_checkpoint_is_its_own_lane():
    assert route_block_push(kind="checkpoint") == (CKPT, None)
    assert route_block_push(kind="fleet_ckpt") == (CKPT, None)


def test_relora_evidence_uses_destination_owner():
    ch, owner = route_block_push(
        kind="evidence_batch", dest_composer=7, composer_id=3
    )
    assert ch == OWNER
    assert owner == 7


def test_state_fanout_uses_publishing_owner_not_sentinel():
    ch, owner = route_block_push(
        kind="state_batch", dest_composer=999_999, composer_id=19
    )
    assert ch == OWNER
    assert owner == 19


def test_owner_phase_is_one_shard_per_step():
    from mesh.model.federated_relora_controller import (
        expert_in_owner_phase,
        owner_phase_id,
    )

    world = 32
    for step in range(64):
        phase = owner_phase_id(step, world)
        assert phase == step % world
        owned = [e for e in range(160) if expert_in_owner_phase(e, step, world)]
        assert owned == list(range(phase, 160, world))
        assert len(owned) == 5


def test_live_nodes_waiting_skips_lane_trailers():
    from mesh.runtime.backbone.server import (
        lane_boundary,
        lane_family,
        live_nodes_waiting,
    )

    assert lane_family("rda-gather-gdn2c-g0-aa30-b140") == "gdn2c"
    assert lane_boundary("rda-gather-gdn2c-g0-aa30-b140") == 140
    assert lane_boundary("rda-gather-gdn2c-g0-aa30-b140-pr") == 140
    assert lane_boundary("csrda-c32-f19b10") == 10
    assert lane_family("csrda-c32-f19b10") == "csrda"
    # A last contributed b44, C/D are on b152: do not wait for A.
    assert live_nodes_waiting(
        expected={0, 1, 2, 3},
        arrived={0, 3},
        last_boundary={0: 148, 1: 44, 2: 148, 3: 152},
        this_boundary=152,
        lag=8,
    ) == [2]
    # Never-seen node still expected (startup).
    assert live_nodes_waiting(
        expected={0, 1},
        arrived={0},
        last_boundary={0: 32},
        this_boundary=32,
        lag=8,
    ) == [1]


def test_owner_join_is_node_leader_only():
    from mesh.runtime.backbone.client import should_register_plane_home

    assert should_register_plane_home("owner", composer_id=0, rank=0)
    assert should_register_plane_home("owner", composer_id=8, rank=0)
    assert should_register_plane_home("owner", composer_id=16, rank=1)
    assert not should_register_plane_home("owner", composer_id=1, rank=1)
    assert not should_register_plane_home("owner", composer_id=15, rank=7)
    assert should_register_plane_home("ckpt", composer_id=3, rank=0)
    assert not should_register_plane_home("ckpt", composer_id=3, rank=1)
    assert not should_register_plane_home("ctl", composer_id=0, rank=0)


def test_poll_channel_splits_topics_from_relora_composers():
    from mesh.runtime.fabric.channels import CTL, OWNER, poll_channel

    assert poll_channel(0) == OWNER
    assert poll_channel(31) == OWNER
    assert poll_channel(900_000) == CTL
    assert poll_channel(1_000_000) == CTL
    # step_heartbeat / fleet-checkpoint topic slots are 1e6 + hash.
    assert poll_channel(1_000_000 + 42) == CTL
    # RAP consensus topics are 2e6+ so dest-split Poll hits OWNER, not CTL.
    assert poll_channel(2_000_000) == OWNER
    assert poll_channel(2_000_000 + 42) == OWNER


def test_rap_kinds_ride_owner_home():
    from mesh.runtime.backbone.rap_server import rap_topic_slot
    from mesh.runtime.fabric.channels import OWNER, poll_channel, route_block_push

    slot = rap_topic_slot("router")
    assert slot >= 2_000_000
    assert slot < 2_100_000
    assert poll_channel(slot) == OWNER
    for kind in ("rap_contrib", "rap_consensus", "rap_window"):
        ch, owner = route_block_push(
            kind=kind, dest_composer=slot, composer_id=8
        )
        assert ch == OWNER, kind
        # Topic dest (>= FANOUT_ALL_SLOT): owner shard is the publisher.
        assert owner == 8 % 32


def test_dest_split_syncer_subscribes_only_homed_planes(monkeypatch):
    from mesh.runtime.fabric.planes import Plane, syncer_subscribe_planes

    monkeypatch.setenv("MESH_BACKBONE_PLANE_HOME", "1")
    monkeypatch.delenv("MESH_FABRIC_SUBSCRIBE_PLANES", raising=False)
    relay_d = {p.value for p in syncer_subscribe_planes("relay_d")}
    relay_c = {p.value for p in syncer_subscribe_planes("relay_c")}
    relay_m = {p.value for p in syncer_subscribe_planes("relay_m")}
    assert Plane.EXPERT.value not in relay_d
    assert Plane.CHECKPOINT.value not in relay_d
    assert Plane.EXPERT.value in relay_c
    assert Plane.CHECKPOINT.value in relay_c
    assert Plane.COLLECTIVE.value not in relay_c
    assert Plane.COLLECTIVE.value in relay_m
    assert Plane.EXPERT.value not in relay_m
    monkeypatch.delenv("MESH_BACKBONE_PLANE_HOME", raising=False)
    assert set(syncer_subscribe_planes("relay_d")) == set(Plane)


def test_relay_peer_ids_from_bootstrap_and_channel_peers(monkeypatch):
    from mesh.runtime.fabric.bus import relay_peer_ids

    monkeypatch.setenv(
        "MESH_FABRIC_BOOTSTRAP",
        "/ip4/1.1.1.1/tcp/4001/p2p/12D3ctlpeerxxxxxxxxxxxxxxxxxxxx,"
        "/ip4/2.2.2.2/tcp/4001/p2p/12D3ownerpeerxxxxxxxxxxxxxxxxxx",
    )
    monkeypatch.setenv(
        "MESH_FABRIC_CHANNEL_PEERS",
        "ctl=12D3ctlpeerxxxxxxxxxxxxxxxxxxxx,"
        "owner=12D3ownerpeerxxxxxxxxxxxxxxxxxx,"
        "ckpt=12D3ckptpeerxxxxxxxxxxxxxxxxxxx",
    )
    ids = relay_peer_ids()
    assert "12D3ctlpeerxxxxxxxxxxxxxxxxxxxx" in ids
    assert "12D3ownerpeerxxxxxxxxxxxxxxxxxx" in ids
    assert "12D3ckptpeerxxxxxxxxxxxxxxxxxxx" in ids


def test_channel_peers_map_each_family():
    import os

    from mesh.runtime.fabric.channels import channel_peers, peer_for_channel

    os.environ["MESH_FABRIC_CHANNEL_PEERS"] = (
        "ctl=12D3ctl,owner=12D3owner,ckpt=12D3ckpt"
    )
    try:
        assert channel_peers()["ctl"] == "12D3ctl"
        assert peer_for_channel("owner") == "12D3owner"
        assert peer_for_channel("ckpt") == "12D3ckpt"
        assert peer_for_channel("missing") == ""
    finally:
        os.environ.pop("MESH_FABRIC_CHANNEL_PEERS", None)


def test_stub_syncer_follows_channel_peers(monkeypatch):
    from mesh.runtime.fabric.stub import FabricStub

    monkeypatch.setenv(
        "MESH_FABRIC_CHANNEL_PEERS",
        "ctl=12D3KooWctlpeerxxxxxxxxxxxxxxxxxxxxxxx,"
        "owner=12D3KooWownerpeerxxxxxxxxxxxxxxxxxxxxx,"
        "ckpt=12D3KooWckptpeerxxxxxxxxxxxxxxxxxxxxxx",
    )

    class _Bus:
        peer_id = "t"

        def preferred_syncer(self):
            return "12D3preferred"

    stub = FabricStub(_Bus(), dest_peer="12D3preferred")
    assert stub._syncer("ctl").startswith("12D3KooWctl")
    assert stub._syncer("owner").startswith("12D3KooWowner")
    assert stub._syncer("ckpt").startswith("12D3KooWckpt")
    assert stub._syncer(None) == "12D3preferred"


def test_adapter_poll_refs_blobs_instead_of_hex():
    import json

    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.fabric.adapter import FakeContext, ServicerAdapter
    from mesh.runtime.fabric.protocol import Envelope, Kind
    from mesh.runtime.fabric.planes import Plane

    blob = b"x" * 8000
    header = pb.Header(kind="state", dest_composer=3, composer_id=1)

    class _Box:
        peer_id = "sync"

        def put(self, payload):
            assert payload == blob
            return "blake2b:pollcid"

        def push(self, peer, cid, payload, **_kw):
            return None

    class _Svc:
        def Poll(self, request, ctx):
            yield pb.PollItem(
                header=header, payload=blob, sequence=7, last_chunk=True
            )

    adapter = ServicerAdapter(_Box(), _Svc())
    req = pb.PollRequest(run_id="r", composer_id=3, cursor=0, max_items=8)
    sent = []

    def _send(env):
        sent.append(env)

    adapter.bus.send = _send  # type: ignore[method-assign]
    adapter._poll(
        Envelope(
            plane=Plane.EXPERT,
            kind=Kind.FETCH,
            src_peer="t",
            dst_peer="s",
            roster_epoch=0,
            payload=req.SerializeToString(),
            idempotency_key="poll:3:0",
        ),
        FakeContext("t"),
    )
    assert sent
    meta = json.loads(sent[0].payload.decode())
    assert meta["items"][0]["cid"] == "blake2b:pollcid"
    assert "inline" not in meta["items"][0]


def test_sidecar_push_url_names_the_lane():
    from mesh.runtime.fabric.sidecar import _url

    url = _url(
        "http://127.0.0.1:4101",
        "/push",
        {"peer": "12D3KooWabc", "cid": "blake2b:ab", "ch": "owner", "owner": 7},
    )
    assert "ch=owner" in url
    assert "owner=7" in url
