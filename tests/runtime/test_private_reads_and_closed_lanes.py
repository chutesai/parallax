"""Trunk-home reads that only the home syncer and peer relays make, and the
lanes that have no caller authentication at all, under a sealed relay policy.

Two real relay servers (r0 = home relay of fragment 0, r1 = its mirror),
signed trunk auth required, relay policy sealed. A separate ATTACKER client
holds an admitted learner's own valid key (its trunk submit is accepted in
the same test). Checked:

  * TrunkGetCheckpoint, TrunkCheckpointState, TrunkVersionState and
    TrunkHomeFetchBlob refuse the attacker on both relays, in every header
    shape it can produce; no checkpoint payload and no offer packet leaks;
  * the home syncer still reads (its calls now carry the home's signature),
    directly and through the mirror; a peer relay still reads with its
    relay identity; a relay dropped from the signed set is refused;
  * TrunkOffer, TrunkPutBlob, EscrowKeyframe and ReleaseEscrow (no caller
    authentication exists for them) are closed under the sealed policy.
"""
from __future__ import annotations

from types import SimpleNamespace

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import relay_caller_auth as rca
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from tests.runtime.test_s98_relay_rpc_auth import (
    HOLDER_ID,
    RUN_ID,
    _TwoRelayCluster,
    _kw,
    _learner_is_admitted,
    _make_checkpoint,
    _make_sample_envelope,
)


def _seal_relay_policy(c: _TwoRelayCluster) -> None:
    """Attach a relay runtime with a sealed relay policy to both servers."""
    seeds = {c.relay0_peer: (c.relay0_seed, c.relay0_pub), c.relay1_peer: (c.relay1_seed, c.relay1_pub)}
    for svc, peer in ((c.svc0, c.relay0_peer), (c.svc1, c.relay1_peer)):
        seed, pub = seeds[peer]
        runtime = SimpleNamespace(
            ro={
                "run_id": RUN_ID,
                "trunk_authority": "legacy_home",
                "legacy_trunk_home": {"v": 1, "run_id": RUN_ID, "relays": list(c.relays), "expert_lane": True},
                "relay_tier_policy": {"v": 1},
            },
            node=SimpleNamespace(seed=seed, node_pubkey=pub, peer_id=peer),
            _active_learner_tier_relays=lambda: dict(c.relay_set),
        )
        svc.dyn_dispatcher = SimpleNamespace(
            context=SimpleNamespace(relay_runtime=runtime),
            close_store_when_idle=lambda store: store.close(),
        )


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    c = _TwoRelayCluster(tmp_path, monkeypatch)
    _seal_relay_policy(c)
    try:
        yield c
    finally:
        c.close()


def _attacker_mds(cluster, rpc: str, detail: dict, request):
    """The learner's home-header forgeries plus its relay-statement forgeries and flags."""
    flags = [("x-mesh-trunk-peer-sync", "1"), ("x-mesh-trunk-env-replica", "1")]
    out = list(cluster.attacker_mds(rpc, detail))
    for audience in (cluster.relay0_peer, cluster.relay1_peer):
        stmt = rca.sign_call(
            cluster.learner_seed, run_id=RUN_ID, method=rpc, audience=audience,
            digest=rca.request_digest(request),
        )
        out.append((f"learner-key relay statement to {audience.hex()[-6:]}", [(rca.METADATA_KEY, stmt)]))
    out.append(("flags only", flags))
    out.extend((label + " + flags", list(md or []) + flags) for label, md in list(out[:4]))
    return out


def _denied(call) -> None:
    got: list = []
    with pytest.raises(grpc.RpcError) as err:
        res = call()
        got.extend(res if hasattr(res, "__iter__") and not hasattr(res, "ListFields") else [res])
    assert got == [], "bytes leaked before the refusal"
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED, err.value
    assert "auth_rejected:" in (err.value.details() or ""), err.value.details()


def test_home_only_reads_refuse_an_admitted_learner_and_serve_home_and_relays(cluster):
    grant = cluster.home_transport.lease([0], genesis={0: "0" * 32})
    _learner_is_admitted(cluster, "victim-offer")
    _env, pkts = _make_sample_envelope(0, cluster.learner_nid, cluster.relays, offer_id="victim-offer")
    packet_cid = BlobStore.cid_of(pkts[0][2])
    ckpt, payloads = _make_checkpoint(0, version=1, relays=cluster.relays, term=grant.term)
    ckpt["roster_epoch"] = 0
    state = cluster.home_transport.put_checkpoint(ckpt, payloads, wait_replicas=1, wait_timeout_s=10.0)
    assert state["stored"] and state["replicas"] >= 1, state

    reads = [
        ("TrunkGetCheckpoint", pb.TrunkCheckpointRequest(run_id=RUN_ID, fragment_id=0, version=-1, metadata_only=False),
         {"fragment_id": 0, "version": -1, "metadata_only": False}),
        ("TrunkGetCheckpoint", pb.TrunkCheckpointRequest(run_id=RUN_ID, fragment_id=0, version=-1, metadata_only=True),
         {"fragment_id": 0, "version": -1, "metadata_only": True}),
        ("TrunkHomeFetchBlob", pb.TrunkBlobRequest(run_id=RUN_ID, cid=packet_cid), {"cid": packet_cid}),
        ("TrunkHomeFetchBlob", pb.TrunkBlobRequest(run_id=RUN_ID, cid=ckpt["u_cid"]), {"cid": ckpt["u_cid"]}),
        ("TrunkCheckpointState", pb.TrunkCheckpointStateRequest(run_id=RUN_ID, fragment_id=0, version=-1),
         {"fragment_id": 0, "version": -1}),
        ("TrunkVersionState", pb.TrunkVersionStateRequest(run_id=RUN_ID, fragment_id=0, version=1),
         {"fragment_id": 0, "version": 1}),
    ]
    refused = 0
    for name, stub, svc in (("home", cluster.stub0, cluster.svc0), ("mirror", cluster.stub1, cluster.svc1)):
        for rpc, req, detail in reads:
            for label, md in _attacker_mds(cluster, rpc, detail, req):
                before = svc._metrics.get("trunk_private_read_refused", 0.0)
                method = getattr(stub, rpc)
                if rpc in ("TrunkGetCheckpoint", "TrunkHomeFetchBlob"):
                    _denied(lambda: list(method(req, timeout=5.0, **_kw(md))))
                else:
                    _denied(lambda: method(req, timeout=5.0, **_kw(md)))
                assert svc._metrics.get("trunk_private_read_refused", 0.0) == before + 1, (name, rpc, label)
                refused += 1
    assert refused == 2 * len(reads) * 11

    # A home signature for a DIFFERENT read does not open this one.
    other = cluster.home_auth.rpc_metadata("TrunkHomeFetchBlob", {"cid": ckpt["u_cid"]})
    _denied(lambda: list(cluster.stub0.TrunkHomeFetchBlob(
        pb.TrunkBlobRequest(run_id=RUN_ID, cid=packet_cid), timeout=5.0, metadata=other,
    )))

    # Legitimate: the home syncer, directly at the home relay ...
    got = cluster.home_transport.get_checkpoint(0)
    assert got is not None and got[1]["u"] == payloads["u"]
    assert cluster.home_transport.checkpoint_state(0)["stored"]
    assert cluster.home_transport.version_state(0, 1)["outcome"] in ("absent", "uncommitted", "committed")
    assert cluster.home_transport.fetch_blob(packet_cid) == pkts[0][2]
    # ... and through the mirror (the mirror asks the home with its relay identity).
    via_mirror = RelaySyncerTransport(
        [cluster.ep1], run_id=RUN_ID, holder_id=HOLDER_ID, auth=cluster.home_auth, auto_renew=False,
    )
    try:
        ok_before = cluster.svc0._metrics.get("relay_caller_auth_ok", 0.0)
        assert via_mirror.version_state(0, 1)["outcome"] in ("absent", "uncommitted", "committed")
        assert cluster.svc0._metrics.get("relay_caller_auth_ok", 0.0) == ok_before + 1
        got = via_mirror.get_checkpoint(0)
        assert got is not None and got[1]["u"] == payloads["u"]
    finally:
        via_mirror.close()

    # Legitimate: a peer relay reading from the home relay with its relay identity.
    peer = cluster.svc1._peer_stub(cluster.ep0, grpc_only=True)
    frames = list(peer.TrunkGetCheckpoint(
        pb.TrunkCheckpointRequest(run_id=RUN_ID, fragment_id=0, version=-1, metadata_only=True), timeout=5.0,
    ))
    assert frames and frames[-1].found
    data = b"".join(bytes(c.payload) for c in peer.TrunkHomeFetchBlob(
        pb.TrunkBlobRequest(run_id=RUN_ID, cid=ckpt["u_cid"]), timeout=5.0,
    ))
    assert data == payloads["u"]

    # A relay dropped from the signed relay set loses the read.
    del cluster.relay_set[cluster.relay1_peer]
    _denied(lambda: list(peer.TrunkHomeFetchBlob(pb.TrunkBlobRequest(run_id=RUN_ID, cid=ckpt["u_cid"]), timeout=5.0)))


def test_lanes_without_caller_authentication_are_closed_under_a_sealed_relay_policy(cluster):
    _learner_is_admitted(cluster, "lanes-admitted")
    stub, svc = cluster.stub0, cluster.svc0

    def closed(call) -> None:
        with pytest.raises(grpc.RpcError) as err:
            call()
        assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED, err.value
        assert (err.value.details() or "").startswith("lane_closed:"), err.value.details()

    mds = [None, [("x-mesh-trunk-peer-sync", "1")], list(cluster.learner_auth.submit_metadata(
        *_make_sample_envelope(0, cluster.learner_nid, cluster.relays, offer_id="lanes-md")
    ))]
    for md in mds:
        closed(lambda: stub.EscrowKeyframe(
            pb.EscrowRequest(run_id=RUN_ID, key="k1", payload=b"P" * 4096, binding_json="{}"), timeout=5.0, **_kw(md),
        ))
        closed(lambda: stub.ReleaseEscrow(pb.EscrowRelease(run_id=RUN_ID, key=""), timeout=5.0, **_kw(md)))
        closed(lambda: stub.TrunkPutBlob(iter([pb.TrunkBlobFrame(
            header=pb.TrunkBlobHeader(run_id=RUN_ID, kind="snapshot", label="x", total_bytes=4), payload=b"evil",
        )]), timeout=5.0, **_kw(md)))
        closed(lambda: stub.TrunkOffer(iter([pb.TrunkOfferFrame(
            header=pb.TrunkOfferHeader(run_id=RUN_ID, binding_json="{}", total_bytes=4), payload=b"evil",
        )]), timeout=5.0, **_kw(md)))
    assert svc._metrics.get("unauthenticated_lane_refused", 0.0) == 4 * len(mds)
    assert svc.store.release_escrow(RUN_ID, "") == 0, "an attacker's escrow row was stored"


def test_without_a_sealed_relay_policy_the_reads_and_lanes_are_unchanged(tmp_path, monkeypatch):
    c = _TwoRelayCluster(tmp_path, monkeypatch)  # signed trunk auth on, NO relay policy
    try:
        grant = c.home_transport.lease([0], genesis={0: "0" * 32})
        ckpt, payloads = _make_checkpoint(0, version=1, relays=c.relays, term=grant.term)
        c.home_transport.put_checkpoint(ckpt, payloads, wait_replicas=1, wait_timeout_s=10.0)
        # As at the base commit: an uncredentialed read is served (a mirror
        # has no credential to present without relay caller authentication).
        frames = list(c.stub0.TrunkGetCheckpoint(
            pb.TrunkCheckpointRequest(run_id=RUN_ID, fragment_id=0, version=-1, metadata_only=True), timeout=5.0,
        ))
        assert frames and frames[-1].found
        assert c.stub0.TrunkCheckpointState(
            pb.TrunkCheckpointStateRequest(run_id=RUN_ID, fragment_id=0, version=-1), timeout=5.0,
        ).stored
        ack = c.stub0.EscrowKeyframe(
            pb.EscrowRequest(run_id=RUN_ID, key="k1", payload=b"P" * 64, binding_json="{}"), timeout=5.0,
        )
        assert not (ack.error or "").startswith("lane_closed:")
        assert c.svc0._metrics.get("trunk_private_read_refused", 0.0) == 0
        assert c.svc0._metrics.get("unauthenticated_lane_refused", 0.0) == 0
    finally:
        c.close()
