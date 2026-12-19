"""Relay-only RPCs refuse every caller that does not prove it is a relay in
the current signed relay set, whatever flag or header the caller sets.

Three real relay RPC servers on localhost under a sealed relay policy
(r0, r1 in the signed relay set; r2 is a relay process that was REMOVED from
the set and still holds its key). A separate ATTACKER client holds an
admitted learner's own valid key. Checked for each relay-only handler:

  * the attacker (no statement; a statement signed with its own learner
    key; a statement it "observed" replayed with another request, another
    method, another relay, or a second time; with and without the caller-set
    flags and headers) is refused and nothing is stored;
  * legitimate relay-to-relay traffic between r0 and r1 still passes
    (a membership copy, a relayed mailbox item, a regional partial);
  * the removed relay r2, calling with its real key, is refused, and a relay
    is refused as soon as the signed set no longer lists it.

Without a sealed relay policy nothing is signed or checked (last test).
"""
from __future__ import annotations

import socket
import time
from types import SimpleNamespace

import grpc
import pytest
from nacl.signing import SigningKey

from mesh.runtime.backbone import backbone_pb2 as pb, backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import relay_caller_auth as rca
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.wire import ids

RUN_ID = "run-fx-relay-caller"
SENDER_CID = 7                                   # the composer id the carried mailbox items name
SENDER_SEED = bytes(SigningKey(b"\x07" * 32))   # the node key of the member of the existing tier that holds it
SENDER_PUB = bytes(SigningKey(b"\x07" * 32).verify_key)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _keypair() -> tuple[bytes, bytes]:
    sk = SigningKey.generate()
    return bytes(sk), bytes(sk.verify_key)


class Cluster:
    """Three real BackboneServicer gRPC servers. ``sealed`` seals a relay policy."""

    def __init__(self, tmp_path, monkeypatch, *, sealed: bool = True) -> None:
        monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
        for name in ("MESH_BACKBONE_CSRDA_RELAYS", "MESH_BACKBONE_ENDPOINTS", "MESH_BACKBONE_VPC_ONLY"):
            monkeypatch.delenv(name, raising=False)
        self.ports = [_free_port() for _ in range(3)]
        self.eps = [f"127.0.0.1:{p}" for p in self.ports]
        self.keys = [_keypair() for _ in range(3)]
        self.peers = [ids.peer_id(pub) for _seed, pub in self.keys]
        # The current signed relay set as each relay runtime follows it:
        # r0 and r1 only. r2 is a relay that left the set and kept its key.
        self.relay_set = {self.peers[0]: self.keys[0][1], self.peers[1]: self.keys[1][1]}
        self.learner_seed, self.learner_pub = _keypair()
        regions = {f"r{i}": self.eps[i] for i in range(3)}
        self.servers, self.svcs = [], []
        for i in range(3):
            cfg = BackboneConfig(
                region=f"r{i}",
                self_endpoint=self.eps[i],
                peers=tuple(e for j, e in enumerate(self.eps) if j != i),
                port=self.ports[i],
                region_endpoints=regions,
                store_path=str(tmp_path / f"r{i}.sqlite"),
            )
            srv, svc = serve(cfg)
            ro = {
                "run_id": RUN_ID,
                "trunk_authority": "legacy_home",
                "legacy_trunk_home": {"v": 1, "run_id": RUN_ID, "relays": list(self.eps), "expert_lane": True},
            }
            if sealed:
                ro["relay_tier_policy"] = {"v": 1}
            seed, pub = self.keys[i]
            runtime = SimpleNamespace(
                ro=ro,
                node=SimpleNamespace(seed=seed, node_pubkey=pub, peer_id=self.peers[i]),
                _active_learner_tier_relays=lambda: dict(self.relay_set),
            )
            svc.dyn_dispatcher = SimpleNamespace(
                context=SimpleNamespace(relay_runtime=runtime),
                close_store_when_idle=lambda store: store.close(),
            )
            if sealed:
                # Seam, stated: these relays have no control store, so "which admitted member holds composer
                # id 7" is answered here instead of by the member directory.  Needed since the coordinator's
                # ruling 1 on the security lane: the item carried over the relay leg is signed by its sender
                # (an unsigned pub/sub item is refused on a public run, on every leg).
                svc._mailbox_member_pubkey = lambda _run, cid: SENDER_PUB if int(cid) == SENDER_CID else None
            self.servers.append(srv)
            self.svcs.append(svc)
        self.channels = [grpc.insecure_channel(e) for e in self.eps]
        # The attacker's own client connections: plain channels, its own key.
        self.attacker = [pb_grpc.BackboneStub(c) for c in self.channels]

    def close(self) -> None:
        for c in self.channels:
            c.close()
        for svc in self.svcs:
            svc.shutdown()
        for srv in self.servers:
            srv.stop(grace=0.5)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    c = Cluster(tmp_path, monkeypatch)
    try:
        yield c
    finally:
        c.close()


TOPIC = 1_000_000   # the first pub/sub topic slot


def _mail_frames(*, dest: int, key: str, payload: bytes = b"relayed-item", kind: str = "pubsub",
                 signed: bool = True):
    # (the item's kind is not what this file is about: it tests WHO may call the relay-to-relay leg. It
    #  used "state", then a control kind, then an UNSIGNED pub/sub message of the existing tier to a topic
    #  slot (the one item a relay took without a statement).  Since the coordinator's ruling 1 on the
    #  security lane a public run takes no unsigned pub/sub item either, on any leg: a relay's word is not
    #  an author.  So the item carried here, to topic slot TOPIC + dest, has its sender's statement: the
    #  member that holds composer id 7 signs it with its node key.  ``signed=False``: the item of a run
    #  that is not public, as before.)
    import hashlib

    from mesh.runtime.backbone import mailbox_auth as MA

    auth = MA.sign_member_deliver_auth(
        run_id=RUN_ID, composer_id=SENDER_CID, dest_composer=TOPIC + dest, idempotency_key=key,
        payload_digest=hashlib.sha256(payload).digest(), seed=SENDER_SEED,
    ) if signed else b""
    header = pb.Header(
        run_id=RUN_ID, composer_id=SENDER_CID, node_id=SENDER_CID, dest_composer=TOPIC + dest, idempotency_key=key,
        kind=kind, total_bytes=len(payload), dtype="opaque", signed_rpc_auth=auth,
    )
    return [pb.Frame(header=header, payload=payload)]


def _partial_frames(round_key: str, blob: bytes = b"\x00" * 8):
    header = pb.Header(
        run_id=RUN_ID, round_key=round_key, dtype="f32", total_bytes=len(blob), is_partial=True, merge="mean",
    )
    return [pb.Frame(header=header, payload=blob)]


def _register(stub, composer: int, region: str, *, relayed: bool = False, metadata=None):
    return stub.Register(
        pb.MembershipRequest(
            run_id=RUN_ID, composer_id=composer, node_id=composer, weight=1.0, region=region, relayed=relayed,
        ),
        timeout=5.0, metadata=metadata,
    )


def _poll(stub, composer: int) -> list[bytes]:
    out = []
    for item in stub.Poll(pb.PollRequest(run_id=RUN_ID, composer_id=composer, max_items=16), timeout=5.0):
        out.append(bytes(item.payload))
    return out


def _attacker_statements(cluster, method: str, first_message, audience: bytes):
    """Every header an admitted learner can produce with its own valid key."""
    own = rca.sign_call(
        cluster.learner_seed, run_id=RUN_ID, method=method, audience=audience,
        digest=rca.request_digest(first_message),
    )
    flags = [("x-mesh-relayed", "1"), ("x-mesh-trunk-env-replica", "1"), ("x-mesh-trunk-peer-sync", "1")]
    return [
        ("no statement", None),
        ("flags only", list(flags)),
        ("statement signed with the learner key", [(rca.METADATA_KEY, own)]),
        ("learner-key statement plus flags", [(rca.METADATA_KEY, own), *flags]),
        ("garbage statement", [(rca.METADATA_KEY, b"\xa0")]),
    ]


def _relay_deliver_refused(stub, frames, metadata) -> str:
    with pytest.raises(grpc.RpcError) as err:
        stub.RelayDeliver(iter(frames), timeout=5.0, metadata=metadata)
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED, err.value
    assert "relay_caller_auth:" in (err.value.details() or ""), err.value.details()
    return err.value.details()


def test_relay_deliver_refuses_an_admitted_learner_and_passes_a_relay(cluster):
    r0 = cluster.svcs[0]
    assert _register(cluster.attacker[0], 1, "r0").accepted  # a learner's own Register still works
    # Attacker: every header shape, straight at the relay-only RPC.
    for n, (label, md) in enumerate(_attacker_statements(
        cluster, "RelayDeliver", _mail_frames(dest=1, key="atk-0")[0], cluster.peers[0],
    )):
        frames = _mail_frames(dest=1, key="atk-0")
        before = r0._metrics.get("relay_caller_auth_rejected", 0.0)
        _relay_deliver_refused(cluster.attacker[0], frames, md)
        assert r0._metrics.get("relay_caller_auth_rejected", 0.0) == before + 1, label
    assert _poll(cluster.attacker[0], TOPIC + 1) == [], "an attacker's relayed item was stored"

    # Legitimate: r1 forwards an item for composer 1 to r0 over its peer channel.
    ack = cluster.svcs[1]._peer_stub(cluster.eps[0]).RelayDeliver(
        iter(_mail_frames(dest=1, key="legit-1", payload=b"from-relay-1")), timeout=5.0,
    )
    assert ack.accepted, ack
    assert _poll(cluster.attacker[0], TOPIC + 1) == [b"from-relay-1"]
    assert r0._metrics.get("relay_caller_auth_ok", 0.0) >= 1


def test_register_relayed_flag_is_honoured_only_for_a_relay(cluster):
    r1 = cluster.svcs[1]
    # Legitimate: a learner registers at r0; r0 tells its peers (signed).
    assert _register(cluster.attacker[0], 5, "r0").accepted
    assert r1._run(RUN_ID).members.get(5) is not None, "r0's signed membership copy did not reach r1"
    # Attacker sets the relayed flag itself.
    req = pb.MembershipRequest(run_id=RUN_ID, composer_id=66, node_id=66, weight=1.0, region="r0", relayed=True)
    for label, md in _attacker_statements(cluster, "Register", req, cluster.peers[1]):
        resp = cluster.attacker[1].Register(req, timeout=5.0, metadata=md)
        assert not resp.accepted, label
        assert resp.error.startswith("relay_caller_auth:"), (label, resp.error)
    assert r1._run(RUN_ID).members.get(66) is None


def test_exchange_partial_refuses_an_admitted_learner_and_passes_a_relay(cluster):
    r0 = cluster.svcs[0]
    for label, md in _attacker_statements(
        cluster, "ExchangePartial", _partial_frames("fam:0:1")[0], cluster.peers[0],
    ):
        ack = cluster.attacker[0].ExchangePartial(iter(_partial_frames("fam:0:1")), timeout=5.0, metadata=md)
        assert not ack.accepted, label
        assert ack.error.startswith("relay_caller_auth:"), (label, ack.error)
    assert "fam:0:1" not in r0._run(RUN_ID).rounds, "an attacker's partial opened a round"
    # Legitimate: r1 ships a partial to r0; the caller check passes (whatever
    # the merge then decides about this synthetic partial).
    ok_before = r0._metrics.get("relay_caller_auth_ok", 0.0)
    ack = cluster.svcs[1]._peer_stub(cluster.eps[0]).ExchangePartial(iter(_partial_frames("fam:0:2")), timeout=5.0)
    assert not (ack.error or "").startswith("relay_caller_auth:"), ack.error
    assert r0._metrics.get("relay_caller_auth_ok", 0.0) == ok_before + 1


def test_a_relay_outside_the_signed_set_is_refused(cluster):
    r0, r1, r2 = cluster.svcs
    assert _register(cluster.attacker[0], 1, "r0").accepted
    # r2 was removed from the signed relay set but still runs with its key.
    # (a) through its own peer channel: r0 names itself, r2 signs, r0 refuses.
    with pytest.raises(grpc.RpcError) as err:
        r2._peer_stub(cluster.eps[0]).RelayDeliver(iter(_mail_frames(dest=1, key="r2-a")), timeout=5.0)
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED
    assert "not in the current signed relay set" in err.value.details()
    # (b) the same with a hand-made statement from r2's real key.
    frames = _mail_frames(dest=1, key="r2-b")
    stmt = rca.sign_call(
        cluster.keys[2][0], run_id=RUN_ID, method="RelayDeliver", audience=cluster.peers[0],
        digest=rca.request_digest(frames[0]),
    )
    assert "not in the current signed relay set" in _relay_deliver_refused(
        cluster.attacker[0], frames, [(rca.METADATA_KEY, stmt)],
    )
    # (c) r1 is in the set and passes; once the signed set drops it, it is refused.
    assert r1._peer_stub(cluster.eps[0]).RelayDeliver(iter(_mail_frames(dest=1, key="r1-in")), timeout=5.0).accepted
    del cluster.relay_set[cluster.peers[1]]
    with pytest.raises(grpc.RpcError) as err:
        r1._peer_stub(cluster.eps[0]).RelayDeliver(iter(_mail_frames(dest=1, key="r1-out")), timeout=5.0)
    assert err.value.code() == grpc.StatusCode.PERMISSION_DENIED
    assert len(_poll(cluster.attacker[0], TOPIC + 1)) == 1, "only the in-set relay's item may be stored"
    # A relay does not sign for an endpoint that is not a relay in the set:
    # r0 asked to call r2 sends no statement at all (r2 would see none).
    assert r0._relay_peer_audience((cluster.eps[2], ""), cluster.channels[2]) is None


def test_an_observed_statement_cannot_be_reused(cluster):
    """A relay's genuine statement, as someone on the wire would capture it,
    works once for its own request at its own audience and nowhere else."""
    assert _register(cluster.attacker[0], 1, "r0").accepted
    frames = _mail_frames(dest=1, key="obs-1", payload=b"genuine")
    observed = rca.sign_call(
        cluster.keys[1][0], run_id=RUN_ID, method="RelayDeliver", audience=cluster.peers[0],
        digest=rca.request_digest(frames[0]),
    )
    md = [(rca.METADATA_KEY, observed)]
    # other bytes under the observed statement
    assert "does not match this request" in _relay_deliver_refused(
        cluster.attacker[0], _mail_frames(dest=1, key="obs-1", payload=b"POISONED"), md,
    )
    # another relay (audience)
    assert "another relay" in _relay_deliver_refused(cluster.attacker[1], frames, md)
    # another relay-only method
    ack = cluster.attacker[0].ExchangePartial(iter(frames), timeout=5.0, metadata=md)
    assert not ack.accepted and "another method" in ack.error, ack
    # the genuine call itself passes once ...
    assert cluster.attacker[0].RelayDeliver(iter(frames), timeout=5.0, metadata=md).accepted
    # ... and the same statement a second time is a replay.
    assert "replay" in _relay_deliver_refused(cluster.attacker[0], frames, md)
    # a statement older than the skew window
    old = rca.sign_call(
        cluster.keys[1][0], run_id=RUN_ID, method="RelayDeliver", audience=cluster.peers[0],
        digest=rca.request_digest(frames[0]), now_ms=int(time.time() * 1000) - 10 * rca.DEFAULT_MAX_SKEW_MS,
    )
    assert "skew window" in _relay_deliver_refused(cluster.attacker[0], frames, [(rca.METADATA_KEY, old)])
    # a statement for another run
    other = rca.sign_call(
        cluster.keys[1][0], run_id="some-other-run", method="RelayDeliver", audience=cluster.peers[0],
        digest=rca.request_digest(frames[0]),
    )
    assert "another run" in _relay_deliver_refused(cluster.attacker[0], frames, [(rca.METADATA_KEY, other)])
    assert _poll(cluster.attacker[0], TOPIC + 1) == [b"genuine"]


def test_without_a_sealed_relay_policy_nothing_is_signed_or_checked(tmp_path, monkeypatch):
    c = Cluster(tmp_path, monkeypatch, sealed=False)
    try:
        assert _register(c.attacker[0], 1, "r0").accepted
        # Base behaviour: the unauthenticated relay leg is accepted as before.
        assert c.attacker[0].RelayDeliver(iter(_mail_frames(dest=1, key="base-1", signed=False)), timeout=5.0).accepted
        stub = c.svcs[1]._peer_stub(c.eps[0])
        assert getattr(c.svcs[1], "_peer_signed_channels", {}) == {}, "a peer channel was wrapped without a sealed policy"
        assert stub.RelayDeliver(iter(_mail_frames(dest=1, key="base-2", signed=False)), timeout=5.0).accepted
        _resp, call = c.attacker[0].Ping.with_call(pb.PingRequest(), timeout=5.0)
        assert not any(k == rca.PEER_ID_METADATA_KEY for k, _v in call.initial_metadata() or ())
        assert c.svcs[0]._metrics.get("relay_caller_auth_ok", 0.0) == 0
        assert c.svcs[0]._metrics.get("relay_caller_auth_rejected", 0.0) == 0
    finally:
        c.close()
