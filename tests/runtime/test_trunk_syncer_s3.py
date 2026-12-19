"""Track S3: trunk homes on the relay (home map, envelope retention, the
publish commit order, mirroring, term leases, FINAL seals) and the two
relay transports, against in-process relays booted like
tests/runtime/test_trunk_chain.py. Every scenario drives the REAL
RelaySyncerTransport / RelayLearnerTransport over gRPC, including lost
acknowledgements, relay restarts from the persisted store and reconcile.

The wire types come from ``mesh.runtime.trunk_syncer.wire`` (track S1a)
when importable; the stand-ins below carry the contract's field names for
a tree without it. Packets are real CSRC frames (the home binds each one to
its envelope by header). Every UPDATE record names an accepted contributor
whose envelope IS at the home."""

from __future__ import annotations

import dataclasses
import socket
import sqlite3
import time
from dataclasses import dataclass
from typing import Mapping

import grpc
import numpy as np
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import csrda_wire as cw
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.store import BackboneStore, BlobStore
from mesh.runtime.backbone.trunk_home import TrunkHome, home_index, home_of, homes_of
from mesh.runtime.backbone.trunk_transport import (
    LeaseGrant,
    NotLeader,
    RelayLearnerTransport,
    RelaySyncerTransport,
    TrunkRefused,
    TrunkSendRefused,
    TrunkTransportError,
    endpoint_order_for,
)

RUN = "run"


# --------------------------------------------------------------------------
# wire stand-ins (contract field names; used only without S1a's module)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class LanePacket:
    cls: str
    g_norm: float
    e_norm: float
    fresh_cid: str
    debt_cid: str
    fresh_bytes: int
    debt_bytes: int


@dataclass(frozen=True)
class Envelope:
    run_epoch: int
    term: int
    fragment_id: int
    version: int
    node_id: int
    incarnation: int
    offer_id: str
    c_tokens: int
    c_steps: int
    base_digest: str
    lanes: tuple[LanePacket, ...]


@dataclass(frozen=True)
class Contributor:
    node_id: int
    incarnation: int
    offer_id: str
    c_tokens: int
    c_steps: int
    weight: float
    per_class: Mapping[str, Mapping[str, float]]
    disposition: str


@dataclass(frozen=True)
class VersionRecord:
    run_epoch: int
    term: int
    fragment_id: int
    version: int
    kind: str
    reason: str
    digest: str
    prev_digest: str
    blob_cid: str
    contributors: tuple[Contributor, ...]
    stats: Mapping[str, float]
    reduction: str
    code_version: str
    env_digest: str


@dataclass(frozen=True)
class Checkpoint:
    fragment_id: int
    version: int
    term: int
    pub_cid: str
    u_cid: str
    controller_cid: str
    digest: str
    env_digest: str


class _Wire:
    Envelope = Envelope
    LanePacket = LanePacket
    VersionRecord = VersionRecord
    Contributor = Contributor
    Checkpoint = Checkpoint


try:  # track S1a's module wins when present
    from mesh.runtime.trunk_syncer import wire as WIRE  # type: ignore
except ImportError:
    WIRE = _Wire


cid = BlobStore.cid_of

BLOCK = 16
NUMEL = 64
GEOM = cw.geometry_hash([("k0", NUMEL, cw.LANE_NORMAL)], block_size=BLOCK, value_bits=32)
SEM = cw.semantic_hash({"outer_lr": 0.7})
TOPO = cw.topology_digest(["relay:9500"])


def _bytes(seed: int, n: int) -> bytes:
    return bytes((seed * 7919 + i * 104729) % 251 for i in range(n))


def _csrc(node: int, fragment: int, version: int, seed: int) -> bytes:
    """A real CSRC frame stamped the way the learner stamps it (box_id =
    node, boundary_index = version + 1, applied_seq = version)."""
    rng = np.random.default_rng(seed)
    n_blocks = NUMEL // BLOCK
    blocks = (rng.standard_normal((n_blocks, BLOCK)) * 0.01).astype(np.float32)
    summary = np.array([float(np.linalg.norm(blocks)), 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    contrib = cw.Contribution(
        fragment_id=fragment, boundary_index=version + 1, box_id=node, geometry_hash=GEOM,
        semantic_hash=SEM, topology_digest=TOPO, ref_hash=0xBEEF, summary=summary,
        block_size=BLOCK, value_bits=32,
        keys=[cw.ContributionKey(
            numel=NUMEL, n_blocks=n_blocks, lane=cw.LANE_NORMAL,
            fresh=cw.Packet(sparse=False, k=BLOCK, values=blocks, scales=None, indices=None), debt=None,
        )],
        applied_seq=version,
    )
    return cw.encode_contribution(contrib)


def _envelope(node: int, fragment: int, version: int, *, term: int = 1, offer_id: str | None = None,
              seed: int = 0, incarnation: int = 1, packet_node: int | None = None):
    pn = node if packet_node is None else packet_node
    fresh = _csrc(pn, fragment, version, seed + node * 17 + version)
    debt = _csrc(pn, fragment, version, seed + node * 31 + version + 1000)
    avg = _csrc(pn, fragment, version, seed + node * 53 + version + 2000)
    packets = {("rda", "fresh"): fresh, ("rda", "debt"): debt, ("avg", "fresh"): avg}
    lanes = (   # sorted by class: avg < rda
        WIRE.LanePacket("avg", 0.7, 0.1, cid(avg), "", len(avg), 0),
        WIRE.LanePacket("rda", 1.0, 0.5, cid(fresh), cid(debt), len(fresh), len(debt)),
    )
    env = WIRE.Envelope(
        run_epoch=1, term=term, fragment_id=fragment, version=version, node_id=node,
        incarnation=incarnation, offer_id=offer_id or f"n{node}-f{fragment}-v{version}-i{incarnation}",
        c_tokens=24_000, c_steps=24, base_digest=f"digest-{fragment}-{version}", lanes=lanes,
    )
    return env, packets


def _contributor(env, disposition: str = "accepted"):
    accepted = disposition == "accepted"
    return WIRE.Contributor(
        node_id=env.node_id, incarnation=env.incarnation, offer_id=env.offer_id,
        c_tokens=env.c_tokens, c_steps=env.c_steps, weight=1.0 if accepted else 0.0,
        per_class={"rda": {"g_norm": 1.0, "e_norm": 0.5, "n_used": 1.0, "s_debt": 1.0}},
        disposition=disposition,
    )


def _record(fragment: int, version: int, *, prev_digest: str, contributors=(), term: int = 1,
            kind: str = "UPDATE", blob: bytes | None = None, seed: int = 0, reason: str | None = None):
    if kind == "UPDATE":
        blob = blob if blob is not None else _bytes(seed + version * 3, 4096)
        digest = f"digest-{fragment}-{version}"
        blob_cid = cid(blob)
    else:
        blob = None
        digest = prev_digest
        blob_cid = ""
    rows = tuple(sorted(contributors, key=lambda c: (c.node_id, c.incarnation, c.offer_id)))
    reason = ("" if kind == "UPDATE" else "quorum") if reason is None else reason
    kwargs = dict(
        run_epoch=1, term=term, fragment_id=fragment, version=version, kind=kind, reason=reason,
        digest=digest, prev_digest=prev_digest, blob_cid=blob_cid, contributors=rows,
        stats={"cons": 0.5, "N": 1.0, "step_s_p50": 6.2},
        reduction="sequential-fp32/sorted-node-id/topk-tiebreak-lowest-index",
        code_version="s3-test", env_digest="env",
    )
    if "final" in {f.name for f in dataclasses.fields(WIRE.VersionRecord)}:
        kwargs["final"] = kind == "NOOP" and reason == "final"
    return WIRE.VersionRecord(**kwargs), blob


def _final(fragment: int, version: int, *, prev_digest: str, term: int):
    """The FINAL record: a NOOP with reason 'final' (+ `final=True` when the
    wire carries the flag; reason 'final' IS the seal on the relay)."""
    rec, _ = _record(fragment, version, prev_digest=prev_digest, term=term, kind="NOOP", reason="final")
    plain = th.to_plain(rec)
    plain["final"] = True
    return plain


def _checkpoint(fragment: int, version: int, *, term: int = 1, seed: int = 0):
    """A checkpoint + its payloads keyed by NAME; built against whatever
    fields the wire's Checkpoint carries."""
    fields = {f.name for f in dataclasses.fields(WIRE.Checkpoint)}
    payloads = {
        "pub": _bytes(seed + 11 + version, 8192), "u": _bytes(seed + 13 + version, 4096),
        "controller": b'{"r0": 0.1}',
    }
    if "r_cid" in fields:
        payloads["r"] = _bytes(seed + 17 + version, 4096)
    kwargs = {
        "fragment_id": fragment, "version": version, "term": term, "run_epoch": 1,
        "roster_epoch": 0, "ingest_seq": 0, "pub_cid": cid(payloads["pub"]),
        "u_cid": cid(payloads["u"]), "controller_cid": cid(payloads["controller"]),
        "digest": f"digest-{fragment}-{version}", "env_digest": "env",
    }
    if "r_cid" in fields:
        kwargs["r_cid"] = cid(payloads["r"])
    ckpt = WIRE.Checkpoint(**{k: v for k, v in kwargs.items() if k in fields})
    return ckpt, payloads


def _offer(learner: RelayLearnerTransport, fragment: int, version: int, *, term: int = 1, **kw):
    """Send one envelope from the learner's node (blocking; raises on a
    definite refusal)."""
    env, packets = _envelope(learner.node_id, fragment, version, term=term, **kw)
    learner.send(env, packets)
    return env, packets


# --------------------------------------------------------------------------
# relays
# --------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _FakeRpcError(grpc.RpcError):
    def __init__(self, code=grpc.StatusCode.UNAVAILABLE):
        self._code = code

    def code(self):
        return self._code

    def details(self):
        return "lost acknowledgement (test)"


class _Lossy:
    """A stub proxy that performs the RPC and then LOSES its reply: the
    first `drops` calls of each named method, or -- ``alternate=True`` --
    every other call (one lost reply per retried operation)."""

    def __init__(self, real, methods, drops: int = 1, alternate: bool = False) -> None:
        self._real = real
        self._methods = set(methods)
        self._drops = drops
        self._alternate = alternate
        self.calls: dict[str, int] = {}
        self.dropped: dict[str, int] = {}

    def __getattr__(self, name):
        fn = getattr(self._real, name)
        if name not in self._methods:
            return fn

        def call(*args, **kwargs):
            resp = fn(*args, **kwargs)
            n = self.calls.get(name, 0)
            self.calls[name] = n + 1
            lose = (n % 2 == 0) if self._alternate else (self.dropped.get(name, 0) < self._drops)
            if lose:
                self.dropped[name] = self.dropped.get(name, 0) + 1
                raise _FakeRpcError()
            return resp

        return call


class Relays:
    """N in-process relays (peers of each other) with durable stores."""

    def __init__(self, tmp_path, regions=("a",)):
        self.tmp_path = tmp_path
        self.ports = {r: _free_port() for r in regions}
        self.endpoints = {r: f"127.0.0.1:{p}" for r, p in self.ports.items()}
        self.servers = {}
        self.servicers = {}
        for region in regions:
            self._boot(region)
        self.relays = sorted(self.endpoints.values())
        self.transports: list = []

    def _boot(self, region: str) -> None:
        peers = tuple(ep for r, ep in self.endpoints.items() if r != region)
        config = BackboneConfig(
            region=region, self_endpoint=self.endpoints[region], peers=peers,
            port=self.ports[region], round_deadline_s=1.0,
            region_endpoints=dict(self.endpoints), workers=16,
            store_path=str(self.tmp_path / region / f"{region}.db"),   # own blobs/ per relay
        )
        server, servicer = serve(config)
        self.servers[region] = server
        self.servicers[region] = servicer

    def stop(self, region: str) -> None:
        self.servicers[region].shutdown()
        self.servers[region].stop(grace=0).wait()

    def restart(self, region: str) -> None:
        """Same store path, same port: a relay process restart."""
        self.stop(region)
        self._boot(region)

    def home(self, region) -> TrunkHome:
        home = self.servicers[region].trunk_home()
        home.mirror_pull_min_s = 0.0
        return home

    def fragment_homed_at(self, region: str) -> int:
        return next(f for f in range(64) if home_of(f, self.relays) == self.endpoints[region])

    def learner(self, region, node_id=0, **kw) -> RelayLearnerTransport:
        kw.setdefault("timeout_s", 30.0)
        kw.setdefault("backoff_s", 0.05)
        kw.setdefault("backoff_max_s", 0.2)
        endpoints = None if "stub" in kw else [self.endpoints[region]]
        t = RelayLearnerTransport(endpoints, run_id=RUN, node_id=node_id, wire=WIRE, **kw)
        self.transports.append(t)
        return t

    def syncer(self, region, holder_id=100, **kw) -> RelaySyncerTransport:
        kw.setdefault("timeout_s", 30.0)
        kw.setdefault("checkpoint_timeout_s", 60.0)
        kw.setdefault("backoff_s", 0.05)
        endpoints = None if "stub" in kw else [self.endpoints[region]]
        t = RelaySyncerTransport(endpoints, run_id=RUN, holder_id=holder_id, wire=WIRE, **kw)
        self.transports.append(t)
        return t

    def stub(self, region):
        return pb_grpc.BackboneStub(grpc.insecure_channel(self.endpoints[region]))

    def close(self):
        for t in self.transports:
            t.close()
        for region in list(self.servers):
            try:
                self.stop(region)
            except Exception:  # noqa: BLE001 - already stopped
                pass


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "MESH_BACKBONE_CSRDA_RELAYS", "MESH_BACKBONE_ENDPOINTS", "MESH_BACKBONE_VPC_ONLY",
        "MESH_TRUNK_STATIC_DIR", "MESH_TRUNK_KEEP_BLOBS", "MESH_TRUNK_KEEP_ABSOLUTES",
        "MESH_TRUNK_KEEP_CHECKPOINTS", "MESH_TRUNK_MIRROR_PULL_MIN_S", "MESH_TRUNK_LEASE_TTL_S",
        "MESH_TRUNK_BLOB_BASE_URL", "MESH_EVL_BLOB_BASE_URL", "MESH_TRUNK_BLOB_SECRET",
        "MESH_EVL_BLOB_SECRET", "MESH_TRUNK_HOME_VERIFY_CSRC", "MESH_TRUNK_CKPT_MIN_REPLICAS",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def solo(tmp_path):
    relays = Relays(tmp_path, ("a",))
    try:
        yield relays
    finally:
        relays.close()


@pytest.fixture
def pair(tmp_path):
    relays = Relays(tmp_path, ("a", "b"))
    try:
        yield relays
    finally:
        relays.close()


def _wait(predicate, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


def _publish_chain(syncer, learner, fragment: int, versions, *, prev: str = "genesis", term: int = 1, start_version: int = 1):
    """Offer + publish UPDATEs `start_version .. start_version+n-1`; returns
    {version: (record, blob)} and the last digest."""
    out = {}
    for v in versions:
        env, _ = _offer(learner, fragment, v - 1, term=term)
        rec, blob = _record(fragment, v, prev_digest=prev, term=term, contributors=[_contributor(env)])
        assert syncer.publish(rec, blob)["head_version"] == v
        out[v] = (rec, blob)
        prev = rec.digest
    return out, prev


# --------------------------------------------------------------------------
# 1. home map + codec + stream hardening
# --------------------------------------------------------------------------

def test_home_map_codec_and_version_stream_hardening():
    relays = ["relay_a:9500", "relay_c:9500", "relay_d:9500", "relay_b:9500"]
    canonical = sorted(relays)
    for p in range(24):
        assert home_of(p, relays) == canonical[p % 4]
        assert home_of(p, reversed(relays)) == home_of(p, relays)          # order-free
        assert home_of(p, relays + relays[:2]) == home_of(p, relays)       # duplicates collapse
        assert home_index(p, 4) == p % 4
    counts = {r: len(fs) for r, fs in homes_of(relays, 24).items()}
    assert counts == {r: 6 for r in canonical}
    assert any(home_of(p, relays[:3]) != home_of(p, relays) for p in range(24))
    with pytest.raises(th.TrunkHomeError):
        home_of(-1, relays)
    with pytest.raises(th.TrunkHomeError):
        home_of(0, [])
    # to_plain / from_plain round-trip the wire types; the relay's record
    # hash is the record's own hash (one record, one hash).
    env, _ = _envelope(3, 2, 5)
    assert th.from_plain(WIRE.Envelope, th.to_plain(env)) == env
    rec, _ = _record(2, 6, prev_digest="d", contributors=[_contributor(env)])
    assert th.from_plain(WIRE.VersionRecord, th.to_plain(rec)) == rec
    if hasattr(rec, "hash"):
        assert th.record_hash_of(th.check_record(rec)) == rec.hash
    ckpt, _ = _checkpoint(2, 8)
    assert th.from_plain(WIRE.Checkpoint, th.to_plain(ckpt)) == ckpt
    # Non-canonical orders are refused, never silently re-sorted.
    plain = th.to_plain(rec)
    two = dict(plain, contributors=[dict(plain["contributors"][0], node_id=9),
                                    dict(plain["contributors"][0], offer_id="z")])
    with pytest.raises(th.TrunkHomeError, match="canonical order"):
        th.check_record(two)
    swapped = dict(th.to_plain(env), lanes=list(reversed(th.to_plain(env)["lanes"])))
    with pytest.raises(th.TrunkHomeError, match="sorted by class"):
        th.check_envelope(swapped)
    # FINAL: a NOOP with reason "final" carries the seal; anything else
    # claiming final is malformed.
    assert th.check_record(_final(2, 7, prev_digest="d", term=1))["final"] is True
    with pytest.raises(th.TrunkHomeError, match="FINAL"):
        th.check_record(dict(plain, final=True))
    # parse_version_stream: exactly one terminal trailer, nothing after it.
    items = list(th.version_items([], {"version": 3, "digest": "x", "sealed": True}))
    assert th.parse_version_stream(items) == ([], {"version": 3, "digest": "x", "sealed": True, "stale": False,
                                                  "authoritative_version": 3})
    with pytest.raises(th.TrunkHomeError, match="no trailer"):
        th.parse_version_stream([])
    with pytest.raises(th.TrunkHomeError, match="after the trailer"):
        th.parse_version_stream(items + items)
    record_items = list(th.version_items(
        [{"record": plain, "record_hash": th.record_hash_of(plain), "version": 6, "kind": "UPDATE",
          "blob_cid": plain["blob_cid"], "blob_available": False, "blob_bytes": 0, "blob": None}],
        {"version": 6, "digest": "d6", "sealed": False},
    ))
    parsed, head = th.parse_version_stream(record_items)
    assert [r["version"] for r in parsed] == [6] and head["version"] == 6 and head["sealed"] is False
    with pytest.raises(th.TrunkHomeError, match="after the trailer"):
        th.parse_version_stream(record_items + record_items[:1])


# --------------------------------------------------------------------------
# 2. envelope dedup + packet identity
# --------------------------------------------------------------------------

def test_envelope_dedup_and_packet_identity(solo):
    learner = solo.learner("a", node_id=0)
    other = solo.learner("a", node_id=1)
    syncer = solo.syncer("a")
    env0, pk0 = _offer(learner, 0, 0, offer_id="offer-a")
    learner.send(env0, pk0)                                   # idempotent resend: success, no raise
    with pytest.raises(TrunkSendRefused, match="duplicate_version") as info:
        _offer(learner, 0, 0, offer_id="offer-b", seed=5)     # same slot, new offer id
    assert info.value.refused is True and info.value.reason == "duplicate_version"
    env1, pk1 = _offer(other, 0, 0)
    assert list(learner.acks) == [("offer-a", "accepted"), ("offer-a", "duplicate"), ("offer-b", "duplicate_version")]
    assert list(learner.refusals) == [("offer-b", "duplicate_version")]
    assert learner.metrics["send_accepted"] == 1 and learner.metrics["send_duplicate"] == 1
    pulled = syncer.pull_envelopes([0], 0)
    assert [(seq, e) for seq, e, _p in pulled] == [(1, env0), (2, env1)]
    assert pulled[0][2] == pk0 and pulled[1][2] == pk1
    assert syncer.pull_envelopes([0], 2) == []
    assert syncer.pull_envelopes([0], {0: 1})[0][1] == env1
    # Packet identity: a CSRC frame stamped for another box (or another
    # version) is refused before anything is stored; so is a manifest that
    # does not match the lanes.
    with pytest.raises(TrunkSendRefused, match="packet_identity"):
        _offer(other, 0, 1, packet_node=7)
    stub = solo.stub("a")
    env2, pk2 = _envelope(2, 0, 0)
    frames = list(th.envelope_frames(RUN, env2, [("rda", "fresh", pk2[("rda", "fresh")] + b"x"),
                                                 ("rda", "debt", pk2[("rda", "debt")]),
                                                 ("avg", "fresh", pk2[("avg", "fresh")])]))
    ack = stub.TrunkSubmitEnvelope(iter(frames))
    assert not ack.accepted and ack.reason == "packet_mismatch"
    frames = list(th.envelope_frames(RUN, env2, [("rda", "fresh", pk2[("rda", "fresh")])]))
    ack = stub.TrunkSubmitEnvelope(iter(frames))
    assert not ack.accepted and ack.reason == "packet_mismatch"
    assert solo.home("a").store.trunk_env_count(RUN, 0) == 2
    store = solo.servicers["a"].store
    for data in list(pk0.values()) + list(pk1.values()):
        assert store.blobs.has(cid(data))
    # A lost acknowledgement on the learner's send: the retry is answered
    # `duplicate` and send returns normally (the envelope IS retained).
    lossy = solo.learner("a", node_id=3, stub=_Lossy(solo.stub("a"), ["TrunkSubmitEnvelope"]))
    env3, _ = _offer(lossy, 0, 0)
    assert list(lossy.acks) == [(env3.offer_id, "duplicate")] and lossy.metrics["send_rpc_errors"] == 1
    assert [e.node_id for _s, e, _p in syncer.pull_envelopes([0], 2)] == [3]
    # The global sequence is one page: two fragments interleaved, a scalar
    # cursor advanced to the last seq received never skips a fragment.
    env_f1, _ = _offer(learner, 1, 0)
    env_f0, _ = _offer(other, 0, 1)
    page = syncer.pull_envelopes([0, 1], 3, max_envelopes=1)
    assert [(s, e.fragment_id) for s, e, _p in page] == [(4, 1)]
    page = syncer.pull_envelopes([0, 1], 4, max_envelopes=1)
    assert [(s, e.fragment_id) for s, e, _p in page] == [(5, 0)]
    assert syncer.pull_envelopes([0, 1], {0: 5, 1: 4}) == []
    assert [s for s, _e, _p in syncer.pull_envelopes([0, 1], {0: 5, 1: 0})] == [4]


# --------------------------------------------------------------------------
# 3. retention: lease holder only, never past a replicated checkpoint
# --------------------------------------------------------------------------

def test_retention_is_gated_on_lease_and_replicated_checkpoint(solo):
    learners = {n: solo.learner("a", node_id=n) for n in (0, 1, 2)}
    syncer = solo.syncer("a")
    store = solo.servicers["a"].store
    sent = [_offer(learners[n], 0, v) for n, v in ((0, 1), (1, 1), (0, 2), (0, 3))]
    assert [s for s, _e, _p in syncer.pull_envelopes([0], 0)] == [1, 2, 3, 4]
    # No lease: refused. With the lease but no checkpoint: refused.
    with pytest.raises(TrunkRefused, match="lease_lost"):
        syncer.retain_until(0, 3)
    assert syncer.lease([0]) == 1
    with pytest.raises(TrunkRefused, match="checkpoint_required"):
        syncer.retain_until(0, 3)
    assert store.trunk_env_count(RUN, 0) == 4
    # A checkpoint at 2 (solo relay: no replicas needed) caps retention at 2.
    ckpt2, payloads2 = _checkpoint(0, 2)
    assert syncer.put_checkpoint(ckpt2, payloads2)["accepted"]
    ack = syncer.retain_until(0, 3)
    assert ack["reason"] == "clamped" and ack["retain_until"] == 2 and ack["covered"] == 2 and ack["collected"] == 2
    for _env, pk in sent[:2]:
        for data in pk.values():
            store.drain_blob_collection()
            assert not store.blobs.has(cid(data)), "collected packets are unlinked"
    ckpt3, payloads3 = _checkpoint(0, 3)
    assert syncer.put_checkpoint(ckpt3, payloads3)["accepted"]
    ack = syncer.retain_until(0, 3)
    assert ack["reason"] == "accepted" and ack["retain_until"] == 3 and ack["collected"] == 1
    remaining = syncer.pull_envelopes([0], 0)
    assert [(s, e.version) for s, e, _p in remaining] == [(4, 3)]
    for data in sent[3][1].values():
        assert store.blobs.has(cid(data))
    # Sequence numbers never restart after retention.
    _offer(learners[1], 0, 3)
    assert [s for s, _e, _p in syncer.pull_envelopes([0], 4)] == [5]
    # An envelope for a collected version is refused; retain_until is monotone.
    with pytest.raises(TrunkSendRefused, match="stale_version"):
        _offer(learners[2], 0, 2)
    assert syncer.retain_until(0, 1)["retain_until"] == 3
    assert store.trunk_head(RUN, 0)["retain_until"] == 3
    assert solo.home("a").head(RUN, 0)["known"] is False       # nothing published yet


# --------------------------------------------------------------------------
# 4. commit order + crash injection
# --------------------------------------------------------------------------

def test_publish_commit_order_and_crash_injection(solo, monkeypatch):
    learner = solo.learner("a")
    syncer = solo.syncer("a")
    store = solo.servicers["a"].store
    home = solo.home("a")
    assert syncer.lease([0]) == 1
    env0, _ = _offer(learner, 0, 0)
    genesis = "digest-0-0"
    rec1, blob1 = _record(0, 1, prev_digest=genesis, contributors=[_contributor(env0)])

    with pytest.raises(TrunkRefused, match="blob_mismatch"):
        syncer.publish(rec1, blob1 + b"!")
    assert learner.head(0) == (0, "") and learner.poll_records(0, 0) == []
    assert store.trunk_version_row(RUN, 0, 1) is None
    ghost, _ = _envelope(7, 0, 0)
    rec_ghost, blob_ghost = _record(0, 1, prev_digest=genesis, contributors=[_contributor(ghost)])
    with pytest.raises(TrunkRefused, match="packets_missing"):
        syncer.publish(rec_ghost, blob_ghost)

    # Crash between the durable blob and the record row.
    original_stage = store.trunk_version_stage

    def crash_stage(*a, **k):
        raise RuntimeError("injected crash before the record row")

    monkeypatch.setattr(store, "trunk_version_stage", crash_stage)
    with pytest.raises(TrunkTransportError):
        syncer.publish(rec1, blob1)
    monkeypatch.setattr(store, "trunk_version_stage", original_stage)
    assert store.blobs.has(cid(blob1))
    assert store.trunk_version_row(RUN, 0, 1) is None
    assert store.trunk_head(RUN, 0) is None                    # genesis: no head row yet
    assert syncer.reconcile(0, 1) == "absent"
    assert learner.poll_records(0, 0) == []

    # Crash between the staged (uncommitted) row and the head swap.
    original_commit = store.trunk_version_commit

    def crash_commit(*a, **k):
        raise RuntimeError("injected crash before the head swap")

    monkeypatch.setattr(store, "trunk_version_commit", crash_commit)
    with pytest.raises(TrunkTransportError):
        syncer.publish(rec1, blob1)
    monkeypatch.setattr(store, "trunk_version_commit", original_commit)
    row = store.trunk_version_row(RUN, 0, 1)
    assert row is not None and row["committed"] is False
    assert syncer.reconcile(0, 1) == "uncommitted"
    assert learner.poll_records(0, 0) == [] and learner.head(0) == (0, "")
    # The syncer's replay republishes the same record: the commit completes.
    ack = syncer.publish(rec1, blob1)
    assert ack["accepted"] and ack["reason"] == "accepted" and ack["head_version"] == 1
    assert syncer.reconcile(0, 1) == "committed"
    assert learner.head(0) == (1, rec1.digest)
    (got_rec, got_blob), = learner.poll_records(0, 0)
    assert got_rec == rec1 and got_blob == blob1
    assert syncer.publish(rec1, blob1)["reason"] == "duplicate"
    other, other_blob = _record(0, 1, prev_digest=genesis, contributors=[_contributor(env0)], seed=9)
    with pytest.raises(TrunkRefused, match="version_conflict"):
        syncer.publish(other, other_blob)
    # A record without its blob is invisible: stage version 2 by hand.
    env1, _ = _offer(learner, 0, 1)
    rec2, blob2 = _record(0, 2, prev_digest=rec1.digest, contributors=[_contributor(env1)])
    store.trunk_version_stage(
        RUN, 0, 2, term=1, kind="UPDATE", digest=rec2.digest, prev_digest=rec1.digest,
        blob_cid=rec2.blob_cid, blob_bytes=len(blob2), record_json="{}", record_hash="x", now=1.0,
    )
    assert learner.poll_records(0, 1) == [] and learner.head(0) == (1, rec1.digest)
    with pytest.raises(grpc.RpcError) as info:
        th.collect_blob_chunks(
            solo.stub("a").TrunkHomeFetchBlob(pb.TrunkBlobRequest(run_id=RUN, cid=rec2.blob_cid)),
            rec2.blob_cid,
        )
    assert info.value.code() == grpc.StatusCode.NOT_FOUND
    assert syncer.publish(rec2, blob2)["head_version"] == 2
    assert [r.version for r, _b in learner.poll_records(0, 0)] == [1, 2]
    env2, _ = _offer(learner, 0, 2)
    rec4, blob4 = _record(0, 4, prev_digest=rec2.digest, contributors=[_contributor(env2)])
    with pytest.raises(TrunkRefused, match="version_gap"):
        syncer.publish(rec4, blob4)
    rec3_bad, blob3_bad = _record(0, 3, prev_digest="not-the-head", contributors=[_contributor(env2)])
    with pytest.raises(TrunkRefused, match="prev_digest_mismatch"):
        syncer.publish(rec3_bad, blob3_bad)
    noop, _ = _record(0, 3, prev_digest=rec2.digest, kind="NOOP")
    assert syncer.publish(noop, None)["head_version"] == 3
    assert learner.poll_records(0, 2) == [(noop, None)]
    assert home.metrics["publish_committed"] == 3


# --------------------------------------------------------------------------
# 5. mirrors: forward, push, pull-through, pagination, fork, rollback, outage
# --------------------------------------------------------------------------


def test_successor_wire_fields_and_capture_metadata_survive_blob_retention(solo):
    from mesh.runtime.trunk_syncer.density import DensityPolicy
    learner = solo.learner('a')
    syncer = solo.syncer('a')
    assert syncer.lease([0]) == 1
    env, packets = _envelope(0, 0, 0)
    env = dataclasses.replace(env, fragment_generation=2, density_epoch=7,
                              nominal_tokens_per_step=128, nominal_sequence=24)
    learner.send(env, packets)
    newer = dataclasses.replace(env, fragment_generation=3, offer_id='recovered-generation')
    learner.send(newer, packets)
    received = syncer.pull_envelopes([0], 0)
    assert [row[1].fragment_generation for row in received] == [2, 3]
    assert received[-1][1].density_epoch == 7
    assert received[-1][1].nominal_tokens_per_step == 128
    assert received[-1][1].nominal_sequence == 24
    contributor = dataclasses.replace(_contributor(newer), fragment_generation=3)
    record, blob = _record(0, 1, prev_digest='digest-0-0', contributors=[contributor])
    record = dataclasses.replace(record, stats=DensityPolicy(7, 1, .125, .125).stats())
    assert syncer.publish(record, blob)['head_version'] == 1
    store = solo.servicers['a'].store
    with store._db:
        store._db.execute('UPDATE trunk_versions SET blob_retained=0 WHERE run_id=? AND fragment_id=0 AND version=1', (RUN,))
    assert learner.poll_records(0, 0) == []
    restored = learner.capture_policy_record(0, 1)
    assert restored == record

def test_mirrors_forward_push_pull_through_fork_rollback_and_outage(pair):
    fa = pair.fragment_homed_at("a")
    fb = pair.fragment_homed_at("b")
    home_a, home_b = pair.home("a"), pair.home("b")
    store_a, store_b = pair.servicers["a"].store, pair.servicers["b"].store
    assert home_a.is_home(fa) and not home_a.is_home(fb)
    assert home_b.is_home(fb) and not home_b.is_home(fa)
    learner_b = pair.learner("b", node_id=0)
    syncer_a = pair.syncer("a")
    assert syncer_a.lease([fa]) == 1
    # A box in region b offers a fragment homed at a: forwarded.
    env0, pk0 = _offer(learner_b, fa, 0)
    assert home_b.metrics["forward_submits"] == 1
    (seq, pulled_env, pulled_pk), = syncer_a.pull_envelopes([fa], 0)
    assert (seq, pulled_env, pulled_pk) == (1, env0, pk0)
    syncer_b_for_a = pair.syncer("b", holder_id=100)     # the same syncer identity, dialing the mirror
    stranger = pair.syncer("b", holder_id=101)
    with pytest.raises(TrunkTransportError, match="not_home"):
        syncer_b_for_a.pull_envelopes([fa], 0)
    # Publish at the home: the record is PUSHED to the mirror; the blob is
    # pulled through on the first poll.
    rec1, blob1 = _record(fa, 1, prev_digest="genesis", contributors=[_contributor(env0)])
    syncer_a.publish(rec1, blob1)
    _wait(lambda: (store_b.trunk_head(RUN, fa) or {}).get("version") == 1)
    assert home_b.metrics["mirror_records_installed"] == 1
    assert store_b.blobs.has(rec1.blob_cid)              # the push carried the blob too
    assert learner_b.head(fa) == (1, rec1.digest)
    assert learner_b.poll_records(fa, 0) == [(rec1, blob1)]
    assert "mirror_blob_pulls" not in home_b.metrics
    # A publish sent to the mirror is forwarded to the home (with the lease).
    syncer_b_for_a.term, syncer_b_for_a.token = syncer_a.term, syncer_a.token
    env1, _ = _offer(learner_b, fa, 1)
    rec2, blob2 = _record(fa, 2, prev_digest=rec1.digest, contributors=[_contributor(env1)])
    ack = syncer_b_for_a.publish(rec2, blob2)
    assert ack["accepted"] and ack["head_version"] == 2 and home_b.metrics["forward_publishes"] == 1
    assert learner_b.poll_records(fa, 1) == [(rec2, blob2)]
    # Checkpoints replicate to the peer ASYNCHRONOUSLY after the ack; the
    # syncer waits on the replica count separately; the pub payload is the
    # absolute.
    ckpt, payloads = _checkpoint(fa, 2)
    ack = syncer_a.put_checkpoint(ckpt, payloads)
    assert ack["accepted"] and ack["replication"] == "pending" and ack["required"] == 1 and ack["replicas"] == 0
    state = syncer_a.wait_checkpoint_replicas(fa, 2, timeout_s=10.0)
    assert state["replication"] == "done" and state["replicas"] == 1 and state["replica_errors"] == []
    assert store_b.trunk_checkpoint_get(RUN, fa, 2) is not None
    assert store_b.trunk_absolute_newest(RUN, fa, 2)["cid"] == ckpt.pub_cid
    assert learner_b.fetch_absolute(fa, 2) == (2, payloads["pub"])
    assert learner_b.fetch_absolute(fa, 99) == (2, payloads["pub"])
    got = syncer_b_for_a.get_checkpoint(fa)
    assert got is not None and got[0] == ckpt
    assert all(got[1][name] == data and got[1][cid(data)] == data for name, data in payloads.items())
    # Retention via the mirror is forwarded; a replica failure clamps it.
    assert syncer_b_for_a.retain_until(fa, 2)["reason"] == "accepted"
    assert store_a.trunk_head(RUN, fa)["retain_until"] == 2

    def no_replicas(run_id, c, payloads):
        return 0, ["b:down"]

    home_a._replicate_checkpoint = no_replicas
    ckpt3, payloads3 = _checkpoint(fa, 3)
    ack = syncer_a.put_checkpoint(ckpt3, payloads3)
    assert ack["accepted"] and ack["replication"] == "pending"
    state = syncer_a.wait_checkpoint_replicas(fa, 3, timeout_s=10.0)
    assert state["replication"] == "partial" and state["replicas"] == 0 and state["replica_errors"] == ["b:down"]
    ack = syncer_a.retain_until(fa, 3)
    assert ack["reason"] == "clamped" and ack["retain_until"] == 2 and ack["covered"] == 2
    del home_a._replicate_checkpoint
    # A replica-leg absolute (not replicated) is pulled through on demand.
    env2, _ = _offer(learner_b, fa, 2)
    rec3, blob3 = _record(fa, 3, prev_digest=rec2.digest, contributors=[_contributor(env2)])
    syncer_a.publish(rec3, blob3)
    absolute3 = _bytes(77, 8192)
    ack = pair.stub("a").TrunkPutAbsolute(th.absolute_put_frames(
        RUN, fa, 3, rec3.digest, absolute3, term=1, replicate=False,
    ))
    assert ack.accepted and ack.replicas == 0
    assert learner_b.fetch_absolute(fa, 3) == (3, absolute3)
    assert home_b.metrics["mirror_absolute_pulls"] == 1
    assert learner_b.head(fa).stale is False and learner_b.head(fa).authoritative_version == 3
    # Leases forward; mixed homes refuse; a stale/foreign lease cannot publish.
    with pytest.raises(NotLeader, match="held"):
        stranger.lease([fa])                          # syncer_a holds it (different holder id)
    assert syncer_b_for_a.lease([fa]) == 1            # the holder renews through the mirror
    with pytest.raises(NotLeader, match="mixed_homes"):
        syncer_a.lease([fa, fb])
    stale, stale_blob = _record(fa, 4, prev_digest=rec3.digest, term=0, contributors=[_contributor(env2)])
    with pytest.raises(TrunkRefused, match="lease_lost"):
        syncer_a.publish(stale, stale_blob)
    resp = pair.stub("b").TrunkHead(pb.TrunkHeadRequest(run_id=RUN, fragment_id=fa))
    assert resp.home == pair.endpoints["a"] and resp.is_home is False
    # Pagination: the mirror follows the authoritative head over several pages.
    home_b.push_records = False           # no push from a: pull-through only
    home_a.push_records = False
    home_b.mirror_page = 2
    _wait(lambda: (store_b.trunk_head(RUN, fa) or {}).get("version") == 3)
    chain, last = _publish_chain(syncer_a, learner_b, fa, range(4, 9), prev=rec3.digest, start_version=4)
    assert store_b.trunk_head(RUN, fa)["version"] == 3
    assert [r.version for r, _b in learner_b.poll_records(fa, 3)] == [4, 5, 6, 7, 8]
    assert store_b.trunk_head(RUN, fa)["version"] == 8 and home_b.metrics["mirror_pulls"] >= 1
    # Same-version fork: the mirror's head digest disagrees with the home's
    # -> rebuild from genesis, then serve the home's chain.
    with sqlite3.connect(store_b.path) as db:
        db.execute("UPDATE trunk_heads SET digest='forged' WHERE run_id=? AND fragment_id=?", (RUN, fa))
        db.execute("UPDATE trunk_versions SET digest='forged' WHERE run_id=? AND fragment_id=? AND version=8", (RUN, fa))
    assert learner_b.head(fa) == (8, chain[8][0].digest)
    assert home_b.metrics["mirror_rebuilds"] == 1
    assert [r.version for r, _b in learner_b.poll_records(fa, 0)] == list(range(1, 9))
    # Rollback: the home's chain vanished below the mirror's head -> rebuild.
    store_a.trunk_mirror_reset(RUN, fa)   # simulate the home losing its rows
    assert learner_b.head(fa) == (0, "")
    assert home_b.metrics["mirror_rebuilds"] == 2 and store_b.trunk_head(RUN, fa) is None
    # Source outage: the mirror serves what it holds and counts the failure.
    env_reset, _ = _offer(learner_b, fa, 0, offer_id="after-reset", incarnation=2)
    rec_r1, blob_r1 = _record(fa, 1, prev_digest="genesis", contributors=[_contributor(env_reset)], seed=42)
    syncer_a.publish(rec_r1, blob_r1)
    assert learner_b.poll_records(fa, 0) == [(rec_r1, blob_r1)]
    pair.stop("a")
    assert learner_b.poll_records(fa, 0) == [(rec_r1, blob_r1)]
    assert learner_b._last_head["stale"] is True and learner_b._last_head["authoritative_version"] == 1
    head = learner_b.head(fa)
    assert head == (1, rec_r1.digest) and head.stale is True and head.authoritative_version == 1
    assert home_b.metrics["mirror_pull_failures"] >= 1


# --------------------------------------------------------------------------
# 6. lease: tokens, expiry, forgery, renewal, restart
# --------------------------------------------------------------------------

def test_lease_token_expiry_forgery_and_renewal(solo):
    home = solo.home("a")
    home.lease_ttl_s = 0.6
    learner = solo.learner("a")
    s1 = solo.syncer("a", holder_id=1, auto_renew=False)
    s2 = solo.syncer("a", holder_id=2, auto_renew=True)
    # No lease at all: nothing publishes.
    env0, _ = _offer(learner, 0, 0, term=1)
    rec1, blob1 = _record(0, 1, prev_digest="genesis", contributors=[_contributor(env0)], term=1)
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.publish(rec1, blob1)
    # Genesis registration rides the lease: before the first publish the
    # head is (0, genesis) and NOT known; the learner reads both.
    assert learner.head(0) == (0, "") and learner.head(0).known is False
    assert s1.lease([0, 1], genesis={0: "genesis", 1: "genesis-1"}) == 1 and s1.token and s1.is_leader
    head0 = learner.head(0)
    assert head0 == (0, "genesis") and head0.known is False and head0.sealed is False
    assert learner.head(1) == (0, "genesis-1") and learner.head(1).known is False
    assert learner.head(2) == (0, "")                          # nothing registered for 2
    assert s1.lease([0]) == 1                                  # renewal with the token
    with pytest.raises(NotLeader, match="held"):
        s2.lease([0])
    assert s1.publish(rec1, blob1)["term"] == 1
    head0 = learner.head(0)
    assert head0 == (1, rec1.digest) and head0.known is True and head0.term == 1
    assert s1.lease([0], genesis={0: "too-late"}) == 1          # ignored once published
    assert learner.head(0) == (1, rec1.digest)
    # A forged higher term in the record cannot mint anything.
    env1, _ = _offer(learner, 0, 1, term=1)
    forged, forged_blob = _record(0, 2, prev_digest=rec1.digest, term=2, contributors=[_contributor(env1)])
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.publish(forged, forged_blob)
    assert home.current_term(RUN, 0) == 1
    # The lease lapses (no renewal): the old holder cannot publish, put a
    # checkpoint or retain; the new holder gets term 2 and can.
    time.sleep(0.8)
    assert not s1.is_leader
    rec2_old, blob2_old = _record(0, 2, prev_digest=rec1.digest, term=1, contributors=[_contributor(env1)])
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.publish(rec2_old, blob2_old)
    assert s2.lease([0]) == 2
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.publish(rec2_old, blob2_old)
    ckpt_old, payloads_old = _checkpoint(0, 1, term=1)
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.put_checkpoint(ckpt_old, payloads_old)
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.retain_until(0, 1)
    # Boxes at the old term are fenced; the new term proceeds.
    learner2 = solo.learner("a", node_id=1)
    with pytest.raises(TrunkSendRefused, match="stale_term"):
        _offer(learner2, 0, 1, term=1, offer_id="old-term")
    env_new, _ = _offer(learner2, 0, 1, term=2, offer_id="new-term")
    rec2, blob2 = _record(0, 2, prev_digest=rec1.digest, term=2, contributors=[_contributor(env_new)])
    ack = s2.publish(rec2, blob2)
    assert ack["accepted"] and ack["term"] == 2
    assert solo.servicers["a"].store.trunk_head(RUN, 0)["term"] == 2
    # Renewal keeps the lease alive past its ttl: s2 still publishes.
    time.sleep(1.0)
    assert s2.is_leader and s2.metrics.get("lease_renewals", 0) >= 1
    env2, _ = _offer(learner, 0, 2, term=2)
    rec3, blob3 = _record(0, 3, prev_digest=rec2.digest, term=2, contributors=[_contributor(env2)])
    assert s2.publish(rec3, blob3)["head_version"] == 3
    # The lease is durable: a fresh TrunkHome over the same store sees it.
    again = TrunkHome(store=solo.servicers["a"].store, relays=solo.relays, self_relay=solo.relays[0])
    assert again.current_term(RUN, 0) == 2 and again.status(RUN)["lease"]["holder_id"] == 2


# --------------------------------------------------------------------------
# 7. end to end incl. FINAL seal
# --------------------------------------------------------------------------

def test_end_to_end_with_final_seal(solo):
    home = solo.home("a")
    home.keep_blobs = 2
    store = solo.servicers["a"].store
    learners = [solo.learner("a", node_id=n) for n in (0, 1)]
    syncer = solo.syncer("a", holder_id=7)
    term = syncer.lease([0])
    assert term == 1
    envs = [_offer(learner, 0, 0, term=term) for learner in learners]
    pulled = syncer.pull_envelopes([0], 0)
    assert [seq for seq, _e, _p in pulled] == [1, 2]
    assert [e for _s, e, _p in pulled] == [envs[0][0], envs[1][0]]
    assert [p for _s, _e, p in pulled] == [envs[0][1], envs[1][1]]
    contributors = [_contributor(envs[0][0], "accepted"), _contributor(envs[1][0], "rejected:rms_bound")]
    rec1, blob1 = _record(0, 1, prev_digest="genesis", contributors=contributors, term=term)
    assert syncer.publish(rec1, blob1)["head_version"] == 1
    for learner in learners:
        assert learner.head(0) == (1, rec1.digest)
        (rec, blob), = learner.poll_records(0, 0)
        assert rec == rec1 and blob == blob1
        by_offer = {c.offer_id: c.disposition for c in rec.contributors}
        expected = "accepted" if learner.node_id == 0 else "rejected:rms_bound"
        assert by_offer[envs[learner.node_id][0].offer_id] == expected
        assert dict(rec.stats)["step_s_p50"] == 6.2
    ckpt, payloads = _checkpoint(0, 1, term=term)
    assert syncer.put_checkpoint(ckpt, payloads)["accepted"]
    assert learners[1].fetch_absolute(0, 1) == (1, payloads["pub"])
    with pytest.raises(TrunkTransportError):
        learners[1].fetch_absolute(0, 0)
    assert syncer.retain_until(0, 1)["collected"] == 2
    assert store.trunk_env_count(RUN, 0) == 0
    # KEEP_BLOBS = 2.
    records, last = _publish_chain(syncer, learners[0], 0, (2, 3, 4), prev=rec1.digest, term=term)
    records[1] = (rec1, blob1)
    store.drain_blob_collection()
    assert not store.blobs.has(cid(blob1)) and not store.blobs.has(cid(records[2][1]))
    assert store.blobs.has(cid(records[3][1])) and store.blobs.has(cid(records[4][1]))
    assert learners[0].poll_records(0, 0) == []                   # stops before version 1
    assert learners[0].metrics["blob_unavailable"] == 1
    assert learners[0].poll_records(0, 2) == [records[3], records[4]]
    assert learners[0].head(0) == (4, records[4][0].digest)
    assert learners[0].fetch_absolute(0, 4) == (1, payloads["pub"])
    ckpt4, payloads4 = _checkpoint(0, 4, term=term, seed=3)
    by_cid = {cid(data): data for data in payloads4.values()}      # S1a keys payloads by cid
    assert syncer.put_checkpoint(ckpt4, by_cid)["accepted"]
    assert learners[0].fetch_absolute(0, 4) == (4, payloads4["pub"])
    got_ckpt, got_payloads = syncer.get_checkpoint(0)
    assert got_ckpt == ckpt4 and all(got_payloads[c] == by_cid[c] for c in by_cid)
    # A box that hydrated mid-version bumps its incarnation and CAN resubmit.
    for inc in (2, 3):
        _offer(learners[0], 0, 4, term=term, incarnation=inc, offer_id=f"inc{inc}", seed=inc)
    with pytest.raises(TrunkSendRefused, match="duplicate_version"):
        _offer(learners[0], 0, 4, term=term, incarnation=3, offer_id="inc3-again", seed=9)
    slots = [(e.node_id, e.incarnation, e.version) for _s, e, _p in syncer.pull_envelopes([0], 0)]
    assert slots[-2:] == [(0, 2, 4), (0, 3, 4)]
    # FINAL: one NOOP with reason "final" seals the fragment in the commit.
    final = _final(0, 5, prev_digest=last, term=term)
    ack = syncer.publish(final, None)
    assert ack["accepted"] and ack["sealed"] and ack["head_version"] == 5
    info = learners[0].head_info(0)
    assert info["sealed"] and info["version"] == 5 and info["digest"] == last
    with pytest.raises(TrunkSendRefused, match="sealed") as refusal:
        _offer(learners[1], 0, 5, term=term)
    assert refusal.value.reason == "sealed"
    after, _ = _record(0, 6, prev_digest=last, term=term, kind="NOOP")
    with pytest.raises(TrunkRefused, match="sealed"):
        syncer.publish(after, None)
    assert syncer.reconcile(0, 6) == "absent"
    # The FINAL record keeps being served (with the blobs still retained).
    tail = learners[0].poll_records(0, 3)
    assert [r.version for r, _b in tail] == [4, 5] and tail[-1][0].kind == "NOOP" and tail[-1][0].reason == "final"
    assert tail[-1][1] is None
    # The FINAL absolute is retained forever, whatever `keep_absolutes` says.
    home.keep_absolutes = 1
    store.trunk_absolute_put(RUN, 0, 9, digest="stray", cid=cid(b"stray"), term=term, nbytes=5, now=1.0)
    store.blobs.put(b"stray")
    assert store.trunk_absolute_evict(RUN, 0, 1) == 1          # version 1's absolute goes ...
    assert store.trunk_absolute_newest(RUN, 0, 5)["version"] == 4   # ... the FINAL one (4 <= 5) stays
    assert learners[0].fetch_absolute(0, 5) == (4, payloads4["pub"])
    assert syncer.put_checkpoint(ckpt4, by_cid)["accepted"]     # idempotent after the seal
    health = solo.stub("a").Health(pb.HealthRequest(run_id=RUN))
    assert health.metrics["trunk_home_publish_committed"] == 5.0
    assert health.metrics["trunk_home_fragments_sealed"] == 1.0


# --------------------------------------------------------------------------
# 8. phased commit (S1a drives the order): CAS, lost acks, reconcile, restart
# --------------------------------------------------------------------------

def test_phased_commit_lost_acks_reconcile_and_restart(solo):
    home = solo.home("a")
    learner = solo.learner("a", node_id=0)
    learner2 = solo.learner("a", node_id=1)
    # Every reply of s1's publish RPCs is lost once: the transport retries.
    lossy = _Lossy(solo.stub("a"), ["TrunkPublishVersion", "TrunkRetainUntil", "TrunkPutCheckpoint"], alternate=True)
    s1 = solo.syncer("a", holder_id=1, stub=lossy, max_attempts=3)
    assert s1.lease([0]) == 1
    env0, _ = _offer(learner, 0, 0)
    rec1, blob1 = _record(0, 1, prev_digest="genesis", contributors=[_contributor(env0)])
    with pytest.raises(TrunkRefused, match="blob_missing"):
        s1.put_record(rec1)
    assert s1.reconcile(0, 1) == "absent"
    assert s1.put_blob(0, 1, rec1.blob_cid, blob1)["accepted"]          # lost ack -> retry -> dedup put
    with pytest.raises(TrunkRefused, match="blob_mismatch"):
        s1.put_blob(0, 1, rec1.blob_cid, blob1 + b"x")
    assert s1.reconcile(0, 1) == "absent"
    assert s1.put_record(rec1)["reason"] == "staged"                     # lost ack -> retry -> staged
    assert s1.version_state(0, 1)["outcome"] == "uncommitted"
    assert learner.poll_records(0, 0) == [] and learner.head(0) == (0, "")
    other, _ = _record(0, 1, prev_digest="genesis", contributors=[_contributor(env0)], seed=9)
    with pytest.raises(TrunkRefused, match="record_mismatch"):
        s1.commit_record(other)
    ack = s1.commit_record(rec1)                                        # lost ack -> retry -> duplicate
    assert ack["accepted"] and ack["reason"] == "duplicate" and ack["outcome"] == "committed"
    assert lossy.dropped["TrunkPublishVersion"] >= 3 and s1.metrics["rpc_errors:commit_record"] >= 1
    assert s1.reconcile(0, 1) == "committed"
    assert learner.poll_records(0, 0) == [(rec1, blob1)]
    # A lost reply followed by a RECOMPUTED record (different stats): the
    # relay refuses the conflict; reconcile names the committed hash; the
    # syncer adopts the committed record from poll_records.
    env1, _ = _offer(learner, 0, 1)
    rec2, blob2 = _record(0, 2, prev_digest=rec1.digest, contributors=[_contributor(env1)])
    assert s1.put_blob(0, 2, rec2.blob_cid, blob2)["accepted"]
    assert s1.put_record(rec2, committed=True)["outcome"] == "committed"
    recomputed = WIRE.VersionRecord(**{**th.to_plain(rec2), "stats": {"cons": 0.9, "N": 1.0, "step_s_p50": 5.0},
                                       "contributors": rec2.contributors})
    with pytest.raises(TrunkRefused, match="version_conflict"):
        s1.put_record(recomputed, committed=True)
    state = s1.version_state(0, 2)
    assert state["outcome"] == "committed" and state["record_hash"] == getattr(rec2, "hash", th.record_hash_of(th.to_plain(rec2)))
    adopted = [r for r, _b in s1.poll_records(0, 1)]
    assert adopted == [rec2]
    # The relay restarts from its persisted store mid-commit: a staged row,
    # the head, the lease and the envelope cursor all survive.
    env2, _ = _offer(learner2, 0, 2)
    rec3, blob3 = _record(0, 3, prev_digest=rec2.digest, contributors=[_contributor(env2)])
    plain = solo.syncer("a", holder_id=1)
    plain.term, plain.token = s1.term, s1.token
    assert plain.put_blob(0, 3, rec3.blob_cid, blob3)["accepted"]
    assert plain.put_record(rec3)["reason"] == "staged"
    solo.restart("a")
    home = solo.home("a")
    fresh = solo.syncer("a", holder_id=1)
    fresh.term, fresh.token = s1.term, s1.token
    fresh_learner = solo.learner("a", node_id=0)
    assert fresh.reconcile(0, 3) == "uncommitted"
    assert fresh_learner.head(0) == (2, rec2.digest) and fresh_learner.poll_records(0, 2) == []
    assert fresh.lease([0]) == 1                                         # renewal with the same token
    assert fresh.commit_record(rec3)["outcome"] == "committed"
    assert fresh_learner.poll_records(0, 2) == [(rec3, blob3)]
    assert [e.offer_id for _s, e, _p in fresh.pull_envelopes([0], 0)] == [env0.offer_id, env1.offer_id, env2.offer_id]
    env3, _ = _offer(fresh_learner, 0, 3)
    assert [s for s, _e, _p in fresh.pull_envelopes([0], 3)] == [4]      # the cursor did not restart
    # The old holder's lease lapses; the next holder gets term 2 and the
    # old holder's late commit is refused, its staged row never visible.
    env3b, _ = _offer(learner2, 0, 3)
    rec4_old, blob4_old = _record(0, 4, prev_digest=rec3.digest, term=1, contributors=[_contributor(env3b)])
    assert fresh.put_blob(0, 4, rec4_old.blob_cid, blob4_old)["accepted"]
    assert fresh.put_record(rec4_old)["reason"] == "staged"
    home.lease_ttl_s = 0.3
    fresh.lease([0])                                                     # renew with the short ttl
    time.sleep(0.5)
    s2 = solo.syncer("a", holder_id=2)
    assert s2.lease([0]) == 2
    with pytest.raises(TrunkRefused, match="lease_lost"):
        fresh.commit_record(rec4_old)
    assert fresh.reconcile(0, 4) == "uncommitted" and fresh_learner.head(0) == (3, rec3.digest)
    env3c, _ = _offer(fresh_learner, 0, 3, term=2, offer_id="t2", incarnation=2)
    rec4, blob4 = _record(0, 4, prev_digest=rec3.digest, term=2, contributors=[_contributor(env3c)], seed=3)
    assert s2.put_blob(0, 4, rec4.blob_cid, blob4)["accepted"]
    assert s2.put_record(rec4, committed=True)["outcome"] == "committed"
    assert fresh_learner.poll_records(0, 3) == [(rec4, blob4)]
    with pytest.raises(TrunkRefused, match="version_conflict"):
        fresh.commit_record(rec4_old)
    # Restart AFTER a seal: the seal is durable.
    final = _final(0, 5, prev_digest=rec4.digest, term=2)
    assert s2.publish(final, None)["sealed"]
    solo.restart("a")
    after = solo.learner("a", node_id=5)
    assert after.head_info(0)["sealed"] is True
    with pytest.raises(TrunkSendRefused, match="sealed"):
        _offer(after, 0, 5, term=2)
    s2b = solo.syncer("a", holder_id=2)
    s2b.term, s2b.token = s2.term, s2.token
    assert s2b.reconcile(0, 5) == "committed" and s2b.version_state(0, 5)["sealed"]
    store = BackboneStore(str(solo.tmp_path / "a" / "a.db"))
    try:
        assert store.trunk_head(RUN, 0)["sealed"] is True
    finally:
        store.close()


# --------------------------------------------------------------------------
# 9. same-holder re-claim mid-lease (a restarted syncer resumes at once)
# --------------------------------------------------------------------------

def test_same_holder_reclaims_mid_lease_foreign_held_expiry_mints(solo):
    home = solo.home("a")
    learner = solo.learner("a")
    s1 = solo.syncer("a", holder_id=1, auto_renew=False)
    assert s1.lease([0]) == 1
    token1 = s1.token
    env0, _ = _offer(learner, 0, 0)
    rec1, blob1 = _record(0, 1, prev_digest="genesis", contributors=[_contributor(env0)])
    assert s1.publish(rec1, blob1)["head_version"] == 1
    # The same holder restarts mid-lease (no token in hand): same term, a
    # fresh token, publishing continues; the old token is fenced.
    s1_restarted = solo.syncer("a", holder_id=1, auto_renew=False)
    assert s1_restarted.lease([0]) == 1
    assert s1_restarted.token and s1_restarted.token != token1
    assert s1_restarted.metrics["lease_reclaimed"] == 1 and home.metrics["lease_reclaimed"] == 1
    env1, _ = _offer(learner, 0, 1)
    rec2, blob2 = _record(0, 2, prev_digest=rec1.digest, contributors=[_contributor(env1)])
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.publish(rec2, blob2)                                # the pre-restart process
    assert s1_restarted.publish(rec2, blob2)["head_version"] == 2
    assert s1_restarted.lease([0]) == 1                        # ordinary renewal with the new token
    assert s1_restarted.metrics["lease_renewed"] == 1
    # A foreign holder on the live lease stays held.
    s2 = solo.syncer("a", holder_id=2, auto_renew=False)
    with pytest.raises(NotLeader, match="held"):
        s2.lease([0])
    # After expiry a new claimant mints term + 1 and the old holder's
    # re-claim is then refused.
    home.lease_ttl_s = 0.3
    s1_restarted.lease([0])
    time.sleep(0.5)
    assert s2.lease([0]) == 2
    with pytest.raises(NotLeader, match="held"):
        s1_restarted.lease([0])
    env2, _ = _offer(learner, 0, 2, term=2)
    rec3, blob3 = _record(0, 3, prev_digest=rec2.digest, term=2, contributors=[_contributor(env2)])
    assert s2.publish(rec3, blob3)["term"] == 2
    assert home.status(RUN)["lease"]["holder_id"] == 2 and home.status(RUN)["lease"]["term"] == 2


# --------------------------------------------------------------------------
# 10. Review final #3 / Review #1: the full lease grant, renewal, release,
#     term change and lease_lost are all visible to the syncer core
# --------------------------------------------------------------------------

def test_lease_grant_is_full_and_term_changes_surface(solo):
    home = solo.home("a")
    learner = solo.learner("a")
    events: list = []
    s1 = solo.syncer("a", holder_id=1, auto_renew=False, on_lease_change=events.append)
    g = s1.lease([0])
    assert isinstance(g, LeaseGrant) and isinstance(g, int) and g == 1 and g.term == 1
    assert g.token == s1.token and g.holder == 1 and g.reason == "granted" and g.generation == 0
    assert g.ttl_s > 0 and g.expires_in_s == g.ttl_s and g.expires_at > time.time()
    assert g.credentials() == {"holder": 1, "term": 1, "token": g.token}
    assert s1.last_grant is g and s1.is_leader and not s1.lease_lost
    r = s1.renew_lease(g.credentials(), [0])
    assert r == 1 and r.reason == "renewed" and r.token == g.token and r.generation == 0
    env0, _ = _offer(learner, 0, 0)
    rec1, blob1 = _record(0, 1, prev_digest="genesis", contributors=[_contributor(env0)])
    assert s1.publish(rec1, blob1)["head_version"] == 1
    # The lease lapses (no renewal) and another holder mints term 2: the
    # core's next publish is `lease_lost` -- surfaced, not retried silently.
    home.lease_ttl_s = 0.3
    s1.renew_lease(g.credentials(), [0])
    time.sleep(0.5)
    s2 = solo.syncer("a", holder_id=2, auto_renew=False)
    assert s2.lease([0]) == 2
    env1, _ = _offer(learner, 0, 1, term=2)
    stale, stale_blob = _record(0, 2, prev_digest=rec1.digest, term=1, contributors=[_contributor(env1)])
    with pytest.raises(TrunkRefused, match="lease_lost"):
        s1.publish(stale, stale_blob)
    assert s1.lease_lost is True and not s1.is_leader and events == [None]
    # Re-acquiring under the same holder while term 2 is live is refused;
    # after the holder of term 2 releases, term 3 is minted and the change
    # is delivered through the grant AND the callback.
    with pytest.raises(NotLeader, match="held"):
        s1.lease([0])
    assert s2.release_lease() is True
    g3 = s1.lease([0])
    assert g3 == 3 and g3.reason == "granted" and g3.generation == 1 and not s1.lease_lost
    assert events[-1] is g3 and events[-1].term == 3
    rec2, blob2 = _record(0, 2, prev_digest=rec1.digest, term=3, contributors=[_contributor(env1)])
    assert s1.publish(rec2, blob2)["term"] == 3
    # A claim with an empty token from the live holder is a re-claim (same
    # term, fresh token) -- what a restarted process does.
    g3b = s1.lease([0], token="")
    assert g3b == 3 and g3b.reason == "reclaimed" and g3b.token != g3.token and g3b.generation == 1


# --------------------------------------------------------------------------
# 11. Review final #4: a stale mirror is marked, never regresses, and the
#     learner retries the next endpoint before accepting a stale answer
# --------------------------------------------------------------------------

def test_stale_mirror_is_marked_and_never_regresses(pair):
    fa = pair.fragment_homed_at("a")
    home_b = pair.home("b")
    store_b = pair.servicers["b"].store
    syncer_a = pair.syncer("a")
    assert syncer_a.lease([fa]) == 1
    learner_a = pair.learner("a", node_id=0)
    learner_b = pair.learner("b", node_id=0)              # regional relay b first, then a
    learner_b._stubs.endpoints.append(pair.endpoints["a"])
    chain, last = _publish_chain(syncer_a, learner_a, fa, (1, 2, 3))
    head = learner_b.head(fa)
    assert head == (3, last) and head.stale is False and head.authoritative_version == 3
    assert [r.version for r, _b in learner_b.poll_records(fa, 0)] == [1, 2, 3]
    # The home goes away: the mirror's answer is STALE, carries the last
    # authoritative head, and is only accepted after the other endpoint
    # failed too.
    pair.stop("a")
    head = learner_b.head(fa)
    assert head == (3, last) and head.stale is True and head.authoritative_version == 3
    assert learner_b.metrics["head_stale_answers"] >= 1 and learner_b.metrics["rpc_errors:head"] >= 1
    assert [r.version for r, _b in learner_b.poll_records(fa, 2)] == [3]
    assert learner_b._last_head["stale"] is True
    # Regression guard: the mirror loses its chain while the home is
    # unreachable -> it refuses (mirror_regressed) rather than serve 0.
    store_b.trunk_mirror_reset(RUN, fa)
    with pytest.raises(TrunkTransportError, match="mirror_regressed"):
        learner_b.head(fa)
    with pytest.raises(TrunkTransportError, match="mirror_regressed"):
        learner_b.poll_records(fa, 0)
    assert home_b.metrics["mirror_regression_refusals"] >= 2
    # The home is back: the mirror re-syncs from it (fresh) and the floor is
    # re-established at the authoritative head.
    pair.restart("a")

    def fresh_again():
        try:
            return not learner_b.head(fa).stale      # cached channels reconnect with backoff
        except TrunkTransportError:
            return False

    _wait(fresh_again, 15.0)
    head = learner_b.head(fa)
    assert head == (3, last) and head.stale is False and head.authoritative_version == 3
    assert [r.version for r, _b in learner_b.poll_records(fa, 0)] == [1, 2, 3]


# --------------------------------------------------------------------------
# 12. Review final #9 / Review #5: checkpoint replication is asynchronous, a
#     hung peer never blocks the ack, the commit path or start; the syncer
#     waits on replicas separately and retention stays gated
# --------------------------------------------------------------------------

def test_checkpoint_replication_is_async_and_a_hung_peer_never_blocks(pair):
    fa = pair.fragment_homed_at("a")
    home_a = pair.home("a")
    store_b = pair.servicers["b"].store
    syncer_a = pair.syncer("a")
    learner_a = pair.learner("a", node_id=0)
    assert syncer_a.lease([fa]) == 1
    records, last = _publish_chain(syncer_a, learner_a, fa, (1,))

    def hung_peer(run_id, c, payloads):        # the peer RPC hangs until its (short) budget
        time.sleep(1.0)
        return 0, ["b:DEADLINE_EXCEEDED"]

    home_a._replicate_checkpoint = hung_peer
    ckpt1, payloads1 = _checkpoint(fa, 1)
    t0 = time.monotonic()
    ack = syncer_a.put_checkpoint(ckpt1, payloads1)
    assert time.monotonic() - t0 < 0.5, "the checkpoint ack never waits on a peer"
    assert ack["accepted"] and ack["replication"] == "pending" and ack["replicas"] == 0 and ack["required"] == 1
    assert syncer_a.checkpoint_state(fa, 1)["replication"] == "pending"
    with pytest.raises(TrunkRefused, match="replication_timeout"):
        syncer_a.wait_checkpoint_replicas(fa, 1, timeout_s=0.2)
    with pytest.raises(TrunkRefused, match="checkpoint_required"):
        syncer_a.retain_until(fa, 1)                   # nothing replicated yet: no GC
    # The commit path keeps going while the peer hangs.
    t0 = time.monotonic()
    more, last = _publish_chain(syncer_a, learner_a, fa, (2, 3), prev=last, start_version=2)
    assert time.monotonic() - t0 < 1.0
    state = syncer_a.wait_checkpoint_replicas(fa, 1, timeout_s=5.0)
    assert state["replication"] == "partial" and state["replicas"] == 0 and state["replica_errors"] == ["b:DEADLINE_EXCEEDED"]
    with pytest.raises(TrunkRefused, match="checkpoint_required"):
        syncer_a.retain_until(fa, 1)
    # The peer recovers: the next checkpoint replicates, and put_checkpoint
    # can wait client-side (never relay-side) for the replicas.
    del home_a._replicate_checkpoint
    ckpt3, payloads3 = _checkpoint(fa, 3)
    ack = syncer_a.put_checkpoint(ckpt3, payloads3, wait_replicas=1, wait_timeout_s=10.0)
    assert ack["replication"] == "done" and ack["replicas"] == 1
    assert store_b.trunk_checkpoint_get(RUN, fa, 3) is not None
    assert syncer_a.retain_until(fa, 3)["reason"] == "accepted"
    # A checkpoint bigger than the relay's checkpoint cap is refused early.
    home_a.max_checkpoint_bytes = 1024
    ckpt4, payloads4 = _checkpoint(fa, 4)
    with pytest.raises(TrunkRefused, match="too_large"):
        syncer_a.put_checkpoint(ckpt4, payloads4)


# --------------------------------------------------------------------------
# 13. Review final #15: distinct endpoint orders per box and blob fan-out
#     sharded across every relay
# --------------------------------------------------------------------------

def test_learner_endpoint_order_and_blob_sharding(pair):
    eps = ["a:1", "b:1", "c:1", "d:1"]
    assert endpoint_order_for(eps, 0) == ["a:1", "b:1", "c:1", "d:1"]
    assert endpoint_order_for(eps, 1) == ["a:1", "c:1", "d:1", "b:1"]
    assert endpoint_order_for(eps, 2) == ["a:1", "d:1", "b:1", "c:1"]
    assert endpoint_order_for(eps, 1, prefer_local=False) == ["b:1", "c:1", "d:1", "a:1"]
    assert endpoint_order_for(["only:1"], 7) == ["only:1"]
    fa = pair.fragment_homed_at("a")
    home_a, home_b = pair.home("a"), pair.home("b")
    syncer_a = pair.syncer("a")
    assert syncer_a.lease([fa]) == 1
    seed = pair.learner("a", node_id=9)
    chain, last = _publish_chain(syncer_a, seed, fa, (1, 2))
    ckpt, payloads = _checkpoint(fa, 2)
    syncer_a.put_checkpoint(ckpt, payloads, wait_replicas=1, wait_timeout_s=10.0)
    both = [pair.endpoints["a"], pair.endpoints["b"]]
    served_a = home_a.metrics.get("records_served", 0.0)
    served_b = home_b.metrics.get("records_served", 0.0)
    abs_a = home_a.metrics.get("absolutes_served", 0.0)
    abs_b = home_b.metrics.get("absolutes_served", 0.0)
    for node in range(4):
        learner = RelayLearnerTransport(both, run_id=RUN, node_id=node, wire=WIRE, timeout_s=30.0)
        pair.transports.append(learner)
        assert [r.version for r, _b in learner.poll_records(fa, 0)] == [1, 2]
        assert learner.fetch_absolute(fa, 2) == (2, payloads["pub"])
    # Both relays served records and absolutes: the fan-out is spread by
    # (node, fragment), not concentrated on the home.
    assert home_a.metrics["records_served"] > served_a and home_b.metrics["records_served"] > served_b
    assert home_a.metrics["absolutes_served"] > abs_a and home_b.metrics["absolutes_served"] > abs_b


# --------------------------------------------------------------------------
# 14. Review #13: a pull page stops in front of a hole; a permanently broken
#     row is dropped loudly instead of silently skipped
# --------------------------------------------------------------------------

def test_pull_page_stops_before_a_hole(solo):
    home = solo.home("a")
    store = solo.servicers["a"].store
    learners = [solo.learner("a", node_id=n) for n in (0, 1, 2)]
    syncer = solo.syncer("a")
    sent = [_offer(learners[n], 0, 0) for n in (0, 1, 2)]
    # The middle row loses its packet bytes (not under retention).
    victim = sent[1][1][("rda", "fresh")]
    assert store.blobs.unlink(cid(victim))
    page = syncer.pull_envelopes([0], 0)
    assert [s for s, _e, _p in page] == [1]                       # stops in front of the hole
    assert home.metrics["env_pull_incomplete"] == 1 and home.metrics["env_dropped_missing_packets"] == 1
    assert store.trunk_env_count(RUN, 0) == 2
    page = syncer.pull_envelopes([0], 1)
    assert [s for s, _e, _p in page] == [3]                       # the hole is gone, the cursor moved on
    assert [e.node_id for _s, e, _p in syncer.pull_envelopes([0], 0)] == [0, 2]
