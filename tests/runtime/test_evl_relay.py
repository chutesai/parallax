"""Expert Version Log -- relay transport half (EXPERT_VERSION_LOG.md §3.2,
§3.3, A3, C3), over REAL gRPC on loopback.

The log itself (``mesh.runtime.backbone.expert_log``) is another
implementer's module and lands concurrently; these tests drive the relay
with a tiny in-test ``FakeExpertVersionLog`` that honors the same API
(append / append_many / root / tail / plan / ...), so the transport is
pinned independently of the bank's internals. One integration test runs
against the real module when it imports.
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
import threading
import time
import types

import grpc
import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.server import (
    _EVL_PUBLISH_SLOT,
    _FANOUT_ALL_SLOT,
    BackboneConfig,
    BackboneServicer,
    Mailbox,
    MailboxItem,
    serve,
)
from mesh.runtime.backbone.store import BlobStore, keyframe_head_fields_from_frame
from mesh.runtime.federated_relora_state import encode_federated_expert_state

RUN = "p8b-evl-t"
NUMEL = 40
CONTRIBUTORS = 4
EVL_JOURNAL_CID = 999_998


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _artifact(
    *,
    layer=1,
    expert=7,
    version=3,
    scale=2,
    term=0,
    epoch=0,
    kind="keyframe",
    seed=0,
    run_id=RUN,
    source_step=96,
):
    """A REAL wire frame through the production codec (copied from
    tests/test_keyframe_head_store.py so the relay parses what owners
    actually ship)."""
    generator = torch.Generator().manual_seed(seed + 17 * version)
    codes = torch.randint(
        -1, 2, (NUMEL,), dtype=torch.int8, generator=generator
    )
    alphas = torch.tensor([0.5, 0.25], dtype=torch.float32)
    carry = torch.zeros(6, dtype=torch.bfloat16)
    old = torch.zeros_like(codes) if kind == "keyframe" else torch.roll(
        codes, 1
    )
    encoded = encode_federated_expert_state(
        old,
        codes,
        alphas,
        carry,
        kind=kind,
        base_version=-1 if kind == "keyframe" else version - 1,
        new_version=version,
        scale_version=scale,
        contribution_sequences=torch.full(
            (CONTRIBUTORS,), -1, dtype=torch.int64
        ),
    )
    return ExpertStateArtifact.create(
        run_id=run_id,
        membership_epoch=epoch,
        key=ExpertStateKey(layer_index=layer, expert_id=expert),
        kind=kind,
        codec="federated-relora-state-v2",
        base_version=-1 if kind == "keyframe" else version - 1,
        new_version=version,
        update_id=f"t-{kind}-v{version}-s{seed}-e{epoch}",
        source_step=source_step,
        activation_step=source_step,
        base_checksum="" if kind == "keyframe" else "b" * 8,
        new_checksum=encoded.state_checksum,
        payload=encoded.payload,
        writer_term=term,
    )


# ------------------------------------------------------------ fake log --


@dataclasses.dataclass
class _FakeEntry:
    lsn: int
    run_id: str
    wire_key: str
    kind: str
    base_version: int
    new_version: int
    base_checksum: str
    new_checksum: str
    writer_term: int
    membership_epoch: int
    cid: str
    nbytes: int
    update_id: str
    stored_at: float


@dataclasses.dataclass
class _FakeServeItem:
    wire_key: str
    kind: str
    cid: str
    base_version: int
    new_version: int
    new_checksum: str
    nbytes: int
    payload: bytes


def _fake_root(run_id, items) -> str:
    h = hashlib.sha256(str(run_id).encode())
    for wire_key, (version, checksum) in sorted(items):
        h.update(f"{wire_key}\x00{int(version)}\x00{checksum}\n".encode())
    return h.hexdigest()


class FakeExpertVersionLog:
    """Same API as expert_log.ExpertVersionLog; serves the LATEST frame per
    key (no consolidation), idempotent by cid, version-monotonic per key."""

    instances: list = []

    def __init__(
        self, run_id, store, *, snapshot_every=8, retain_snapshots=2,
        record=None, journal=True, on_gap=None, **_ignored):
        self.run_id = str(run_id)
        self.store = store
        self.record = record or (lambda *a, **k: None)
        self.entries: list = []
        self._tail: dict = {}
        self._latest: dict = {}
        self._frames: dict = {}
        self._cids: set = set()
        self._lock = threading.RLock()
        self.started = False
        self.closed = False
        FakeExpertVersionLog.instances.append(self)

    def start(self):
        self.started = True

    def close(self):
        self.closed = True

    def append(self, frame, *, composer_id, now=None):
        frame = bytes(frame)
        fields = keyframe_head_fields_from_frame(frame)
        if fields is None:
            return False, None, "unparseable"
        if str(fields["run_id"]) != self.run_id:
            return False, None, "run_mismatch"
        cid = BlobStore.cid_of(frame)
        with self._lock:
            if cid in self._cids:
                return False, None, "duplicate"
            key = str(fields["wire_key"])
            version = int(fields["base_version"])
            term = int(fields["writer_term"])
            prev = self._latest.get(key)
            if prev is not None and term < prev.writer_term:
                return False, None, "term_regression"
            if prev is not None and version <= prev.new_version:
                return False, None, "duplicate"
            if self.store is not None:
                self.store.blobs.put(frame)
            self._cids.add(cid)
            entry = _FakeEntry(
                lsn=len(self.entries) + 1, run_id=self.run_id, wire_key=key,
                kind=str(fields["kind"]),
                base_version=-1 if fields["kind"] == "keyframe" else version - 1,
                new_version=version, base_checksum="",
                new_checksum=str(fields["state_checksum"]), writer_term=term,
                membership_epoch=int(fields["membership_epoch"]), cid=cid,
                nbytes=len(frame), update_id="", stored_at=time.time(),
            )
            self.entries.append(entry)
            self._latest[key] = entry
            self._frames[key] = frame
            self._tail[key] = (version, entry.new_checksum)
        self.record("evl_fake_appended")
        return True, entry, "appended"

    def append_many(self, frames, *, composer_id, backpressure=True):
        return [self.append(f, composer_id=composer_id) for f in frames]

    def root(self):
        with self._lock:
            return _fake_root(self.run_id, self._tail.items())

    def tail(self):
        with self._lock:
            return dict(self._tail)

    def keys_known(self):
        return len(self._tail)

    def last_lsn(self):
        return len(self.entries)

    def wait_applied(self, lsn, timeout_s):
        self.record("evl_fake_wait_applied")
        return True

    def plan(self, have, *, want_all=False, max_bytes=64 * 1024 * 1024,
             jump_patches=False):
        have_map = {str(k): (int(v), str(c)) for k, v, c in have}
        items = []
        total = 0
        truncated = False
        with self._lock:
            for key in sorted(self._tail):
                version, checksum = self._tail[key]
                if not want_all and have_map.get(key) == (version, checksum):
                    continue
                frame = self._frames[key]
                entry = self._latest[key]
                if items and total + len(frame) > max_bytes:
                    truncated = True
                    break
                items.append(_FakeServeItem(
                    wire_key=key,
                    kind="keyframe" if entry.kind == "keyframe" else "patch",
                    cid=entry.cid, base_version=entry.base_version,
                    new_version=version, new_checksum=checksum,
                    nbytes=len(frame), payload=frame,
                ))
                total += len(frame)
        return items, truncated

    def metrics(self):
        return {"entries": len(self.entries), "keys": len(self._tail)}


@pytest.fixture()
def fake_evl(monkeypatch):
    module = types.ModuleType("mesh.runtime.backbone.expert_log")
    module.EVL_JOURNAL_CID = EVL_JOURNAL_CID
    module.ExpertVersionLog = FakeExpertVersionLog
    module.compute_state_root = _fake_root
    module.LogEntry = _FakeEntry
    module.ServeItem = _FakeServeItem
    monkeypatch.setitem(sys.modules, "mesh.runtime.backbone.expert_log", module)
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    FakeExpertVersionLog.instances.clear()
    yield module
    FakeExpertVersionLog.instances.clear()


# ------------------------------------------------------------- helpers --


def _relay(tmp_path, name, *, peers=(), port=None, region_endpoints=None):
    port = port or _free_port()
    endpoint = f"127.0.0.1:{port}"
    config = BackboneConfig(
        region=name, self_endpoint=endpoint, peers=tuple(peers), port=port,
        round_deadline_s=30.0,
        region_endpoints=region_endpoints or {name: endpoint},
        workers=8, store_path=str(tmp_path / f"{name}.db"),
    )
    server, servicer = serve(config)
    # Roster for the identity-era ownership fence: world_size 1 makes
    # composer 0 the physical owner of every key the tests publish (owners
    # Register before publishing in production; the fence fails closed
    # without a roster).
    servicer._run(RUN).world_size = 1
    return endpoint, server, servicer


def _stop(server, servicer):
    servicer.shutdown()
    server.stop(grace=0).wait()


def _stub(endpoint):
    return pb_grpc.BackboneStub(grpc.insecure_channel(endpoint))


def _publish(stub, composer, frame, *, kind="state", run=RUN, idem=None):
    head = pb.Header(
        run_id=run, composer_id=composer, node_id=composer, kind=kind,
        idempotency_key=idem or f"pub:{BlobStore.cid_of(frame)}",
        total_bytes=len(frame), dtype="opaque",
    )
    return stub.PublishState(
        iter([pb.Frame(header=head, payload=frame)]), timeout=30
    )


def _sync(stub, **kwargs):
    kwargs.setdefault("run_id", RUN)
    kwargs.setdefault("composer_id", 5)
    return list(stub.SyncExperts(pb.SyncExpertsRequest(**kwargs), timeout=30))


def _wait(predicate, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


# --------------------------------------------------------------- tests --


def test_publish_then_sync_serves_inline_then_root_matches(tmp_path, fake_evl):
    """(1) PublishState keyframe + 3 patches -> root-only probe from a
    consumer whose root differs -> items inline -> served tail as `have`
    -> root_match. Plus the duplicate-retry ack and page truncation."""
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)
        keyframe = _artifact(layer=1, expert=7, version=3).to_bytes()
        patches = [
            _artifact(layer=1, expert=7, version=v, kind="patch").to_bytes()
            for v in (4, 5, 6)
        ]
        other = _artifact(layer=2, expert=3, version=1).to_bytes()

        ack = _publish(stub, 0, keyframe, kind="state_keyframe")
        assert ack.accepted and not ack.duplicate and ack.sequence == 1
        for idx, patch in enumerate(patches):
            ack = _publish(stub, 0, patch)
            assert ack.accepted and ack.sequence == idx + 2
        assert _publish(stub, 0, other).accepted
        log = servicer._evl[RUN]
        assert log.started and log.last_lsn() == 5

        # Exact retry: accepted with the duplicate disposition.
        again = _publish(stub, 0, patches[-1])
        assert again.accepted and again.duplicate
        assert log.last_lsn() == 5
        # A frame from another run is refused, not appended.
        foreign = _artifact(layer=3, expert=1, version=1, run_id="other").to_bytes()
        refused = _publish(stub, 0, foreign)
        assert not refused.accepted and "run_mismatch" in refused.error
        # No mailbox row anywhere: EVL publishes are appends, not mail.
        state = servicer._runs[RUN]
        assert all(len(box.items) == 0 for box in state.mailboxes.values())

        # Root-only probe, mismatching root: header + done, no items.
        msgs = _sync(stub, root="not-the-root")
        assert len(msgs) == 2
        head, trailer = msgs
        assert head.header and not head.root_match and not head.done
        assert head.relay_root == log.root()
        assert head.relay_lsn == 5 and head.keys_known == 2
        assert trailer.done and not trailer.items

        # Empty bank: want_all serves every key, inline, then the trailer.
        msgs = _sync(stub, root="x", want_all=True)
        assert msgs[0].header and not msgs[0].root_match
        items = [m.items[0] for m in msgs if m.items]
        assert [i.wire_key for i in items] == ["moe1.expert7", "moe2.expert3"]
        assert all(i.inline and len(i.payload) == i.nbytes for i in items)
        assert items[0].payload == patches[-1]
        assert items[0].new_version == 6 and items[0].kind == "patch"
        assert items[1].payload == other and items[1].kind == "keyframe"
        assert msgs[-1].done and not msgs[-1].truncated
        assert msgs[-1].total_bytes == sum(len(i.payload) for i in items)

        # A consumer holding a stale expert7 and nothing else: both served.
        msgs = _sync(
            stub, root="x",
            have=[pb.StateHave(wire_key="moe1.expert7", version=4, checksum="old")],
        )
        assert [m.items[0].wire_key for m in msgs if m.items] == [
            "moe1.expert7", "moe2.expert3",
        ]

        # Holding exactly the served tail: only the header, root_match+done.
        have = [
            pb.StateHave(
                wire_key=i.wire_key, version=i.new_version, checksum=i.new_checksum
            )
            for i in items
        ]
        msgs = _sync(stub, root=head.relay_root, have=have)
        assert len(msgs) == 1
        assert msgs[0].header and msgs[0].root_match and msgs[0].done
        # ... and want_all overrides a matching root (joiner semantics).
        msgs = _sync(stub, root=head.relay_root, have=have, want_all=True)
        assert not msgs[0].root_match
        assert sum(1 for m in msgs if m.items) == 2

        # Page cap: one item per page, truncated flag set.
        msgs = _sync(stub, root="x", want_all=True, max_bytes=1)
        assert sum(1 for m in msgs if m.items) == 1
        assert msgs[-1].done and msgs[-1].truncated

        metrics = servicer._metrics
        assert metrics["evl_publications"] == 5
        assert metrics["evl_publish_duplicates"] == 1
        assert metrics["evl_ingest_refused_run_mismatch"] == 1
        assert metrics["evl_sync_root_matches"] == 1
    finally:
        _stop(server, servicer)
    assert servicer._evl == {}
    assert all(log.closed for log in FakeExpertVersionLog.instances)


def test_state_batch_publish_unpacks_and_forwards_container(tmp_path, fake_evl, monkeypatch):
    """A state_batch container publishes as N appends (one ack, sequence
    = first lsn); a batch that is entirely duplicate acks duplicate."""
    from mesh.runtime.federated_relora_state_batch import pack_state_batch

    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)
        frames = [
            _artifact(layer=1, expert=e, version=2).to_bytes() for e in (1, 2, 3)
        ]
        blob = pack_state_batch([(f"i{n}", f) for n, f in enumerate(frames)])
        ack = _publish(stub, 0, blob, kind="state_batch", idem="b1")
        assert ack.accepted and ack.sequence == 1
        log = servicer._evl[RUN]
        assert log.last_lsn() == 3 and log.keys_known() == 3
        again = _publish(stub, 0, blob, kind="state_batch", idem="b1")
        assert again.accepted and again.duplicate
        bad = _publish(stub, 0, b"not-a-batch", kind="state_batch", idem="b2")
        assert not bad.accepted and "unpack" in bad.error
        unsupported = _publish(stub, 0, frames[0], kind="evidence", idem="e")
        assert not unsupported.accepted and "evl_unsupported_kind" in unsupported.error
    finally:
        _stop(server, servicer)


def test_two_relays_forward_and_anti_entropy_converge(tmp_path, fake_evl, monkeypatch):
    """(2) Publish on A replicates to B synchronously (RelayDeliver leg,
    EVL sentinel dest, no mailbox row); a direct append on A (no forward)
    reaches B through anti-entropy within a few seconds."""
    monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "1")
    ports = {"a": _free_port(), "b": _free_port()}
    endpoints = {r: f"127.0.0.1:{p}" for r, p in ports.items()}
    relays = {}
    for region in ("a", "b"):
        peers = tuple(ep for r, ep in endpoints.items() if r != region)
        relays[region] = serve(BackboneConfig(
            region=region, self_endpoint=endpoints[region], peers=peers,
            port=ports[region], round_deadline_s=30.0,
            region_endpoints=dict(endpoints), workers=8,
            store_path=str(tmp_path / f"{region}.db"),
        ))
    server_a, sv_a = relays["a"]
    server_b, sv_b = relays["b"]
    for _sv in (sv_a, sv_b):
        _sv._run(RUN).world_size = 1  # identity-era ownership fence roster
    try:
        assert sv_a._evl_thread is not None and sv_a._evl_thread.is_alive()
        stub_a = _stub(endpoints["a"])
        frame = _artifact(layer=1, expert=7, version=3).to_bytes()
        ack = _publish(stub_a, 0, frame)
        assert ack.accepted
        # Async forward (51f5): the ack never waits on a peer; the outbox
        # drain delivers the copy within moments.
        assert _wait(lambda: RUN in sv_b._evl and sv_b._evl[RUN].last_lsn() >= 1, 10.0)
        assert _wait(lambda: sv_b._evl[RUN].root() == sv_a._evl[RUN].root(), 10.0)
        assert _wait(lambda: sv_a._metrics.get("evl_peer_forwarded") == 1, 5.0)
        assert sv_b._metrics.get("evl_publications_relayed") == 1
        # A forwarded copy is never a mailbox row and never re-forwarded.
        assert all(
            len(box.items) == 0 for box in sv_b._runs[RUN].mailboxes.values()
        )
        assert sv_b._metrics.get("evl_peer_forwarded", 0) == 0

        # Anti-entropy: an entry only A holds (no forward) reaches B.
        extra = _artifact(layer=1, expert=8, version=2).to_bytes()
        accepted, entry, reason = sv_a._evl[RUN].append(extra, composer_id=0)
        assert accepted and reason == "appended" and entry.lsn == 2
        assert sv_b._evl[RUN].root() != sv_a._evl[RUN].root()
        assert _wait(lambda: sv_b._evl[RUN].root() == sv_a._evl[RUN].root())
        assert sv_b._metrics.get("evl_anti_entropy_pulled", 0) >= 1
        assert sv_b._evl[RUN].tail()["moe1.expert8"][0] == 2
        # Converged relays exchange roots only (no items).
        assert _wait(
            lambda: sv_a._metrics.get("evl_anti_entropy_root_matches", 0) >= 1
        )
    finally:
        for server, servicer in relays.values():
            _stop(server, servicer)


def test_forward_failure_goes_to_outbox_and_retries(tmp_path, fake_evl, monkeypatch):
    """A peer that is DOWN at publish time never blocks or fails the ack;
    the leg sits in the outbox and lands once the peer is up."""
    monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "30")
    monkeypatch.setenv("MESH_BACKBONE_EVL_FORWARD_TIMEOUT_S", "2")
    ports = {"a": _free_port(), "b": _free_port()}
    endpoints = {r: f"127.0.0.1:{p}" for r, p in ports.items()}

    def boot(region):
        peers = tuple(ep for r, ep in endpoints.items() if r != region)
        server, servicer = serve(BackboneConfig(
            region=region, self_endpoint=endpoints[region], peers=peers,
            port=ports[region], round_deadline_s=30.0,
            region_endpoints=dict(endpoints), workers=8,
            store_path=str(tmp_path / f"{region}.db"),
        ))
        servicer._run(RUN).world_size = 1  # identity-era ownership fence roster
        return server, servicer

    server_a, sv_a = boot("a")
    server_b = sv_b = None
    try:
        frame = _artifact(layer=1, expert=7, version=3).to_bytes()
        started = time.monotonic()
        ack = _publish(_stub(endpoints["a"]), 0, frame)
        assert ack.accepted
        assert time.monotonic() - started < 10.0
        assert _wait(lambda: sv_a._metrics.get("evl_peer_forward_failures", 0) >= 1, 30.0)
        assert sv_a._metrics.get("evl_outbox_queued", 0) >= 1
        assert _wait(lambda: sv_a._evl_outbox_depth() >= 1, 5.0)
        server_b, sv_b = boot("b")
        assert _wait(lambda: RUN in sv_b._evl and sv_b._evl[RUN].last_lsn() == 1, 12.0)
        assert sv_a._metrics.get("evl_outbox_retries", 0) >= 1
        # a records evl_peer_forwarded only AFTER the forward RPC returns (server.py _evl_forward_once), while b's
        # append completes inside that RPC: b can show lsn 1 before a has counted the ack (race seen in the theta
        # v20pre3 gate, 2026-09-27). Wait for the counter instead of reading it once.
        assert _wait(lambda: sv_a._metrics.get("evl_peer_forwarded") == 1, 5.0)
        assert _wait(lambda: sv_a._evl_outbox_depth() == 0, 5.0)
        assert sv_b._evl[RUN].root() == sv_a._evl[RUN].root()
    finally:
        _stop(server_a, sv_a)
        if server_b is not None:
            _stop(server_b, sv_b)


def test_legacy_deliver_lanes_also_append(tmp_path, fake_evl, monkeypatch):
    """(3) The legacy mailbox lanes feed the log too: fan-out `state`,
    fan-out `state_batch` (unpacked, one append per frame) and the
    per-destination `state_keyframe` fallback."""
    from mesh.runtime.federated_relora_state_batch import pack_state_batch

    monkeypatch.setenv("MESH_BACKBONE_STATE_BATCH", "1")
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)

        def deliver(dest, kind, payload, idem):
            head = pb.Header(
                run_id=RUN, composer_id=0, node_id=0, dest_composer=dest,
                kind=kind, idempotency_key=idem, total_bytes=len(payload),
                dtype="opaque",
            )
            return stub.Deliver(
                iter([pb.Frame(header=head, payload=payload)]), timeout=30
            )

        frame = _artifact(layer=1, expert=7, version=3).to_bytes()
        assert deliver(_FANOUT_ALL_SLOT, "state", frame, "k0").accepted
        log = servicer._evl[RUN]
        assert log.last_lsn() == 1 and "moe1.expert7" in log.tail()

        kf = _artifact(layer=1, expert=9, version=1).to_bytes()
        assert deliver(1, "state_keyframe", kf, "k1").accepted
        assert log.last_lsn() == 2 and "moe1.expert9" in log.tail()
        # The per-destination copy IS still mail on the legacy lane.
        assert len(servicer._runs[RUN].mailbox(1).items) == 1

        batch = pack_state_batch([
            ("i1", _artifact(layer=2, expert=1, version=2).to_bytes()),
            ("i2", _artifact(layer=2, expert=2, version=2).to_bytes()),
        ])
        assert deliver(_FANOUT_ALL_SLOT, "state_batch", batch, "k2").accepted
        assert log.last_lsn() == 4 and log.keys_known() == 4

        # Re-delivery of the same artifact (a retry) is a no-op append.
        assert deliver(_FANOUT_ALL_SLOT, "state", frame, "k0-retry").accepted
        assert log.last_lsn() == 4
        assert servicer._metrics.get("evl_ingest_refused_duplicate") == 1

        # The EVL sentinel via the public Deliver surface behaves as a
        # replicated publish (no fan-out) -- a client must not reach it,
        # but if one does it cannot create mailbox rows.
        extra = _artifact(layer=3, expert=1, version=1).to_bytes()
        ack = deliver(_EVL_PUBLISH_SLOT, "state", extra, "k3")
        assert ack.accepted and log.last_lsn() == 5
        assert _EVL_PUBLISH_SLOT not in servicer._runs[RUN].mailboxes
    finally:
        _stop(server, servicer)


def test_fetch_blob_returns_exact_frame(tmp_path, fake_evl):
    """(4) FetchBlob streams the exact frame for a served cid; misses and
    malformed cids are NOT_FOUND, never a path lookup."""
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)
        frame = _artifact(layer=1, expert=7, version=3).to_bytes()
        assert _publish(stub, 0, frame).accepted
        msgs = _sync(stub, root="x", want_all=True)
        item = [m.items[0] for m in msgs if m.items][0]
        assert item.cid == BlobStore.cid_of(frame)
        chunks = list(stub.FetchBlob(
            pb.BlobRequest(run_id=RUN, cid=item.cid), timeout=30
        ))
        assert b"".join(c.payload for c in chunks) == frame
        assert chunks[-1].last_chunk and chunks[-1].total_bytes == len(frame)
        for bad in ("b2:" + "0" * 64, "b2:../../etc/passwd", "", "nope"):
            with pytest.raises(grpc.RpcError) as info:
                list(stub.FetchBlob(pb.BlobRequest(run_id=RUN, cid=bad), timeout=30))
            assert info.value.code() == grpc.StatusCode.NOT_FOUND
        assert servicer._metrics["evl_blob_fetches"] == 1
        assert servicer._metrics["evl_blob_misses"] == 4
    finally:
        _stop(server, servicer)


def test_evl_disabled_refuses_unavailable(tmp_path, monkeypatch):
    """(5) MESH_BACKBONE_EVL off: all three RPCs abort UNAVAILABLE with the
    machine-parseable `evl_disabled` detail; nothing is allocated; the
    legacy lanes are untouched."""
    monkeypatch.delenv("MESH_BACKBONE_EVL", raising=False)
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        assert servicer._evl_thread is None
        stub = _stub(endpoint)
        frame = _artifact(layer=1, expert=7, version=3).to_bytes()
        with pytest.raises(grpc.RpcError) as info:
            _publish(stub, 0, frame)
        assert info.value.code() == grpc.StatusCode.UNAVAILABLE
        assert "evl_disabled" in info.value.details()
        with pytest.raises(grpc.RpcError) as info:
            _sync(stub, root="x")
        assert info.value.code() == grpc.StatusCode.UNAVAILABLE
        assert "evl_disabled" in info.value.details()
        with pytest.raises(grpc.RpcError) as info:
            list(stub.FetchBlob(pb.BlobRequest(run_id=RUN, cid="b2:" + "0" * 64), timeout=30))
        assert info.value.code() == grpc.StatusCode.UNAVAILABLE
        assert "evl_disabled" in info.value.details()
        # Legacy fan-out still works and never touches the log.
        head = pb.Header(
            run_id=RUN, composer_id=0, dest_composer=_FANOUT_ALL_SLOT,
            kind="state", idempotency_key="k0", total_bytes=len(frame),
            dtype="opaque",
        )
        assert stub.Deliver(iter([pb.Frame(header=head, payload=frame)]), timeout=30).accepted
        assert servicer._evl == {}
        assert servicer._metrics.get("evl_rpc_disabled") == 3
    finally:
        _stop(server, servicer)


def test_vpc_only_guard_refuses_public_peers(monkeypatch):
    """(6) MESH_BACKBONE_VPC_ONLY=1: a public --peer (or VPC self) is a
    launch-line error -> SystemExit before any thread starts; 10.x (or the
    configured prefixes) is accepted."""
    monkeypatch.delenv("MESH_BACKBONE_EVL", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_VPC_SELF", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_VPC_PREFIXES", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_VPC_CIDRS", raising=False)
    monkeypatch.setenv("MESH_BACKBONE_VPC_ONLY", "1")
    public = {
        "relay_d": "192.0.2.4:9500", "relay_c": "192.0.2.3:9500",
        "relay_a": "192.0.2.1:9500",
    }
    pin = ",".join(f"{n}={ep}" for n, ep in public.items())
    monkeypatch.setenv("MESH_BACKBONE_CSRDA_RELAYS", pin)

    def config(peers, regions=("relay_c", "relay_a")):
        return BackboneConfig(
            region="relay_d", self_endpoint=public["relay_d"], peers=peers,
            port=0, workers=2, round_deadline_s=5.0,
            region_endpoints={
                "relay_d": public["relay_d"],
                **dict(zip(regions, peers)),
            },
        )

    with pytest.raises(SystemExit) as info:
        BackboneServicer(config(("192.0.2.3:9500",), ("relay_c",)))
    assert "192.0.2.3:9500" in str(info.value)
    with pytest.raises(SystemExit):
        BackboneServicer(config(("10.0.1.3:9500", "192.0.2.1:9500")))

    servicer = BackboneServicer(config(("10.0.1.3:9500", "10.0.1.1:9500")))
    servicer.shutdown()
    # Identity stays the PUBLIC pin; the VPC peers are transport only.
    assert servicer.backbones == sorted(public.values())
    assert servicer._transport_endpoint(public["relay_c"]) == "10.0.1.3:9500"

    # A hostname or a non-private literal never passes (CIDR, not prefix):
    # `10.evil` used to pass a string-prefix guard.
    for bad in ("10.evil:9500", "172.16.0.1:9500"):
        with pytest.raises(SystemExit):
            BackboneServicer(config((bad, "10.0.1.1:9500")))
    monkeypatch.setenv("MESH_BACKBONE_VPC_CIDRS", "192.168.0.0/16,10.0.0.0/8")
    servicer = BackboneServicer(config(("192.168.1.2:9500", "10.0.1.1:9500")))
    servicer.shutdown()
    monkeypatch.delenv("MESH_BACKBONE_VPC_CIDRS")

    # The relay's own VPC identity must itself be private.
    monkeypatch.setenv("MESH_BACKBONE_VPC_SELF", "192.0.2.4:9500")
    with pytest.raises(SystemExit):
        BackboneServicer(config(("10.0.1.3:9500", "10.0.1.1:9500")))
    monkeypatch.delenv("MESH_BACKBONE_VPC_SELF")

    # VPC-only without the public pin is refused: the identity set would
    # silently become the VPC peers and every csrda contribution would be
    # rejected against the trainers' digest.
    monkeypatch.delenv("MESH_BACKBONE_CSRDA_RELAYS")
    with pytest.raises(SystemExit, match="requires the fleet relay pin"):
        BackboneServicer(config(("10.0.1.3:9500", "10.0.1.1:9500")))

    # Gate off: public peers are the legacy launch shape, still accepted.
    monkeypatch.setenv("MESH_BACKBONE_VPC_ONLY", "0")
    servicer = BackboneServicer(config(("192.0.2.3:9500",), ("relay_c",)))
    servicer.shutdown()


def test_trim_mailbox_keeps_keyframes_while_evicting_older_state(monkeypatch):
    """(7) A3 relay half: the byte budget evicts the OLDEST non-keyframe
    first; `state_keyframe` rows go only when nothing else remains."""
    monkeypatch.delenv("MESH_BACKBONE_EVL", raising=False)
    servicer = BackboneServicer(BackboneConfig(
        region="solo", self_endpoint="127.0.0.1:0", peers=(), port=0,
        workers=2, round_deadline_s=5.0, mailbox_byte_budget=300,
        mailbox_max_items=100,
    ))
    try:
        box = Mailbox(composer_id=1)

        def add(seq, kind):
            payload = bytes(100)
            box.items[seq] = MailboxItem(
                sequence=seq, header=pb.Header(run_id=RUN, kind=kind),
                payload=payload, stored_at=time.monotonic(),
            )
            box.nbytes += len(payload)
            box.next_sequence = seq + 1

        add(1, "state_keyframe")
        add(2, "state")
        add(3, "state_keyframe")
        add(4, "evidence")
        add(5, "state")
        servicer._trim_mailbox(box, run_id=RUN)
        assert list(box.items) == [1, 3, 5]
        assert box.nbytes == 300
        assert servicer._metrics["mailbox_evicted"] == 2
        assert servicer._metrics["mailbox_bytes_evicted"] == 200

        add(6, "state_keyframe")
        add(7, "state_keyframe")
        servicer._trim_mailbox(box, run_id=RUN)
        # 5 (the last non-keyframe) first, then the OLDEST keyframe.
        assert list(box.items) == [3, 6, 7]
        assert box.nbytes == 300
        assert servicer._metrics["mailbox_evicted"] == 4

        # Item cap: same law.
        servicer.config.mailbox_max_items = 2
        add(8, "state")
        servicer._trim_mailbox(box, run_id=RUN)
        assert list(box.items) == [6, 7]
    finally:
        servicer.shutdown()


def test_real_expert_log_roundtrip(tmp_path, monkeypatch):
    """Integration against the real expert_log module when it is present:
    two keyframes published -> want_all serves both with the owners'
    checksums -> the served tail as `have` root-matches -> FetchBlob
    returns the served bytes."""
    pytest.importorskip("mesh.runtime.backbone.expert_log")
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)
        artifacts = [
            _artifact(layer=1, expert=7, version=3),
            _artifact(layer=2, expert=3, version=1),
        ]
        for artifact in artifacts:
            ack = _publish(stub, 0, artifact.to_bytes(), kind="state_keyframe")
            assert ack.accepted, ack.error
        log = servicer._evl[RUN]
        assert log.last_lsn() == 2
        # The bank is advanced by the log's applier thread; the RPC
        # settles on it (MESH_BACKBONE_EVL_SYNC_SETTLE_S) before answering.
        msgs = _sync(stub, root="x", want_all=True)
        assert log.wait_applied(2, 10.0)
        assert log.keys_known() == 2
        assert msgs[0].header and msgs[0].relay_root == log.root()
        assert msgs[0].relay_lsn == 2 and msgs[0].keys_known == 2
        # Exact retry: duplicate disposition, standing lsn.
        again = _publish(stub, 0, artifacts[0].to_bytes(), kind="state_keyframe")
        assert again.accepted and again.duplicate and again.sequence == 1
        items = {m.items[0].wire_key: m.items[0] for m in msgs if m.items}
        assert set(items) == {"moe1.expert7", "moe2.expert3"}
        expected = {
            "moe1.expert7": artifacts[0].manifest.new_checksum,
            "moe2.expert3": artifacts[1].manifest.new_checksum,
        }
        for wire_key, item in items.items():
            assert item.inline and item.new_checksum == expected[wire_key]
            fields = keyframe_head_fields_from_frame(bytes(item.payload))
            assert fields is not None and fields["wire_key"] == wire_key
            if item.cid:
                chunks = list(stub.FetchBlob(
                    pb.BlobRequest(run_id=RUN, cid=item.cid), timeout=30
                ))
                assert b"".join(c.payload for c in chunks) == item.payload
        have = [
            pb.StateHave(wire_key=k, version=i.new_version, checksum=i.new_checksum)
            for k, i in items.items()
        ]
        again = _sync(stub, root=msgs[0].relay_root, have=have)
        assert again[0].root_match and again[0].done
        assert servicer._metrics.get("evl_ingest_appended") == 2
        assert servicer._metrics.get("evl_sync_unsettled", 0) == 0
    finally:
        _stop(server, servicer)
    assert RUN not in servicer._evl


def test_real_expert_log_two_relays_converge(tmp_path, monkeypatch):
    """Integration: publish on A replicates to B (forward) and an
    A-only append reaches B by anti-entropy, with the REAL log's applied
    roots converging."""
    pytest.importorskip("mesh.runtime.backbone.expert_log")
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "1")
    ports = {"a": _free_port(), "b": _free_port()}
    endpoints = {r: f"127.0.0.1:{p}" for r, p in ports.items()}
    relays = {}
    for region in ("a", "b"):
        peers = tuple(ep for r, ep in endpoints.items() if r != region)
        relays[region] = serve(BackboneConfig(
            region=region, self_endpoint=endpoints[region], peers=peers,
            port=ports[region], round_deadline_s=30.0,
            region_endpoints=dict(endpoints), workers=8,
            store_path=str(tmp_path / f"{region}.db"),
        ))
    _server_a, sv_a = relays["a"]
    _server_b, sv_b = relays["b"]
    for _sv in (sv_a, sv_b):
        _sv._run(RUN).world_size = 1  # identity-era ownership fence roster
    try:
        stub_a = _stub(endpoints["a"])
        ack = _publish(
            stub_a, 0, _artifact(layer=1, expert=7, version=3).to_bytes(),
            kind="state_keyframe",
        )
        assert ack.accepted, ack.error
        assert _wait(lambda: RUN in sv_b._evl and sv_b._evl[RUN].last_lsn() == 1, 10.0)
        accepted, _entry, reason = sv_a._evl[RUN].append(
            _artifact(layer=1, expert=8, version=2).to_bytes(), composer_id=0
        )
        assert accepted, reason
        assert _wait(
            lambda: sv_b._evl[RUN].keys_known() == 2
            and sv_b._evl[RUN].root() == sv_a._evl[RUN].root(),
            12.0,
        )
        assert sv_b._metrics.get("evl_anti_entropy_pulled", 0) >= 1
        assert sv_b._evl[RUN].tail() == sv_a._evl[RUN].tail()
    finally:
        for server, servicer in relays.values():
            _stop(server, servicer)


def test_sync_serves_signed_nginx_urls_when_blob_base_is_set(tmp_path, fake_evl, monkeypatch):
    """Stage C data plane: with MESH_EVL_BLOB_BASE_URL every item is
    inline=false with a signed secure_link url (cid + nbytes kept, payload
    empty); FetchBlob stays the fallback. Without a secret the relay falls
    back to inline rather than hand out a url nginx would refuse."""
    import re as _re

    from mesh.runtime.backbone.server import _evl_secure_link_md5

    monkeypatch.setenv("MESH_EVL_BLOB_BASE_URL", "http://127.0.0.1:9602/")
    monkeypatch.setenv("MESH_EVL_BLOB_SECRET", "topsecret")
    monkeypatch.setenv("MESH_EVL_BLOB_URL_TTL_S", "600")
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)
        frame = _artifact(layer=1, expert=7, version=1).to_bytes()
        assert _publish(stub, 0, frame).accepted
        msgs = _sync(stub, root="x", want_all=True)
        items = [m.items[0] for m in msgs if m.items]
        assert len(items) == 1
        item = items[0]
        assert not item.inline and item.payload == b""
        assert item.cid == BlobStore.cid_of(frame) and item.nbytes == len(frame)
        m = _re.fullmatch(
            r"http://127\.0\.0\.1:9602/evl/blobs/([0-9a-f]{64})\?md5=([A-Za-z0-9_-]{22})&expires=(\d+)",
            item.url,
        )
        assert m and m.group(1) == item.cid.split(":", 1)[1]
        expires = int(m.group(3))
        assert time.time() + 500 < expires <= time.time() + 600
        assert m.group(2) == _evl_secure_link_md5(
            expires, "/evl/blobs/" + m.group(1), "topsecret"
        )
        # The cid is still fetchable over gRPC.
        chunks = list(stub.FetchBlob(pb.BlobRequest(run_id=RUN, cid=item.cid), timeout=30))
        assert b"".join(c.payload for c in chunks) == frame
        # No secret: inline fallback, counted.
        monkeypatch.delenv("MESH_EVL_BLOB_SECRET")
        msgs = _sync(stub, root="x", want_all=True)
        item = [m.items[0] for m in msgs if m.items][0]
        assert item.inline and item.payload == frame and item.url == ""
        assert servicer._metrics.get("evl_blob_url_unsigned_fallback", 0) == 1
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_genesis_gap_asks_the_owner_for_a_keyframe_and_heals(tmp_path, monkeypatch):
    """51f5 genesis gap: relay banks start empty, so an owner's first patch
    parks. The relay must (a) still ack the publication, (b) mail the key's
    owner a `repair_request` (the trainer's A4 handler mints a keyframe),
    once per cooldown, and (c) heal the moment that keyframe lands."""
    import json

    from mesh.runtime.backbone.expert_log import EVL_JOURNAL_CID
    from mesh.runtime.federated_relora_state import federated_expert_state_checksum

    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_BACKBONE_EVL_GAP_REPAIR_COOLDOWN_S", "120")
    endpoint, server, servicer = _relay(tmp_path, "solo")
    try:
        stub = _stub(endpoint)
        base = torch.randint(-1, 2, (NUMEL,), dtype=torch.int8, generator=torch.Generator().manual_seed(3))
        alphas = torch.tensor([0.5, 0.25], dtype=torch.float32)
        carry = torch.zeros(6, dtype=torch.bfloat16)
        base_checksum = federated_expert_state_checksum(base, alphas, carry, scale_version=2)
        # v0 -> v1 patch whose base the relay never saw (wire-free genesis).
        patch = _artifact(layer=1, expert=7, version=1, kind="patch")
        manifest = patch.manifest
        patch = ExpertStateArtifact.create(
            run_id=manifest.run_id, membership_epoch=0, key=manifest.key,
            kind="patch", codec=manifest.codec, base_version=0, new_version=1,
            update_id="p-v1", source_step=96, activation_step=96,
            base_checksum=base_checksum, new_checksum=manifest.new_checksum,
            payload=patch.payload,
        )
        ack = _publish(stub, 0, patch.to_bytes())
        assert ack.accepted  # appended (parked), never a NACK the owner retries
        log = servicer._evl[RUN]
        assert _wait(lambda: log.gapped_keys() == ["moe1.expert7"])
        assert _wait(lambda: servicer._metrics.get("evl_gap_repair_requests", 0) >= 1)
        state = servicer._runs[RUN]
        owner = 0  # world_size 1 -> composer 0 owns every key
        with state.lock:
            items = list(state.mailbox(owner).items.values())
        reqs = [i for i in items if i.header.kind == "repair_request"]
        assert len(reqs) == 1
        assert json.loads(reqs[0].payload.decode()) == {"requester": 0, "wire_key": "moe1.expert7"}
        assert reqs[0].header.composer_id == EVL_JOURNAL_CID
        assert reqs[0].header.idempotency_key.startswith("evl-gap:moe1.expert7:")
        # A second park inside the cooldown does not ask again.
        again = ExpertStateArtifact.create(
            run_id=manifest.run_id, membership_epoch=0, key=manifest.key,
            kind="patch", codec=manifest.codec, base_version=0, new_version=1,
            update_id="p-v1-retry", source_step=96, activation_step=96,
            base_checksum=base_checksum, new_checksum=manifest.new_checksum,
            payload=patch.payload,
        )
        assert _publish(stub, 0, again.to_bytes()).accepted
        assert _wait(lambda: servicer._metrics.get("evl_gap_repair_suppressed", 0) >= 1)
        with state.lock:
            assert sum(1 for i in state.mailbox(owner).items.values() if i.header.kind == "repair_request") == 1
        # The owner's repair keyframe (bumped version) seeds the bank; the
        # parked rows are superseded and the gap is gone.
        keyframe = _artifact(layer=1, expert=7, version=2, kind="keyframe")
        assert _publish(stub, 0, keyframe.to_bytes(), kind="state_keyframe").accepted
        assert _wait(lambda: log.gapped_keys() == [] and log.tail().get("moe1.expert7", (0, ""))[0] == 2)
        assert servicer._metrics.get("evl_gap_repair_requests", 0) == 1
    finally:
        _stop(server, servicer)


# ------------------------------------------ per-peer forward outboxes --
# b134 relay_a: one shared outbox + worker pool for every peer; a jammed peer
# delayed every other peer's legs, re-appended legs overtook newer ones,
# overflow popleft-dropped legs and a finished leg did not wake the drain.

# Loopback ports nobody listens on: a peer lookup the relay makes on its
# own (the assignment authority) is refused at once instead of timing out.
SLOW_PEER = f"127.0.0.1:{_free_port()}"
FAST_PEER = f"127.0.0.1:{_free_port()}"


def _frame_key_version(payload):
    fields = keyframe_head_fields_from_frame(bytes(payload))
    return str(fields["wire_key"]), int(fields["base_version"])


def _forwarding_relay(tmp_path, monkeypatch, peers, **env):
    monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "600")
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    return _relay(tmp_path, "relay_a", peers=peers)


def _patch_chain(expert, versions):
    """Keyframe at the first version, then patches (one key)."""
    return [
        _artifact(layer=1, expert=expert, version=v,
                  kind="keyframe" if n == 0 else "patch", seed=expert).to_bytes()
        for n, v in enumerate(versions)
    ]


def test_evl_forward_slow_peer_does_not_delay_fast_peer(tmp_path, fake_evl, monkeypatch):
    endpoint, server, servicer = _forwarding_relay(
        tmp_path, monkeypatch, (SLOW_PEER, FAST_PEER),
        MESH_BACKBONE_EVL_FORWARD_WORKERS=2,
    )
    delivered = {SLOW_PEER: [], FAST_PEER: []}

    def forward_once(hdr, payload, peer):
        if peer == SLOW_PEER:
            time.sleep(0.5)
        delivered[peer].append(_frame_key_version(payload))
        return True

    monkeypatch.setattr(servicer, "_evl_forward_once", forward_once)
    try:
        stub = _stub(endpoint)
        for expert in range(12):
            assert _publish(stub, 0, _artifact(layer=1, expert=expert, version=1).to_bytes()).accepted
        assert _wait(lambda: len(delivered[FAST_PEER]) == 12, 1.5), delivered[FAST_PEER]
        assert len(delivered[SLOW_PEER]) < 12
    finally:
        _stop(server, servicer)


def test_evl_forward_per_key_order_under_concurrency(tmp_path, fake_evl, monkeypatch):
    """Arrival order per (peer, key) is strictly increasing even with 8
    senders, random latencies and a transport failure mid-chain."""
    import random

    endpoint, server, servicer = _forwarding_relay(
        tmp_path, monkeypatch, (SLOW_PEER, FAST_PEER),
        MESH_BACKBONE_EVL_FORWARD_WORKERS=8,
        MESH_BACKBONE_EVL_FORWARD_BACKOFF_S="0.01",
    )
    lock = threading.Lock()
    arrived: dict = {}
    inflight: dict = {}
    overlaps = []
    failed_once = set()

    def forward_once(hdr, payload, peer):
        key, version = _frame_key_version(payload)
        with lock:
            inflight[(peer, key)] = inflight.get((peer, key), 0) + 1
            if inflight[(peer, key)] > 1:
                overlaps.append((peer, key, version))
        try:
            time.sleep(random.uniform(0.0, 0.02))
            if version == 5 and (peer, key) not in failed_once:
                failed_once.add((peer, key))
                return False  # transport failure: retried
            with lock:
                arrived.setdefault((peer, key), []).append(version)
            return True
        finally:
            with lock:
                inflight[(peer, key)] -= 1

    monkeypatch.setattr(servicer, "_evl_forward_once", forward_once)
    try:
        stub = _stub(endpoint)
        chains = {expert: _patch_chain(expert, range(1, 13)) for expert in (1, 2, 3)}
        for step in range(12):
            for expert, chain in chains.items():
                assert _publish(stub, 0, chain[step]).accepted
        expected = list(range(1, 13))
        assert _wait(
            lambda: all(len(v) == 12 for v in arrived.values()) and len(arrived) == 6,
            15.0,
        ), arrived
        for (peer, key), versions in arrived.items():
            assert versions == expected, (peer, key, versions)
        assert not overlaps
    finally:
        _stop(server, servicer)


def test_evl_forward_overflow_goes_to_needs_resync_not_dropped(tmp_path, fake_evl, monkeypatch):
    """At the cap nothing is popleft-dropped: the overflowed keys go to the
    peer's needs-resync set and a catch-up leg carries the relay's current
    frame for each of them once the queue drains."""
    from mesh.runtime.federated_relora_state_batch import unpack_state_batch

    endpoint, server, servicer = _forwarding_relay(
        tmp_path, monkeypatch, (FAST_PEER,),
        MESH_BACKBONE_EVL_FORWARD_WORKERS=1,
        MESH_BACKBONE_EVL_OUTBOX_MAX=2,
    )
    gate = threading.Event()
    received = []

    def forward_once(hdr, payload, peer):
        gate.wait(10.0)
        if hdr.kind == "state_batch":
            for _idem, frame in unpack_state_batch(bytes(payload)):
                received.append(("resync",) + _frame_key_version(frame))
        else:
            received.append(("leg",) + _frame_key_version(payload))
        return True

    monkeypatch.setattr(servicer, "_evl_forward_once", forward_once)
    try:
        stub = _stub(endpoint)
        # One leg in flight (gated), two queued, then six overflow.
        for expert in range(9):
            assert _publish(stub, 0, _artifact(layer=1, expert=expert, version=1).to_bytes()).accepted
        assert _wait(lambda: servicer._metrics.get("evl_outbox_overflow", 0) >= 6, 5.0)
        # A newer version of an overflowed key is absorbed into the resync.
        assert _publish(stub, 0, _artifact(layer=1, expert=8, version=2).to_bytes()).accepted
        gate.set()
        assert _wait(lambda: {k for _, k, _v in received} == {f"moe1.expert{e}" for e in range(9)}, 10.0), received
        assert servicer._metrics.get("evl_outbox_dropped", 0) == 0
        assert servicer._metrics.get("evl_outbox_resync_legs", 0) >= 1
        assert servicer._metrics.get("evl_outbox_resync_absorbed", 0) >= 1
        latest = {}
        for _, key, version in received:
            assert version >= latest.get(key, 0)
            latest[key] = version
        assert latest["moe1.expert8"] == 2
        assert _wait(lambda: servicer._evl_outbox_depth() == 0, 5.0)
    finally:
        gate.set()
        _stop(server, servicer)


def test_evl_forward_completed_leg_wakes_next_immediately(tmp_path, fake_evl, monkeypatch):
    """While the anti-entropy thread sits in a long peer pull (minutes in
    production), a finished leg still pulls the next one at once."""
    pulling = threading.Event()
    pull_done = threading.Event()
    gate = threading.Event()

    def long_pull(self):
        pulling.set()
        pull_done.wait(10.0)

    monkeypatch.setattr(BackboneServicer, "_evl_anti_entropy_round", long_pull)
    endpoint, server, servicer = _forwarding_relay(
        tmp_path, monkeypatch, (FAST_PEER,), MESH_BACKBONE_EVL_FORWARD_WORKERS=1,
        MESH_BACKBONE_EVL_ANTI_ENTROPY_S="0.2",
    )
    delivered = []

    def forward_once(hdr, payload, peer):
        gate.wait(10.0)
        time.sleep(0.05)
        delivered.append(time.monotonic())
        return True

    monkeypatch.setattr(servicer, "_evl_forward_once", forward_once)
    try:
        assert pulling.wait(5.0)
        stub = _stub(endpoint)
        for expert in range(10):
            assert _publish(stub, 0, _artifact(layer=1, expert=expert, version=1).to_bytes()).accepted
        time.sleep(0.2)  # every publish wake-up has been consumed
        released = time.monotonic()
        gate.set()
        assert _wait(lambda: len(delivered) == 10, 10.0)
        # 10 x 50 ms of sending; no idle second between completions.
        assert delivered[-1] - released < 1.0, delivered[-1] - released
    finally:
        gate.set()
        pull_done.set()
        _stop(server, servicer)


def test_evl_forward_transient_ingest_busy_is_retried_in_order(tmp_path, fake_evl, monkeypatch):
    """S1: a peer whose applier lags refuses ``evl_refused:ingest_busy``;
    the leg is retried with backoff and nothing newer of its key overtakes it."""
    endpoint, server, servicer = _forwarding_relay(
        tmp_path, monkeypatch, (FAST_PEER,),
        MESH_BACKBONE_EVL_FORWARD_BACKOFF_S="0.05",
    )
    arrived = []
    refusals = []

    def relay_to(hdr, payload, peer, timeout=None, **_kwargs):
        key, version = _frame_key_version(payload)
        if version == 2 and len(refusals) < 2:
            refusals.append(version)
            return pb.DeliverAck(accepted=False, error="evl_refused:ingest_busy")
        arrived.append(version)
        return pb.DeliverAck(accepted=True)

    monkeypatch.setattr(servicer, "_relay_to", relay_to)
    try:
        stub = _stub(endpoint)
        for frame in _patch_chain(7, range(1, 7)):
            assert _publish(stub, 0, frame).accepted
        assert _wait(lambda: len(arrived) == 6, 15.0), arrived
        assert arrived == [1, 2, 3, 4, 5, 6]
        assert servicer._metrics.get("evl_peer_forward_transient_refusals", 0) == 2
        assert servicer._metrics.get("evl_outbox_retries", 0) >= 2
    finally:
        _stop(server, servicer)


def test_evl_forward_uses_its_own_channel(tmp_path, fake_evl, monkeypatch):
    """EVL RelayDeliver legs ride a channel distinct from the peer channel
    trunk forward_submit uses (``_peer_stub(ep, grpc_only=True)``)."""
    port_b = _free_port()
    peer_b = f"127.0.0.1:{port_b}"
    monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "600")
    endpoint_b, server_b, sv_b = _relay(tmp_path, "b", port=port_b)
    endpoint_a, server_a, sv_a = _relay(tmp_path, "a", peers=(peer_b,))
    try:
        sv_a._peer_stub(peer_b, grpc_only=True)  # the trunk forward_submit channel
        assert _publish(_stub(endpoint_a), 0, _artifact(version=3).to_bytes()).accepted
        assert _wait(lambda: sv_a._metrics.get("evl_peer_forwarded") == 1, 10.0)
        evl_channel = sv_a._peer_lane_channels[(peer_b, "evl")]
        assert evl_channel is not sv_a._peer_channels[peer_b]
    finally:
        _stop(server_a, sv_a)
        _stop(server_b, sv_b)


def test_evl_outbox_keyframe_coalesces_superseded_queued_legs():
    """A queued keyframe drops the queued (never the in-flight) lower
    versions of its key; other keys and higher versions stay."""
    from mesh.runtime.backbone.evl_forward import EvlLeg, EvlPeerOutbox

    gate = threading.Event()
    sent = []
    metrics = {}

    def record(name, value=1.0):
        metrics[name] = metrics.get(name, 0.0) + value

    def send(leg):
        gate.wait(10.0)
        sent.append((sorted(leg.keys)[0][1], leg.version))
        return True

    box = EvlPeerOutbox("peer", send=send, resync=lambda *a: None, record=record, workers=1)
    try:
        key = frozenset({(RUN, "k")})

        def leg(version, keyframe=False, keys=key):
            return EvlLeg(RUN, None, b"x", keys=keys, version=version, keyframe=keyframe)

        assert box.push(leg(1, keyframe=True))
        assert _wait(lambda: box.snapshot()["inflight"] == 1, 5.0)
        for version in (2, 3, 4):
            assert box.push(leg(version))
        assert box.push(leg(1, keys=frozenset({(RUN, "other")})))
        assert box.push(leg(5, keyframe=True))
        assert metrics["evl_outbox_coalesced"] == 3
        gate.set()
        assert _wait(lambda: box.depth() == 0, 5.0)
        assert sent == [("k", 1), ("other", 1), ("k", 5)]
    finally:
        gate.set()
        box.stop()


@pytest.mark.parametrize("mode", ["truncated_plan", "apply_lag"])
def test_evl_forward_resync_never_forgets_uncovered_keys(tmp_path, fake_evl, monkeypatch, mode):
    """Review r2 P1: the catch-up removed its batch from needs-resync before
    building it and ignored a truncated plan / a timed-out apply wait, so
    keys it did not cover were forgotten. They stay pending until their
    absolute ships."""
    from mesh.runtime.federated_relora_state_batch import unpack_state_batch

    endpoint, server, servicer = _forwarding_relay(
        tmp_path, monkeypatch, (FAST_PEER,),
        MESH_BACKBONE_EVL_FORWARD_WORKERS=1,
        MESH_BACKBONE_EVL_OUTBOX_MAX=1,
    )
    gate = threading.Event()
    received = set()

    def forward_once(hdr, payload, peer):
        gate.wait(10.0)
        if hdr.kind == "state_batch":
            for _idem, frame in unpack_state_batch(bytes(payload)):
                received.add(_frame_key_version(frame)[0])
        else:
            received.add(_frame_key_version(payload)[0])
        return True

    monkeypatch.setattr(servicer, "_evl_forward_once", forward_once)
    try:
        stub = _stub(endpoint)
        assert _publish(stub, 0, _artifact(layer=1, expert=0, version=1).to_bytes()).accepted
        log = servicer._evl[RUN]
        plan = log.plan
        lagging = {"left": 1, "plan": 1}

        def one_item_plan(have, **kwargs):
            items, truncated = plan(have, **kwargs)
            wanted = {str(k) for k, _v, _c in have}
            items = [i for i in items if i.wire_key in wanted]
            if mode == "truncated_plan":
                return items[:1], truncated or len(items) > 1
            if lagging["plan"]:
                lagging["plan"] -= 1
                return [], False  # the bank has not applied them yet
            return items, truncated

        def wait_applied(lsn, timeout_s):
            if mode == "apply_lag" and lagging["left"]:
                lagging["left"] -= 1
                return False  # the apply wait timed out
            return True

        monkeypatch.setattr(log, "plan", one_item_plan)
        monkeypatch.setattr(log, "wait_applied", wait_applied)
        # One in flight (gated), one queued, four overflow into needs-resync.
        for expert in range(1, 6):
            assert _publish(stub, 0, _artifact(layer=1, expert=expert, version=1).to_bytes()).accepted
        assert _wait(lambda: servicer._metrics.get("evl_outbox_overflow", 0) >= 4, 5.0)
        gate.set()
        assert _wait(lambda: received == {f"moe1.expert{e}" for e in range(6)}, 15.0), received
        assert servicer._metrics.get("evl_outbox_resync_pending", 0) >= 1
        assert _wait(lambda: servicer._evl_outbox_depth() == 0, 5.0)
        assert servicer._evl_outbox_gauges()["evl_outbox_needs_resync"] == 0
    finally:
        gate.set()
        _stop(server, servicer)


def test_evl_forward_partially_committed_catchup_is_retried(tmp_path, fake_evl, monkeypatch):
    """Review r3 P1, end to end over real gRPC: the peer commits the first
    frame of a catch-up batch and times out on the next. The leg must not
    settle; its retry lands the missing key (anti-entropy is off here)."""
    monkeypatch.setenv("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "600")
    monkeypatch.setenv("MESH_BACKBONE_EVL_FORWARD_WORKERS", "1")
    monkeypatch.setenv("MESH_BACKBONE_EVL_OUTBOX_MAX", "1")
    monkeypatch.setenv("MESH_BACKBONE_EVL_FORWARD_BACKOFF_S", "0.02")
    port_b = _free_port()
    peer_b = f"127.0.0.1:{port_b}"
    endpoint_b, server_b, sv_b = _relay(tmp_path, "b", port=port_b)
    endpoint_a, server_a, sv_a = _relay(tmp_path, "a", peers=(peer_b,))
    gate = threading.Event()
    forward = sv_a._evl_forward_once

    def gated(hdr, payload, peer):
        gate.wait(10.0)
        return forward(hdr, payload, peer)

    monkeypatch.setattr(sv_a, "_evl_forward_once", gated)
    try:
        stub_a = _stub(endpoint_a)
        gate.set()
        assert _publish(stub_a, 0, _artifact(layer=1, expert=0, version=1).to_bytes()).accepted
        assert _wait(lambda: RUN in sv_b._evl and sv_b._evl[RUN].last_lsn() >= 1, 10.0)
        log_b = sv_b._evl[RUN]
        append = log_b.append
        failed = []

        def flaky_append(frame, *, composer_id, now=None):
            key, _version = _frame_key_version(frame)
            if key == "moe1.expert4" and not failed:
                failed.append(key)
                return False, None, "commit_timeout"
            return append(frame, composer_id=composer_id)

        monkeypatch.setattr(log_b, "append", flaky_append)
        gate.clear()
        # One gated in flight, one queued, three overflow into one catch-up
        # batch (experts 3, 4, 5): expert3 commits, expert4 times out.
        for expert in range(1, 6):
            assert _publish(stub_a, 0, _artifact(layer=1, expert=expert, version=1).to_bytes()).accepted
        assert _wait(lambda: sv_a._metrics.get("evl_outbox_overflow", 0) >= 3, 5.0)
        gate.set()
        assert _wait(lambda: set(log_b.tail()) == {f"moe1.expert{e}" for e in range(6)}, 15.0), sorted(log_b.tail())
        assert failed == ["moe1.expert4"]
        assert sv_b._metrics.get("evl_publish_partial_refused", 0) >= 1
        assert sv_a._metrics.get("evl_outbox_resync_legs", 0) >= 1
    finally:
        gate.set()
        _stop(server_a, sv_a)
        _stop(server_b, sv_b)


def test_evl_forward_settles_permanent_grpc_status_and_retries_transport():
    """Review r8 P1: every peer RPC exception was retryable, so a peer that
    permanently rejects a leg (FAILED_PRECONDITION: stale generation) was
    retried forever and backed off the whole peer."""
    import grpc
    from mesh.runtime.backbone.server import BackboneServicer

    class _Rpc(grpc.RpcError):
        def __init__(self, code):
            self._code = code

        def code(self):
            return self._code

    probe = object.__new__(BackboneServicer)
    probe._record = lambda name, value=1.0: None
    probe._evl_warn = lambda *a, **k: None
    probe._evl_forward_timeout_s = lambda: 1.0
    for code, settled in (
        (grpc.StatusCode.FAILED_PRECONDITION, True),
        (grpc.StatusCode.INVALID_ARGUMENT, True),
        (grpc.StatusCode.UNAVAILABLE, False),
        (grpc.StatusCode.DEADLINE_EXCEEDED, False),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, False),
    ):
        def _raise(*a, _code=code, **k):
            raise _Rpc(_code)
        probe._relay_to = _raise
        assert probe._evl_forward_once(object(), b"x", "peer:1") is settled, code
    probe._relay_to = lambda *a, **k: (_ for _ in ()).throw(OSError("conn reset"))
    assert probe._evl_forward_once(object(), b"x", "peer:1") is False
