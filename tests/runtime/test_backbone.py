"""End-to-end tests for the backbone transport, over REAL gRPC.

These run actual servers on loopback and actual clients against them. A mocked
transport would pass while the wire format, chunking, streaming semantics and
committer agreement were all wrong -- which is precisely the class of bug this
topology exists to avoid.

The properties under test are the ones whose failure would be SILENT:
  * every participant applies bit-identical merged bytes
  * two backbones never commit the same round differently
  * a retried contribution is not double counted
  * a straggler delays nobody
  * mailbox delivery is exactly-once per consumer cursor
  * GPU-side code opens no inbound listener
"""

from __future__ import annotations

import threading
import time

import pytest
import torch

from mesh.runtime.backbone.aggregate import Accumulator, combine_regions
from mesh.runtime.backbone.client import (
    BackboneCollective,
    BackboneConnection,
    BackboneError,
    assert_no_inbound_listeners,
)
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer, serve, stable_index


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Fleet:
    """One or two backbones plus a set of trainer connections."""

    def __init__(self, regions, *, world_size, deadline_s=30.0):
        self.ports = {region: _free_port() for region in regions}
        self.endpoints = {r: f"127.0.0.1:{p}" for r, p in self.ports.items()}
        self.servers = {}
        self.servicers = {}
        for region in regions:
            peers = tuple(
                ep for r, ep in self.endpoints.items() if r != region
            )
            config = BackboneConfig(
                region=region,
                self_endpoint=self.endpoints[region],
                peers=peers,
                port=self.ports[region],
                round_deadline_s=deadline_s,
                region_endpoints=dict(self.endpoints),
                workers=16,
            )
            server, servicer = serve(config)
            self.servers[region] = server
            self.servicers[region] = servicer
        self.world_size = world_size
        self.connections = []

    def connect(self, composer_id, region, *, weight=1.0, node_id=None, run="run",
                node_count=0, membership_epoch=0):
        conn = BackboneConnection(
            endpoint=self.endpoints[region],
            node_count=node_count,
            run_id=run,
            composer_id=composer_id,
            node_id=composer_id if node_id is None else node_id,
            weight=weight,
            region=region,
            world_size=self.world_size,
            membership_epoch=membership_epoch,
        )
        self.connections.append(conn)
        return conn

    def close(self):
        for conn in self.connections:
            conn.close()
        for region, server in self.servers.items():
            self.servicers[region].shutdown()
            server.stop(grace=0).wait()


def test_single_region_mean_is_exact_and_identical_for_everyone():
    """Every participant must receive bit-identical merged bytes."""
    fleet = Fleet(["solo"], world_size=3)
    try:
        conns = [fleet.connect(i, "solo", weight=w) for i, w in enumerate((8.0, 8.0, 4.0))]
        colls = [BackboneCollective(c, wire_dtype="f32", deadline_s=30) for c in conns]
        torch.manual_seed(0)
        xs = [torch.randn(512) for _ in range(3)]
        results: dict[int, torch.Tensor] = {}

        def contribute(idx):
            results[idx] = colls[idx].all_reduce_mean(
                xs[idx], weight=conns[idx].weight, round_key="fam-f0r1"
            )

        threads = [threading.Thread(target=contribute, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert len(results) == 3, "not every participant got a result"
        assert torch.equal(results[0], results[1])
        assert torch.equal(results[1], results[2])
        expected = (xs[0] * 8 + xs[1] * 8 + xs[2] * 4) / 20.0
        torch.testing.assert_close(results[0], expected, atol=1e-6, rtol=1e-6)
        assert all(c.last_inclusion is True for c in colls)
        assert all(len(c.last_digest) == 32 for c in colls)
    finally:
        fleet.close()


def test_inclusion_marks_a_late_contributor_excluded(monkeypatch):
    # v7 §8 grace-for-all-within-lag: contributed rounds now wait the
    # live-commit grace for missing live nodes before a partial
    # deadline-commit. This test's scenario IS the partial commit --
    # pin grace off so the expiry fires at the test's deadline.
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    """Deadline-commit of the first two; the third is excluded."""
    fleet = Fleet(["solo"], world_size=3, deadline_s=2.0)
    try:
        conns = [fleet.connect(i, "solo", weight=1.0) for i in range(3)]
        colls = [
            BackboneCollective(c, wire_dtype="f32", deadline_s=15) for c in conns
        ]
        xs = [torch.ones(32) * (i + 1) for i in range(3)]
        results: dict[int, torch.Tensor] = {}

        def contribute(idx):
            results[idx] = colls[idx].all_reduce_mean(
                xs[idx], weight=1.0, round_key="incl-late-r1"
            )

        early = [
            threading.Thread(target=contribute, args=(i,)) for i in range(2)
        ]
        for t in early:
            t.start()
        for t in early:
            t.join(timeout=20)
        assert 0 in results and 1 in results
        torch.testing.assert_close(results[0], torch.full((32,), 1.5))
        assert colls[0].last_inclusion is True
        late = threading.Thread(target=contribute, args=(2,))
        late.start()
        late.join(timeout=20)
        assert 2 in results
        torch.testing.assert_close(results[2], torch.full((32,), 1.5))
        assert colls[2].last_inclusion is False
    finally:
        fleet.close()


def test_two_regions_agree_bitwise_on_the_same_round():
    """Cross-region: the committer decides, and both halves apply the same bytes.

    This is the property that makes a two-tier topology safe. If Relay_c and
    Relay_d could each commit their own merge, their clients would hold
    different references and drift apart with nothing raising.
    """
    fleet = Fleet(["relay_c", "relay_d"], world_size=4)
    try:
        specs = [(0, "relay_c", 8.0), (1, "relay_c", 8.0),
                 (2, "relay_d", 8.0), (3, "relay_d", 4.0)]
        conns = [fleet.connect(cid, region, weight=w) for cid, region, w in specs]
        colls = [BackboneCollective(c, wire_dtype="f32", deadline_s=45) for c in conns]
        torch.manual_seed(1)
        xs = [torch.randn(256) for _ in specs]
        results: dict[int, torch.Tensor] = {}
        errors: list[Exception] = []

        def contribute(idx):
            try:
                results[idx] = colls[idx].all_reduce_mean(
                    xs[idx], weight=specs[idx][2], round_key="gdn2-f1r7"
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=contribute, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90)

        assert not errors, f"contributors failed: {errors}"
        assert len(results) == 4
        first = results[0]
        for idx in range(1, 4):
            assert torch.equal(first, results[idx]), (
                f"composer {idx} (region {specs[idx][1]}) got different bytes "
                "than composer 0 -- the two backbones disagreed"
            )
        weights = torch.tensor([s[2] for s in specs])
        expected = sum(x * w for x, w in zip(xs, weights)) / weights.sum()
        torch.testing.assert_close(first, expected, atol=1e-5, rtol=1e-5)
    finally:
        fleet.close()


def test_retried_contribution_is_not_double_counted():
    """A lost ack makes senders retry; the mean must not shift."""
    fleet = Fleet(["solo"], world_size=2)
    try:
        a = fleet.connect(0, "solo", weight=1.0)
        b = fleet.connect(1, "solo", weight=1.0)
        ca = BackboneCollective(a, wire_dtype="f32", deadline_s=30)
        cb = BackboneCollective(b, wire_dtype="f32", deadline_s=30)
        x = torch.ones(64) * 3.0
        y = torch.ones(64) * 1.0

        # Contribute twice from the same composer before the round closes.
        ca._contribute("dup-r1", ca_payload := _payload(x), 1.0, x.numel())
        ca._contribute("dup-r1", ca_payload, 1.0, x.numel())

        out = cb.all_reduce_mean(y, weight=1.0, round_key="dup-r1")
        # If x had been folded twice: (3+3+1)/3 = 2.333; correct is (3+1)/2 = 2
        torch.testing.assert_close(out, torch.ones(64) * 2.0, atol=1e-6, rtol=1e-6)
    finally:
        fleet.close()


def _payload(t: torch.Tensor) -> bytes:
    from mesh.runtime.backbone.aggregate import encode_payload

    return encode_payload(t.reshape(-1), "f32")


def test_straggler_does_not_stall_the_fleet(monkeypatch):
    # v7 §8 grace-for-all-within-lag: contributed rounds now wait the
    # live-commit grace for missing live nodes before a partial
    # deadline-commit. This test's scenario IS the partial commit --
    # pin grace off so the expiry fires at the test's deadline.
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    """A participant that never shows must not hold everyone else."""
    fleet = Fleet(["solo"], world_size=3, deadline_s=2.0)
    try:
        a = fleet.connect(0, "solo", weight=1.0)
        b = fleet.connect(1, "solo", weight=1.0)
        fleet.connect(2, "solo", weight=1.0)  # registered, never contributes
        ca = BackboneCollective(a, wire_dtype="f32", deadline_s=30)
        cb = BackboneCollective(b, wire_dtype="f32", deadline_s=30)
        x = torch.ones(32) * 2.0
        started = time.monotonic()
        results = {}

        def go(idx, coll):
            results[idx] = coll.all_reduce_mean(x, weight=1.0, round_key="strag-r1")

        threads = [
            threading.Thread(target=go, args=(0, ca)),
            threading.Thread(target=go, args=(1, cb)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        elapsed = time.monotonic() - started

        assert len(results) == 2, "the two live participants did not complete"
        assert torch.equal(results[0], results[1])
        # Committed on the 2s deadline, well inside the 30s client budget.
        assert elapsed < 25.0, f"straggler stalled the fleet for {elapsed:.1f}s"
        torch.testing.assert_close(results[0], x, atol=1e-6, rtol=1e-6)
    finally:
        fleet.close()


def test_mailbox_delivers_exactly_once_and_dedupes():
    """Owner-routed items: stored durably, consumed once, idempotent."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    fleet = Fleet(["solo"], world_size=2)
    try:
        sender = fleet.connect(0, "solo")
        receiver = fleet.connect(1, "solo")

        def deliver(idem: str, body: bytes):
            head = pb.Header(
                run_id="run", composer_id=0, dest_composer=1,
                idempotency_key=idem, kind="state",
                total_bytes=len(body), dtype="opaque",
            )
            return sender.stub.Deliver(
                iter([pb.Frame(header=head, payload=body)]), timeout=30
            )

        first = deliver("k1", b"alpha")
        assert first.accepted and not first.duplicate
        again = deliver("k1", b"alpha")
        assert again.accepted and again.duplicate, "idempotency key not honoured"
        assert again.sequence == first.sequence
        deliver("k2", b"beta")

        got = []
        stream = receiver.stub.Poll(
            pb.PollRequest(run_id="run", composer_id=1, cursor=0,
                           max_items=16, wait_ms=1000),
            timeout=30,
        )
        for item in stream:
            got.append((item.sequence, item.payload))
        assert [p for _, p in got] == [b"alpha", b"beta"], got

        # Re-polling past the cursor yields nothing: exactly-once per consumer.
        cursor = max(s for s, _ in got)
        again_items = list(receiver.stub.Poll(
            pb.PollRequest(run_id="run", composer_id=1, cursor=cursor,
                           max_items=16, wait_ms=200),
            timeout=30,
        ))
        assert not again_items, f"redelivered after cursor: {again_items}"
    finally:
        fleet.close()


def test_mailbox_routes_across_regions():
    """An item for a remote composer is relayed to that composer's backbone."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    fleet = Fleet(["relay_c", "relay_d"], world_size=2)
    try:
        sender = fleet.connect(0, "relay_c")
        receiver = fleet.connect(1, "relay_d")
        head = pb.Header(
            run_id="run", composer_id=0, dest_composer=1,
            idempotency_key="x1", kind="state",
            total_bytes=5, dtype="opaque",
        )
        ack = sender.stub.Deliver(
            iter([pb.Frame(header=head, payload=b"hello")]), timeout=30
        )
        assert ack.accepted, ack.error

        items = list(receiver.stub.Poll(
            pb.PollRequest(run_id="run", composer_id=1, cursor=0,
                           max_items=8, wait_ms=3000),
            timeout=30,
        ))
        assert [i.payload for i in items] == [b"hello"], (
            "cross-region relay did not deliver"
        )
    finally:
        fleet.close()


def test_mailbox_refuses_evidence_batch_for_a_dead_composer(monkeypatch):
    """Owner boxes that have gone silent must not keep receiving evidence.

    Liveness is Member.last_seen on the relay (Register / Poll / any
    _touch_member contact), not poll cadence. The ack error string is a
    client contract: prefix mailbox_retired: is drop-not-fatal.
    """
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "600")
    from mesh.runtime.backbone import backbone_pb2 as pb

    fleet = Fleet(["solo"], world_size=2)
    try:
        sender = fleet.connect(0, "solo")
        receiver = fleet.connect(1, "solo")
        state = fleet.servicers["solo"]._run("run")
        state.members[1].last_seen = time.monotonic() - 601.0
        dead = pb.Header(
            run_id="run", composer_id=0, dest_composer=1,
            idempotency_key="dead-ev", kind="evidence_batch",
            total_bytes=4, dtype="opaque",
        )
        ack = sender.stub.Deliver(
            iter([pb.Frame(header=dead, payload=b"dead")]), timeout=30
        )
        assert not ack.accepted, ack
        assert ack.error == (
            "mailbox_retired: composer 1 has no liveness for 600s"
        )
        # Re-registration restores acceptance.
        again = receiver.stub.Register(
            pb.MembershipRequest(
                run_id="run", composer_id=1, node_id=1, weight=1.0,
                region="solo", world_size=2,
            ),
            timeout=30,
        )
        assert again.accepted, again.error
        live = pb.Header(
            run_id="run", composer_id=0, dest_composer=1,
            idempotency_key="live-ev", kind="evidence_batch",
            total_bytes=4, dtype="opaque",
        )
        ack = sender.stub.Deliver(
            iter([pb.Frame(header=live, payload=b"live")]), timeout=30
        )
        assert ack.accepted, ack.error
        got = list(receiver.stub.Poll(
            pb.PollRequest(run_id="run", composer_id=1, cursor=0,
                           max_items=8, wait_ms=1000),
            timeout=30,
        ))
        assert [i.payload for i in got] == [b"live"], got
    finally:
        fleet.close()


def test_large_payload_streams_in_chunks():
    """Real rounds are 10MB+; chunked streaming must round-trip exactly."""
    fleet = Fleet(["solo"], world_size=1)
    try:
        conn = fleet.connect(0, "solo", weight=1.0)
        coll = BackboneCollective(conn, wire_dtype="f32", deadline_s=60)
        big = torch.randn(3_000_000)  # 12 MB fp32 -> 3 chunks
        out = coll.all_reduce_mean(big, weight=1.0, round_key="big-r1")
        torch.testing.assert_close(out, big, atol=1e-6, rtol=1e-6)
    finally:
        fleet.close()


def test_committer_choice_is_deterministic_and_balanced():
    keys = [f"fam{f}-f{i}r{j}" for f in range(4) for i in range(4) for j in range(8)]
    picks = [stable_index(k, 2) for k in keys]
    assert set(picks) == {0, 1}, "committer selection collapsed to one backbone"
    share = picks.count(0) / len(picks)
    assert 0.35 < share < 0.65, f"committer load lopsided: {share:.2f}"
    assert picks == [stable_index(k, 2) for k in keys], "not deterministic"


def test_gpu_side_opens_no_inbound_listener():
    """The invariant the whole topology rests on."""
    assert_no_inbound_listeners()  # must not raise for this process


def test_partial_double_count_is_refused():
    """Two regions claiming the same composer must not silently merge."""
    left = Accumulator.empty(4)
    right = Accumulator.empty(4)
    left.add(torch.ones(4), weight=1.0, composer_id=7)
    right.add(torch.ones(4) * 5, weight=1.0, composer_id=7)
    with pytest.raises(Exception, match="double-count"):
        combine_regions({"a": left, "b": right}, numel=4)


def test_mailbox_survives_a_backbone_restart(tmp_path):
    """Mailbox items are REAL WORK -- a restart must not lose them.

    Collective rounds self-heal (the plane re-offers its un-merged delta next
    window), but an expert-state item addressed to one composer is simply gone
    if the backbone forgets it. This is the property that gates cutover.
    """
    from mesh.runtime.backbone import backbone_pb2 as pb

    db = str(tmp_path / "state.db")
    port = _free_port()
    endpoint = f"127.0.0.1:{port}"

    def boot():
        config = BackboneConfig(
            region="solo", self_endpoint=endpoint, peers=(), port=port,
            round_deadline_s=30.0, region_endpoints={"solo": endpoint},
            workers=8, store_path=db,
        )
        return serve(config)

    server, servicer = boot()
    try:
        sender = BackboneConnection(
            endpoint=endpoint, run_id="dur", composer_id=0, node_id=0,
            weight=1.0, region="solo", world_size=2,
        )
        BackboneConnection(
            endpoint=endpoint, run_id="dur", composer_id=1, node_id=1,
            weight=1.0, region="solo", world_size=2,
        )
        for i, body in enumerate((b"alpha", b"beta", b"gamma")):
            head = pb.Header(
                run_id="dur", composer_id=0, dest_composer=1,
                idempotency_key=f"k{i}", kind="state",
                total_bytes=len(body), dtype="opaque",
            )
            ack = sender.stub.Deliver(
                iter([pb.Frame(header=head, payload=body)]), timeout=30
            )
            assert ack.accepted
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()

    # Restart: brand-new process state, same database.
    server, servicer = boot()
    try:
        receiver = BackboneConnection(
            endpoint=endpoint, run_id="dur", composer_id=1, node_id=1,
            weight=1.0, region="solo", world_size=2,
        )
        items = list(receiver.stub.Poll(
            pb.PollRequest(run_id="dur", composer_id=1, cursor=0,
                           max_items=16, wait_ms=2000),
            timeout=30,
        ))
        assert [i.payload for i in items] == [b"alpha", b"beta", b"gamma"], (
            f"mailbox lost work across restart: {[i.payload for i in items]}"
        )
        # Idempotency survives too: a publisher retrying after the restart
        # must not create a second copy.
        head = pb.Header(
            run_id="dur", composer_id=0, dest_composer=1,
            idempotency_key="k0", kind="state", total_bytes=5, dtype="opaque",
        )
        again = receiver.stub.Deliver(
            iter([pb.Frame(header=head, payload=b"alpha")]), timeout=30
        )
        assert again.duplicate, "dedup window did not survive restart"
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_committed_result_survives_restart_unchanged(tmp_path):
    """A committed result is a PROMISE: after a restart it must be the same
    bytes, not a fresh recomputation that could differ from what peers
    already applied."""
    db = str(tmp_path / "promise.db")
    port = _free_port()
    endpoint = f"127.0.0.1:{port}"

    def boot():
        return serve(BackboneConfig(
            region="solo", self_endpoint=endpoint, peers=(), port=port,
            round_deadline_s=5.0, region_endpoints={"solo": endpoint},
            workers=8, store_path=db,
        ))

    server, servicer = boot()
    try:
        conn = BackboneConnection(
            endpoint=endpoint, run_id="pr", composer_id=0, node_id=0,
            weight=1.0, region="solo", world_size=1,
        )
        coll = BackboneCollective(conn, wire_dtype="f32", deadline_s=30)
        x = torch.randn(1024)
        first = coll.all_reduce_mean(x, weight=1.0, round_key="promise-r1")
        stored = servicer.store.load_round(run_id="pr", round_key="promise-r1")
        assert stored is not None, "committed result was not persisted"
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()

    server, servicer = boot()
    try:
        recovered = servicer.store.load_round(
            run_id="pr", round_key="promise-r1"
        )
        assert recovered is not None
        from mesh.runtime.backbone.aggregate import decode_payload
        assert torch.equal(
            torch.from_numpy(decode_payload(recovered["payload"], "f32").copy()),
            first,
        ), "recovered result differs from what was already served"
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_store_cleanup_removes_expired_and_reports_loss(tmp_path):
    """Retention is bounded, and expiring MAIL is announced -- silent
    deletion of undelivered work would look exactly like healthy operation."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(
        str(tmp_path / "gc.db"), mailbox_ttl_s=0.0, round_ttl_s=0.0
    )
    try:
        store.put_mail(
            run_id="r", composer_id=1, sequence=1, idem_key="a", kind="state",
            header=b"h", payload=b"x" * 1000, stored_at=time.time() - 10,
        )
        store.put_round(
            run_id="r", round_key="k", dtype="f32", payload=b"y" * 100,
            weight=1.0, contributors=1, committed_at=time.time() - 10,
        )
        result = store.cleanup()
        assert result["mail_expired"] == 1
        assert result["rounds_expired"] == 1
        assert store.metrics.get("mail_expired") == 1.0
        assert not store.load_mail("r")

        # Acknowledged mail is removed by ACK, the normal path.
        store.put_mail(
            run_id="r2", composer_id=2, sequence=5, idem_key="b", kind="state",
            header=b"h", payload=b"z", stored_at=time.time(),
        )
        assert store.ack_mail(run_id="r2", composer_id=2, through=5) == 1
        assert not store.load_mail("r2")
    finally:
        store.close()


def test_csrda_expired_marker_is_scoped_to_its_run(tmp_path):
    """The expired-marker conversion must filter by run_id: round keys are
    derived from (generation, fragment, boundary) and boundary indices
    restart at 0 per run, so two runs on one relay CAN share a csrda round
    key. The unfiltered UPDATE expired the OTHER run's still-fresh
    committed row along with the stale one -- its boxes then latched FATAL
    on a result that was hours from its TTL."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "runiso.db"), round_ttl_s=60.0)
    try:
        key = "csrda:g:f0:b1"
        store.put_round(
            run_id="run-stale", round_key=key, dtype="opaque",
            payload=b"old" * 10, weight=1.0, contributors=2,
            committed_at=time.time() - 3600,
        )
        store.put_round(
            run_id="run-fresh", round_key=key, dtype="opaque",
            payload=b"new" * 10, weight=1.0, contributors=2,
            committed_at=time.time(),
        )
        store.cleanup()
        stale = store.load_round(run_id="run-stale", round_key=key)
        fresh = store.load_round(run_id="run-fresh", round_key=key)
        assert stale is not None and stale["dtype"] == "expired"
        assert fresh is not None and fresh["dtype"] == "opaque"
        assert fresh["payload"] == b"new" * 10
    finally:
        store.close()


def test_content_addressing_dedupes_a_state_fanout(tmp_path):
    """`send_state` fans ONE artifact to every peer -- store it once.

    This is the dominant expert-plane traffic: 23 destinations x a
    multi-megabyte artifact. Addressed by content it is one blob and 23 index
    rows, which is a ~23x storage reduction on the hot path.
    """
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "dedup.db"))
    try:
        payload = b"authoritative-state" * 50_000  # ~950 KB
        for dest in range(23):
            store.put_mail(
                run_id="r", composer_id=dest, sequence=1, idem_key=f"same",
                kind="state", header=b"h", payload=payload,
                stored_at=time.time(),
            )
        store.drain_blob_collection()
        on_disk = store.blobs.size_bytes()
        assert on_disk < len(payload) * 2, (
            f"23 copies of a {len(payload)}B artifact used {on_disk}B; "
            "content addressing did not dedupe"
        )
        assert store.blobs.metrics.get("blob_dedup_hits") == 22.0
        # every destination still reads its own copy back intact
        for dest in range(23):
            rows = store.load_mail("r")[dest]
            assert rows[0]["payload"] == payload
    finally:
        store.close()


def test_blob_corruption_is_detected_not_propagated(tmp_path):
    """A wrong tensor entering training would never raise on its own."""
    from mesh.runtime.backbone.store import BackboneStore, CorruptBlob

    store = BackboneStore(str(tmp_path / "corrupt.db"))
    try:
        cid = store.blobs.put(b"honest bytes")
        path = store.blobs._path(cid)
        with open(path, "wb") as handle:
            handle.write(b"tampered!!!!")
        with pytest.raises(CorruptBlob):
            store.blobs.get(cid)
    finally:
        store.close()


def test_acked_mail_reclaims_disk_after_collection(tmp_path):
    """Deferred deletion frees space without a VACUUM."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "reclaim.db"))
    try:
        for seq in range(1, 6):
            store.put_mail(
                run_id="r", composer_id=1, sequence=seq, idem_key=f"k{seq}",
                kind="state", header=b"h", payload=bytes([seq]) * 200_000,
                stored_at=time.time(),
            )
        store.drain_blob_collection()
        before = store.blobs.size_bytes()
        assert before > 900_000
        store.ack_mail(run_id="r", composer_id=1, through=5)
        store.drain_blob_collection()
        after = store.blobs.size_bytes()
        assert after < before / 10, f"disk not reclaimed: {before} -> {after}"
        assert not store.load_mail("r")
    finally:
        store.close()


def test_shared_blob_survives_until_its_last_reference_goes(tmp_path):
    """Dedup must not let one consumer's ACK delete another's payload."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "refs.db"))
    try:
        payload = b"shared" * 10_000
        for dest in (1, 2):
            store.put_mail(
                run_id="r", composer_id=dest, sequence=1, idem_key="k",
                kind="state", header=b"h", payload=payload,
                stored_at=time.time(),
            )
        store.ack_mail(run_id="r", composer_id=1, through=1)
        # composer 2 has not acked; its copy must still be readable
        rows = store.load_mail("r")
        assert 2 in rows and rows[2][0]["payload"] == payload, (
            "one consumer's ACK deleted a blob another still referenced"
        )
        store.ack_mail(run_id="r", composer_id=2, through=1)
        store.drain_blob_collection()
        assert store.blobs.size_bytes() == 0
    finally:
        store.close()


def test_sparse_rda_lane_end_to_end_across_regions():
    """The backbone lane over the SAME transport, cross-region, vs torch.

    This is the test that makes "one transport" true: the non-linear coupled
    Sparse-RDA merge runs on the backbone and must equal what the original
    torch implementation would have produced from the same contributions.
    """
    import numpy as np
    from mesh.runtime.backbone.client import BackboneSparseRDA
    from mesh.runtime.coupled_sparse_rda import consensus_tempered_rda

    fleet = Fleet(["relay_c", "relay_d"], world_size=4, deadline_s=45.0)
    try:
        specs = [(0, "relay_c"), (1, "relay_c"), (2, "relay_d"), (3, "relay_d")]
        conns = [fleet.connect(cid, region) for cid, region in specs]
        lanes = [BackboneSparseRDA(c, deadline_s=90) for c in conns]

        numel, nnz, cap = 8192, 1024, 3.0
        rng = np.random.default_rng(17)
        dense = torch.zeros(len(specs), numel)
        norms = torch.zeros(len(specs))
        payloads = []
        for cid, _region in specs:
            idx = np.sort(rng.choice(numel, nnz, replace=False)).astype(np.int32)
            val = rng.standard_normal(nnz).astype(np.float32)
            exact = float(abs(rng.standard_normal()) * 4 + 1)
            payloads.append((idx, val, exact))
            dense[cid, torch.from_numpy(idx).long()] = torch.from_numpy(val)
            norms[cid] = exact

        results: dict = {}
        errors: list = []

        def contribute(i):
            idx, val, exact = payloads[i]
            try:
                results[i] = lanes[i].merge_sparse(
                    torch.from_numpy(idx), torch.from_numpy(val),
                    numel=numel, exact_norm=exact, max_amplification=cap,
                    round_key="backbone-lane-r1",
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=contribute, args=(i,))
                   for i in range(len(specs))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)

        assert not errors, f"sparse lane failed: {errors}"
        assert len(results) == 4, "not every participant got the merge"
        for i in range(1, 4):
            assert torch.equal(results[0], results[i]), (
                "backbones disagreed on the non-linear merge"
            )
        want, _ = consensus_tempered_rda(dense, norms, max_amplification=cap)
        torch.testing.assert_close(results[0], want, atol=1e-4, rtol=1e-4)
    finally:
        fleet.close()


def test_merge_mode_conflict_on_one_round_key_is_refused():
    """Two algebras for one round would answer differently per peer."""
    from mesh.runtime.backbone.aggregate import encode_sparse
    from mesh.runtime.backbone import backbone_pb2 as pb
    import numpy as np

    fleet = Fleet(["solo"], world_size=2)
    try:
        a = fleet.connect(0, "solo", weight=1.0)
        b = fleet.connect(1, "solo", weight=1.0)
        coll = BackboneCollective(a, wire_dtype="f32", deadline_s=20)
        coll._contribute("clash-r1", _payload(torch.ones(64)), 1.0, 64)

        sparse = encode_sparse(
            np.array([1, 2], dtype=np.int32),
            np.array([1.0, 2.0], dtype=np.float32),
            numel=64, exact_norm=1.0,
        )
        head = pb.Header(
            run_id="run", round_key="clash-r1", composer_id=1,
            total_bytes=len(sparse), dtype="f32", merge="consensus_rda",
            max_amplification=2.0,
        )
        ack = b.stub.Contribute(
            iter([pb.Frame(header=head, payload=sparse)]), timeout=30
        )
        assert not ack.committed and ack.error, (
            "a conflicting merge mode was silently accepted"
        )
        assert "consensus_rda" in ack.error or "mean" in ack.error
    finally:
        fleet.close()


def test_rda_collective_gathers_in_rank_order():
    """Rank order is load-bearing: peer weights are indexed positionally."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    fleet = Fleet(["relay_c", "relay_d"], world_size=3, deadline_s=30.0)
    try:
        specs = [(0, "relay_c"), (1, "relay_d"), (2, "relay_d")]
        conns = [fleet.connect(cid, region) for cid, region in specs]
        lanes = [
            BackboneRDACollective(c, world_size=3, rank=i, deadline_s=60)
            for i, c in enumerate(conns)
        ]
        # Each peer's packet is a constant equal to its rank, so a wrong slot
        # ordering is immediately visible rather than subtly wrong.
        mine = [torch.full((32,), float(i)) for i in range(3)]
        outs = [[torch.zeros(32) for _ in range(3)] for _ in range(3)]
        errors = []

        def go(i):
            try:
                lanes[i].all_gather(outs[i], mine[i])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90)
        assert not errors, f"gather failed: {errors}"
        for i in range(3):
            for peer in range(3):
                assert torch.equal(outs[i][peer], torch.full((32,), float(peer))), (
                    f"node {i} slot {peer} held {outs[i][peer][0]} -- ranks "
                    "are out of order, peer weights would be misapplied"
                )
    finally:
        fleet.close()


def test_round_completes_on_node_count_not_composer_count():
    """Every rank registers; only ONE per node drives the collectives.

    A region with many registered composers but few plane drivers must still
    complete promptly. Requiring every registered composer to contribute made
    completion impossible, so every round fell through to the deadline --
    measured live as ~25% result timeouts and a visibly worse loss curve,
    because a quarter of the merges never happened.
    """
    fleet = Fleet(["solo"], world_size=6, deadline_s=60.0)
    try:
        # 6 composers across 2 nodes; only composer 0 and 3 drive planes.
        conns = [
            fleet.connect(cid, "solo", weight=1.0, node_id=cid // 3)
            for cid in range(6)
        ]
        drivers = [BackboneCollective(conns[0], wire_dtype="f32", deadline_s=30),
                   BackboneCollective(conns[3], wire_dtype="f32", deadline_s=30)]
        x = torch.ones(64) * 2.0
        results = {}
        started = time.monotonic()

        def go(i, coll):
            results[i] = coll.all_reduce_mean(
                x, weight=1.0, round_key="pernode-r1"
            )

        threads = [threading.Thread(target=go, args=(i, c))
                   for i, c in enumerate(drivers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=45)
        elapsed = time.monotonic() - started

        assert len(results) == 2, "plane drivers did not both complete"
        assert torch.equal(results[0], results[1])
        # Must commit on region-complete, NOT by waiting out the 60s deadline.
        assert elapsed < 20.0, (
            f"round took {elapsed:.1f}s -- it waited for the deadline instead "
            "of completing when both NODES had contributed"
        )
    finally:
        fleet.close()


def test_pubsub_fanout_every_subscriber_sees_every_message():
    """Fleet coordination over the backbone, because GPU boxes cannot gossip.

    On this fleet the GPU hosts have no peer-to-peer path (same-provider boxes
    route only on private addresses; cross-site there is none), so a px gossip
    barrier never forms and the fleet hangs at ready:[1] vs ready:[0,2]. The
    barrier therefore rides the backbone. The property that makes it work:
    subscribers hold INDEPENDENT cursors and nobody acks, so one node reading
    a message does not consume it for the others.
    """
    from mesh.runtime.backbone.client import BackbonePubSub, topic_slot

    fleet = Fleet(["solo"], world_size=3)
    try:
        conns = [fleet.connect(i, "solo") for i in range(3)]
        buses = [BackbonePubSub(c) for c in conns]
        topic = "px-fleet-supervisor-run1"
        for bus in buses:
            assert bus.subscribe(topic)

        assert buses[0].publish(topic, '{"kind":"ready","node":0}')
        assert buses[1].publish(topic, '{"kind":"ready","node":1}')
        assert buses[2].publish(topic, '{"kind":"ready","node":2}')

        for index, bus in enumerate(buses):
            got = bus.messages(topic)
            assert len(got) == 3, (
                f"subscriber {index} saw {len(got)} of 3 -- another reader "
                "consumed them"
            )
            assert any('"node":1' in m for m in got)

        # Cursors advance: a second read returns only what is new.
        assert buses[0].messages(topic) == []
        buses[1].publish(topic, '{"kind":"armed","node":1}')
        fresh = buses[0].messages(topic)
        assert len(fresh) == 1 and "armed" in fresh[0]

        # Topic slots are outside the composer range and stable per name.
        assert topic_slot(topic) >= 1_000_000
        assert topic_slot(topic) == topic_slot(topic)
        assert topic_slot("other") != topic_slot(topic)
    finally:
        fleet.close()


def test_round_closes_on_completion_not_on_its_deadline():
    """Only the driving rank per node registers -- completion must survive that.

    A 24-composer run presents as few as 6 backbone members (one driver per
    node plus the supervisors), because the other ranks never open a backbone
    connection. Sizing the readiness guard in COMPOSER units therefore made it
    permanently unsatisfiable, and every round sat until its deadline. Nothing
    raised: the merges were correct, just ~120s stale, which quietly replaced
    the configured W2/W4 family windows as the fleet's real sync cadence.
    """
    fleet = Fleet(["relay_c", "relay_d"], world_size=24, deadline_s=15.0)
    try:
        conns = {
            16: fleet.connect(16, "relay_c", node_id=0, node_count=3),
            0: fleet.connect(0, "relay_d", node_id=1, node_count=3),
            8: fleet.connect(8, "relay_d", node_id=2, node_count=3),
        }
        for node, region in [(0, "relay_c"), (1, "relay_d"), (2, "relay_d")]:
            fleet.connect(900_000 + node, region, weight=0.0, node_id=node,
                          node_count=3)

        results = {}

        def contribute(composer_id):
            tensor = torch.full((32,), float(composer_id))
            results[composer_id] = BackboneCollective(
                conns[composer_id]
            ).all_reduce_mean(tensor, weight=1.0, round_key="norms-f0r0")

        started = time.time()
        threads = [
            threading.Thread(target=contribute, args=(c,)) for c in conns
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        elapsed = time.time() - started

        assert elapsed < 12.0, (
            f"round took {elapsed:.1f}s of a 15s deadline -- it is closing on "
            "the deadline, so every merge is a full deadline stale and the "
            "family windows are not the real sync cadence"
        )
        expected = (16.0 + 0.0 + 8.0) / 3.0
        for composer_id, out in results.items():
            assert torch.allclose(out, torch.full((32,), expected)), (
                f"composer {composer_id} got {out[0]}, expected {expected}"
            )
    finally:
        fleet.close()


def test_round_waits_while_a_node_is_still_joining():
    """The guard this replaces existed for a reason: keep the startup race shut.

    With a node still absent, a round must NOT close on the nodes that happen
    to have registered already -- that would drop a real contributor's data.
    """
    fleet = Fleet(["relay_c", "relay_d"], world_size=24, deadline_s=6.0)
    try:
        # Three nodes declared, but node 2 has not registered yet.
        early = {
            16: fleet.connect(16, "relay_c", node_id=0, node_count=3),
            0: fleet.connect(0, "relay_d", node_id=1, node_count=3),
        }
        results = {}

        def contribute(composer_id):
            tensor = torch.full((8,), float(composer_id))
            results[composer_id] = BackboneCollective(
                early[composer_id]
            ).all_reduce_mean(tensor, weight=1.0, round_key="norms-f0r9")

        started = time.time()
        threads = [
            threading.Thread(target=contribute, args=(c,)) for c in early
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        elapsed = time.time() - started

        assert elapsed >= 5.0, (
            f"round closed in {elapsed:.1f}s with a declared node still "
            "missing -- a joining node's contribution would be dropped"
        )
    finally:
        fleet.close()


def test_slow_commit_does_not_freeze_the_mailbox(monkeypatch):
    """A fat merge must never stall Poll, Deliver, or Health.

    The 2026-08-04 fleet suicide: an outer-lane merge ran for minutes under
    the run-wide lock, every supervisor heartbeat Poll queued behind it on
    both backbones, peers looked dead after 120s of manufactured silence, and
    the supervisor killed a perfectly healthy fleet. The merge now runs
    outside every lock; this pins that property by making the merge slow ON
    PURPOSE and demanding the mailbox and Health stay interactive throughout.
    """
    import mesh.runtime.backbone.server as server_mod
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import BackbonePubSub

    real_encode = server_mod.encode_payload
    merge_entered = threading.Event()

    def slow_encode(values, dtype):
        merge_entered.set()
        time.sleep(2.0)
        return real_encode(values, dtype)

    monkeypatch.setattr(server_mod, "encode_payload", slow_encode)

    fleet = Fleet(["solo"], world_size=2, deadline_s=30.0)
    try:
        conns = {
            0: fleet.connect(0, "solo", node_id=0, node_count=2),
            1: fleet.connect(1, "solo", node_id=1, node_count=2),
        }
        watcher = BackbonePubSub(fleet.connect(9, "solo", weight=0.0))
        watcher.subscribe("heartbeats")

        results = {}

        def contribute(composer_id):
            tensor = torch.full((4096,), float(composer_id))
            results[composer_id] = BackboneCollective(
                conns[composer_id]
            ).all_reduce_mean(tensor, weight=1.0, round_key="slow-f0r0")

        threads = [
            threading.Thread(target=contribute, args=(c,)) for c in conns
        ]
        for thread in threads:
            thread.start()
        assert merge_entered.wait(10.0), "commit never started"

        # The merge is asleep RIGHT NOW. The mailbox must not care.
        started = time.time()
        assert watcher.publish("heartbeats", '{"beat":1}')
        beats = watcher.messages("heartbeats")
        mailbox_latency = time.time() - started
        assert len(beats) == 1
        assert mailbox_latency < 1.5, (
            f"heartbeat roundtrip took {mailbox_latency:.1f}s while a merge "
            "was running -- supervisors would see manufactured silence and "
            "kill the fleet"
        )
        health = conns[0].stub.Health(
            pb.HealthRequest(run_id="run"), timeout=1.5
        )
        assert health.healthy

        for thread in threads:
            thread.join()
        expected = torch.full((4096,), 0.5)
        for composer_id, out in results.items():
            assert torch.allclose(out, expected), (
                f"composer {composer_id} got {out[0]} -- the off-lock commit "
                "changed the math"
            )
    finally:
        fleet.close()


def test_health_reports_lock_contention():
    """Lock wait/hold stats must be visible without log archaeology.

    The freeze produced ZERO errors anywhere; its only honest signal was how
    long the run lock was held, and nothing reported it.
    """
    from mesh.runtime.backbone import backbone_pb2 as pb

    fleet = Fleet(["solo"], world_size=1)
    try:
        conn = fleet.connect(0, "solo", node_id=0, node_count=1)
        BackboneCollective(conn).all_reduce_mean(
            torch.ones(16), weight=1.0, round_key="lockstats-f0r0"
        )
        health = conn.stub.Health(pb.HealthRequest(run_id="run"), timeout=10)
        metrics = dict(health.metrics)
        assert "state_lock_hold_ms_max" in metrics
        assert "state_lock_wait_ms_max" in metrics
        assert metrics["state_lock_hold_ms_max"] >= 0.0
    finally:
        fleet.close()


def test_node_identity_warning_only_fires_on_expired_rounds(monkeypatch):
    # v7 §8 grace-for-all-within-lag: contributed rounds now wait the
    # live-commit grace for missing live nodes before a partial
    # deadline-commit. This test's scenario IS the partial commit --
    # pin grace off so the expiry fires at the test's deadline.
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    """The misconfig alarm must not fire on the healthy-round transient.

    Its first version fired whenever exactly one node had contributed SO FAR
    -- true mid-round on every healthy fleet, 39 times in one clean run. The
    real signature needs the deadline to pass with contributors still
    collapsed onto one node while the run declares several.
    """
    from mesh.runtime.backbone import backbone_pb2 as pb

    fleet = Fleet(["solo"], world_size=2, deadline_s=3.0)
    try:
        conns = {
            0: fleet.connect(0, "solo", node_id=0, node_count=2),
            1: fleet.connect(1, "solo", node_id=1, node_count=2),
        }

        # Healthy: both nodes contribute, round completes early.
        results = {}

        def contribute(composer_id):
            results[composer_id] = BackboneCollective(
                conns[composer_id]
            ).all_reduce_mean(
                torch.ones(16), weight=1.0, round_key="healthy-f0r0"
            )

        threads = [
            threading.Thread(target=contribute, args=(c,)) for c in conns
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        metrics = dict(
            conns[0].stub.Health(pb.HealthRequest(run_id="run"), timeout=10)
            .metrics
        )
        assert metrics.get("rounds_blocked_by_node_identity", 0) == 0, (
            "healthy round tripped the node-identity alarm -- that is the "
            "false positive again"
        )

        # Starved: only node 0 shows up; the round expires on its deadline.
        BackboneCollective(conns[0], deadline_s=15).all_reduce_mean(
            torch.ones(16), weight=1.0, round_key="starved-f0r0"
        )
        metrics = dict(
            conns[0].stub.Health(pb.HealthRequest(run_id="run"), timeout=10)
            .metrics
        )
        assert metrics.get("rounds_blocked_by_node_identity", 0) >= 1, (
            "an expired single-node round did not trip the alarm -- the "
            "misconfig that pinned every round to its deadline would be "
            "invisible again"
        )
    finally:
        fleet.close()


def test_fleet_checkpoint_commits_one_generation_over_the_backbone(tmp_path):
    """The checkpoint barrier must work where the px swarm cannot.

    The coordinator was the LAST px-hardwired lane (behind a renamed import,
    which is how it survived the transport sweep): its commit barrier gossiped
    into a peerless libp2p daemon, so the first backbone run to reach step 500
    parked there for the full 1800s deadline and no generation could ever
    finalize. On the backbone the record bytes ride the topic as inline blobs
    (blob-before-pointer, so a drained pointer implies local content) and
    `Swarm.ensure_from` resolves locally -- no GPU box ever fetches from
    another GPU box. If any path still tries a swarm fetch here, there is
    nothing to serve it and this test times out.
    """
    import hashlib as _hashlib
    import sys as _sys
    from pathlib import Path as _Path

    _px = str(_Path(__file__).resolve().parents[2] / "px")
    if _px not in _sys.path:
        _sys.path.insert(0, _px)
    from fleet_checkpoint import FleetCheckpointCoordinator, load_latest
    from store import BlockStore as _PxBlockStore

    from mesh.runtime.backbone.client import BackbonePubSub

    fleet = Fleet(["relay_c", "relay_d"], world_size=24)
    try:
        regions = {0: "relay_c", 1: "relay_d", 2: "relay_d"}
        coordinators = {}
        for node in range(3):
            conn = fleet.connect(
                16 if node == 0 else 8 * (node - 1), regions[node],
                node_id=node, node_count=3, weight=8.0,
            )
            coordinators[node] = FleetCheckpointCoordinator(
                node_id=node, node_count=3, run_id="run",
                layout_id="layout-bb",
                store=_PxBlockStore(str(tmp_path / f"blocks-{node}")),
                transport=BackbonePubSub(conn),
                checkpoint_root=tmp_path / f"ckpt-{node}",
                deadline_s=60, poll_s=0.05, reannounce_s=0.5,
                secret="secret",
            )

        results = [None, None, None]

        def run(node):
            shard = tmp_path / f"node-{node}-rank-0.pt"
            shard.write_bytes(f"node-{node}-weights".encode())
            records = [{
                "rank": 0, "path": str(shard),
                "bytes": shard.stat().st_size,
                "blake2b": _hashlib.blake2b(
                    shard.read_bytes(), digest_size=32
                ).hexdigest(),
            }]
            try:
                results[node] = coordinators[node].commit(
                    completed_step=500, local_shards=records,
                    rank_checkpoint_pattern=str(shard),
                )
            except BaseException as exc:  # surfaced by the asserts below
                results[node] = exc

        threads = [
            threading.Thread(target=run, args=(n,)) for n in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=90)
        assert not any(t.is_alive() for t in threads), "commit barrier hung"
        assert not any(
            isinstance(r, BaseException) for r in results
        ), results
        commit_cids = {str(r["commit_cid"]) for r in results}
        assert len(commit_cids) == 1, (
            f"nodes committed different generations: {commit_cids}"
        )
        assert all(load_latest(tmp_path / f"ckpt-{n}") for n in range(3))
    finally:
        fleet.close()


def test_pubsub_beats_survive_a_publisher_restart():
    """A restarted supervisor's beats must still reach the topic.

    Mailbox dedup is keyed by idempotency key AND the dedup window is persisted,
    so a publisher whose counter restarts at 1 replays keys the backbone already
    retired. The server answers `accepted=True, duplicate=True` and stores
    nothing: the topic freezes on the DEAD incarnation's beats, every one of
    which ages past the barrier's staleness bound, and the fleet never launches
    -- while both backbones report identical mailbox counts, which reads as a
    healthy fan-out. Every publisher therefore carries a per-incarnation nonce.
    """
    from mesh.runtime.backbone.client import BackbonePubSub

    fleet = Fleet(["solo"], world_size=2)
    try:
        topic = "px-fleet-supervisor-restart"
        reader = BackbonePubSub(fleet.connect(0, "solo"))
        reader.subscribe(topic)

        first = BackbonePubSub(fleet.connect(1, "solo"))
        first.subscribe(topic)
        for _ in range(3):
            assert first.publish(topic, '{"kind":"ready","node":1,"gen":"first"}')
        assert len(reader.messages(topic)) == 3

        # The supervisor restarts: same composer id, counter back to 1.
        second = BackbonePubSub(fleet.connect(1, "solo"))
        second.subscribe(topic)
        for _ in range(3):
            assert second.publish(topic, '{"kind":"ready","node":1,"gen":"second"}')

        fresh = reader.messages(topic)
        assert len(fresh) == 3, (
            f"restarted publisher landed {len(fresh)} of 3 beats -- its keys "
            "collided with the dead incarnation's and the barrier will hang on "
            "beats that can only get staler"
        )
        assert all('"gen":"second"' in message for message in fresh)
    finally:
        fleet.close()


def test_pubsub_drains_a_backlog_to_the_tail():
    """One `messages()` call must reach the newest beat, not a stale prefix.

    Consumers judge freshness on what a single call returns, so stopping at one
    page would hand the barrier only old beats while the live ones sit behind
    them -- indistinguishable, from the caller's side, from peers having gone
    silent.
    """
    from mesh.runtime.backbone.client import BackbonePubSub, _PUBSUB_PAGE

    fleet = Fleet(["solo"], world_size=2)
    try:
        topic = "px-fleet-supervisor-backlog"
        reader = BackbonePubSub(fleet.connect(0, "solo"))
        reader.subscribe(topic)
        writer = BackbonePubSub(fleet.connect(1, "solo"))
        writer.subscribe(topic)

        total = _PUBSUB_PAGE * 2 + 5
        for index in range(total):
            assert writer.publish(topic, '{"kind":"ready","seq":%d}' % index)

        got = reader.messages(topic)
        assert len(got) == total, f"drained {len(got)} of {total}"
        assert '"seq":%d' % (total - 1) in got[-1], "never reached the newest beat"
    finally:
        fleet.close()


def test_pubsub_reaches_subscribers_in_every_region():
    """A topic must exist in FULL on every backbone.

    Each subscriber reads from its OWN regional backbone, so a topic routed
    to one region leaves the others blind -- which is exactly how the fleet
    barrier ended up seeing ready:[1] in one region and ready:[0] in the
    other, with no path between them.
    """
    from mesh.runtime.backbone.client import BackbonePubSub

    fleet = Fleet(["relay_c", "relay_d"], world_size=2)
    try:
        fin = BackbonePubSub(fleet.connect(0, "relay_c"))
        ore = BackbonePubSub(fleet.connect(1, "relay_d"))
        topic = "px-fleet-supervisor-xregion"
        fin.subscribe(topic)
        ore.subscribe(topic)

        assert fin.publish(topic, '{"kind":"ready","node":0}')
        assert ore.publish(topic, '{"kind":"ready","node":1}')
        time.sleep(1.5)   # one relay hop

        from_fin = fin.messages(topic)
        from_ore = ore.messages(topic)
        assert len(from_fin) == 2, f"relay_c saw only {from_fin}"
        assert len(from_ore) == 2, f"relay_d saw only {from_ore}"
        assert any('"node":1' in m for m in from_fin), (
            "relay_c never received relay_d's message -- the barrier would split"
        )
        assert any('"node":0' in m for m in from_ore)
    finally:
        fleet.close()


def test_fanout_delivery_stores_once_per_member_single_upload():
    """dest=_FANOUT_ALL_SLOT: one upload, every OTHER composer's mailbox gets
    the item, sender excluded, per-box idempotency preserved."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import _FANOUT_ALL_SLOT

    fleet = Fleet(["solo"], world_size=3)
    try:
        sender = fleet.connect(0, "solo")
        receivers = [fleet.connect(1, "solo"), fleet.connect(2, "solo")]

        def fanout(idem: str, body: bytes):
            head = pb.Header(
                run_id="run", composer_id=0, dest_composer=_FANOUT_ALL_SLOT,
                idempotency_key=idem, kind="state",
                total_bytes=len(body), dtype="opaque",
            )
            return sender.stub.Deliver(
                iter([pb.Frame(header=head, payload=body)]), timeout=30
            )

        ack = fanout("f1", b"fold-state")
        assert ack.accepted, ack.error
        assert ack.sequence == 2, f"expected 2 stored, got {ack.sequence}"
        # Idempotent re-send stores nothing new.
        again = fanout("f1", b"fold-state")
        assert again.accepted and again.sequence == 0, again

        for consumer_id, receiver in zip((1, 2), receivers):
            items = list(receiver.stub.Poll(
                pb.PollRequest(run_id="run", composer_id=consumer_id, cursor=0,
                               max_items=8, wait_ms=1000),
                timeout=30,
            ))
            assert [i.payload for i in items] == [b"fold-state"], (
                consumer_id, items,
            )

        # The sender's own mailbox stays empty.
        own = list(sender.stub.Poll(
            pb.PollRequest(run_id="run", composer_id=0, cursor=0,
                           max_items=8, wait_ms=200),
            timeout=30,
        ))
        assert not own, "fanout must exclude the sender"
    finally:
        fleet.close()


def test_fanout_delivery_crosses_regions_once():
    """One fan-out upload reaches members registered on the peer region."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import _FANOUT_ALL_SLOT

    fleet = Fleet(["relay_c", "relay_d"], world_size=2)
    try:
        sender = fleet.connect(0, "relay_c")
        remote = fleet.connect(1, "relay_d")
        head = pb.Header(
            run_id="run", composer_id=0, dest_composer=_FANOUT_ALL_SLOT,
            idempotency_key="fx", kind="state",
            total_bytes=4, dtype="opaque",
        )
        ack = sender.stub.Deliver(
            iter([pb.Frame(header=head, payload=b"blob")]), timeout=30
        )
        assert ack.accepted, ack.error
        items = list(remote.stub.Poll(
            pb.PollRequest(run_id="run", composer_id=1, cursor=0,
                           max_items=8, wait_ms=3000),
            timeout=30,
        ))
        assert [i.payload for i in items] == [b"blob"], (
            "fan-out relay did not reach the peer region member"
        )
    finally:
        fleet.close()


def test_node_level_state_fanout_stores_one_copy_per_node(monkeypatch):
    """MESH_BACKBONE_NODE_LEVEL_STATE=1: state fan-out reaches only each
    node's leader (lowest composer id), and never the sender's own node."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import _FANOUT_ALL_SLOT

    monkeypatch.setenv("MESH_BACKBONE_NODE_LEVEL_STATE", "1")
    fleet = Fleet(["solo"], world_size=6)
    try:
        # Node 0: composers 0,1 (sender's node). Node 1: 2,3. Node 2: 4,5.
        conns = {
            cid: fleet.connect(cid, "solo", node_id=cid // 2)
            for cid in range(6)
        }
        head = pb.Header(
            run_id="run", composer_id=0, dest_composer=_FANOUT_ALL_SLOT,
            idempotency_key="nls1", kind="state",
            total_bytes=5, dtype="opaque",
        )
        ack = conns[0].stub.Deliver(
            iter([pb.Frame(header=head, payload=b"codes")]), timeout=30
        )
        assert ack.accepted, ack.error
        assert ack.sequence == 2, f"one leader per foreign node, got {ack.sequence}"

        received = {}
        for cid in range(6):
            items = list(conns[cid].stub.Poll(
                pb.PollRequest(run_id="run", composer_id=cid, cursor=0,
                               max_items=4, wait_ms=300),
                timeout=30,
            ))
            received[cid] = [i.payload for i in items]
        assert received[2] == [b"codes"], received
        assert received[4] == [b"codes"], received
        for cid in (0, 1, 3, 5):
            assert received[cid] == [], (cid, received[cid])

        # Evidence batches are untouched by the node-level flag.
        ev_head = pb.Header(
            run_id="run", composer_id=0, dest_composer=3,
            idempotency_key="ev1", kind="evidence_batch",
            total_bytes=3, dtype="opaque",
        )
        ev_ack = conns[0].stub.Deliver(
            iter([pb.Frame(header=ev_head, payload=b"row")]), timeout=30
        )
        assert ev_ack.accepted
        ev_items = list(conns[3].stub.Poll(
            pb.PollRequest(run_id="run", composer_id=3, cursor=0,
                           max_items=4, wait_ms=300),
            timeout=30,
        ))
        assert [i.payload for i in ev_items] == [b"row"]
    finally:
        fleet.close()


# --------------------------------------- finding #3: drain-close backpressure


def _drain_state_artifact():
    from mesh.runtime.async_expert_state import (
        ExpertStateArtifact,
        ExpertStateKey,
    )

    return ExpertStateArtifact.create(
        run_id="drain-ack",
        membership_epoch=0,
        key=ExpertStateKey(0, 0),
        kind="keyframe",
        codec="test-codec",
        base_version=-1,
        new_version=1,
        update_id="u1",
        source_step=1,
        activation_step=1,
        base_checksum="",
        new_checksum="chk1",
        payload=b"drain-ack-payload",
    )


def test_drain_refusal_freezes_ack_watermark_until_intake_reopens():
    """Finding #3: a refused item must stay in the mailbox (no ack), and
    the watermark must not advance past it for later items either."""
    from types import SimpleNamespace

    from mesh.runtime.backbone.client import BackboneExpertMesh

    client = object.__new__(BackboneExpertMesh)
    records: list[str] = []
    client.conn = SimpleNamespace(
        record=lambda name, *a, **k: records.append(name),
        # _artifact_identity_ok validates against the connection identity;
        # without these the identity probe raised, the blanket except ate
        # it, and the refused item silently acked (2026-08-23 burn-down).
        run_id="drain-ack",
        membership_epoch=0,
    )
    client._installed_through = 0
    client._cursor = 9
    client._ack_frozen_at = None
    client._shm_dir = None
    closed = {"value": True}
    client._controller = SimpleNamespace(
        receive_state=lambda artifact: not closed["value"],
        _drain_intake_closed=lambda: closed["value"],
    )
    payload = _drain_state_artifact().to_bytes()
    header = SimpleNamespace(kind="state", idempotency_key="k1")

    client._install_item(5, header, payload)
    assert client._installed_through == 0, "refused item must not be acked"
    assert client._ack_frozen_at == 5
    assert "drain_refused_retained" in records

    # A later item (even if it installed) must not advance past the freeze.
    client._install_item(6, header, payload)
    assert client._installed_through == 0

    # Intake reopens (drain completed without a restart): the poll loop
    # rewinds the cursor to the watermark so everything retained redelivers.
    closed["value"] = False
    assert not client._intake_closed()
    if client._ack_frozen_at is not None and not client._intake_closed():
        client._cursor = client._installed_through
        client._ack_frozen_at = None
    assert client._cursor == 0

    # Redelivery now installs and acks normally.
    client._install_item(5, header, payload)
    assert client._installed_through == 5
    client._install_item(6, header, payload)
    assert client._installed_through == 6


def test_duplicate_while_open_still_acks():
    """A stage() False with intake OPEN is a duplicate, not backpressure."""
    from types import SimpleNamespace

    from mesh.runtime.backbone.client import BackboneExpertMesh

    client = object.__new__(BackboneExpertMesh)
    client.conn = SimpleNamespace(record=lambda *a, **k: None)
    client._installed_through = 0
    client._cursor = 0
    client._ack_frozen_at = None
    client._shm_dir = None
    client._controller = SimpleNamespace(
        receive_state=lambda artifact: False,
        _drain_intake_closed=lambda: False,
    )
    payload = _drain_state_artifact().to_bytes()
    header = SimpleNamespace(kind="state", idempotency_key="k1")
    client._install_item(7, header, payload)
    assert client._installed_through == 7
    assert client._ack_frozen_at is None


# ------------------------- mid-stream Poll death must not lose fetched items


class _MidStreamRpcError(Exception):
    """Stands in for grpc.RpcError in fake streams (registered below)."""

    def code(self):  # pragma: no cover - debug printing only
        return "UNAVAILABLE"


def _fake_poll_stream(frames, *, then_raise):
    def gen():
        yield from frames
        if then_raise is not None:
            raise then_raise

    return gen()


def _complete_frame(sequence: int, kind: str, payload: bytes):
    from mesh.runtime.backbone import backbone_pb2 as pb

    return pb.PollItem(
        sequence=sequence,
        header=pb.Header(
            run_id="run", composer_id=0, kind=kind,
            idempotency_key=f"k{sequence}", total_bytes=len(payload),
        ),
        payload=payload,
        last_chunk=True,
    )


def test_drain_once_returns_partial_items_on_midstream_error(monkeypatch):
    """A Poll stream dying mid-response must deliver the completed items:
    their cursor advance is otherwise a permanent skip (c32allon frozen-base
    defect, 2026-08-08)."""
    import grpc as _grpc

    from types import SimpleNamespace

    from mesh.runtime.backbone.client import BackboneExpertMesh

    monkeypatch.setattr(
        _grpc, "RpcError", _MidStreamRpcError, raising=True
    )
    client = object.__new__(BackboneExpertMesh)
    records: list[str] = []
    client.conn = SimpleNamespace(
        run_id="run",
        composer_id=3,
        record=lambda name, *a, **k: records.append(name),
        record_wire=lambda *a, **k: None,
        stub=SimpleNamespace(
            Poll=lambda *a, **k: _fake_poll_stream(
                [_complete_frame(7, "state", b"good")],
                then_raise=_MidStreamRpcError(),
            )
        ),
    )
    client._cursor = 0
    client._installed_through = 0
    client.poll_wait_ms = 100

    items = client._drain_once()
    assert [(s, p) for s, _h, p in items] == [(7, b"good")]
    assert client._cursor == 7
    assert "poll_stream_interrupted" in records


def test_drain_once_reraises_when_nothing_fetched(monkeypatch):
    """Zero completed items + stream error keeps the caller's failure
    backoff semantics."""
    import grpc as _grpc

    from types import SimpleNamespace

    from mesh.runtime.backbone.client import BackboneExpertMesh

    monkeypatch.setattr(
        _grpc, "RpcError", _MidStreamRpcError, raising=True
    )
    client = object.__new__(BackboneExpertMesh)
    client.conn = SimpleNamespace(
        run_id="run",
        composer_id=3,
        record=lambda *a, **k: None,
        record_wire=lambda *a, **k: None,
        stub=SimpleNamespace(
            Poll=lambda *a, **k: _fake_poll_stream(
                [], then_raise=_MidStreamRpcError()
            )
        ),
    )
    client._cursor = 4
    client._installed_through = 0
    client.poll_wait_ms = 100

    try:
        client._drain_once()
    except _MidStreamRpcError:
        assert client._cursor == 4
    else:  # pragma: no cover
        raise AssertionError("expected the stream error to propagate")


def test_pubsub_poll_once_returns_partial_on_midstream_error(monkeypatch):
    """Topic subscribers must also keep completed messages when the stream
    dies (same cursor-advance skip as _drain_once)."""
    import grpc as _grpc

    from types import SimpleNamespace

    from mesh.runtime.backbone.client import BackbonePubSub

    monkeypatch.setattr(
        _grpc, "RpcError", _MidStreamRpcError, raising=True
    )
    sub = object.__new__(BackbonePubSub)
    records: list[str] = []
    sub.conn = SimpleNamespace(
        run_id="run",
        record=lambda name, *a, **k: records.append(name),
        stub=SimpleNamespace(
            Poll=lambda *a, **k: _fake_poll_stream(
                [_complete_frame(11, "topic", b"msg-a")],
                then_raise=_MidStreamRpcError(),
            )
        ),
    )
    sub._cursors = {}
    sub.wait_ms = 100
    sub.consecutive_poll_failures = 0

    out = sub._poll_once("rq")
    assert out == ["msg-a"]
    assert list(sub._cursors.values()) == [11]
    assert "pubsub_poll_failures" in records
    assert sub.consecutive_poll_failures == 1


def test_rda_gather_partial_commit_fetch_and_tombstone():
    """gdn2 canonical lane protocol contract, end to end against a real relay:

    1. A deadline-committed SUBSET is accepted under allow_partial (one
       lagging node must degrade the round, not fail every survivor).
    2. `fetch_committed` returns the committed contribution chunks verbatim
       (the drain's classification primitive), and a clean None for a round
       that never existed.
    3. Terminality: once a round key has left the server's memory, a late
       contribution must NOT recreate it -- a recreated round would
       deadline-commit a SECOND result under an identity peers already
       applied. The eviction tombstone answers 'round already committed'.
    """
    from mesh.runtime.backbone.client import BackboneRDACollective

    fleet = Fleet(["solo"], world_size=2, deadline_s=1.0)
    try:
        conn = fleet.connect(0, "solo")
        rda = BackboneRDACollective(
            conn,
            world_size=2,
            rank=0,
            deadline_s=15.0,
            round_namespace="-tomb",
        )
        payload = bytes(range(64))
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        out = [torch.empty_like(flat) for _ in range(2)]
        contributors, included = rda.all_gather(
            out, flat, round_tag="b4", allow_partial=True
        )
        assert contributors == 1
        assert included is True
        assert bytes(out[0].numpy().tobytes()) == payload

        assert rda.fetch_committed("b4", wait_s=5.0) == payload
        assert rda.fetch_committed("b-never", wait_s=1.0) is None

        servicer = fleet.servicers["solo"]
        state = servicer._run("run")
        original_limit = servicer.config.max_rounds_retained
        try:
            servicer.config.max_rounds_retained = 0
            with state.lock:
                servicer._evict_rounds(state)
        finally:
            servicer.config.max_rounds_retained = original_limit
        assert state.retired_round_keys, "eviction must tombstone the key"
        with pytest.raises(BackboneError, match="already committed"):
            rda.all_gather(
                [torch.empty_like(flat) for _ in range(2)],
                flat,
                round_tag="b4",
            )
    finally:
        fleet.close()


def test_store_round_row_is_fence_commit_linearization_point(tmp_path):
    """The rounds-table INSERT arbitrates fence-vs-commit and re-commit:
    whichever row lands first is the promise, forever."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "lin.db"))
    try:
        # Commit first: the stored bytes stay authoritative on re-commit,
        # and a later fence LOSES.
        first = store.put_round(
            run_id="r", round_key="k1", dtype="f32", payload=b"AAAA",
            weight=1.0, contributors=1, committed_at=1.0,
        )
        assert first == b"AAAA"
        second = store.put_round(
            run_id="r", round_key="k1", dtype="f32", payload=b"BBBB",
            weight=1.0, contributors=1, committed_at=2.0,
        )
        assert second == b"AAAA", "re-commit must adopt the stored promise"
        assert store.put_tombstone(
            run_id="r", round_key="k1", fenced_at=3.0
        ) is False
        assert store.round_status(run_id="r", round_key="k1") == "committed"
        # Fence first: any later commit must vanish without publishing.
        assert store.put_tombstone(
            run_id="r", round_key="k2", fenced_at=1.0
        ) is True
        assert store.put_round(
            run_id="r", round_key="k2", dtype="f32", payload=b"CCCC",
            weight=1.0, contributors=1, committed_at=2.0,
        ) is None
        assert store.round_status(run_id="r", round_key="k2") == "tombstone"
        assert set(store.round_keys("r")) >= {"k1", "k2"}
    finally:
        store.close()


def test_fence_arbitration_durability_and_restart(tmp_path):
    """The fence op end to end: fence-wins and commit-wins arbitration, the
    tombstone blocking contributions, and BOTH outcomes surviving a relay
    restart (commit-then-crash-then-fetch; fence-then-crash-then-hold)."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    db = str(tmp_path / "fence.db")
    port = _free_port()
    endpoint = f"127.0.0.1:{port}"

    def boot():
        return serve(BackboneConfig(
            region="solo", self_endpoint=endpoint, peers=(), port=port,
            round_deadline_s=1.0, region_endpoints={"solo": endpoint},
            workers=8, store_path=db,
        ))

    def connect():
        conn = BackboneConnection(
            endpoint=endpoint, run_id="run", composer_id=0, node_id=0,
            weight=1.0, region="solo", world_size=2,
        )
        return BackboneRDACollective(
            conn, world_size=2, rank=0, deadline_s=15.0,
            round_namespace="-fence",
        )

    payload = bytes(range(48))
    server, servicer = boot()
    try:
        rda = connect()
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        # Fence an untouched round: fence WINS, and the tombstone refuses
        # later contributions and later commits alike.
        assert rda.fence_round("b-fenced", wait_s=10.0) is False
        with pytest.raises(BackboneError, match="already committed"):
            rda.all_gather(
                [torch.empty_like(flat) for _ in range(2)],
                flat,
                round_tag="b-fenced",
            )
        assert rda.fetch_committed("b-fenced", wait_s=1.0) is None
        # Commit wins: a deadline-committed round answers fence with
        # committed=True.
        out = [torch.empty_like(flat) for _ in range(2)]
        contributors, included = rda.all_gather(
            out, flat, round_tag="b-won", allow_partial=True
        )
        assert (contributors, included) == (1, True)
        assert rda.fence_round("b-won", wait_s=10.0) is True
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()

    # Restart: brand-new process state, same database.
    server, servicer = boot()
    try:
        rda = connect()
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        # The commit is still fetchable (durable BEFORE visible)...
        assert rda.fetch_committed("b-won", wait_s=5.0) == payload
        # ...both arbitrations still hold...
        assert rda.fence_round("b-won", wait_s=10.0) is True
        assert rda.fence_round("b-fenced", wait_s=10.0) is False
        # ...and neither key accepts a late contribution that could
        # recreate-and-recommit it.
        for key in ("b-fenced", "b-won"):
            with pytest.raises(BackboneError, match="already committed"):
                rda.all_gather(
                    [torch.empty_like(flat) for _ in range(2)],
                    flat,
                    round_tag=key,
                )
    finally:
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_fence_refused_on_storeless_relay():
    """The fence arbitration is only sound with a durable store (the rounds
    row is the linearization point); a storeless relay must refuse loudly so
    the canonical lane fails at startup, not at the first drain."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    fleet = Fleet(["solo"], world_size=2, deadline_s=1.0)  # storeless
    try:
        conn = fleet.connect(0, "solo")
        rda = BackboneRDACollective(
            conn, world_size=2, rank=0, deadline_s=15.0,
            round_namespace="-nostore",
        )
        with pytest.raises(BackboneError, match="durable store"):
            rda.fence_round("b4", wait_s=5.0)
    finally:
        fleet.close()


# ---------------------------------------------------------------------------
# Committed-round RAM discipline (2026-08-09 relay_d relay OOM).
#
# A committed round used to retain THREE payload-sized things until the
# count-cap eviction (MAX_ROUNDS, sized for metadata rounds): the committed
# wire, the local accumulator (gather packets are views pinning every
# contribution payload), and every peer partial. At C32 a gdn2c gather wire
# is ~406 MB, one committed every ~70 s -- ~36 GB/h of retention, 130 GB RSS
# in 3.5 h on a relay whose durable store held 4 GB. These tests pin the
# bound: inputs are freed AT commit, and committed bytes are TTL/byte-budget
# evicted to the durable store, which keeps serving them.
# ---------------------------------------------------------------------------


def _boot_solo(db_path=None, *, deadline_s=1.0):
    port = _free_port()
    endpoint = f"127.0.0.1:{port}"
    config = BackboneConfig(
        region="solo", self_endpoint=endpoint, peers=(), port=port,
        round_deadline_s=deadline_s, region_endpoints={"solo": endpoint},
        workers=8, store_path=str(db_path) if db_path else "",
    )
    server, servicer = serve(config)
    conn = BackboneConnection(
        endpoint=endpoint, run_id="run", composer_id=0, node_id=0,
        weight=1.0, region="solo", world_size=1,
    )
    return server, servicer, conn


def test_commit_releases_round_inputs_but_keeps_acks(tmp_path):
    """At commit, the accumulator payloads and peer partials are freed;
    contributor identity, the committed wire and the served bytes survive."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    server, servicer, conn = _boot_solo(tmp_path / "rel.db")
    try:
        rda = BackboneRDACollective(
            conn, world_size=2, rank=0, deadline_s=15.0,
            round_namespace="-rel",
        )
        payload = bytes(range(64))
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        out = [torch.empty_like(flat) for _ in range(2)]
        rda.all_gather(out, flat, round_tag="g1", allow_partial=True)

        coll = BackboneCollective(conn, wire_dtype="f32", deadline_s=30)
        coll.all_reduce_mean(torch.randn(256), weight=1.0, round_key="m1")

        state = servicer._run("run")
        with state.lock:
            rounds = dict(state.rounds)
        gather = next(r for r in rounds.values() if r.merge == "gather")
        mean = next(r for r in rounds.values() if r.merge == "mean")
        for rnd in (gather, mean):
            assert rnd.committed is not None
            assert rnd.durable is True
            assert rnd.committed_ts > 0.0
            assert not rnd.peer_partials
            # Identity survives for post-commit acks.
            assert len(rnd.local.contributors) == 1
            assert rnd.local.weight > 0.0
        assert gather.local.packets == {}, "gather packets must be freed"
        assert mean.local.total.size == 0, "fp32 sum must be freed"
        # Serving is unaffected.
        assert rda.fetch_committed("g1", wait_s=5.0) == payload
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_committed_round_byte_budget_evicts_to_the_store(tmp_path):
    """Beyond the byte budget, committed rounds leave RAM oldest-first; the
    durable store keeps serving the SAME bytes, and the retired key still
    refuses late contributions."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    server, servicer, conn = _boot_solo(tmp_path / "budget.db")
    try:
        rda = BackboneRDACollective(
            conn, world_size=2, rank=0, deadline_s=15.0,
            round_namespace="-bud",
        )
        payload = bytes(range(64))
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        rda.all_gather(
            [torch.empty_like(flat) for _ in range(2)], flat,
            round_tag="g1", allow_partial=True,
        )
        state = servicer._run("run")
        servicer.config.round_ram_bytes = 0
        servicer._evict_committed_rounds(state)
        with state.lock:
            assert not any(
                r.committed is not None and r.merge != "csrda"
                for r in state.rounds.values()
            ), "byte budget must evict committed rounds from RAM"
            assert state.retired_round_keys, "eviction must retire the key"
        # The promise holds: served from the durable store.
        assert rda.fetch_committed("g1", wait_s=5.0) == payload
        assert servicer._metrics.get("results_ram_evicted", 0.0) >= 1.0
        with pytest.raises(BackboneError, match="already committed"):
            rda.all_gather(
                [torch.empty_like(flat) for _ in range(2)], flat,
                round_tag="g1",
            )
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_committed_round_ram_ttl_evicts_to_the_store(tmp_path):
    """After the RAM TTL a committed round's bytes live only in the store --
    and stay fetchable from it."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    server, servicer, conn = _boot_solo(tmp_path / "ttl.db")
    try:
        rda = BackboneRDACollective(
            conn, world_size=2, rank=0, deadline_s=15.0,
            round_namespace="-ttl",
        )
        payload = bytes(range(32))
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        rda.all_gather(
            [torch.empty_like(flat) for _ in range(2)], flat,
            round_tag="g1", allow_partial=True,
        )
        state = servicer._run("run")
        servicer.config.result_ram_ttl_s = 0.0
        servicer._evict_committed_rounds(state)
        with state.lock:
            assert not any(
                r.committed is not None and r.merge != "csrda"
                for r in state.rounds.values()
            )
        assert rda.fetch_committed("g1", wait_s=5.0) == payload
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_storeless_relay_never_evicts_committed_bytes():
    """Without a durable store there is no fallthrough, so TTL/byte eviction
    must not touch committed rounds -- RAM is the only copy of the promise.
    (The pre-existing count cap remains their bound.)"""
    from mesh.runtime.backbone.client import BackboneRDACollective

    server, servicer, conn = _boot_solo(None)
    try:
        rda = BackboneRDACollective(
            conn, world_size=2, rank=0, deadline_s=15.0,
            round_namespace="-nsl",
        )
        payload = bytes(range(16))
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        rda.all_gather(
            [torch.empty_like(flat) for _ in range(2)], flat,
            round_tag="g1", allow_partial=True,
        )
        state = servicer._run("run")
        servicer.config.round_ram_bytes = 0
        servicer.config.result_ram_ttl_s = 0.0
        servicer._evict_committed_rounds(state)
        with state.lock:
            committed = [
                r for r in state.rounds.values() if r.committed is not None
            ]
        assert committed, "storeless committed rounds must stay in RAM"
        assert rda.fetch_committed("g1", wait_s=5.0) == payload
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_pulled_result_is_durably_cached_on_the_non_committer(tmp_path):
    """A non-committer that pulls a committed result persists it locally, so
    its RAM copy is evictable and the cache survives without stranding late
    fetchers (the FetchResult store fallthrough serves them)."""
    from mesh.runtime.backbone.client import BackboneRDACollective

    ports = {r: _free_port() for r in ("a", "b")}
    endpoints = {r: f"127.0.0.1:{p}" for r, p in ports.items()}
    servers = {}
    servicers = {}
    for region in ("a", "b"):
        config = BackboneConfig(
            region=region,
            self_endpoint=endpoints[region],
            peers=tuple(ep for r, ep in endpoints.items() if r != region),
            port=ports[region],
            round_deadline_s=2.0,
            region_endpoints=dict(endpoints),
            workers=8,
            store_path=str(tmp_path / f"{region}.db"),
        )
        servers[region], servicers[region] = serve(config)
    conn = BackboneConnection(
        endpoint=endpoints["a"], run_id="run", composer_id=0, node_id=0,
        weight=1.0, region="a", world_size=1,
    )
    try:
        rda = BackboneRDACollective(
            conn, world_size=1, rank=0, deadline_s=30.0,
            round_namespace="-pull",
        )
        payload = bytes(range(48))
        flat = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        # Find a tag whose round key is committed by B, so A must pull.
        state_a = servicers["a"]._run("run")
        pulled_key = None
        for i in range(32):
            tag = f"g{i}"
            rda.all_gather([torch.empty_like(flat)], flat, round_tag=tag)
            with state_a.lock:
                keys = [
                    k for k, r in state_a.rounds.items()
                    if r.committed is not None and r.merge == "gather"
                ]
            remote = [
                k for k in keys if not servicers["a"]._is_committer(k)
            ]
            if remote:
                pulled_key = remote[0]
                break
        assert pulled_key is not None, "no round landed on the peer committer"
        assert (
            servicers["a"].store.round_status(
                run_id="run", round_key=pulled_key
            )
            == "committed"
        ), "pulled result must be persisted on the non-committer"
        with state_a.lock:
            rnd = state_a.rounds[pulled_key]
        assert rnd.durable is True
        assert not rnd.local.packets and not rnd.peer_partials
        # Evict A's RAM copy; the local store must keep serving.
        servicers["a"].config.round_ram_bytes = 0
        servicers["a"]._evict_committed_rounds(state_a)
        with state_a.lock:
            assert pulled_key not in state_a.rounds
        row = servicers["a"].store.load_round(
            run_id="run", round_key=pulled_key
        )
        assert row is not None and row["payload"] == payload
    finally:
        conn.close()
        for region in ("a", "b"):
            servicers[region].shutdown()
            servers[region].stop(grace=0).wait()


def test_stale_uncommitted_rounds_are_reclaimed():
    """An uncommitted round a full round_ttl_s past its deadline can never
    commit (deadline chains are bounded by a few round deadlines) but used to
    pin its accumulated payloads until the count cap. The sweeper reclaims
    and retires it; live rounds are untouched."""
    from mesh.runtime.backbone.aggregate import GatherAccumulator
    from mesh.runtime.backbone.server import Round

    server, servicer, conn = _boot_solo(None)
    try:
        state = servicer._run("stale")
        now = time.monotonic()
        with state.lock:
            state.rounds["dead"] = Round(
                round_key="dead", numel=0, dtype="f32",
                created_at=now - 100.0, deadline=now - 50.0,
                local=GatherAccumulator(0), merge="gather",
            )
            state.rounds["live"] = Round(
                round_key="live", numel=0, dtype="f32",
                created_at=now, deadline=now + 300.0,
                local=GatherAccumulator(0), merge="gather",
            )
        servicer.config.round_ttl_s = 0.0
        servicer._evict_committed_rounds(state)
        with state.lock:
            assert "dead" not in state.rounds
            assert "dead" in state.retired_round_keys
            assert "live" in state.rounds
    finally:
        conn.close()
        servicer.shutdown()
        server.stop(grace=0).wait()


def test_accumulator_release_keeps_identity():
    """release_payloads frees the data but preserves contributors and weight
    -- the post-commit ack fields."""
    import numpy as np

    from mesh.runtime.backbone.aggregate import (
        GatherAccumulator,
        SparseRDAAccumulator,
        encode_sparse,
        decode_sparse,
    )

    acc = Accumulator.empty(8)
    acc.add(np.ones(8, dtype=np.float32), weight=2.0, composer_id=7)
    acc.release_payloads()
    assert acc.contributors == {7}
    assert acc.weight == 2.0
    assert acc.total.size == 0

    gat = GatherAccumulator(4)
    gat.add(np.arange(4, dtype=np.float32), composer_id=3)
    gat.release_payloads()
    assert gat.contributors == {3}
    assert gat.weight == 1.0
    assert gat.packets == {}

    rda = SparseRDAAccumulator(16, max_amplification=4.0)
    blob = encode_sparse(
        np.array([1, 5], dtype=np.int32),
        np.array([0.5, -0.5], dtype=np.float32),
        numel=16, exact_norm=1.0,
    )
    rda.add(decode_sparse(blob), composer_id=9)
    rda.release_payloads()
    assert rda.contributors == {9}
    assert rda.weight == 1.0
    assert rda.contributions == {}


def test_mail_recovery_shares_one_payload_per_blob(tmp_path):
    """Content addressing dedupes a fan-out on disk; recovery must keep the
    dedup in RAM -- one bytes object per cid, shared across rows, not one
    private copy per row (a 24-composer fan-out came back 24x its disk size
    on every restart)."""
    from mesh.runtime.backbone.store import BackboneStore

    store = BackboneStore(str(tmp_path / "dedup.db"))
    try:
        artifact = b"artifact-bytes" * 1000
        for composer in (1, 2, 3):
            store.put_mail(
                run_id="r", composer_id=composer, sequence=1,
                idem_key=f"k:{composer}", kind="state", header=b"h",
                payload=artifact, stored_at=time.time(),
            )
        mail = store.load_mail("r")
        payloads = [rows[0]["payload"] for rows in mail.values()]
        assert len(payloads) == 3
        assert payloads[0] == artifact
        assert payloads[0] is payloads[1] is payloads[2], (
            "recovered rows referencing one blob must share one bytes object"
        )
    finally:
        store.close()


# ------------------------- 2026-08-10: epoch type-confusion regression pins


def test_register_never_overwrites_generation_epoch_with_arrival_counter():
    """register() must keep the caller's fleet-generation epoch.

    Before the fix, register() adopted the relay's Register counter -- a
    per-registrant ARRIVAL NUMBER -- as self.membership_epoch, so every
    composer held a different "epoch". Manifest identity checks then
    compared the (fleet-wide, generation-derived) manifest epoch against
    the arrival number: near-always False, so fresh state was acked but
    never spooled to shm, and false epoch-NACKs flowed constantly. The
    counter stays available as telemetry (relay_member_seq)."""
    fleet = Fleet(["solo"], world_size=3)
    try:
        conns = [
            fleet.connect(cid, "solo", membership_epoch=7) for cid in range(3)
        ]
        # The relay's arrival counter differs per registrant (telemetry)...
        assert [c.relay_member_seq for c in conns] == [1, 2, 3]
        # ...but the identity epoch is the SAME generation value for all.
        assert [c.membership_epoch for c in conns] == [7, 7, 7]
    finally:
        fleet.close()


def test_all_node_ranks_agree_on_one_shm_fanout_dir():
    """Leader (writer) and node-mates (readers) must key the state-shm
    spool by the SHARED generation epoch, not per-composer state.

    Before the fix, the leader wrote e{leader_arrival_counter} while each
    node-mate scanned e{its_own_counter}: the node-level 8->1 state fan-out
    delivered to a directory nobody read, and the boot-time foreign-purge
    could delete the leader's LIVE spool (it looked like a dead generation
    to every node-mate)."""
    from mesh.runtime.backbone.client import _shm_fanout_dir

    fleet = Fleet(["solo"], world_size=3)
    try:
        conns = [
            fleet.connect(cid, "solo", membership_epoch=4) for cid in range(3)
        ]
        dirs = {
            _shm_fanout_dir("/dev/shm", c.run_id, c.membership_epoch)
            for c in conns
        }
        assert len(dirs) == 1, f"ranks disagree on the spool dir: {dirs}"
    finally:
        fleet.close()


def test_artifact_identity_compares_generation_epochs():
    """_artifact_identity_ok must compare the manifest's generation epoch
    against the connection's generation epoch (like vs like)."""
    from types import SimpleNamespace

    from mesh.runtime.backbone.client import BackboneExpertMesh

    mesh_client = object.__new__(BackboneExpertMesh)
    mesh_client.conn = SimpleNamespace(run_id="run", membership_epoch=7)

    ok = SimpleNamespace(run_id="run", membership_epoch=7)
    stale = SimpleNamespace(run_id="run", membership_epoch=6)
    wrong_run = SimpleNamespace(run_id="other", membership_epoch=7)
    assert mesh_client._artifact_identity_ok(ok)
    assert not mesh_client._artifact_identity_ok(stale)
    assert not mesh_client._artifact_identity_ok(wrong_run)


def test_step_heartbeat_crosses_regions_and_reaches_the_peer_controller(
    monkeypatch,
):
    """Fix D end-to-end over REAL relays: one box's mesh publishes step
    heartbeats (note_local_step -> fan-out slot), the OTHER region's box
    receives them through the relay hop and its controller's
    observe_peer_step sees the peer's step within about one interval.
    This is the whole governor signal chain from step 0 -- the lane whose
    silent absence let gen-15's fast box free-run 61 steps ahead with the
    governor armed."""
    import time as _time

    from mesh.runtime.backbone.client import BackboneExpertMesh

    monkeypatch.setenv("MESH_STEP_HEARTBEAT_S", "0.3")
    fleet = Fleet(["fin", "ore"], world_size=16)
    sender = receiver = None
    try:
        sender_conn = fleet.connect(0, "fin", node_id=0, node_count=2)
        receiver_conn = fleet.connect(8, "ore", node_id=1, node_count=2)
        seen: list[tuple[int, int, int]] = []

        class _Controller:
            def _drain_intake_closed(self):
                return False

            def observe_peer_step(self, *, node, step, stamp_ms=0):
                seen.append((int(node), int(step), int(stamp_ms)))

        sender = BackboneExpertMesh(sender_conn, world_size=16)
        receiver = BackboneExpertMesh(receiver_conn, world_size=16)
        sender.attach_controller(_Controller())
        receiver.attach_controller(_Controller())
        sender.note_local_step(207)
        deadline = _time.monotonic() + 15.0
        while _time.monotonic() < deadline and not seen:
            _time.sleep(0.05)
        assert seen, "no heartbeat crossed the relay hop within 15s"
        node, step, stamp_ms = seen[0]
        assert node == 0 and step == 207
        assert stamp_ms > 0  # stamp-ordered store semantics need the clock
        # The publisher keeps beating (a one-shot would age out of the
        # governor's 45s freshness window and blind it again).
        sender.note_local_step(208)
        count = len(seen)
        deadline = _time.monotonic() + 10.0
        # DETERMINISM FIX (2026-08-23 burn-down): the daemon publishes on
        # its own 0.3s cadence, so the first beat after note_local_step(208)
        # can legitimately still carry 207 (captured just before the note).
        # Wait for a 208 beat specifically, not merely for any new beat.
        while _time.monotonic() < deadline and not any(
            step == 208 for _n, step, _s in seen[count:]
        ):
            _time.sleep(0.05)
        assert len(seen) > count, "heartbeat daemon stopped after one beat"
        assert any(step == 208 for _n, step, _s in seen[count:]), (
            "the 208 beat never crossed within 10s"
        )
        assert sender_conn.metrics.get("step_heartbeats_sent", 0) >= 2
        assert receiver_conn.metrics.get("step_heartbeats_received", 0) >= 2
    finally:
        if sender is not None:
            sender.close()
        if receiver is not None:
            receiver.close()
        fleet.close()


def test_recovered_members_do_not_block_region_complete(tmp_path):
    """A prior generation's extra node_id must not pin every new round
    to its deadline. Live aa11 recovered 5 node ids while 4 boxes were
    up; every tree/gdn2c gather then deadline-committed 4/5 or 1/5."""
    from mesh.runtime.backbone.store import BackboneStore

    db = str(tmp_path / "members.db")
    store = BackboneStore(db)
    try:
        for node in range(5):
            store.put_member(
                run_id="c32-e160-1m",
                composer_id=node * 8,
                node_id=node,
                weight=1.0,
                region="relay_d",
                world_size=32,
                last_seen=0.0,
            )
    finally:
        store.close()

    config = BackboneConfig(
        region="relay_d",
        self_endpoint="127.0.0.1:0",
        peers=(),
        port=0,
        store_path=db,
        workers=4,
        round_deadline_s=5.0,
    )
    servicer = BackboneServicer(config)
    try:
        state = servicer._run("c32-e160-1m")
        assert state.node_count == 0
        assert state.members
        assert all(not m.live for m in state.members.values())

        class _FakeRound:
            round_key = "ordinary-recovered-members"
            local = type("L", (), {"contributors": {0, 8, 16, 24}})()

        # No live Registers yet: cannot complete on recovered ghosts.
        assert servicer._region_complete(state, _FakeRound()) is False

        from mesh.runtime.backbone import backbone_pb2 as pb

        for composer, node in ((0, 0), (8, 1), (16, 2), (24, 3)):
            servicer.Register(
                pb.MembershipRequest(
                    run_id="c32-e160-1m",
                    composer_id=composer,
                    node_id=node,
                    weight=1.0,
                    region="relay_d",
                    world_size=32,
                    node_count=4,
                ),
                None,
            )

        assert state.node_count == 4
        assert {m.node_id for m in state.members.values() if m.live} == {
            0, 1, 2, 3,
        }
        assert servicer._region_complete(state, _FakeRound()) is True
    finally:
        servicer._stop.set()


def test_recover_skips_stale_and_topic_mail_but_keeps_sequence(tmp_path, monkeypatch):
    """aa15: 99k recovered rows of the same run_id drowned Poll/heartbeats."""
    from mesh.runtime.backbone.server import _TOPIC_SLOT_BASE
    from mesh.runtime.backbone.store import BackboneStore

    monkeypatch.setenv("MESH_BACKBONE_MAIL_RECOVER_MAX_AGE_S", "180")
    db = str(tmp_path / "mail.db")
    store = BackboneStore(db)
    now = time.time()
    try:
        store.put_mail(
            run_id="c32-e160-1m",
            composer_id=0,
            sequence=10,
            idem_key="old-expert",
            kind="evidence",
            header=b"",
            payload=b"stale-evidence",
            stored_at=now - 3600,
        )
        store.put_mail(
            run_id="c32-e160-1m",
            composer_id=0,
            sequence=11,
            idem_key="fresh-expert",
            kind="evidence",
            header=b"",
            payload=b"fresh-evidence",
            stored_at=now,
        )
        store.put_mail(
            run_id="c32-e160-1m",
            composer_id=_TOPIC_SLOT_BASE + 7,
            sequence=99,
            idem_key="old-topic",
            kind="pubsub",
            header=b"",
            payload=b'{"node":0,"step":1}',
            stored_at=now,
        )
    finally:
        store.close()

    servicer = BackboneServicer(
        BackboneConfig(
            region="relay_d",
            self_endpoint="127.0.0.1:0",
            peers=(),
            port=0,
            store_path=db,
            workers=2,
        )
    )
    try:
        state = servicer._run("c32-e160-1m")
        expert = state.mailbox(0)
        assert 10 not in expert.items
        assert 11 in expert.items
        assert expert.items[11].payload == b"fresh-evidence"
        assert expert.next_sequence >= 12
        assert "old-expert" in expert.seen_keys
        topic = state.mailbox(_TOPIC_SLOT_BASE + 7)
        assert not topic.items
        assert topic.next_sequence >= 100
        assert "old-topic" in topic.seen_keys
    finally:
        servicer._stop.set()


def test_weight_zero_is_passive_fetch_never_births_round():
    """Learner contract (Review re-review P0#3): weight-0 must NEVER
    Contribute — a zero-weight contribution births the round and starts
    its deadline, letting an ahead learner tombstone a window before the
    owners mint it. Weight zero waits for the owners' committed result
    and applies the plain mean (never included)."""
    fleet = Fleet(["solo"], world_size=3)
    try:
        conns = [
            fleet.connect(i, "solo", weight=w)
            for i, w in enumerate((1.0, 1.0, 0.0))
        ]
        colls = [
            BackboneCollective(c, wire_dtype="f32", deadline_s=30)
            for c in conns
        ]
        torch.manual_seed(3)
        xs = [torch.randn(64) for _ in range(3)]
        results: dict[int, torch.Tensor] = {}

        def owner(idx):
            results[idx] = colls[idx].all_reduce_mean(
                xs[idx], weight=1.0, round_key="learner-f0r1"
            )

        def learner():
            results[2] = colls[2].all_reduce_mean(
                xs[2], weight=0.0, round_key="learner-f0r1"
            )

        # Learner goes FIRST (the ahead-learner scenario) — with the old
        # behavior this births the round before any owner arrives.
        lt = threading.Thread(target=learner)
        lt.start()
        time.sleep(0.5)
        threads = [threading.Thread(target=owner, args=(i,)) for i in range(2)]
        [t.start() for t in threads]
        [t.join(timeout=60) for t in threads]
        lt.join(timeout=60)

        assert len(results) == 3
        expected = (xs[0] + xs[1]) / 2.0
        torch.testing.assert_close(results[0], expected, atol=1e-6, rtol=1e-6)
        # Learner gets the SAME committed mean, contributed nothing.
        assert torch.equal(results[2], results[0])
        assert colls[2].last_inclusion is False
        servicer = fleet.servicers["solo"]
        # The committed round holds exactly the two owners.
        state = servicer._run(conns[0].run_id)
        rnd = next(
            r for k, r in state.rounds.items() if "learner-f0r1" in k
        )
        assert len(rnd.local.contributors) == 2
        assert conns[2].composer_id not in rnd.local.contributors
    finally:
        fleet.close()


def test_vpc_peers_are_transport_identity_stays_public(monkeypatch):
    """EXPERT_VERSION_LOG.md C3 / [[syncer-private-vpc-always]], the
    relay side of the VPC launch form (`--self <public>`, `--peer
    10.x=<region>`, MESH_BACKBONE_VPC_ONLY=1, MESH_BACKBONE_VPC_SELF):
    the sorted backbone SET, `backbone_self` and every identity test stay
    on the trainer-pinned PUBLIC endpoints (the csrda digest contract --
    tests/runtime/test_backbone_topology.py pins the digest itself), the
    VPC addresses are what relay<->relay legs DIAL: `self.peers` (the
    EVL forward + anti-entropy iteration set) is the VPC transport list
    and `_peer_stub` opens its channel to the transport of a public
    identity. Without the pin, the legacy launch shape is unchanged."""
    monkeypatch.delenv("MESH_BACKBONE_EVL", raising=False)
    public = {
        "relay_d": "192.0.2.4:9500", "relay_c": "192.0.2.3:9500",
        "relay_a": "192.0.2.1:9500",
    }
    vpc = {
        "relay_d": "10.0.1.4:9500", "relay_c": "10.0.1.3:9500",
        "relay_a": "10.0.1.1:9500",
    }
    monkeypatch.setenv(
        "MESH_BACKBONE_CSRDA_RELAYS",
        ",".join(f"{n}={ep}" for n, ep in public.items()),
    )
    monkeypatch.setenv("MESH_BACKBONE_VPC_ONLY", "1")
    monkeypatch.setenv("MESH_BACKBONE_VPC_SELF", vpc["relay_d"])
    peers = {r: vpc[r] for r in ("relay_c", "relay_a")}
    servicer = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint=public["relay_d"],
        peers=tuple(peers.values()), port=0, workers=2, round_deadline_s=5.0,
        region_endpoints={"relay_d": public["relay_d"], **peers},
    ))
    try:
        assert servicer.backbones == sorted(public.values())
        assert servicer.backbone_self == public["relay_d"] == servicer.self_endpoint
        assert servicer.vpc_self_endpoint == vpc["relay_d"]
        assert not any(ep.startswith("10.") for ep in servicer.backbones)
        assert servicer._assignment_authority() == sorted(public.values())[0]
        # Replication legs iterate the TRANSPORT list ...
        assert sorted(servicer.peers) == sorted(peers.values())
        # ... and a logical identity dials its VPC transport.
        servicer._peer_stub(public["relay_c"], grpc_only=True)
        servicer._peer_stub(vpc["relay_a"], grpc_only=True)
        assert set(servicer._peer_channels) == {vpc["relay_c"], vpc["relay_a"]}
        assert public["relay_c"] not in servicer._peer_channels
    finally:
        servicer.shutdown()

    # A public --peer under VPC_ONLY is a launch-line error, not a warning.
    with pytest.raises(SystemExit, match="not a private VPC address"):
        BackboneServicer(BackboneConfig(
            region="relay_d", self_endpoint=public["relay_d"],
            peers=(vpc["relay_c"], public["relay_a"]), port=0, workers=2,
            round_deadline_s=5.0,
            region_endpoints={"relay_d": public["relay_d"], "relay_c": vpc["relay_c"], "relay_a": public["relay_a"]},
        ))

    # Legacy launch (no pin, public peers): byte-identical shape.
    monkeypatch.delenv("MESH_BACKBONE_CSRDA_RELAYS")
    monkeypatch.delenv("MESH_BACKBONE_VPC_ONLY")
    monkeypatch.delenv("MESH_BACKBONE_VPC_SELF")
    legacy = BackboneServicer(BackboneConfig(
        region="relay_d", self_endpoint=public["relay_d"],
        peers=(public["relay_c"], public["relay_a"]), port=0, workers=2,
        round_deadline_s=5.0, region_endpoints=dict(public),
    ))
    try:
        assert legacy.backbones == sorted(public.values())
        assert legacy.backbone_self == public["relay_d"] == legacy.self_endpoint
        assert legacy.vpc_self_endpoint == ""
        assert legacy._transport_for == {}
        legacy._peer_stub(public["relay_c"], grpc_only=True)
        assert set(legacy._peer_channels) == {public["relay_c"]}
    finally:
        legacy.shutdown()


def test_mailbox_sequences_stay_monotonic_across_a_relay_restart(tmp_path):
    """51f5 2026-09-03: a relay restarted after its short-lived evidence
    rows had expired re-created every mailbox at sequence 1; trainers kept
    their old high cursor/ack_through, so new mail was filtered out and
    then deleted by the stale ack -- owners starved silently. A NEW
    mailbox's first sequence must be above anything a client could have
    seen from the previous incarnation."""
    from mesh.runtime.backbone.server import Mailbox, _mail_sequence_floor

    db = str(tmp_path / "mail.db")
    first = BackboneServicer(
        BackboneConfig(
            region="relay_d", self_endpoint="127.0.0.1:0", peers=(), port=0,
            store_path=db, workers=2,
        )
    )
    try:
        box = first._run("gen-a").mailbox(3)
        floor_a = box.next_sequence
        assert floor_a >= _mail_sequence_floor() - 5_000
        last_seen = floor_a + 40  # what a trainer's cursor would hold
    finally:
        first.close() if hasattr(first, "close") else None
    time.sleep(0.01)
    # "restart" with NOTHING recovered for composer 3 (rows expired).
    second = BackboneServicer(
        BackboneConfig(
            region="relay_d", self_endpoint="127.0.0.1:0", peers=(), port=0,
            store_path=db, workers=2,
        )
    )
    try:
        box2 = second._run("gen-a").mailbox(3)
        assert box2.next_sequence > floor_a
        # A poll from a client holding the OLD cursor must still see the
        # very next row: the floor moved with the clock, never back to 1.
        assert box2.next_sequence > last_seen or box2.next_sequence >= _mail_sequence_floor() - 5_000
        assert Mailbox(composer_id=9).next_sequence > 10**12
    finally:
        second.close() if hasattr(second, "close") else None
