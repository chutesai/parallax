"""Failing-first regression tests for graceful heads-publish drain on relay resign
and peer-sidecar recovery of missing snapshot/current predecessor blobs.

Prevents the multi-host rolling-upgrade failure where resign_and_drain() releases
the services/heads election while _publish_once() is between import_snapshot()
(which already committed snapshot/current to etcd) and publish() (which writes
head_delivery), stranding the successor heads leader in
RETRY_UNAVAILABLE: previous vectors unavailable until HEAD_STALE.
"""
from __future__ import annotations

from contextlib import nullcontext
import threading
import time
import unittest

from mesh.control import schema as S
from mesh.wire import cbor, ids
from mesh.runtime.backbone.dyn_relay.runtime import RelayRuntime


class _FakeDrain:
    def start_draining(self) -> None:
        pass

    def wait_local(self, _deadline: float) -> int:
        return 0

    def wait_all(self, _deadline: float) -> int:
        return 0

    def wait(self, *, deadline: float) -> int:
        return 0


class _FakeStore:
    def __init__(self, rows: dict[str, bytes] | None = None) -> None:
        self._rows = dict(rows or {})

    def request_cancellation(self, _ev):
        return nullcontext()

    def request_deadline(self, _dl):
        return nullcontext()

    def get(self, key: str):
        raw = self._rows.get(key)
        if raw is None:
            return None, 1
        return type("_Row", (), {"value": raw})(), 1


class _FakeElection:
    def __init__(self, service: str, events: list) -> None:
        self.service = service
        self._events = events

    def release(self, _lead):
        self._events.append(("release", self.service))
        return type("_Out", (), {"ok": True})()


class _FakeSink:
    def __init__(self) -> None:
        self.blobs: dict[bytes, bytes] = {}

    def required_get(self, cid: bytes) -> bytes | None:
        return self.blobs.get(cid)

    def put(self, cid: bytes, raw: bytes) -> None:
        self.blobs[cid] = raw


class TestRelayResignHeadPublishDrain(unittest.TestCase):
    def test_resign_and_drain_waits_for_inflight_head_publish(self) -> None:
        rt = RelayRuntime.__new__(RelayRuntime)
        events: list = []
        rt._draining = threading.Event()
        rt._stop = threading.Event()
        rt._lock = threading.Lock()
        rt._head_publish_lock = threading.Lock()
        rt._grant_drain = _FakeDrain()
        rt._rpc_drain = _FakeDrain()
        rt._heartbeat_queue = type("_Q", (), {"fail_pending": lambda self, _s: None})()
        rt.store = _FakeStore()
        rt.composition = None
        rt.members_service = None
        lead_heads = object()
        lead_members = object()
        rt.leaders = {
            ("members", "members"): lead_members,
            ("services", "heads"): lead_heads,
        }
        rt.elections = {
            ("members", "members"): _FakeElection("members", events),
            ("services", "heads"): _FakeElection("heads", events),
        }

        entered = threading.Event()

        def _fake_publish():
            with rt._head_publish_lock:
                entered.set()
                time.sleep(0.25)
                events.append("publish_done")

        t = threading.Thread(target=_fake_publish, daemon=True)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))

        rt.resign_and_drain(timeout_s=2.0)
        t.join(timeout=2.0)

        self.assertIn("publish_done", events)
        self.assertIn(("release", "heads"), events)
        self.assertLess(
            events.index("publish_done"),
            events.index(("release", "heads")),
            f"services/heads released before in-flight _publish_once finished: {events}",
        )

    def test_publish_once_returns_immediately_when_draining(self) -> None:
        rt = RelayRuntime.__new__(RelayRuntime)
        rt._draining = threading.Event()
        rt._draining.set()
        rt._stop = threading.Event()
        called = {"signer": False}

        def _fail_signer():
            called["signer"] = True
            raise AssertionError("_assert_signer must not run while draining")

        rt._assert_signer = _fail_signer
        rt._publish_once(object())
        self.assertFalse(called["signer"])

    def test_ensure_previous_snapshot_blobs_fetches_and_verifies_from_sidecar(self) -> None:
        snap_raw = cbor.encode([{"k": "snap"}])
        svec_raw = cbor.encode([{"k": "svec"}])
        dvec_raw = cbor.encode([{"k": "dvec"}])
        snap_cid = ids.cid(snap_raw)
        svec_cid = ids.cid(svec_raw)
        dvec_cid = ids.cid(dvec_raw)
        cur_index = S.SNAPSHOT_INDEX.encode(
            {
                "v": 1,
                "term": 7,
                "snapshot_cid": snap_cid,
                "snapshot_count": 1,
                "validation_chunk_receipts": ids.cid(cbor.encode([])),
                "source_vector_cid": svec_cid,
                "source_vector_digest": ids.sha256(svec_raw),
                "dependency_vector_cid": dvec_cid,
                "coherent_policy_generation": 1,
            }
        )

        part = S.Partition("a" * 32, "services")
        rt = RelayRuntime.__new__(RelayRuntime)
        rt.services_partition = part
        rt.store = _FakeStore({part.key("snapshot/current"): cur_index})
        rt.sink = _FakeSink()
        # Simulate corrupted bytes returned for dvec_cid (must be rejected, not stored)
        remote = {snap_cid: snap_raw, svec_cid: svec_raw, dvec_cid: b"corrupted"}

        class _Client:
            def fetch_blob(self, cid: bytes, *, deadline: float) -> bytes:
                return remote[cid]

        rt.sidecar = type("_SC", (), {"client": _Client()})()

        fetched = rt._ensure_previous_snapshot_blobs(timeout_s=2.0)
        self.assertEqual(fetched, 2)
        self.assertEqual(rt.sink.required_get(snap_cid), snap_raw)
        self.assertEqual(rt.sink.required_get(svec_cid), svec_raw)
        self.assertIsNone(rt.sink.required_get(dvec_cid))

    def test_normal_import_snapshot_makes_zero_extra_store_reads(self) -> None:
        from mesh.wire.status import DynStatus as D

        class _CountingStore(_FakeStore):
            def __init__(self):
                super().__init__()
                self.get_calls: list[str] = []

            def get(self, key: str):
                self.get_calls.append(key)
                return super().get(key)

        class _OkPublisher:
            def __init__(self):
                self.calls = 0

            def import_snapshot(self, exp, *, guard, inputs):
                self.calls += 1
                return type("_Out", (), {"ok": True, "status": D.OK, "detail": ""})()

        part = S.Partition("a" * 32, "services")
        rt = RelayRuntime.__new__(RelayRuntime)
        rt.services_partition = part
        rt.store = _CountingStore()
        rt.sink = _FakeSink()
        rt.sidecar = type("_SC", (), {"client": object()})()
        rt._publisher = _OkPublisher()

        out = rt._import_snapshot_with_blob_recovery(object(), guard=object(), inputs=object())
        self.assertTrue(out.ok)
        self.assertEqual(rt._publisher.calls, 1)
        self.assertEqual(rt.store.get_calls, [], "normal head publish must not read snapshot/current")

    def test_missing_previous_blobs_triggers_recovery_and_single_retry(self) -> None:
        from mesh.wire.status import DynStatus as D

        snap_raw = cbor.encode([{"k": "snap"}])
        svec_raw = cbor.encode([{"k": "svec"}])
        dvec_raw = cbor.encode([{"k": "dvec"}])
        snap_cid, svec_cid, dvec_cid = ids.cid(snap_raw), ids.cid(svec_raw), ids.cid(dvec_raw)
        cur_index = S.SNAPSHOT_INDEX.encode(
            {
                "v": 1,
                "term": 7,
                "snapshot_cid": snap_cid,
                "snapshot_count": 1,
                "validation_chunk_receipts": ids.cid(cbor.encode([])),
                "source_vector_cid": svec_cid,
                "source_vector_digest": ids.sha256(svec_raw),
                "dependency_vector_cid": dvec_cid,
                "coherent_policy_generation": 1,
            }
        )
        part = S.Partition("a" * 32, "services")
        rt = RelayRuntime.__new__(RelayRuntime)
        rt.services_partition = part
        rt.store = _FakeStore({part.key("snapshot/current"): cur_index})
        rt.sink = _FakeSink()
        remote = {snap_cid: snap_raw, svec_cid: svec_raw, dvec_cid: dvec_raw}
        rt.sidecar = type("_SC", (), {"client": type("_C", (), {"fetch_blob": lambda self, cid, *, deadline: remote[cid]})()})()

        class _RecoveringPublisher:
            def __init__(self):
                self.calls = 0

            def import_snapshot(self, exp, *, guard, inputs):
                self.calls += 1
                if self.calls == 1:
                    return type("_Out", (), {"ok": False, "status": D.RETRY_UNAVAILABLE, "detail": "previous vectors unavailable"})()
                return type("_Out", (), {"ok": True, "status": D.OK, "detail": ""})()

        rt._publisher = _RecoveringPublisher()
        out = rt._import_snapshot_with_blob_recovery(object(), guard=object(), inputs=object())
        self.assertTrue(out.ok)
        self.assertEqual(rt._publisher.calls, 2)
        self.assertEqual(rt.sink.required_get(svec_cid), svec_raw)


if __name__ == "__main__":
    unittest.main()
