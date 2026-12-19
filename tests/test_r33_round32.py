"""r33 round 32 (Review round-31 findings): terminal outcomes survive the sizeable allocations that
follow an ownership change -- transport displacement drain, publisher completion accounting and the
receiver's post-install telemetry."""
import threading
import time

import pytest

from mesh.runtime import async_expert_state as aes
from mesh.runtime.async_expert_state import (
    AsyncExpertStatePublisher,
    AsyncExpertStateReceiver,
    DoubleBufferedExpertState,
    ExpertStateKey,
    StepByteTokenBucket,
)
from tests.runtime.test_async_expert_state import _artifact, _poll_until_complete


def test_displacement_and_watchdog_reports_survive_report_allocation_failure_and_deliver_once(monkeypatch):
    from mesh.runtime import deferred_transport as dt
    monkeypatch.setenv("MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S", "0")
    transport = dt.DeferredTransport(channel="r32-test", max_pending=8, max_workers=1)
    release = threading.Event()
    try:
        for n in range(3):   # three in-flight tasks past every watchdog threshold
            transport.submit(key=f"wedged-{n}", source_step=1, source_epoch=0, deadline_step=2, payload_bytes=1,
                             fn=lambda: release.wait(30))
        time.sleep(0.01)
        transport._displaced.append(("victim", TimeoutError("owner prepare reservation")))
        calls = {"n": 0}
        real_timeout = TimeoutError

        class _FlakyTimeout(real_timeout):
            def __init__(self, *a):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise MemoryError("report allocation")
                super().__init__(*a)

        dt.__dict__["TimeoutError"] = _FlakyTimeout      # the watchdog's per-victim report allocation
        try:
            with pytest.raises(MemoryError):
                transport.poll(completed_step=500)
        finally:
            dt.__dict__.pop("TimeoutError", None)
        assert [k for k, _e in transport._displaced] == ["victim"]          # displacement still owned
        assert sorted(transport._pending) == ["wedged-0", "wedged-1", "wedged-2"]   # victims still pending
        _ready, failed = transport.poll(completed_step=501)
        assert sorted(k for k, _e in failed) == ["victim", "wedged-0", "wedged-1", "wedged-2"]   # each once
        assert not transport._displaced and not transport._pending
        _ready, failed = transport.poll(completed_step=502)
        assert failed == []                                                  # never twice
    finally:
        release.set()
        transport.close()


def test_publisher_completion_never_serializes_after_the_inflight_pop(monkeypatch):
    sent = []

    def send(artifact):
        sent.append(artifact)
        return "ok"

    bucket = StepByteTokenBucket(refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20, initially_full=True)
    publisher = AsyncExpertStatePublisher(send=send, bucket=bucket, max_chunk_bytes=1 << 20)
    try:
        artifact = _artifact()
        expected = aes._queue_account_bytes(artifact)
        assert publisher.enqueue(artifact, priority=1.0, deadline_step=20)
        publisher.poll(completed_step=0)
        # after enqueue every byte count is cached on the queue item: serialization is never asked again
        # (admission, submit, completion accounting all read the cache)
        monkeypatch.setattr(aes, "_queue_account_bytes", lambda _a: (_ for _ in ()).throw(MemoryError("serialize")))
        monkeypatch.setattr(aes.ExpertStateArtifact, "wire_bytes",
                            property(lambda self: (_ for _ in ()).throw(MemoryError("serialize"))))
        completed, failed = _poll_until_complete(publisher, 1)
        assert not failed and [c.artifact for c in completed] == [artifact]
        assert sent == [artifact]
        assert publisher.metrics()["completed_bytes"] == float(expected)
        assert publisher._queued_bytes == 0
    finally:
        publisher.close()


def test_receiver_install_is_delivered_when_post_install_telemetry_fails(monkeypatch):
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"old"}, versions={key: 0}, checksums={key: "sum-0"})
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload, apply=bank.apply,
    )
    try:
        artifact = _artifact(key=key)
        assert receiver.stage(artifact)
        for step in (10, 11):
            for _ in range(20):
                assert receiver.poll(completed_step=step) == ()
                time.sleep(0.001)
        monkeypatch.setattr(receiver, "_record_poll_service",
                            lambda *_a, **_k: (_ for _ in ()).throw(MemoryError("active-version copy")))
        activated = ()
        for _ in range(200):
            activated = receiver.poll(completed_step=12)
            if activated:
                break
            time.sleep(0.001)
        assert tuple(activated) == (artifact.manifest,)                 # the committed install is delivered
        assert bank.read(key) == b"next" and bank.versions[key] == 1
        assert receiver.metrics()["poll_service_record_failures"] == 1.0
        assert receiver.poll(completed_step=13) == ()                    # never re-installed / re-delivered
    finally:
        receiver.close()
