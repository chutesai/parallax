from __future__ import annotations

import os
import threading
import time

from mesh.runtime.deferred_transport import DeferredTransport, DeferredTransportSet


def test_poll_never_waits_for_inflight_task() -> None:
    release = threading.Event()
    done = threading.Event()

    def work() -> int:
        release.wait()
        done.set()
        return 7

    channel: DeferredTransport[int] = DeferredTransport("backbone")
    assert channel.submit(
        key="fragment-0",
        source_step=24,
        source_epoch=1,
        deadline_step=48,
        payload_bytes=17,
        fn=work,
    )

    ready, failed = channel.poll(completed_step=25)
    assert ready == []
    assert failed == []
    assert channel.pending_count == 1

    release.set()
    assert done.wait(timeout=1)
    ready, failed = channel.poll(completed_step=26)
    assert failed == []
    assert len(ready) == 1
    assert ready[0].value == 7
    assert ready[0].source_epoch == 1
    assert ready[0].payload_bytes == 17
    channel.close()


def test_queue_and_epoch_fail_closed() -> None:
    release = threading.Event()
    done = threading.Event()

    def work() -> int:
        release.wait()
        done.set()
        return 1

    channel: DeferredTransport[int] = DeferredTransport("surrogate", max_pending=1)
    assert channel.submit(
        key="wave-1",
        source_step=10,
        source_epoch=3,
        deadline_step=11,
        payload_bytes=100,
        fn=work,
        metadata={"latent_version": 3},
    )
    assert not channel.submit(
        key="wave-2",
        source_step=10,
        source_epoch=3,
        deadline_step=11,
        payload_bytes=100,
        fn=lambda: 2,
    )
    channel.poll(completed_step=12)
    release.set()
    assert done.wait(timeout=1)
    ready, failed = channel.poll(
        completed_step=13,
        valid_epoch=lambda epoch, _metadata: epoch == 4,
    )
    assert ready == []
    assert failed == []
    metrics = channel.metrics()
    assert metrics["queue_rejected"] == 1
    assert metrics["deadline_misses"] == 1
    assert metrics["stale_rejected"] == 1
    channel.close()


def test_transport_set_namespaces_metrics() -> None:
    channels = DeferredTransportSet()
    channels.add(DeferredTransport("router"))
    channels.add(DeferredTransport("latent"))
    metrics = channels.metrics()
    assert metrics["async_router_pending"] == 0
    assert metrics["async_latent_pending"] == 0
    channels.close()


def test_worker_pool_runs_exchanges_concurrently():
    """Integration r3 #3: the single-worker default serialized every
    fragment through one WAN exchange. With a pool, two slow tasks overlap
    — wall time ~1 service, not 2."""
    import threading
    import time

    from mesh.runtime.deferred_transport import DeferredTransport

    transport = DeferredTransport("pool-test", max_pending=4, max_workers=4)
    gate = threading.Barrier(2, timeout=5)

    def slow():
        gate.wait()  # both must be RUNNING simultaneously to pass
        time.sleep(0.05)
        return 1

    for key in ("a", "b"):
        assert transport.submit(
            key=key, source_step=1, source_epoch=0, deadline_step=99,
            payload_bytes=0, fn=slow,
        )
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not transport.all_pending_done():
        time.sleep(0.01)
    assert transport.all_pending_done()
    metrics = transport.metrics()
    assert metrics["submitted"] == 2.0
    transport.close()


def test_cancel_frees_keys_and_counts():
    """Barrier-timeout recovery (r3 #3): cancel drops tracking AND frees
    the key so the same fragment can resubmit immediately — the old
    drop-tracking-only path wedged keys behind duplicate rejection."""
    import threading
    import time

    from mesh.runtime.deferred_transport import DeferredTransport

    transport = DeferredTransport("cancel-test", max_pending=2, max_workers=1)
    release = threading.Event()

    def blocked():
        release.wait(timeout=10)
        return 1

    assert transport.submit(
        key="frag0", source_step=1, source_epoch=0, deadline_step=99,
        payload_bytes=0, fn=blocked,
    )
    # occupies the single worker; second stays QUEUED
    assert transport.submit(
        key="frag1", source_step=1, source_epoch=0, deadline_step=99,
        payload_bytes=0, fn=blocked,
    )
    # duplicate rejected while pending (the wedge the fix removes)
    assert not transport.submit(
        key="frag0", source_step=2, source_epoch=0, deadline_step=99,
        payload_bytes=0, fn=blocked,
    )
    cancelled = transport.cancel()
    assert cancelled == 2
    assert transport.pending_count == 0
    assert transport.metrics()["cancelled"] == 2.0
    # the SAME keys are immediately resubmittable
    release.set()
    assert transport.submit(
        key="frag0", source_step=3, source_epoch=0, deadline_step=99,
        payload_bytes=0, fn=lambda: 2,
    )
    transport.close()


def test_overdue_task_is_force_failed_and_key_freed() -> None:
    """af06 f6 wedge (2026-08-27): a worker stuck in an unbounded wait —
    no failure, no completion — held its fragment pipeline pending for
    ~50 min while its rounds were never-born fleet-wide. A task past
    deadline + one deadline-window must surface as FAILED (freeing the
    key so the caller's teardown/rearm path runs); the zombie's eventual
    result is rejected by the re-arm generation.

    The wall floor is zeroed here: this test exercises the step-overdue
    arithmetic; the wall-time gate has its own test below."""
    import threading

    os.environ["MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S"] = "0"
    gate = threading.Event()
    transport: DeferredTransport[str] = DeferredTransport(
        "test", max_pending=2, max_workers=1
    )
    try:
        assert transport.submit(
            key="wedge",
            source_step=0,
            source_epoch=0,
            deadline_step=10,
            payload_bytes=1,
            fn=lambda: (gate.wait(30), "late")[1],
        )
        ready, failed = transport.poll(completed_step=11)
        assert not ready and not failed  # past deadline: reported, not killed
        assert transport.metrics()["deadline_misses"] == 1.0
        ready, failed = transport.poll(completed_step=50)
        assert not ready
        assert len(failed) == 1 and failed[0][0] == "wedge"
        assert isinstance(failed[0][1], TimeoutError)
        assert transport.metrics()["force_failed"] == 1.0
        # Key freed: the same key resubmits immediately.
        assert transport.submit(
            key="wedge", source_step=50, source_epoch=1, deadline_step=90,
            payload_bytes=1, fn=lambda: "fresh",
        )
    finally:
        gate.set()
        transport.close(drain=False)
        os.environ.pop("MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S", None)


def test_step_jump_alone_never_force_fails_wall_young_task() -> None:
    """test_prereduce_worker regression (2026-08-27): the af06 wedge was
    ~50 wall-minutes of silence; step arithmetic is only its proxy. Under
    a step JUMP (resume, harness time travel) a milliseconds-old healthy
    in-flight worker looked thousands of steps overdue, was force-failed,
    its result discarded — and its side effects (a prereduce cohort claim)
    wedged the lane until claim TTL. Overdue must hold in steps AND wall
    time (MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S, default 300s)."""
    import threading

    gate = threading.Event()
    transport: DeferredTransport[str] = DeferredTransport(
        "test", max_pending=2, max_workers=1
    )
    try:
        assert transport.submit(
            key="young",
            source_step=20,
            source_epoch=0,
            deadline_step=276,
            payload_bytes=1,
            fn=lambda: (gate.wait(30), "alive")[1],
        )
        # Teleport 50k steps: overdue by step arithmetic, ms-old by wall.
        ready, failed = transport.poll(completed_step=50_001)
        assert not failed, f"wall-young task force-failed: {failed}"
        assert transport.metrics().get("force_failed", 0.0) == 0.0
        # The worker completes and its result is COLLECTED, not discarded.
        gate.set()
        deadline = time.monotonic() + 5.0
        collected: list = []
        while time.monotonic() < deadline and not collected:
            ready, failed = transport.poll(completed_step=50_002)
            assert not failed
            collected.extend(ready)
            time.sleep(0.01)
        assert [r.value for r in collected] == ["alive"]
    finally:
        gate.set()
        transport.close(drain=False)


def test_completed_task_is_never_force_failed() -> None:
    """A DONE future parked across a step jump is a real result awaiting
    collection, not a wedge — force-failing it would discard the value."""
    os.environ["MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S"] = "0"
    try:
        transport: DeferredTransport[str] = DeferredTransport(
            "test", max_pending=2, max_workers=1
        )
        assert transport.submit(
            key="done-parked", source_step=0, source_epoch=0,
            deadline_step=10, payload_bytes=1, fn=lambda: "kept",
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not transport.all_pending_done():
            time.sleep(0.01)
        assert transport.all_pending_done()
        ready, failed = transport.poll(completed_step=50_000)
        assert not failed
        assert [r.value for r in ready] == ["kept"]
        transport.close(drain=False)
    finally:
        os.environ.pop("MESH_DEFERRED_FORCE_FAIL_MIN_WALL_S", None)


def test_no_deadline_task_is_never_force_failed() -> None:
    """af10 regression: the spb state-repair lane submits deadline_step=0
    ("no deadline"); the first force-fail deploy treated that as a real
    deadline and murdered every repair task 32 steps after boot."""
    import threading

    gate = threading.Event()
    transport: DeferredTransport[str] = DeferredTransport(
        "test", max_pending=2, max_workers=1
    )
    try:
        assert transport.submit(
            key="repair", source_step=0, source_epoch=0, deadline_step=0,
            payload_bytes=1, fn=lambda: (gate.wait(5), "done")[1],
        )
        ready, failed = transport.poll(completed_step=5000)
        assert not failed, f"no-deadline task force-failed: {failed}"
        assert transport.metrics().get("force_failed", 0.0) == 0.0
        gate.set()
    finally:
        gate.set()
        transport.close(drain=False)
