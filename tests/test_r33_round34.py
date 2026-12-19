"""r33 round 34 (Review round-33 findings): committed cohort installs keep their notifications; retained
rollbacks are a list with key locking and quiescence accounting; transport poll never consumes a
superseded task generation."""
import threading
import time

import pytest

from mesh.runtime import deferred_transport as dt
from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    CommittedInstallError,
    DoubleBufferedExpertState,
    ExpertStateKey,
)
from tests.runtime.test_async_expert_state import _artifact

A = ExpertStateKey(0, 3)
B = ExpertStateKey(0, 4)


def _bank():
    return DoubleBufferedExpertState({A: b"old", B: b"old"}, versions={A: 0, B: 0},
                                     checksums={A: "sum-0", B: "sum-0"})


def _collect(receiver, step, want, n=300):
    seen = []
    for _ in range(n):
        seen.extend(receiver.poll(completed_step=step))
        if len(seen) >= want:
            break
        time.sleep(0.001)
    return seen


@pytest.mark.parametrize("split", ["0", "1"])
def test_committed_cohort_error_returns_every_committed_manifest_exactly_once(monkeypatch, split):
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", split)
    bank = _bank()

    def apply_many(batch):
        for prepared in batch:
            bank.apply(prepared)
        raise CommittedInstallError("post-commit bookkeeping failed")

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply, apply_many=apply_many)
    try:
        receiver.poll(completed_step=100)
        a = _artifact(key=A, source=100, activation=104, payload=b"one")
        b = _artifact(key=B, source=100, activation=104, payload=b"two")
        assert receiver.stage(a) and receiver.stage(b)
        seen = _collect(receiver, 104, 2)
        assert sorted(m.key for m in seen) == [A, B] and len(seen) == 2          # each once
        assert (receiver.active_versions[A], receiver.active_versions[B]) == (1, 1)
        assert bank.read(A) == b"one" and bank.read(B) == b"two"
        assert receiver._rollback_obligations == []
        assert receiver.metrics()["rollback_pending"] == 0.0
        assert receiver.poll(completed_step=105) == ()                          # never twice
    finally:
        receiver.close()


def test_repeated_rollback_failures_lock_the_key_and_never_replace_the_obligation(monkeypatch):
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    bank = _bank()
    fail = {(B, 1), (A, 2)}

    def apply(prepared):
        m = prepared.artifact.manifest
        if (m.key, m.new_version) in fail:
            raise RuntimeError(f"device apply failed {m.key} v{m.new_version}")
        bank.apply(prepared)

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=apply)
    try:
        real = receiver._rollback_failed_applies
        state = {"fail": True, "calls": 0}

        def flaky(*args, **kwargs):
            state["calls"] += 1
            if state["fail"]:                                   # every attempt fails until released
                raise MemoryError("rollback allocation")
            return real(*args, **kwargs)

        monkeypatch.setattr(receiver, "_rollback_failed_applies", flaky)
        a1 = _artifact(key=A, payload=b"a1")
        b1 = _artifact(key=B, payload=b"b1")
        assert receiver.stage(a1) and receiver.stage(b1)
        for step in (10, 11):
            for _ in range(20):
                assert receiver.poll(completed_step=step) == ()
                time.sleep(0.001)
        seen = _collect(receiver, 12, 1)
        assert [m.key for m in seen] == [A]                                    # A delivered, B rolled back (owed)
        assert len(receiver._rollback_obligations) == 1 and receiver._applying == 0
        assert receiver.metrics()["rollback_pending"] == 1.0                   # pending work for quiescence
        # fresh work while the rollback is owed: B's claimed version 1 admits a chained successor ...
        b2 = _artifact(key=B, base=1, new=2, source=12, activation=14, payload=b"b2")
        assert receiver.stage(b2)
        # ... and A's next install fails too -> a SECOND obligation, the first is not replaced
        a2 = _artifact(key=A, base=1, new=2, source=12, activation=14, payload=b"a2")
        assert receiver.stage(a2)
        seen = _collect(receiver, 14, 1, n=100)
        assert seen == []                                                      # B locked (never selected), A2 failed
        assert len(receiver._rollback_obligations) == 2
        assert receiver.metrics()["rollback_pending"] == 2.0                   # 2 -> 1 -> 0 below
        assert receiver._rollback_locked(A) and receiver._rollback_locked(B)
        assert bank.versions[B] == 0 and bank.read(B) == b"old"                # B never installed at 2
        assert state["calls"] >= 2
        first_log = receiver._rollback_obligations[0][0]
        state["fail"] = False
        order = []
        real2 = receiver._rollback_failed_applies

        def recording(log, error, start=0):
            order.append(log is first_log)
            return real2(log, error, start=start)

        monkeypatch.setattr(receiver, "_rollback_failed_applies", recording)
        counts = []
        for _ in range(10):                                                    # both rollbacks complete in order
            receiver.poll(completed_step=15)
            counts.append(receiver.metrics()["rollback_pending"])
            if not receiver._rollback_obligations:
                break
        assert order[:2] == [True, False]                                      # FIFO: the older obligation first
        assert counts[-1] == 0.0 and all(c <= 2.0 for c in counts)
        assert receiver._rollback_obligations == []
        assert receiver.active_versions[A] == 1 and receiver.active_versions[B] == 0
        assert bank.read(A) == b"a1"
        assert {A, B} <= set(receiver._repair_required)
        assert receiver.metrics()["rollback_pending"] == 0.0
    finally:
        receiver.close()


def _submit(transport, key, fn, **kw):
    assert transport.submit(key=key, source_step=1, source_epoch=0, deadline_step=100, payload_bytes=1, fn=fn, **kw)


def test_transport_poll_skips_a_superseded_generation_on_the_ready_path(monkeypatch):
    transport = dt.DeferredTransport(channel="r34-ready", max_pending=4, max_workers=2)
    try:
        _submit(transport, "K", lambda: "old")
        for _ in range(200):
            if transport._pending["K"].future.done():
                break
            time.sleep(0.001)
        real = dt.DeferredResult
        hooked = {"done": False}

        def hook(**kwargs):
            if kwargs.get("key") == "K" and not hooked["done"]:
                hooked["done"] = True                    # between the snapshot and the pop: cancel + resubmit K
                assert transport.cancel(["K"]) == 1
                _submit(transport, "K", lambda: "new")
            return real(**kwargs)

        monkeypatch.setattr(dt, "DeferredResult", hook)
        ready, failed = transport.poll(completed_step=2)
        assert ready == [] and failed == []             # the cancelled generation produced no outcome
        assert "K" in transport._pending                # the replacement is still tracked
        monkeypatch.undo()
        values = []
        for _ in range(200):
            ready, failed = transport.poll(completed_step=3)
            values.extend(r.value for r in ready)
            if values:
                break
            time.sleep(0.001)
        assert values == ["new"] and "K" not in transport._pending
        assert transport.poll(completed_step=4) == ([], [])
        assert transport.metrics()["stale_generation_skipped"] == 1.0
    finally:
        transport.close()


def test_transport_poll_skips_a_superseded_generation_on_the_failed_path():
    transport = dt.DeferredTransport(channel="r34-failed", max_pending=4, max_workers=2)
    try:
        _submit(transport, "K", lambda: "old")
        task = transport._pending["K"]
        for _ in range(200):
            if task.future.done():
                break
            time.sleep(0.001)

        class _RacingFuture:
            def done(self):
                return True

            def result(self, timeout=None):
                assert transport.cancel(["K"]) == 1      # the old generation raises AFTER K was resubmitted
                _submit(transport, "K", lambda: "new")
                raise RuntimeError("old generation failed")

        task.future = _RacingFuture()
        ready, failed = transport.poll(completed_step=2)
        assert ready == [] and failed == []
        assert transport._pending["K"] is not task
        values = []
        for _ in range(200):
            ready, failed = transport.poll(completed_step=3)
            values.extend(r.value for r in ready)
            if values or failed:
                break
            time.sleep(0.001)
        assert values == ["new"] and failed == []
    finally:
        transport.close()


def test_transport_poll_skips_a_superseded_generation_on_the_stale_epoch_path():
    transport = dt.DeferredTransport(channel="r34-epoch", max_pending=4, max_workers=2)
    try:
        _submit(transport, "K", lambda: "old")
        _submit(transport, "J", lambda: "j")                                   # an unrelated outcome in the same poll
        for _ in range(200):
            if all(t.future.done() for t in transport._pending.values()):
                break
            time.sleep(0.001)
        task = transport._pending["K"]
        epochs_seen = []

        class _RacingFuture:
            def done(self):
                return True

            def result(self, timeout=None):
                assert transport.cancel(["K"]) == 1                            # replaced right before epoch validation
                _submit(transport, "K", lambda: "new")
                return "old", 0.0

        task.future = _RacingFuture()

        def valid_epoch(epoch, metadata):
            epochs_seen.append(epoch)
            return True

        ready, failed = transport.poll(completed_step=2, valid_epoch=valid_epoch)
        assert [r.value for r in ready] == ["j"] and failed == []              # unrelated outcome survives
        assert transport._pending["K"] is not task                            # the replacement was not removed
        assert len(epochs_seen) == 1                                           # the old generation never reached validation
        values = []
        for _ in range(200):
            ready, failed = transport.poll(completed_step=3, valid_epoch=valid_epoch)
            values.extend(r.value for r in ready)
            if values or failed:
                break
            time.sleep(0.001)
        assert values == ["new"] and failed == []
        assert transport.metrics()["stale_generation_skipped"] == 1.0
        assert transport.metrics().get("stale_rejected", 0.0) == 0.0
    finally:
        transport.close()
