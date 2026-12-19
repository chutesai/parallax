"""r33 round 33 (Review round-32 findings): one key's selection failure never abandons the progress of
the keys before it; a failed-apply rollback is a retained obligation; publisher byte caches."""
import time

from mesh.runtime import async_expert_state as aes
from mesh.runtime.async_expert_state import (
    AsyncExpertStatePublisher,
    AsyncExpertStateReceiver,
    DoubleBufferedExpertState,
    ExpertStateKey,
    StepByteTokenBucket,
)
from tests.runtime.test_async_expert_state import _artifact, _poll_until_complete

A = ExpertStateKey(0, 3)
B = ExpertStateKey(0, 4)


def _two_key_receiver(**kw):
    bank = DoubleBufferedExpertState({A: b"old", B: b"old"}, versions={A: 0, B: 0},
                                     checksums={A: "sum-0", B: "sum-0"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda artifact: artifact.payload, apply=kw.pop("apply", bank.apply), **kw)
    return bank, receiver


def _stage_and_prepare(receiver, *artifacts):
    for artifact in artifacts:
        assert receiver.stage(artifact)
    for step in (10, 11):
        for _ in range(20):
            assert receiver.poll(completed_step=step) == ()
            time.sleep(0.001)


def _poll_activated(receiver, step, n=200):
    for _ in range(n):
        activated = receiver.poll(completed_step=step)
        if activated:
            return activated
        time.sleep(0.001)
    return ()


def test_later_key_readiness_failure_keeps_the_earlier_activation_and_defers_the_key(monkeypatch):
    calls = {"boom": True}

    def is_ready(value):
        if value == b"next-b" and calls["boom"]:
            raise RuntimeError("cuda event query failed")
        return True

    bank, receiver = _two_key_receiver(is_ready=is_ready)
    try:
        a = _artifact(key=A)
        b = _artifact(key=B, payload=b"next-b")
        _stage_and_prepare(receiver, a, b)
        activated = _poll_activated(receiver, 12)
        assert tuple(activated) == (a.manifest,)                    # A delivered despite B's failure
        assert bank.read(A) == b"next" and bank.versions[A] == 1
        assert bank.versions[B] == 0 and B in receiver._ready and receiver._ready[B]   # B still ready
        assert receiver.metrics()["activation_selection_exceptions"] == 1.0
        calls["boom"] = False
        activated = _poll_activated(receiver, 13)
        assert tuple(activated) == (b.manifest,)                    # B installs on the next poll, once
        assert bank.read(B) == b"next-b" and bank.versions[B] == 1
        assert receiver.poll(completed_step=14) == ()
    finally:
        receiver.close()


def test_split_apply_failure_with_failing_rollback_keeps_the_obligation_and_completes_it_next_poll(monkeypatch):
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    bank_holder = {}

    def apply(prepared):
        if prepared.artifact.manifest.key == B:
            raise RuntimeError("device apply failed")
        bank_holder["bank"].apply(prepared)

    bank, receiver = _two_key_receiver(apply=apply)
    bank_holder["bank"] = bank
    try:
        assert receiver._recv_split
        a = _artifact(key=A)
        b = _artifact(key=B, payload=b"next-b")
        _stage_and_prepare(receiver, a, b)
        real_rollback = receiver._rollback_failed_applies
        calls = {"n": 0}

        def flaky_rollback(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise MemoryError("rollback allocation")
            return real_rollback(*args, **kwargs)

        monkeypatch.setattr(receiver, "_rollback_failed_applies", flaky_rollback)
        activated = _poll_activated(receiver, 12)
        assert tuple(activated) == (a.manifest,)                    # the successful prefix only
        assert bank.read(A) == b"next"
        assert len(receiver._rollback_obligations) == 1            # retained: rollback still owed
        assert receiver._applying == 0
        assert receiver.metrics()["rollback_failures"] == 1.0
        assert receiver.poll(completed_step=13) == ()               # the retained rollback completes here
        assert receiver._rollback_obligations == []
        assert bank.versions[B] == 0 and receiver.active_versions[B] == 0
        assert B in receiver._repair_required
        assert calls["n"] == 2
    finally:
        receiver.close()


def test_publisher_caches_survive_serialization_failure_from_enqueue_onward(monkeypatch):
    sent = []
    bucket = StepByteTokenBucket(refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20, initially_full=True)
    publisher = AsyncExpertStatePublisher(send=lambda a: sent.append(a) or "ok", bucket=bucket, max_chunk_bytes=1 << 20)
    try:
        artifact = _artifact()
        wire = artifact.wire_bytes
        account = aes._queue_account_bytes(artifact)
        assert publisher.enqueue(artifact, priority=1.0, deadline_step=20)
        # from here on the payload can never be serialized again: admission, submit, completion
        monkeypatch.setattr(aes, "_queue_account_bytes", lambda _a: (_ for _ in ()).throw(MemoryError("serialize")))
        monkeypatch.setattr(aes.ExpertStateArtifact, "wire_bytes",
                            property(lambda self: (_ for _ in ()).throw(MemoryError("serialize"))))
        completed, failed = _poll_until_complete(publisher, 1)
        assert not failed and [c.artifact for c in completed] == [artifact] and sent == [artifact]
        assert publisher.metrics()["completed_bytes"] == float(wire)           # wire bytes, not resident
        assert publisher._queued_bytes == 0
        item = publisher._known.get(artifact.manifest.idempotency_key)
    finally:
        publisher.close()
    # hand-built (uncached) items fall back to the artifact accounting
    monkeypatch.undo()
    raw = aes._PublishQueueItem(ordering=(0.0, 1, 0), artifact=artifact, deadline_step=1)
    assert aes._item_bytes(raw) == account and aes._item_wire_bytes(raw) == wire
