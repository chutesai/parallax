from __future__ import annotations

import threading
import time

import pytest

from mesh.runtime.async_expert_state import (
    AsyncExpertStatePublisher,
    AsyncExpertStateReceiver,
    CompositeByteTokenBucket,
    DoubleBufferedExpertState,
    ExpertPatchChain,
    ExpertStateArtifact,
    ExpertStateError,
    ExpertStateKey,
    StepByteTokenBucket,
    WallClockByteTokenBucket,
)


def _artifact(
    *,
    key: ExpertStateKey = ExpertStateKey(0, 3),
    base: int = 0,
    new: int = 1,
    source: int = 10,
    activation: int = 12,
    payload: bytes = b"next",
    kind: str = "patch",
) -> ExpertStateArtifact:
    return ExpertStateArtifact.create(
        run_id="run-a",
        membership_epoch=2,
        key=key,
        kind=kind,
        codec="tensor-adaptive-v1",
        base_version=base,
        new_version=new,
        update_id=f"u{new}",
        source_step=source,
        activation_step=activation,
        base_checksum=f"sum-{base}" if base >= 0 else "",
        new_checksum=f"sum-{new}",
        payload=payload,
    )


def _poll_until_complete(publisher: AsyncExpertStatePublisher, step: int):
    for _ in range(100):
        completed, failed = publisher.poll(completed_step=step)
        if completed or failed:
            return completed, failed
        time.sleep(0.001)
    raise AssertionError("background publisher did not complete")


def test_wall_clock_bucket_enforces_real_time_rate_and_roundtrips() -> None:
    now = [10.0]
    bucket = WallClockByteTokenBucket(
        refill_bytes_per_second=100.0,
        capacity_bytes=200,
        initially_full=False,
        clock=lambda: now[0],
    )
    assert not bucket.reserve(1, completed_step=1)
    now[0] += 0.5
    assert bucket.reserve(50, completed_step=1)
    assert not bucket.reserve(1, completed_step=1000)
    saved = bucket.state_dict()

    now[0] += 100.0
    restored = WallClockByteTokenBucket(
        refill_bytes_per_second=100.0,
        capacity_bytes=200,
        initially_full=False,
        clock=lambda: now[0],
    )
    restored.load_state_dict(saved)
    # Checkpoint downtime does not create an unbounded burst.
    assert not restored.reserve(1, completed_step=1001)
    now[0] += 0.01
    assert restored.reserve(1, completed_step=1001)


def test_composite_bucket_reserves_step_and_shared_service_atomically() -> None:
    now = [0.0]
    service = WallClockByteTokenBucket(
        refill_bytes_per_second=10.0,
        capacity_bytes=10,
        clock=lambda: now[0],
    )
    first_step = StepByteTokenBucket(
        refill_bytes_per_step=100.0,
        capacity_bytes=100,
    )
    second_step = StepByteTokenBucket(
        refill_bytes_per_step=100.0,
        capacity_bytes=100,
    )
    lock = threading.RLock()
    first = CompositeByteTokenBucket(first_step, service, lock=lock)
    second = CompositeByteTokenBucket(second_step, service, lock=lock)
    assert first.reserve(8, completed_step=1)
    assert not second.reserve(3, completed_step=1)
    assert second_step.balance == 100.0
    now[0] += 0.1
    assert second.reserve(3, completed_step=1)


def test_artifact_frame_roundtrip_and_tamper_detection() -> None:
    artifact = _artifact()
    restored = ExpertStateArtifact.from_bytes(artifact.to_bytes())
    assert restored == artifact
    corrupted = bytearray(artifact.to_bytes())
    corrupted[-1] ^= 1
    with pytest.raises(ExpertStateError, match="checksum"):
        ExpertStateArtifact.from_bytes(corrupted)


def test_step_byte_bucket_refills_and_bounds_borrowing() -> None:
    bucket = StepByteTokenBucket(
        refill_bytes_per_step=10,
        capacity_bytes=20,
        borrow_bytes=5,
        initially_full=False,
    )
    assert bucket.reserve(5, completed_step=0)
    assert not bucket.reserve(1, completed_step=0)
    assert bucket.reserve(10, completed_step=1)
    assert bucket.balance == -5
    assert not bucket.reserve(1, completed_step=1)
    assert bucket.reserve(5, completed_step=2)
    assert bucket.balance == 0


def test_publisher_defers_without_wait_and_is_idempotent() -> None:
    sent: list[ExpertStateArtifact] = []

    def send(artifact: ExpertStateArtifact) -> str:
        sent.append(artifact)
        return "ok"

    bucket = StepByteTokenBucket(
        refill_bytes_per_step=1024,
        capacity_bytes=4096,
        initially_full=False,
    )
    publisher = AsyncExpertStatePublisher(
        send=send,
        bucket=bucket,
        max_chunk_bytes=4096,
    )
    artifact = _artifact()
    assert publisher.enqueue(artifact, priority=1.0, deadline_step=20)
    assert not publisher.enqueue(artifact, priority=1.0, deadline_step=20)
    conflict = _artifact(payload=b"other-bytes")
    assert conflict.manifest.idempotency_key == artifact.manifest.idempotency_key
    assert conflict.manifest.payload_sha256 != artifact.manifest.payload_sha256
    assert not publisher.enqueue(conflict, priority=1.0, deadline_step=20)
    assert publisher.metrics()["identity_conflicts"] == 1.0
    completed, failed = publisher.poll(completed_step=0)
    assert not completed and not failed and not sent
    publisher.poll(completed_step=1)
    completed, failed = _poll_until_complete(publisher, 1)
    assert not failed
    assert completed[0].artifact == artifact
    assert sent == [artifact]
    publisher.close()


def test_evidence_requeue_cap_fails_undeliverable_artifacts_back(monkeypatch) -> None:
    """An artifact that never delivers must eventually FAIL, not requeue forever.

    Never-fail requeueing is right for authoritative state (only copy of its
    version, receivers dedup). For evidence it is a starvation engine: the
    same announcement is re-offered forever, and the caller's live-upload
    entry pins the key as pending, blocking the fresh capture that would get
    through. Observed live as owned keys stuck at n=1/24 for 600 steps while
    base age climbed into the hard cap (422 exhaustion events in 20 minutes).
    With the cap, the failed key reaches the caller, which discards the
    snapshot and recaptures.
    """
    monkeypatch.setenv("MESH_STATE_PUBLISH_NEVER_FAIL", "1")

    def send(_artifact: ExpertStateArtifact) -> str:
        raise ExpertStateError("provider record lost")

    def drive(publisher, artifact) -> tuple[int, int]:
        assert publisher.enqueue(artifact, priority=1.0, deadline_step=14)
        failed_seen = 0
        polls = 0
        for step in range(10, 400):
            polls += 1
            for _ in range(50):
                _completed, failed = publisher.poll(completed_step=step)
                failed_seen += len(failed)
                if failed_seen or not (
                    publisher._queue or publisher._inflight
                ):
                    break
                time.sleep(0.002)
            if failed_seen:
                break
        return failed_seen, polls

    capped = AsyncExpertStatePublisher(
        send=send,
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20
        ),
        max_chunk_bytes=1 << 20,
        max_retries=1,
        never_fail_requeue_cap=2,
    )
    failed_seen, _ = drive(capped, _artifact())
    assert failed_seen == 1
    assert capped._metrics.get("undeliverable_dropped", 0.0) == 1.0
    assert not capped._queue and not capped._inflight
    capped.close()

    # Uncapped (state-publisher semantics): the same scenario requeues
    # forever and never fails back.
    uncapped = AsyncExpertStatePublisher(
        send=send,
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20
        ),
        max_chunk_bytes=1 << 20,
        max_retries=1,
    )
    assert uncapped.enqueue(_artifact(), priority=1.0, deadline_step=14)
    requeues = 0
    for step in range(10, 50):
        for _ in range(50):
            _completed, failed = uncapped.poll(completed_step=step)
            assert not failed
            time.sleep(0.002)
        requeues = uncapped._metrics.get("publish_requeues", 0.0)
        if requeues >= 3.0:
            break
    assert requeues >= 3.0
    assert uncapped._queue or uncapped._inflight
    uncapped.close()


def test_publisher_workers_do_not_head_of_line_block_independent_artifacts() -> None:
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()

    def send(artifact: ExpertStateArtifact) -> str:
        if artifact.manifest.key.expert_id == 3:
            first_started.set()
            assert release_first.wait(timeout=2.0)
        else:
            second_started.set()
        return "ok"

    publisher = AsyncExpertStatePublisher(
        send=send,
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=4096,
            capacity_bytes=8192,
        ),
        max_pending=2,
        max_workers=2,
        max_chunk_bytes=4096,
    )
    first = _artifact(key=ExpertStateKey(0, 3))
    second = _artifact(key=ExpertStateKey(0, 4), payload=b"other")
    assert publisher.enqueue(first, priority=2.0, deadline_step=20)
    assert publisher.enqueue(second, priority=1.0, deadline_step=20)
    publisher.poll(completed_step=10)
    assert first_started.wait(timeout=1.0)
    assert second_started.wait(timeout=1.0)

    release_first.set()
    completions = []
    for _ in range(100):
        ready, failed = publisher.poll(completed_step=10)
        assert not failed
        completions.extend(ready)
        if len(completions) == 2:
            break
        time.sleep(0.001)
    assert {item.artifact for item in completions} == {first, second}
    publisher.close()


def test_receiver_keeps_old_state_until_activation_boundary() -> None:
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState(
        {key: b"old"},
        versions={key: 0},
        checksums={key: "sum-0"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload,
        apply=bank.apply,
    )
    artifact = _artifact(key=key)
    assert receiver.stage(artifact)
    for step in (10, 11):
        for _ in range(20):
            assert receiver.poll(completed_step=step) == ()
            time.sleep(0.001)
        assert bank.read(key) == b"old"
    activated = ()
    for _ in range(100):
        activated = receiver.poll(completed_step=12)
        if activated:
            break
        time.sleep(0.001)
    assert activated == (artifact.manifest,)
    assert bank.read(key) == b"next"
    assert bank.versions[key] == 1
    metrics = receiver.metrics()
    assert metrics["poll_installed"] == 1
    assert metrics["poll_skipped_versions"] == 0
    assert metrics["poll_queue_depth"] == 0
    assert metrics["effective_ready_cap"] > 0
    receiver.close()


def test_receiver_refuses_same_version_keyframe_with_different_content() -> None:
    """An equal-version keyframe with DIFFERENT content is REFUSED (51f2).

    This test used to pin the opposite ("equal-version repair root
    installs"). That rule is how the 2026-09-03 fork spread: owners
    re-minted the current version after a resume with different bytes,
    receivers that got the frame replaced their row, receivers that missed
    it kept the old bytes, and 3,505/4,096 keys ended up with two contents
    at one (base, scale). Owners now mint repairs at base+1
    (federated_relora_async.encode_keyframe), so a same-version conflict is
    only ever the defect class: refused, counted, loud, row untouched. An
    exact duplicate (same version, same checksum) stays the silent stale
    drop, and the bumped-version repair installs.
    """
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState(
        {key: b"wrong"},
        versions={key: 1},
        checksums={key: "sum-wrong"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload,
        apply=bank.apply,
    )
    duplicate = _artifact(
        key=key, kind="keyframe", base=-1, new=1, payload=b"wrong"
    )
    # _artifact synthesizes new_checksum "sum-1"; make it match the active
    # checksum to model a true duplicate.
    receiver.active_checksums[key] = "sum-1"
    assert not receiver.stage(duplicate)
    assert receiver.metrics()["stale_keyframes"] == 1
    receiver.active_checksums[key] = "sum-wrong"
    conflict = _artifact(
        key=key,
        kind="keyframe",
        base=-1,
        new=1,
        payload=b"repaired",
        source=11,
    )
    assert not receiver.stage(conflict)
    metrics = receiver.metrics()
    assert metrics["same_version_content_conflicts"] == 1
    assert "same_version_repair_keyframes" not in metrics
    assert metrics["queued"] == 0
    # Repair DEBT: the producer equivocated at this version, so patches
    # refuse until a strictly higher root re-roots the key.
    assert metrics["experts_repair_required"] == 1
    assert receiver.poll(completed_step=conflict.manifest.activation_step) == ()
    assert bank.read(key) == b"wrong"
    assert bank.versions[key] == 1
    assert not receiver.stage(
        _artifact(key=key, base=1, new=2, payload=b"patch-over-wrong")
    )
    assert receiver.metrics()["repair_required"] >= 1
    # The legitimate repair carries the NEXT version and installs.
    repair = _artifact(
        key=key,
        kind="keyframe",
        base=-1,
        new=2,
        payload=b"repaired",
        source=11,
    )
    assert receiver.stage(repair)
    # Receiver-clock activation (rows 104-106): arrival is stamped by the
    # first poll after staging; the delay counts from there.
    # This receiver already polled at 12 above, so the repair arrives at 12
    # and its 1-step delay makes it due at 13.
    activated = ()
    for _ in range(100):
        activated = receiver.poll(completed_step=repair.manifest.activation_step + 1)
        if activated:
            break
        time.sleep(0.001)
    assert activated == (repair.manifest,)
    assert bank.read(key) == b"repaired"
    assert bank.versions[key] == 2
    assert receiver.metrics()["experts_repair_required"] == 0
    # A keyframe BELOW the staged tail (but above active) is a late
    # re-delivery, never a root: stage a v4 root (tail 4, not yet
    # activated), then offer a v3 frame.
    assert receiver.stage(
        _artifact(key=key, kind="keyframe", base=-1, new=4, payload=b"four")
    )
    assert receiver.has_pending_state(key)
    assert not receiver.stage(
        _artifact(
            key=key, kind="keyframe", base=-1, new=3, payload=b"three-late",
            source=12,
        )
    )
    assert receiver.metrics()["below_tail_keyframes"] == 1
    assert receiver.has_pending_state(key)  # the v4 root is untouched
    receiver.close()


def test_receiver_requests_repair_for_missing_patch() -> None:
    key = ExpertStateKey(0, 3)
    receiver = AsyncExpertStateReceiver(
        active_versions={key: 0},
        active_checksums={key: "sum-0"},
        prepare=lambda artifact: artifact.payload,
        apply=lambda _prepared: None,
    )
    assert not receiver.stage(_artifact(key=key, base=1, new=2))
    assert receiver.metrics()["repair_required"] == 1
    receiver.close()


def test_receiver_invalidates_descendants_after_prepare_failure() -> None:
    key = ExpertStateKey(0, 3)
    applied: list[bytes] = []

    def prepare(artifact: ExpertStateArtifact) -> bytes:
        if artifact.manifest.new_version == 1:
            raise RuntimeError("decode failed")
        return artifact.payload

    receiver = AsyncExpertStateReceiver(
        active_versions={key: 0},
        active_checksums={key: "sum-0"},
        prepare=prepare,
        apply=lambda prepared: applied.append(prepared.value),
        max_pending=2,
    )
    assert receiver.stage(_artifact(key=key, base=0, new=1))
    assert receiver.stage(
        _artifact(key=key, base=1, new=2, source=11, activation=13)
    )
    for _ in range(100):
        receiver.poll(completed_step=13)
        if receiver.metrics().get("prepare_failures", 0) == 1:
            break
        time.sleep(0.001)

    metrics = receiver.metrics()
    assert metrics["prepare_failures"] == 1
    assert metrics["repair_required"] >= 1
    assert metrics["experts_repair_required"] == 1
    assert not receiver.stage(
        _artifact(key=key, base=0, new=3, source=14, activation=15)
    )

    keyframe = _artifact(
        key=key,
        base=-1,
        new=3,
        source=14,
        activation=15,
        payload=b"repaired",
        kind="keyframe",
    )
    assert receiver.stage(keyframe)
    activated = ()
    for _ in range(100):
        activated = receiver.poll(completed_step=15)
        if activated:
            break
        time.sleep(0.001)
    assert activated == (keyframe.manifest,)
    assert applied == [b"repaired"]
    assert receiver.metrics()["experts_repair_required"] == 0
    receiver.close()


def test_patch_chain_prefers_contiguous_repair_then_keyframe() -> None:
    key = ExpertStateKey(0, 3)
    chain = ExpertPatchChain(max_patches=4, max_keyframes=2)
    patch1 = _artifact(key=key, base=0, new=1)
    patch2 = _artifact(key=key, base=1, new=2, source=20, activation=22)
    keyframe = _artifact(
        key=key,
        base=-1,
        new=2,
        source=20,
        activation=22,
        payload=b"full",
        kind="keyframe",
    )
    assert chain.append(patch1)
    assert chain.append(patch2)
    assert chain.append(keyframe)
    assert chain.repair(key, base_version=0, base_checksum="sum-0") == (
        patch1,
        patch2,
    )
    assert chain.repair(key, base_version=7, base_checksum="unknown") == ()


def test_patch_chain_rejects_noncontiguous_history() -> None:
    chain = ExpertPatchChain()
    chain.append(_artifact(base=0, new=1))
    with pytest.raises(ExpertStateError, match="extend"):
        chain.append(_artifact(base=2, new=3))


def _active_base_prepare(bank):
    """A `prepare` with the SAME contract as the production bridge.

    `federated_relora_async.prepare_artifact` decodes a patch against the
    state that is installed at that instant and raises when the base is not
    active. Tests that let prepare accept anything cannot see the ordering
    bug this contract creates.
    """

    def prepare(artifact: ExpertStateArtifact) -> bytes:
        manifest = artifact.manifest
        if manifest.kind == "patch":
            if bank.versions[manifest.key] != manifest.base_version:
                raise RuntimeError("expert-state patch base version is not active")
            if bank.checksums[manifest.key] != manifest.base_checksum:
                raise RuntimeError("expert-state patch base checksum is not active")
        return artifact.payload

    return prepare


def _drain(receiver, step, *, polls: int = 200):
    activated = []
    for _ in range(polls):
        activated.extend(receiver.poll(completed_step=step))
        time.sleep(0.001)
    return tuple(activated)


def test_chained_patches_both_activate_instead_of_failing_the_successor() -> None:
    """A successor must wait for its predecessor, not fail against a stale base.

    Staging admits a patch against the TAIL of the queued chain while prepare
    decodes against the ACTIVE state. Submitting both at once made every
    patch after the first raise, and each raise pinned the key in
    `repair_required` -- observed in production as 95% of state prepares
    failing and zero activations for an entire run.
    """
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState(
        {key: b"old"},
        versions={key: 0},
        checksums={key: "sum-0"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=_active_base_prepare(bank),
        apply=bank.apply,
        max_pending=4,
    )
    assert receiver.stage(_artifact(key=key, base=0, new=1, payload=b"v1"))
    assert receiver.stage(
        _artifact(
            key=key, base=1, new=2, payload=b"v2", source=11, activation=12
        )
    )

    receiver.poll(completed_step=10)  # stamp arrival on the receiver clock
    activated = _drain(receiver, 12)

    versions = [manifest.new_version for manifest in activated]
    assert versions == [1, 2], f"expected an ordered chain, got {versions}"
    assert bank.read(key) == b"v2"
    metrics = receiver.metrics()
    assert metrics.get("prepare_failures", 0.0) == 0.0
    assert metrics["experts_repair_required"] == 0.0
    receiver.close()


def test_orphaned_patch_is_abandoned_to_repair_rather_than_held_forever() -> None:
    """A lost predecessor must not wedge the queue.

    Holding a successor is right while its predecessor is still coming. If
    the predecessor was dropped in transit the gap is permanent, so past the
    grace window the key goes to repair and waits for a keyframe.
    """
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState(
        {key: b"old"},
        versions={key: 0},
        checksums={key: "sum-0"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=_active_base_prepare(bank),
        apply=bank.apply,
        max_pending=4,
    )
    # v2 was admitted behind a v1 that then died in transit, so its base can
    # never become active. `stage` cannot catch this -- v1 was a legitimate
    # tail extension at the time -- which is why the submit path must.
    receiver._queued.append(
        _artifact(key=key, base=1, new=2, payload=b"v2", source=10)
    )

    # Held-patch ageing runs on the CONSUMER's clock from first sight (r5
    # repair storm): the owner's source step (10) is another box's clock.
    assert _drain(receiver, 11, polls=20) == ()
    assert receiver.metrics()["queued"] == 1.0, "still within the grace window"
    assert _drain(receiver, 11 + 64, polls=5) == ()
    assert receiver.metrics()["queued"] == 1.0, "64 local steps: still held"

    _drain(receiver, 11 + 65, polls=20)

    metrics = receiver.metrics()
    assert metrics["queued"] == 0.0
    assert metrics.get("abandoned_patches", 0.0) == 1.0
    assert metrics["experts_repair_required"] == 1.0
    assert bank.read(key) == b"old", "a broken chain must not be applied"
    receiver.close()


def test_keyframe_still_applies_over_a_broken_chain() -> None:
    """Repair must work: a keyframe is an independent root."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState(
        {key: b"old"},
        versions={key: 0},
        checksums={key: "sum-0"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=_active_base_prepare(bank),
        apply=bank.apply,
        max_pending=4,
    )
    receiver._queued.append(
        _artifact(key=key, base=1, new=2, payload=b"v2", source=10)
    )
    _drain(receiver, 11, polls=1)             # first sight: local enqueue at 11
    _drain(receiver, 11 + 65, polls=20)       # 65 local steps: abandoned
    assert receiver.metrics()["experts_repair_required"] == 1.0

    assert receiver.stage(
        _artifact(
            key=key,
            base=-1,
            new=5,
            payload=b"keyframe",
            kind="keyframe",
            source=80,
            activation=81,
        )
    )
    activated = _drain(receiver, 81)

    assert [m.new_version for m in activated] == [5]
    assert bank.read(key) == b"keyframe"
    assert receiver.metrics()["experts_repair_required"] == 0.0
    receiver.close()


def test_superseded_patch_is_dropped_not_retried() -> None:
    """A patch the state already moved past is a no-op, not an error."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState(
        {key: b"old"},
        versions={key: 3},
        checksums={key: "sum-3"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=_active_base_prepare(bank),
        apply=bank.apply,
        max_pending=4,
    )
    receiver._queued.append(_artifact(key=key, base=0, new=1, payload=b"v1"))

    assert _drain(receiver, 12, polls=20) == ()
    metrics = receiver.metrics()
    assert metrics.get("superseded_patches", 0.0) == 1.0
    assert metrics.get("prepare_failures", 0.0) == 0.0
    assert bank.read(key) == b"old"
    receiver.close()


# ------------------------------------------ lineage re-roots (2026-09-09) --


def _keyframe_with_term(key, *, new: int, payload: bytes, term: int, update_id: str) -> ExpertStateArtifact:
    return ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
        base_version=-1, new_version=new, update_id=update_id, source_step=10, activation_step=12,
        base_checksum="", new_checksum=f"sum-{update_id}", payload=payload, writer_term=term,
    )


def _reroot_receiver(key, held: bytes = b"wrong"):
    bank = DoubleBufferedExpertState({key: held}, versions={key: 1}, checksums={key: "sum-wrong"})
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload, apply=bank.apply,
    )
    return bank, receiver


def test_receiver_accepts_same_version_keyframe_with_higher_writer_term_as_reroot() -> None:
    """start022 fix: same version + different bytes is the refused fork class
    ONLY at the held writer term; a strictly higher term (promotion/handoff)
    is a lineage reset -- accepted, staged, activated, and the bridge fence
    hook answers for exactly that identity."""
    key = ExpertStateKey(0, 3)
    bank, receiver = _reroot_receiver(key)
    same_term = _keyframe_with_term(key, new=1, payload=b"fork", term=0, update_id="fork")
    assert receiver.stage(same_term) is False
    assert receiver.metrics()["same_version_content_conflicts"] == 1.0
    assert receiver._poison_floor[key] == 1
    promoted = _keyframe_with_term(key, new=1, payload=b"promoted", term=1, update_id="promo")
    assert receiver.stage(promoted) is True
    receiver.poll(completed_step=10)  # stamp arrival on the receiver clock
    m = receiver.metrics()
    assert m["reroot_accepted"] == 1.0 and m["reroot_term"] == 1.0
    assert key not in receiver._poison_floor and m["experts_repair_required"] == 0.0
    assert receiver.reroot_identity_matches(key, promoted.manifest.idempotency_key)
    assert not receiver.reroot_identity_matches(key, same_term.manifest.idempotency_key)
    # the prepare runs on the transport's worker: poll until it lands (a single poll raced it on a
    # 128-core box: 4 of 5 runs saw [] -- zeta gate 2026-09-22), like every other activation test here
    activated = _drain(receiver, 12)
    assert [a.update_id for a in activated] == ["promo"]
    assert bank.read(key) == b"promoted"
    assert receiver.active_terms[key] == 1 and receiver.held_term(key) == 1
    assert receiver.metrics()["reroot_activated"] == 1.0
    # start023 row 101: the ACTIVATED re-root identity stays answerable after activation (the
    # deferred commit under MESH_STATE_RECV_SPLIT asks after the bookkeeping); a foreign id does not.
    assert receiver.reroot_identity_matches(key, promoted.manifest.idempotency_key)
    assert not receiver.reroot_identity_matches(key, same_term.manifest.idempotency_key)
    # A later same-version frame at the OLD term is the fork class again.
    zombie = _keyframe_with_term(key, new=1, payload=b"zombie", term=0, update_id="zombie")
    assert receiver.stage(zombie) is False
    receiver.close()


def test_force_reroot_reports_unknown_and_accepts_the_next_keyframe() -> None:
    """Operator resync (runtime_controls expert_repair.resync): the key is
    reported as unknown (version -1, root changes) so the relay serves its
    absolute head, and that head installs even at the held version with
    other bytes; a failed install re-arms the resync."""
    key = ExpertStateKey(0, 3)
    bank, receiver = _reroot_receiver(key)
    root_before = receiver.root()
    assert receiver.force_reroot([key, ExpertStateKey(9, 9)]) == 1
    assert receiver.reroot_pending() == 1
    assert receiver.active_snapshot() == [(key.wire_key, -1, "")]
    assert receiver.sync_view()[1] == [(key.wire_key, -1, "")]
    assert receiver.root() != root_before
    head = _keyframe_with_term(key, new=1, payload=b"head", term=0, update_id="evl-snap-head")
    assert receiver.stage(head) is True
    receiver.poll(completed_step=10)  # stamp arrival on the receiver clock
    m = receiver.metrics()
    assert m["reroot_accepted"] == 1.0 and m["reroot_forced"] == 1.0
    assert receiver.reroot_pending() == 0
    assert receiver.active_snapshot() == [(key.wire_key, 1, head.manifest.new_checksum)]
    assert receiver.reroot_identity_matches(key, head.manifest.idempotency_key)
    # the prepare runs on the transport's worker: poll until it lands, as the test above does (a single
    # poll lost the race on the 128-core Linux host in 3 of 4 runs; the Mac's one run passed)
    activated = _drain(receiver, 12)
    assert [a.update_id for a in activated] == ["evl-snap-head"]
    assert bank.read(key) == b"head" and receiver.active_checksums[key] == head.manifest.new_checksum
    assert receiver.root() != root_before
    receiver.close()


def test_force_reroot_against_an_equal_head_clears_the_pending_mark() -> None:
    key = ExpertStateKey(0, 3)
    bank, receiver = _reroot_receiver(key)
    assert receiver.force_reroot([key]) == 1
    equal = _keyframe_with_term(key, new=1, payload=b"wrong", term=0, update_id="same")
    receiver.active_checksums[key] = equal.manifest.new_checksum
    receiver._tail_checksums[key] = equal.manifest.new_checksum
    assert receiver.stage(equal) is False
    assert receiver.metrics()["reroot_already_equal"] == 1.0
    assert receiver.reroot_pending() == 0
    assert receiver.active_snapshot() == [(key.wire_key, 1, equal.manifest.new_checksum)]
    # Reported once to the trainer's stale sweep as a fresh activation.
    assert receiver.drain_reroot_already_equal() == {key}
    assert receiver.drain_reroot_already_equal() == set()
    receiver.close()


def test_receiver_adopts_a_lineage_reset_unconditionally() -> None:
    """A keyframe whose lineage epoch is above the held one is a lineage
    reset: adopted at the held version with other bytes, poison and repair
    debt cleared, counted as reset_adoptions; the same epoch stays refused."""
    key = ExpertStateKey(0, 3)
    bank, receiver = _reroot_receiver(key)
    fork = _keyframe_with_term(key, new=1, payload=b"fork", term=0, update_id="fork")
    assert receiver.stage(fork) is False and receiver._poison_floor[key] == 1
    reset = ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
        base_version=-1, new_version=1, update_id="lineage-1", source_step=10, activation_step=12,
        base_checksum="", new_checksum="sum-lineage-1", payload=b"reset", lineage_epoch=1,
    )
    assert receiver.stage(reset) is True
    receiver.poll(completed_step=10)  # stamp arrival on the receiver clock
    m = receiver.metrics()
    assert m["reroot_lineage"] == 1.0 and m["reset_adoptions"] == 1.0
    assert key not in receiver._poison_floor
    # drain, not a single poll: the prepare worker can still be decoding on a loaded box
    assert _drain(receiver, 12)[0].update_id == "lineage-1"
    assert bank.read(key) == b"reset" and receiver.held_lineage(key) == 1
    # Same epoch, same version, other bytes: the fork class again.
    again = ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
        base_version=-1, new_version=1, update_id="lineage-1-fork", source_step=10, activation_step=12,
        base_checksum="", new_checksum="sum-other", payload=b"other", lineage_epoch=1,
    )
    assert receiver.stage(again) is False
    assert receiver.metrics()["same_version_content_conflicts"] == 2.0
    receiver.close()


def test_receiver_activates_priority_keys_before_the_rest(monkeypatch) -> None:
    """start023 row 94: an owner's own fold artifact must not wait behind
    lower-sorted keys when the per-poll apply budget is exhausted by a fold
    wave (n15: ~230 queued artifacts, own install > 32 steps late, healthy
    key reset). With priority_keys set, the owned key activates first."""
    monkeypatch.setenv("MESH_STATE_MAX_APPLY_PER_POLL", "1")
    low = ExpertStateKey(0, 1)   # sorts first
    own = ExpertStateKey(0, 9)   # this composer's key, sorts last
    bank = DoubleBufferedExpertState(
        {low: b"old-low", own: b"old-own"},
        versions={low: 0, own: 0},
        checksums={low: "sum-0", own: "sum-0"},
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions,
        active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload,
        apply=bank.apply,
        max_apply_per_poll=1,
    )
    receiver.priority_keys = {own}
    assert receiver.stage(_artifact(key=low, payload=b"new-low"))
    assert receiver.stage(_artifact(key=own, payload=b"new-own"))
    # Let both prepares land before the activation boundary (arrival at the
    # first poll, step 10, plus the 2-step delay = 12), so the poll order --
    # not prepare completion order -- decides who goes first.
    for _ in range(50):
        assert receiver.poll(completed_step=10) == ()
        time.sleep(0.001)
    activated = ()
    for _ in range(200):
        activated = receiver.poll(completed_step=12)
        if activated:
            break
        time.sleep(0.001)
    assert [m.key for m in activated] == [own], "owned key must activate in the first budgeted poll"
    assert bank.read(own) == b"new-own" and bank.read(low) == b"old-low"
    for _ in range(200):
        activated = receiver.poll(completed_step=12)
        if activated:
            break
        time.sleep(0.001)
    assert [m.key for m in activated] == [low]


def test_relay_ownership_fence_refusal_drops_bounded_instead_of_requeueing_forever(monkeypatch) -> None:
    """GPU drill D (2026-09-12): the adopter's leader rank published its sibling
    ranks' slot keys under its own composer id; the relay refused each one
    ``not_key_holder`` and the never-fail path re-enqueued the SAME frame
    forever (88 requeues by step 156). A relay ownership-fence verdict is
    deterministic for the standing assignment, so it must be terminal after a
    bounded number of cycles: counted, printed once per key, failed back to
    the caller -- never an infinite requeue, even with the uncapped
    (authoritative-state) requeue policy."""
    monkeypatch.setenv("MESH_STATE_PUBLISH_NEVER_FAIL", "1")
    calls = {"n": 0}

    def send(_artifact: ExpertStateArtifact) -> str:
        calls["n"] += 1
        raise RuntimeError(
            "relay refused state publication: evl_fenced: 1 frame(s) refused "
            "by the per-key ownership fence"
        )

    publisher = AsyncExpertStatePublisher(
        send=send,
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20
        ),
        max_chunk_bytes=1 << 20,
        max_retries=1,
        never_fail_requeue_cap=None,  # the state publisher's unlimited policy
        fence_requeue_cap=1,
        fence_grace_s=0.0,
    )
    artifact = _artifact()
    assert publisher.enqueue(artifact, priority=1.0, deadline_step=14)
    failed_seen: list[str] = []
    for step in range(10, 400):
        for _ in range(50):
            _completed, failed = publisher.poll(completed_step=step)
            failed_seen.extend(failed)
            if failed_seen or not (publisher._queue or publisher._inflight):
                break
            time.sleep(0.002)
        if failed_seen:
            break
    assert failed_seen == [artifact.manifest.idempotency_key]
    metrics = publisher._metrics
    assert metrics.get("fenced_dropped", 0.0) == 1.0
    assert metrics.get("fence_refusals", 0.0) == float(calls["n"])
    # one full never-fail cycle was allowed (a relay whose assignment mirror
    # briefly lags), then the verdict was final
    assert metrics.get("publish_requeues", 0.0) == 1.0
    assert calls["n"] == 4  # (max_retries + 1) attempts per cycle x 2 cycles
    assert not publisher._queue and not publisher._inflight
    # terminal: an identical identity may be offered again by the caller
    assert artifact.manifest.idempotency_key not in publisher._known
    publisher.close()


def test_non_fence_send_failures_keep_the_never_fail_requeue_policy(monkeypatch) -> None:
    """The fenced-drop is scoped to relay OWNERSHIP verdicts: an ordinary
    transport failure still re-offers under the uncapped never-fail policy."""
    monkeypatch.setenv("MESH_STATE_PUBLISH_NEVER_FAIL", "1")

    def send(_artifact: ExpertStateArtifact) -> str:
        raise RuntimeError("relay unreachable")

    publisher = AsyncExpertStatePublisher(
        send=send,
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20
        ),
        max_chunk_bytes=1 << 20,
        max_retries=1,
        fence_requeue_cap=1,
    )
    assert publisher.enqueue(_artifact(), priority=1.0, deadline_step=14)
    requeues = 0.0
    for step in range(10, 60):
        for _ in range(50):
            _completed, failed = publisher.poll(completed_step=step)
            assert not failed
            time.sleep(0.002)
        requeues = publisher._metrics.get("publish_requeues", 0.0)
        if requeues >= 3.0:
            break
    assert requeues >= 3.0
    assert publisher._metrics.get("fenced_dropped", 0.0) == 0.0
    assert publisher._queue or publisher._inflight
    publisher.close()


def test_fenced_publication_survives_the_relay_mirror_grace_window(monkeypatch) -> None:
    """Review P1: a non-authority relay mirrors the assignment on a 30 s cache,
    so a legitimate holder's first frames after activation can be refused
    briefly. Inside the grace window the fenced item keeps re-offering (never
    dropped); the terminal verdict needs BOTH the cycle cap and the grace."""
    monkeypatch.setenv("MESH_STATE_PUBLISH_NEVER_FAIL", "1")

    def send(_artifact: ExpertStateArtifact) -> str:
        raise RuntimeError("relay refused state publication: ownership_fenced: composer 12 is not a current slot holder")

    publisher = AsyncExpertStatePublisher(
        send=send,
        bucket=StepByteTokenBucket(refill_bytes_per_step=1 << 20, capacity_bytes=1 << 20),
        max_chunk_bytes=1 << 20,
        max_retries=1,
        fence_requeue_cap=1,
        fence_grace_s=3600.0,
    )
    assert publisher.enqueue(_artifact(), priority=1.0, deadline_step=14)
    for step in range(10, 60):
        for _ in range(50):
            _completed, failed = publisher.poll(completed_step=step)
            assert not failed
            time.sleep(0.002)
        if publisher._metrics.get("publish_requeues", 0.0) >= 3.0:
            break
    assert publisher._metrics.get("publish_requeues", 0.0) >= 3.0
    assert publisher._metrics.get("fenced_dropped", 0.0) == 0.0
    assert publisher._metrics.get("fence_refusals", 0.0) >= 4.0
    assert publisher._queue or publisher._inflight
    publisher.close()
