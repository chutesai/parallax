"""start023 ledger rows 104-106 (2026-09-10): the expert-state receiver
activates on ITS OWN clock.

A manifest's ``activation_step`` is the SENDER's step plus its delay. The
old gate compared it with the RECEIVER's step, so a box 1,000 steps behind
the fleet could not install anyone's fold for 1,000 of its own steps: its
receive queue held 5,000-8,000 artifacts, the ready budget filled with
un-activatable foreign state, the owner's OWN fold artifact starved behind
them, and the deferred-mint reset discarded the fold. Now an artifact is
due ``delay`` receiver steps after it was staged here, own-key artifacts
are prepared ahead of the ready budget, and prepare deadlines run on the
receiver's clock too.
"""
from __future__ import annotations

import time

from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    DoubleBufferedExpertState,
    ExpertStateArtifact,
    ExpertStateKey,
)


def _artifact(*, key, base=0, new=1, source=10, activation=14, payload=b"next", kind="patch", update_id=None):
    return ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind=kind, codec="tensor-adaptive-v1",
        base_version=base if kind == "patch" else -1, new_version=new,
        update_id=update_id or f"u{key.expert_id}-{new}", source_step=source, activation_step=activation,
        base_checksum=(("sum-0" if base == 0 else f"sum-{key.expert_id}-{base}") if kind == "patch" else ""),
        new_checksum=f"sum-{key.expert_id}-{new}",
        payload=payload,
    )


def _receiver(keys, **kw):
    bank = DoubleBufferedExpertState(
        {k: b"old" for k in keys}, versions={k: 0 for k in keys}, checksums={k: "sum-0" for k in keys}
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload, apply=bank.apply, **kw,
    )
    return bank, receiver


def _poll(receiver, step, polls=100):
    out = []
    for _ in range(polls):
        out.extend(receiver.poll(completed_step=step))
        if out:
            break
        time.sleep(0.001)
    return out


def test_a_sender_far_ahead_activates_after_the_local_delay_not_at_its_own_step():
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=3800)  # this box is 700 steps behind the sender
        assert receiver.stage(_artifact(key=key, source=4500, activation=4504))
        # Not before arrival + 4 ...
        for step in (3801, 3802, 3803):
            assert _poll(receiver, step, polls=20) == []
        assert bank.read(key) == b"old"
        # ... and exactly at arrival + 4, never at the sender's 4504.
        assert [m.new_version for m in _poll(receiver, 3804)] == [1]
        assert bank.read(key) == b"next"
    finally:
        receiver.close()


def test_a_sender_far_behind_still_gets_its_delay_on_the_receiver_clock():
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=3800)
        assert receiver.stage(_artifact(key=key, source=100, activation=104))
        assert _poll(receiver, 3802, polls=20) == []
        assert [m.new_version for m in _poll(receiver, 3804)] == [1]
    finally:
        receiver.close()


def test_keyframes_carry_no_delay_and_the_delay_is_bounded(monkeypatch):
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=50)
        kf = _artifact(key=key, kind="keyframe", new=1, source=0, activation=0, payload=b"kf")
        assert receiver.stage(kf)
        assert [m.kind for m in _poll(receiver, 50)] == ["keyframe"]
        # A sender asking for a 1,000-step delay is capped at MESH_STATE_ACTIVATION_DELAY_MAX.
        monkeypatch.setenv("MESH_STATE_ACTIVATION_DELAY_MAX", "3")
        assert receiver.stage(_artifact(key=key, base=1, new=2, source=60, activation=1060, payload=b"p2"))
        assert _poll(receiver, 52, polls=20) == []
        assert [m.new_version for m in _poll(receiver, 53)] == [2]
    finally:
        receiver.close()


def test_artifacts_staged_before_the_first_poll_arrive_at_that_poll_including_held_successors():
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        assert receiver.stage(_artifact(key=key, base=0, new=1, source=10, activation=12, payload=b"v1"))
        assert receiver.stage(_artifact(key=key, base=1, new=2, source=10, activation=12, payload=b"v2"))
        receiver.poll(completed_step=10)  # first poll = arrival for both
        assert _poll(receiver, 11, polls=20) == []
        out = []
        for _ in range(200):
            out.extend(receiver.poll(completed_step=12))
            if len(out) == 2:
                break
            time.sleep(0.001)
        assert [m.new_version for m in out] == [1, 2]
        assert bank.read(key) == b"v2"
    finally:
        receiver.close()


def test_own_keys_are_prepared_ahead_of_a_saturated_ready_budget(monkeypatch):
    """The ready budget (GPU memory guard) was full of foreign state that
    could not activate; the owner's own fold artifact waited in the FIFO
    behind it for hundreds of steps (n13/n14). Own keys now get prepare
    slots ahead of the budget."""
    monkeypatch.setenv("MESH_STATE_READY_HARD_CAP", "1")
    monkeypatch.setenv("MESH_STATE_READY_MAX", "1")
    foreign = ExpertStateKey(0, 1)
    own = ExpertStateKey(0, 9)
    bank = DoubleBufferedExpertState(
        {foreign: b"old", own: b"old"}, versions={foreign: 0, own: 0}, checksums={foreign: "sum-0", own: "sum-0"}
    )
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda artifact: artifact.payload, apply=bank.apply,
        # The foreign prepared state is never "ready" to apply: it parks in
        # the ready set and pins the whole budget, exactly the production
        # shape (activation_late).
        is_ready=lambda value: value != b"foreign",
    )
    receiver.priority_keys = {own}
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=foreign, source=100, activation=104, payload=b"foreign"))
        for _ in range(30):
            receiver.poll(completed_step=104)
            time.sleep(0.001)
        m = receiver.metrics()
        assert m["prepared"] == 1.0 and m.get("activation_late", 0) >= 1.0
        # Budget exhausted: a second FOREIGN artifact would not even be prepared ...
        assert receiver.stage(_artifact(key=own, source=104, activation=108, payload=b"own"))
        out = _poll(receiver, 108)
        # ... but the OWN key was prepared past the budget and activates on time.
        assert [m.key for m in out] == [own]
        assert bank.read(own) == b"own"
        assert receiver.metrics()["priority_prepares"] >= 1.0
    finally:
        receiver.close()


def test_without_priority_keys_the_budget_still_bounds_prepares(monkeypatch):
    monkeypatch.setenv("MESH_STATE_READY_HARD_CAP", "1")
    monkeypatch.setenv("MESH_STATE_READY_MAX", "1")
    a = ExpertStateKey(0, 1)
    b = ExpertStateKey(0, 9)
    bank, receiver = _receiver([a, b], is_ready=lambda value: value != b"foreign")
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=a, source=100, activation=104, payload=b"foreign"))
        for _ in range(30):
            receiver.poll(completed_step=104)
            time.sleep(0.001)
        assert receiver.stage(_artifact(key=b, source=104, activation=108, payload=b"b"))
        assert _poll(receiver, 108, polls=30) == []
        assert receiver.metrics()["prepared"] == 1.0
        assert receiver.metrics().get("ready_backpressure", 0) >= 1.0
    finally:
        receiver.close()


def test_arrival_bookkeeping_is_released_on_activation_and_invalidation():
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=10)
        art = _artifact(key=key, source=10, activation=12)
        assert receiver.stage(art)
        assert art.manifest.idempotency_key in receiver._arrival_step
        assert [m.new_version for m in _poll(receiver, 12)] == [1]
        assert art.manifest.idempotency_key not in receiver._arrival_step
        # A queued patch that gets invalidated releases its entry too.
        art2 = _artifact(key=key, base=1, new=2, source=12, activation=14, payload=b"v2")
        assert receiver.stage(art2)
        assert art2.manifest.idempotency_key in receiver._arrival_step
        receiver._invalidate_patch_tail(key)
        assert art2.manifest.idempotency_key not in receiver._arrival_step
    finally:
        receiver.close()


def test_prepare_deadlines_run_on_the_receiver_clock(monkeypatch):
    monkeypatch.setenv("MESH_STATE_PREPARE_DEADLINE_STEPS", "7")
    key = ExpertStateKey(0, 3)
    seen = {}
    bank, receiver = _receiver([key])
    orig = receiver.transport.submit

    def spy(**kw):
        seen.update(source_step=kw["source_step"], deadline_step=kw["deadline_step"])
        return orig(**kw)

    receiver.transport.submit = spy
    try:
        receiver.poll(completed_step=3800)
        assert receiver.stage(_artifact(key=key, source=4500, activation=4504))
        receiver.poll(completed_step=3800)
        assert seen == {"source_step": 3800, "deadline_step": 3807}
    finally:
        receiver.close()


# ---- Review review corrections (2026-09-10) -----------------------------------

def test_priority_prepare_restores_the_whole_batch_when_capacity_runs_out(monkeypatch):
    """P1: the priority pass took a batch off the queue and, on backpressure,
    put back only the current member; the rest vanished (dedup kept them
    from ever being re-staged). Every unsubmitted member goes back in order."""
    monkeypatch.setenv("MESH_STATE_PRIORITY_PREPARE_MAX", "8")
    keys = [ExpertStateKey(0, k) for k in (1, 2, 3, 4)]
    bank, receiver = _receiver(keys, max_pending=1)  # the transport accepts ONE job at a time
    receiver.priority_keys = set(keys)
    try:
        receiver.poll(completed_step=100)
        arts = [_artifact(key=k, source=100, activation=104, payload=b"p%d" % k.expert_id) for k in keys]
        for a in arts:
            assert receiver.stage(a)
        receiver.poll(completed_step=100)  # submits one, must keep the other three queued
        m = receiver.metrics()
        assert m["queued"] + m["inflight"] + m["ready"] == 4.0, m
        # Everything eventually activates: nothing was lost.
        out = []
        for _ in range(300):
            out.extend(receiver.poll(completed_step=104))
            if len(out) == 4:
                break
            time.sleep(0.001)
        assert sorted(x.key.expert_id for x in out) == [1, 2, 3, 4]
    finally:
        receiver.close()


def test_priority_allowance_is_spent_once_per_poll(monkeypatch):
    """P3: poll() submits before and after activation; the allowance is shared."""
    monkeypatch.setenv("MESH_STATE_PRIORITY_PREPARE_MAX", "2")
    monkeypatch.setenv("MESH_STATE_READY_HARD_CAP", "1")
    monkeypatch.setenv("MESH_STATE_READY_MAX", "1")
    keys = [ExpertStateKey(0, k) for k in (1, 2, 3, 4, 5, 6)]
    bank, receiver = _receiver(keys, is_ready=lambda value: False)  # nothing ever applies: budget stays pinned
    receiver.priority_keys = set(keys)
    try:
        receiver.poll(completed_step=100)
        for k in keys:
            assert receiver.stage(_artifact(key=k, source=100, activation=104))
        receiver.poll(completed_step=100)
        assert receiver.metrics()["priority_prepares"] == 2.0
        receiver.poll(completed_step=101)
        assert receiver.metrics()["priority_prepares"] == 4.0
    finally:
        receiver.close()


def test_drain_polls_at_a_lookahead_watermark_stamp_arrivals_with_the_real_step():
    """P2: the checkpoint drain polls at completed + delay + 2 repeatedly; an
    artifact arriving during the drain must be stamped with the REAL step
    (training_step) so it becomes due inside the drain, as before."""
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=100)
        watermark = 100 + 4 + 2
        receiver.poll(completed_step=watermark, training_step=100)
        assert receiver.stage(_artifact(key=key, source=4500, activation=4504))  # delay 4 -> due 104
        out = []
        for _ in range(200):
            out.extend(receiver.poll(completed_step=watermark, training_step=100))
            if out:
                break
            time.sleep(0.001)
        assert [m.new_version for m in out] == [1], "arrival stamped with the watermark would never be due in the drain"
    finally:
        receiver.close()


def test_activation_lag_is_measured_against_the_local_due_step():
    """P2: the lag metric read the arrival AFTER it was dropped and always reported 0."""
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=key, source=100, activation=104))  # due 104
        for _ in range(30):
            receiver.poll(completed_step=100)  # prepare lands; not due
            time.sleep(0.001)
        assert [m.new_version for m in _poll(receiver, 120)] == [1]  # activated 16 steps late
        assert receiver.metrics()["activation_lag_steps"] == 16.0
        assert receiver.metrics()["mean_activation_lag_steps"] == 16.0
    finally:
        receiver.close()


def test_arrival_bookkeeping_is_dropped_on_prepare_failure_and_invalidated_completion():
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"old"}, versions={key: 0}, checksums={key: "sum-0"})

    def prepare(artifact):
        if artifact.payload == b"boom":
            raise RuntimeError("decode failed")
        return artifact.payload

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=prepare, apply=bank.apply)
    try:
        receiver.poll(completed_step=10)
        bad = _artifact(key=key, source=10, activation=12, payload=b"boom")
        assert receiver.stage(bad)
        for _ in range(50):
            receiver.poll(completed_step=11)
            if receiver.metrics().get("prepare_failures", 0) >= 1:
                break
            time.sleep(0.001)
        assert receiver.metrics()["prepare_failures"] == 1.0
        assert bad.manifest.idempotency_key not in receiver._arrival_step
    finally:
        receiver.close()


def test_own_artifacts_keep_their_declared_clock_and_exact_delay(monkeypatch):
    """Round-2 P2 (tracker cut): this composer's own artifact was produced
    on this clock, so its declared source step is its arrival and it
    activates exactly at its declared activation step, uncapped."""
    monkeypatch.setenv("MESH_STATE_ACTIVATION_DELAY_MAX", "3")
    own = ExpertStateKey(0, 9)
    foreign = ExpertStateKey(0, 1)
    bank, receiver = _receiver([own, foreign])
    receiver.priority_keys = {own}
    try:
        receiver.poll(completed_step=100)
        # A drain-style stamp: staged while the receiver clock says 100 but
        # declared at 106 -> 110 (the controller watermark); due exactly 110.
        assert receiver.stage(_artifact(key=own, source=106, activation=110, payload=b"own"))
        assert receiver.stage(_artifact(key=foreign, source=106, activation=110, payload=b"foreign"))
        for _ in range(30):
            receiver.poll(completed_step=100)
            time.sleep(0.001)
        # foreign: arrival 100 + capped delay 3 = 103; own: declared 110
        assert [m.key for m in _poll(receiver, 103)] == [foreign]
        assert _poll(receiver, 109, polls=20) == []
        assert [m.key for m in _poll(receiver, 110)] == [own]
        assert receiver.metrics()["own_activated"] == 1.0
    finally:
        receiver.close()


def test_own_pending_max_age_reports_the_oldest_unactivated_own_artifact():
    own = ExpertStateKey(0, 9)
    bank, receiver = _receiver([own], is_ready=lambda value: value != b"stuck")
    receiver.priority_keys = {own}
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=own, source=100, activation=104, payload=b"stuck"))
        for step in (100, 104, 130):
            for _ in range(10):
                receiver.poll(completed_step=step)
                time.sleep(0.001)
        m = receiver.metrics()
        assert m["own_pending"] == 1.0 and m["own_pending_max_age_steps"] == 30.0
        assert m.get("own_activated", 0.0) == 0.0
    finally:
        receiver.close()


# ---- Review round-3 corrections ------------------------------------------------

def test_own_activation_counter_is_reversed_when_the_cohort_apply_fails(monkeypatch):
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    own = ExpertStateKey(0, 9)
    bank = DoubleBufferedExpertState({own: b"old"}, versions={own: 0}, checksums={own: "sum-0"})

    def apply_many(batch):
        raise RuntimeError("gpu apply failed")

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply, apply_many=apply_many)
    receiver.priority_keys = {own}
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=own, source=100, activation=104, payload=b"new"))
        for _ in range(60):
            receiver.poll(completed_step=104)
            time.sleep(0.001)
        m = receiver.metrics()
        assert m.get("own_activated", 0.0) == 0.0 and m.get("own_apply_failures", 0.0) == 1.0
        assert bank.read(own) == b"old" and receiver.active_versions[own] == 0
    finally:
        receiver.close()


def test_own_repair_keyframe_age_counts_from_enqueue_not_from_its_declared_step_zero():
    own = ExpertStateKey(0, 9)
    bank, receiver = _receiver([own], is_ready=lambda value: value != b"stuck")
    receiver.priority_keys = {own}
    try:
        receiver.poll(completed_step=3800)
        # A repair keyframe declares source_step=activation_step=0 (activate now).
        assert receiver.stage(_artifact(key=own, kind="keyframe", new=1, source=0, activation=0, payload=b"stuck"))
        for _ in range(10):
            receiver.poll(completed_step=3800)
            time.sleep(0.001)
        m = receiver.metrics()
        assert m["own_pending"] == 1.0 and m["own_pending_max_age_steps"] == 0.0
        for _ in range(10):
            receiver.poll(completed_step=3805)
            time.sleep(0.001)
        assert receiver.metrics()["own_pending_max_age_steps"] == 5.0
    finally:
        receiver.close()


def test_direct_requeue_after_the_first_poll_is_stamped_on_the_next_poll():
    """Round-4 P2: an artifact inserted into the queue without stage() after
    the first poll gets both clocks on the next poll, so it is neither
    invisible to the own-pending age nor due on a stale arrival."""
    own = ExpertStateKey(0, 9)
    bank, receiver = _receiver([own], is_ready=lambda value: value != b"stuck")
    receiver.priority_keys = {own}
    try:
        receiver.poll(completed_step=100)
        art = _artifact(key=own, source=100, activation=104, payload=b"stuck")
        with receiver._lock:
            receiver._queued.append(art)  # bypasses stage() on purpose
        for _ in range(10):
            receiver.poll(completed_step=100)
            time.sleep(0.001)
        assert receiver._enqueue_step[art.manifest.idempotency_key] == 100
        for _ in range(10):
            receiver.poll(completed_step=112)
            time.sleep(0.001)
        m = receiver.metrics()
        assert m["own_pending"] == 1.0 and m["own_pending_max_age_steps"] == 12.0
    finally:
        receiver.close()


def test_metrics_before_the_first_poll_do_not_persist_a_step_zero_stamp():
    own = ExpertStateKey(0, 9)
    bank, receiver = _receiver([own], is_ready=lambda value: value != b"stuck")
    receiver.priority_keys = {own}
    try:
        assert receiver.stage(_artifact(key=own, kind="keyframe", new=1, source=0, activation=0, payload=b"stuck"))
        assert receiver.metrics()["own_pending_max_age_steps"] == 0.0
        for _ in range(10):
            receiver.poll(completed_step=3800)
            time.sleep(0.001)
        assert receiver.metrics()["own_pending_max_age_steps"] == 0.0
        for _ in range(10):
            receiver.poll(completed_step=3803)
            time.sleep(0.001)
        assert receiver.metrics()["own_pending_max_age_steps"] == 3.0
    finally:
        receiver.close()


def test_a_lineage_reset_keyframe_replaces_the_tail_and_its_successor_is_admitted():
    """Round-8 P1 receiver half: staging a strictly higher-lineage keyframe
    re-roots the key (old tail dropped), so no separate invalidation is
    needed and the next patch chains onto the reset."""
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(_artifact(key=key, base=0, new=1, source=10, activation=14, payload=b"v1"))
        reset = ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=2, update_id="lineage-1-reset", source_step=10, activation_step=10,
            base_checksum="", new_checksum="sum-3-2", payload=b"reset", lineage_epoch=1,
        )
        assert receiver.stage(reset)
        assert receiver.metrics()["reroot_accepted"] == 1.0
        assert receiver._tail_versions[key] == 2
        # The owner stamps its folds with the lineage it minted (a lineage-0
        # patch after the reset is a zombie, round-13).
        assert receiver.stage(_patch_at(key, base=2, new=3, base_checksum="sum-3-2", checksum="sum-3-3",
                                        payload=b"v3", update_id="u3-3", lineage=1))
        assert receiver._tail_versions[key] == 3
    finally:
        receiver.close()


def test_receiver_floors_report_held_and_staged_version_and_lineage():
    key = ExpertStateKey(0, 3)
    bank, receiver = _receiver([key])
    try:
        assert receiver.floors(key) == (0, 0)
        receiver.poll(completed_step=10)
        reset = ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=7, update_id="lineage-7-x", source_step=10, activation_step=14,
            base_checksum="", new_checksum="sum-3-7", payload=b"seven", lineage_epoch=7,
        )
        assert receiver.stage(reset)
        assert receiver.floors(key) == (7, 7)  # staged (tail), not yet active
        # A reset minted BELOW the floors is refused by this receiver ...
        low = ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=6, update_id="lineage-1-low", source_step=10, activation_step=14,
            base_checksum="", new_checksum="sum-3-6", payload=b"six", lineage_epoch=1,
        )
        assert receiver.stage(low) is False
        # ... one minted above them re-roots it.
        high = ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=8, update_id="lineage-8-high", source_step=10, activation_step=14,
            base_checksum="", new_checksum="sum-3-8", payload=b"eight", lineage_epoch=8,
        )
        assert receiver.stage(high) is True
        assert receiver.floors(key) == (8, 8)
    finally:
        receiver.close()


def _kf(key, *, version, lineage, checksum, payload, update_id, term=0):
    return ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
        base_version=-1, new_version=version, update_id=update_id, source_step=10, activation_step=12,
        base_checksum="", new_checksum=checksum, payload=payload, lineage_epoch=lineage, writer_term=term,
    )


def test_same_version_staged_reroot_keeps_its_authority_against_a_late_lower_lineage_frame():
    """Round-10 P1: with active v5/lineage 0 and a STAGED re-root at v5/lineage
    7, a delayed v5/lineage 1 frame with other bytes used to re-root (the
    staged authority was consulted only when versions differed) and then
    the conflict path poisoned the accepted root. It is refused quietly,
    the staged root activates, and the same frame after activation is
    refused too."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"five"}, versions={key: 5}, checksums={key: "sum-5"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(_kf(key, version=5, lineage=7, checksum="sum-5-l7", payload=b"seven", update_id="lineage-7"))
        assert receiver.metrics()["reroot_accepted"] == 1.0 and receiver.floors(key) == (5, 7)
        late = _kf(key, version=5, lineage=1, checksum="sum-5-l1", payload=b"one", update_id="lineage-1")
        assert receiver.stage(late) is False
        m = receiver.metrics()
        assert m["superseded_authority_keyframes"] == 1.0
        assert m.get("same_version_content_conflicts", 0.0) == 0.0 and key not in receiver._poison_floor
        assert receiver._tail_lineage[key] == 7 and receiver._tail_checksums[key] == "sum-5-l7"
        out = _poll(receiver, 12)
        assert [x.update_id for x in out] == ["lineage-7"] and bank.read(key) == b"seven"
        assert receiver.stage(_kf(key, version=5, lineage=1, checksum="sum-5-l1b", payload=b"one", update_id="lineage-1b")) is False
        assert receiver.metrics()["superseded_authority_keyframes"] == 2.0 and key not in receiver._poison_floor
        # A strictly HIGHER term/lineage still re-roots (promotion path intact).
        assert receiver.stage(_kf(key, version=5, lineage=8, checksum="sum-5-l8", payload=b"eight", update_id="lineage-8"))
        assert receiver.metrics()["reroot_accepted"] == 2.0
    finally:
        receiver.close()


def test_equal_active_frame_never_lowers_a_staged_roots_authority():
    """Round-11 P1: a same-content frame at the active version with lineage
    1 used to rewrite the staged tail's lineage from 7 to 1 (version
    equality was taken as 'tail == active'); a lineage-2 root then replaced
    the staged root."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"A"}, versions={key: 5}, checksums={key: "sum-A"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(_kf(key, version=5, lineage=7, checksum="sum-B", payload=b"B", update_id="lineage-7"))
        same_content_late = _kf(key, version=5, lineage=1, checksum="sum-A", payload=b"A", update_id="lineage-1-dup")
        assert receiver.stage(same_content_late) is False
        assert receiver._tail_lineage[key] == 7 and receiver.active_lineage[key] == 1
        assert receiver.stage(_kf(key, version=5, lineage=2, checksum="sum-C", payload=b"C", update_id="lineage-2")) is False
        assert [x.update_id for x in _poll(receiver, 12)] == ["lineage-7"] and bank.read(key) == b"B"
        assert receiver.active_lineage[key] == 7
    finally:
        receiver.close()


def test_relay_head_without_authority_stamps_is_admitted_and_keeps_the_held_lineage():
    """Round-11 P1: after a reset (held lineage 7) a relay-generated absolute
    head (evl-snap-*, lineage 0 from a relay that does not stamp it) at a
    higher version must still install, and activation must keep lineage 7."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"seven"}, versions={key: 5}, checksums={key: "sum-5-l7"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    receiver.active_lineage[key] = 7
    receiver._tail_lineage[key] = 7
    try:
        receiver.poll(completed_step=10)
        head = ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=8, update_id="evl-snap-8", source_step=10, activation_step=12,
            base_checksum="", new_checksum="sum-8", payload=b"eight", lineage_epoch=0,
        )
        assert ":evl-" in head.manifest.idempotency_key
        assert receiver.stage(head) is True
        assert [x.new_version for x in _poll(receiver, 12)] == [8]
        assert receiver.active_lineage[key] == 7 and receiver._tail_lineage[key] == 7
        # A genuinely inferior OWNER root is still refused.
        assert receiver.stage(_kf(key, version=9, lineage=3, checksum="sum-9", payload=b"nine", update_id="lineage-3-late")) is False
        assert receiver.metrics()["superseded_authority_keyframes"] == 1.0
    finally:
        receiver.close()


def test_relay_encoders_carry_the_owner_lineage():
    import inspect
    from mesh.runtime.backbone import expert_log

    src = inspect.getsource(expert_log)
    i = src.index("def _encode_absolute")
    assert 'lineage_epoch=int(getattr(slot, "lineage_epoch", 0))' in src[i:i + 4000]
    j = src.index("def _consolidated")
    assert 'lineage_epoch=int(getattr(view, "lineage_epoch", 0))' in src[j:j + 6000]


def _held(receiver, key, term, lineage):
    receiver.active_terms[key] = term
    receiver.active_lineage[key] = lineage
    receiver._tail_terms[key] = term
    receiver._tail_lineage[key] = lineage


def test_forced_resync_replaces_the_held_authority_downward_and_its_successor_is_admitted():
    """Round-12 P1: holding v5/(term 3, lineage 7), an operator resync
    accepted and activated a restored v8/(3, 1) root but a max() kept
    lineage 7, so the producer's next valid v9/(3, 1) keyframe was refused
    as superseded. An accepted re-root REPLACES the held authority."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"seven"}, versions={key: 5}, checksums={key: "sum-5-l7"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 7)
    try:
        receiver.poll(completed_step=10)
        assert receiver.force_reroot([key]) == 1
        assert receiver.stage(_kf(key, version=8, lineage=1, term=3, checksum="sum-8", payload=b"eight", update_id="restored-8"))
        assert receiver._tail_terms[key] == 3 and receiver._tail_lineage[key] == 1
        assert receiver.floors(key) == (8, 1)
        assert [x.new_version for x in _poll(receiver, 12)] == [8] and bank.read(key) == b"eight"
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (3, 1)
        # The restored producer's next root is admitted (not superseded).
        assert receiver.stage(_kf(key, version=9, lineage=1, term=3, checksum="sum-9", payload=b"nine", update_id="restored-9"))
        assert receiver.metrics().get("superseded_authority_keyframes", 0.0) == 0.0
        assert [x.new_version for x in _poll(receiver, 14)] == [9]
        # A root from the abandoned lineage is still refused (lower authority).
        assert receiver.stage(_kf(key, version=10, lineage=0, term=3, checksum="sum-10", payload=b"ten", update_id="old-lineage")) is False
        assert receiver.metrics()["superseded_authority_keyframes"] == 1.0
    finally:
        receiver.close()


def test_a_term_transition_starts_a_fresh_lineage_sequence():
    """Round-12 P1: (term 3, lineage 7) -> promotion root (term 4, lineage 1)
    activates; the new writer's v9/(4, 1) is admitted and the old writer's
    (3, 8) is refused: authority is the tuple, lexicographic."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"seven"}, versions={key: 5}, checksums={key: "sum-5-l7"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 7)
    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(_kf(key, version=8, lineage=1, term=4, checksum="sum-8", payload=b"eight", update_id="t4-8"))
        assert receiver.metrics()["reroot_accepted"] == 1.0
        assert (receiver._tail_terms[key], receiver._tail_lineage[key]) == (4, 1)
        assert [x.new_version for x in _poll(receiver, 12)] == [8]
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (4, 1)
        assert receiver.stage(_kf(key, version=9, lineage=1, term=4, checksum="sum-9", payload=b"nine", update_id="t4-9"))
        assert receiver.metrics().get("superseded_authority_keyframes", 0.0) == 0.0
        assert receiver.stage(_kf(key, version=10, lineage=8, term=3, checksum="sum-10", payload=b"ten", update_id="t3-l8")) is False
        assert receiver.metrics()["superseded_authority_keyframes"] == 1.0
        # A lineage reset by the NEW writer re-roots within its term.
        assert [x.new_version for x in _poll(receiver, 14)] == [9]
        assert receiver.stage(_kf(key, version=10, lineage=2, term=4, checksum="sum-10b", payload=b"ten", update_id="t4-l2"))
        assert receiver.metrics()["reroot_accepted"] == 2.0
    finally:
        receiver.close()


def test_a_legacy_relay_head_with_a_term_but_no_lineage_is_judged_by_term_only():
    """Round-12 P1: relays that predate the lineage stamp carry writer_term
    with lineage 0. Holding (3, 7), their v8/(3, 0) head is admitted and
    keeps lineage 7; a head at a genuinely older term (2, 0) is refused."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"seven"}, versions={key: 5}, checksums={key: "sum-5-l7"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 7)

    def relay_head(version, term, payload):
        return ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=version, update_id=f"evl-snap-{version}", source_step=10,
            activation_step=12, base_checksum="", new_checksum=f"sum-{version}", payload=payload,
            lineage_epoch=0, writer_term=term,
        )

    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(relay_head(8, 3, b"eight")) is True
        assert (receiver._tail_terms[key], receiver._tail_lineage[key]) == (3, 7)
        assert [x.new_version for x in _poll(receiver, 12)] == [8]
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (3, 7)
        assert receiver.stage(relay_head(9, 2, b"nine")) is False
        assert receiver.metrics()["superseded_authority_keyframes"] == 1.0
        # A legacy head at a NEWER term is a promotion: lineage restarts unknown (0).
        assert receiver.stage(relay_head(9, 4, b"nine")) is True
        assert receiver.metrics()["reroot_accepted"] == 1.0
        assert [x.new_version for x in _poll(receiver, 14)] == [9]
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (4, 0)
        assert receiver.stage(_kf(key, version=10, lineage=1, term=4, checksum="sum-10", payload=b"ten", update_id="t4-l1"))
    finally:
        receiver.close()


def test_a_higher_authority_frame_matching_the_active_bytes_drops_a_staged_lower_authority_root():
    """Round-13: active v5/(3,1) bytes A, a re-root v5/(3,2) bytes B staged;
    then v5/(3,7) bytes A arrives (same bytes, higher authority). The
    authority is adopted in place AND the staged (3,2) root is a zombie:
    it must not install B over the confirmed A; no repair debt results."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"A"}, versions={key: 5}, checksums={key: "sum-A"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 1)
    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(_kf(key, version=5, lineage=2, term=3, checksum="sum-B", payload=b"B", update_id="l2-B"))
        assert receiver.metrics()["reroot_accepted"] == 1.0
        assert receiver.stage(_kf(key, version=5, lineage=7, term=3, checksum="sum-A", payload=b"A", update_id="l7-A")) is False
        m = receiver.metrics()
        assert m["lineage_advanced_in_place"] == 1.0 and m["staged_tail_superseded_in_place"] == 1.0
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (3, 7)
        assert (receiver._tail_terms[key], receiver._tail_lineage[key]) == (3, 7)
        assert key not in receiver._reroot_identity and key not in receiver._repair_required
        assert _poll(receiver, 12, polls=20) == [] and bank.read(key) == b"A"
        # The producer's next root under (3,7) chains normally.
        assert receiver.stage(_kf(key, version=6, lineage=7, term=3, checksum="sum-6", payload=b"six", update_id="l7-6"))
        assert [x.new_version for x in _poll(receiver, 14)] == [6]
    finally:
        receiver.close()


def _patch_at(key, *, base, new, base_checksum, checksum, payload, update_id, term=0, lineage=0):
    return ExpertStateArtifact.create(
        run_id="run-a", membership_epoch=2, key=key, kind="patch", codec="tensor-adaptive-v1",
        base_version=base, new_version=new, update_id=update_id, source_step=10, activation_step=12,
        base_checksum=base_checksum, new_checksum=checksum, payload=payload, lineage_epoch=lineage, writer_term=term,
    )


def test_a_patch_chained_under_a_superseded_authority_is_refused_even_on_a_matching_base():
    """Round-13 P1 #1: after the active bytes were confirmed under (3,7), a
    delayed (3,1) patch whose base matches must not install (the relay
    refuses the same patch); a (3,7) patch on the same base chains."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"A"}, versions={key: 5}, checksums={key: "sum-A"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 7)
    try:
        receiver.poll(completed_step=10)
        old = _patch_at(key, base=5, new=6, base_checksum="sum-A", checksum="sum-6-old", payload=b"six-old",
                        update_id="l1-6", term=3, lineage=1)
        assert receiver.stage(old) is False
        m = receiver.metrics()
        assert m["superseded_authority_patches"] == 1.0 and key not in receiver._repair_required
        assert receiver._tail_versions[key] == 5
        new = _patch_at(key, base=5, new=6, base_checksum="sum-A", checksum="sum-6", payload=b"six",
                        update_id="l7-6", term=3, lineage=7)
        assert receiver.stage(new) is True
        assert [x.new_version for x in _poll(receiver, 12)] == [6] and bank.read(key) == b"six"
        # Unknown lineage (a legacy relay consolidation) is judged by term only.
        cons = _patch_at(key, base=6, new=7, base_checksum="sum-6", checksum="sum-7", payload=b"seven",
                         update_id="evl-cons-7", term=3, lineage=0)
        assert receiver.stage(cons) is True
        assert [x.new_version for x in _poll(receiver, 14)] == [7]
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (3, 7)
    finally:
        receiver.close()


def test_rollback_of_a_multi_selection_restores_the_authority_before_the_first_failure(monkeypatch):
    """Round-13 P1 #2/#3: active v5/(3,7); a forced v8/(3,1) root and its
    v9/(3,1) successor keyframe are selected in one cohort whose apply
    fails. The rollback restores (3,7) (not the (3,1) the second selection
    had recorded), re-arms the operator resync, and the head is admitted
    again on redelivery."""
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"seven"}, versions={key: 5}, checksums={key: "sum-5-l7"})
    calls = {"n": 0}

    def apply_many(batch):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("gpu apply failed")
        for prepared in batch:
            bank.apply(prepared)

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply, apply_many=apply_many)
    _held(receiver, key, 3, 7)
    receiver.active_identities[key] = "run-a:moe0.expert3:root-5"
    try:
        receiver.poll(completed_step=10)
        assert receiver.force_reroot([key]) == 1
        root = _kf(key, version=8, lineage=1, term=3, checksum="sum-8", payload=b"eight", update_id="restored-8")
        assert receiver.stage(root)
        assert receiver.stage(_kf(key, version=9, lineage=1, term=3, checksum="sum-9", payload=b"nine", update_id="restored-9"))
        for _ in range(60):
            receiver.poll(completed_step=12)
            time.sleep(0.001)
        m = receiver.metrics()
        assert m.get("apply_failures", 0.0) >= 1.0
        assert bank.read(key) == b"seven" and receiver.active_versions[key] == 5
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (3, 7)
        assert (receiver._tail_terms[key], receiver._tail_lineage[key]) == (3, 7)
        assert receiver.active_identities[key] == "run-a:moe0.expert3:root-5"
        assert key not in receiver._reroot_activated_identity
        assert receiver.reroot_pending() == 1 and m["reroot_rearmed"] == 1.0
        # Redelivery of the same head is admitted (forced), installs on the retry.
        assert receiver.stage(_kf(key, version=8, lineage=1, term=3, checksum="sum-8", payload=b"eight", update_id="restored-8"))
        for _ in range(60):
            receiver.poll(completed_step=14)
            if bank.read(key) == b"eight":
                break
            time.sleep(0.001)
        assert bank.read(key) == b"eight"
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (3, 1)
    finally:
        receiver.close()


def test_dropping_a_staged_forced_reroot_by_tail_invalidation_rearms_the_resync():
    """Round-13 P1 #3 (second route): a staged forced root dropped by a
    tail invalidation (same-version conflict on a sibling) re-arms the
    resync instead of leaving the key refusing the head as superseded."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"seven"}, versions={key: 5}, checksums={key: "sum-5-l7"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 7)
    try:
        receiver.poll(completed_step=10)
        assert receiver.force_reroot([key]) == 1
        assert receiver.stage(_kf(key, version=8, lineage=1, term=3, checksum="sum-8", payload=b"eight", update_id="restored-8"))
        assert receiver.reroot_pending() == 0
        receiver._invalidate_patch_tail(key)
        m = receiver.metrics()
        assert m["staged_reroot_dropped"] == 1.0 and m["reroot_rearmed"] == 1.0
        assert receiver.reroot_pending() == 1 and key not in receiver._reroot_identity
        assert receiver.stage(_kf(key, version=8, lineage=1, term=3, checksum="sum-8", payload=b"eight", update_id="restored-8b"))
        assert [x.new_version for x in _poll(receiver, 12)] == [8]
    finally:
        receiver.close()


def test_a_same_bytes_sibling_of_the_staged_reroot_is_a_duplicate_not_a_conflict():
    """Round-13 P1 #4: active v1/A/(3,·); a relay-encoded v1/B/(4, unknown)
    re-root is staged; the owner's own absolute with the same B bytes and
    another identity must not poison v1 and drop the staged root."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"A"}, versions={key: 1}, checksums={key: "sum-A"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 2)
    try:
        receiver.poll(completed_step=10)
        relay_root = ExpertStateArtifact.create(
            run_id="run-a", membership_epoch=2, key=key, kind="keyframe", codec="tensor-adaptive-v1",
            base_version=-1, new_version=1, update_id="evl-snap-1", source_step=10, activation_step=12,
            base_checksum="", new_checksum="sum-B", payload=b"B", lineage_epoch=0, writer_term=4,
        )
        assert receiver.stage(relay_root) is True
        assert receiver.metrics()["reroot_accepted"] == 1.0
        sibling = _kf(key, version=1, lineage=3, term=4, checksum="sum-B", payload=b"B", update_id="owner-1-t4")
        assert receiver.stage(sibling) is False
        m = receiver.metrics()
        assert m["staged_root_sibling_duplicates"] == 1.0
        assert m.get("same_version_content_conflicts", 0.0) == 0.0 and key not in receiver._poison_floor
        assert receiver._reroot_identity[key] == relay_root.manifest.idempotency_key
        assert (receiver._tail_terms[key], receiver._tail_lineage[key]) == (4, 3)
        assert [x.update_id for x in _poll(receiver, 12)] == ["evl-snap-1"] and bank.read(key) == b"B"
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (4, 3)
    finally:
        receiver.close()


def test_a_committed_install_whose_bookkeeping_failed_is_not_rolled_back(monkeypatch):
    """Round-14 P1 #2: the bridge commits the merged cohort before its
    bookkeeping; a bookkeeping exception (CommittedInstallError) must keep
    the receiver's versions/authority (the bank holds the new bytes)."""
    from mesh.runtime.async_expert_state import CommittedInstallError

    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    k1, k2 = ExpertStateKey(0, 1), ExpertStateKey(0, 2)
    bank = DoubleBufferedExpertState({k1: b"old", k2: b"old"}, versions={k1: 0, k2: 0},
                                     checksums={k1: "sum-0", k2: "sum-0"})

    def apply_many(batch):
        for prepared in batch:
            bank.apply(prepared)
        raise CommittedInstallError("post-commit bookkeeping failed: boom")

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply, apply_many=apply_many)
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=k1, source=100, activation=104, payload=b"one"))
        assert receiver.stage(_artifact(key=k2, source=100, activation=104, payload=b"two"))
        for _ in range(60):
            receiver.poll(completed_step=104)
            if receiver.active_versions[k1] == 1 and receiver.active_versions[k2] == 1:
                break
            time.sleep(0.001)
        m = receiver.metrics()
        assert m.get("post_commit_bookkeeping_errors", 0.0) == 2.0 and m.get("apply_failures", 0.0) == 0.0
        assert (receiver.active_versions[k1], receiver.active_versions[k2]) == (1, 1)
        assert bank.read(k1) == b"one" and bank.read(k2) == b"two"
        assert k1 not in receiver._repair_required and k2 not in receiver._repair_required
        # The chain continues from the committed base.
        assert receiver.stage(_artifact(key=k1, base=1, new=2, source=104, activation=108, payload=b"one-2"))
    finally:
        receiver.close()


def test_a_siblings_learned_authority_survives_activation_and_tail_invalidation():
    """Round-14 P1 #3: staged (4,1) root B with KNOWN lineage; an identical
    (4,7) sibling raises the learned authority; activation commits (4,7)
    so a later tail invalidation cannot drop it and a (4,2) root is refused."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"A"}, versions={key: 1}, checksums={key: "sum-A"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    _held(receiver, key, 3, 2)
    try:
        receiver.poll(completed_step=10)
        assert receiver.stage(_kf(key, version=2, lineage=1, term=4, checksum="sum-B", payload=b"B", update_id="t4-l1"))
        assert receiver.stage(_kf(key, version=2, lineage=7, term=4, checksum="sum-B", payload=b"B", update_id="t4-l7-sibling")) is False
        assert receiver.metrics()["staged_root_sibling_duplicates"] == 1.0
        assert [x.update_id for x in _poll(receiver, 12)] == ["t4-l1"]
        assert (receiver.active_terms[key], receiver.active_lineage[key]) == (4, 7)
        receiver._invalidate_patch_tail(key)
        assert receiver.floors(key) == (2, 7)
        assert receiver.stage(_kf(key, version=3, lineage=2, term=4, checksum="sum-C", payload=b"C", update_id="t4-l2")) is False
        assert receiver.metrics()["superseded_authority_keyframes"] == 1.0
    finally:
        receiver.close()


def test_a_forced_resync_revisits_a_head_this_receiver_already_knows():
    """Round-14 P1 #4: after activating the owner's head, an operator resync
    answered with the SAME frame (relay serves the original absolute) must
    complete the resync (proof of equality), not die as a duplicate; a
    known HIGHER head redelivered under the resync re-roots."""
    key = ExpertStateKey(0, 3)
    bank = DoubleBufferedExpertState({key: b"old"}, versions={key: 0}, checksums={key: "sum-0"})
    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=bank.apply)
    try:
        receiver.poll(completed_step=10)
        head = _kf(key, version=8, lineage=1, term=3, checksum="sum-8", payload=b"eight", update_id="owner-8")
        assert receiver.stage(head)
        assert [x.new_version for x in _poll(receiver, 12)] == [8]
        assert receiver.force_reroot([key]) == 1 and receiver.reroot_pending() == 1
        assert receiver.stage(head) is False  # equal to what we hold: the proof
        m = receiver.metrics()
        assert m["duplicates_revisited_for_resync"] == 1.0 and m["reroot_already_equal"] == 1.0
        assert receiver.reroot_pending() == 0 and m.get("duplicate_artifacts", 0.0) == 0.0
        # A known but NOT active head (staged earlier, then the tail was invalidated) re-roots under a resync.
        nine = _kf(key, version=9, lineage=1, term=3, checksum="sum-9", payload=b"nine", update_id="owner-9")
        assert receiver.stage(nine)
        receiver._invalidate_patch_tail(key)
        assert receiver.force_reroot([key]) == 1
        assert receiver.stage(nine) is True
        assert receiver.metrics()["reroot_forced"] >= 1.0
        assert [x.new_version for x in _poll(receiver, 14)] == [9] and bank.read(key) == b"nine"
    finally:
        receiver.close()


def test_owner_publication_lineage_follows_the_bank():
    """Round-14 P1 #1: a bridge whose mint counter is 0 for a key its bank
    holds at lineage 5 (hydrated / restored / re-dispatched owner) stamps
    lineage 5 on its folds and raises its counter; a higher counter stands."""
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge

    bridge = object.__new__(FederatedReLoRAAsyncBridge)
    bridge._lineage_epochs = {}
    key = ExpertStateKey(0, 3)
    bridge.lineage_provider = lambda k: 5 if k == key else 0
    assert bridge._publication_lineage(key) == 5 and bridge._lineage_epochs[key] == 5
    bridge._lineage_epochs[key] = 9
    assert bridge._publication_lineage(key) == 9
    bridge.lineage_provider = None
    assert bridge._publication_lineage(ExpertStateKey(0, 4)) == 0


def test_controller_wires_the_publication_lineage_provider():
    import inspect
    from mesh.model import federated_relora_controller

    src = inspect.getsource(federated_relora_controller)
    i = src.index("self.state_receiver = AsyncExpertStateReceiver(")
    assert "bridge.lineage_provider = lambda key: int(self.state_receiver.floors(key)[1])" in src[i:i + 4000]


def test_split_mode_applies_the_rest_of_the_selection_after_a_committed_error(monkeypatch):
    """Round-15 P1 #1: in split mode a CommittedInstallError on the first
    deferred apply must not stop the loop -- the second key's install has
    to run (it used to be reported activated with its bank still at v0)."""
    from mesh.runtime.async_expert_state import CommittedInstallError

    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    k1, k2 = ExpertStateKey(0, 1), ExpertStateKey(0, 2)
    bank = DoubleBufferedExpertState({k1: b"old", k2: b"old"}, versions={k1: 0, k2: 0},
                                     checksums={k1: "sum-0", k2: "sum-0"})

    def apply(prepared):
        bank.apply(prepared)
        if prepared.artifact.manifest.key == k1:
            raise CommittedInstallError("post-commit bookkeeping failed: boom")

    receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                        prepare=lambda a: a.payload, apply=apply)
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=k1, source=100, activation=104, payload=b"one"))
        assert receiver.stage(_artifact(key=k2, source=100, activation=104, payload=b"two"))
        for _ in range(80):
            receiver.poll(completed_step=104)
            if bank.read(k1) == b"one" and bank.read(k2) == b"two":
                break
            time.sleep(0.001)
        assert bank.read(k1) == b"one" and bank.read(k2) == b"two"
        assert (receiver.active_versions[k1], receiver.active_versions[k2]) == (1, 1)
        m = receiver.metrics()
        assert m.get("post_commit_bookkeeping_errors", 0.0) == 1.0 and m.get("apply_failures", 0.0) == 0.0
    finally:
        receiver.close()


def test_commit_boundary_covers_listeners_and_the_merged_post_commit_tail():
    """Round-15 P1 #2 (source contract): install listeners run inside a
    try/except after the bank write, and the merged path's readback audit +
    fence event sit inside the committed-error conversion."""
    import inspect
    from mesh.model import federated_relora, federated_relora_async

    src = inspect.getsource(federated_relora)
    i = src.index("for listener in self._install_listeners:")
    block = src[i:i + 900]
    assert "try:" in block and "except Exception as error:" in block and "install_listener_errors" in block
    # b129 OOM RCA: the merged path's commit + bookkeeping live in
    # `_install_cohort` (chunked commits, frame-free error records);
    # `apply_prepared_many` converts its outcome.
    src2 = inspect.getsource(federated_relora_async.FederatedReLoRAAsyncBridge._install_cohort)
    j = src2.index("self._post_commit_bookkeeping(prepared)")
    tail = src2[j:]
    # r37 A1.3: the merged path's readback audit is sampled per POLL
    # (`_audit_install_cohort`), not per member; it still sits inside the
    # committed-error conversion.
    assert tail.index("try:") < tail.index("self._audit_install_cohort(prepared_list)")
    assert "_record_cohort_bookkeeping_error(" in tail[tail.index("self._audit_install_cohort(prepared_list)"):]
    outer = inspect.getsource(federated_relora_async.FederatedReLoRAAsyncBridge.apply_prepared_many)
    assert "CommittedInstallError(" in outer and ") from _first_error" not in outer
    src3 = inspect.getsource(federated_relora_async.FederatedReLoRAAsyncBridge.apply_prepared)
    k = src3.index("_commit_or_die(")
    assert "raise CommittedInstallError(" in src3[k:]


def test_a_fatal_integrity_error_is_never_absorbed_by_the_receiver(monkeypatch):
    """Round-16 P1 #1: an installer exception marked ``fatal`` (the bank
    alpha tripwire) propagates out of poll() in split mode and in cohort
    mode instead of becoming a rollback or a recorded bookkeeping error."""
    import pytest

    class Tripwire(RuntimeError):
        fatal = True

    for mode in ("split", "cohort"):
        monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1" if mode == "split" else "0")
        monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1" if mode == "cohort" else "0")
        key = ExpertStateKey(0, 3)
        bank = DoubleBufferedExpertState({key: b"old"}, versions={key: 0}, checksums={key: "sum-0"})

        def boom(*_args, **_kw):
            raise Tripwire("bank alpha corruption after commit")

        receiver = AsyncExpertStateReceiver(active_versions=bank.versions, active_checksums=bank.checksums,
                                            prepare=lambda a: a.payload, apply=boom, apply_many=boom)
        try:
            receiver.poll(completed_step=100)
            assert receiver.stage(_artifact(key=key, source=100, activation=104, payload=b"new"))
            raised = False
            for _ in range(80):
                try:
                    receiver.poll(completed_step=104)
                except Tripwire:
                    raised = True
                    break
                time.sleep(0.001)
            assert raised, mode
            assert receiver.metrics().get("post_commit_bookkeeping_errors", 0.0) == 0.0
        finally:
            receiver.close()


def test_bridge_post_commit_order_restart_before_audit_and_fence_before_audit():
    """Round-16 P1 #2 (source contract): single path runs the readback audit
    AFTER the restart-protecting block; merged path records the fence
    event BEFORE the audit; both re-raise fatal errors unwrapped."""
    import inspect
    from mesh.model import federated_relora_async

    single = inspect.getsource(federated_relora_async.FederatedReLoRAAsyncBridge.apply_prepared)
    # F5 (start035): the restart-protecting finally lives in the shared
    # _post_commit_bookkeeping, which the single path calls before its audit.
    assert single.index("self._post_commit_bookkeeping(prepared)") < single.index(
        "self._audit_install_readback(prepared)"
    )
    shared = inspect.getsource(federated_relora_async.FederatedReLoRAAsyncBridge._post_commit_bookkeeping)
    assert shared.rindex("finally:") < shared.index("self._apply_restart_after_install_guarded(prepared)")
    assert 'if getattr(error, "fatal", False):' in single
    merged = inspect.getsource(federated_relora_async.FederatedReLoRAAsyncBridge._install_cohort)
    assert merged.index("self._last_activation_event = _event") < merged.index("self._audit_install_cohort(prepared_list)")
    assert 'if getattr(error, "fatal", False):' in merged and "raise fatal_error" in merged
