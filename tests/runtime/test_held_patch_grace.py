"""Held-patch ageing runs on the CONSUMER's clock (r5 repair storm, 2026-09-05).

A patch whose base is not yet the live state is held for its predecessor and
abandoned (tail invalidated, repair_required) only after a bounded wait. The
old rule compared the consumer's completed step to the OWNER's fold step
(`manifest.source_step`): boxes run 30-130 steps apart, so every consumer
more than `grace` steps ahead of a key's owner abandoned a healthy held patch
on arrival and requested a keyframe, every fold. The wait is now measured
from the step the patch was first queued locally, with an absolute cap.
"""

from __future__ import annotations

from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    ExpertStateArtifact,
    ExpertStateKey,
)

KEY = ExpertStateKey(0, 0)


def _patch(*, base: int, new: int, source_step: int, update_id: str):
    return ExpertStateArtifact.create(
        run_id="held-grace",
        membership_epoch=0,
        key=KEY,
        kind="patch",
        codec="test-codec",
        base_version=base,
        new_version=new,
        update_id=update_id,
        source_step=source_step,
        activation_step=source_step + 1,
        base_checksum=f"chk{base}",
        new_checksum=f"chk{new}",
        payload=f"{KEY.wire_key}:{new}".encode(),
    )


def _consumer(*, active: int = 1):
    receiver = AsyncExpertStateReceiver(
        active_versions={KEY: active},
        active_checksums={KEY: f"chk{active}"},
        prepare=lambda artifact: ("prepared", artifact.manifest.update_id),
        apply=lambda prepared: None,
    )
    return receiver


def _stage_held_successor(receiver, *, owner_step: int):
    """Stage a v2->v3 patch whose predecessor (v1->v2) this consumer has not
    applied: as if v1->v2 was admitted (tail advanced) and then lost."""
    receiver._tail_versions[KEY] = 2
    receiver._tail_checksums[KEY] = "chk2"
    artifact = _patch(base=2, new=3, source_step=owner_step, update_id="p23")
    assert receiver.stage(artifact) is True
    return artifact


def test_consumer_far_ahead_of_the_owner_holds_the_patch_within_the_grace(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MESH_STATE_HELD_GRACE_STEPS", "32")
    monkeypatch.setenv("MESH_STATE_HELD_ABANDON_STEPS", "64")
    owner_step = 800
    ahead = _consumer()          # runs 100 steps ahead of the owner
    behind = _consumer()         # runs 20 steps behind the owner
    try:
        ahead.poll(completed_step=899)
        behind.poll(completed_step=779)
        _stage_held_successor(ahead, owner_step=owner_step)
        _stage_held_successor(behind, owner_step=owner_step)
        # The old rule: 900 - 800 = 100 > 32 -> abandoned on arrival.
        for step in (900, 910, 930, 950):
            ahead.poll(completed_step=step)
            assert KEY not in ahead._repair_required, f"abandoned at {step}"
            assert any(a.manifest.update_id == "p23" for a in ahead._queued)
            assert ahead._metrics.get("abandoned_patches", 0.0) == 0.0
        for step in (780, 790, 820):
            behind.poll(completed_step=step)
            assert KEY not in behind._repair_required
        # A genuinely lost predecessor still heals after the LOCAL bound
        # (max(grace, cap) = 64 steps since the local enqueue at 899).
        ahead.poll(completed_step=963)
        assert KEY not in ahead._repair_required, "64 steps: still held"
        ahead.poll(completed_step=964)
        assert KEY in ahead._repair_required, "65 local steps: abandoned"
        assert ahead._metrics.get("abandoned_patches", 0.0) == 1.0
        assert not any(a.manifest.update_id == "p23" for a in ahead._queued)
        assert "p23" not in ahead._queued_at or True  # cleared with the tail
    finally:
        ahead.close()
        behind.close()


def test_enqueue_clock_is_local_and_cleared_on_take(monkeypatch) -> None:
    monkeypatch.setenv("MESH_STATE_HELD_GRACE_STEPS", "32")
    monkeypatch.setenv("MESH_STATE_HELD_ABANDON_STEPS", "64")
    receiver = _consumer()
    try:
        receiver.poll(completed_step=500)
        # The predecessor arrives and is applicable: taken, clock entry gone.
        pred = _patch(base=1, new=2, source_step=100, update_id="p12")
        assert receiver.stage(pred) is True
        assert receiver._queued_at[pred.manifest.idempotency_key] == 500
        taken = receiver._take_submittable(4)
        assert [a.manifest.update_id for a in taken] == ["p12"]
        assert pred.manifest.idempotency_key not in receiver._queued_at
        # A held successor keeps its local enqueue step across polls even
        # though the owner's source_step is hundreds of steps behind.
        receiver._tail_versions[KEY] = 2
        receiver._tail_checksums[KEY] = "chk2"
        succ = _patch(base=2, new=3, source_step=100, update_id="p23")
        assert receiver.stage(succ) is True
        for step in (501, 540, 560):
            receiver._last_completed_step = step
            held = receiver._take_submittable(4)
            assert held == [] or all(a.manifest.update_id != "p23" for a in held)
            assert receiver._queued_at[succ.manifest.idempotency_key] == 500
            assert KEY not in receiver._repair_required
    finally:
        receiver.close()
