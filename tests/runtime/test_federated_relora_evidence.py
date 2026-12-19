from __future__ import annotations

import time

import pytest
import torch

from mesh.runtime.async_expert_state import (
    AsyncExpertStatePublisher,
    ExpertStateKey,
    StepByteTokenBucket,
)
from mesh.runtime.federated_relora_evidence import (
    FederatedHeadEvidence,
    FederatedHeadEvidenceError,
    FederatedHeadEvidenceInbox,
    encode_federated_head_evidence,
)


def _encode(
    *,
    composer_id: int = 0,
    sequence: int = 0,
    base_version: int = 7,
    codec: str = "hq4",
    factor_row: torch.Tensor | None = None,
    error_feedback: torch.Tensor | None = None,
):
    row = (
        torch.linspace(-1.0, 1.0, 64)
        if factor_row is None
        else factor_row
    )
    return encode_federated_head_evidence(
        row,
        run_id="test",
        membership_epoch=3,
        key=ExpertStateKey(2, 5),
        composer_id=composer_id,
        base_version=base_version,
        snapshot_sequence=sequence,
        source_step=11,
        assignment_count=13,
        total_assignment_count=101,
        codec=codec,
        block_size=16,
        rotation_seed=19,
        error_feedback=error_feedback,
    )


@pytest.mark.parametrize("codec", ["bf16", "hq4"])
def test_evidence_frame_roundtrip(codec: str) -> None:
    encoded = _encode(codec=codec)
    restored = FederatedHeadEvidence.from_bytes(encoded.artifact.to_bytes())
    decoded = restored.decode_factor_row()

    torch.testing.assert_close(decoded, encoded.reconstructed)
    assert restored.manifest.codec == codec
    assert restored.manifest.rotation_seed == 19
    assert restored.manifest.total_assignment_count == 101
    assert restored.manifest.idempotency_key == encoded.artifact.manifest.idempotency_key


def test_hq4_error_feedback_preserves_the_corrected_update() -> None:
    row = torch.randn(64)
    residual = torch.randn(64) * 0.01
    encoded = _encode(
        codec="hq4",
        factor_row=row,
        error_feedback=residual,
    )
    reconstructed = encoded.artifact.decode_factor_row().float()

    torch.testing.assert_close(
        reconstructed + encoded.next_error_feedback.float(),
        row + residual,
        atol=4e-3,
        rtol=4e-3,
    )
    assert encoded.wire_error_norm > 0.0


def test_evidence_inbox_enforces_quorum_and_monotonic_sequences() -> None:
    inbox = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=2,
    )
    first = _encode(composer_id=0, sequence=0).artifact
    second = _encode(composer_id=1, sequence=0).artifact

    assert inbox.offer(first)
    assert not inbox.offer(first)
    assert not inbox.ready(first.manifest.key, base_version=7, min_participants=2)
    assert inbox.offer(second)
    assert inbox.ready(first.manifest.key, base_version=7, min_participants=2)
    cohort = inbox.take(
        first.manifest.key,
        base_version=7,
        min_participants=2,
    )
    assert tuple(item.manifest.composer_id for item in cohort if item is not None) == (
        0,
        1,
    )

    # CONTRACT UPDATE (2026-08-23 burn-down): the non-advancing-sequence
    # RAISE was downgraded on 2026-08-06 -- WAN reordering makes this a
    # normal transport event and raising killed the fleet at the first
    # 4-box checkpoint. The current contract: reject loudly, never admit.
    assert not inbox.offer(
        _encode(
            composer_id=0,
            sequence=0,
            base_version=8,
        ).artifact
    )
    assert inbox.stale_sequence_rejects >= 1


def test_evidence_inbox_checkpoint_preserves_partial_cohort_and_replay_guard() -> None:
    inbox = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=2,
    )
    artifact = _encode(composer_id=0, sequence=4).artifact
    assert inbox.offer(artifact)

    restored = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=2,
    )
    restored.load_state_dict(inbox.state_dict())

    assert restored.pending_count == 1
    assert restored.available() == ((artifact.manifest.key, 7),)
    assert not restored.offer(artifact)
    # Same 2026-08-06 downgrade as above: reject, never raise.
    assert not restored.offer(
            _encode(
                composer_id=0,
                sequence=3,
                base_version=8,
            ).artifact
        )


def test_evidence_uses_generic_bounded_publisher() -> None:
    sent: list[FederatedHeadEvidence] = []
    publisher = AsyncExpertStatePublisher(
        send=lambda artifact: sent.append(artifact),
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1_000_000,
            capacity_bytes=1_000_000,
        ),
    )
    artifact = _encode().artifact
    try:
        assert publisher.enqueue(artifact, priority=1.0, deadline_step=20)
        for step in range(12, 21):
            publisher.poll(completed_step=step)
            if sent:
                break
            time.sleep(0.001)
        assert sent == [artifact]
    finally:
        publisher.close()


def test_evidence_detects_payload_corruption() -> None:
    artifact = _encode().artifact
    frame = bytearray(artifact.to_bytes())
    frame[-1] ^= 1

    with pytest.raises(FederatedHeadEvidenceError, match="checksum"):
        FederatedHeadEvidence.from_bytes(bytes(frame))


def test_prereduced_checkpoint_roundtrip_survives_load() -> None:
    # REGRESSION (2026-09-01 five-owner resume refusal): admit() for
    # delta_prereduced bumps only PARTICIPANT sequences, and
    # snapshot_sequence is the max member sequence — the old load check
    # compared the composer's watermark against snapshot_sequence and
    # refused every checkpoint holding a pending prereduced artifact.
    inbox = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=4,
    )
    art = _encode(composer_id=0, sequence=6).artifact
    art = encode_federated_head_evidence(
        torch.linspace(-1.0, 1.0, 64),
        run_id="test",
        membership_epoch=3,
        key=ExpertStateKey(2, 5),
        composer_id=1,
        base_version=7,
        snapshot_sequence=6,
        source_step=11,
        assignment_count=13,
        total_assignment_count=101,
        codec="hq4",
        block_size=16,
        rotation_seed=19,
        semantics="delta_prereduced",
        participants=(1, 2),
        participant_sequences=(5, 6),
        participant_counts=(1, 1),
        participant_anchor_sequences=(0, 0),
    ).artifact
    assert inbox.offer(art)
    state = inbox.state_dict()
    fresh = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=4,
    )
    fresh.load_state_dict(state)  # must NOT raise
    assert fresh.contributor_ids(art.manifest.key, base_version=7)


def test_resume_shed_drops_torn_rows_only_when_flagged(monkeypatch) -> None:
    inbox = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=2,
    )
    art = _encode(composer_id=0, sequence=5).artifact
    assert inbox.offer(art)
    state = inbox.state_dict()
    # Tamper: rewind the sequence map below the artifact (a genuinely
    # torn checkpoint).
    state["latest_sequences"] = [
        (layer, expert, composer, 3)
        for layer, expert, composer, _ in state["latest_sequences"]
    ]
    fresh = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=2,
    )
    monkeypatch.delenv("MESH_RELORA_EVIDENCE_RESUME_SHED", raising=False)
    with pytest.raises(FederatedHeadEvidenceError):
        fresh.load_state_dict(state)
    monkeypatch.setenv("MESH_RELORA_EVIDENCE_RESUME_SHED", "1")
    shed = FederatedHeadEvidenceInbox(
        run_id="test",
        membership_epoch=3,
        world_size=2,
    )
    shed.load_state_dict(state)
    # Torn row dropped; its exact identity is quarantined by the replay
    # map, but a FRESH sequence from the same composer still admits.
    assert not shed.contributor_ids(art.manifest.key, base_version=7)
    assert not shed.offer(art)
    newer = _encode(composer_id=0, sequence=9).artifact
    assert shed.offer(newer)
