"""WS-B F3: serialize-once evidence artifacts (MESH_EVIDENCE_SERIALIZE_ONCE).

Flag off must be byte-identical to the historical path: no cache attribute,
every to_bytes() re-serializes, queue accounting counts exactly wire_bytes.
Flag on must cache the frame at construction, return the identical bytes,
and account the extra resident copy in the publisher's queue byte budget.
"""

from __future__ import annotations

import torch

from mesh.runtime.async_expert_state import (
    AsyncExpertStatePublisher,
    ExpertStateKey,
    StepByteTokenBucket,
)
from mesh.runtime.federated_relora_evidence import (
    FederatedHeadEvidence,
    encode_federated_head_evidence,
)


def _artifact(seed: int = 0) -> FederatedHeadEvidence:
    torch.manual_seed(seed)
    row = torch.randn(16, dtype=torch.float32)
    encoded = encode_federated_head_evidence(
        row,
        run_id="serialize-once",
        membership_epoch=0,
        key=ExpertStateKey(0, 0),
        composer_id=0,
        base_version=3,
        snapshot_sequence=7,
        source_step=11,
        assignment_count=2,
        total_assignment_count=5,
        codec="bf16",
        block_size=1,
        # Pinned: source_wall_ms is wall-clock at encode by design (the
        # skew governor's freshness stamp), so two _artifact() builds
        # straddling a millisecond boundary would differ in one header
        # digit and flake the byte-parity assertions. The cache under test
        # is orthogonal to the stamp.
        source_wall_ms=1_754_000_000_000,
    )
    return encoded.artifact


def test_flag_off_has_no_cache_and_reserializes(monkeypatch) -> None:
    monkeypatch.delenv("MESH_EVIDENCE_SERIALIZE_ONCE", raising=False)
    artifact = _artifact()
    assert getattr(artifact, "_wire_frame", None) is None
    first = artifact.to_bytes()
    second = artifact.to_bytes()
    assert first == second
    # Uncached: each call builds a fresh bytes object.
    assert first is not second
    assert artifact.wire_bytes == len(first)
    assert artifact.resident_bytes == artifact.wire_bytes


def test_flag_on_caches_identical_bytes_at_construction(monkeypatch) -> None:
    monkeypatch.delenv("MESH_EVIDENCE_SERIALIZE_ONCE", raising=False)
    baseline = _artifact().to_bytes()
    monkeypatch.setenv("MESH_EVIDENCE_SERIALIZE_ONCE", "1")
    artifact = _artifact()
    cached = artifact.to_bytes()
    # Byte parity with the uncached serialization, and a single build.
    assert cached == baseline
    assert artifact.to_bytes() is cached
    assert artifact.wire_bytes == len(cached)
    assert artifact.resident_bytes == len(cached) + len(artifact.payload)
    # from_bytes of the cached frame round-trips (and itself caches).
    reparsed = FederatedHeadEvidence.from_bytes(cached)
    assert reparsed.to_bytes() == baseline
    assert reparsed.manifest == artifact.manifest


def _publisher(max_queue_bytes: int) -> AsyncExpertStatePublisher:
    return AsyncExpertStatePublisher(
        send=lambda artifact: "ok",
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1_000_000.0,
            capacity_bytes=1_000_000,
        ),
        max_queue_bytes=max_queue_bytes,
    )


def test_queue_budget_counts_wire_bytes_when_flag_off(monkeypatch) -> None:
    monkeypatch.delenv("MESH_EVIDENCE_SERIALIZE_ONCE", raising=False)
    artifact = _artifact()
    publisher = _publisher(max_queue_bytes=1 << 20)
    assert publisher.enqueue(artifact, priority=1.0, deadline_step=100)
    assert publisher.metrics()["queue_bytes"] == float(artifact.wire_bytes)
    publisher.close()


def test_queue_budget_counts_resident_bytes_when_cached(monkeypatch) -> None:
    monkeypatch.setenv("MESH_EVIDENCE_SERIALIZE_ONCE", "1")
    artifact = _artifact()
    assert artifact.resident_bytes > artifact.wire_bytes
    publisher = _publisher(max_queue_bytes=1 << 20)
    assert publisher.enqueue(artifact, priority=1.0, deadline_step=100)
    assert publisher.metrics()["queue_bytes"] == float(artifact.resident_bytes)
    publisher.close()

    # And admission respects the resident size: a budget large enough for
    # the wire frame but not for frame+payload must reject.
    tight = _publisher(max_queue_bytes=artifact.wire_bytes + 1)
    rejected = _artifact(seed=1)
    assert not tight.enqueue(rejected, priority=1.0, deadline_step=100)
    assert tight.metrics()["queue_rejected"] == 1.0
    tight.close()


def test_pop_and_requeue_accounting_stays_balanced(monkeypatch) -> None:
    monkeypatch.setenv("MESH_EVIDENCE_SERIALIZE_ONCE", "1")
    failures = {"left": 1}

    def flaky_send(_artifact):
        if failures["left"] > 0:
            failures["left"] -= 1
            raise RuntimeError("transient")
        return "ok"

    publisher = AsyncExpertStatePublisher(
        send=flaky_send,
        bucket=StepByteTokenBucket(
            refill_bytes_per_step=1_000_000.0,
            capacity_bytes=1_000_000,
        ),
    )
    artifact = _artifact()
    assert publisher.enqueue(artifact, priority=1.0, deadline_step=100)
    import time

    for step in range(1, 50):
        completed, failed = publisher.poll(completed_step=step)
        if completed:
            break
        time.sleep(0.01)
    assert completed and not failed
    # Every reservation/release used the same accounting unit.
    assert publisher.metrics()["queue_bytes"] == 0.0
    publisher.close()
