"""Failing-first tests for signed reputation counters and validator consequence bridge (Item 4).

Tests:
  - Per-identity counters by guard rejection reason
  - Progressive consequences: normal -> throttled -> quarantined -> revoke_recommended
  - Strict invariant: NEVER auto-revokes on a single event (even repeated rejects within 1 round!)
  - Recovery via accepted honest updates
  - Canonical CBOR + Ed25519 signing and verification of reputation records
  - Validator acting on a verified `revoke_recommended` record emits a canonical
    validator-quorum-signed `open_admission` revocation record that verifies under
    `open_admission.verify_revocation_record`
"""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.reputation import (
    GuardReputationTracker,
    act_on_reputation_record,
    build_signed_reputation_record,
    verify_signed_reputation_record,
)
from mesh.wire import ids


def _make_run_object_and_validators():
    seeds = {}
    vals = []
    for i in range(3):
        vid = f"v{i}"
        sk = SigningKey.generate()
        seeds[vid] = bytes(sk)
        vals.append({"validator_id": vid, "pubkey": bytes(sk.verify_key)})
    vals.sort(key=lambda e: e["validator_id"])
    ro = {
        "v": 2,
        "run_genesis_id": "1" * 32,
        "run_id": "2" * 32,
        "lineage_id": "3" * 32,
        "validator_quorum": {"v": 1, "threshold": 2, "validators": vals},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "quorum_threshold": 2,
            "validators": vals,
        },
    }
    return ro, seeds


def test_reputation_progression_and_never_revoke_on_one_event() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            throttle_after_rejections=2,
            quarantine_after_rejections=4,
            revoke_after_rejections=6,
            revoke_min_distinct_rounds=3,
            reputation_decay_per_accept_ppm=500_000,
        )
    )
    assert pol is not None
    tracker = GuardReputationTracker(pol)
    pid = ids.participant_id(bytes(SigningKey.generate().verify_key))

    # 1 event -> stays normal!
    st1 = tracker.record_rejection(pid, round_id=1, reason="guard_norm_outlier")
    assert st1.action == "normal" and not st1.quarantined and not st1.revoke_recommended

    # Even 10 rejections ALL inside round 1 (e.g. 10 fragments in 1 bad round) ->
    # per-round deduplication counts AT MOST 1 strike per round (H3 fix)!
    for _ in range(9):
        st = tracker.record_rejection(pid, round_id=1, reason="guard_norm_outlier")
    assert st.rejected_count == 1
    assert st.action == "normal"  # NOT throttled/quarantined/revoked on 1 round!
    assert not st.revoke_recommended

    # Round 2 rejection -> crosses throttle (2 distinct rounds)
    st_r2 = tracker.record_rejection(pid, round_id=2, reason="guard_direction")
    assert st_r2.action == "throttle" and not st_r2.quarantined and not st_r2.revoke_recommended

    # Rounds 3 & 4 -> crosses quarantine (4 distinct rounds) but still NOT revoke (needs 6)
    tracker.record_rejection(pid, round_id=3, reason="guard_direction")
    st_r4 = tracker.record_rejection(pid, round_id=4, reason="guard_direction")
    assert st_r4.action == "quarantine" and st_r4.quarantined and not st_r4.revoke_recommended

    # Rounds 5 & 6 -> reaches revoke_recommended (>= 6 rejections across >= 3 distinct rounds)
    tracker.record_rejection(pid, round_id=5, reason="guard_near_dup_cluster")
    st_r6 = tracker.record_rejection(pid, round_id=6, reason="guard_near_dup_cluster")
    assert st_r6.action == "revoke_recommended" and st_r6.revoke_recommended
    assert st_r6.reason_counts["guard_norm_outlier"] == 10
    assert st_r6.reason_counts["guard_direction"] == 3
    assert st_r6.reason_counts["guard_near_dup_cluster"] == 2

    # Honest peer with 1 transient rejection recovers to normal after accepted updates
    honest_pid = ids.participant_id(bytes(SigningKey.generate().verify_key))
    tracker.record_rejection(honest_pid, round_id=1, reason="guard_stale")
    tracker.record_rejection(honest_pid, round_id=2, reason="guard_stale")
    assert tracker.status(honest_pid).action == "throttle"
    tracker.record_acceptance(honest_pid, round_id=3)
    tracker.record_acceptance(honest_pid, round_id=4)
    assert tracker.status(honest_pid).action == "normal"
    assert tracker.status(honest_pid).weight_scale == 1.0


def test_signed_reputation_record_and_validator_revocation_bridge() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            throttle_after_rejections=2,
            quarantine_after_rejections=3,
            revoke_after_rejections=4,
            revoke_min_distinct_rounds=3,
        )
    )
    assert pol is not None
    ro, val_seeds = _make_run_object_and_validators()
    reporter_sk = SigningKey.generate()
    reporter_pub = bytes(reporter_sk.verify_key)
    bad_pid = ids.participant_id(bytes(SigningKey.generate().verify_key))

    tracker = GuardReputationTracker(pol)
    for r in (1, 2, 3, 4):
        tracker.record_rejection(bad_pid, round_id=r, reason="guard_direction")
    st = tracker.status(bad_pid)
    assert st.revoke_recommended

    binding = {
        "run_genesis_id": ro["run_genesis_id"],
        "run_id": ro["run_id"],
        "lineage_id": ro["lineage_id"],
    }
    raw_rec = build_signed_reputation_record(
        st,
        binding=binding,
        node_id=42,
        incarnation=1,
        signer_id="home-0",
        signer_seed=bytes(reporter_sk),
        recorded_at_ms=1_700_000_000_000,
    )

    # Verify with trusted reporter pubkey (within freshness window)
    verified = verify_signed_reputation_record(
        raw_rec,
        expected_binding=binding,
        trusted_reporter_pubkeys={"home-0": reporter_pub},
        now_ms=1_700_000_005_000,
    )
    assert verified["participant_id"] == bad_pid
    assert verified["action"] == "revoke_recommended"
    assert verified["rejected_count"] == 4
    assert verified["distinct_rejection_rounds"] == 4

    # Tampered signature or untrusted reporter fails closed
    with pytest.raises(ValueError):
        verify_signed_reputation_record(
            raw_rec,
            expected_binding=binding,
            trusted_reporter_pubkeys={"home-0": bytes(SigningKey.generate().verify_key)},
        )

    # Validator acts on signed reputation record -> emits canonical open_admission revocation record!
    decision = act_on_reputation_record(
        raw_rec,
        run_object=ro,
        trusted_reporter_pubkeys={"home-0": reporter_pub},
        validator_seeds=val_seeds,
        now_ms=1_700_000_005_000,
    )
    assert decision["action"] == "revoke"
    assert decision["revocation_record_raw"] is not None
    # Verify emitted revocation record directly through open_admission!
    rev_payload = OA.verify_revocation_record(decision["revocation_record_raw"], run_object=ro)
    assert rev_payload["participant_id"] == bad_pid
    assert rev_payload["min_incarnation"] == 1
    assert "update_guards" in rev_payload["reason"]
