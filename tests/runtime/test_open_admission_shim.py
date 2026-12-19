"""Unit tests for the unified validator-quorum open-admission record, simulator admission service, and ownerless auto-learner syncer."""
from __future__ import annotations

import os
import time
import unittest
from unittest import mock

from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig
from mesh.sim.admission_service import ValidatorAdmissionAuthority
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _make_quorum(n: int = 3, threshold: int = 2):
    seeds = {}
    validators = []
    for i in range(n):
        vid = f"val-{i}"
        sk = SigningKey.generate()
        seeds[vid] = bytes(sk)
        validators.append({"validator_id": vid, "pubkey": bytes(sk.verify_key)})
    quorum = {"v": 1, "threshold": threshold, "validators": validators}
    return quorum, seeds


def _make_run_object(quorum, *, max_nodes: int = 1000, spark_cap: int = 700, mac_cap: int = 300):
    return {
        "run_genesis_id": "a" * 64,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "validator_quorum": quorum,
        "open_admission": {
            "v": 1,
            "enabled": True,
            "default_record_ttl_ms": 3_600_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
            "max_nodes": max_nodes,
            "class_limits": {
                "spark-gb10-128": spark_cap,
                "m5max-128": mac_cap,
            },
            "allow_zero_learners": True,
        },
    }


class TestOpenAdmissionUnified(unittest.TestCase):
    def test_sign_and_verify_quorum_record_with_and_without_attestation_ref(self):
        quorum, seeds = _make_quorum(3, 2)
        ro = _make_run_object(quorum)
        node_sk = SigningKey.generate()
        node_pub = bytes(node_sk.verify_key)
        pid = ids.participant_id(node_pub)
        now_ms = int(time.time_ns() // 1_000_000)

        # With optional opaque attestation_ref
        raw = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=node_pub,
            capacity_class="spark-gb10-128",
            validator_seeds={"val-0": seeds["val-0"], "val-2": seeds["val-2"]},
            incarnation_min=1,
            incarnation_max=50,
            admitted_at_ms=now_ms,
            expires_at_ms=now_ms + 60_000,
            attestation_ref=b"opaque-future-ref",
        )
        verified = OA.verify_admission_record(
            raw,
            run_object=ro,
            now_ms=now_ms + 1_000,
            participant_id=pid,
            node_pubkey=node_pub,
            incarnation=1,
            capacity_class="spark-gb10-128",
        )
        self.assertEqual(verified["participant_id"], pid)
        self.assertEqual(verified["attestation_ref"], b"opaque-future-ref")

        # Without ANY attestation field (must verify everywhere)
        raw_bare = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=node_pub,
            capacity_class="spark-gb10-128",
            validator_seeds={"val-0": seeds["val-0"], "val-1": seeds["val-1"]},
            incarnation_min=1,
            incarnation_max=50,
            admitted_at_ms=now_ms,
            expires_at_ms=now_ms + 60_000,
        )
        verified_bare = OA.verify_admission_record(
            raw_bare,
            run_object=ro,
            now_ms=now_ms + 1_000,
            participant_id=pid,
            node_pubkey=node_pub,
            incarnation=1,
            capacity_class="spark-gb10-128",
        )
        self.assertNotIn("attestation_digest", verified_bare)
        self.assertNotIn("attestation_ref", verified_bare)

    def test_fail_closed_insufficient_quorum_expiry_incarnation_revocation(self):
        quorum, seeds = _make_quorum(3, 2)
        ro = _make_run_object(quorum)
        node_pub = bytes(SigningKey.generate().verify_key)
        pid = ids.participant_id(node_pub)
        now_ms = 1_700_000_000_000
        # 1 sig < threshold 2
        raw_low = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=node_pub,
            capacity_class="m5max-128",
            validator_seeds={"val-0": seeds["val-0"]},
            incarnation_min=1,
            incarnation_max=10,
            admitted_at_ms=now_ms,
            expires_at_ms=now_ms + 60_000,
        )
        with self.assertRaises(DynError) as cm:
            OA.verify_admission_record(raw_low, run_object=ro, now_ms=now_ms + 10)
        self.assertEqual(cm.exception.status, D.REFUSED_SIGNATURE)

        # Valid quorum, check expiry, incarnation, revocation, kill switch
        raw = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=node_pub,
            capacity_class="m5max-128",
            validator_seeds={"val-0": seeds["val-0"], "val-1": seeds["val-1"]},
            incarnation_min=2,
            incarnation_max=5,
            admitted_at_ms=now_ms,
            expires_at_ms=now_ms + 60_000,
        )
        with self.assertRaises(DynError) as cm:
            OA.verify_admission_record(raw, run_object=ro, now_ms=now_ms + 60_000)
        self.assertEqual(cm.exception.status, D.TOKEN_REJECTED)

        with self.assertRaises(DynError) as cm:
            OA.verify_admission_record(raw, run_object=ro, now_ms=now_ms + 10, incarnation=1)
        self.assertEqual(cm.exception.status, D.REFUSED_CAPACITY)

        rev_raw = OA.build_revocation_record(
            run_object=ro,
            participant_id=pid,
            revoked_at_ms=now_ms + 5,
            reason="unit-revoke",
            validator_seeds={"val-0": seeds["val-0"], "val-2": seeds["val-2"]},
        )
        rev_doc = OA.verify_revocation_record(rev_raw, run_object=ro, participant_id=pid)
        self.assertEqual(rev_doc["participant_id"], pid)

        # Per-process env switches cannot override sealed RunObject selection (M1)
        with mock.patch.dict(os.environ, {"MESH_OPEN_ADMISSION": "0", "MESH_OPEN_ADMISSION_DISABLE": "1"}):
            self.assertTrue(OA.is_open_admission(ro))
        ro_off = dict(ro, open_admission=dict(ro["open_admission"], enabled=False))
        self.assertFalse(OA.is_open_admission(ro_off))
        with self.assertRaises(DynError) as cm:
            OA.verify_admission_record(raw, run_object=ro_off, now_ms=now_ms + 10)
        self.assertEqual(cm.exception.status, D.REFUSED_POLICY)

    def test_validator_authority_policy_limits_and_revocation(self):
        quorum, seeds = _make_quorum(3, 2)
        ro = _make_run_object(quorum, max_nodes=2, spark_cap=1, mac_cap=2)
        ctrl_seed = bytes(SigningKey.generate())
        auth = ValidatorAdmissionAuthority(
            run_object=ro,
            run_dir=None,
            control_service_seed=ctrl_seed,
            validator_seeds=seeds,
        )
        p1 = bytes(SigningKey.generate().verify_key)
        p2 = bytes(SigningKey.generate().verify_key)
        p3 = bytes(SigningKey.generate().verify_key)
        g1 = auth.admit(node_pubkey=p1, capacity_class="spark-gb10-128")
        # Record produced by ValidatorAdmissionAuthority verifies under canonical OA verifier
        verified = OA.verify_admission_record(
            g1.record_bytes,
            run_object=ro,
            participant_id=g1.participant_id,
            node_pubkey=p1,
            incarnation=1,
            capacity_class="spark-gb10-128",
        )
        self.assertEqual(verified["record_id"], g1.record_id)
        # Per-class limit for spark is 1
        with self.assertRaises(DynError) as cm:
            auth.admit(node_pubkey=p2, capacity_class="spark-gb10-128")
        self.assertEqual(cm.exception.status, D.REFUSED_CAPACITY)
        # m5max still has capacity
        g2 = auth.admit(node_pubkey=p2, capacity_class="m5max-128")
        # Fleet max_nodes=2 reached
        with self.assertRaises(DynError) as cm:
            auth.admit(node_pubkey=p3, capacity_class="m5max-128")
        self.assertEqual(cm.exception.status, D.REFUSED_CAPACITY)
        # Release p1 -> p3 can join
        auth.release(g1.participant_id)
        g3 = auth.admit(node_pubkey=p3, capacity_class="spark-gb10-128")
        self.assertEqual(g3.capacity_class, "spark-gb10-128")
        # Revoke p2 -> produces validator-signed revocation record & refused permanently
        rev_raw = auth.revoke(g2.participant_id)
        rev_doc = OA.verify_revocation_record(rev_raw, run_object=ro, participant_id=g2.participant_id)
        self.assertEqual(rev_doc["participant_id"], g2.participant_id)
        with self.assertRaises(DynError) as cm:
            auth.admit(node_pubkey=p2, capacity_class="m5max-128")
        self.assertEqual(cm.exception.status, D.REVOKED)

    def test_trunk_syncer_allows_ownerless_auto_learners_with_kill_switch(self):
        cfg = SyncerLoopConfig(auto_learners=True, quorum_owners=0, min_cohort=1, auto_learner_max_tokens=16384)
        self.assertEqual(cfg.quorum_owners, 0)
        with self.assertRaises(ValueError):
            SyncerLoopConfig(auto_learners=False, quorum_owners=0, min_cohort=1)
        with mock.patch.dict(os.environ, {"MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS": "0"}):
            with self.assertRaises(ValueError):
                SyncerLoopConfig(auto_learners=True, quorum_owners=0, min_cohort=1)


if __name__ == "__main__":
    unittest.main()
