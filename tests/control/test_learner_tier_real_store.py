"""Real-etcd tests for Findings 1, 3, 5, 6, 8, 9 (Step 1)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.control import learner_tier as LT
from mesh.control import open_admission as OA
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D
from tests.control._real_etcd import running_etcd


def _make_validators(n: int = 3):
    seeds = {}
    entries = []
    for i in range(n):
        seed = bytes([0xA0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        seeds[vid] = seed
        entries.append({"validator_id": vid, "pubkey": pub})
    entries.sort(key=lambda e: e["validator_id"])
    return seeds, entries


def _make_run_object(validators, *, session_lease_ms: int = 20_000, vouch_period_ms: int = 10_000, max_per_relay: int = 6000):
    return {
        "v": 2,
        "run_genesis_id": "1" * 64,
        "run_id": "2" * 32,
        "lineage_id": "3" * 64,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "timing": {"max_skew": 5_000, "T_stale": 60_000},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
        "learner_tier": LT.default_policy(
            enabled=True,
            session_lease_ms=session_lease_ms,
            vouch_period_ms=vouch_period_ms,
            max_learners_per_relay=max_per_relay,
            allow_zero_learners=True,
        ),
    }


def _seed_pair(tag: int) -> tuple[bytes, bytes, str]:
    seed = ids.sha256(f"seed-{tag}".encode())
    pub = bytes(SigningKey(seed).verify_key.encode())
    return seed, pub, ids.participant_id(pub)


def test_env_kill_switch_cannot_flip_sealed_tier_mid_run(monkeypatch):
    """Finding 3: sealed run object selects tier; env var must not flip is_enabled or heads."""
    _, ventries = _make_validators(3)
    ro = _make_run_object(ventries)
    monkeypatch.setenv("MESH_LEARNER_TIER_DISABLE", "1")
    assert LT.is_enabled(ro) is True
    assert LT.allow_zero_learners_enabled(ro) is True
    assert LT.head_excludes_key(ro, "grants", "grant-index/abc") is True


def test_real_store_writes_unified_admission_and_revocation(tmp_path: Path):
    """Findings 1, 8, 9: real EtcdControlStore writes, unified open_admission record (with and without attestation_digest), no constructor validator override."""
    vseeds, ventries = _make_validators(3)
    ro = _make_run_object(ventries)
    qseeds = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    now_ms = int(time.time() * 1000)

    relay_seed, relay_pub, _ = _seed_pair(1)
    relay_peer = ids.peer_id(relay_pub)
    l1_seed, l1_pub, l1_pid = _seed_pair(10)
    l2_seed, l2_pub, l2_pid = _seed_pair(11)

    # Record 1: built by open_admission WITHOUT attestation_digest (optional opaque ref)
    admit1 = OA.build_admission_record(
        run_object=ro,
        participant_id=l1_pid,
        node_pubkey=l1_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=qseeds,
    )
    # Record 2: built by open_admission WITH attestation_digest
    admit2 = OA.build_admission_record(
        run_object=ro,
        participant_id=l2_pid,
        node_pubkey=l2_pub,
        capacity_class="m5max-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=ids.sha256(b"opaque-ref"),
        validator_seeds=qseeds,
    )

    with running_etcd(tmp_path, name="f1") as (store, _url, _proc):
        # No validators= override: must extract strictly from sealed RunObject.
        adm_store = LT.LearnerAdmissionStore(store, ro)
        adm_store.put_admission_record(l1_pid, admit1, now_ms=now_ms)
        adm_store.put_admission_record(l2_pid, admit2, now_ms=now_ms)

        pub = LT.RelayVouchPublisher(store, ro, relay_seed=relay_seed, admission_store=adm_store)
        pub.start()
        try:
            hb1 = LT.sign_session_heartbeat(ro, learner_seed=l1_seed, incarnation=1, session_seq=1, time_unix_ms=now_ms, relay_peer_id=relay_peer, session_nonce=b"\x11" * 16)
            hb2 = LT.sign_session_heartbeat(ro, learner_seed=l2_seed, incarnation=1, session_seq=1, time_unix_ms=now_ms, relay_peer_id=relay_peer, session_nonce=b"\x22" * 16)
            pub.handle_heartbeat(hb1)
            pub.handle_heartbeat(hb2)
            vouch = pub.commit_vouch()
            assert vouch["session_count"] == 2

            verifier = LT.LearnerAuthVerifier(
                store,
                ro,
                active_relays=lambda: {relay_peer: relay_pub},
                admission_store=adm_store,
            )
            p1 = pub.proof_for(l1_pid, 1)
            p2 = pub.proof_for(l2_pid, 1)
            assert p1 is not None and p2 is not None
            v1 = verifier.verify(p1, participant_id=l1_pid, incarnation=1, now_ms=now_ms)
            v2 = verifier.verify(p2, participant_id=l2_pid, incarnation=1, now_ms=now_ms)
            assert v1.participant_id == l1_pid and v1.capacity_class == "spark-gb10-128"
            assert v2.participant_id == l2_pid and v2.capacity_class == "m5max-128"

            # Revoke l1 via open_admission's own writer directly (does NOT touch learner-revocation/epoch!)
            rev1 = OA.build_revocation_record(
                run_object=ro,
                participant_id=l1_pid,
                revoked_at_ms=now_ms,
                reason="test-revoke",
                validator_seeds=qseeds,
            )
            oa_reader = OA.OpenAdmissionStoreReader(store, ro)
            oa_reader.put_revocation_record(rev1, l1_pid)

            with pytest.raises(DynError) as ei:
                verifier.verify(p1, participant_id=l1_pid, incarnation=1, now_ms=now_ms)
            assert ei.value.status == D.REVOKED

            # Relay commit must evict l1 even though revocation came from OA writer directly.
            vouch2 = pub.commit_vouch()
            assert vouch2["session_count"] == 1
            assert pub.proof_for(l1_pid, 1) is None
            assert pub.proof_for(l2_pid, 1) is not None
        finally:
            pub.stop(revoke_lease=True)


def test_real_store_relay_regrants_lease_after_lapse(tmp_path: Path):
    """Finding 5: after lease expiration in real etcd, relay re-grants lease and resumes vouching."""
    vseeds, ventries = _make_validators(3)
    ro = _make_run_object(ventries, session_lease_ms=5_000, vouch_period_ms=1_000)
    qseeds = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    relay_seed, relay_pub, _ = _seed_pair(2)
    relay_peer = ids.peer_id(relay_pub)
    l_seed, l_pub, l_pid = _seed_pair(20)
    now_ms = int(time.time() * 1000)
    admit = OA.build_admission_record(
        run_object=ro,
        participant_id=l_pid,
        node_pubkey=l_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=qseeds,
    )

    with running_etcd(tmp_path, name="f5") as (store, _url, _proc):
        adm_store = LT.LearnerAdmissionStore(store, ro)
        adm_store.put_admission_record(l_pid, admit, now_ms=now_ms)
        pub = LT.RelayVouchPublisher(store, ro, relay_seed=relay_seed, admission_store=adm_store)
        old_lease = pub.start()
        try:
            hb1 = LT.sign_session_heartbeat(ro, learner_seed=l_seed, incarnation=1, session_seq=1, time_unix_ms=int(time.time() * 1000), relay_peer_id=relay_peer, session_nonce=b"\x33" * 16)
            pub.handle_heartbeat(hb1)
            pub.commit_vouch()

            # Simulate lease lapse by revoking the lease out-of-band on real etcd (identical to TTL expiry).
            store.lease_revoke(old_lease)
            assert store.lease_ttl(old_lease) <= 0

            # Next heartbeat + commit_vouch MUST recover automatically with a brand-new lease!
            now2 = int(time.time() * 1000)
            hb2 = LT.sign_session_heartbeat(ro, learner_seed=l_seed, incarnation=1, session_seq=2, time_unix_ms=now2, relay_peer_id=relay_peer, session_nonce=b"\x33" * 16)
            pub.handle_heartbeat(hb2)
            vouch = pub.commit_vouch()
            assert pub.lease_id != old_lease
            assert pub.lease_id > 0
            assert int(vouch["relay_lease_id"]) == pub.lease_id

            verifier = LT.LearnerAuthVerifier(
                store,
                ro,
                active_relays=lambda: {relay_peer: relay_pub},
                admission_store=adm_store,
            )
            proof = pub.proof_for(l_pid, 1)
            assert proof is not None
            verified = verifier.verify(proof, participant_id=l_pid, incarnation=1, now_ms=now2)
            assert verified.participant_id == l_pid
        finally:
            pub.stop(revoke_lease=True)


def test_real_store_5000_sessions_with_revocations_never_exceeds_txn_limit(tmp_path: Path):
    """Finding 6: 5,000 sessions per relay with active revocations/fences commits cleanly on real etcd."""
    vseeds, ventries = _make_validators(3)
    ro = _make_run_object(ventries, max_per_relay=6000)
    qseeds = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    relay_seed, relay_pub, _ = _seed_pair(3)
    now_ms = int(time.time() * 1000)
    fake_admit_bytes = b"admit-placeholder-bytes"
    fake_admit_digest = ids.sha256(fake_admit_bytes)

    with running_etcd(tmp_path, name="f6") as (store, _url, _proc):
        adm_store = LT.LearnerAdmissionStore(store, ro)
        pub = LT.RelayVouchPublisher(store, ro, relay_seed=relay_seed, admission_store=adm_store)
        pub.start()
        try:
            pids: list[str] = []
            # Insert 5,000 sessions directly into the relay RAM table (fast) to test the real etcd revocation scan.
            relay_peer3 = ids.peer_id(relay_pub)
            for i in range(5000):
                pub_k = ids.sha256(f"k-{i}".encode())
                pid = ids.participant_id(pub_k)
                pids.append(pid)
                nonce = i.to_bytes(16, "big")
                leaf = {
                    "v": 1,
                    "participant_id": pid,
                    "incarnation": 1,
                    "node_pubkey": pub_k,
                    "admission_record_digest": fake_admit_digest,
                    "relay_peer_id": relay_peer3,
                    "session_nonce": nonce,
                    "session_epoch": 1,
                    "session_token": LT.derive_session_token(relay_peer3, pid, 1, 1, nonce),
                    "session_seq": 1,
                    "session_expires_ms": now_ms + 20_000,
                }
                pub.table.upsert(leaf, fake_admit_bytes)

            # Write 1 validator-signed revocation and 1 explicit fence on real etcd.
            rev = OA.build_revocation_record(
                run_object=ro,
                participant_id=pids[0],
                revoked_at_ms=now_ms,
                reason="scale-revoke",
                validator_seeds=qseeds,
            )
            adm_store.put_revocation_record(pids[0], rev, now_ms=now_ms)
            adm_store.fence_learner(pids[1], 1, reason="scale-fence", now_ms=now_ms)

            # Must succeed on real etcd without "too many operations in txn request" and evict pids[0] and pids[1].
            vouch = pub.commit_vouch()
            assert vouch["session_count"] == 4998
            assert pub.proof_for(pids[0], 1) is None
            assert pub.proof_for(pids[1], 1) is None
            assert pub.proof_for(pids[2], 1) is not None
        finally:
            pub.stop(revoke_lease=True)
