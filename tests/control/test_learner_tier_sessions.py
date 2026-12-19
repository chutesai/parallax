"""Failing-first real-etcd tests for Finding 7 (Step 2):
- Heartbeats bound to target relay + session nonce + session token
- One live session per learner incarnation fleet-wide (newer session supersedes older; verifiers reject superseded)
- Cap on incarnations per identity
- One identity cannot fill a relay (max 1 slot per identity)
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.control import learner_tier as LT
from mesh.control import open_admission as OA
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D
from tests.control._real_etcd import running_etcd


def _make_validators(n: int = 2):
    seeds = {}
    entries = []
    for i in range(n):
        seed = bytes([0xB0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        seeds[vid] = seed
        entries.append({"validator_id": vid, "pubkey": pub})
    entries.sort(key=lambda e: e["validator_id"])
    return seeds, entries


def _make_ro(validators, *, max_per_relay: int = 4):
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
            session_lease_ms=20_000,
            vouch_period_ms=5_000,
            max_learners_per_relay=max_per_relay,
            allow_zero_learners=True,
        ),
    }


def _kp(tag: str):
    seed = ids.sha256(tag.encode())
    pub = bytes(SigningKey(seed).verify_key.encode())
    return seed, pub, ids.participant_id(pub)


def test_heartbeat_bound_to_relay_and_newer_session_supersedes_older_fleet_wide(tmp_path: Path):
    vseeds, ventries = _make_validators(2)
    ro = _make_ro(ventries, max_per_relay=16)
    now_ms = int(time.time() * 1000)

    r1_seed, r1_pub, _ = _kp("relay-1")
    r2_seed, r2_pub, _ = _kp("relay-2")
    r1_peer = ids.peer_id(r1_pub)
    r2_peer = ids.peer_id(r2_pub)
    l_seed, l_pub, l_pid = _kp("learner-single-session")

    admit = OA.build_admission_record(
        run_object=ro,
        participant_id=l_pid,
        node_pubkey=l_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=50,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=vseeds,
    )

    with running_etcd(tmp_path, name="f7a") as (store, _url, _proc):
        adm = LT.LearnerAdmissionStore(store, ro)
        adm.put_admission_record(l_pid, admit, now_ms=now_ms)

        pub1 = LT.RelayVouchPublisher(store, ro, relay_seed=r1_seed, admission_store=adm)
        pub2 = LT.RelayVouchPublisher(store, ro, relay_seed=r2_seed, admission_store=adm)
        pub1.start()
        pub2.start()
        try:
            nonce1 = b"\x01" * 16
            hb_for_r1 = LT.sign_session_heartbeat(
                ro,
                learner_seed=l_seed,
                incarnation=1,
                session_seq=1,
                time_unix_ms=now_ms,
                relay_peer_id=r1_peer,
                session_nonce=nonce1,
            )
            # Replaying R1-bound heartbeat to R2 MUST be refused!
            with pytest.raises(DynError) as ei:
                pub2.handle_heartbeat(hb_for_r1)
            assert ei.value.status == D.REFUSED_BINDING

            # Open session on R1 -> proof1 verifies
            pub1.handle_heartbeat(hb_for_r1)
            pub1.commit_vouch()
            proof1 = pub1.proof_for(l_pid, 1)
            assert proof1 is not None

            verifier = LT.LearnerAuthVerifier(
                store,
                ro,
                active_relays=lambda: {r1_peer: r1_pub, r2_peer: r2_pub},
                admission_store=adm,
            )
            v1 = verifier.verify(proof1, participant_id=l_pid, incarnation=1, now_ms=now_ms)
            assert v1.relay_peer_id == r1_peer
            assert len(v1.session_token) == 32

            # Now learner opens a newer session for the SAME (pid, inc=1) on R2 with nonce2
            nonce2 = b"\x02" * 16
            hb_for_r2 = LT.sign_session_heartbeat(
                ro,
                learner_seed=l_seed,
                incarnation=1,
                session_seq=1,
                time_unix_ms=now_ms,
                relay_peer_id=r2_peer,
                session_nonce=nonce2,
            )
            pub2.handle_heartbeat(hb_for_r2)
            pub2.commit_vouch()
            proof2 = pub2.proof_for(l_pid, 1)
            assert proof2 is not None

            # Newer session proof2 MUST verify
            v2 = verifier.verify(proof2, participant_id=l_pid, incarnation=1, now_ms=now_ms)
            assert v2.relay_peer_id == r2_peer
            assert v2.session_token != v1.session_token

            # Superseded proof1 from R1 MUST be rejected even though R1 is still live!
            with pytest.raises(DynError) as ei2:
                verifier.verify(proof1, participant_id=l_pid, incarnation=1, now_ms=now_ms)
            assert ei2.value.status in (D.REFUSED_TERM, D.REFUSED_AUTH)
        finally:
            pub1.stop(revoke_lease=True)
            pub2.stop(revoke_lease=True)


def test_single_identity_cannot_fill_relay_and_incarnation_cap_enforced(tmp_path: Path):
    vseeds, ventries = _make_validators(2)
    ro = _make_ro(ventries, max_per_relay=4)
    now_ms = int(time.time() * 1000)

    r1_seed, r1_pub, _ = _kp("relay-cap")
    r1_peer = ids.peer_id(r1_pub)
    l1_seed, l1_pub, l1_pid = _kp("learner-greedy")
    l2_seed, l2_pub, l2_pid = _kp("learner-honest")

    admit1 = OA.build_admission_record(
        run_object=ro,
        participant_id=l1_pid,
        node_pubkey=l1_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=100,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=vseeds,
    )
    admit2 = OA.build_admission_record(
        run_object=ro,
        participant_id=l2_pid,
        node_pubkey=l2_pub,
        capacity_class="m5max-128",
        incarnation_min=1,
        incarnation_max=100,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=vseeds,
    )

    with running_etcd(tmp_path, name="f7b") as (store, _url, _proc):
        adm = LT.LearnerAdmissionStore(store, ro)
        adm.put_admission_record(l1_pid, admit1, now_ms=now_ms)
        adm.put_admission_record(l2_pid, admit2, now_ms=now_ms)

        pub = LT.RelayVouchPublisher(
            store, ro, relay_seed=r1_seed, admission_store=adm, max_incarnations_per_identity=4
        )
        pub.start()
        try:
            # Greedy learner opens incarnations 1, 2, 3, 4 on a relay with capacity=4.
            for inc in range(1, 5):
                hb = LT.sign_session_heartbeat(
                    ro,
                    learner_seed=l1_seed,
                    incarnation=inc,
                    session_seq=1,
                    time_unix_ms=now_ms,
                    relay_peer_id=r1_peer,
                    session_nonce=bytes([inc]) * 16,
                )
                pub.handle_heartbeat(hb)
                # Greedy learner MUST occupy at most 1 slot on the relay!
                assert pub.table.count() == 1

            # Honest learner l2 MUST still be able to join (relay has 3 free slots)!
            hb2 = LT.sign_session_heartbeat(
                ro,
                learner_seed=l2_seed,
                incarnation=1,
                session_seq=1,
                time_unix_ms=now_ms,
                relay_peer_id=r1_peer,
                session_nonce=b"\x99" * 16,
            )
            pub.handle_heartbeat(hb2)
            assert pub.table.count() == 2

            # Older incarnation (inc=2 < 4) for l1 MUST be rejected as stale!
            hb_old = LT.sign_session_heartbeat(
                ro,
                learner_seed=l1_seed,
                incarnation=2,
                session_seq=99,
                time_unix_ms=now_ms,
                relay_peer_id=r1_peer,
                session_nonce=b"\x22" * 16,
            )
            with pytest.raises(DynError) as ei_old:
                pub.handle_heartbeat(hb_old)
            assert ei_old.value.status == D.INCARNATION_STALE

            # Incarnation 5 exceeds max_incarnations_per_identity=4 -> MUST be refused!
            hb_cap = LT.sign_session_heartbeat(
                ro,
                learner_seed=l1_seed,
                incarnation=5,
                session_seq=1,
                time_unix_ms=now_ms,
                relay_peer_id=r1_peer,
                session_nonce=b"\x05" * 16,
            )
            with pytest.raises(DynError) as ei_cap:
                pub.handle_heartbeat(hb_cap)
            assert ei_cap.value.status == D.REFUSED_LIMIT
        finally:
            pub.stop(revoke_lease=True)
