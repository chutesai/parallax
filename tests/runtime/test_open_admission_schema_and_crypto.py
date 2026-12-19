"""Failing-first tests for validator-signed open admission & revocation (Commit 1)."""
from __future__ import annotations

import os
import time
import pytest

from nacl.signing import SigningKey

from mesh.control import schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 1, lease: int = 0):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = lease


class _MemStore:
    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.rev = 1

    def put(self, key: str, value: bytes):
        self.rev += 1
        self.data[key] = bytes(value)
        return self.rev

    def get(self, key: str, *, revision: int | None = None):
        val = self.data.get(key)
        r = self.rev if revision is None else revision
        if val is None:
            return None, r
        return _MemRow(key, val, mod_revision=r), r

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        rows = [
            _MemRow(k, v, mod_revision=r)
            for k, v in sorted(self.data.items())
            if k.startswith(prefix)
        ]
        return rows, r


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


def _minimal_run_object(validators, quorum: int = 2, *, enabled: bool = True):
    return {
        "v": 2,
        "run_genesis_id": "a" * 64,
        "run_id": "1" * 32,
        "lineage_id": "b" * 64,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "open_admission": {
            "v": 1,
            "enabled": enabled,
            "validators": validators,
            "quorum_threshold": quorum,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": True,
            "attestation_allowlist_mode": "validator_signed",
        },
    }


def test_open_admission_schema_fields_present_in_run_object_and_policy_copy():
    ro_fields = {f.name for f in S.RUN_OBJECT_V2.fields}
    pc_fields = {f.name for f in S.POLICY_COPY_V2.fields}
    assert "open_admission" in ro_fields
    assert "open_admission" in S.V2_POLICY_INPUTS
    assert "open_admission" in pc_fields


def test_quorum_sign_verify_admission_record_and_negative_cases(monkeypatch):
    from mesh.control import open_admission as OA

    vseeds, ventries = _make_validators(3)
    ro = _minimal_run_object(ventries, quorum=2)
    OA.validate_policy(ro["open_admission"])

    node_seed = bytes([0x55]) * 32
    node_pub = bytes(SigningKey(node_seed).verify_key.encode())
    pid = ids.participant_id(node_pub)
    digest = ids.sha256(b"aegis-enclave-measurement-v1")
    now_ms = 1_750_000_000_000

    # Valid 2-of-3 quorum record
    raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=digest,
        validator_seeds={"val-00": vseeds["val-00"], "val-02": vseeds["val-02"]},
    )
    rec = OA.verify_admission_record(
        raw,
        run_object=ro,
        participant_id=pid,
        incarnation=1,
        capacity_class="spark-gb10-128",
        node_pubkey=node_pub,
        now_ms=now_ms + 1000,
    )
    assert rec["participant_id"] == pid
    assert rec["incarnation_max"] == 200
    assert rec["attestation_digest"] == digest

    # Negative 1: fewer than quorum (1-of-3 when threshold=2) MUST be refused
    raw_under_quorum = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=digest,
        validator_seeds={"val-00": vseeds["val-00"]},
    )
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw_under_quorum, run_object=ro, now_ms=now_ms + 1000)
    assert ei.value.status == D.REFUSED_SIGNATURE

    # Negative 2: expired record MUST be refused
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw, run_object=ro, now_ms=now_ms + 3_600_000)
    assert ei.value.status == D.TOKEN_REJECTED

    # Negative 3: out-of-range incarnation MUST be refused
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw, run_object=ro, incarnation=201, now_ms=now_ms + 1000)
    assert ei.value.status == D.REFUSED_CAPACITY

    # Negative 4: wrong capacity class MUST be refused
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw, run_object=ro, capacity_class="m5max-128", now_ms=now_ms + 1000)
    assert ei.value.status == D.REFUSED_CAPACITY

    # Negative 5: rogue / unknown validator signer MUST be refused
    rogue_seed = bytes([0xEE]) * 32
    raw_rogue = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=digest,
        validator_seeds={"val-00": vseeds["val-00"], "rogue-99": rogue_seed},
    )
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw_rogue, run_object=ro, now_ms=now_ms + 1000)
    assert ei.value.status == D.REFUSED_SIGNATURE

    # Negative 6: per-process env switches MUST NOT override sealed open_admission (M1);
    # only sealed open_admission.enabled=False disables it.
    monkeypatch.setenv("MESH_OPEN_ADMISSION_DISABLE", "1")
    monkeypatch.setenv("MESH_OPEN_ADMISSION", "0")
    assert OA.is_enabled(ro) is True
    ro_disabled = dict(ro, open_admission=dict(ro["open_admission"], enabled=False))
    assert not OA.is_enabled(ro_disabled)
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(raw, run_object=ro_disabled, now_ms=now_ms + 1000)
    assert ei.value.status == D.REFUSED_POLICY


def test_store_reader_attestation_allowlist_and_revocation():
    from mesh.control import open_admission as OA

    vseeds, ventries = _make_validators(3)
    ro = _minimal_run_object(ventries, quorum=2)
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)

    node_seed = bytes([0x77]) * 32
    node_pub = bytes(SigningKey(node_seed).verify_key.encode())
    pid = ids.participant_id(node_pub)
    digest_ok = ids.sha256(b"enclave-ok")
    digest_bad = ids.sha256(b"enclave-bad")
    now_ms = 1_750_000_000_000

    # Unadmitted key MUST be refused
    with pytest.raises(DynError) as ei:
        reader.verify_participant(pid, 1, now_ms=now_ms)
    assert ei.value.status == D.REFUSED_CAPACITY

    # Request PoP build & verify
    req_raw = OA.build_admission_request(
        run_object=ro,
        node_seed=node_seed,
        capacity_class="spark-gb10-128",
        attestation_digest=digest_ok,
        requested_at_ms=now_ms,
    )
    req = OA.verify_admission_request(req_raw, run_object=ro)
    assert req["participant_id"] == pid

    # Validator-signed allow-list verifier fails closed before allow-list published
    allowlist_verifier = OA.ValidatorSignedAllowlistVerifier(reader)
    assert allowlist_verifier(digest_ok, req, ro) is False

    # Publish validator-signed allow-list
    al_raw = OA.build_attestation_allowlist(
        run_object=ro,
        digests=[digest_ok],
        epoch=1,
        updated_at_ms=now_ms,
        validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
    )
    reader.put_allowlist(al_raw)
    assert allowlist_verifier(digest_ok, req, ro) is True
    assert allowlist_verifier(digest_bad, req, ro) is False

    # Publish admission record
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=digest_ok,
        validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms + 100)

    rec, raw_out = reader.verify_participant(
        pid, 1, capacity_class="spark-gb10-128", now_ms=now_ms + 500, check_attestation=True
    )
    assert rec["participant_id"] == pid
    assert raw_out == admit_raw

    # Publish validator-signed revocation -> MUST refuse immediately
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms + 1000,
        reason="test-revoke",
        validator_seeds={"val-01": vseeds["val-01"], "val-02": vseeds["val-02"]},
    )
    reader.put_revocation_record(rev_raw, pid)
    assert reader.is_revoked(pid, 1) is True
    with pytest.raises(DynError) as ei:
        reader.verify_participant(pid, 1, now_ms=now_ms + 1500)
    assert ei.value.status == D.REVOKED


def test_admission_record_and_request_verify_without_optional_reference_field():
    from mesh.control import open_admission as OA

    vseeds, ventries = _make_validators(3)
    ro = _minimal_run_object(ventries, quorum=2)
    node_seed = bytes([0x99]) * 32
    node_pub = OA.public_from_seed(node_seed)
    pid = ids.participant_id(node_pub)
    now_ms = int(time.time() * 1000)

    req_raw = OA.build_admission_request(
        run_object=ro,
        node_seed=node_seed,
        capacity_class="spark-gb10-128",
        requested_at_ms=now_ms,
    )
    req = OA.verify_admission_request(req_raw, run_object=ro)
    assert "attestation_digest" not in req
    assert req["participant_id"] == pid

    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
    )
    # Under require_attestation=True, omitting attestation_digest fails closed
    with pytest.raises(DynError) as ei:
        OA.verify_admission_record(admit_raw, run_object=ro, participant_id=pid, now_ms=now_ms)
    assert ei.value.status == D.REFUSED_AUTH

    # Under default require_attestation=False (shared 1k contract), record verifies without optional reference field
    ro_no_att = dict(ro)
    ro_no_att["open_admission"] = dict(ro["open_admission"], require_attestation=False)
    rec = OA.verify_admission_record(
        admit_raw,
        run_object=ro_no_att,
        participant_id=pid,
        incarnation=1,
        capacity_class="spark-gb10-128",
        node_pubkey=node_pub,
        now_ms=now_ms,
    )
    assert "attestation_digest" not in rec
    assert rec["participant_id"] == pid

