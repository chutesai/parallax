"""Failing-first tests for M2: stable join token identity across record renewal and mid-run expiry."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import (
    members as M,
    members_service as MS,
    open_admission as OA,
    schema as S,
    validator_admission_service as VAS,
)
from mesh.data import canon_server as CS
from mesh.runtime.backbone import trunk_auth as TA
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_rev: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_rev
        self.create_revision = mod_rev
        self.version = 1
        self.lease = 0


class _MemStore:
    def __init__(self):
        self._data: dict[str, _MemRow] = {}
        self._rev = 1

    def get(self, key: str, *, revision=None):
        return self._data.get(key), self._rev

    def get_many(self, keys, *, revision=None):
        return ({k: self._data[k] for k in keys if k in self._data}, self._rev)

    def get_prefix(self, prefix: str, *, revision=None):
        return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._data[key] = _MemRow(key, value, self._rev)
        return self._rev


def _make_ro():
    vseeds = {f"val-{i:02d}": bytes([0x20 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key.encode())}
        for vid, seed in sorted(vseeds.items())
    ]
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "max_nodes": 1,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
            "allow_zero_learners": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "require_attestation": False,
            "max_nodes": 1,
            "class_limits": {"spark-gb10-128": 1, "m5max-128": 1},
        },
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
    }
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    return ro, vseeds, quorum


def test_m2_token_id_stable_across_record_renewal():
    pub = OA.public_from_seed(bytes([0x55]) * 32)
    pid = ids.participant_id(pub)
    t1 = OA.open_admission_token_id("admit-11111111111111111111111111111111", pid, 1, run_id="b" * 32)
    t2 = OA.open_admission_token_id("admit-22222222222222222222222222222222", pid, 2, run_id="b" * 32)
    assert ids.is_hex32(t1)
    assert t1 == t2, "join token id MUST remain stable across record renewals with new record_id"
    # Distinct across participants and runs
    pub2 = OA.public_from_seed(bytes([0x56]) * 32)
    assert t1 != OA.open_admission_token_id("admit-1111", ids.participant_id(pub2), 1, run_id="b" * 32)
    assert t1 != OA.open_admission_token_id("admit-1111", pid, 1, run_id="d" * 32)


def test_m2_renewal_and_expiry_lifecycle_end_to_end():
    ro, vseeds, quorum = _make_ro()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_seed = bytes([0x88]) * 32
    node_pub = OA.public_from_seed(node_seed)
    pid = ids.participant_id(node_pub)
    t0 = 1_750_000_000_000

    # 1. Initial admission with 5s TTL
    rec1 = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=t0,
        expires_at_ms=t0 + 5_000,
        record_seq=1,
        validator_seeds=quorum,
    )
    reader.put_admission_record(rec1, pid, now_ms=t0, validator_seeds=quorum)
    p1, _ = reader.verify_participant(pid, 1, node_pubkey=node_pub, now_ms=t0 + 1_000)
    tok1 = OA.open_admission_token_id(p1["record_id"], pid, 1, run_id=ro["run_id"])

    # 2. Mid-run expiry at t0 + 10s -> refused with TOKEN_REJECTED!
    with pytest.raises(DynError) as ei_exp:
        reader.verify_participant(pid, 1, node_pubkey=node_pub, now_ms=t0 + 10_000)
    assert ei_exp.value.status == D.TOKEN_REJECTED

    # 3. Renew with new record_id, record_seq=2, new expiry t0 + 3_600_000 (max_nodes=1 must allow same pid renewal!)
    OA.check_admission_limits(store, ro, participant_id=pid, capacity_class="spark-gb10-128", partition=part, now_ms=t0 + 2_000)
    rec2 = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=t0 + 2_000,
        expires_at_ms=t0 + 3_600_000,
        record_seq=2,
        validator_seeds=quorum,
    )
    reader.put_admission_record(rec2, pid, now_ms=t0 + 2_000, validator_seeds=quorum)
    p2, _ = reader.verify_participant(pid, 2, node_pubkey=node_pub, now_ms=t0 + 10_000)
    assert p2["record_id"] != p1["record_id"]
    tok2 = OA.open_admission_token_id(p2["record_id"], pid, 2, run_id=ro["run_id"])
    assert tok2 == tok1, "renewed record must keep identical join token_id for supersession rejoin"

    # 4. Writing old rec1 back after renewal MUST be rejected by tamper-evident log (H3)!
    store.put(part.key(OA.admit_key(pid)), rec1)
    with pytest.raises(DynError) as ei_rb:
        reader.verify_participant(pid, 2, node_pubkey=node_pub, now_ms=t0 + 3_000)
    assert ei_rb.value.status == D.REFUSED_DIGEST
