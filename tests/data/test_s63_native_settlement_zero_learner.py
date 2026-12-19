"""Failing-first regression test: native_settlement.conjoin for zero-learner open_admission runs.

A zero-learner open_admission + legacy_home RunObject has NO pre-sealed participants and NO
`native_exports_cid`. Previously, `mesh/data/native_settlement.py:28` unconditionally indexed
`run['native_exports_cid']`, raising KeyError on every settle() call and preventing fenced
learners' grants from ever being settled or reclaimed.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

from nacl.signing import SigningKey

from mesh.control import open_admission as OA, schema as S
from mesh.data import native_settlement
from mesh.wire import cbor, envelope, ids


def test_native_settlement_conjoin_allows_zero_learner_open_admission_without_native_exports_cid(monkeypatch) -> None:
    val_seeds = {f"val-{i:02d}": os.urandom(32) for i in range(3)}
    val_pubs = {vid: OA.public_from_seed(seed) for vid, seed in val_seeds.items()}
    ro = {
        "v": 2,
        "run_genesis_id": "11" * 16,
        "run_id": "22" * 16,
        "lineage_id": "33" * 16,
        "execution_profile": "production",
        "trunk_authority": S.TRUNK_AUTHORITY_LEGACY_HOME,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": [
                {"validator_id": vid, "pubkey": pub}
                for vid, pub in sorted(val_pubs.items())
            ],
        },
        "open_admission": {
            "v": 1,
            "enabled": True,
            "allow_zero_learners": True,
            "max_nodes": 1024,
            "class_limits": {"spark-gb10-128": 1024, "m5max-128": 1024},
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    assert "native_exports_cid" not in ro

    node_seed = os.urandom(32)
    node_pub = bytes(SigningKey(node_seed).verify_key)
    pid = ids.participant_id(node_pub)
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=1000,
        expires_at_ms=1000 + 86_400_000,
        attestation_digest=bytes(32),
        validator_seeds=val_seeds,
    )

    expected_key = OA.OpenAdmissionStoreReader(None, ro).partition.key(
        OA.OpenAdmissionStoreReader(None, ro).admit_suffix(pid)
    )

    class _FakeStore:
        def __init__(self, has_record: bool = True):
            self.has_record = has_record

        def get(self, key, **kw):
            if self.has_record and key == expected_key:
                return SimpleNamespace(value=admit_raw), 1
            return None, 1

    # Stub NativeGrantExecution type check + owner_policy + conjoin_sources so we test
    # native_settlement.conjoin's admission branch in isolation.
    from mesh.control.services.native_execution import NativeGrantExecution

    raw_ro = cbor.encode(ro)
    monkeypatch.setattr(S.RUN_OBJECTS, "encode", lambda _r: raw_ro)

    fake_exec = object.__new__(NativeGrantExecution)
    fake_exec.raw = raw_ro
    fake_exec.reads = SimpleNamespace(fetch=lambda _cid: b"", keeper=None)
    fake_exec.owner_policy = SimpleNamespace(
        check=lambda _ro, _pol, _fetch: {"v": 2, "execution_profile": "production"}
    )

    conjoined = []
    monkeypatch.setattr(native_settlement, "conjoin_sources", lambda *a, **kw: conjoined.append(a))

    authority = SimpleNamespace(
        ro=ro,
        store=_FakeStore(has_record=True),
        native_execution=fake_exec,
        supported_run_versions=(1, 2),
    )
    reads = SimpleNamespace(get=lambda _k: None)
    native_settlement.conjoin(authority, tx=object(), reads=reads, pid=pid, inc=1, rid="ab" * 16, fence={})
    assert len(conjoined) == 1

    # Fail-closed: missing admission record must raise REFUSED_AUTH.
    import pytest
    from mesh.wire.status import DynError, DynStatus as D

    authority_missing = SimpleNamespace(
        ro=ro,
        store=_FakeStore(has_record=False),
        native_execution=fake_exec,
        supported_run_versions=(1, 2),
    )
    with pytest.raises(DynError) as exc_info:
        native_settlement.conjoin(authority_missing, tx=object(), reads=reads, pid=pid, inc=1, rid="ab" * 16, fence={})
    assert exc_info.value.status == D.REFUSED_AUTH
