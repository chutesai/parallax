"""Failing-first tests for operator commands: admit_participant, join_fleet, revoke (Commit 6)."""
from __future__ import annotations

import json
from pathlib import Path
import time
import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = 0


class _MemStore:
    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.rev = 1

    def put(self, key: str, value: bytes):
        self.rev += 1
        self.data[key] = bytes(value)
        return self.rev

    def get(self, key: str, *, revision: int | None = None):
        v = self.data.get(key)
        r = self.rev if revision is None else revision
        return (None, r) if v is None else (_MemRow(key, v, r), r)

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        return [_MemRow(k, v, r) for k, v in sorted(self.data.items()) if k.startswith(prefix)], r


def _make_fixture(tmp_path: Path):
    val_dir = tmp_path / "validators"
    val_dir.mkdir()
    vseeds = {}
    ventries = []
    for i in range(3):
        seed = bytes([0xF0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        vseeds[vid] = seed
        (val_dir / f"{vid}.seed").write_bytes(seed)
        ventries.append({"validator_id": vid, "pubkey": pub})

    shape_cid = ids.cid(b"shape-cli-test")
    spark_row = {
        "hardware_cid": ids.cid(b"hw-spark"),
        "benchmark_cid": ids.cid(b"bm-spark"),
        "measured_tokens_per_s": 5000,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 1000,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "grant_token_cap": 65536,
        "owner_eligible": True,
        "block_cap_1x": 1,
        "block_cap_2x": 2,
        "execution_recipe_id": "spark-gb10-flex-head4096-v2",
    }
    mac_row = {
        "hardware_cid": ids.cid(b"hw-mac"),
        "benchmark_cid": ids.cid(b"bm-mac"),
        "measured_tokens_per_s": 3000,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 1000,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "grant_token_cap": 65536,
        "owner_eligible": True,
        "block_cap_1x": 1,
        "block_cap_2x": 2,
    }
    table = {
        "v": 4,
        "execution_profile": "production",
        "shape_cid": shape_cid,
        "classes": {"spark-gb10-128": spark_row, "m5max-128": mac_row},
        "subjects": [],
    }
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "7" * 32,
        "lineage_id": "b" * 32,
        "execution_profile": "production",
        "rank_count": 1,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "shape_cid": shape_cid},
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": True,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    return ro, table, vseeds, val_dir


def test_admit_participant_join_fleet_and_revoke_end_to_end(tmp_path: Path):
    from mesh.control import open_admission_cli as CLI

    ro, table, vseeds, _val_dir = _make_fixture(tmp_path)
    store = _MemStore()
    vol = tmp_path / "vol_joiner0"
    digest = ids.sha256(b"enclave-cli-v1")
    now_ms = int(time.time() * 1000)

    # 1. Node side: generate fresh keypair and submit admission request (without waiting yet)
    prep = CLI.prepare_join_fleet(
        run_object=ro,
        volume_dir=vol,
        capacity_class="spark-gb10-128",
        attestation_digest=digest,
        store=store,
        now_ms=now_ms,
    )
    pid = prep["participant_id"]
    assert (vol / "node.key").is_file()
    assert (vol / "node.key").stat().st_mode & 0o777 == 0o600
    from mesh.identity.keys import NodeIdentity
    opened_id = NodeIdentity.start(vol)
    assert opened_id.node_pubkey.hex() == prep["pubkey_hex"]
    assert (vol / "join.token").read_bytes() == OA.OPEN_ADMIT_TOKEN
    cbor.check((vol / "join.token").read_bytes())
    assert ids.is_hex32(OA.open_admission_token_id("rec-1", pid))
    assert OA.open_admission_token_id("rec-1", pid, 1) == OA.open_admission_token_id("rec-1", pid, 2)

    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    # 2. Validator side: admit BEFORE allowlist MUST fail closed on attestation
    with pytest.raises(DynError) as ei:
        CLI.admit_participant(
            store=store,
            run_object=ro,
            capability_table=table,
            participant_id=pid,
            validator_seeds=quorum,
            incarnation_min=1,
            incarnation_max=200,
            ttl_ms=3_600_000,
            now_ms=now_ms,
        )
    assert ei.value.status == D.REFUSED_AUTH

    # 3. Publish validator-signed attestation allow-list
    CLI.publish_attestation_allowlist(
        store=store,
        run_object=ro,
        digests=[digest],
        epoch=1,
        validator_seeds=quorum,
        now_ms=now_ms,
    )

    # 4. Validator side: admit_participant succeeds -> publishes admission record + 4 capability pages!
    admitted = CLI.admit_participant(
        store=store,
        run_object=ro,
        capability_table=table,
        participant_id=pid,
        validator_seeds=quorum,
        incarnation_min=1,
        incarnation_max=200,
        ttl_ms=3_600_000,
        now_ms=now_ms,
    )
    assert admitted["participant_id"] == pid
    assert admitted["pages_written"] == 4

    # 5. Node side: wait_for_admission verifies quorum + capability page 0 locally!
    waited = CLI.wait_for_admission(
        store=store,
        run_object=ro,
        capability_table=table,
        participant_id=pid,
        capacity_class="spark-gb10-128",
        incarnation=1,
        timeout_s=2.0,
        now_ms=now_ms + 100,
    )
    assert waited["participant_id"] == pid
    assert waited["record_id"] == admitted["record_id"]

    # 6. Validator side: revoke publishes validator-signed revocation -> subsequent check fails with REVOKED
    rev = CLI.revoke_participant(
        store=store,
        run_object=ro,
        participant_id=pid,
        validator_seeds={"val-01": vseeds["val-01"], "val-02": vseeds["val-02"]},
        reason="cli-revoke-test",
        now_ms=now_ms + 200,
    )
    assert rev["participant_id"] == pid

    reader = OA.OpenAdmissionStoreReader(store, ro)
    assert reader.is_revoked(pid, 1) is True
    with pytest.raises(DynError) as ei:
        reader.verify_participant(pid, 1, now_ms=now_ms + 300)
    assert ei.value.status == D.REVOKED
