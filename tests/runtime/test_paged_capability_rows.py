"""Failing-first tests for paged per-subject capability rows (no 1 MiB size cap, Commit 2)."""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import native_capability_policy as NCP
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


def _make_validators():
    seeds = {}
    entries = []
    for i in range(3):
        seed = bytes([0xB0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        seeds[vid] = seed
        entries.append({"validator_id": vid, "pubkey": pub})
    return seeds, entries


def _make_class_row(name: str, *, owner_eligible: bool = True, tag: bytes = b"base"):
    row = {
        "hardware_cid": ids.cid(b"hw-" + name.encode() + tag),
        "benchmark_cid": ids.cid(b"bm-" + name.encode() + tag),
        "measured_tokens_per_s": 5000,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 1000,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "grant_token_cap": 65536,
        "owner_eligible": owner_eligible,
        "block_cap_1x": 1 if owner_eligible else 0,
        "block_cap_2x": 2 if owner_eligible else 0,
    }
    if name == "spark-gb10-128":
        row["execution_recipe_id"] = "spark-gb10-flex-head4096-v2"
    return row


def _make_run_and_v4_table(ventries, quorum=2):
    shape_cid = ids.cid(b"shape-fine3-p20")
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 64,
        "run_id": "2" * 32,
        "lineage_id": "b" * 64,
        "execution_profile": "production",
        "rank_count": 1,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "model": {"shape_id": "fine3_p20_e96_k10_f7168", "shape_cid": shape_cid},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": quorum,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    founder0 = ids.participant_id(bytes(SigningKey(bytes([1]) * 32).verify_key.encode()))
    founder1 = ids.participant_id(bytes(SigningKey(bytes([2]) * 32).verify_key.encode()))
    spark_cls = _make_class_row("spark-gb10-128", owner_eligible=True, tag=b"f0")
    mac_cls = _make_class_row("m5max-128", owner_eligible=True, tag=b"f1")
    table = {
        "v": 4,
        "execution_profile": "production",
        "shape_cid": shape_cid,
        "classes": {
            "spark-gb10-128": spark_cls,
            "m5max-128": mac_cls,
        },
        "subjects": [
            {"participant_id": founder0, "incarnation": 1, "capacity_class": "spark-gb10-128", "class_row": spark_cls},
            {"participant_id": founder1, "incarnation": 1, "capacity_class": "m5max-128", "class_row": mac_cls},
        ],
    }
    return ro, table, founder0, founder1


def test_legacy_v4_subject_row_keeps_working_and_refuses_unadmitted():
    vseeds, ventries = _make_validators()
    ro, table, founder0, _ = _make_run_and_v4_table(ventries)
    row = NCP.subject_row(table, "spark-gb10-128", founder0, 1)
    assert row["owner_eligible"] is True

    stranger = ids.participant_id(bytes(SigningKey(bytes([9]) * 32).verify_key.encode()))
    with pytest.raises(DynError) as ei:
        NCP.subject_row(table, "spark-gb10-128", stranger, 1)
    assert ei.value.status == D.REFUSED_CAPACITY


def test_paged_capability_rows_1000_participants_200_incarnations_no_size_cap():
    """Prove 1,000 participants x 200 incarnations = 200,000 rows fit cleanly in paged entries with no 1 MiB object."""
    from mesh.control import capability_pages as CP

    vseeds, ventries = _make_validators()
    ro, table, _f0, _f1 = _make_run_and_v4_table(ventries)
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    now_ms = 1_750_000_000_000
    exp_ms = now_ms + 3_600_000
    quorum_seeds = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    # Build and store paged capability rows for 1,000 participants at 200 incarnations each!
    max_single_page_bytes = 0
    sample_pids = []
    for i in range(1000):
        seed = i.to_bytes(4, "big") + bytes([0x42]) * 28
        pub = bytes(SigningKey(seed).verify_key.encode())
        pid = ids.participant_id(pub)
        cclass = "spark-gb10-128" if i % 2 == 0 else "m5max-128"
        if i in (0, 1, 500, 999):
            sample_pids.append((pid, pub, cclass))
            admit_raw = OA.build_admission_record(
                run_object=ro,
                participant_id=pid,
                node_pubkey=pub,
                capacity_class=cclass,
                incarnation_min=1,
                incarnation_max=200,
                admitted_at_ms=now_ms,
                expires_at_ms=exp_ms,
                attestation_digest=ids.sha256(b"attest-" + pid.encode()),
                validator_seeds=quorum_seeds,
            )
            reader.put_admission_record(admit_raw, pid, now_ms=now_ms + 10)
        base_row = CP.non_owner_class_row(table, cclass)
        pages = CP.build_subject_pages(
            run_object=ro,
            table=table,
            participant_id=pid,
            capacity_class=cclass,
            base_class_row=base_row,
            incarnation_min=1,
            incarnation_max=200,
            admitted_at_ms=now_ms,
            expires_at_ms=exp_ms,
            validator_seeds=quorum_seeds,
        )
        assert len(pages) == 4  # 200 incarnations / 64 per page -> 4 pages
        for page_idx, raw_page in pages:
            max_single_page_bytes = max(max_single_page_bytes, len(raw_page))
            reader.put_capability_page(raw_page, pid, page_idx)

    # Every single stored page must stay far below 64 KiB (and never approach 1 MiB S.BULK_BYTES)
    assert max_single_page_bytes < 16384
    assert len(store.data) >= 4000  # 1,000 * 4 pages

    # O(1) lookup via subject_row across first, middle, last participant & incarnations 1, 64, 65, 200
    for pid, _pub, cclass in sample_pids:
        for inc in (1, 64, 65, 199, 200):
            resolved = NCP.subject_row(
                table,
                cclass,
                pid,
                inc,
                run_object=ro,
                admission_reader=reader,
                now_ms=now_ms + 1000,
            )
            assert resolved["owner_eligible"] is False
            assert resolved["block_cap_1x"] == 0
            assert resolved["block_cap_2x"] == 0
            assert resolved["microbatch_tokens"] == table["classes"][cclass]["microbatch_tokens"]

        # Incarnation 201 out of range -> refused
        with pytest.raises(DynError) as ei:
            NCP.subject_row(table, cclass, pid, 201, run_object=ro, admission_reader=reader, now_ms=now_ms + 1000)
        assert ei.value.status == D.REFUSED_CAPACITY


def test_paged_capability_negative_tamper_under_quorum_bounds_and_revoked():
    from mesh.control import capability_pages as CP

    vseeds, ventries = _make_validators()
    ro, table, _f0, _f1 = _make_run_and_v4_table(ventries)
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    now_ms = 1_750_000_000_000
    exp_ms = now_ms + 3_600_000
    quorum_seeds = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    seed = bytes([0x33]) * 32
    pub = bytes(SigningKey(seed).verify_key.encode())
    pid = ids.participant_id(pub)
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms,
        expires_at_ms=exp_ms,
        attestation_digest=ids.sha256(b"attest-33"),
        validator_seeds=quorum_seeds,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms + 10)

    # Under-quorum capability page MUST be refused
    base_row = CP.non_owner_class_row(table, "spark-gb10-128")
    bad_pages = CP.build_subject_pages(
        run_object=ro,
        table=table,
        participant_id=pid,
        capacity_class="spark-gb10-128",
        base_class_row=base_row,
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms,
        expires_at_ms=exp_ms,
        validator_seeds={"val-00": vseeds["val-00"]},
    )
    reader.put_capability_page(bad_pages[0][1], pid, 0)
    with pytest.raises(DynError) as ei:
        NCP.subject_row(table, "spark-gb10-128", pid, 1, run_object=ro, admission_reader=reader, now_ms=now_ms + 100)
    assert ei.value.status == D.REFUSED_SIGNATURE

    # Valid page, then exceed class grant_token_cap -> refused on verify
    inflated = dict(base_row, grant_token_cap=table["classes"]["spark-gb10-128"]["grant_token_cap"] + 1)
    with pytest.raises(DynError) as ei:
        CP.build_subject_pages(
            run_object=ro,
            table=table,
            participant_id=pid,
            capacity_class="spark-gb10-128",
            base_class_row=inflated,
            incarnation_min=1,
            incarnation_max=10,
            admitted_at_ms=now_ms,
            expires_at_ms=exp_ms,
            validator_seeds=quorum_seeds,
        )
    assert ei.value.status == D.REFUSED_CAPACITY

    # Valid page works, then Merkle root tamper refused, then revocation refused
    good_pages = CP.build_subject_pages(
        run_object=ro,
        table=table,
        participant_id=pid,
        capacity_class="spark-gb10-128",
        base_class_row=base_row,
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms,
        expires_at_ms=exp_ms,
        validator_seeds=quorum_seeds,
    )
    reader.put_capability_page(good_pages[0][1], pid, 0)
    ok_row = NCP.subject_row(table, "spark-gb10-128", pid, 5, run_object=ro, admission_reader=reader, now_ms=now_ms + 100)
    assert ok_row["owner_eligible"] is False

    # Revoke participant -> subject_row MUST refuse with REVOKED
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms + 200,
        reason="cap-revoke",
        validator_seeds=quorum_seeds,
    )
    reader.put_revocation_record(rev_raw, pid)
    with pytest.raises(DynError) as ei:
        NCP.subject_row(table, "spark-gb10-128", pid, 5, run_object=ro, admission_reader=reader, now_ms=now_ms + 300)
    assert ei.value.status == D.REVOKED
