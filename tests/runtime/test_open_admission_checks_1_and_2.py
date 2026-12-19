"""Failing-first tests for Check #1 (capability/qualification) and Check #2 (native export class templates)."""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import capability_pages as CP
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.runtime import fleet_native_artifacts as FNA
from mesh.runtime import fleet_native_registry as FNR
from mesh.runtime.fleet_formats.tensors import pack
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
        seed = bytes([0xC0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        seeds[vid] = seed
        entries.append({"validator_id": vid, "pubkey": pub})
    return seeds, entries


def _make_export_root(run_obj, participant_id: str, incarnation: int, capacity_class: str, kind: str, blobs: dict[bytes, bytes]):
    obj_idx_raw = cbor.encode({"v": 1, "buckets": []})
    obj_idx_cid = ids.cid(obj_idx_raw)
    blobs[obj_idx_cid] = obj_idx_raw
    val = {
        "v": 2,
        "binding": S.binding_of(run_obj),
        "participant_id": participant_id,
        "incarnation": incarnation,
        "capacity_class": capacity_class,
        "shape_cid": run_obj["model"]["shape_cid"],
        "recipe_cid": run_obj["model"]["recipe_cid"],
        "descriptor": {"kind": kind},
        "payloads": {},
        "object_index_cid": obj_idx_cid,
    }
    raw = pack(val)
    cid = ids.cid(raw)
    blobs[cid] = raw
    return cid, raw, val


def test_inventory_accepts_class_templates_and_exposes_dependencies():
    vseeds, ventries = _make_validators()
    shape_cid = ids.cid(b"shape-cid-test")
    recipe_cid = ids.cid(b"recipe-cid-test")
    founder_pub = bytes(SigningKey(bytes([1]) * 32).verify_key.encode())
    founder_pid = ids.participant_id(founder_pub)
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 64,
        "run_id": "3" * 32,
        "lineage_id": "b" * 64,
        "execution_profile": "production",
        "rank_count": 1,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "shape_cid": shape_cid, "recipe_cid": recipe_cid},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    blobs: dict[bytes, bytes] = {}
    f_cid, _, _ = _make_export_root(ro, founder_pid, 1, "spark-gb10-128", "spark-main-v2", blobs)
    t_spark_cid, _, _ = _make_export_root(ro, FNR.TEMPLATE_PARTICIPANT_ID, 1, "spark-gb10-128", "spark-main-v1", blobs)
    t_mac_cid, _, _ = _make_export_root(ro, FNR.TEMPLATE_PARTICIPANT_ID, 1, "m5max-128", "mlx-main-v1", blobs)

    inv_raw = cbor.encode({
        "v": 1,
        "binding": S.binding_of(ro),
        "exports": [
            {"participant_id": founder_pid, "incarnation": 1, "capacity_class": "spark-gb10-128", "cid": f_cid},
        ],
        "class_templates": [
            {"capacity_class": "m5max-128", "cid": t_mac_cid},
            {"capacity_class": "spark-gb10-128", "cid": t_spark_cid},
        ],
    })
    inv_cid = ids.cid(inv_raw)
    blobs[inv_cid] = inv_raw
    ro["native_exports_cid"] = inv_cid

    parsed = FNR.inventory(inv_raw, ro)
    assert len(parsed["class_templates"]) == 2

    deps = FNR.dependencies(ro, blobs.get)
    dep_cids = {cid for cid, _rec in deps}
    assert f_cid in dep_cids
    assert t_spark_cid in dep_cids
    assert t_mac_cid in dep_cids

    # class_template_roots returns exact verified template for spark-gb10-128
    tpls = list(FNR.class_template_roots(ro, blobs.get, capacity_class="spark-gb10-128"))
    assert len(tpls) == 1
    assert tpls[0][0]["cid"] == t_spark_cid


def test_accepted_source_resolves_class_template_for_admitted_and_refuses_stranger_expired_revoked(monkeypatch):
    vseeds, ventries = _make_validators()
    shape_cid = ids.cid(b"shape-cid-test2")
    recipe_cid = ids.cid(b"recipe-cid-test2")
    founder_pub = bytes(SigningKey(bytes([1]) * 32).verify_key.encode())
    founder_pid = ids.participant_id(founder_pub)
    joiner_seed = bytes([0x44]) * 32
    joiner_pub = bytes(SigningKey(joiner_seed).verify_key.encode())
    joiner_pid = ids.participant_id(joiner_pub)
    stranger_pub = bytes(SigningKey(bytes([0x99]) * 32).verify_key.encode())
    stranger_pid = ids.participant_id(stranger_pub)

    ro = {
        "v": 2,
        "run_genesis_id": "a" * 64,
        "run_id": "4" * 32,
        "lineage_id": "b" * 64,
        "execution_profile": "production",
        "rank_count": 1,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "shape_cid": shape_cid, "recipe_cid": recipe_cid},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    blobs: dict[bytes, bytes] = {}
    f_cid, _, _ = _make_export_root(ro, founder_pid, 1, "spark-gb10-128", "spark-main-v2", blobs)
    t_spark_cid, _, _ = _make_export_root(ro, FNR.TEMPLATE_PARTICIPANT_ID, 1, "spark-gb10-128", "spark-main-v1", blobs)
    inv_raw = cbor.encode({
        "v": 1,
        "binding": S.binding_of(ro),
        "exports": [
            {"participant_id": founder_pid, "incarnation": 1, "capacity_class": "spark-gb10-128", "cid": f_cid},
        ],
        "class_templates": [
            {"capacity_class": "spark-gb10-128", "cid": t_spark_cid},
        ],
    })
    inv_cid = ids.cid(inv_raw)
    blobs[inv_cid] = inv_raw
    ro["native_exports_cid"] = inv_cid

    deps_list = [
        {"cid": inv_cid, "record": FNR.RECORD_INVENTORY},
        {"cid": f_cid, "record": FNA.RECORD},
        {"cid": t_spark_cid, "record": FNA.RECORD},
    ]
    deps_list.sort(key=lambda e: e["cid"])
    dep_vec_raw = cbor.encode(deps_list)
    dep_vec_cid = ids.cid(dep_vec_raw)
    blobs[dep_vec_cid] = dep_vec_raw

    bundle_raw = S.HEAD_BUNDLE.encode({
        "v": 1,
        "seq": 1,
        "snapshot_commitments": {k: ids.cid(b"empty-" + k.encode()) for k in S.SNAPSHOT_FIELDS},
        "snapshot_cid": ids.cid(b"snap"),
        "snapshot_count": 0,
        "source_vector_cid": ids.cid(b"src-vec"),
        "dependency_vector_cid": dep_vec_cid,
        "coherent_policy_generation": 1,
    })
    bundle_cid = ids.cid(bundle_raw)
    blobs[bundle_cid] = bundle_raw

    now_ms = 1_750_000_000_000
    exp_ms = now_ms + 3_600_000
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=joiner_pid,
        node_pubkey=joiner_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=exp_ms,
        attestation_digest=ids.sha256(b"att-44"),
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, joiner_pid, now_ms=now_ms + 10)

    class _FakeRead:
        def __init__(self, val):
            self.value = val

    class _FakeCut:
        def __init__(self, pid, pub, head_time_ms):
            self._run = ro
            self._head = {"head_bundle_cid": bundle_cid, "time_unix_ms": head_time_ms}
            self._pid = pid
            self._pub = pub
            self._open_admission_reader = reader

        def current_participant(self, pid):
            assert pid == self._pid
            return _FakeRead({
                "incarnation": 1,
                "status": "live",
                "capacity_class": "spark-gb10-128",
                "node_pubkey": self._pub,
            })

        def blob(self, cid):
            return blobs[cid]

        def _participant_fences(self):
            return None

        def _check_current(self):
            return None

    # Stub RUN_OBJECTS.encode so minimal dict compares cleanly
    monkeypatch.setattr(S.RUN_OBJECTS, "encode", lambda obj: cbor.encode(obj))

    # 1. Valid open-admitted joiner gets signed class template
    cid_out, _raw_out, val_out = FNA.accepted_source(
        _FakeCut(joiner_pid, joiner_pub, now_ms + 500),
        run_object=ro,
        participant_id=joiner_pid,
        incarnation=1,
    )
    assert cid_out == t_spark_cid
    assert val_out["descriptor"]["kind"] == "spark-main-v1"

    # 2. Unadmitted stranger MUST be refused
    with pytest.raises(DynError) as ei:
        FNA.accepted_source(
            _FakeCut(stranger_pid, stranger_pub, now_ms + 500),
            run_object=ro,
            participant_id=stranger_pid,
            incarnation=1,
        )
    assert ei.value.status in (D.REFUSED_CAPACITY, D.RETRY_UNAVAILABLE)

    # 3. Expired head timestamp MUST refuse joiner
    with pytest.raises(DynError) as ei:
        FNA.accepted_source(
            _FakeCut(joiner_pid, joiner_pub, exp_ms + 1000),
            run_object=ro,
            participant_id=joiner_pid,
            incarnation=1,
        )
    assert ei.value.status == D.TOKEN_REJECTED

    # 4. Revoked joiner MUST be refused with REVOKED
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=joiner_pid,
        revoked_at_ms=now_ms + 600,
        reason="revoked-export-test",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, joiner_pid)
    with pytest.raises(DynError) as ei:
        FNA.accepted_source(
            _FakeCut(joiner_pid, joiner_pub, now_ms + 700),
            run_object=ro,
            participant_id=joiner_pid,
            incarnation=1,
        )
    assert ei.value.status == D.REVOKED
