"""Failing-first tests for H2: no pre-sealed identities, no reserved spares, no founder exemption, zero-learner start."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import (
    genesis as G,
    members as M,
    members_service as MS,
    native_capability_policy as NCP,
    open_admission as OA,
    schema as S,
)
from mesh.data import canon_server as CS
from mesh.runtime import fleet_native_registry as FNR
from mesh.wire import cbor, ids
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


def _make_oa_ro(*, allow_zero_learners: bool = True, owners=(), reserved=None):
    vseeds = {f"val-{i:02d}": bytes([0x60 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key.encode())}
        for vid, seed in sorted(vseeds.items())
    ]
    inv_cid = ids.cid(b"native-exports-inv")
    shape_cid = ids.cid(b"shape-fine3")
    ni = {
        "v": 1,
        "mode": "signed-owner-inventory-v1",
        "inventory_cid": inv_cid,
        "owners": list(owners),
    }
    if reserved is not None:
        ni["reserved"] = list(reserved)
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "execution_profile": "production",
        "rank_count": 1,
        "max_nodes": 100,
        "m_min": 0 if allow_zero_learners else 1,
        "reserve": 0 if allow_zero_learners else 1,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "native_owner_layout": S.NATIVE_OWNER_LAYOUT_V2,
        "state_paging": {"v": 4},
        "geometry": {"layers": 2, "experts": 8, "B": 2, "slots": 16},
        "model": {"shape_id": "fine3_f7168_k10", "shape_cid": shape_cid, "sequence_length": 4096},
        "optimized_recipe": True,
        "native_exports_cid": inv_cid,
        "native_initialization": ni,
        "trunk_authority": "legacy_home",
        "open_admission": {
            "v": 1,
            "enabled": True,
            "allow_zero_learners": allow_zero_learners,
            "validators": ventries,
            "quorum_threshold": 2,
            "require_attestation": False,
        },
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": ventries,
        },
    }
    return ro, vseeds


def test_h2_founder_exemption_helper_removed():
    assert not hasattr(OA, "is_founding_or_reserved"), "founder/reserved exemption helper must be removed"


def test_h2_members_and_key_directory_refuse_unadmitted_even_if_in_owners():
    node_pub = bytes(SigningKey(bytes([0x66]) * 32).verify_key.encode())
    pid = ids.participant_id(node_pub)
    ro, _ = _make_oa_ro(
        allow_zero_learners=False,
        owners=[{"block": 0, "participant_id": pid, "incarnation": 1}],
    )
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")

    # Members._verify_open_admission MUST refuse an unadmitted identity even if present in owners!
    members = object.__new__(M.Members)
    members.store = store
    members.p = part
    empty_reads = SimpleNamespace(get=lambda _k: None)
    from mesh.control import txn as T
    with pytest.raises((DynError, T.Refuse)) as ei:
        members._verify_open_admission(
            None, empty_reads, ro,
            node_pubkey=node_pub,
            capacity_class="spark-gb10-128",
            incarnation=1,
            now_ms=int(time.time() * 1000),
        )
    assert ei.value.status == D.REFUSED_AUTH


def test_h2_schema_refuses_reserved_when_open_admission_sealed():
    res_pub = bytes(SigningKey(bytes([0x67]) * 32).verify_key.encode())
    res_pid = ids.participant_id(res_pub)
    ro, _ = _make_oa_ro(
        allow_zero_learners=True,
        owners=[],
        reserved=[{"participant_id": res_pid, "incarnation": 1, "capacity_class": "spark-gb10-128"}],
    )
    assert S.is_native_reserved(ro, res_pid, 1) is False
    with pytest.raises(DynError):
        S._native_initialization_policy(ro)


def test_h2_zero_learner_schema_capability_and_inventory_accept_empty_presealed_lists():
    ro, _ = _make_oa_ro(allow_zero_learners=True, owners=[])
    # 1. native_initialization with owners == [] MUST validate under allow_zero_learners
    S._native_initialization_policy(ro)

    # 2. native_exports inventory with exports == [] and non-empty class_templates MUST validate
    inv_raw = cbor.encode({
        "v": 1,
        "binding": S.binding_of(ro),
        "exports": [],
        "class_templates": [
            {"capacity_class": "m5max-128", "cid": ids.cid(b"tpl-mac")},
            {"capacity_class": "spark-gb10-128", "cid": ids.cid(b"tpl-spark")},
        ],
    })
    inv = FNR.inventory(inv_raw, ro)
    assert inv["exports"] == []
    assert len(inv["class_templates"]) == 2

    # 3. capability_limits v4 with subjects == [] MUST validate under allow_zero_learners
    from mesh.runtime.capability import SPARK_FLEX_RECIPE
    spark_row = {
        "hardware_cid": ids.cid(b"hw-spark"),
        "benchmark_cid": ids.cid(b"bench-spark"),
        "measured_tokens_per_s": 500,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 100,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "block_cap_1x": 0,
        "block_cap_2x": 0,
        "grant_token_cap": 262144,
        "owner_eligible": False,
        "execution_recipe_id": SPARK_FLEX_RECIPE,
    }
    mac_row = {
        "hardware_cid": ids.cid(b"hw-mac"),
        "benchmark_cid": ids.cid(b"bench-mac"),
        "measured_tokens_per_s": 200,
        "min_vram_bytes": 64 << 30,
        "min_tokens_per_s": 10,
        "microbatch_tokens": 4096,
        "accumulation": 1,
        "block_cap_1x": 0,
        "block_cap_2x": 0,
        "grant_token_cap": 262144,
        "owner_eligible": False,
    }
    table = {
        "v": 4,
        "execution_profile": "production",
        "shape_cid": ro["model"]["shape_cid"],
        "classes": {"spark-gb10-128": spark_row, "m5max-128": mac_row},
        "subjects": [],
    }
    validated = NCP.validate(table, ro)
    assert validated["subjects"] == []


def test_h2_kit_prepare_refuses_reserved_and_presealed_participants_under_open_admission(tmp_path):
    from ops.launch.fine3 import launch_common as lc

    with pytest.raises(SystemExit, match="reserve-participants"):
        lc._validate_open_admission_prepare_participants(
            open_admission_validators=3,
            participants_arg=None,
            reserve_participants_arg="spare-0=spark-gb10-128",
        )
    with pytest.raises(SystemExit, match="pre-sealed"):
        lc._validate_open_admission_prepare_participants(
            open_admission_validators=3,
            participants_arg="spark-0,spark-1",
            reserve_participants_arg="",
        )
    # Default with open_admission_validators=3 yields ZERO pre-sealed participants
    assert lc._validate_open_admission_prepare_participants(
        open_admission_validators=3,
        participants_arg=None,
        reserve_participants_arg="",
    ) == []
    # Base run (open_admission_validators=0) keeps default spark-0,spark-1
    assert lc._validate_open_admission_prepare_participants(
        open_admission_validators=0,
        participants_arg=None,
        reserve_participants_arg="",
    ) == ["spark-0", "spark-1"]
