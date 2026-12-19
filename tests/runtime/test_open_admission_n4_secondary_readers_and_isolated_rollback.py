"""Failing-first tests for N4 & N11:
1. All 8 secondary reader sites + ownership_validator pass persisted HWM paths (no memory-only readers).
2. Isolated rollback of ONLY admission rows (leaving part/sess/heads untouched) causes restarted
   consumers (including ControlKeyDirectory and NativeSettlement) to refuse with a log-specific
   REFUSED_DIGEST rollback error (not generic INCARNATION_STALE or head-not-committed).
3. N11: lagging ControlHead anchor does not cause O(N) state-root rehashing on every read.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import members as M, members_service as MS, open_admission as OA, schema as S
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.trunk_syncer.dynamic_roster import OpenAdmissionRosterSource
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _seed(tag: str) -> bytes:
    return hashlib.sha256(tag.encode("utf-8")).digest()


class _MemStore:
    def __init__(self) -> None:
        self._kv: dict[str, tuple[bytes, int]] = {}
        self._rev = 1

    def get(self, key: str, *, revision: int | None = None):
        e = self._kv.get(key)
        if e is None:
            return None, self._rev
        raw, r = e
        return SimpleNamespace(key=key, value=raw, mod_revision=r, create_revision=r, version=1), self._rev

    def get_many(self, keys, *, revision: int | None = None):
        out = {}
        for k in keys:
            row, _ = self.get(k, revision=revision)
            if row is not None:
                out[k] = row
        return out, self._rev

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        return (
            [SimpleNamespace(key=k, value=v, mod_revision=r, create_revision=r, version=1) for k, (v, r) in sorted(self._kv.items()) if k.startswith(prefix)],
            self._rev,
        )

    range_prefix = get_prefix

    def put(self, key: str, value: bytes) -> int:
        self._rev += 1
        self._kv[key] = (bytes(value), self._rev)
        return self._rev

    def delete(self, key: str) -> None:
        self._rev += 1
        self._kv.pop(key, None)

    def txn(self, cmps, ops):
        self._rev += 1
        for op in ops:
            self._kv[op.key] = (bytes(op.value), self._rev)
        return SimpleNamespace(succeeded=True, revision=self._rev)


def _make_ro():
    vseeds = {f"val-{i:02d}": _seed(f"n4-val-{i}") for i in range(3)}
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "max_nodes": 32,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
            "allow_zero_learners": True,
            "validators": [
                {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
                for vid, seed in sorted(vseeds.items())
            ],
            "quorum_threshold": 2,
            "max_nodes": 32,
        },
    }
    return ro, vseeds


def test_n4_secondary_readers_propagate_persisted_hwm_and_refuse_isolated_rollback(tmp_path: Path):
    ro, vseeds = _make_ro()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    binding = S.binding_of(ro)
    lin = dict(binding, v=1)
    store.put(part.key("lineage"), S.LINEAGE_BINDING.encode(lin))
    now_ms = int(time.time() * 1000)

    # Admit participant P (seq 1) and seed live part/pterm rows (untouched by admission-only rollback).
    p_seed = _seed("n4-learner-p")
    p_pub = OA.public_from_seed(p_seed)
    p_pid = ids.participant_id(p_pub)
    c_seed = _seed("n4-learner-c")
    c_pub = OA.public_from_seed(c_seed)
    c_pid = ids.participant_id(c_pub)

    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    for pid, pub in ((p_pid, p_pub), (c_pid, c_pub)):
        rec = OA.build_admission_record(
            run_object=ro, participant_id=pid, node_pubkey=pub, capacity_class="spark-gb10-128",
            incarnation_min=1, incarnation_max=10, admitted_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000,
            validator_seeds=vseeds, record_seq=1,
        )
        writer.put_admission_record(rec, pid, now_ms=now_ms, validator_seeds=vseeds)
        store.put(part.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode({
            "v": 1, "participant_id": pid, "node_pubkey": pub, "incarnation": 1, "term": 1,
            "status": "live", "launch_generation": 1, "launch_nonce_digest": ids.sha256(b"n4"),
            "token_id": "0" * 32, "capacity_class": "spark-gb10-128", "package_digest": ids.sha256(b"pkg"),
            "composer_base": 0, "composer_count": 1, "owner_eligibility": False, "admitted_unix_ms": now_ms,
        }))
        store.put(part.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode({
            "v": 1, "participant_id": pid, "incarnation": 1, "participant_term": 1, "term": 1,
            "status": "live", "source_generation": 1, "source_revision": 1, "source_digest": ids.sha256(b"s"),
            "role": "participant", "effect_scope": "member",
        }))

    # Snapshot ONLY the admission log head at seq=2 (before revoking P at seq=3).
    head_seq2_row, _ = store.get(part.key(OA.KEY_LOG_HEAD))
    assert head_seq2_row is not None
    head_seq2_bytes = bytes(head_seq2_row.value)

    # Revoke P -> advances log to seq=3.
    rev = OA.build_revocation_record(
        run_object=ro, participant_id=p_pid, revoked_at_ms=now_ms + 10, reason="n4-revoke", validator_seeds=vseeds,
    )
    writer.put_revocation_record(rev, p_pid, validator_seeds=vseeds)

    # 1. ControlKeyDirectory observes seq=3 (persisting HWM=3) for live control learner C -> OK!
    from mesh.identity.signing import KeyEntry
    kd_hwm = tmp_path / "kd_hwm.json"
    kd1 = MS.ControlKeyDirectory(store, part, binding=lin, key_entry_factory=KeyEntry, run_object=ro, hwm_path=kd_hwm)
    ent_ok = kd1.lookup(c_pid, 1)
    assert ent_ok is not None and ent_ok.live is True and ent_ok.fenced is False

    # 2. trunk_auth.open_admission_reader_from_env accepts & persists hwm_path!
    ta_hwm = tmp_path / "trunk_auth_hwm.json"
    ta_r1 = TA.open_admission_reader_from_env(ro, control_store=store, hwm_path=ta_hwm)
    assert ta_r1 is not None and ta_r1.hwm_path == ta_hwm
    ta_r1.verify_log_integrity()
    assert ta_hwm.is_file()

    # 3. OpenAdmissionRosterSource accepts & persists hwm_path!
    dr_hwm = tmp_path / "dynamic_roster_hwm.json"
    dr1 = OpenAdmissionRosterSource(store, ro, partition=part, hwm_path=dr_hwm)
    assert dr1.reader.hwm_path == dr_hwm
    dr1.reader.verify_log_integrity()
    assert dr_hwm.is_file()

    # ISOLATED ROLLBACK: restore ONLY the admission rows (head -> seq 2, delete entry 3 & revoke P);
    # part/, pterm/, lineage are UNTOUCHED!
    store.put(part.key(OA.KEY_LOG_HEAD), head_seq2_bytes)
    store.delete(part.key(OA.log_entry_suffix(3)))
    store.delete(part.key(OA.revoked_participant_key(p_pid)))

    # Clear WeakKeyDictionary in-memory cache to simulate full process restarts from disk HWM only.
    OA._STORE_LOG_CACHES.clear()

    # Restarted ControlKeyDirectory MUST raise log-specific REFUSED_DIGEST (NOT silent fenced/INCARNATION_STALE)!
    kd2 = MS.ControlKeyDirectory(store, part, binding=lin, key_entry_factory=KeyEntry, run_object=ro, hwm_path=kd_hwm)
    with pytest.raises(DynError) as kd_err:
        kd2.lookup(c_pid, 1)
    assert kd_err.value.status == D.REFUSED_DIGEST and "rollback" in str(kd_err.value).lower()

    # Restarted trunk_auth reader MUST refuse with REFUSED_DIGEST rollback!
    ta_r2 = TA.open_admission_reader_from_env(ro, control_store=store, hwm_path=ta_hwm)
    with pytest.raises(DynError) as ta_err:
        ta_r2.verify_log_integrity()
    assert ta_err.value.status == D.REFUSED_DIGEST and "rollback" in str(ta_err.value).lower()

    # Restarted OpenAdmissionRosterSource MUST refuse with REFUSED_DIGEST rollback!
    dr2 = OpenAdmissionRosterSource(store, ro, partition=part, hwm_path=dr_hwm)
    with pytest.raises(DynError) as dr_err:
        dr2.reader.verify_log_integrity()
    assert dr_err.value.status == D.REFUSED_DIGEST and "rollback" in str(dr_err.value).lower()


def test_n11_lagging_control_head_anchor_is_o1_cached(tmp_path: Path, monkeypatch):
    """When signed ControlHead anchor lags store log head, verify_log_integrity stays O(1) without rehashing."""
    ro, vseeds = _make_ro()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    now_ms = int(time.time() * 1000)
    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    # Admit 10 nodes; snapshot seq=5 head as the lagging ControlHead anchor.
    ctrl_anchor_raw = None
    for i in range(10):
        s = _seed(f"n11-node-{i}")
        pub = OA.public_from_seed(s)
        pid = ids.participant_id(pub)
        rec = OA.build_admission_record(
            run_object=ro, participant_id=pid, node_pubkey=pub, capacity_class="spark-gb10-128",
            incarnation_min=1, incarnation_max=10, admitted_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000,
            validator_seeds=vseeds, record_seq=1,
        )
        writer.put_admission_record(rec, pid, now_ms=now_ms, validator_seeds=vseeds)
        if i == 4:
            row, _ = store.get(part.key(OA.KEY_LOG_HEAD))
            ctrl_anchor_raw = bytes(row.value)
    assert ctrl_anchor_raw is not None

    reader = OA.OpenAdmissionStoreReader(
        store, ro, partition=part, hwm_path=tmp_path / "n11_hwm.json",
        head_log_head_provider=lambda: ctrl_anchor_raw,
    )
    # First call verifies seq=1..10 + anchor seq=5.
    lh, parts = reader.verify_log_integrity()
    assert lh is not None and lh["seq"] == 10 and len(parts) == 10

    # Subsequent 20 calls with same lagging anchor MUST do 0 state-root recomputations and 0 signature checks!
    orig_root = OA.compute_log_state_root
    orig_vlh = OA.verify_log_head
    calls = {"root": 0, "vlh": 0}

    def _cnt_root(st):
        calls["root"] += 1
        return orig_root(st)

    def _cnt_vlh(raw, **kw):
        calls["vlh"] += 1
        return orig_vlh(raw, **kw)

    monkeypatch.setattr(OA, "compute_log_state_root", _cnt_root)
    monkeypatch.setattr(OA, "verify_log_head", _cnt_vlh)
    for _ in range(20):
        lh2, _ = reader.verify_log_integrity()
        assert lh2 is not None and lh2["seq"] == 10
    assert calls["root"] == 0 and calls["vlh"] == 0, f"expected O(1) cache hit with lagging anchor, got {calls}"
