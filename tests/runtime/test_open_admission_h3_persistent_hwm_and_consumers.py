"""Failing-first tests for H3: persistent fsync high-water marks across restarts,
signed-head anchoring at every consumer, seq=0 / absent-head fail-closed,
trunk home log-based eviction & store-outage fail-closed, and corpus/expert gates."""
from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from mesh.control import members as M, open_admission as OA, schema as S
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

    def snapshot(self) -> dict[str, tuple[bytes, int]]:
        return {k: (v.value, v.mod_revision) for k, v in self._data.items()}

    def restore(self, snap: dict[str, tuple[bytes, int]]) -> "_MemStore":
        s = _MemStore()
        for k, (val, r) in snap.items():
            s._data[k] = _MemRow(k, val, r)
            s._rev = max(s._rev, r)
        return s

    def get(self, key: str, *, revision=None):
        return self._data.get(key), self._rev

    def get_many(self, keys, *, revision=None):
        return ({k: self._data[k] for k in keys if k in self._data}, self._rev)

    def get_prefix(self, prefix: str, *, revision=None):
        return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._data[key] = _MemRow(key, bytes(value), self._rev)
        return self._rev

    def delete(self, key: str):
        self._rev += 1
        self._data.pop(key, None)

    def txn(self, cmps, ops):
        self._rev += 1
        for op in ops:
            self._data[op.key] = _MemRow(op.key, bytes(op.value), self._rev)

        class _Res:
            succeeded = True
            revision = self._rev

        return _Res()


def _make_ro():
    vseeds = {f"val-{i:02d}": bytes([0x41 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": OA.public_from_seed(seed)}
        for vid, seed in sorted(vseeds.items())
    ]
    ro = {
        "v": 3,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 600_000,
            "max_record_ttl_ms": 3_600_000,
            "require_attestation": False,
            "max_nodes": 16,
            "allow_zero_learners": True,
        },
        "validator_quorum": {"v": 1, "threshold": 2, "validators": ventries},
    }
    return ro, vseeds


def _admit_and_revoke(store, ro, vseeds, seed_byte: int):
    now_ms = int(time.time() * 1000)
    pub = OA.public_from_seed(bytes([seed_byte]) * 32)
    pid = ids.participant_id(pub)
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    reader = OA.OpenAdmissionStoreReader(store, ro)
    rec = OA.build_admission_record(
        run_object=ro, participant_id=pid, node_pubkey=pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 600_000,
        validator_seeds=quorum, record_seq=1,
    )
    reader.put_admission_record(rec, pid, now_ms=now_ms, validator_seeds=quorum)
    snap_before_revoke = store.snapshot()
    rev = OA.build_revocation_record(
        run_object=ro, participant_id=pid, revoked_at_ms=now_ms,
        reason="h3-test", validator_seeds=quorum, min_incarnation=1,
    )
    reader.put_revocation_record(rev, pid, validator_seeds=quorum)
    return pid, pub, snap_before_revoke


def test_h3_persisted_hwm_refuses_whole_log_rollback_after_restart(tmp_path, caplog):
    ro, vseeds = _make_ro()
    store = _MemStore()
    pid, pub, snap_seq1 = _admit_and_revoke(store, ro, vseeds, 0xB1)
    hwm_file = tmp_path / "consumer_hwm.json"

    # Consumer 1 sees seq=2 and persists HWM (fsync)
    r1 = OA.OpenAdmissionStoreReader(store, ro, hwm_path=hwm_file)
    head_doc, _ = r1.verify_log_integrity()
    assert head_doc is not None and head_doc["seq"] == 2
    assert hwm_file.is_file()

    # Roll entire store back to seq=1 (head, entries, and revoke row all restored to seq=1)
    rolled_store = store.restore(snap_seq1)

    # Fresh consumer (new store instance, fresh cache -> simulates process restart!)
    r2 = OA.OpenAdmissionStoreReader(rolled_store, ro, hwm_path=hwm_file)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(DynError) as ei:
            r2.verify_participant(pid, 1, node_pubkey=pub)
    assert ei.value.status == D.REFUSED_DIGEST
    assert any("rollback" in rec.message.lower() for rec in caplog.records)


def test_h3_head_seq_zero_with_existing_record_and_absent_head_after_seen_refused(tmp_path):
    ro, vseeds = _make_ro()
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    store = _MemStore()
    OA.bootstrap_empty_log_head(store, ro, validator_seeds=quorum)
    hwm_file = tmp_path / "seq0_hwm.json"

    # Consumer sees seq=0 head and persists head_ever_seen=True
    r1 = OA.OpenAdmissionStoreReader(store, ro, hwm_path=hwm_file)
    h0, _ = r1.verify_log_integrity()
    assert h0 is not None and h0["seq"] == 0

    # Write an unlogged admission record while head stays at seq=0 -> MUST BE REFUSED!
    now_ms = int(time.time() * 1000)
    pub = OA.public_from_seed(bytes([0xB2]) * 32)
    pid = ids.participant_id(pub)
    rec = OA.build_admission_record(
        run_object=ro, participant_id=pid, node_pubkey=pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 600_000,
        validator_seeds=quorum, record_seq=1,
    )
    r1.put_admission_record(rec, pid, now_ms=now_ms)  # raw put, NOT logged
    with pytest.raises(DynError) as ei:
        r1.verify_participant(pid, 1, node_pubkey=pub, now_ms=now_ms)
    assert ei.value.status == D.REFUSED_DIGEST

    # Delete the seq=0 head completely -> restarted consumer with hwm_file MUST REFUSE!
    part = S.Partition(ro["run_id"], "members")
    store.delete(part.key(OA.KEY_LOG_HEAD))
    fresh_store = store.restore(store.snapshot())
    r2 = OA.OpenAdmissionStoreReader(fresh_store, ro, hwm_path=hwm_file)
    with pytest.raises(DynError) as ei2:
        r2.verify_log_integrity()
    assert ei2.value.status == D.REFUSED_DIGEST


def test_h3_all_consumers_refuse_rollback_after_restart(tmp_path, monkeypatch):
    """Verify Members, ControlKeyDirectory, TrunkAuthVerifier, CanonAuthVerifier, and TrunkHome
    all enforce persisted HWM + signed-head anchor + log-based eviction."""
    ro, vseeds = _make_ro()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    pid, pub, snap_seq1 = _admit_and_revoke(store, ro, vseeds, 0xB3)
    now_ms = int(time.time() * 1000)

    # Put live participant + term row into BOTH stores so consumers reach open-admission checks
    pdoc = {
        "v": 1, "participant_id": pid, "node_pubkey": pub, "incarnation": 1, "term": 1,
        "status": "live", "launch_generation": 1, "launch_nonce_digest": ids.sha256(b"n"),
        "token_id": "0" * 32, "capacity_class": "spark-gb10-128", "package_digest": ids.sha256(b"p"),
        "composer_base": 0, "composer_count": 1, "owner_eligibility": False, "admitted_unix_ms": now_ms,
    }
    pterm = {
        "v": 1, "participant_id": pid, "incarnation": 1, "term": 1, "participant_term": 1,
        "status": "live", "source_generation": 1, "source_revision": 1,
        "source_digest": ids.sha256(b"s"), "role": "learner", "effect_scope": "all",
    }
    store.put(part.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode(pdoc))
    store.put(part.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(pterm))
    lin = {"v": 1, **S.binding_of(ro)}
    store.put(part.key("lineage"), S.LINEAGE_BINDING.encode(lin))

    rolled = store.restore(snap_seq1)
    rolled.put(part.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode(pdoc))
    rolled.put(part.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(pterm))
    rolled.put(part.key("lineage"), S.LINEAGE_BINDING.encode(lin))

    # 1. FleetMemberAuthenticator (corpus block fetch): sees seq=2 -> restart on rolled store -> refuses!
    from mesh.data.canon_server import FleetMemberAuthenticator
    canon_hwm = tmp_path / "canon_hwm.json"
    c1 = FleetMemberAuthenticator(binding=S.binding_of(ro), run_object=ro, hwm_path=canon_hwm)
    c1._etcd_store = store
    c1._members_part = part
    assert c1._lookup_etcd(pid, 1) is None  # revoked at seq=2, persists hwm_seq=2
    assert canon_hwm.is_file()
    c2 = FleetMemberAuthenticator(binding=S.binding_of(ro), run_object=ro, hwm_path=canon_hwm)
    c2._etcd_store = rolled
    c2._members_part = part
    assert c2._lookup_etcd(pid, 1) is None  # rollback caught via persisted HWM!

    # Also test L2: invalid MESH_CANON_RUN_OBJECT fails closed instead of silently skipping
    bad_ro_file = tmp_path / "corrupt_ro.cbor"
    bad_ro_file.write_bytes(b"not-valid-cbor")
    monkeypatch.setenv("MESH_CANON_RUN_OBJECT", str(bad_ro_file))
    with pytest.raises(RuntimeError):
        FleetMemberAuthenticator(binding=S.binding_of(ro))
    monkeypatch.delenv("MESH_CANON_RUN_OBJECT", raising=False)

    # 2. ControlKeyDirectory (relay per-request key lookup): sees seq=2 -> restart on rolled store -> fenced!
    from mesh.control.members_service import ControlKeyDirectory
    from mesh.identity.signing import KeyEntry
    kd_hwm = tmp_path / "keydir_hwm.json"
    kd1 = ControlKeyDirectory(store, part, binding=lin, key_entry_factory=KeyEntry, run_object=ro, hwm_path=kd_hwm)
    ent1 = kd1.lookup(pid, 1)
    assert ent1 is not None and ent1.fenced is True and ent1.live is False
    assert kd_hwm.is_file()
    kd2 = ControlKeyDirectory(rolled, part, binding=lin, key_entry_factory=KeyEntry, run_object=ro, hwm_path=kd_hwm)
    with pytest.raises(DynError) as kd2_err:
        kd2.lookup(pid, 1)
    assert kd2_err.value.status == D.REFUSED_DIGEST

    # 3. Grant issue (_verify_open_admission_log_state): sees seq=2 -> restart on rolled store -> REFUSED_DIGEST!
    from mesh.control.services.native_execution import _verify_open_admission_log_state
    grant_hwm = tmp_path / "grant_hwm.json"
    admit_row, _ = store.get(part.key(OA.admit_key(pid)))
    rev_row, _ = store.get(part.key(OA.revoked_participant_key(pid)))
    with pytest.raises(DynError) as g1_err:
        _verify_open_admission_log_state(
            store=store, run_object=ro, pid=pid, inc=1,
            admit_row=admit_row, rev_row=rev_row, hwm_path=grant_hwm,
        )
    assert g1_err.value.status == D.REVOKED
    assert grant_hwm.is_file()
    admit_row_r, _ = rolled.get(part.key(OA.admit_key(pid)))
    rev_row_r, _ = rolled.get(part.key(OA.revoked_participant_key(pid)))
    with pytest.raises(DynError) as g2_err:
        _verify_open_admission_log_state(
            store=rolled, run_object=ro, pid=pid, inc=1,
            admit_row=admit_row_r, rev_row=rev_row_r, hwm_path=grant_hwm,
        )
    assert g2_err.value.status == D.REFUSED_DIGEST

    # 4. RelayTrunkAuthVerifier (trunk offer at relay): sees seq=2 -> restart on rolled store -> refuses!
    from mesh.runtime.backbone.trunk_auth import RelayTrunkAuthVerifier, TrunkAuthError
    ta_hwm = tmp_path / "trunk_auth_hwm.json"
    rt1 = SimpleNamespace(ro=ro, store=store, members_partition=part, open_admission_hwm_path=ta_hwm)
    v1 = RelayTrunkAuthVerifier(dyn_runtime=rt1, open_admission_cache_ttl_s=0.0)
    with pytest.raises(TrunkAuthError):
        v1._check_open_admission_etcd(pid=pid, pub=pub, incarnation=1, run_id=ro["run_id"], require_admit=True)
    assert ta_hwm.is_file()
    rt2 = SimpleNamespace(ro=ro, store=rolled, members_partition=part, open_admission_hwm_path=ta_hwm)
    v2 = RelayTrunkAuthVerifier(dyn_runtime=rt2, open_admission_cache_ttl_s=0.0)
    with pytest.raises(TrunkAuthError):
        v2._check_open_admission_etcd(pid=pid, pub=pub, incarnation=1, run_id=ro["run_id"], require_admit=True)

    # 5. Expert server log anchor (Register / expert evidence / SyncExperts): sees seq=2 -> restart on rolled store -> refuses!
    from mesh.runtime.backbone.server import BackboneServicer
    exp_hwm = tmp_path / "expert_hwm.json"
    svc1 = object.__new__(BackboneServicer)
    svc1.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=SimpleNamespace(
        ro=ro, store=store, members_partition=part, open_admission_hwm_path=exp_hwm,
    )))
    ok1, err1 = svc1._verify_open_admission_log_anchor(ro["run_id"])
    assert ok1 is True and err1 == ""
    assert exp_hwm.is_file()
    svc2 = object.__new__(BackboneServicer)
    svc2.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=SimpleNamespace(
        ro=ro, store=rolled, members_partition=part, open_admission_hwm_path=exp_hwm,
    )))
    ok2, err2 = svc2._verify_open_admission_log_anchor(ro["run_id"])
    assert ok2 is False and "rollback" in err2.lower()

    # 6. Trunk home _poll_open_admission_revocations: evicts from LOG even when raw open-revoke/<pid> is DELETED!
    from ops.a1.run_syncer_home import Home
    from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
    store_deleted_rev = store.restore(store.snapshot())
    store_deleted_rev.delete(part.key(OA.revoked_participant_key(pid)))
    revoked_nids = []
    home = object.__new__(Home)
    home._lock = __import__("threading").Lock()
    home._oa_store = store_deleted_rev
    home._oa_part = part
    home._oa_run_object = ro
    home._oa_reader = OA.OpenAdmissionStoreReader(store_deleted_rev, ro, partition=part, hwm_path=tmp_path / "home_hwm.json")
    home._oa_evicted_nodes = set()
    home._last_oa_poll = 0.0
    home._oa_fail_closed = False
    home._oa_fail_closed_reason = ""
    home._oa_last_healthy_at = time.monotonic()
    home.cfg = SimpleNamespace(admission_store_grace_s=5.0)
    home.syncer = SimpleNamespace(revoke_node=lambda nid, min_incarnation=1: revoked_nids.append((nid, min_incarnation)))
    home._poll_ownership_epoch = lambda: None
    home._poll_open_admission_revocations()
    assert node_id_for_pubkey(pub) in [n for n, _ in revoked_nids], "home must evict from log when raw revoke row deleted"

    # 7. Trunk home restarted on rolled store refuses offers immediately via offer_auth_guard!
    home2 = object.__new__(Home)
    home2._lock = __import__("threading").Lock()
    home2._oa_store = rolled
    home2._oa_part = part
    home2._oa_run_object = ro
    home2._oa_reader = OA.OpenAdmissionStoreReader(rolled, ro, partition=part, hwm_path=tmp_path / "home_hwm.json")
    home2._oa_evicted_nodes = set()
    home2._last_oa_poll = 0.0
    home2._oa_fail_closed = False
    home2._oa_fail_closed_reason = ""
    home2._oa_last_healthy_at = time.monotonic()
    home2.cfg = SimpleNamespace(admission_store_grace_s=5.0)
    home2.syncer = SimpleNamespace(revoke_node=lambda nid, min_incarnation=1: None)
    home2._poll_ownership_epoch = lambda: None
    home2._poll_open_admission_revocations()
    assert home2._oa_fail_closed is True
    assert home2._check_open_admission_offer(None, None) == "open_admission_log_rollback"
