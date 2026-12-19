"""Failing-first tests for H3: tamper-evident, validator-signed admission & revocation log."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.control import heads as H, open_admission as OA, schema as S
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

    def delete(self, key: str):
        self._rev += 1
        self._data.pop(key, None)
        return self._rev


def _make_env():
    vseeds = {f"val-{i:02d}": bytes([0x40 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key.encode())}
        for vid, seed in sorted(vseeds.items())
    ]
    ro = {
        "v": 3,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "max_nodes": 100,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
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
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    return ro, quorum


def test_h3_deleted_revocation_row_detected_and_refused():
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    pub = bytes(SigningKey(bytes([0x51]) * 32).verify_key.encode())
    pid = ids.participant_id(pub)
    now_ms = int(time.time() * 1000)

    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms, validator_seeds=quorum)
    rec, _ = reader.verify_participant(pid, 1, node_pubkey=pub, now_ms=now_ms)
    assert rec["participant_id"] == pid

    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms + 100,
        reason="h3-revoke",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid, validator_seeds=quorum)
    assert reader.is_revoked(pid, 1) is True

    # ATTACK 1: Compromised store writer deletes open-revoke/<pid>!
    store.delete(part.key(OA.revoked_participant_key(pid)))
    assert store.get(part.key(OA.revoked_participant_key(pid)))[0] is None

    # A fresh reader MUST STILL detect the revocation via the signed hash-chained log and refuse!
    fresh_reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    assert fresh_reader.is_revoked(pid, 1) is True
    with pytest.raises(DynError) as ei:
        fresh_reader.verify_participant(pid, 1, node_pubkey=pub, now_ms=now_ms + 200)
    assert ei.value.status in (D.REVOKED, D.REFUSED_DIGEST)


def test_h3_older_wider_record_rollback_detected_and_refused():
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    pub = bytes(SigningKey(bytes([0x52]) * 32).verify_key.encode())
    pid = ids.participant_id(pub)
    now_ms = int(time.time() * 1000)

    # First, wider record (inc 1..100)
    wide_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=100,
        admitted_at_ms=now_ms - 2000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(wide_raw, pid, now_ms=now_ms, validator_seeds=quorum)

    # Second, narrower replacement record (inc 1..2)
    narrow_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=2,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(narrow_raw, pid, now_ms=now_ms, validator_seeds=quorum)

    # ATTACK 2: Store writer writes the older, wider, unexpired record back over open-admit/<pid>!
    store.put(part.key(OA.admit_key(pid)), wide_raw)

    fresh_reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    with pytest.raises(DynError) as ei:
        fresh_reader.verify_participant(pid, 5, node_pubkey=pub, now_ms=now_ms)
    assert ei.value.status == D.REFUSED_DIGEST


def test_h3_log_head_rollback_or_deletion_detected_and_refused():
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    pub = bytes(SigningKey(bytes([0x53]) * 32).verify_key.encode())
    pid = ids.participant_id(pub)
    now_ms = int(time.time() * 1000)

    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms, validator_seeds=quorum)
    head_seq1 = store.get(part.key(OA.KEY_LOG_HEAD))[0].value

    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms + 100,
        reason="h3-rollback",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid, validator_seeds=quorum)
    head_seq2 = store.get(part.key(OA.KEY_LOG_HEAD))[0].value
    assert head_seq1 != head_seq2
    assert len(head_seq2) < 1024  # Constant O(1) size

    # Observe seq2
    assert reader.is_revoked(pid, 1) is True

    # ATTACK 3a: Store writer rolls back open-admit-log-head to seq1 AND deletes open-revoke/<pid>!
    store.put(part.key(OA.KEY_LOG_HEAD), head_seq1)
    store.delete(part.key(OA.revoked_participant_key(pid)))

    # Verifier holding HWM (or ControlHead carrying head_seq2) MUST refuse!
    node_reader = OA.OpenAdmissionStoreReader(
        store, ro, partition=part, head_log_head_provider=lambda: head_seq2
    )
    assert node_reader.is_revoked(pid, 1) is True
    with pytest.raises(DynError) as ei:
        node_reader.verify_participant(pid, 1, node_pubkey=pub, now_ms=now_ms + 200)
    assert ei.value.status == D.REFUSED_DIGEST

    # ATTACK 3b: Store writer deletes open-admit-log-head completely!
    store.delete(part.key(OA.KEY_LOG_HEAD))
    with pytest.raises(DynError) as ei2:
        node_reader.verify_participant(pid, 1, node_pubkey=pub, now_ms=now_ms + 200)
    assert ei2.value.status == D.REFUSED_DIGEST


def test_h3_log_head_exported_in_signed_control_head_even_with_light_heads():
    ro, _ = _make_env()
    # Must be included in signed ControlHead for open_admission runs (even when light_heads is on)
    assert H.head_source_key_included(ro, "members", OA.KEY_LOG_HEAD, version=2, cpu_r1=False, sharded=True) is True
    # Must NOT be included for base runs without open_admission
    base_ro = {"v": 2, "run_id": "b" * 32}
    assert H.head_source_key_included(base_ro, "members", OA.KEY_LOG_HEAD, version=2, cpu_r1=False, sharded=True) is False


def test_h3_node_detects_compromised_relay_withholding_revocation():
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    pub = bytes(SigningKey(bytes([0x54]) * 32).verify_key.encode())
    pid = ids.participant_id(pub)
    now_ms = int(time.time() * 1000)

    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    writer.put_admission_record(admit_raw, pid, now_ms=now_ms, validator_seeds=quorum)
    head_seq1 = store.get(part.key(OA.KEY_LOG_HEAD))[0].value

    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms + 100,
        reason="withheld-by-relay",
        validator_seeds=quorum,
    )
    writer.put_revocation_record(rev_raw, pid, validator_seeds=quorum)
    head_seq2 = store.get(part.key(OA.KEY_LOG_HEAD))[0].value

    # Compromised relay lies: serves old head_seq1 and omits revoke_raw!
    def lying_relay_lookup(req):
        return {
            "revision": 10,
            "admit_raw": admit_raw,
            "log_head_raw": head_seq1,
            "log_entries": {1: store.get(part.key(OA.log_entry_suffix(1)))[0].value},
        }

    relay_store = OA.RelayOpenAdmissionStore(lying_relay_lookup, ro, cache_ttl_s=0.0)
    # Node has head_seq2 from signed ControlHead!
    node_reader = OA.OpenAdmissionStoreReader(
        relay_store, ro, partition=part, head_log_head_provider=lambda: head_seq2
    )
    assert node_reader.is_revoked(pid, 1) is True
    with pytest.raises(DynError) as ei:
        node_reader.verify_participant(pid, 1, node_pubkey=pub, now_ms=now_ms + 200)
    assert ei.value.status == D.REFUSED_DIGEST


def test_h3_source_schemas_validates_open_admit_log_head_in_control_head_snapshot():
    from mesh.discovery import source_schemas as SS
    from mesh.wire import cbor
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    head_raw = OA.bootstrap_empty_log_head(store, ro, validator_seeds=quorum, partition=part)
    elem = {"domain": "members", "partition": "0", "k": OA.KEY_LOG_HEAD, "row": head_raw}
    SS.validate_source_row(elem, run_object=ro, _validated=True)
    tampered = cbor.decode(head_raw)
    tampered["signatures"][0]["sig"] = bytes([tampered["signatures"][0]["sig"][0] ^ 0xFF]) + tampered["signatures"][0]["sig"][1:]
    bad_elem = {"domain": "members", "partition": "0", "k": OA.KEY_LOG_HEAD, "row": cbor.encode(tampered)}
    with pytest.raises(DynError):
        SS.validate_source_row(bad_elem, run_object=ro, _validated=True)
    ro_legacy = dict(ro)
    ro_legacy.pop("open_admission")
    with pytest.raises(DynError):
        SS.validate_source_row(elem, run_object=ro_legacy, _validated=True)


def test_h3_lagging_control_head_behind_live_store_does_not_false_rollback():
    """Live etcd store advancing ahead of a not-yet-published ControlHead must succeed,
    while ControlHead actually rolling backward MUST still be rejected."""
    from mesh.wire import envelope
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = 1_750_000_000_000

    p1_pub = envelope.pubkey_of_seed(bytes([0x61]) * 32)
    p1 = ids.participant_id(p1_pub)
    r1 = OA.build_admission_record(
        run_object=ro, participant_id=p1, node_pubkey=p1_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r1, p1, now_ms=now_ms, validator_seeds=quorum)
    head_seq1 = store.get(part.key(OA.KEY_LOG_HEAD))[0].value

    p2_pub = envelope.pubkey_of_seed(bytes([0x62]) * 32)
    p2 = ids.participant_id(p2_pub)
    r2 = OA.build_admission_record(
        run_object=ro, participant_id=p2, node_pubkey=p2_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms + 100, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r2, p2, now_ms=now_ms + 100, validator_seeds=quorum)
    head_seq2 = store.get(part.key(OA.KEY_LOG_HEAD))[0].value

    # Store is already at seq=2, ControlHead snapshot is still at seq=1: must succeed!
    r_lag = OA.OpenAdmissionStoreReader(store, ro, partition=part, head_log_head_provider=lambda: head_seq1)
    hdoc, st = r_lag.verify_log_integrity()
    assert hdoc["seq"] == 2 and p1 in st and p2 in st

    # Advance ControlHead to seq=2, then attempt rollback of ControlHead to seq=1: MUST fail!
    r_adv = OA.OpenAdmissionStoreReader(store, ro, partition=part, head_log_head_provider=lambda: head_seq2)
    hdoc2, _ = r_adv.verify_log_integrity()
    assert hdoc2["seq"] == 2
    with pytest.raises(DynError) as ei:
        r_lag.verify_log_integrity()
    assert ei.value.status == D.REFUSED_DIGEST


def test_h3_concurrent_stale_mvcc_revision_returns_retry_while_real_rollback_refuses():
    """A pinned read at an older MVCC revision returns RETRY_UNAVAILABLE (not false REFUSED_DIGEST),
    while an actual rollback written at a newer revision still raises REFUSED_DIGEST."""
    from mesh.wire import envelope
    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = 1_750_000_000_000

    p1_pub = envelope.pubkey_of_seed(bytes([0x71]) * 32)
    p1 = ids.participant_id(p1_pub)
    r1 = OA.build_admission_record(
        run_object=ro, participant_id=p1, node_pubkey=p1_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r1, p1, now_ms=now_ms, validator_seeds=quorum)
    row1, rev1 = store.get(part.key(OA.KEY_LOG_HEAD))
    head1 = row1.value

    p2_pub = envelope.pubkey_of_seed(bytes([0x72]) * 32)
    p2 = ids.participant_id(p2_pub)
    r2 = OA.build_admission_record(
        run_object=ro, participant_id=p2, node_pubkey=p2_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms + 100, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r2, p2, now_ms=now_ms + 100, validator_seeds=quorum)
    hdoc2, _ = writer.verify_log_integrity()
    assert hdoc2["seq"] == 2

    # Simulate an older MVCC snapshot read at rev1 < hwm_revision returning head1:
    orig_get = store.get
    def _mvcc_get(key, *, revision=None):
        if revision == rev1 and key == part.key(OA.KEY_LOG_HEAD):
            return row1, rev1
        return orig_get(key, revision=revision)
    store.get = _mvcc_get
    with pytest.raises(DynError) as ei_stale:
        writer.verify_log_integrity(revision=rev1)
    assert ei_stale.value.status == D.RETRY_UNAVAILABLE

    # is_revoked must also propagate RETRY_UNAVAILABLE on a stale snapshot (not falsely return True):
    with pytest.raises(DynError) as ei_rev_stale:
        writer.is_revoked(p1, 1, revision=rev1)
    assert ei_rev_stale.value.status == D.RETRY_UNAVAILABLE

    # Real rollback written at a NEWER revision (latest): MUST still raise REFUSED_DIGEST!
    store.get = orig_get
    store.put(part.key(OA.KEY_LOG_HEAD), head1)
    with pytest.raises(DynError) as ei_rb:
        writer.verify_log_integrity()
    assert ei_rb.value.status == D.REFUSED_DIGEST
    assert writer.is_revoked(p1, 1) is True


def test_h3_admission_guard_propagates_retry_unavailable_not_revoked():
    """AdmissionGuard.snapshot must propagate RETRY_UNAVAILABLE from stale MVCC snapshot reads
    rather than converting it into terminal REVOKED."""
    from types import SimpleNamespace
    from mesh.control.services.admission_queue import CurrentAdmissionReader
    from mesh.wire import envelope

    ro, quorum = _make_env()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = 1_750_000_000_000

    p1_pub = envelope.pubkey_of_seed(bytes([0x81]) * 32)
    p1 = ids.participant_id(p1_pub)
    r1 = OA.build_admission_record(
        run_object=ro, participant_id=p1, node_pubkey=p1_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r1, p1, now_ms=now_ms, validator_seeds=quorum)
    row1, rev1 = store.get(part.key(OA.KEY_LOG_HEAD))

    p2_pub = envelope.pubkey_of_seed(bytes([0x82]) * 32)
    p2 = ids.participant_id(p2_pub)
    r2 = OA.build_admission_record(
        run_object=ro, participant_id=p2, node_pubkey=p2_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms + 100, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r2, p2, now_ms=now_ms + 100, validator_seeds=quorum)
    writer.verify_log_integrity()

    orig_get = store.get
    def _mvcc_get(key, *, revision=None):
        if revision == rev1 and key == part.key(OA.KEY_LOG_HEAD):
            return row1, rev1
        return orig_get(key, revision=revision)
    store.get = _mvcc_get

    part_doc = {
        "participant_id": p1,
        "incarnation": 1,
        "node_pubkey": p1_pub,
        "capacity_class": "spark-gb10-128",
        "admitted_unix_ms": now_ms,
        "status": "live",
        "term": 1,
    }
    guard = CurrentAdmissionReader.__new__(CurrentAdmissionReader)
    guard.members = SimpleNamespace(
        p=part,
        store=store,
        revocation_key=lambda pub: S.rest("rev", ids.sha256(pub).hex()),
    )
    guard.proven_source = None
    guard._run_object = lambda: ro
    guard._keys = lambda p, inc: (S.rest("part", p1),)
    reads = SimpleNamespace(
        partition=part,
        revision=rev1,
        rows={part.key(S.rest("part", p1)): SimpleNamespace(value=b"")},
        decoded=lambda k, schema: part_doc if k == S.rest("part", p1) else None,
        get=lambda k: None,
    )
    tx = SimpleNamespace(p=part)
    with pytest.raises(DynError) as ei:
        guard.snapshot(tx, reads, p1, 1, now_ms=now_ms + 200)
    assert ei.value.status == D.RETRY_UNAVAILABLE


def test_h3_put_admission_and_revocation_commit_atomically_in_single_txn():
    """put_admission_record and put_revocation_record must commit record + log entry + log head
    in a single atomic txn revision when store.txn is available so renewals never expose torn state."""
    from types import SimpleNamespace
    from mesh.wire import envelope

    ro, quorum = _make_env()
    store = _MemStore()
    txn_batches: list[list[str]] = []

    def _txn(compares, success, failure=()):
        _ = (compares, failure)
        keys = []
        for op in success:
            store.put(op.key, op.value)
            keys.append(op.key)
        txn_batches.append(keys)
        return SimpleNamespace(succeeded=True, revision=store._rev, responses=[])

    store.txn = _txn
    part = S.Partition(ro["run_id"], "members")
    writer = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = 1_750_000_000_000

    p1_pub = envelope.pubkey_of_seed(bytes([0x91]) * 32)
    p1 = ids.participant_id(p1_pub)
    r1 = OA.build_admission_record(
        run_object=ro, participant_id=p1, node_pubkey=p1_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000, validator_seeds=quorum,
    )
    writer.put_admission_record(r1, p1, now_ms=now_ms, validator_seeds=quorum)
    assert len(txn_batches) == 1
    assert set(txn_batches[0]) == {
        part.key(OA.admit_key(p1)),
        part.key(OA.log_entry_suffix(1)),
        part.key(OA.KEY_LOG_HEAD),
    }

    rev1 = OA.build_revocation_record(
        run_object=ro, participant_id=p1, min_incarnation=1,
        revoked_at_ms=now_ms + 100, reason="test-atomic", validator_seeds=quorum,
    )
    writer.put_revocation_record(rev1, p1, validator_seeds=quorum)
    assert len(txn_batches) == 2
    assert set(txn_batches[1]) == {
        part.key(OA.revoked_participant_key(p1)),
        part.key(OA.log_entry_suffix(2)),
        part.key(OA.KEY_LOG_HEAD),
    }
