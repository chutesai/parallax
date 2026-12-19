"""Failing-first hardening tests for Item 3 (M5, L1, L2, M6, L3, L6)."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from nacl.signing import SigningKey

from mesh.control import members as M, open_admission as OA, schema as S
from mesh.runtime import fleet_native_hydration as FNH
from mesh.runtime.backbone import backbone_pb2 as pb, server as bb_server, trunk_auth as TA
from mesh.runtime.backbone.dyn_handlers import identity as dyn_identity
from mesh.wire import cbor, envelope as wire_env, ids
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
        self.read_count = 0

    def get(self, key: str, *, revision=None):
        self.read_count += 1
        return self._data.get(key), self._rev

    def get_many(self, keys, *, revision=None):
        self.read_count += 1
        return ({k: self._data[k] for k in keys if k in self._data}, self._rev)

    def get_prefix(self, prefix: str, *, revision=None):
        self.read_count += 1
        return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: str, value: bytes):
        self._rev += 1
        self._data[key] = _MemRow(key, value, self._rev)
        return self._rev


def _make_setup(max_nodes: int = 4):
    vseeds = {f"val-{i:02d}": bytes([0x30 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key.encode())}
        for vid, seed in sorted(vseeds.items())
    ]
    ro = {
        "v": 3,
        "run_genesis_id": "1" * 32,
        "run_id": "2" * 32,
        "lineage_id": "3" * 32,
        "max_nodes": max_nodes,
        "rank_count": 1,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "timing": {"T_coll": 60_000},
        "trunk_authority": "legacy_home",
        "native_owner_layout": "native-owner-grid-v2",
        "legacy_trunk_home": {"v": 1, "run_id": "2" * 32, "relays": ["127.0.0.1:9500"], "n_homes": 1, "n_fragments": 2, "run_epoch": 0},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": ventries,
            "quorum_threshold": 2,
            "require_attestation": False,
            "max_nodes": max_nodes,
        },
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": ventries,
        },
    }
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    return ro, quorum


def _seed_live_member(store: _MemStore, part: S.Partition, pub: bytes, *, inc: int, composer_base: int = 0):
    pid = ids.participant_id(pub)
    now_ms = int(time.time() * 1000)
    doc = {
        "v": 1,
        "participant_id": pid,
        "node_pubkey": pub,
        "incarnation": inc,
        "term": 1,
        "status": "live",
        "launch_generation": inc,
        "launch_nonce_digest": ids.sha256(b"nonce"),
        "token_id": "0" * 32,
        "capacity_class": "spark-gb10-128",
        "package_digest": ids.sha256(b"pkg"),
        "composer_base": composer_base,
        "composer_count": 1,
        "owner_eligibility": False,
        "admitted_unix_ms": now_ms,
    }
    store.put(part.key(S.rest("part", pid)), M.PARTICIPANT_RECORD.encode(doc))
    return pid


def test_m5_trunk_auth_rejects_superseded_claimed_incarnation():
    ro, quorum = _make_setup()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_seed = bytes([0x71]) * 32
    node_pub = bytes(SigningKey(node_seed).verify_key.encode())
    pid = _seed_live_member(store, part, node_pub, inc=2, composer_base=0)
    now_ms = int(time.time() * 1000)
    rec = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(rec, pid, now_ms=now_ms)

    dyn_rt = SimpleNamespace(ro=ro, store=store, members_partition=part)
    verifier = TA.RelayTrunkAuthVerifier(require_auth=True, dyn_runtime=dyn_rt, open_admission_cache_ttl_s=0.0)
    signer = TA.LearnerTrunkAuth(
        run_id=ro["run_id"],
        participant_id=pid,
        node_id=TA.node_id_for_pubkey(node_pub),
        seed=node_seed,
        pubkey=node_pub,
    )
    packets = [("o1", "fresh", b"payload")]

    # Superseded process claims incarnation=1 while live incarnation is 2 -> MUST fail!
    stale_env = {"fragment_id": 0, "version": 1, "node_id": signer.node_id, "incarnation": 1, "offer_id": "o1"}
    stale_meta = signer.submit_metadata(env_dict=stale_env, packets=packets)
    ctx_stale = SimpleNamespace(invocation_metadata=lambda: stale_meta)
    with pytest.raises(TA.TrunkAuthError, match="incarnation"):
        verifier.verify_submit(ctx_stale, run_id=ro["run_id"], env_dict=stale_env, packets=packets)

    # Live process claims incarnation=2 -> MUST succeed!
    live_env = {"fragment_id": 0, "version": 1, "node_id": signer.node_id, "incarnation": 2, "offer_id": "o1"}
    live_meta = signer.submit_metadata(env_dict=live_env, packets=packets)
    ctx_live = SimpleNamespace(invocation_metadata=lambda: live_meta)
    verifier.verify_submit(ctx_live, run_id=ro["run_id"], env_dict=live_env, packets=packets)


def test_l2_hydration_consults_admission_record_not_just_enabled():
    ro, quorum = _make_setup()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_pub = bytes(SigningKey(bytes([0x72]) * 32).verify_key.encode())
    pid = ids.participant_id(node_pub)

    # Unadmitted node attempting non-owner hydration MUST be refused even though open_admission is enabled!
    fleet = SimpleNamespace(
        learner=SimpleNamespace(
            run_object=ro,
            run_object_cid=ids.cid(b"ro"),
            pid=pid,
            inc=1,
            identity=SimpleNamespace(public_key=node_pub),
            gate=SimpleNamespace(learner_hydrated=False, hydration_channel=None),
        ),
        journal=SimpleNamespace(same_boot=True),
        reads=SimpleNamespace(open_admission_reader=reader),
    )
    body = {
        "mode": "legacy_home",
        "source": ids.cid(b"src"),
        "block": -1,
        "steps": 0,
        "tokens": 0,
        "local_resumed": False,
        "records": {},
        "reserved": True,
    }
    with pytest.raises(DynError) as ei:
        FNH.supervisor_hydrate(fleet, body, deadline=time.monotonic() + 30.0, cancel=threading.Event())
    assert ei.value.status in (D.REFUSED_CAPACITY, D.REFUSED_AUTH, D.REVOKED)


def test_m6_expert_register_checks_admission_and_bounds_world_size():
    ro, quorum = _make_setup(max_nodes=4)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = int(time.time() * 1000)

    # Seed one admitted live participant with composer_base=0, composer_count=1
    admitted_pub = bytes(SigningKey(bytes([0x73]) * 32).verify_key.encode())
    admitted_pid = _seed_live_member(store, part, admitted_pub, inc=1, composer_base=0)
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=admitted_pid,
        node_pubkey=admitted_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, admitted_pid, now_ms=now_ms)

    # Seed a revoked live participant with composer_base=1
    revoked_pub = bytes(SigningKey(bytes([0x74]) * 32).verify_key.encode())
    revoked_pid = _seed_live_member(store, part, revoked_pub, inc=1, composer_base=1)
    rev_admit = OA.build_admission_record(
        run_object=ro,
        participant_id=revoked_pid,
        node_pubkey=revoked_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(rev_admit, revoked_pid, now_ms=now_ms)
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=revoked_pid,
        revoked_at_ms=now_ms,
        reason="revoked-expert-test",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, revoked_pid)

    servicer = bb_server.BackboneServicer(bb_server.BackboneConfig())
    # This test calls Register in process with no caller: it is about the admitted set and the world
    # size bound. That the caller must prove it owns the composer id is checked with a real relay and
    # a separate client in tests/runtime/test_h14_register_caller_proof.py; here it is answered "yes".
    servicer._register_caller_refusal = lambda request, context: ""
    servicer.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(
            relay_runtime=SimpleNamespace(ro=ro, store=store, members_partition=part)
        )
    )

    # 1. Unadmitted composer_id=99 -> MUST be refused!
    rep_unadmitted = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=99, node_id=99, world_size=1, weight=1.0),
        None,
    )
    assert rep_unadmitted.accepted is False

    # 2. Revoked composer_id=1 -> MUST be refused!
    rep_revoked = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=1, node_id=1, world_size=1, weight=1.0),
        None,
    )
    assert rep_revoked.accepted is False

    # 3. Admitted composer_id=0 claiming absurd world_size=500 -> MUST be refused!
    rep_unbounded = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=0, node_id=0, world_size=500, weight=1.0),
        None,
    )
    assert rep_unbounded.accepted is False

    # 4. Admitted composer_id=0 claiming valid world_size=1 -> MUST succeed!
    rep_ok = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=0, node_id=0, world_size=1, weight=1.0),
        None,
    )
    assert rep_ok.accepted is True


def test_l6_identity_join_verifies_signature_before_store_reads():
    ro, _ = _make_setup()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")

    real_sk = SigningKey(bytes([0x81]) * 32)
    other_sk = SigningKey(bytes([0x82]) * 32)
    # Forge a join_request whose body claims real_sk's pubkey but is signed by other_sk
    forged_req = wire_env.sign(
        "join-request",
        {"node_pubkey": bytes(real_sk.verify_key), "launch_generation": 1},
        bytes(other_sk),
    )
    body = cbor.encode({"join_request": forged_req, "join_token": OA.OPEN_ADMIT_TOKEN})
    service = SimpleNamespace(
        members=SimpleNamespace(
            admission_settings=SimpleNamespace(binding=S.binding_of(ro), allowed_capacity_classes=("spark-gb10-128",)),
            admission_queue=None,
            participant=lambda pid: (_ for _ in ()).throw(AssertionError("store read before signature verify!")),
        )
    )
    queue = SimpleNamespace(members=service.members)
    service.members.admission_queue = queue
    runtime = SimpleNamespace(
        ro=ro,
        store=store,
        members_partition=part,
        clock=lambda: int(time.time() * 1000),
        admission_settings=service.members.admission_settings,
        admission_queue=queue,
        members_service=service,
        admission_policy=object(),
    )
    ctx = SimpleNamespace(
        deadline=time.monotonic() + 30.0,
        auth=SimpleNamespace(node_pubkey=bytes(real_sk.verify_key)),
    )
    handler = dyn_identity.AdmissionJoin(runtime)
    with pytest.raises(DynError):
        handler(ctx, body)
    assert store.read_count == 0, f"forged join triggered {store.read_count} store reads before sig check"


def test_l3_trunk_home_fails_closed_when_open_admission_etcd_missing(tmp_path, monkeypatch):
    from ops.a1 import run_syncer_home as rsh

    ro, _ = _make_setup()
    ro_path = tmp_path / "run-object.cbor"
    ctrl_sk = SigningKey(bytes([0x91]) * 32)
    ro_env = wire_env.sign("run-object", ro, bytes(ctrl_sk))
    ro_path.write_bytes(ro_env)

    monkeypatch.delenv("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", raising=False)
    monkeypatch.setenv("MESH_OPEN_ADMISSION_RUN_OBJECT", str(ro_path))

    home = object.__new__(rsh.Home)
    home.cfg = SimpleNamespace(run_object_path=str(ro_path))
    home.syncer = SimpleNamespace(auto_admit_guard=None)
    home._oa_store = None
    home._oa_reader = None
    home._oa_part = None
    home._oa_run_object = None
    home._init_open_admission_etcd()

    assert home.syncer.auto_admit_guard is not None, "must install fail-closed guard when etcd endpoints missing"
    assert home.syncer.auto_admit_guard(123, 1) == "open_admission_unavailable"


def test_l1_supersession_fence_pins_admission_and_revocation_rows_in_txn():
    ro, quorum = _make_setup()
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_pub = bytes(SigningKey(bytes([0x85]) * 32).verify_key.encode())
    pid = _seed_live_member(store, part, node_pub, inc=1, composer_base=0)
    now_ms = int(time.time() * 1000)
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=10,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms)

    # Verify _verify_open_admission pins BOTH open-admit/<pid> and open-revoke/<pid> in tx
    pinned: list[tuple[str, object]] = []

    class _FakeTx:
        def row(self, suffix, row_obj):
            pinned.append((suffix, row_obj))
            return self

    class _FakeReads:
        def __init__(self, data):
            self._d = data

        def get(self, suffix):
            return self._d.get(part.key(suffix))

    members = object.__new__(M.Members)
    members.p = part
    members._verify_open_admission(
        _FakeTx(),
        _FakeReads(store._data),
        ro,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation=2,
        now_ms=now_ms,
    )
    pinned_keys = {k for k, _ in pinned}
    assert OA.admit_key(pid) in pinned_keys
    assert OA.revoked_participant_key(pid) in pinned_keys

    # Now revoke and confirm _verify_open_admission fails closed with REVOKED inside the fence builder!
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms,
        reason="l1-revoke",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid)
    with pytest.raises(DynError) as ei:
        members._verify_open_admission(
            _FakeTx(),
            _FakeReads(store._data),
            ro,
            node_pubkey=node_pub,
            capacity_class="spark-gb10-128",
            incarnation=2,
            now_ms=now_ms,
        )
    assert ei.value.status == D.REVOKED
