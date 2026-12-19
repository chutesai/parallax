"""Failing-first tests for fail-closed open admission & revocation across ControlKeyDirectory,
RelayTrunkAuthVerifier, FleetMemberAuthenticator (canon_server), and RelayOpenAdmissionStore (Commit 5)."""
from __future__ import annotations

import json
import time
import pytest
from nacl.signing import SigningKey

from mesh.control import members as M
from mesh.control import members_service as MS
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.data.canon_server import FleetMemberAuthenticator
from mesh.runtime.backbone import trunk_auth as TA
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 1, lease: int = 0):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = lease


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

    def get_many(self, keys, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        return {k: (_MemRow(k, self.data[k], r) if k in self.data else None) for k in keys}, r

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        return [_MemRow(k, v, r) for k, v in sorted(self.data.items()) if k.startswith(prefix)], r


def _make_validators():
    seeds = {}
    entries = []
    for i in range(3):
        seed = bytes([0xE0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        seeds[vid] = seed
        entries.append({"validator_id": vid, "pubkey": pub})
    return seeds, entries


def _make_run_object(ventries):
    return {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "6" * 32,
        "lineage_id": "b" * 32,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "validator_quorum": {
            "v": 1,
            "threshold": 2,
            "validators": ventries,
        },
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


def _seed_live_member(store: _MemStore, part: S.Partition, binding: dict, pub: bytes, *, inc: int = 1):
    pid = ids.participant_id(pub)
    store.put(part.key("lineage"), S.LINEAGE_BINDING.encode(dict(binding, v=1)))
    store.put(
        part.key(S.rest("part", pid)),
        M.PARTICIPANT_RECORD.encode({
            "v": 1,
            "participant_id": pid,
            "node_pubkey": pub,
            "incarnation": inc,
            "term": 1,
            "status": "live",
            "launch_generation": 1,
            "launch_nonce_digest": ids.sha256(b"nonce"),
            "package_digest": b"\x11" * 32,
            "capacity_class": "spark-gb10-128",
            "token_id": "tok-" + pid[:16],
            "composer_base": 2,
            "composer_count": 1,
            "owner_eligibility": False,
            "admitted_unix_ms": 1_750_000_000_000,
        }),
    )
    store.put(
        part.key(S.rest("pterm", pid)),
        M.PARTICIPANT_TERM.encode({
            "v": 1,
            "participant_id": pid,
            "incarnation": inc,
            "term": 1,
            "participant_term": 1,
            "status": "live",
            "role": "trainer",
            "effect_scope": "participant",
            "source_generation": 1,
            "source_revision": 1,
            "source_digest": ids.sha256(b"src"),
        }),
    )
    return pid


def test_control_key_directory_enforces_open_admission_and_revocation():
    vseeds, ventries = _make_validators()
    ro = _make_run_object(ventries)
    binding = S.binding_of(ro)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_seed = bytes([0x51]) * 32
    node_pub = bytes(SigningKey(node_seed).verify_key.encode())
    pid = _seed_live_member(store, part, binding, node_pub, inc=1)

    now_ms = int(time.time() * 1000)
    kd = MS.ControlKeyDirectory(store, part, binding=dict(binding, v=1), run_object=ro)

    # Unadmitted non-founding key MUST NOT be live
    entry = kd.lookup(pid, 1)
    assert entry is not None and entry.live is False and entry.fenced is True

    # Admit with 2-of-3 quorum -> becomes live!
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms)
    entry = kd.lookup(pid, 1)
    assert entry is not None and entry.live is True and entry.fenced is False

    # Revoke with 2-of-3 quorum -> immediately fenced & not live!
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms,
        reason="kd-revoke",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid)
    entry = kd.lookup(pid, 1)
    assert entry is not None and entry.live is False and entry.fenced is True


def test_relay_trunk_auth_accepts_open_admitted_without_join_token_and_blocks_revoked():
    vseeds, ventries = _make_validators()
    ro = _make_run_object(ventries)
    binding = S.binding_of(ro)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_seed = bytes([0x52]) * 32
    node_pub = bytes(SigningKey(node_seed).verify_key.encode())
    pid = _seed_live_member(store, part, binding, node_pub, inc=1)
    nid = TA.node_id_for_pubkey(node_pub)
    now_ms = int(time.time() * 1000)

    dyn_rt = type("DynRT", (), {"store": store, "ro": ro, "members_partition": part})()
    verifier = TA.RelayTrunkAuthVerifier(require_auth=True, dyn_runtime=dyn_rt, open_admission_cache_ttl_s=0.0)
    learner_auth = TA.LearnerTrunkAuth(
        run_id=ro["run_id"],
        participant_id=pid,
        node_id=nid,
        pubkey=node_pub,
        seed=node_seed,
        join_token_bytes=None,
    )

    env_dict = {"fragment_id": 0, "version": 1, "node_id": nid, "incarnation": 1, "offer_id": "offer-1"}
    packets = [("rda", "c1", b"payload")]

    class _Ctx:
        def __init__(self, md):
            self._md = md

        def invocation_metadata(self):
            return self._md

    md = learner_auth.submit_metadata(env_dict=env_dict, packets=packets)

    # Unadmitted key MUST be refused
    with pytest.raises(TA.TrunkAuthError):
        verifier.verify_submit(_Ctx(md), run_id=ro["run_id"], env_dict=env_dict, packets=packets)

    # Admit with 2-of-3 quorum -> accepted without static admitted_nodes or join.token!
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms)
    out = verifier.verify_submit(_Ctx(md), run_id=ro["run_id"], env_dict=env_dict, packets=packets)
    assert len(out) == 1

    # Rejoined participant at members/0 inc=2: superseded inc=1 offer MUST be rejected (M5),
    # while a fresh inc=2 offer (or participant_incarnation=2 with local hydrate counter=1) MUST succeed.
    _seed_live_member(store, part, binding, node_pub, inc=2)
    with pytest.raises(TA.TrunkAuthError, match="incarnation"):
        verifier.verify_submit(_Ctx(md), run_id=ro["run_id"], env_dict=env_dict, packets=packets)
    signer_inc2 = TA.LearnerTrunkAuth(
        run_id=ro["run_id"],
        participant_id=pid,
        node_id=nid,
        seed=node_seed,
        pubkey=node_pub,
        participant_incarnation=2,
    )
    md2 = signer_inc2.submit_metadata(env_dict=env_dict, packets=packets)
    out2 = verifier.verify_submit(_Ctx(md2), run_id=ro["run_id"], env_dict=env_dict, packets=packets)
    assert len(out2) == 1

    # Revoke -> immediately refused!
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms,
        reason="trunk-revoke",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid)
    with pytest.raises(TA.TrunkAuthError):
        verifier.verify_submit(_Ctx(md), run_id=ro["run_id"], env_dict=env_dict, packets=packets)


def test_canon_server_authenticator_enforces_open_admission_and_revocation():
    vseeds, ventries = _make_validators()
    ro = _make_run_object(ventries)
    binding = S.binding_of(ro)
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_seed = bytes([0x53]) * 32
    node_pub = bytes(SigningKey(node_seed).verify_key.encode())
    pid = _seed_live_member(store, part, binding, node_pub, inc=1)
    now_ms = int(time.time() * 1000)

    auth = FleetMemberAuthenticator(binding=binding, run_id=ro["run_id"], cache_ttl_s=0.0, run_object=ro)
    auth._etcd_store = store
    auth._members_part = part

    # Unadmitted -> None (HTTP 403)
    assert auth.lookup_pubkey(pid, 1) is None

    # Admitted -> returns pubkey
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=bytes(32),
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms)
    # A miss answered just before the admission is remembered for a short time (at most 0.5 s;
    # 0.05 s with the smallest cache lifetime, which this authenticator asks for). The key must
    # be answered once that time has passed, and never later than the 0.5 s bound.
    t_admit = time.monotonic()
    got = auth.lookup_pubkey(pid, 1)
    while got is None and time.monotonic() - t_admit < 0.5:
        time.sleep(0.01)
        got = auth.lookup_pubkey(pid, 1)
    assert got == node_pub
    # an authenticator that never answered a miss for this learner answers at once
    fresh = FleetMemberAuthenticator(binding=binding, run_id=ro["run_id"], cache_ttl_s=0.0, run_object=ro)
    fresh._etcd_store = store
    fresh._members_part = part
    assert fresh.lookup_pubkey(pid, 1) == node_pub

    # Revoked -> returns None immediately!
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms,
        reason="canon-revoke",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid)
    # an authenticator that never answered for this learner refuses at once
    fresh2 = FleetMemberAuthenticator(binding=binding, run_id=ro["run_id"], cache_ttl_s=0.0, run_object=ro)
    fresh2._etcd_store = store
    fresh2._members_part = part
    assert fresh2.lookup_pubkey(pid, 1) is None
    # one that answered the key just before keeps that answer for its cache lifetime (0.05 s
    # here, the smallest; 5 s by default) and refuses once it has passed
    t_revoke = time.monotonic()
    got = auth.lookup_pubkey(pid, 1)
    while got is not None and time.monotonic() - t_revoke < 0.5:
        time.sleep(0.01)
        got = auth.lookup_pubkey(pid, 1)
    assert got is None


def test_verify_admission_record_check_expiry_flag():
    vseeds, ventries = _make_validators()
    ro = _make_run_object(ventries)
    node_pub = bytes(SigningKey(bytes([0x61]) * 32).verify_key.encode())
    pid = ids.participant_id(node_pub)
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    now_ms = int(time.time() * 1000)

    expired_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 10_000,
        expires_at_ms=now_ms - 1_000,
        attestation_digest=bytes(32),
        validator_seeds=quorum,
    )
    with pytest.raises(DynError) as exc:
        OA.verify_admission_record(expired_raw, run_object=ro, participant_id=pid, now_ms=now_ms)
    assert exc.value.status == D.TOKEN_REJECTED

    rec = OA.verify_admission_record(
        expired_raw,
        run_object=ro,
        participant_id=pid,
        incarnation=2,
        now_ms=now_ms,
        check_expiry=False,
    )
    assert rec["participant_id"] == pid
    assert rec["capacity_class"] == "spark-gb10-128"


def test_native_settlement_conjoin_accepts_open_admitted_and_refuses_unadmitted(monkeypatch):
    from types import SimpleNamespace
    from mesh.control.services.native_execution import NativeGrantExecution
    from mesh.data import native_settlement as NS

    vseeds, ventries = _make_validators()
    ro = _make_run_object(ventries)
    ro["native_exports_cid"] = b"\x33" * 32
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)

    node_pub = bytes(SigningKey(bytes([0x62]) * 32).verify_key.encode())
    pid = ids.participant_id(node_pub)
    now_ms = int(time.time() * 1000)
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    inv = {
        "exports": [],
        "class_templates": [{"capacity_class": "spark-gb10-128"}],
    }
    monkeypatch.setattr(NS, "checked", lambda fetch, cid: b"inv")
    monkeypatch.setattr(NS, "inventory", lambda raw, run: inv)
    monkeypatch.setattr(NS.S.RUN_OBJECTS, "encode", lambda run: b"run-raw")
    called = []
    monkeypatch.setattr(NS, "conjoin_sources", lambda *a, **kw: called.append(a))

    execution = object.__new__(NativeGrantExecution)
    execution.raw = b"run-raw"
    execution.reads = SimpleNamespace(fetch=lambda cid: b"x", keeper=None)
    execution.owner_policy = SimpleNamespace(
        check=lambda r, p, f: {"v": 2, "execution_profile": "production"}
    )
    authority = SimpleNamespace(
        ro=ro,
        store=store,
        native_execution=execution,
        supported_run_versions=(2,),
    )

    # Unadmitted participant MUST be refused with REFUSED_AUTH
    with pytest.raises(DynError) as exc:
        NS.conjoin(authority, None, {}, pid, 1, "rid-1", None)
    assert exc.value.status == D.REFUSED_AUTH
    assert not called

    # Even an expired (fenced tail) quorum-signed open-admission record MUST settle cleanly
    expired_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 10_000,
        expires_at_ms=now_ms - 1_000,
        attestation_digest=bytes(32),
        validator_seeds=quorum,
    )
    reader.put_admission_record(expired_raw, pid, now_ms=now_ms - 5_000)
    NS.conjoin(authority, None, {}, pid, 1, "rid-1", None)
    assert len(called) == 1


def test_members_begin_supersession_decodes_policy_copy_without_policy_schema_attr(monkeypatch):
    from types import SimpleNamespace

    node_pub = bytes(SigningKey(bytes([0x63]) * 32).verify_key.encode())
    pid = ids.participant_id(node_pub)
    vseeds, ventries = _make_validators()
    ro = _make_run_object(ventries)
    now_ms = int(time.time() * 1000)
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}

    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    admit_raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=node_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms - 1000,
        expires_at_ms=now_ms + 3_600_000,
        validator_seeds=quorum,
    )
    reader.put_admission_record(admit_raw, pid, now_ms=now_ms)
    store.put(part.key("policy"), b"raw-policy")
    _seed_live_member(store, part, S.binding_of(ro), node_pub, inc=1)

    monkeypatch.setattr(S.POLICY_COPIES, "decode", lambda raw: ro)

    members = object.__new__(M.Members)
    members.store = store
    members.p = part
    members.clock = lambda: now_ms
    members.admission_settings = object()
    fenced = []
    members._fence = lambda *a, **kw: fenced.append((a, kw)) or "fenced-ok"

    admission = SimpleNamespace(
        request={"node_pubkey": node_pub, "launch_generation": 2},
        capacity_class="spark-gb10-128",
    )
    assert members.begin_supersession(admission, head_cid=b"\x00" * 34) == "fenced-ok"
    assert len(fenced) == 1


