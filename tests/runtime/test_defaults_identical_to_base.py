"""Tests verifying defaults match base 589306942 and per-process env switches are removed (M1)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from nacl.signing import SigningKey

from mesh.control import members as M, open_admission as OA, schema as S
from mesh.runtime.backbone import server as bb_server, trunk_auth as TA
from mesh.wire import cbor, envelope as wire_env, ids
from mesh.wire.status import DynError, DynStatus as D


REPO_ROOT = Path(__file__).resolve().parents[2]


class _MemRow:
    def __init__(self, key: bytes, value: bytes, mod_rev: int = 1, create_rev: int = 1, version: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_rev
        self.create_revision = create_rev
        self.version = version
        self.lease = 0


class _MemStore:
    def __init__(self):
        self._data: dict[bytes, _MemRow] = {}
        self._rev = 1
        self.read_keys: list[bytes] = []

    def get(self, key: bytes, *, revision=None):
        self.read_keys.append(key)
        return self._data.get(key), self._rev

    def get_many(self, keys, *, revision=None):
        self.read_keys.extend(keys)
        return ({k: self._data[k] for k in keys if k in self._data}, self._rev)

    def get_prefix(self, prefix: bytes, *, revision=None):
        self.read_keys.append(prefix)
        return ([v for k, v in sorted(self._data.items()) if k.startswith(prefix)], self._rev)

    def put(self, key: bytes, value: bytes):
        self._rev += 1
        self._data[key] = _MemRow(key, value, self._rev, self._rev, 1)
        return self._rev


def _make_oa_ro(enabled: bool = True):
    vseeds = {f"val-{i:02d}": bytes([0x10 + i]) * 32 for i in range(3)}
    ventries = [
        {"validator_id": vid, "pubkey": bytes(SigningKey(seed).verify_key.encode())}
        for vid, seed in sorted(vseeds.items())
    ]
    ro = {
        "v": 3,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "open_admission": {
            "v": 1,
            "enabled": enabled,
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


def test_m1_per_process_env_switches_removed_and_revocation_stays_fail_closed(monkeypatch):
    ro, vseeds = _make_oa_ro(enabled=True)
    assert not hasattr(OA, "kill_switch_disabled"), "per-process kill_switch_disabled must be removed"
    assert not hasattr(OA, "ENV_DISABLE_OPEN_ADMISSION")
    assert not hasattr(OA, "KILL_SWITCH_ENV")

    node_pub = bytes(SigningKey(bytes([0x55]) * 32).verify_key.encode())
    pid = ids.participant_id(node_pub)
    now_ms = int(time.time() * 1000)
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    quorum = {"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]}
    rev_raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=now_ms,
        reason="m1-check",
        validator_seeds=quorum,
    )
    reader.put_revocation_record(rev_raw, pid)

    # Setting legacy env vars MUST NOT disable open admission or bypass revocation.
    monkeypatch.setenv("MESH_OPEN_ADMISSION_DISABLE", "1")
    monkeypatch.setenv("MESH_OPEN_ADMISSION", "0")
    assert OA.is_enabled(ro) is True
    assert reader.is_revoked(pid, 1) is True
    with pytest.raises(DynError) as ei:
        reader.verify_participant(pid, 1, node_pubkey=node_pub, now_ms=now_ms + 1000)
    assert ei.value.status == D.REVOKED

    # Only the sealed RunObject parameter disables open admission.
    ro_disabled, _ = _make_oa_ro(enabled=False)
    assert OA.is_enabled(ro_disabled) is False


def test_l7_is_open_admit_token_rejects_none_and_legacy_literal():
    assert OA.is_open_admit_token(None) is False
    assert OA.is_open_admit_token(b"OPEN_ADMIT_V1") is False
    assert OA.is_open_admit_token(OA.OPEN_ADMIT_TOKEN) is True
    assert OA.is_open_admit_token(b"") is True


def test_change4_evl_signed_run_owner_gated_and_matches_live_two_learner_geometry():
    from mesh.runtime.active_assignment import physical_owner

    run_id = "r" * 32
    # Live 2-learner geometry: fine3_p20_e96_k10_f7168 (layers=20, experts=96, B=128, 2 owners)
    owners = [{"block": b, "participant_id": f"owner-{b % 2}"} for b in range(128)]
    base_ro = {
        "run_id": run_id,
        "geometry": {"layers": 20, "experts": 96, "B": 128, "slots": 1920},
        "native_initialization": {"owners": owners},
    }
    servicer = object.__new__(bb_server.BackboneServicer)
    servicer.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=base_ro))
    )

    # At base defaults (no open_admission, no reserved), _evl_signed_run_owner MUST NOT intercept.
    assert servicer._evl_signed_run_owner(run_id, 0, 0) == (False, None)

    # With open_admission enabled, it resolves exact signed owner and matches base physical_owner for 2 learners.
    oa_ro, _ = _make_oa_ro(enabled=True)
    oa_ro.update(base_ro)
    servicer.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=oa_ro))
    )
    for layer in range(20):
        for exp in range(96):
            resolved, owner = servicer._evl_signed_run_owner(run_id, layer, exp)
            assert resolved is True
            assert owner == int(physical_owner(exp, 2, layer_index=layer))


def test_change5_launch_templates_do_not_set_p1_partial_by_default():
    for rel in (
        "ops/launch/fine3/templates/fine3_p20_e96_k10_f7168.json",
        "ops/launch/fine3/templates/fine3_p2_e8_k2_d128_cpu.json",
    ):
        doc = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert "p1_partial" not in doc.get("legacy_trunk_home", {}), f"{rel} should not force p1_partial at defaults"


def test_change7_supervisor_service_no_15s_wait_when_not_open_admission():
    from mesh.runtime import fleet_provider as FP

    cancel = threading.Event()
    ctx = SimpleNamespace(cancel=cancel)
    keeper = SimpleNamespace(current=lambda: None, _last_run_object={"run_id": "x" * 32})
    session = SimpleNamespace(
        keeper=keeper,
        join=SimpleNamespace(reply={"participant_id": "p1", "incarnation": 1}),
    )
    result = SimpleNamespace(participant_id="p1", incarnation=1, _participant_session=session)
    t0 = time.monotonic()
    with pytest.raises(DynError) as ei:
        FP.supervisor_service(ctx, result)
    elapsed = time.monotonic() - t0
    assert ei.value.status == D.HEAD_STALE
    assert elapsed < 1.0, f"base supervisor_service should fail immediately without 15s wait (took {elapsed:.2f}s)"


def test_change8_members_skips_open_admission_keys_for_base_runs():
    node_pub = bytes(SigningKey(bytes([0x44]) * 32).verify_key.encode())
    store = _MemStore()
    part = S.Partition("d" * 32, "members")
    members = object.__new__(M.Members)
    members.store = store
    members.p = part
    members.binding = {"run_genesis_id": "a" * 32, "run_id": "d" * 32, "lineage_id": "c" * 32}
    members.clock = lambda: int(time.time() * 1000)
    members.admission_settings = object()
    # Base run (no open_admission in sealed RunObject)
    members.admission_selection = SimpleNamespace(ro={"run_id": "d" * 32})
    members.base = lambda r: (None, {"run_status": "TRAINING"})
    members._admission_guard = lambda *a, **kw: None
    members._descriptor = lambda *a, **kw: None

    admission = SimpleNamespace(
        request={"node_pubkey": node_pub, "expected_participant_floor": 0, "launch_generation": 1},
        expires_unix_ms=int(time.time() * 1000) + 60_000,
        capacity_class="spark-gb10-128",
        token_id="tok-1",
    )
    members.preflight_join(admission)
    assert not any("open-admit/" in str(k) or "open-revoke/" in str(k) for k in store.read_keys), (
        f"base preflight_join should not read open-admission keys: {store.read_keys}"
    )

    store.read_keys.clear()
    fenced = []
    members._fence = lambda *a, **kw: fenced.append((a, kw)) or "ok"
    assert members.begin_supersession(admission, head_cid=b"\x00" * 34) == "ok"
    assert store.read_keys == [], f"begin_supersession must not perform an extra pre-fence read: {store.read_keys}"
    assert len(fenced) == 1


def test_change3_verify_join_token_accepts_standard_kit_token():
    ctrl_sk = SigningKey(bytes([0x21]) * 32)
    node_pub = bytes(SigningKey(bytes([0x22]) * 32).verify_key.encode())
    now_ms = int(time.time() * 1000)
    body = {
        "v": 1,
        "run_id": "run-live-2spark",
        "node_pubkey_digest": ids.sha256(node_pub),
        "not_before_unix_ms": now_ms - 10_000,
        "expiry_unix_ms": now_ms + 60_000,
    }
    tok = wire_env.sign("join-token", body, bytes(ctrl_sk))
    decoded = TA._verify_join_token(
        tok,
        control_pubkey=bytes(ctrl_sk.verify_key),
        expected_pubkey=node_pub,
        expected_run_id="run-live-2spark",
        now_ms=now_ms,
    )
    assert decoded["run_id"] == "run-live-2spark"


def test_change9_owner_restore_still_enforces_roster_and_modulus_equality():
    from mesh.model.federated_relora import FederatedReLoRACoordinator

    coord = object.__new__(FederatedReLoRACoordinator)
    coord.world_size = 2
    coord._fence_owner_masters = lambda: None
    # Live 2-learner geometry: both learners are owners (masters_up non-empty)
    coord.runtimes = [SimpleNamespace(state=SimpleNamespace(masters_up={"0": object()}))]
    with pytest.raises(RuntimeError, match="owner_modulus|roster"):
        coord.load_state_dict({"schema_version": 10, "owner_roster": 4, "owner_modulus": 4, "owned_masters": []})


def test_change10_rank_grant_dispatch_preserves_base_two_key_reply():
    from mesh.runtime.join_provider import _RankGrantCalls
    from mesh.wire.status import RefusalReason

    fake_transport = SimpleNamespace(
        _deadline_request=None,
        _request=lambda op, ticket: {"status": int(D.OK), "body": {"grant": 1}},
    )
    calls = _RankGrantCalls(fake_transport)
    rep = calls.dispatch({"method": "Issue", "raw": b""}, recovering=False)
    assert rep.status == D.OK
    assert rep.body == {"grant": 1}
    assert int(rep.refusal_reason) == 0


def test_change6_batch_rows_does_not_send_training_ready_on_transient_for_base_run():
    from mesh.node_supervisor.rank_bridge import RankClient
    from mesh.runtime import fleet_native_batch as FNB

    sent = []
    client = object.__new__(RankClient)
    client.endpoint = SimpleNamespace(cancel=threading.Event())
    calls = {"n": 0}

    def fake_request(op, body):
        sent.append((op, body))
        if op == "NativeClass":
            calls["n"] += 1
            if calls["n"] == 1:
                raise DynError(D.REFUSED_AUTH, "waiting")
            return {"capability_limits": "cap-cid", "microbatch_tokens": 16384}
        if op == "OpeningObserve":
            raise DynError(D.RETRY_UNAVAILABLE, "transient")
        raise AssertionError(f"unexpected op {op}")

    client.request = fake_request
    client.context = {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32}
    base_run = {
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "capability_limits": "cap-cid",
        "execution_profile": "production",
        "rank_count": 1,
        "model": {"shape_id": "fine3_f7168_k10", "sequence_length": 4096},
        "timing": {"T_ready": 5_000, "T_open_max": 5_000},
    }
    fake_binding = SimpleNamespace(
        capacity_class="spark-gb10-128",
        backend="cuda",
        execution_profile="production",
    )
    with mock.patch("mesh.runtime.fleet_native_window.validate_class", lambda c, **kw: fake_binding):
        client.endpoint.cancel.wait = lambda _s: False
        out = FNB.rows(client, base_run, backend="cuda")
    assert out == 4
    assert not any(op == "NativeReport" for op, _ in sent), f"base run sent NativeReport on transient: {sent}"


def test_trunk_syncer_71771712d_gated_on_ownerless_open_admission():
    """H4/71771712d: _refresh_w_full round seeding and auto-admit active_for_mass=True
    must be gated on sealed ownerless_open_admission (default False == base 589306942)."""
    import torch
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.merge import CLS_RDA, FragmentClassView, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
    from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket

    class _StubTransport:
        def lease(self, fragment_ids, *, genesis=None, token=None):
            return {"holder": "h0", "term": 1, "token": "t", "ttl_s": 300.0}

        def renew_lease(self, credentials=None, fragment_ids=None):
            return {"holder": "h0", "term": 1, "token": "t", "ttl_s": 300.0}

        def release_lease(self, credentials=None, fragment_ids=None):
            return True

        def pull_envelopes(self, fragment_ids, since_seq):
            return []

        def publish(self, record, blob):
            return {"accepted": True}

        def put_checkpoint(self, ckpt, payloads):
            return {"accepted": True, "replicas": 2}

        def retain_until(self, fragment_id, version):
            return {"accepted": True}

    view = FragmentClassView(
        fragment_id=0, cls=CLS_RDA, numel=32, keys=("w0",),
        offsets=(0,), numels=(32,), shapes=((32,),), block_size=32, value_bits=4,
    )
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)

    def _make_syncer(ownerless_oa: bool):
        lc = SyncerLoopConfig(
            H=4, min_cohort=1, quorum_owners=0, auto_learners=True,
            auto_learner_max_tokens=16384, ownerless_open_admission=ownerless_oa,
        )
        s = TrunkSyncer(
            transport=_StubTransport(),
            states={0: FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,))},
            roster={}, throughput={}, bounds=Bounds("unbounded"), run_epoch=0,
            loop_cfg=lc, cfg=cfg, views={0: {CLS_RDA: view}},
        )
        s.start()
        return s

    # Default / non-open-admission: identical to base 589306942
    base_syncer = _make_syncer(ownerless_oa=False)
    assert base_syncer._round_w_full[0] == 0.0
    lane = LanePacket(cls=CLS_RDA, fresh_cid="0" * 64, fresh_bytes=16, debt_cid="", debt_bytes=0, g_norm=1.0, e_norm=0.0)
    env = Envelope(
        fragment_id=0, version=0, base_digest=base_syncer._states[0].digest,
        node_id=101, incarnation=1, run_epoch=0, term=1, offer_id="o1",
        c_tokens=16384, c_steps=4, lanes=(lane,),
    )
    assert base_syncer._auto_admit_learner(env, base_syncer._states[0]) is None
    assert base_syncer.throughput[101].active_for_mass is False
    # Even if a member is active_for_mass, _refresh_w_full must not overwrite _round_w_full[0] when gated off
    base_syncer.roster[102] = Member(incarnation=1, weight=1.0, owner=True)
    base_syncer.throughput[102] = ThroughputClass(16384, nominal_tokens_per_step=16384, active_for_mass=True)
    base_syncer._round_w_full[0] = 0.0
    base_syncer._refresh_w_full(0)
    assert base_syncer._round_w_full[0] == 0.0

    # Sealed ownerless open admission: enables both behaviors
    oa_syncer = _make_syncer(ownerless_oa=True)
    assert oa_syncer._round_w_full[0] == 0.0
    assert oa_syncer._auto_admit_learner(env, oa_syncer._states[0]) is None
    assert oa_syncer.throughput[101].active_for_mass is True
    assert oa_syncer._round_w_full[0] > 0.0

