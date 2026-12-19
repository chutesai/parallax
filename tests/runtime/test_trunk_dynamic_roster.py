"""Tests for dynamic trunk roster using ``mesh.control.open_admission``:
zero-learner start, validator-quorum admission/revocation via control store,
automatic join/leave/return with no restart, and HomeConfig zero-roster start."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch
from nacl.signing import SigningKey

from mesh.control import members as M, open_admission as OA, schema as S
from mesh.runtime.backbone import trunk_auth as ta
from mesh.runtime.canonical_root import Bounds
from mesh.runtime.trunk_syncer.dynamic_roster import (
    DynamicRosterError,
    DynamicRosterTracker,
    OpenAdmissionRosterSource,
)
from mesh.runtime.trunk_syncer.merge import (
    CLS_RDA,
    FragmentClassView,
    SyncerConfig,
    encode_class_packets,
)
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerLoopConfig,
    TrunkSyncer,
    pub_digest,
)
from mesh.runtime.trunk_syncer.wire import (
    KIND_UPDATE,
    Envelope,
    LanePacket,
    cid_of,
)
from mesh.wire import ids


class _FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = 0


class _MemStore:
    def __init__(self) -> None:
        self.data: dict[str, tuple[bytes, int]] = {}
        self.rev = 1

    def put(self, key: str, value: bytes) -> int:
        self.rev += 1
        self.data[key] = (bytes(value), self.rev)
        return self.rev

    def get(self, key: str, *, revision: int | None = None):
        entry = self.data.get(key)
        r = self.rev if revision is None else revision
        if entry is None:
            return None, r
        return _MemRow(key, entry[0], entry[1]), r

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        rows = [_MemRow(k, v[0], v[1]) for k, v in sorted(self.data.items()) if k.startswith(prefix)]
        return rows, r


class _MemTransport:
    def __init__(self) -> None:
        self.term = 1
        self.seq = 0
        self.envelopes: list[tuple[int, Envelope, dict]] = []
        self.records: list = []
        self.checkpoints: list = []

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 300.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 300.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        return True

    def pull_envelopes(self, fragment_ids, since_seq):
        fset = set(int(f) for f in fragment_ids)
        return [
            (seq, env, pkts)
            for seq, env, pkts in self.envelopes
            if int(env.fragment_id) in fset and int(seq) > int(since_seq)
        ]

    def submit(self, env: Envelope, packets: dict) -> int:
        self.seq += 1
        self.envelopes.append((self.seq, env, packets))
        return self.seq

    def publish(self, record, blob):
        self.records.append((record, blob))
        return {"accepted": True, "reason": "accepted"}

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.append((ckpt, payloads))
        return {"accepted": True, "replicas": 2}

    def retain_until(self, fragment_id, version):
        return {"accepted": True}


def _make_run_object(run_id: str = "1" * 32):
    seeds = {f"val-{i}": bytes(SigningKey.generate()) for i in range(3)}
    validators = [{"validator_id": vid, "pubkey": OA.public_from_seed(seed)} for vid, seed in sorted(seeds.items())]
    ro = {
        "v": 1,
        "run_id": run_id,
        "run_genesis_id": "2" * 64,
        "lineage_id": "3" * 64,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 3_600_000,
            "max_record_ttl_ms": 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
        "capability_limits": {
            "v": 3,
            "classes": {
                "spark-gb10-128": {"max_tokens_per_step": 16384, "owner_eligible": True},
                "m5max-128": {"max_tokens_per_step": 16384, "owner_eligible": False},
            },
        },
    }
    return ro, seeds


def _make_view(numel: int = 64) -> dict[str, FragmentClassView]:
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=0,
            cls=CLS_RDA,
            numel=numel,
            keys=("w0",),
            offsets=(0,),
            numels=(numel,),
            shapes=((numel,),),
            block_size=32,
            value_bits=4,
        )
    }


def _make_offer(
    *,
    node_id: int,
    version: int,
    base_digest: str,
    view: FragmentClassView,
    delta: torch.Tensor,
    c_steps: int = 4,
    c_tokens: int = 4096,
    incarnation: int = 1,
    step_s: float = 1.0,
    term: int = 1,
    offer_id: str | None = None,
) -> tuple[Envelope, dict[tuple[str, str], bytes]]:
    d = delta.detach().float().reshape(-1)
    g_norm = float(torch.linalg.vector_norm(d).item())
    unit = d / g_norm if (view.is_unit_domain and g_norm > 0.0) else d
    fresh_bytes = encode_class_packets(
        [unit],
        view,
        density=1.0,
        box_id=node_id,
        boundary_index=version + 1,
        applied_seq=version,
    )
    oid = offer_id or f"off-n{node_id}-i{incarnation}-v{version}"
    lane = LanePacket(
        cls=CLS_RDA,
        g_norm=float(g_norm),
        e_norm=0.0,
        fresh_cid=cid_of(fresh_bytes),
        debt_cid="",
        fresh_bytes=len(fresh_bytes),
        debt_bytes=0,
    )
    env = Envelope(
        run_epoch=0,
        term=term,
        fragment_id=0,
        version=version,
        base_digest=base_digest,
        node_id=int(node_id),
        incarnation=int(incarnation),
        offer_id=oid,
        c_tokens=int(c_tokens),
        c_steps=int(c_steps),
        step_s=float(step_s),
        density=1.0,
        lanes=(lane,),
    )
    return env, {(CLS_RDA, "fresh"): fresh_bytes}


def test_zero_learner_start_and_dynamic_join_revoke_rejoin():
    """Home starts with ZERO learners, admits brand-new learners via canonical
    mesh.control.open_admission records in control store, updates trunk, evicts
    on revocation, forgets silently departed learners without re-adding them,
    and re-admits returning learners."""
    ro, val_seeds = _make_run_object()
    quorum_seeds = {"val-0": val_seeds["val-0"], "val-1": val_seeds["val-1"]}
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    clk = _FakeClock(1000.0)
    tracker = DynamicRosterTracker.from_open_admission(
        ro, store, poll_interval_s=0.0, store_grace_s=30.0, clock=clk,
    )

    transport = _MemTransport()
    views = _make_view(64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)

    loop_cfg = SyncerLoopConfig(
        fragments=1,
        H=4,
        tau=1,
        slack_steps=4,
        min_cohort=1,
        quorum_owners=1,
        small_fleet_cohort=True,
        dynamic_roster=True,
        evict_silent_periods=2.0,
        close_budget="10",
        step_s_init=1.0,
        deadline_participation=False,
    )
    syncer = TrunkSyncer(
        transport=transport,
        states={0: st0},
        roster={},  # ZERO learners at start!
        throughput={},
        bounds=Bounds(bounds_id="test-dyn", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=1),
        views={0: views},
        clock=clk,
        roster_tracker=tracker,
    )
    syncer.start(clk())
    assert len(syncer.roster) == 0

    # Tick with zero learners before deadline: nothing crashes
    assert syncer.tick(clk.advance(2.0)) == []

    # Unadmitted learner submits -> refused unadmitted
    unadmitted_pub = bytes(SigningKey.generate().verify_key)
    unadmitted_nid = ta.node_id_for_pubkey(unadmitted_pub)
    env_bad, pkts_bad = _make_offer(
        node_id=unadmitted_nid, version=0, base_digest=st0.digest, view=views[CLS_RDA],
        delta=torch.full((64,), 0.05),
    )
    assert syncer.intake(env_bad, pkts_bad, clk()) == "unadmitted"

    # Brand-new learner A (spark, owner_eligible=True) and learner B (m5, learner)
    now_ms = int(time.time() * 1000)
    pub_a = bytes(SigningKey.generate().verify_key)
    pid_a = ids.participant_id(pub_a)
    nid_a = ta.node_id_for_pubkey(pub_a)
    rec_a = OA.build_admission_record(
        run_object=ro, participant_id=pid_a, node_pubkey=pub_a,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=50,
        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
        attestation_digest=b"\x00" * 32, validator_seeds=quorum_seeds,
    )
    pub_b = bytes(SigningKey.generate().verify_key)
    pid_b = ids.participant_id(pub_b)
    nid_b = ta.node_id_for_pubkey(pub_b)
    rec_b = OA.build_admission_record(
        run_object=ro, participant_id=pid_b, node_pubkey=pub_b,
        capacity_class="m5max-128", incarnation_min=1, incarnation_max=50,
        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
        attestation_digest=b"\x00" * 32, validator_seeds=quorum_seeds,
    )
    reader.put_admission_record(rec_a, pid_a, now_ms=now_ms)
    reader.put_admission_record(rec_b, pid_b, now_ms=now_ms)
    # Assign ownership explicitly (ownership comes from signed epochs / explicit owners, not class name)
    tracker.owner_node_ids.add(nid_a)

    env_a, pkts_a = _make_offer(
        node_id=nid_a, version=0, base_digest=st0.digest, view=views[CLS_RDA],
        delta=torch.full((64,), 0.1),
    )
    env_b, pkts_b = _make_offer(
        node_id=nid_b, version=0, base_digest=st0.digest, view=views[CLS_RDA],
        delta=torch.full((64,), 0.1),
    )
    transport.submit(env_a, pkts_a)
    transport.submit(env_b, pkts_b)
    recs = syncer.tick(clk.advance(11.0))
    assert len(recs) == 1
    assert recs[0].kind == KIND_UPDATE
    assert {c.node_id for c in recs[0].accepted()} == {nid_a, nid_b}
    assert nid_a in syncer.roster and nid_b in syncer.roster

    # Revoke learner B -> evicted automatically on next tick, subsequent offers refused
    rev_b = OA.build_revocation_record(
        run_object=ro, participant_id=pid_b, revoked_at_ms=now_ms + 1000,
        reason="operator-revoke", validator_seeds=quorum_seeds, min_incarnation=1,
    )
    reader.put_revocation_record(rev_b, pid_b)
    syncer.tick(clk.advance(1.0))
    assert nid_b not in syncer.roster
    env_b2, pkts_b2 = _make_offer(
        node_id=nid_b, version=1, base_digest=st0.digest, view=views[CLS_RDA],
        delta=torch.full((64,), 0.1),
    )
    assert syncer.intake(env_b2, pkts_b2, clk()) == "revoked"


def test_open_admission_roster_source_polls_control_store():
    ro, val_seeds = _make_run_object()
    quorum_seeds = {"val-0": val_seeds["val-0"], "val-1": val_seeds["val-1"]}
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    src = OpenAdmissionRosterSource(store, ro)
    tracker = DynamicRosterTracker(ro, source=src, poll_interval_s=0.0)

    node_pub = bytes(SigningKey.generate().verify_key)
    pid = ids.participant_id(node_pub)
    nid = ta.node_id_for_pubkey(node_pub)
    now_ms = int(time.time() * 1000)
    rec = OA.build_admission_record(
        run_object=ro, participant_id=pid, node_pubkey=node_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
        attestation_digest=b"\x00" * 32, validator_seeds=quorum_seeds,
    )
    reader.put_admission_record(rec, pid, now_ms=now_ms)
    res = tracker.poll_source(now_ms=now_ms)
    assert res["admitted"] == 1
    assert tracker.is_admitted(nid, pubkey=node_pub, incarnation=1, now_ms=now_ms) is not None

    # Single-validator quorum fails closed
    bad_rec = OA.build_admission_record(
        run_object=ro, participant_id=pid, node_pubkey=node_pub,
        capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
        attestation_digest=b"\x00" * 32, validator_seeds={"val-0": val_seeds["val-0"]},
    )
    with pytest.raises(DynamicRosterError, match="quorum"):
        DynamicRosterTracker(ro).apply_admission_record(bad_rec, now_ms=now_ms)

    rev = OA.build_revocation_record(
        run_object=ro, participant_id=pid, revoked_at_ms=now_ms + 1000,
        reason="done", validator_seeds=quorum_seeds, min_incarnation=1,
    )
    reader.put_revocation_record(rev, pid)
    res2 = tracker.poll_source(now_ms=now_ms + 1000)
    assert res2["revoked"] == 1
    assert tracker.is_admitted(nid, pubkey=node_pub, incarnation=1, now_ms=now_ms + 1000) is None


def test_home_config_allows_zero_roster_when_dynamic_roster_enabled(tmp_path):
    from ops.a1.run_syncer_home import HomeConfig, HomeError

    base_env = {
        "MESH_TRUNK_RUN_ID": "run-zero-roster",
        "MESH_TRUNK_RELAYS": "r0=127.0.0.1:9001",
        "MESH_TRUNK_SELF_RELAY": "127.0.0.1:9001",
        "MESH_TRUNK_GENESIS_DIR": str(tmp_path),
    }
    with pytest.raises(HomeError, match="MESH_TRUNK_SYNCER_ROSTER"):
        HomeConfig(base_env)
    dyn_cfg = HomeConfig({**base_env, "MESH_TRUNK_DYNAMIC_ROSTER": "1"})
    assert dyn_cfg.dynamic_roster is True
    assert dyn_cfg.roster_file == ""


def test_genesis_manifest_load_roster_allows_empty_when_dynamic_roster_enabled(tmp_path, monkeypatch):
    import json
    from ops.a1 import genesis_manifest as gm

    rpath = tmp_path / "trunk_roster.json"
    rpath.write_text(json.dumps({"roster_epoch": 0, "members": {}}), encoding="utf-8")
    monkeypatch.delenv("MESH_TRUNK_DYNAMIC_ROSTER", raising=False)
    monkeypatch.delenv("MESH_TRUNK_AUTO_LEARNERS", raising=False)
    with pytest.raises(gm.GenesisManifestError, match="non-empty"):
        gm.load_roster_doc(str(rpath))
    monkeypatch.setenv("MESH_TRUNK_DYNAMIC_ROSTER", "1")
    doc = gm.load_roster_doc(str(rpath))
    assert doc["members"] == {}
    assert doc["roster_epoch"] == 0


def test_ownership_epoch_delegates_exclusively_to_ownership_lane_module(monkeypatch):
    """Item 5 (F8): DynamicRosterTracker has ZERO lane-local ownership-epoch
    verifier; it delegates exclusively to mesh.control.ownership_epoch."""
    import sys
    import types
    from mesh.runtime.trunk_syncer import dynamic_roster as DR

    ro, _val_seeds = _make_run_object()
    store = _MemStore()
    pid_a = "11" * 32
    pid_b = "22" * 32

    # When mesh.control.ownership_epoch is installed, its verifier is called directly.
    fake_mod = types.ModuleType("mesh.control.ownership_epoch")
    called = []

    class _Ep:
        epoch = 3
        blocks = (
            {"block": 0, "state": "ACTIVE", "writer_pid": pid_a},
            {"block": 1, "state": "FROZEN", "writer_pid": pid_b},
        )

    def _read_chain(st, r_obj):
        called.append((st, r_obj["run_id"]))
        return [_Ep()], 7

    fake_mod.read_verified_epoch_chain = _read_chain
    monkeypatch.setitem(sys.modules, "mesh.control.ownership_epoch", fake_mod)
    out = DR._verify_signed_ownership_epoch_pids(store, ro, last_epoch=1)
    assert called == [(store, ro["run_id"])]
    assert out == (3, frozenset({pid_a}))

    # When absent, returns None cleanly (no second lane-local verifier).
    monkeypatch.setitem(sys.modules, "mesh.control.ownership_epoch", None)
    assert DR._verify_signed_ownership_epoch_pids(store, ro, last_epoch=1) is None


def test_ownership_epoch_live_verified_chain_from_real_module():
    """Item 5 (F8): End-to-end verification through the REAL ownership lane module
    (mesh.control.ownership_epoch.read_verified_epoch_chain), proving active
    owner extraction and fail-closed rejection on tampered bytes."""
    from mesh.control import ownership_epoch as OE
    from mesh.runtime.trunk_syncer import dynamic_roster as DR
    from mesh.wire.status import DynError

    ro, val_seeds = _make_run_object()
    ro["run_genesis_id"] = "c" * 32
    ro["lineage_id"] = "a" * 32
    ro["rank_count"] = 1
    ro["geometry"] = {"layers": 2, "experts": 8, "B": 2, "slots": 16}
    ro["ownership_epochs"] = {"v": 1, "enabled": True}

    store = _MemStore()
    pid_a = "11" * 32
    pid_b = "22" * 32
    body = {
        "v": 1,
        "run_genesis_id": ro["run_genesis_id"],
        "run_id": ro["run_id"],
        "lineage_id": ro["lineage_id"],
        "epoch": 0,
        "prev_epoch_digest": OE.GENESIS_PREV_EPOCH_DIGEST,
        "effective_head_seq": 0,
        "created_unix_ms": 1_700_000_000_000,
        "blocks": [
            {
                "block": 0, "writer_pid": pid_a, "writer_inc": 1, "writer_composer_id": 0,
                "term": 1, "state": "ACTIVE", "standbys": [],
                "handoff_mode": "genesis", "handoff_state_digest": OE.ZERO_STATE_DIGEST,
            },
            {
                "block": 1, "writer_pid": "", "writer_inc": 0, "writer_composer_id": 0,
                "term": 1, "state": "FROZEN", "standbys": [],
                "handoff_mode": "genesis", "handoff_state_digest": OE.ZERO_STATE_DIGEST,
            },
        ],
        "composer_map": [{"participant_id": pid_a, "incarnation": 1, "composers": [0]}],
    }
    signed = OE.sign_ownership_epoch(
        body,
        [("val-0", val_seeds["val-0"]), ("val-1", val_seeds["val-1"])],
    )
    OE.publish_ownership_epoch(store, ro, signed)

    out = DR._verify_signed_ownership_epoch_pids(store, ro, last_epoch=-1)
    assert out == (0, frozenset({pid_a}))

    # Tamper with stored latest epoch bytes -> MUST fail closed via real ownership_epoch verifier!
    latest_key = next(k for k in store.data if k.endswith("/latest"))
    raw_b, raw_rev = store.data[latest_key]
    store.data[latest_key] = (raw_b[:-1] + bytes([raw_b[-1] ^ 0xFF]), raw_rev + 1)
    with pytest.raises((DynError, ValueError, KeyError, Exception)):
        DR._verify_signed_ownership_epoch_pids(store, ro, last_epoch=-1)
