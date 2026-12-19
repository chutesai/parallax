"""Failing-first tests for Items 1 & 2: single open_admission record format,
control-store wiring, mid-round revocation drop, dark-store fail-closed with
grace period and alarms, auto_learners+dynamic_roster rejection, and quorum_owners >= 1."""
from __future__ import annotations

import time
import pytest
import torch

from mesh.control import open_admission as OA, schema as S
from mesh.runtime.backbone.trunk_auth import (
    LearnerTrunkAuth,
    RelayTrunkAuthVerifier,
    TrunkAuthError,
    node_id_for_pubkey,
)
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import dynamic_roster as DR
from mesh.runtime.trunk_syncer.admission import ThroughputClass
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
)
from mesh.runtime.trunk_syncer.wire import (
    Envelope,
    LanePacket,
    cid_of,
)
from mesh.wire import ids


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 1, lease: int = 0):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = lease


class InMemoryControlStore:
    def __init__(self):
        self.data: dict[str, tuple[bytes, int, int]] = {}
        self.rev = 1

    def put(self, key: str, value: bytes, *, lease: int = 0):
        self.rev += 1
        self.data[key] = (bytes(value), self.rev, int(lease))
        return self.rev

    def get(self, key: str, *, revision: int | None = None):
        entry = self.data.get(key)
        r = self.rev if revision is None else revision
        if entry is None:
            return None, r
        return _MemRow(key, entry[0], entry[1], lease=entry[2]), r

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        rows = [
            _MemRow(k, v[0], v[1], lease=v[2])
            for k, v in sorted(self.data.items())
            if k.startswith(prefix)
        ]
        return rows, r

    def get_many(self, keys, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        out = {}
        for k in keys:
            entry = self.data.get(k)
            if entry is not None:
                out[k] = _MemRow(k, entry[0], entry[1], lease=entry[2])
        return out, r

    def txn(self, compares, success, failure=()):
        def _ok(cmp) -> bool:
            kind = cmp[0]
            key = cmp[1]
            entry = self.data.get(key)
            if kind == "absent":
                return entry is None
            if kind == "present":
                return entry is not None
            if kind == "mod":
                actual = 0 if entry is None else entry[1]
                return actual == int(cmp[2])
            if kind == "value":
                return entry is not None and entry[0] == bytes(cmp[2])
            return True

        succeeded = all(_ok(c) for c in compares)
        branch = success if succeeded else failure
        for op in branch:
            op_kind = op[0]
            if op_kind == "put":
                lease = int(op[3]) if len(op) > 3 else 0
                self.put(op[1], op[2], lease=lease)
            elif op_kind == "delete":
                self.data.pop(op[1], None)
        return succeeded, self.rev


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

    def submit_envelope(self, env: Envelope, packets: dict) -> int:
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
    fragment_id: int,
    version: int,
    base_digest: str,
    node_id: int,
    incarnation: int,
    views: dict[str, FragmentClassView],
    seed: int,
    tokens: int = 16384,
    steps: int = 4,
    scale: float = 0.05,
    term: int = 1,
):
    view = views[CLS_RDA]
    gen = torch.Generator().manual_seed(seed)
    vec = torch.randn(view.numel, generator=gen, dtype=torch.float32) * scale
    g_norm = float(torch.linalg.vector_norm(vec).item())
    unit = vec / g_norm if (view.is_unit_domain and g_norm > 0.0) else vec
    fresh_b = encode_class_packets(
        [unit],
        view,
        density=1.0,
        box_id=node_id,
        boundary_index=version + 1,
        applied_seq=version,
    )
    lane = LanePacket(
        cls=CLS_RDA,
        g_norm=g_norm,
        e_norm=0.0,
        fresh_cid=cid_of(fresh_b),
        fresh_bytes=len(fresh_b),
        debt_cid="",
        debt_bytes=0,
    )
    env = Envelope(
        fragment_id=fragment_id,
        version=version,
        base_digest=base_digest,
        node_id=node_id,
        incarnation=incarnation,
        offer_id=f"off-{node_id}-{incarnation}-{version}-{seed}",
        run_epoch=0,
        term=term,
        c_tokens=tokens,
        c_steps=steps,
        step_s=0.5,
        density=1.0,
        lanes=(lane,),
        nominal_tokens_per_step=tokens,
        nominal_sequence=1,
    )
    return env, {(CLS_RDA, "fresh"): fresh_b}


def _make_run_object(run_id: str = "a" * 32):
    val_seeds = {}
    validators = []
    for i in range(3):
        vid = f"v{i}"
        seed = bytes([10 + i]) * 32
        val_seeds[vid] = seed
        validators.append({"validator_id": vid, "pubkey": OA.public_from_seed(seed)})
    ro = {
        "v": 1,
        "run_id": run_id,
        "run_genesis_id": "g" * 64,
        "lineage_id": "l" * 64,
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
                "m5max-128": {"max_tokens_per_step": 8192, "owner_eligible": False},
            },
        },
    }
    return ro, val_seeds


def _make_learner_key(seed_byte: int):
    seed = bytes([seed_byte]) * 32
    pub = OA.public_from_seed(seed)
    pid = ids.participant_id(pub)
    nid = node_id_for_pubkey(pub)
    return seed, pub, pid, nid


def _admit_to_store(store, ro, val_seeds, pub, *, cls="spark-gb10-128", inc_min=1, inc_max=10, ttl_ms=600_000, now_ms=None):
    pid = ids.participant_id(pub)
    t0 = int(time.time() * 1000) if now_ms is None else int(now_ms)
    raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class=cls,
        incarnation_min=inc_min,
        incarnation_max=inc_max,
        admitted_at_ms=t0,
        expires_at_ms=t0 + ttl_ms,
        attestation_digest=b"\x00" * 32,
        validator_seeds={"v0": val_seeds["v0"], "v1": val_seeds["v1"]},
    )
    reader = OA.OpenAdmissionStoreReader(store, ro)
    reader.put_admission_record(raw, pid, now_ms=t0)
    return raw, pid


def _revoke_in_store(store, ro, val_seeds, pid, *, min_incarnation=1, reason="compromised", now_ms=None):
    t0 = int(time.time() * 1000) if now_ms is None else int(now_ms)
    raw = OA.build_revocation_record(
        run_object=ro,
        participant_id=pid,
        revoked_at_ms=t0,
        reason=reason,
        validator_seeds={"v0": val_seeds["v0"], "v1": val_seeds["v1"]},
        min_incarnation=min_incarnation,
    )
    reader = OA.OpenAdmissionStoreReader(store, ro)
    reader.put_revocation_record(raw, pid)
    return raw


def _put_signed_ownership_epoch(store, ro, val_seeds, owner_pids, *, epoch=0):
    """Write a validator-quorum-signed ``ownership-epoch`` record using the real
    ``mesh.control.ownership_epoch`` module (Item 5)."""
    from mesh.control import ownership_epoch as OE

    ro.setdefault("rank_count", 1)
    ro.setdefault("geometry", {"layers": 2, "experts": 8, "B": max(1, len(owner_pids)), "slots": 16})
    ro.setdefault("ownership_epochs", {"v": 1, "enabled": True})
    prev_dig = OE.GENESIS_PREV_EPOCH_DIGEST
    if int(epoch) > 0:
        chain, _ = OE.read_verified_epoch_chain(store, ro)
        if chain:
            prev_dig = chain[-1].digest
    blocks = [
        {
            "block": i,
            "state": "ACTIVE",
            "writer_pid": str(pid),
            "writer_inc": 1,
            "writer_composer_id": i,
            "term": 1,
            "handoff_mode": "genesis",
            "handoff_state_digest": OE.ZERO_STATE_DIGEST,
            "standbys": [],
        }
        for i, pid in enumerate(owner_pids)
    ]
    body = {
        "v": 1,
        "run_id": str(ro["run_id"]),
        "run_genesis_id": str(ro["run_genesis_id"]),
        "lineage_id": str(ro["lineage_id"]),
        "epoch": int(epoch),
        "prev_epoch_digest": prev_dig,
        "effective_head_seq": 0,
        "created_unix_ms": int(time.time() * 1000),
        "blocks": blocks,
        "composer_map": sorted(
            [
                {"participant_id": str(pid), "incarnation": 1, "composers": [i]}
                for i, pid in enumerate(owner_pids)
            ],
            key=lambda r: (r["participant_id"], int(r["incarnation"])),
        ),
    }
    signed = OE.sign_ownership_epoch(
        body,
        [("v0", val_seeds["v0"]), ("v1", val_seeds["v1"])],
    )
    OE.publish_ownership_epoch(store, ro, signed)
    return signed


def test_dynamic_roster_deletes_custom_record_format_and_imports_open_admission():
    assert not hasattr(DR, "DOMAIN_ADMISSION_RECORD_V1"), "custom record domain must be deleted"
    assert not hasattr(DR, "DOMAIN_ADMISSION_SCALE_V1"), "custom scale domain must be deleted"
    assert not hasattr(DR, "DirectoryAdmissionSource"), "local directory source must be deleted"
    assert not hasattr(DR, "HttpAdmissionSource"), "HTTP URL source must be deleted"
    assert hasattr(DR, "OpenAdmissionRosterSource")


def test_quorum_owners_zero_is_forbidden(monkeypatch):
    with pytest.raises(ValueError, match="quorum_owners"):
        SyncerLoopConfig(quorum_owners=0)
    with pytest.raises(ValueError, match="quorum_owners"):
        SyncerLoopConfig(quorum_owners=0, dynamic_roster=True)
    monkeypatch.setenv("MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS", "0")
    with pytest.raises(ValueError, match="quorum_owners"):
        SyncerLoopConfig(quorum_owners=0, auto_learners=True)


def test_auto_learners_plus_dynamic_roster_rejected_fail_closed():
    with pytest.raises(ValueError, match="auto_learners"):
        SyncerLoopConfig(auto_learners=True, dynamic_roster=True)


def test_open_admission_record_accepted_and_mid_round_revocation_dropped_before_merge(monkeypatch):
    """A record built with mesh.control.open_admission is accepted by DynamicRosterTracker;
    revoking a learner mid-round drops its already-admitted offer BEFORE merge (both buffered
    and fold_at_intake)."""
    import importlib.util
    ro, val_seeds = _make_run_object()
    for fold_at_intake in (False, True):
        store = InMemoryControlStore()
        now_t = [1000.0]

        def clock():
            return now_t[0]

        k1 = _make_learner_key(21)
        k2 = _make_learner_key(22)
        k_rev = _make_learner_key(23)
        _admit_to_store(store, ro, val_seeds, k1[1], cls="spark-gb10-128")
        _admit_to_store(store, ro, val_seeds, k2[1], cls="spark-gb10-128")
        _admit_to_store(store, ro, val_seeds, k_rev[1], cls="m5max-128")
        if importlib.util.find_spec("mesh.control.ownership_epoch") is None:
            # design ruling: lane-local ownership-epoch verifier removed; inject active owner pids until the own lane merges.
            monkeypatch.setattr(
                DR,
                "_verify_signed_ownership_epoch_pids",
                lambda _st, _ro, last_epoch=-1, _pids=frozenset((k1[2], k2[2])): (0, _pids),
            )
        else:
            _put_signed_ownership_epoch(store, ro, val_seeds, [k1[2], k2[2]], epoch=0)

        views = _make_view(64)
        pub0 = torch.zeros(64, dtype=torch.bfloat16)
        cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)
        loop_cfg = SyncerLoopConfig(
            H=4, min_cohort=2, quorum_owners=1,
            dynamic_roster=True, live_roster_rounds=True,
            fold_at_intake=fold_at_intake,
            step_s_init=1.0, close_budget="10.0", grace_gamma=0.25,
        )

        # Reference run: ONLY k1 and k2 submit
        ref_transport = _MemTransport()
        ref_tracker = DR.DynamicRosterTracker.from_open_admission(
            ro, store, poll_interval_s=0.0, store_grace_s=10.0, clock=clock,
        )
        ref_syncer = TrunkSyncer(
            transport=ref_transport,
            states={0: FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,))},
            roster={}, throughput={}, bounds=Bounds("unbounded"), run_epoch=0,
            loop_cfg=loop_cfg, cfg=cfg, views={0: views},
            clock=clock, roster_tracker=ref_tracker,
        )
        ref_syncer.start()
        ref_syncer.tick()

        # Test run: k1, k2 AND k_rev submit; then k_rev is revoked mid-round BEFORE close!
        test_transport = _MemTransport()
        test_tracker = DR.DynamicRosterTracker.from_open_admission(
            ro, store, poll_interval_s=0.0, store_grace_s=10.0, clock=clock,
        )
        test_syncer = TrunkSyncer(
            transport=test_transport,
            states={0: FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,))},
            roster={}, throughput={}, bounds=Bounds("unbounded"), run_epoch=0,
            loop_cfg=loop_cfg, cfg=cfg, views={0: views},
            clock=clock, roster_tracker=test_tracker,
        )
        test_syncer.start()
        test_syncer.tick()
        assert k1[3] in test_syncer.roster
        assert k2[3] in test_syncer.roster
        assert k_rev[3] in test_syncer.roster

        base_dig = test_syncer._states[0].digest
        o1 = _make_offer(fragment_id=0, version=0, base_digest=base_dig, node_id=k1[3], incarnation=1, views=views, seed=101, tokens=16384, steps=4)
        o2 = _make_offer(fragment_id=0, version=0, base_digest=base_dig, node_id=k2[3], incarnation=1, views=views, seed=102, tokens=16384, steps=4)
        o_rev = _make_offer(fragment_id=0, version=0, base_digest=base_dig, node_id=k_rev[3], incarnation=1, views=views, seed=999, tokens=8192, steps=4, scale=0.5)

        ref_transport.submit_envelope(o1[0], o1[1])
        ref_transport.submit_envelope(o2[0], o2[1])
        test_transport.submit_envelope(o1[0], o1[1])
        test_transport.submit_envelope(o2[0], o2[1])
        test_transport.submit_envelope(o_rev[0], o_rev[1])

        now_t[0] += 1.0
        ref_syncer.tick()
        test_syncer.tick()
        assert o_rev[0].offer_id in test_syncer._rounds[0].admitted

        # Revoke k_rev mid-round BEFORE close!
        _revoke_in_store(store, ro, val_seeds, k_rev[2], min_incarnation=1, reason="mid-round-test")

        now_t[0] += 15.0
        ref_syncer.tick()
        test_syncer.tick()

        ref_recs = ref_syncer.records(0)
        test_recs = test_syncer.records(0)
        assert len(ref_recs) == 1 and ref_recs[0].kind == "UPDATE"
        assert len(test_recs) == 1 and test_recs[0].kind == "UPDATE"
        admitted_nodes = {int(c.node_id) for c in test_recs[0].contributors if c.disposition == "accepted"}
        assert k_rev[3] not in admitted_nodes, "revoked learner's offer must be dropped before merge"
        assert admitted_nodes == {k1[3], k2[3]}
        assert test_recs[0].digest == ref_recs[0].digest, (
            f"fold_at_intake={fold_at_intake}: revoked offer leaked into merged weights"
        )


def test_dark_control_store_stops_new_admissions_alarms_and_fails_closed_after_grace():
    """When control store is unreachable: stops admitting new members immediately,
    raises alarm, and after grace_s refuses offers from existing members."""
    ro, val_seeds = _make_run_object()
    store = InMemoryControlStore()
    now_t = [1000.0]

    def clock():
        return now_t[0]

    k1 = _make_learner_key(31)
    _admit_to_store(store, ro, val_seeds, k1[1], cls="spark-gb10-128")

    class FlakyStore:
        def __init__(self, inner):
            self.inner = inner
            self.down = False

        def get(self, key, **kw):
            if self.down:
                raise ConnectionError("etcd unreachable")
            return self.inner.get(key, **kw)

        def get_prefix(self, prefix, **kw):
            if self.down:
                raise ConnectionError("etcd unreachable")
            return self.inner.get_prefix(prefix, **kw)

    flaky = FlakyStore(store)
    tracker = DR.DynamicRosterTracker.from_open_admission(
        ro, flaky, poll_interval_s=0.0, store_grace_s=10.0, clock=clock,
    )
    views = _make_view(32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)
    loop_cfg = SyncerLoopConfig(
        H=4, min_cohort=1, quorum_owners=1, dynamic_roster=True,
        step_s_init=1.0, close_budget="100.0",
    )
    transport = _MemTransport()
    syncer = TrunkSyncer(
        transport=transport,
        states={0: FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,))},
        roster={}, throughput={}, bounds=Bounds("unbounded"), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views},
        clock=clock, roster_tracker=tracker,
    )
    syncer.start()
    syncer.tick()
    assert k1[3] in syncer.roster
    assert not tracker.store_degraded
    assert not tracker.store_failed_closed

    flaky.down = True
    now_t[0] += 2.0
    syncer.tick()
    assert tracker.store_degraded is True
    assert tracker.store_failed_closed is False
    assert any("admission_store_unreachable" in str(a) for a in syncer.alarms)

    k2 = _make_learner_key(32)
    raw2, _ = _admit_to_store(store, ro, val_seeds, k2[1], cls="spark-gb10-128")
    with pytest.raises(DR.DynamicRosterError, match="degraded|unreachable"):
        tracker.apply_admission_record(raw2)

    now_t[0] += 12.0
    o1 = _make_offer(fragment_id=0, version=0, base_digest=syncer._states[0].digest, node_id=k1[3], incarnation=1, views=views, seed=201, tokens=16384, steps=4)
    transport.submit_envelope(o1[0], o1[1])
    syncer.tick()
    assert tracker.store_failed_closed is True
    assert any("admission_store_fail_closed" in str(a) for a in syncer.alarms)
    assert o1[0].offer_id not in syncer._rounds[0].admitted
    assert syncer.metrics.get("trunk_refused:admission_unconfirmed", 0) >= 1


def test_incarnation_range_and_per_incarnation_revocation_checked_for_known_member():
    """Even after a learner is in syncer.roster, an offer outside incarnation_min..incarnation_max
    or with a revoked incarnation is refused at intake."""
    ro, val_seeds = _make_run_object()
    store = InMemoryControlStore()
    now_t = [1000.0]
    k1 = _make_learner_key(41)
    _admit_to_store(store, ro, val_seeds, k1[1], cls="spark-gb10-128", inc_min=2, inc_max=4)

    tracker = DR.DynamicRosterTracker.from_open_admission(
        ro, store, poll_interval_s=0.0, store_grace_s=10.0, clock=lambda: now_t[0],
    )
    views = _make_view(32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)
    loop_cfg = SyncerLoopConfig(
        H=4, min_cohort=1, quorum_owners=1, dynamic_roster=True,
        step_s_init=1.0, close_budget="100.0",
    )
    transport = _MemTransport()
    syncer = TrunkSyncer(
        transport=transport,
        states={0: FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,))},
        roster={}, throughput={}, bounds=Bounds("unbounded"), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views},
        clock=lambda: now_t[0], roster_tracker=tracker,
    )
    syncer.start()
    syncer.tick()
    assert k1[3] in syncer.roster

    base_dig = syncer._states[0].digest
    o_oob = _make_offer(fragment_id=0, version=0, base_digest=base_dig, node_id=k1[3], incarnation=5, views=views, seed=301, tokens=16384, steps=4)
    transport.submit_envelope(o_oob[0], o_oob[1])
    syncer.tick()
    assert o_oob[0].offer_id not in syncer._rounds[0].admitted

    _revoke_in_store(store, ro, val_seeds, k1[2], min_incarnation=3, reason="inc3-bad")
    syncer.tick()
    o_inc3 = _make_offer(fragment_id=0, version=0, base_digest=base_dig, node_id=k1[3], incarnation=3, views=views, seed=302, tokens=16384, steps=4)
    transport.submit_envelope(o_inc3[0], o_inc3[1])
    syncer.tick()
    assert o_inc3[0].offer_id not in syncer._rounds[0].admitted


def test_relay_verifier_and_learner_auth_read_open_admission_from_control_store():
    """Both RelayTrunkAuthVerifier (via dyn_runtime.store) and LearnerTrunkAuth
    (via OpenAdmissionStoreReader) verify admission and revocation through
    mesh.control.open_admission."""
    from types import SimpleNamespace
    from mesh.control import members as M

    ro, val_seeds = _make_run_object()
    store = InMemoryControlStore()
    seed, pub, pid, nid = _make_learner_key(55)
    _admit_to_store(store, ro, val_seeds, pub, cls="spark-gb10-128", inc_min=1, inc_max=5)
    part = S.Partition(ro["run_id"], "members")
    pdoc = M.PARTICIPANT_RECORD.encode({
        "v": 1,
        "participant_id": pid,
        "node_pubkey": pub,
        "incarnation": 1,
        "term": 1,
        "status": "live",
        "launch_generation": 1,
        "launch_nonce_digest": b"\x00" * 32,
        "token_id": "0" * 64,
        "capacity_class": "spark-gb10-128",
        "package_digest": b"\x00" * 32,
        "composer_base": 0,
        "composer_count": 0,
        "owner_eligibility": False,
        "admitted_unix_ms": 1,
    })
    store.put(part.key(S.rest("part", pid)), pdoc)

    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    lauth = LearnerTrunkAuth(
        run_id=ro["run_id"],
        participant_id=pid,
        node_id=nid,
        seed=seed,
        pubkey=pub,
        open_admission_reader=reader,
    )
    verified = lauth.verify_self_admission(incarnation=1)
    assert verified["participant_id"] == pid

    dyn_rt = SimpleNamespace(ro=ro, store=store, members_partition=part)
    verifier = RelayTrunkAuthVerifier(
        require_auth=True,
        admitted_nodes={},
        dyn_runtime=dyn_rt,
        open_admission_cache_ttl_s=0.0,
    )
    env_dict = {
        "fragment_id": 0, "version": 0, "node_id": nid,
        "incarnation": 1, "offer_id": "off-1",
    }
    pkts = [(CLS_RDA, "fresh", b"hello")]
    md = lauth.submit_metadata(env_dict, pkts)
    ctx = SimpleNamespace(invocation_metadata=lambda: md)
    # Admitted learner passes relay verification
    verifier.verify_submit(ctx, run_id=ro["run_id"], env_dict=env_dict, packets=pkts)

    # Revoke in control store -> BOTH relay verifier AND learner self-check fail closed!
    _revoke_in_store(store, ro, val_seeds, pid, min_incarnation=1, reason="revoked-at-relay")
    with pytest.raises(TrunkAuthError, match="revoked"):
        verifier.verify_submit(ctx, run_id=ro["run_id"], env_dict=env_dict, packets=pkts)
    with pytest.raises(TrunkAuthError, match="revoked"):
        lauth.verify_self_admission(incarnation=1)


def test_relay_verifier_standalone_open_admission_and_store_outage_fails_closed():
    """Standalone relay (require_members_row=False) verifies validator-quorum admission
    directly from etcd and fails closed on unadmitted keys, revocations, and store outage."""
    from types import SimpleNamespace

    ro, val_seeds = _make_run_object()
    raw_store = InMemoryControlStore()

    class _OutageStore:
        def __init__(self, inner):
            self._inner = inner
            self.down = False

        def get(self, key, **kw):
            if self.down:
                raise ConnectionError("etcd unreachable")
            return self._inner.get(key, **kw)

        def get_prefix(self, prefix, **kw):
            if self.down:
                raise ConnectionError("etcd unreachable")
            return self._inner.get_prefix(prefix, **kw)

    flaky = _OutageStore(raw_store)
    part = S.Partition(ro["run_id"], "members")
    seed, pub, pid, nid = _make_learner_key(56)
    u_seed, u_pub, u_pid, u_nid = _make_learner_key(57)
    _admit_to_store(raw_store, ro, val_seeds, pub, cls="spark-gb10-128", inc_min=1, inc_max=5)

    dyn_rt = SimpleNamespace(ro=ro, store=flaky, members_partition=part, require_members_row=False)
    verifier = RelayTrunkAuthVerifier(
        require_auth=True,
        admitted_nodes={},
        dyn_runtime=dyn_rt,
        open_admission_cache_ttl_s=0.0,
    )
    pkts = [(CLS_RDA, "fresh", b"hello")]

    # Admitted key passes without needing a members/0 row
    lauth = LearnerTrunkAuth(run_id=ro["run_id"], participant_id=pid, node_id=nid, seed=seed, pubkey=pub)
    env_dict = {"fragment_id": 0, "version": 0, "node_id": nid, "incarnation": 1, "offer_id": "off-ok"}
    ctx = SimpleNamespace(invocation_metadata=lambda: lauth.submit_metadata(env_dict, pkts))
    verifier.verify_submit(ctx, run_id=ro["run_id"], env_dict=env_dict, packets=pkts)

    # Unadmitted key fails closed
    uauth = LearnerTrunkAuth(run_id=ro["run_id"], participant_id=u_pid, node_id=u_nid, seed=u_seed, pubkey=u_pub)
    u_env = {"fragment_id": 0, "version": 0, "node_id": u_nid, "incarnation": 1, "offer_id": "off-unadmit"}
    u_ctx = SimpleNamespace(invocation_metadata=lambda: uauth.submit_metadata(u_env, pkts))
    with pytest.raises(TrunkAuthError):
        verifier.verify_submit(u_ctx, run_id=ro["run_id"], env_dict=u_env, packets=pkts)

    # Store outage fails closed with TrunkAuthError
    flaky.down = True
    with pytest.raises(TrunkAuthError, match="unreachable"):
        verifier.verify_submit(ctx, run_id=ro["run_id"], env_dict=env_dict, packets=pkts)
    flaky.down = False

    # Revocation fails closed immediately
    _revoke_in_store(raw_store, ro, val_seeds, pid, min_incarnation=1, reason="mid-round")
    with pytest.raises(TrunkAuthError, match="revoked"):
        verifier.verify_submit(ctx, run_id=ro["run_id"], env_dict=env_dict, packets=pkts)


def test_open_admission_reader_and_roster_source_use_real_etcd_store_api():
    """Real EtcdControlStore exposes get/range_prefix/txn (not put/get_prefix);
    verify OpenAdmissionStoreReader and OpenAdmissionRosterSource work against it."""
    from types import SimpleNamespace
    from mesh.control.client import Put

    class _EtcdApiOnlyStore:
        def __init__(self):
            self._data: dict[str, tuple[bytes, int]] = {}
            self._rev = 1

        def get(self, key: str, *, revision: int = 0):
            hit = self._data.get(key)
            if hit is None:
                return None, self._rev
            return SimpleNamespace(key=key, value=hit[0], mod_revision=hit[1]), self._rev

        def range_prefix(self, prefix: str, *, revision: int = 0, **_kw):
            rows = [
                SimpleNamespace(key=k, value=v, mod_revision=r)
                for k, (v, r) in sorted(self._data.items())
                if k.startswith(prefix)
            ]
            return rows, self._rev

        def txn(self, compares, success, failure=()):
            self._rev += 1
            for op in success:
                assert isinstance(op, Put)
                self._data[op.key] = (bytes(op.value), self._rev)
            return SimpleNamespace(succeeded=True, revision=self._rev)

    ro, val_seeds = _make_run_object()
    store = _EtcdApiOnlyStore()
    seed, pub, pid, nid = _make_learner_key(77)
    _admit_to_store(store, ro, val_seeds, pub, cls="spark-gb10-128", inc_min=1, inc_max=5)
    tracker = DR.DynamicRosterTracker.from_open_admission(ro, store, poll_interval_s=0.0)
    tracker.poll_source(force=True)
    assert tracker.is_admitted(nid)
    _revoke_in_store(store, ro, val_seeds, pid, min_incarnation=1, reason="etcd-api-test")
    tracker.poll_source(force=True)
    assert not tracker.is_admitted(nid)


def test_open_admission_record_with_optional_attestation_ref_verifies_everywhere():
    """A record built by the main lane's open_admission module carrying the optional
    opaque ``attestation_ref`` field must verify in DynamicRosterTracker,
    RelayTrunkAuthVerifier, and LearnerTrunkAuth."""
    from types import SimpleNamespace

    ro, val_seeds = _make_run_object()
    store = InMemoryControlStore()
    seed, pub, pid, nid = _make_learner_key(93)
    t0 = int(time.time() * 1000)
    raw = OA.build_admission_record(
        run_object=ro,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=5,
        admitted_at_ms=t0,
        expires_at_ms=t0 + 600_000,
        attestation_ref=b"opaque-ref-v1:0123456789abcdef",
        validator_seeds={"v0": val_seeds["v0"], "v1": val_seeds["v1"]},
    )
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    reader.put_admission_record(raw, pid, now_ms=t0)

    # 1. DynamicRosterTracker accepts it
    tracker = DR.DynamicRosterTracker.from_open_admission(ro, store, partition=part, poll_interval_s=0.0)
    tracker.poll_source(force=True)
    assert tracker.is_admitted(nid, incarnation=1) is not None

    # 2. LearnerTrunkAuth verifies it
    lauth = LearnerTrunkAuth(
        run_id=ro["run_id"],
        participant_id=pid,
        node_id=nid,
        seed=seed,
        pubkey=pub,
        open_admission_reader=reader,
    )
    verified = lauth.verify_self_admission(incarnation=1)
    assert verified["attestation_ref"] == b"opaque-ref-v1:0123456789abcdef"

    # 3. RelayTrunkAuthVerifier verifies it
    dyn_rt = SimpleNamespace(ro=ro, store=store, members_partition=part, require_members_row=False)
    verifier = RelayTrunkAuthVerifier(
        require_auth=True,
        admitted_nodes={},
        dyn_runtime=dyn_rt,
        open_admission_cache_ttl_s=0.0,
    )
    env_dict = {"fragment_id": 0, "version": 0, "node_id": nid, "incarnation": 1, "offer_id": "off-ref"}
    pkts = [(CLS_RDA, "fresh", b"payload")]
    ctx = SimpleNamespace(invocation_metadata=lambda: lauth.submit_metadata(env_dict, pkts))
    verifier.verify_submit(ctx, run_id=ro["run_id"], env_dict=env_dict, packets=pkts)


def test_real_learner_entry_and_transport_verify_admission_from_control_store(tmp_path):
    """Real learner entry (attach_legacy_trunk_adapter -> LearnerTrunkAuth.from_runtime)
    and RelayLearnerTransport._submit read admission from the control store through
    mesh.control.open_admission and fail closed when unadmitted or revoked."""
    from types import SimpleNamespace
    from mesh.control import trunk_authority as TA
    from mesh.runtime import legacy_trunk_binding as LTB
    from mesh.runtime.backbone.trunk_auth import write_ed25519_keypair
    from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport, TrunkSendRefused

    ro, val_seeds = _make_run_object()
    relays = ["127.0.0.1:19991"]
    ro["trunk_authority"] = TA.LEGACY_HOME
    ro["legacy_trunk_home"] = TA.lambda_profile_policy(run_id=ro["run_id"], relays=relays)

    store = InMemoryControlStore()
    seed, pub, pid, nid = _make_learner_key(94)
    key_path = tmp_path / "node.key"
    write_ed25519_keypair(key_path, seed)

    # 1. Unadmitted learner fails closed at real learner entry (attach_legacy_trunk_adapter)
    import os
    saved_env = dict(os.environ)
    try:
        with pytest.raises(TrunkAuthError, match="admission check failed"):
            LTB.attach_legacy_trunk_adapter(
                SimpleNamespace(),
                backend="cuda",
                run_object=ro,
                participant_id=pid,
                incarnation=1,
                is_owner=False,
                node_key_path=key_path,
                control_store=store,
            )
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    # 2. Admit in control store -> LearnerTrunkAuth.from_runtime + verify_self_admission succeeds
    _admit_to_store(store, ro, val_seeds, pub, cls="m5max-128", inc_min=1, inc_max=5)
    auth = LearnerTrunkAuth.from_runtime(
        run_id=ro["run_id"],
        participant_id=pid,
        node_id=nid,
        policy=ro["legacy_trunk_home"],
        node_key_path=key_path,
        run_object=ro,
        control_store=store,
    )
    assert auth.open_admission_reader is not None
    verified = auth.verify_self_admission(incarnation=1)
    assert verified["participant_id"] == pid

    # 3. RelayLearnerTransport._submit checks ensure_self_admitted before gRPC send
    tr = object.__new__(RelayLearnerTransport)
    tr.run_id = ro["run_id"]
    tr.backoff_s = 0.01
    tr.max_attempts = 1
    tr.timeout_s = 1.0
    tr._stop = SimpleNamespace(is_set=lambda: False)
    tr._auth = auth
    tr.refusals = []
    tr.on_refused = None
    tr._record = lambda *_a, **_k: None
    sent_rpcs = []

    class _Stub:
        def TrunkSubmitEnvelope(self, *_a, **_k):
            sent_rpcs.append(1)
            return SimpleNamespace(accepted=True, duplicate=False, reason="ok", seq=1, head_version=0, head_digest="")

    tr._stubs = SimpleNamespace(stub=lambda: _Stub())
    tr.acks = []
    env_d = {"fragment_id": 0, "version": 0, "node_id": nid, "incarnation": 1, "offer_id": "off-ok-1"}
    tr._submit(env_d, [(CLS_RDA, "fresh", b"x")], raise_outcome=True)
    assert len(sent_rpcs) == 1

    # Revoke in control store and invalidate cache -> client refuses before sending RPC
    _revoke_in_store(store, ro, val_seeds, pid, min_incarnation=1, reason="client-side-revoke")
    auth._admit_cache.clear()
    with pytest.raises(TrunkSendRefused, match="self_admission"):
        tr._submit({**env_d, "offer_id": "off-rev-2"}, [(CLS_RDA, "fresh", b"x")], raise_outcome=True)
    assert len(sent_rpcs) == 1, "revoked learner must fail closed before sending RPC"


def test_open_admission_never_mints_owners_by_class_name_and_honors_signed_ownership_epochs():
    """F10: Openly admitted learners NEVER become owners by hard-coded class name
    (even spark-gb10-128 with dict or CID capability_limits). Ownership comes ONLY
    from validator-quorum-signed ownership epochs (the own lane format)."""
    assert not hasattr(DR, "_DEFAULT_OWNER_ELIGIBLE_CLASSES")
    ro, val_seeds = _make_run_object()
    ro["capability_limits"] = b"\xab" * 32
    store = InMemoryControlStore()
    now_t = [1000.0]
    s_seed, s_pub, s_pid, s_nid = _make_learner_key(88)
    m_seed, m_pub, m_pid, m_nid = _make_learner_key(89)
    _admit_to_store(store, ro, val_seeds, s_pub, cls="spark-gb10-128", inc_min=1, inc_max=5)
    _admit_to_store(store, ro, val_seeds, m_pub, cls="m5max-128", inc_min=1, inc_max=5)

    tracker = DR.DynamicRosterTracker.from_open_admission(ro, store, poll_interval_s=0.0, clock=lambda: now_t[0])
    views = _make_view(32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)
    loop_cfg = SyncerLoopConfig(
        H=4, min_cohort=1, quorum_owners=1, dynamic_roster=True,
        live_roster_rounds=True, step_s_init=1.0, close_budget="5.0", grace_gamma=0.1,
    )
    transport = _MemTransport()
    syncer = TrunkSyncer(
        transport=transport,
        states={0: FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,))},
        roster={}, throughput={}, bounds=Bounds("unbounded"), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views},
        clock=lambda: now_t[0], roster_tracker=tracker,
    )
    syncer.start()
    syncer.tick()
    # Neither spark-gb10-128 nor m5max-128 is an owner without a signed ownership epoch!
    assert syncer.roster[s_nid].owner is False
    assert syncer.roster[m_nid].owner is False

    # Round closes as NOOP (quorum) without an ownership epoch
    o1 = _make_offer(fragment_id=0, version=0, base_digest=syncer._states[0].digest, node_id=s_nid, incarnation=1, views=views, seed=801, tokens=16384, steps=4)
    transport.submit_envelope(o1[0], o1[1])
    now_t[0] += 10.0
    recs = syncer.tick()
    assert len(recs) == 1 and recs[0].kind == "NOOP"

    import importlib.util
    if importlib.util.find_spec("mesh.control.ownership_epoch") is None:
        # design ruling: lane-local ownership-epoch verifier removed until the own lane merges.
        assert DR._verify_signed_ownership_epoch_pids(store, ro) is None
        return

    # Publish a validator-quorum-signed ownership epoch assigning s_pid -> s_nid becomes owner=True!
    _put_signed_ownership_epoch(store, ro, val_seeds, [s_pid], epoch=0)
    now_t[0] += 1.0
    syncer.tick()
    assert syncer.roster[s_nid].owner is True
    assert m_nid not in syncer.roster or syncer.roster[m_nid].owner is False

    o2 = _make_offer(fragment_id=0, version=1, base_digest=syncer._states[0].digest, node_id=s_nid, incarnation=1, views=views, seed=802, tokens=16384, steps=4)
    transport.submit_envelope(o2[0], o2[1])
    now_t[0] += 10.0
    recs2 = syncer.tick()
    assert len(recs2) == 1 and recs2[0].kind == "UPDATE"


def test_returning_learners_cap_applies_to_live_members_not_cumulative():
    """F6: auto_learners_max bounds LIVE members; departing/evicted learners are
    forgotten so returning learners never hit a cumulative roster_full wall."""
    views = _make_view(32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)
    loop_cfg = SyncerLoopConfig(
        H=4, min_cohort=1, quorum_owners=1, auto_learners=True,
        auto_learners_max=2, auto_learner_max_tokens=16384,
        step_s_init=1.0, close_budget="100.0",
    )
    transport = _MemTransport()
    syncer = TrunkSyncer(
        transport=transport,
        states={0: FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,))},
        roster={1: Member(1, 1.0, True)},
        throughput={1: ThroughputClass(max_tokens_per_step=16384, active_for_mass=True)},
        bounds=Bounds("unbounded"), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views},
    )
    syncer.start()
    dig = syncer._states[0].digest
    results = []
    for nid in (10, 11, 12, 13):
        env, pk = _make_offer(fragment_id=0, version=0, base_digest=dig, node_id=nid, incarnation=1, views=views, seed=900 + nid)
        res = syncer.intake(env, pk, 100.0)
        results.append(res)
        # Depart/evict the node before the next wave of returning learners arrives
        syncer.evict_node(nid)
    assert results == ["admitted", "admitted", "admitted", "admitted"], f"expected all admitted, got {results}"


def test_failed_packet_fetch_at_close_retries_and_closes_without_stalling(monkeypatch):
    """F7: A transport error fetching one offer's packet at close retries with a bound,
    logs the error, skips that offer, and closes the round with the healthy offers."""
    from mesh.runtime.trunk_syncer.merge import IncrementalRoundAccumulator

    # Force blob_fetcher fallback (disable local spool) to test bounded fetch retries.
    monkeypatch.setenv("MESH_TRUNK_ROUND_SPOOL_MAX_BYTES", "0")

    views = _make_view(32)
    cfg = SyncerConfig(H=4, outer_lr=0.5, weight_quality_exp=0.0, debt_lane=False, debt_density_ratio=0.0, min_cohort=1)
    o1 = _make_offer(fragment_id=0, version=0, base_digest="0" * 64, node_id=1, incarnation=1, views=views, seed=501)
    o2 = _make_offer(fragment_id=0, version=0, base_digest="0" * 64, node_id=2, incarnation=1, views=views, seed=502)
    blobs = {
        o1[0].lanes[0].fresh_cid: o1[1][(CLS_RDA, "fresh")],
    }
    bad_cid = o2[0].lanes[0].fresh_cid
    fetch_attempts = []

    def _flaky_fetch(cid: str) -> bytes:
        fetch_attempts.append(cid)
        if cid == bad_cid:
            raise RuntimeError("relay blob 503 unavailable")
        return blobs[cid]

    acc = IncrementalRoundAccumulator(0, 0, cfg, views, blob_fetcher=_flaky_fetch)
    try:
        acc.fold_offer_bytes(o1[0], 1.0, {CLS_RDA: (o1[1][(CLS_RDA, "fresh")], b"")})
        acc.fold_offer_bytes(o2[0], 1.0, {CLS_RDA: (o2[1][(CLS_RDA, "fresh")], b"")})
        merges = acc.finalize_merges(
            [o1[0], o2[0]],
            {o1[0].offer_id: 1.0, o2[0].offer_id: 1.0},
            w_full=2.0,
            cfg=cfg,
        )
        res = merges[CLS_RDA]
        assert res.n_admitted == 1
        assert res.stats.get("fetch_failed", 0.0) == 1.0
        assert fetch_attempts.count(bad_cid) == 3, "expected 3 bounded fetch retries"
        assert any(r.get("dropped") == "fetch_failed" and r.get("offer_id") == o2[0].offer_id for r in res.rows)
    finally:
        acc.close()


def test_home_refuses_to_start_when_dynamic_roster_missing_control_store(monkeypatch):
    """F8: A home with dynamic_roster=True refuses to start (raises HomeError) when
    control-store settings are missing instead of silently running empty."""
    from types import SimpleNamespace
    from ops.a1 import run_syncer_home as RSH

    monkeypatch.delenv("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", raising=False)
    monkeypatch.delenv("MESH_OPEN_ADMISSION_RUN_OBJECT", raising=False)
    monkeypatch.delenv("MESH_TRUNK_RUN_OBJECT", raising=False)
    h = object.__new__(RSH.Home)
    h.cfg = SimpleNamespace(dynamic_roster=True, admission_poll_s=2.0, admission_store_grace_s=30.0)
    with pytest.raises(RSH.HomeError, match="dynamic_roster.*missing"):
        h._init_open_admission_etcd()


def test_f12_cap_refused_admission_retried_and_deleted_row_evicted():
    """F12: An admission row refused due to max_fleet_size is NOT marked seen so it
    succeeds once capacity frees up; a deleted admission row is evicted on next poll."""
    ro, val_seeds = _make_run_object()
    ro["max_nodes"] = 1
    store = InMemoryControlStore()
    k1 = _make_learner_key(61)
    k2 = _make_learner_key(62)
    _admit_to_store(store, ro, val_seeds, k1[1], cls="m5max-128")
    _admit_to_store(store, ro, val_seeds, k2[1], cls="m5max-128")

    tracker = DR.DynamicRosterTracker.from_open_admission(ro, store, poll_interval_s=0.0)
    tracker.poll_source(force=True)
    # Only 1 admitted (cap=1); the second was refused for fleet cap
    admitted_now = list(tracker.active_learners().keys())
    assert len(admitted_now) == 1
    first_nid = admitted_now[0]
    first_pid = k1[2] if first_nid == k1[3] else k2[2]
    second_nid = k2[3] if first_nid == k1[3] else k1[3]

    # Delete first participant's admission row from store -> evicted AND second retried & admitted!
    part = S.Partition(ro["run_id"], "members")
    store.data.pop(part.key(OA.PREFIX_ADMIT + "/" + first_pid), None)
    tracker.poll_source(force=True)
    assert tracker.is_admitted(first_nid) is None
    assert tracker.is_admitted(second_nid) is not None


def test_queued_expired_two_tier_proof_verified_at_ts_ms_and_rejects_revoked():
    """Queued offer whose relay vouch expired during home failover / launch close is
    accepted iff cryptographically valid + unexpired at ts_ms AND admission/vouch/session
    are live and unrevoked at now_ms; never fails with learner_proof_refused_typeerror."""
    import base64
    import hashlib
    import json
    from types import SimpleNamespace
    from nacl.signing import SigningKey
    from mesh.wire import cbor
    from mesh.control import learner_tier as LT
    from mesh.runtime.backbone.trunk_auth import (
        LEARNER_VOUCH_HEADER,
        NODE_AUTH_HEADER,
        _packet_cids_digest,
        _sign,
        _submit_preimage,
    )
    from ops.a1 import run_syncer_home as RSH

    ro, val_seeds = _make_run_object()
    ro["learner_tier"] = LT.default_policy(
        session_lease_ms=20_000,
        max_learners_per_relay=128,
        vouch_period_ms=5_000,
    )
    store = InMemoryControlStore()
    relay_seed = bytes([91]) * 32
    relay_pub = bytes(SigningKey(relay_seed).verify_key)
    relay_peer = ids.peer_id(relay_pub)
    active_relays = {relay_peer: relay_pub}

    l_seed, l_pub, l_pid, l_nid = _make_learner_key(77)
    t_submit = 1_700_000_000_000  # ms
    admit_raw, _ = _admit_to_store(store, ro, val_seeds, l_pub, cls="m5max-128", now_ms=t_submit)

    admit_store = LT.LearnerAdmissionStore(store, ro)
    relay_lease_id = "123456"
    session_nonce = bytes([7]) * 16
    session_token = LT.derive_session_token(relay_peer, l_pid, 1, 1, session_nonce)
    leaf = {
        "v": 1,
        "participant_id": l_pid,
        "incarnation": 1,
        "node_pubkey": l_pub,
        "admission_record_digest": hashlib.sha256(admit_raw).digest(),
        "relay_peer_id": relay_peer,
        "session_epoch": 1,
        "session_nonce": session_nonce,
        "session_token": session_token,
        "session_seq": 1,
        "session_expires_ms": t_submit + 15_000,
    }
    root, levels, _idx = LT.build_merkle_tree([leaf])
    merkle_path = LT.merkle_proof_for_index(levels, 0)
    vouch_old = LT.build_relay_vouch(
        run_object=ro,
        relay_seed=relay_seed,
        vouch_seq=1,
        session_set_root=root,
        session_count=1,
        revocation_epoch=0,
        issued_unix_ms=t_submit - 1_000,
        expires_unix_ms=t_submit + 15_000,
        relay_lease_id=relay_lease_id,
    )
    proof_bytes = LT.encode_session_proof(
        vouch_bytes=vouch_old,
        leaf=leaf,
        merkle_path=merkle_path,
        admission_record_bytes=admit_raw,
    )

    # Advance clock past vouch_old expiry (simulating failover queue delay of 25s),
    # while relay keeps its lease alive with a fresh committed vouch at t_now.
    t_now = t_submit + 25_000
    vouch_live = LT.build_relay_vouch(
        run_object=ro,
        relay_seed=relay_seed,
        vouch_seq=2,
        session_set_root=root,
        session_count=1,
        revocation_epoch=0,
        issued_unix_ms=t_now - 2_000,
        expires_unix_ms=t_now + 15_000,
        relay_lease_id=relay_lease_id,
        prev_vouch_seq=1,
        prev_session_set_root=root,
        prev_expires_unix_ms=t_submit + 15_000,
    )
    # Write committed relay vouch (with positive lease) and active session pointer to store.
    vouch_key = admit_store.vouch_key(relay_peer)
    store.put(vouch_key, vouch_live, lease=int(relay_lease_id))
    ptr_doc = {
        "v": 1,
        "binding": {
            "run_genesis_id": str(ro["run_genesis_id"]),
            "run_id": str(ro["run_id"]),
            "lineage_id": str(ro["lineage_id"]),
        },
        "participant_id": l_pid,
        "incarnation": 1,
        "incarnation_opens": 1,
        "relay_peer_id": relay_peer,
        "session_epoch": 1,
        "session_nonce": session_nonce,
        "session_token": session_token,
        "opened_unix_ms": t_submit,
    }
    store.put(admit_store.session_key(l_pid), cbor.encode(ptr_doc), lease=int(relay_lease_id))

    verifier = LT.LearnerAuthVerifier(
        store,
        ro,
        active_relays=lambda: active_relays,
        admission_store=admit_store,
        clock=lambda: t_now,
    )
    auth = RSH.HomeLearnerOfferVerifier(
        run_id=str(ro["run_id"]),
        run_object=ro,
        learner_verifier=verifier,
        max_skew_s=120.0,
        clock_ms=lambda: t_now,
    )
    packets = {(CLS_RDA, "fresh"): b"pkt-bytes"}
    pkt_sha = _packet_cids_digest([(CLS_RDA, "fresh", b"pkt-bytes")])
    sig_hex = _sign(
        l_seed,
        _submit_preimage(
            run_id=str(ro["run_id"]),
            fragment_id=1,
            version=1,
            node_id=l_nid,
            incarnation=1,
            offer_id="sim-queued-1",
            packets_sha256=pkt_sha,
            ts_ms=t_submit,
        ),
    )
    node_auth = json.dumps({
        "v": 1,
        "node_id": l_nid,
        "participant_id": l_pid,
        "pubkey_hex": l_pub.hex(),
        "ts_ms": t_submit,
        "sig_hex": sig_hex,
    })
    learner_auth = {
        NODE_AUTH_HEADER: node_auth,
        LEARNER_VOUCH_HEADER: base64.b64encode(proof_bytes).decode("ascii"),
    }
    env = SimpleNamespace(
        fragment_id=1,
        version=1,
        node_id=l_nid,
        incarnation=1,
        offer_id="sim-queued-1",
        _learner_auth=learner_auth,
    )

    # 1. Valid queued offer (unexpired at ts_ms, live relay + session + admission at now_ms) -> ACCEPTED!
    assert auth.verify_offer(env, packets) is None

    # 2. Tampered Merkle proof -> REFUSED!
    bad_proof = LT.encode_session_proof(
        vouch_bytes=vouch_old,
        leaf=leaf,
        merkle_path=[{"side": "L", "hash": b"\xff" * 32}],
        admission_record_bytes=admit_raw,
    )
    bad_auth = dict(learner_auth)
    bad_auth[LEARNER_VOUCH_HEADER] = base64.b64encode(bad_proof).decode("ascii")
    env_bad = SimpleNamespace(**{**env.__dict__, "_learner_auth": bad_auth})
    assert auth.verify_offer(env_bad, packets) is not None

    # 3. Revoked learner -> REFUSED even for queued offer!
    _revoke_in_store(store, ro, val_seeds, l_pid, now_ms=t_now)
    rev_res = auth.verify_offer(env, packets)
    assert rev_res is not None and "revoked" in rev_res

