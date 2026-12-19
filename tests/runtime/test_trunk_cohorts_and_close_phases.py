"""Failing-first tests for Items 7 & 8 (F2, F10, F11):
1. Real cohorts under learners_non_quorum=True: nominal capture window
   [opened_at, opened_at + period_s) must wait for live learners instead of
   closing early on owners alone; once period_s elapses, silent non-owner
   learners never extend the round past period_s.
2. Full per-phase close timing recorded for every round (fetch, decode, fold,
   outer, publish, commit, checkpoint, total_close_s, cohort_size).
3. Lock-free Home.status() serves cached snapshot immediately even while a
   long launch-shape close holds Home._lock.
4. Sealed profile timing values (handoff_timeout_s, tick_s, admission_poll_s)
   validated in mesh.control.trunk_authority without changing unselected defaults.
"""
from __future__ import annotations

import threading
import time

import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    CLS_RDA,
    FragmentClassView,
    SyncerConfig,
    encode_class_packets,
)
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    KIND_UPDATE,
    SyncerLoopConfig,
    TrunkSyncer,
)
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of


def _make_offer(
    *,
    fragment_id: int,
    version: int,
    node_id: int,
    base_digest: str,
    views: dict[str, FragmentClassView],
    seed: int,
) -> tuple[Envelope, dict[tuple[str, str], bytes]]:
    gen = torch.Generator().manual_seed(seed)
    lanes = []
    pkts: dict[tuple[str, str], bytes] = {}
    for cls in sorted(views):
        v = views[cls]
        raw_d = torch.randn(v.class_numel, generator=gen) * 0.02 + 0.005
        g_norm = float(torch.linalg.vector_norm(raw_d).item())
        unit = raw_d / g_norm if (v.is_unit_domain and g_norm > 0) else raw_d
        fresh = encode_class_packets(
            [unit], v, density=0.5, box_id=node_id, boundary_index=version + 1, applied_seq=version,
        )
        lanes.append(
            LanePacket(
                cls=cls, g_norm=g_norm, e_norm=0.0,
                fresh_cid=cid_of(fresh), debt_cid="",
                fresh_bytes=len(fresh), debt_bytes=0,
            )
        )
        pkts[(cls, "fresh")] = fresh
        pkts[(cls, "debt")] = b""
    env = Envelope(
        run_epoch=0, term=1, fragment_id=fragment_id, version=version,
        node_id=node_id, incarnation=1,
        offer_id=f"coh-n{node_id}-v{version}-{seed}",
        c_tokens=4096, c_steps=4, base_digest=base_digest,
        lanes=tuple(lanes), step_s=1.0, density=0.5,
    )
    return env, pkts


class _Tr:
    def __init__(self):
        self.blobs: dict[str, bytes] = {}
        self.records = []

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return 1

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
        return []

    def fetch_blob(self, cid: str) -> bytes:
        return self.blobs[cid]

    def publish(self, rec, blob):
        self.records.append(rec)

    def put_checkpoint(self, ckpt, payloads):
        pass

    def retain_until(self, fragment_id, version):
        pass


def test_learners_non_quorum_holds_nominal_window_for_live_learners_and_never_extends_past_period():
    n_rda, n_avg = 64, 32
    views = {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=n_rda + n_avg,
            keys=("w_rda",), offsets=(0,), numels=(n_rda,), shapes=((n_rda,),),
            block_size=32, value_bits=4,
        ),
        CLS_AVG: FragmentClassView(
            fragment_id=0, cls=CLS_AVG, numel=n_rda + n_avg,
            keys=("w_avg",), offsets=(n_rda,), numels=(n_avg,), shapes=((n_avg,),),
            block_size=32, value_bits=4,
        ),
    }
    pub0 = torch.zeros(n_rda + n_avg, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_AVG, CLS_RDA), views=views)
    # 2 owners (1, 2) + 18 non-owner learners (3..20)
    roster = {n: Member(incarnation=1, weight=1.0, owner=(n <= 2)) for n in range(1, 21)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=False, debt_density_ratio=0.0)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2,
        live_roster_rounds=True, learners_non_quorum=True,
        fold_at_intake=True, small_fleet_cohort=False, density_policy=False,
        deadline_participation=True, live_seed_roster=True, step_s_init=1.0,
        absolute_every=16,
    )
    tr = _Tr()
    now_ref = [100.0]
    syncer = TrunkSyncer(
        transport=tr, states={0: st0}, roster=roster, throughput=tp,
        bounds=Bounds("cohort", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=lambda: now_ref[0],
    )
    syncer.start(now=now_ref[0])
    gen_dig = syncer.state(0).digest

    # At t = opened_at + 1.0s (well before period_s = 4.0s), ONLY the 2 owners submit.
    now_ref[0] = 101.0
    for nid in (1, 2):
        env, pkts = _make_offer(fragment_id=0, version=0, node_id=nid, base_digest=gen_dig, views=views, seed=nid)
        for (_c, _k), raw in pkts.items():
            if raw:
                tr.blobs[cid_of(raw)] = raw
        assert syncer.intake(env, pkts, now=now_ref[0]) == "admitted"

    # Must NOT close prematurely at t=101s while 18 live learners still have until period_s (t=104s)!
    recs_early = syncer.tick(now=now_ref[0])
    assert recs_early == [], f"round closed prematurely on owners alone before period_s! {recs_early}"

    # At t = 102.5s, 17 of the 18 non-owner learners arrive (learner 20 is silent/dead!).
    now_ref[0] = 102.5
    for nid in range(3, 20):
        env, pkts = _make_offer(fragment_id=0, version=0, node_id=nid, base_digest=gen_dig, views=views, seed=nid)
        for (_c, _k), raw in pkts.items():
            if raw:
                tr.blobs[cid_of(raw)] = raw
        assert syncer.intake(env, pkts, now=now_ref[0]) == "admitted"
    assert syncer.tick(now=now_ref[0]) == []

    # At t = 104.1s (just past period_s = 4.0s): silent non-owner learner 20 must NOT extend the round!
    now_ref[0] = 104.1
    recs = syncer.tick(now=now_ref[0])
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    accepted = [c for c in recs[0].contributors if c.disposition == "accepted"]
    assert len(accepted) == 19, f"expected 19 merged offers (2 owners + 17 learners), got {len(accepted)}"

    # Verify Item 8 close-phase breakdown recorded on syncer!
    phases = list(syncer.close_phase_history)
    assert len(phases) == 1
    ph = phases[0]
    for k in ("fetch_s", "decode_s", "fold_s", "merge_total_s", "outer_s", "publish_s", "commit_s", "checkpoint_s", "total_close_s", "cohort_size"):
        assert k in ph, f"missing close phase key {k}"
    assert ph["cohort_size"] == 19
    assert ph["total_close_s"] >= 0.0


def test_lock_free_home_status_does_not_block_during_close():
    from ops.a1 import run_syncer_home as RSH

    home = object.__new__(RSH.Home)
    home._lock = threading.RLock()
    home._status_snap_lock = threading.Lock()
    home._status_snapshot = {"ok": True, "cached": True, "ticks": 7}

    # Simulate a long close holding home._lock
    locked = threading.Event()
    release = threading.Event()

    def _hold():
        with home._lock:
            locked.set()
            release.wait(timeout=5.0)

    t = threading.Thread(target=_hold, daemon=True)
    t.start()
    assert locked.wait(timeout=1.0)
    try:
        t0 = time.monotonic()
        st = home.status()
        dt = time.monotonic() - t0
        assert dt < 0.25, f"Home.status() blocked on _lock for {dt:.2f}s!"
        assert st["cached"] is True and st["ticks"] == 7
    finally:
        release.set()
        t.join(timeout=2.0)


def test_sealed_profile_timeouts_validated_and_default_unchanged():
    # Unselected defaults produce empty env dict (589306942 unchanged)
    assert TA.sealed_scale_env({"legacy_trunk_home": {"successor_profile": "eight-bee-successor-v4"}}) == {}

    pol = {
        "legacy_trunk_home": {
            "dynamic_homes": True,
            "handoff_timeout_s": 60.0,
            "tick_s": 0.5,
            "admission_poll_s": 1.0,
        }
    }
    env = TA.sealed_scale_env(pol)
    assert env["MESH_TRUNK_HANDOFF_TIMEOUT_S"] == "60.0"
    assert env["MESH_TRUNK_TICK_S"] == "0.5"
    assert env["MESH_TRUNK_ADMISSION_POLL_S"] == "1.0"

    # Also verify launch_common._apply_sealed_trunk_scale_policy copies dynamic_homes + timings
    # ONLY when explicitly present in lth_tmpl (unselected templates remain untouched).
    from ops.launch.fine3 import launch_common as LC
    unselected = LC._apply_sealed_trunk_scale_policy({}, {}, explicit_trunk_homes=None, n_homes=1)
    assert unselected == {}
    selected = LC._apply_sealed_trunk_scale_policy(
        {},
        {"dynamic_homes": True, "handoff_timeout_s": "60.0", "tick_s": "0.5", "admission_poll_s": "1.0"},
        explicit_trunk_homes=3,
        n_homes=3,
    )
    assert selected["dynamic_homes"] is True
    assert selected["handoff_timeout_s"] == "60.0"
    assert selected["tick_s"] == "0.5"
    assert selected["admission_poll_s"] == "1.0"
    assert TA.verify_env_against_sealed_policy(pol, env) == []
    bad = dict(env, MESH_TRUNK_TICK_S="2.0")
    assert TA.verify_env_against_sealed_policy(pol, bad)


def test_cold_start_zero_learner_adapts_nominal_window_and_ownerless_dynamic_bridge(monkeypatch):
    """A zero-learner-at-start dynamic fleet with default step_s_init=9.25 and
    close_margin_s=90.0 (initial period_s=312s) must adapt round 0's nominal capture
    window once real fast learners arrive (step_s=0.25s) instead of stalling 312s,
    and MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER=1 must allow quorum_owners=0
    without breaking pinned loop_cfg.quorum_owners=1."""
    monkeypatch.setenv("MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER", "1")
    views0 = {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=256,
            keys=("w_rda",), offsets=(0,), numels=(256,), shapes=((256,),),
            block_size=64, value_bits=4,
        )
    }
    views = {0: views0}
    pub0 = torch.zeros(256, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), views=views0)
    tr = _Tr()
    now_box = [1000.0]

    loop_cfg = SyncerLoopConfig(
        H=24,
        step_s_init=9.25,
        close_margin_s=90.0,
        anchored_due=True,
        quorum_owners=1,  # pinned by successor.pins("home")
        min_cohort=2,
        dynamic_roster=True,
        live_roster_rounds=True,
        learners_non_quorum=True,
        deadline_participation=True,
    )
    syncer = TrunkSyncer(
        transport=tr,
        states={0: st0},
        roster={},
        throughput={},
        bounds=Bounds("b-cold", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=SyncerConfig(block_size=64, value_bits=4),
        views=views,
        clock=lambda: now_box[0],
        holder="0",
    )
    assert syncer.quorum_owners == 0
    syncer.start(now_box[0])
    assert syncer._clocks[0].period_s == 312.0  # cold-start initial 24*9.25 + 90

    # 16 learners join dynamically; 15 submit with step_s=0.25s, 1 stays silent (missing != empty)
    for nid in range(10, 26):
        syncer.roster[nid] = Member(incarnation=1, weight=1.0, owner=False)
        syncer.throughput[nid] = ThroughputClass(max_tokens_per_step=32768, active_for_mass=True)
        syncer._live[nid] = (0.25, now_box[0])
    syncer._refresh_w_full()
    for nid in range(10, 25):
        env, pkts = _make_offer(
            fragment_id=0, version=0, node_id=nid, base_digest=st0.digest, views=views[0], seed=nid,
        )
        env = type(env)(**{**env.__dict__, "step_s": 0.25})
        for (_c, _k), b in pkts.items():
            if b:
                tr.blobs[cid_of(b)] = b
        assert syncer.intake(env, pkts, now=now_box[0] + 1.0) == "admitted"

    # At t+70s (well below cold-start 312s, above adapted 2*H*step_ema=65.8s), round 0 MUST close with all 15 offers!
    now_box[0] += 70.0
    recs = syncer.tick(now_box[0])
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    assert sum(1 for c in recs[0].contributors if c.disposition == "accepted") == 15
    assert syncer._clocks[0].period_s < 150.0


def test_fold_at_intake_local_spool_eliminates_redundant_fetch_blob_at_close():
    """When intake already streamed fresh/debt packet bytes, _StreamingPacketStore
    must spool them locally (O(1) RAM) so round close performs ZERO redundant
    fetch_blob RPCs against the relay, while remaining bit-identical."""
    views0 = {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=256,
            keys=("w_rda",), offsets=(0,), numels=(256,), shapes=((256,),),
            block_size=64, value_bits=4,
        )
    }
    pub0 = torch.zeros(256, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), views=views0)

    class _CountingTr(_Tr):
        def __init__(self):
            super().__init__()
            self.fetch_calls = 0

        def fetch_blob(self, cid: str) -> bytes:
            self.fetch_calls += 1
            return super().fetch_blob(cid)

    tr = _CountingTr()
    now_box = [100.0]
    roster = {n: Member(incarnation=1, weight=1.0, owner=True) for n in (1, 2, 3)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    syncer = TrunkSyncer(
        transport=tr,
        states={0: st0},
        roster=roster,
        throughput=tp,
        bounds=Bounds("b-spool", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=SyncerLoopConfig(
            H=4, step_s_init=1.0, quorum_owners=1, min_cohort=2, fold_at_intake=True,
        ),
        cfg=SyncerConfig(block_size=64, value_bits=4),
        views={0: views0},
        clock=lambda: now_box[0],
        holder="0",
    )
    syncer.start(now_box[0])
    for nid in (1, 2, 3):
        env, pkts = _make_offer(
            fragment_id=0, version=0, node_id=nid, base_digest=st0.digest, views=views0, seed=nid + 50,
        )
        for (_c, _k), b in pkts.items():
            if b:
                tr.blobs[cid_of(b)] = b
        assert syncer.intake(env, pkts, now=now_box[0] + 0.5) == "admitted"
    now_box[0] += 10.0
    recs = syncer.tick(now_box[0])
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    assert tr.fetch_calls == 0
