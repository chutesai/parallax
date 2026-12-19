"""Tests for dynamic live-roster rounds, constant-in-N quorum, live W_full,
and mixed-hardware 3x slow-class P1 partial-window admission without slowing fast nodes."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest
import torch

from mesh.control import trunk_authority as ta_ctrl
from mesh.runtime import legacy_trunk_binding as ltb
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner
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
    replay,
)
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, Envelope, LanePacket, cid_of


class _SimClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _HubTransport:
    """In-memory relay hub supporting both TrunkSyncer and TrunkLearner transports."""

    def __init__(self) -> None:
        self.term = 1
        self.seq = 0
        self.genesis: dict[int, str] = {}
        self.envelopes: list[tuple[int, Envelope, dict]] = []
        self.records: dict[int, list[tuple]] = {}
        self.checkpoints: dict[int, list[tuple]] = {}
        self.packets_by_offer: dict[tuple[str, str], tuple[bytes, bytes]] = {}

    def register_genesis(self, genesis):
        self.genesis.update({int(k): str(v) for k, v in genesis.items()})

    def lease(self, fragment_ids, *, genesis=None, token=None):
        if genesis:
            self.register_genesis(genesis)
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 600.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 600.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        return True

    def send(self, env: Envelope, packets: dict) -> None:
        self.seq += 1
        self.envelopes.append((self.seq, env, dict(packets)))
        for lane in env.lanes:
            self.packets_by_offer[(env.offer_id, lane.cls)] = (
                packets[(lane.cls, "fresh")],
                packets.get((lane.cls, "debt"), b""),
            )

    def pull_envelopes(self, fragment_ids, since_seq):
        fset = set(int(f) for f in fragment_ids)
        return [
            (seq, env, pkts)
            for seq, env, pkts in self.envelopes
            if int(env.fragment_id) in fset and int(seq) > int(since_seq)
        ]

    def publish(self, record, blob):
        self.records.setdefault(int(record.fragment_id), []).append((record, blob))
        return {"accepted": True, "reason": "accepted"}

    def poll_records(self, fragment_id: int, since_version: int, *, max_records: int = 0):
        out = [
            (r, b)
            for r, b in self.records.get(int(fragment_id), [])
            if int(r.version) > int(since_version)
        ]
        return out[:max_records] if max_records > 0 else out

    def head(self, fragment_id: int):
        recs = self.records.get(int(fragment_id), [])
        if recs:
            r = recs[-1][0]
            return (int(r.version), str(r.digest))
        return (0, self.genesis.get(int(fragment_id), ""))

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.setdefault(int(ckpt.fragment_id), []).append((ckpt, payloads))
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
    node_id: int,
    version: int,
    base_digest: str,
    view: FragmentClassView,
    delta: torch.Tensor,
    c_steps: int = 8,
    c_tokens: int = 8192,
    incarnation: int = 1,
    step_s: float = 1.0,
    term: int = 1,
) -> tuple[Envelope, dict[tuple[str, str], bytes]]:
    d = delta.detach().float().reshape(-1)
    g_norm = float(torch.linalg.vector_norm(d).item())
    unit = d / g_norm if (view.is_unit_domain and g_norm > 0.0) else d
    fresh = encode_class_packets(
        [unit], view, density=1.0, box_id=node_id, boundary_index=version + 1, applied_seq=version,
    )
    lane = LanePacket(
        cls=CLS_RDA, g_norm=g_norm, e_norm=0.0,
        fresh_cid=cid_of(fresh), debt_cid="", fresh_bytes=len(fresh), debt_bytes=0,
    )
    env = Envelope(
        run_epoch=0, term=term, fragment_id=0, version=version, node_id=node_id,
        incarnation=incarnation, offer_id=f"off-n{node_id}-v{version}-i{incarnation}",
        c_tokens=c_tokens, c_steps=c_steps, base_digest=base_digest,
        lanes=(lane,), step_s=step_s, density=1.0,
    )
    return env, {(CLS_RDA, "fresh"): fresh}


def test_live_roster_early_close_and_live_w_full_with_departed_nodes():
    """Closes limits 7.7 & 7.9: when 4 of 10 learners depart silently, the 6
    surviving live learners trigger early closes AND compute mass=1.0 from
    live learners (with bit-exact replay)."""
    clk = _SimClock(1000.0)
    hub = _HubTransport()
    views = _make_view(64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)

    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, 11)}
    tp = {i: ThroughputClass(max_tokens_per_step=1024, nominal_tokens_per_step=1024, active_for_mass=True) for i in range(1, 11)}

    loop_cfg = SyncerLoopConfig(
        fragments=1,
        H=4,
        tau=1,
        slack_steps=4,
        min_cohort=3,
        quorum_owners=1,
        small_fleet_cohort=True,
        dynamic_roster=True,
        live_roster_rounds=True,
        evict_silent_periods=0.0,  # Keep them in static roster to prove live_roster_rounds works even BEFORE eviction!
        live_horizon_periods=1.5,
        close_budget="period+20",
        step_s_init=1.0,
        deadline_participation=True,
        weight_quality_exp=0.0,
    )
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=3, weight_quality_exp=0.0)
    syncer = TrunkSyncer(
        transport=hub,
        states={0: st0},
        roster=roster,
        throughput=tp,
        bounds=Bounds(bounds_id="test-live", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=cfg,
        views={0: views},
        clock=clk,
    )
    syncer.start(clk())
    ckpt0, ckpt0_payloads = hub.checkpoints[0][0]

    # Round 1: only learners 1..6 ever send (7..10 died silently). Advance past live horizon
    # so 7..10 age out of _live_roster.
    for n in range(1, 7):
        env, pkts = _make_offer(
            node_id=n, version=0, base_digest=st0.digest, view=views[CLS_RDA],
            delta=torch.full((64,), 0.05), c_steps=4, c_tokens=4096, step_s=1.0,
        )
        hub.send(env, pkts)
    # Close round 1 at period
    recs1 = syncer.tick(clk.advance(25.0))
    assert len(recs1) == 1 and recs1[0].kind == KIND_UPDATE

    # Advance past live_horizon (1.5 * 24s = 36s since t=1000) while 1..6 keep participating
    # Round 2: 1..6 submit quickly at t+5s (well before period_s=24s)
    clk.advance(16.0)
    for n in range(1, 7):
        env, pkts = _make_offer(
            node_id=n, version=1, base_digest=st0.digest, view=views[CLS_RDA],
            delta=torch.full((64,), 0.05), c_steps=4, c_tokens=4096, step_s=1.0,
        )
        hub.send(env, pkts)
    recs2 = syncer.tick(clk.advance(1.0))
    # Round 2 closes EARLY (waited ~17s < period_s ~24s) even though 7..10 never sent!
    assert len(recs2) == 1 and recs2[0].kind == KIND_UPDATE
    assert recs2[0].stats["close_early"] == 1.0
    # Mass is computed from the 6 LIVE learners (mass == 1.0, NOT 0.6)!
    assert recs2[0].stats["rda.mass"] == pytest.approx(1.0, abs=1e-6)
    assert recs2[0].stats["w_full"] == pytest.approx(6 * 4096.0, abs=1e-3)

    # Replay from checkpoint 0 reproduces exact state bit-for-bit!
    replayed = replay(
        ckpt0, ckpt0_payloads, [r for r, _ in hub.records[0]], hub.packets_by_offer,
        cfg=cfg, bounds=Bounds(bounds_id="test-live", min_quorum_owners=1), views=views,
    )
    assert replayed.version == st0.version
    assert replayed.digest == st0.digest


def test_constant_quorum_independent_of_fleet_size():
    """Quorum never grows above min_cohort (3) as fleet grows from 1 to 1,000 learners."""
    clk = _SimClock(1000.0)
    hub = _HubTransport()
    views = _make_view(32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=3, quorum_owners=1,
        small_fleet_cohort=True, dynamic_roster=True, live_roster_rounds=True,
        close_budget="10", step_s_init=1.0,
    )
    syncer = TrunkSyncer(
        transport=hub, states={0: st0}, roster={}, throughput={},
        bounds=Bounds(bounds_id="test-q", min_quorum_owners=1),
        run_epoch=0, loop_cfg=loop_cfg,
        cfg=SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=3),
        views={0: views}, clock=clk,
    )
    syncer.start(clk())
    for n_learners, expected_q in [(1, 1), (2, 1), (4, 2), (6, 3), (64, 3), (1000, 3)]:
        roster = {i: Member(incarnation=1, weight=1.0, owner=False) for i in range(1, n_learners + 1)}
        tp = {i: ThroughputClass(max_tokens_per_step=1024, active_for_mass=True) for i in range(1, n_learners + 1)}
        syncer.update_roster(roster, throughput=tp, replace=True)
        for i in range(1, n_learners + 1):
            syncer._live[i] = (1.0, clk())
        syncer._clocks[0].abandon()
        syncer._rounds[0] = None
        syncer._open_round(0, clk())
        assert syncer._cohort_minimum(0) == expected_q


def test_mixed_hardware_3x_slower_class_admitted_without_slowing_fast_class():
    """Closes limit 7.8: with 4 fast learners (step=1.0s) and 2 slow learners 3x slower
    (step=3.0s) running real TrunkLearner + TrunkSyncer with P1 partial windows and
    2x-median cap:
      * the 3x slower class gets >= 80% of its trained tokens admitted (token-weighted),
      * the fast class round cadence is NOT slowed down (median round <= 1.25x fast period)."""
    clk = _SimClock(10_000.0)
    hub = _HubTransport()
    numel = 64
    H = 8
    tokens_per_step = 1024
    views = _make_view(numel)
    pub0 = torch.zeros(numel, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, views)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=d0, views=views)

    fast_ids = [1, 2, 3, 4]
    slow_ids = [5, 6]
    all_ids = fast_ids + slow_ids
    step_times = {n: 1.0 for n in fast_ids}
    step_times.update({n: 3.0 for n in slow_ids})  # 3x slower hardware class!

    roster = {n: Member(incarnation=1, weight=1.0, owner=(n == 1)) for n in all_ids}
    tp = {n: ThroughputClass(max_tokens_per_step=tokens_per_step * 4, nominal_tokens_per_step=tokens_per_step, active_for_mass=True) for n in all_ids}

    loop_cfg = SyncerLoopConfig(
        fragments=1,
        H=H,
        tau=2,
        slack_steps=H,
        min_cohort=3,
        quorum_owners=1,
        small_fleet_cohort=True,
        dynamic_roster=True,
        live_roster_rounds=True,
        p1_partial=True,
        anchored_due=True,
        slow_cap=2.0,
        close_budget="period+2.0",
        step_s_init=1.0,
        deadline_participation=True,
        weight_quality_exp=0.0,
    )
    cfg = SyncerConfig(
        H=H, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0,
        min_cohort=3, weight_quality_exp=0.0, density_schedule="0:1.0", sensitive_density=1.0,
    )
    syncer = TrunkSyncer(
        transport=hub,
        states={0: st0},
        roster=roster,
        throughput=tp,
        bounds=Bounds(bounds_id="test-hetero", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=cfg,
        views={0: views},
        clock=clk,
        wall_clock=clk,
    )
    syncer.start(clk())

    # Build real TrunkLearners for every fast and slow node
    learners: dict[int, TrunkLearner] = {}
    params_by_node: dict[int, dict[str, torch.Tensor]] = {}
    for n in all_ids:
        p_tensor = pub0.clone()
        params_by_node[n] = {"w0": p_tensor}
        lcfg = LearnerConfig(
            H=H,
            tau=2,
            density_schedule=((0, 1.0),),
            sensitive_density=1.0,
            debt_density_ratio=0.0,
            anchor_windows=True,
            fold_on_install=True,
            schedule_by_version=True,
            p1_partial=True,
            p1_margin_s=0.5,
            p1_phase_jitter=False,
            poll_interval_s=0.0,
            poll_workers=1,
            rewarm_steps=0,
            run_epoch=0,
            block_size=32,
            csrda=CoupledSparseRDAConfig(),
        )
        lrn = TrunkLearner(
            fragments=[[TensorFragmentView("w0")]],
            params=params_by_node[n],
            node_id=n,
            incarnation=1,
            is_owner=False,
            cfg=lcfg,
            transport=hub,
            device=torch.device("cpu"),
            term=1,
            on_reset=lambda _fid, _views: None,
            clock=clk,
            wall_clock=clk,
        )
        learners[n] = lrn

    # Simulate 120 seconds in 0.5s ticks with fast nodes stepping every 1.0s and slow nodes every 3.0s
    next_step_at = {n: clk() + step_times[n] for n in all_ids}
    step_counts = {n: 0 for n in all_ids}
    round_times: list[float] = []
    last_round_t = clk()

    # Track tokens produced by slow nodes AFTER version 1 (once p1.close_wall is stamped)
    slow_tokens_produced_steady = 0
    slow_tokens_admitted_steady = 0
    steady_started = False

    for _ in range(240):  # 120 seconds total -> ~10+ rounds at fast period (~10s)
        now = clk.advance(0.5)
        for n in all_ids:
            lrn = learners[n]
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                lrn.swap_installs(ready)
            if now >= next_step_at[n] - 1e-9:
                next_step_at[n] += step_times[n]
                step_counts[n] += 1
                # Deterministic local training update on trunk parameter
                with torch.no_grad():
                    params_by_node[n]["w0"].add_(0.01)
                lrn.on_step_completed(step_counts[n], tokens_per_step, step_s=step_times[n])
                if steady_started and n in slow_ids:
                    slow_tokens_produced_steady += tokens_per_step
            lrn.process_once()
        recs = syncer.tick(now)
        for rec in recs:
            if rec.kind == KIND_UPDATE:
                round_times.append(now - last_round_t)
                last_round_t = now
                if steady_started:
                    for c in rec.accepted():
                        if c.node_id in slow_ids:
                            slow_tokens_admitted_steady += int(c.c_tokens)
                if rec.version >= 2 and not steady_started:
                    steady_started = True

    assert len(round_times) >= 6, f"expected >= 6 rounds, got {len(round_times)}"
    steady_rounds = round_times[2:]
    med_round = statistics.median(steady_rounds)
    fast_nominal_period = H * 1.0 + 2.0  # 10.0 s
    admitted_share = slow_tokens_admitted_steady / max(1, slow_tokens_produced_steady)
    print(
        f"HETERO_3X_PROOF rounds={len(round_times)} median_round_s={med_round:.2f} "
        f"fast_nominal_s={fast_nominal_period:.2f} slow_admitted_share={admitted_share:.4f} "
        f"({slow_tokens_admitted_steady}/{slow_tokens_produced_steady})"
    )
    # Fast class NOT slowed down (stays near fast nominal period, well below 2x cap!)
    assert med_round <= fast_nominal_period * 1.25, f"fast class slowed down: median={med_round:.2f}s vs nominal={fast_nominal_period:.2f}s"
    # 3x slower class gets most (>= 80%) of its steady-state tokens admitted!
    assert admitted_share >= 0.80, (
        f"3x slower class admitted share too low: {admitted_share:.2%} "
        f"({slow_tokens_admitted_steady}/{slow_tokens_produced_steady})"
    )


def test_p1_partial_wired_in_policy_and_fine3_templates():
    policy = ta_ctrl.lambda_profile_policy(
        run_id="run-p1-check",
        relays=["127.0.0.1:9001"],
        p1_partial=True,
    )
    assert policy["p1_partial"] is True
    lcfg = ltb.learner_config_from_policy(policy)
    assert lcfg.p1_partial is True

    root = Path(__file__).resolve().parents[2]
    for tmpl_name in ("fine3_p20_e96_k10_f7168.json", "fine3_p2_e8_k2_d128_cpu.json"):
        doc = json.loads((root / "ops/launch/fine3/templates" / tmpl_name).read_text())
        assert not doc["legacy_trunk_home"].get("p1_partial", False), f"{tmpl_name} should keep p1_partial opt-in"
