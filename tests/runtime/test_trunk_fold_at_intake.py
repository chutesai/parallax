"""Tests for fold-at-intake streaming accumulator, O(1) home memory independent of N,
bit-exact order-independent merge & replay, bounded SeenLedger (7.11), and compact stats (7.10)."""
from __future__ import annotations

import random

import pytest
import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import SeenLedger, ThroughputClass
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    CLS_RDA,
    FragmentClassView,
    IncrementalClassAccumulator,
    SyncerConfig,
    encode_class_packets,
    merge_class,
)
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerLoopConfig,
    TrunkSyncer,
    pub_digest,
    replay,
)
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, Envelope, LanePacket, cid_of


class _Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _MemHub:
    def __init__(self) -> None:
        self.term = 1
        self.seq = 0
        self.envelopes: list[tuple[int, Envelope, dict]] = []
        self.records: list[tuple] = []
        self.checkpoints: list[tuple] = []
        self.packets_by_offer: dict[tuple[str, str], tuple[bytes, bytes]] = {}

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 600.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 600.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        return True

    def submit(self, env: Envelope, packets: dict) -> None:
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
        self.records.append((record, blob))
        return {"accepted": True, "reason": "accepted"}

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.append((ckpt, payloads))
        return {"accepted": True, "replicas": 2}

    def retain_until(self, fragment_id, version):
        return {"accepted": True}


def _two_class_views(n_rda: int = 128, n_avg: int = 64) -> dict[str, FragmentClassView]:
    total = n_rda + n_avg
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=total,
            keys=("w_rda",), offsets=(0,), numels=(n_rda,), shapes=((n_rda,),),
            block_size=32, value_bits=4,
        ),
        CLS_AVG: FragmentClassView(
            fragment_id=0, cls=CLS_AVG, numel=total,
            keys=("w_avg",), offsets=(n_rda,), numels=(n_avg,), shapes=((n_avg,),),
            block_size=32, value_bits=4,
        ),
    }


def _build_offer(
    *,
    node_id: int,
    version: int,
    base_digest: str,
    views: dict[str, FragmentClassView],
    seed: int,
    c_steps: int = 4,
    c_tokens: int = 4096,
    incarnation: int = 1,
    with_debt: bool = True,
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
        debt = b""
        e_norm = 0.0
        if with_debt:
            raw_e = torch.randn(v.class_numel, generator=gen) * 0.005
            e_norm = float(torch.linalg.vector_norm(raw_e).item())
            debt = encode_class_packets(
                [raw_e], v, density=0.25, box_id=node_id, boundary_index=version + 1,
                semantic="debt", applied_seq=version,
            )
        lanes.append(
            LanePacket(
                cls=cls, g_norm=g_norm, e_norm=e_norm,
                fresh_cid=cid_of(fresh), debt_cid=cid_of(debt) if debt else "",
                fresh_bytes=len(fresh), debt_bytes=len(debt),
            )
        )
        pkts[(cls, "fresh")] = fresh
        if debt:
            pkts[(cls, "debt")] = debt
    env = Envelope(
        run_epoch=0, term=1, fragment_id=0, version=version, node_id=node_id,
        incarnation=incarnation, offer_id=f"off-n{node_id}-i{incarnation}-v{version}-{seed}",
        c_tokens=c_tokens, c_steps=c_steps, base_digest=base_digest,
        lanes=tuple(lanes), step_s=1.0, density=0.5,
    )
    return env, pkts


def test_fold_at_intake_holds_zero_packets_and_matches_replay_on_shuffled_order():
    """Fold-at-intake retains ZERO packet bytes in memory, produces bit-identical
    merged digest regardless of arrival order, and passes full replay()."""
    views = _two_class_views(128, 64)
    total = 192
    pub0 = torch.zeros(total, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, views)
    N = 32
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, N + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=2048, nominal_tokens_per_step=1024, active_for_mass=True) for i in range(1, N + 1)}

    offers = [
        _build_offer(
            node_id=i, version=0, base_digest=d0, views=views, seed=1000 + i,
            c_steps=4, c_tokens=1024 * (1 + (i % 4)), with_debt=True,
        )
        for i in range(1, N + 1)
    ]

    # Run 1: fold_at_intake=True with SHUFFLED arrival order
    shuffled = list(offers)
    random.Random(42).shuffle(shuffled)
    clk1 = _Clock(1000.0)
    hub1 = _MemHub()
    st1 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    cfg = SyncerConfig(H=4, block_size=32, memory_mode="candidate", debt_lane=True, debt_density_ratio=0.25, min_cohort=3, weight_quality_exp=0.0)
    loop1 = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=3, quorum_owners=1,
        small_fleet_cohort=True, dynamic_roster=True, live_roster_rounds=True,
        fold_at_intake=True, close_budget="10", step_s_init=1.0, weight_quality_exp=0.0,
    )
    s1 = TrunkSyncer(
        transport=hub1, states={0: st1}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds(bounds_id="test-fold", min_quorum_owners=1),
        run_epoch=0, loop_cfg=loop1, cfg=cfg, views={0: views}, clock=clk1,
    )
    s1.start(clk1())
    ckpt0, ckpt0_payloads = hub1.checkpoints[0]
    for env, pkts in shuffled:
        hub1.submit(env, pkts)
    # Ingest before close and verify ZERO packet bytes are held in rnd.admitted!
    s1.tick(clk1.advance(1.0))
    rnd = s1._rounds[0]
    assert rnd is not None and len(rnd.admitted) == N
    held_packet_bytes = sum(
        len(f) + len(d)
        for adm in rnd.admitted.values()
        for f, d in adm.packets.values()
    )
    assert held_packet_bytes == 0, f"fold_at_intake must hold 0 packet bytes, held {held_packet_bytes}"
    assert rnd.accumulator is not None and rnd.accumulator.memory_bytes() > 0

    recs1 = s1.tick(clk1.advance(15.0))
    assert len(recs1) == 1 and recs1[0].kind == KIND_UPDATE
    assert recs1[0].stats.get("fold_at_intake") == 1.0

    # Run 2: fold_at_intake=True with REVERSE arrival order -> exact bit-for-bit same digest & blob_cid!
    clk2 = _Clock(1000.0)
    hub2 = _MemHub()
    st2 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    s2 = TrunkSyncer(
        transport=hub2, states={0: st2}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds(bounds_id="test-fold", min_quorum_owners=1),
        run_epoch=0, loop_cfg=loop1, cfg=cfg, views={0: views}, clock=clk2,
    )
    s2.start(clk2())
    for env, pkts in reversed(offers):
        hub2.submit(env, pkts)
    recs2 = s2.tick(clk2.advance(16.0))
    assert len(recs2) == 1 and recs2[0].kind == KIND_UPDATE
    assert recs1[0].digest == recs2[0].digest
    assert recs1[0].blob_cid == recs2[0].blob_cid
    assert torch.equal(st1.pub, st2.pub)

    # Replay from checkpoint 0 reproduces st1 BIT-FOR-BIT!
    replayed = replay(
        ckpt0, ckpt0_payloads, [r for r, _ in hub1.records], hub1.packets_by_offer,
        cfg=cfg, bounds=Bounds(bounds_id="test-fold", min_quorum_owners=1), views=views,
    )
    assert replayed.digest == st1.digest
    assert torch.equal(replayed.pub, st1.pub)


def test_fold_at_intake_incarnation_eviction_rebuilds_cleanly():
    """If an already-folded offer is evicted mid-round by a newer incarnation,
    the round marks the accumulator dirty and rebuilds exact state from retained packets."""
    views = _two_class_views(64, 32)
    pub0 = torch.zeros(96, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, views)
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 2)) for i in (1, 2, 3)}
    tp = {i: ThroughputClass(max_tokens_per_step=2048, nominal_tokens_per_step=1024, active_for_mass=True) for i in (1, 2, 3)}

    clk = _Clock(1000.0)
    hub = _MemHub()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    cfg = SyncerConfig(H=4, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1,
        small_fleet_cohort=True, dynamic_roster=True, live_roster_rounds=True,
        fold_at_intake=True, close_budget="10", step_s_init=1.0, weight_quality_exp=0.0,
    )
    syncer = TrunkSyncer(
        transport=hub, states={0: st}, roster=roster, throughput=tp,
        bounds=Bounds(bounds_id="test-evict", min_quorum_owners=1),
        run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk,
    )
    syncer.start(clk())
    ckpt0, ckpt0_payloads = hub.checkpoints[0]

    for nid in (1, 2, 3):
        env, pkts = _build_offer(node_id=nid, version=0, base_digest=d0, views=views, seed=200 + nid, with_debt=False)
        hub.submit(env, pkts)
    syncer.tick(clk.advance(1.0))

    # Node 3 restarts with incarnation=2 and submits a new offer -> evicts incarnation 1!
    env3_v2, pkts3_v2 = _build_offer(
        node_id=3, version=0, base_digest=d0, views=views, seed=999, incarnation=2, with_debt=False,
    )
    hub.submit(env3_v2, pkts3_v2)
    recs = syncer.tick(clk.advance(15.0))
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    accepted = {(c.node_id, c.incarnation) for c in recs[0].accepted()}
    assert accepted == {(1, 1), (2, 1), (3, 2)}

    # Replay must match bit-for-bit!
    replayed = replay(
        ckpt0, ckpt0_payloads, [r for r, _ in hub.records], hub.packets_by_offer,
        cfg=cfg, bounds=Bounds(bounds_id="test-evict", min_quorum_owners=1), views=views,
    )
    assert replayed.digest == st.digest


def test_seen_ledger_bounded_offer_pruning_and_compact_stats():
    """Closes 7.10 & 7.11: SeenLedger bounds offer_ids across many versions while
    still rejecting open-round duplicates, and compact_record_stats + max_retained_records
    bound memory and record size in O(1)."""
    ledger = SeenLedger(max_offers=50)
    lane = LanePacket(cls=CLS_RDA, g_norm=1.0, e_norm=0.0, fresh_cid="c1", debt_cid="", fresh_bytes=1, debt_bytes=0)
    for v in range(20):
        for n in range(10):
            env = Envelope(
                run_epoch=0, term=1, fragment_id=0, version=v, node_id=n,
                incarnation=1, offer_id=f"o-v{v}-n{n}", c_tokens=100, c_steps=1,
                base_digest="d", lanes=(lane,),
            )
            ledger.add(env)
        ledger.forget_slots_below(0, v)
    # Offer set never grows unboundedly
    assert len(ledger.offers) <= 50
    # Current version offer is still tracked as seen
    assert ledger.has_offer("o-v19-n0")

    # Compact record stats + max_retained_records on TrunkSyncer
    views = _two_class_views(64, 32)
    pub0 = torch.zeros(96, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, views)
    N = 40
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, N + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=2048, nominal_tokens_per_step=1024, active_for_mass=True) for i in range(1, N + 1)}
    clk = _Clock(1000.0)
    hub = _MemHub()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1,
        small_fleet_cohort=True, dynamic_roster=True, live_roster_rounds=True,
        fold_at_intake=True, compact_record_stats=True, max_retained_records=4, max_seen_offers=200,
        close_budget="5", step_s_init=1.0, weight_quality_exp=0.0,
    )
    cfg = SyncerConfig(H=4, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    syncer = TrunkSyncer(
        transport=hub, states={0: st}, roster=roster, throughput=tp,
        bounds=Bounds(bounds_id="test-bounded", min_quorum_owners=1),
        run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk,
    )
    syncer.start(clk())
    for r_idx in range(8):
        for nid in (1, 2, 3):
            env, pkts = _build_offer(node_id=nid, version=st.version, base_digest=st.digest, views=views, seed=500 + r_idx * 10 + nid, with_debt=False)
            hub.submit(env, pkts)
        recs = syncer.tick(clk.advance(6.0))
        assert len(recs) == 1
        # No O(N) deadline_state.<node>.* explosion in record.stats!
        assert not any(k.startswith("deadline_state.") for k in recs[0].stats)
        assert not any(k.startswith("deadline_timely.") for k in recs[0].stats)
    assert len(syncer.records(0)) <= 4
    assert len(syncer._seen.offers) <= 200
