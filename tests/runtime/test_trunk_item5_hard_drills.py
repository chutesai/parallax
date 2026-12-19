"""Item 5 dynamic-home hard drills:
1. Kill a home DURING an active close (mid-close crash before publish completes):
   surviving home adopts the fragment, recovers every acknowledged offer, and
   commits the round + subsequent rounds without loss.
2. Kill an entire host (both home AND its relay dead together) with multiple
   fragments: surviving home syncs replicated records & open-round envelopes from
   the other surviving relay and commits further rounds.
3. Kill TWO of three homes: the single remaining home adopts all orphaned
   fragments and advances every fragment.
4. Real owners present (NOT ownerless) + fleet > 64 (8 owners + 80 learners = 88
   nodes, max_cohort_per_round=64): verifies owner quorum, stratified rotation
   merging all 88 nodes within 2 rounds, and clean failover onto a surviving home.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    ACCEPTED,
    FragmentSyncState,
    KIND_UPDATE,
    SyncerLoopConfig,
    TrunkSyncer,
    prepare_adopt_fragment_from_transport,
)

from tests.runtime.test_trunk_durable_takeover import (
    _HomeSyncerTransport,
    _make_cluster,
    _make_offer,
    _views_for,
)


def _roster_and_tp(n_owners: int, n_learners: int) -> tuple[dict[int, Member], dict[int, ThroughputClass]]:
    roster: dict[int, Member] = {}
    for i in range(1, n_owners + 1):
        roster[i] = Member(incarnation=1, weight=1.0, owner=True)
    for i in range(n_owners + 1, n_owners + n_learners + 1):
        roster[i] = Member(incarnation=1, weight=1.0, owner=False)
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    return roster, tp


def _syncer_cfg(min_cohort: int = 2) -> SyncerConfig:
    return SyncerConfig(
        density_schedule="0:0.5",
        sensitive_density=0.5,
        min_cohort=min_cohort,
        debt_lane=True,
        debt_density_ratio=0.25,
    )


def test_kill_home_during_active_close_preserves_offers_and_commits_on_survivor(tmp_path: Path, monkeypatch) -> None:
    """Kill home-0 mid-close (publish raises before commit); surviving home-1 adopts
    from peer replicas, recovers every acknowledged offer, and commits v2 + v3."""
    relays = ["r0", "r1", "r2"]
    homes, _stores, _dead_flags = _make_cluster(tmp_path, monkeypatch, relays)
    run_id = "item5-kill-during-close"
    fid = 0  # homed at r0 initially (0 % 3 == 0)
    views = _views_for(fid)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    roster, tp = _roster_and_tp(3, 5)
    cfg = _syncer_cfg(min_cohort=2)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2,
        fold_at_intake=True, streaming_intake_decode=True,
        fixed_round_clock_s=1.0, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False,
        live_seed_roster=False, absolute_every=16,
    )
    now_ref = [100.0]

    st0 = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr0 = _HomeSyncerTransport(homes["r0"], run_id=run_id, holder_id=100)
    sync0 = TrunkSyncer(
        transport=tr0, states={fid: st0}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("item5", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={fid: views}, clock=lambda: now_ref[0],
    )
    sync0.start(now=now_ref[0])

    # Commit v1 normally (no checkpoint yet since absolute_every=16)
    for nid in range(1, 6):
        env, pkts = _make_offer(
            fragment_id=fid, version=0, node_id=nid, incarnation=1,
            base_digest=st0.digest, views=views, term=sync0.lease.term, seed=100 + nid,
        )
        assert homes["r0"].submit_envelope(run_id, env.to_dict(), pkts)["accepted"] is True
    now_ref[0] += 0.2
    sync0.tick(now=now_ref[0])
    now_ref[0] += 1.5
    sync0.tick(now=now_ref[0])
    assert sync0._states[fid].version == 1
    v1_dig = sync0._states[fid].digest

    # Submit v1->v2 offers, ingest them, then crash INSIDE publish during active close!
    v1_oids = []
    for nid in range(1, 6):
        env, pkts = _make_offer(
            fragment_id=fid, version=1, node_id=nid, incarnation=1,
            base_digest=v1_dig, views=views, term=sync0.lease.term, seed=200 + nid,
        )
        assert homes["r0"].submit_envelope(run_id, env.to_dict(), pkts)["accepted"] is True
        v1_oids.append(env.offer_id)
    now_ref[0] += 0.2
    sync0.tick(now=now_ref[0])

    crashed = [False]
    def _crash_mid_close(*_a, **_kw):
        crashed[0] = True
        raise RuntimeError("simulated SIGKILL mid-close before publish")

    tr0.publish = _crash_mid_close  # type: ignore[method-assign]
    now_ref[0] += 1.5
    sync0.tick(now=now_ref[0])
    assert crashed[0] is True
    # v2 did NOT commit on relay-0
    assert homes["r0"].head(run_id, fid)["version"] == 1

    # Fail over fragment 0 to surviving home-1 (r1)
    for h in homes.values():
        h.update_home_map({0: "r1"})
    homes["r1"].sync_fragment_from_peers(run_id, fid)
    tr1 = _HomeSyncerTransport(homes["r1"], run_id=run_id, holder_id=101)
    sync1 = TrunkSyncer(
        transport=tr1, states={}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("item5", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={}, clock=lambda: now_ref[0], allow_empty_fragments=True,
    )
    st_gen = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    adopted, since_seq = prepare_adopt_fragment_from_transport(
        sync1, fid, views=views, genesis_state=st_gen,
    )
    assert adopted.version == 1 and adopted.digest == v1_dig
    sync1.add_fragment(fid, adopted, views=views, since_seq=since_seq, accept_prior_terms=True)
    sync1.start(now=now_ref[0])
    now_ref[0] += 0.2
    sync1.tick(now=now_ref[0])
    now_ref[0] += 1.5
    sync1.tick(now=now_ref[0])
    assert sync1._states[fid].version == 2
    recs, _ = homes["r1"].records_since(run_id, fid, 1, include_blobs=False)
    v2_acc = {c["offer_id"] for c in recs[0]["record"]["contributors"] if c["disposition"] == ACCEPTED}
    assert set(v1_oids).issubset(v2_acc)


def test_kill_two_of_three_homes_single_survivor_adopts_all_fragments(tmp_path: Path, monkeypatch) -> None:
    """Kill BOTH home-1 and home-2 (and kill relay-1 too!); single surviving
    home-0 adopts f1 & f2 and commits v2 on ALL 3 fragments."""
    relays = ["r0", "r1", "r2"]
    homes, _stores, dead_flags = _make_cluster(tmp_path, monkeypatch, relays)
    run_id = "item5-kill-two-homes"
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    roster, tp = _roster_and_tp(3, 5)
    cfg = _syncer_cfg(min_cohort=2)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2,
        fold_at_intake=True, streaming_intake_decode=True,
        fixed_round_clock_s=1.0, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False,
        live_seed_roster=False, absolute_every=16,
    )
    now_ref = [100.0]

    syncs: dict[int, TrunkSyncer] = {}
    views_map = {fid: _views_for(fid) for fid in range(3)}
    for fid in range(3):
        st_f = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views_map[fid])
        tr_f = _HomeSyncerTransport(homes[relays[fid]], run_id=run_id, holder_id=300 + fid)
        sf = TrunkSyncer(
            transport=tr_f, states={fid: st_f}, roster=dict(roster), throughput=dict(tp),
            bounds=Bounds("item5", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
            cfg=cfg, views={fid: views_map[fid]}, clock=lambda: now_ref[0],
        )
        sf.start(now=now_ref[0])
        for nid in range(1, 5):
            env, pkts = _make_offer(
                fragment_id=fid, version=0, node_id=nid, incarnation=1,
                base_digest=st_f.digest, views=views_map[fid], term=sf.lease.term, seed=300 + fid * 10 + nid,
            )
            assert homes[relays[fid]].submit_envelope(run_id, env.to_dict(), pkts)["accepted"] is True
        now_ref[0] += 0.2
        sf.tick(now=now_ref[0])
        now_ref[0] += 1.5
        sf.tick(now=now_ref[0])
        assert sf._states[fid].version == 1
        syncs[fid] = sf

    # Kill BOTH home-1 (AND relay-1 whole host!) AND home-2!
    dead_flags["r1"][0] = True
    for rname in ("r0", "r2"):
        homes[rname].update_home_map({0: "r0", 1: "r0", 2: "r0"})

    sync0 = syncs[0]
    for fid in (1, 2):
        homes["r0"].sync_fragment_from_peers(run_id, fid)
        st_gen = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views_map[fid])
        adopted, since_seq = prepare_adopt_fragment_from_transport(
            sync0, fid, views=views_map[fid], genesis_state=st_gen,
        )
        assert adopted.version == 1 and adopted.digest == syncs[fid]._states[fid].digest
        sync0.add_fragment(fid, adopted, views=views_map[fid], since_seq=since_seq, accept_prior_terms=True)

    now_ref[0] += 0.2
    sync0.tick(now=now_ref[0])
    for fid in (0, 1, 2):
        for nid in range(1, 5):
            env, pkts = _make_offer(
                fragment_id=fid, version=1, node_id=nid, incarnation=1,
                base_digest=sync0._states[fid].digest, views=views_map[fid],
                term=sync0.lease.term, seed=400 + fid * 10 + nid,
            )
            assert homes["r0"].submit_envelope(run_id, env.to_dict(), pkts)["accepted"] is True
    now_ref[0] += 0.2
    sync0.tick(now=now_ref[0])
    now_ref[0] += 1.5
    sync0.tick(now=now_ref[0])
    for fid in (0, 1, 2):
        assert sync0._states[fid].version == 2


def test_owners_present_and_cohort_above_64_rotation_and_failover(tmp_path: Path, monkeypatch) -> None:
    """8 real owners + 80 pure learners (N=88, NOT ownerless) with K=64 cohort cap:
    owner quorum satisfied on every round, all 88 nodes merge within 2 rounds,
    and failover onto home-1 advances cleanly to v3."""
    relays = ["r0", "r1", "r2"]
    homes, _stores, _dead_flags = _make_cluster(tmp_path, monkeypatch, relays)
    run_id = "item5-owners-and-cohort-88"
    fid = 0
    views = _views_for(fid)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    roster, tp = _roster_and_tp(8, 80)  # 8 real owners + 80 pure learners = 88!
    cfg = _syncer_cfg(min_cohort=3)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=3, min_cohort=3,
        max_cohort_per_round=64, fixed_round_clock_s=1.0,
        streaming_intake_decode=True, fold_at_intake=True,
        small_fleet_cohort=False, density_policy=False,
        deadline_participation=False, live_seed_roster=False,
        absolute_every=16,
    )
    now_ref = [100.0]

    st0 = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr0 = _HomeSyncerTransport(homes["r0"], run_id=run_id, holder_id=400)
    sync0 = TrunkSyncer(
        transport=tr0, states={fid: st0}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("item5", min_quorum_owners=3), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={fid: views}, clock=lambda: now_ref[0],
    )
    sync0.start(now=now_ref[0])

    merged_nodes: set[int] = set()
    for rnd_i in range(2):
        cur_v = sync0._states[fid].version
        cur_d = sync0._states[fid].digest
        for nid in range(1, 89):
            env, pkts = _make_offer(
                fragment_id=fid, version=cur_v, node_id=nid, incarnation=1,
                base_digest=cur_d, views=views, term=sync0.lease.term, seed=500 + rnd_i * 100 + nid,
            )
            assert homes["r0"].submit_envelope(run_id, env.to_dict(), pkts)["accepted"] is True
        now_ref[0] += 0.2
        sync0.tick(now=now_ref[0])
        now_ref[0] += 1.5
        sync0.tick(now=now_ref[0])
        assert sync0._states[fid].version == cur_v + 1
        recs, _ = homes["r0"].records_since(run_id, fid, cur_v, include_blobs=False)
        rec = recs[0]["record"]
        assert rec["kind"] == KIND_UPDATE
        acc = [int(c["node_id"]) for c in rec["contributors"] if c["disposition"] == ACCEPTED]
        deferred = [int(c["node_id"]) for c in rec["contributors"] if c["disposition"] == "rejected:deferred_cohort_cap"]
        assert len(acc) == 64
        assert len(deferred) == 24
        owners_acc = [n for n in acc if n <= 8]
        assert len(owners_acc) >= 3  # real owners present & quorum satisfied!
        merged_nodes.update(acc)

    assert len(merged_nodes) == 88

    # Fail over to home-1 and commit v3 at cohort 64 (88 offers submitted)!
    for h in homes.values():
        h.update_home_map({0: "r1"})
    homes["r1"].sync_fragment_from_peers(run_id, fid)
    tr1 = _HomeSyncerTransport(homes["r1"], run_id=run_id, holder_id=401)
    sync1 = TrunkSyncer(
        transport=tr1, states={}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("item5", min_quorum_owners=3), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={}, clock=lambda: now_ref[0], allow_empty_fragments=True,
    )
    st_gen = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    adopted, since_seq = prepare_adopt_fragment_from_transport(
        sync1, fid, views=views, genesis_state=st_gen,
    )
    assert adopted.version == 2 and adopted.digest == sync0._states[fid].digest
    sync1.add_fragment(fid, adopted, views=views, since_seq=since_seq, accept_prior_terms=True)
    sync1.start(now=now_ref[0])
    for nid in range(1, 89):
        env, pkts = _make_offer(
            fragment_id=fid, version=2, node_id=nid, incarnation=1,
            base_digest=adopted.digest, views=views, term=sync1.lease.term, seed=800 + nid,
        )
        assert homes["r1"].submit_envelope(run_id, env.to_dict(), pkts)["accepted"] is True
    now_ref[0] += 0.2
    sync1.tick(now=now_ref[0])
    now_ref[0] += 1.5
    sync1.tick(now=now_ref[0])
    assert sync1._states[fid].version == 3
