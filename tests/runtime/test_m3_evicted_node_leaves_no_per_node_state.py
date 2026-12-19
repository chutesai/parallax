"""A node that leaves the roster leaves no per-node row behind on the trunk home.

``TrunkSyncer.evict_node`` forgot the roster entry, the liveness row and the deadline
participation, but kept the node in the fragment-generation table (which is also written into
every checkpoint's meta payload), the pacing reports, the last-merged table of the cohort
rotation, the coverage first-seen table and three per-node tables of every fragment clock. On a
public fleet identities come and go without end, so each of those grew with every learner that
ever sent one offer.

Real syncer on the real relay home object; the learners are real offers through the relay.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_trunk_durable_takeover import _make_cluster, _make_offer, _views_for
from tests.runtime.test_trunk_skip_stale_pull import _LiveTransport

OWNERS = (1, 2)


def _fleet(tmp_path: Path, monkeypatch):
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    roster = {n: Member(incarnation=1, weight=1.0, owner=True) for n in OWNERS}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
        paged_ingest=True, max_cohort_per_round=8,
    )
    now = [100.0]
    st = FragmentSyncState.genesis(fid, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _LiveTransport(homes["r0"], run_id="run-sec-m3", holder_id=100)
    syncer = TrunkSyncer(transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                         bounds=Bounds("ssp", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg, cfg=cfg,
                         views={fid: views}, clock=lambda: now[0])
    syncer.start(now=now[0])
    return homes["r0"], syncer, now, fid, views, tp[1]


def _per_node_rows(syncer, fid, node: int) -> dict[str, bool]:
    clock = syncer._clocks[fid]
    return {
        "roster": node in syncer.roster,
        "throughput": node in syncer.throughput,
        "live": node in syncer._live,
        "heard": node in syncer._heard,
        "generations": any(k.split(":")[0] == str(node) for k in syncer._generations[fid]),
        "pacing_reports": node in syncer._pacing_reports,
        "last_merged_version": node in syncer._last_merged_version.get(fid, {}),
        "cov_added_at": node in syncer._cov_added_at,
        "transition_until": node in syncer._transition_until,
        "clock.reported": node in clock._reported,
        "clock.cadence": node in clock._cadence,
        "clock.node_last": node in clock._node_last,
        "clock.last_send": node in clock.last_send,
        "clock.excused": node in clock._excused,
    }


def test_a_learner_that_joined_merged_and_left_is_forgotten_everywhere(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views, capacity = _fleet(tmp_path, monkeypatch)
    run = syncer.transport.run_id
    left: list[int] = []
    for cycle in range(6):
        node = 100 + cycle
        # the learner is admitted (roster reload adds it), sends one offer, is merged
        roster = {n: Member(incarnation=1, weight=1.0, owner=True) for n in OWNERS}
        roster[node] = Member(incarnation=1, weight=1.0, owner=False)
        syncer.update_roster(roster, throughput={node: capacity}, replace=True)
        version, digest = syncer.state(fid).version, syncer.state(fid).digest
        for n in (*OWNERS, node):
            env, pkts = _make_offer(fragment_id=fid, version=version, node_id=n, incarnation=1, base_digest=digest,
                                    views=views, term=syncer.term, seed=1000 * cycle + n)
            if n == node:
                env = replace(env, fragment_generation=1 + cycle, offer_id=f"{env.offer_id}-g")
            assert home.submit_envelope(run, env, pkts)["accepted"] is True
        syncer.tick(now=now[0])
        now[0] += 60.0
        recs = syncer.tick(now=now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        assert node in {int(c.node_id) for c in recs[0].contributors if c.disposition == ACCEPTED}
        held = _per_node_rows(syncer, fid, node)
        assert held["generations"] and held["last_merged_version"] and held["live"], held
        # ... and leaves: the next roster reload no longer names it
        syncer.update_roster({n: Member(incarnation=1, weight=1.0, owner=True) for n in OWNERS}, replace=True)
        left.append(node)

    leaked = {node: sorted(k for k, v in _per_node_rows(syncer, fid, node).items() if v) for node in left}
    leaked = {node: rows for node, rows in leaked.items() if rows}
    assert not leaked, f"per-node rows kept for departed nodes: {leaked}"
    # the checkpoint meta payload carries the generation table: it names live members only
    meta = syncer._checkpoint_meta(syncer.state(fid))
    assert all(int(k.split(":")[0]) in OWNERS for k in meta["fragment_generations"]), meta["fragment_generations"]
    assert len(json.dumps(meta["fragment_generations"])) < 64
    # the members that stayed are untouched
    for n in OWNERS:
        rows = _per_node_rows(syncer, fid, n)
        assert rows["roster"] and rows["live"] and rows["last_merged_version"], rows


def test_eviction_is_idempotent_and_reports_what_it_forgot(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views, capacity = _fleet(tmp_path, monkeypatch)
    out = syncer.evict_node(424242)
    assert not any(out.values())
    assert syncer.metrics.get("trunk_node_evicted", 0) == 0
