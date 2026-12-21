"""What sealed ``sync_compact.period_s`` does when a run has ONE learner, and when it has two.

The hardware A/B of task an internal lane (a hardware run against a hardware run) has one learner. This file states, with the
REAL learner object, a real home loop and a real mirror PROCESS that composes (the harness of
test_bw_sync_compact_learner.py, without the rotation: the hardware runs do not seal coverage_spread), what
such a run can and cannot show:

1. ONE learner: every version of a fragment is made from that learner's own offer, so whenever a record
   waits, an offer of the learner waits for it, and ``_sync_due`` answers yes at once. The period defers no
   poll, no offer is skipped for being behind, no composed delta is asked for, and the learner installs the
   same versions at the same steps as without the key. A one-learner run measures nothing of the staleness.
2. TWO learners without the rotation: each offers at every boundary of its own, an offer of its own waits
   nearly all the time, and the period still defers nothing.
3. Only under the rotation (coverage_spread and a cohort cap) does a fragment wait for the learner's turn.
   The rotation has ceil(n / (0.75 x cap)) classes: at most 3 with two learners, 22 with sixteen at cap 1.
   How far behind the head a learner trains grows with that depth: the 21 classes of the launch profile
   need sixteen or more contributors; two machines can show the depth-3 case at most.

The test process plays the operator (it pushes the home's blobs to the mirror as the home's pusher does),
steps the simulated clock and reads results.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from tests.runtime.test_bw_sync_compact_learner import _Relay, _drive, _metrics
from tests.runtime.test_dist_mirrors import Tier, tier  # noqa: F401  (the fixture)


def _run(tier: Tier, *, n: int, period_s: float, max_chain: int, ticks: int = 400, rotation: bool = False,
         home_alone_s: float = 0.0):
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
    from mesh.runtime.trunk_syncer import dist
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner
    from mesh.runtime.trunk_syncer.merge import CLS_RDA, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, pub_digest
    from tests.runtime.test_trunk_live_rounds_hetero import _HubTransport, _make_view, _SimClock

    name = f"n{n}_p{int(period_s)}_{max_chain}_{int(rotation)}_{int(home_alone_s)}"
    url = tier.start(name, extra=["--compose"])
    follower = tier.follower([url], tier.publish_list([name]))
    pusher = tier.pusher(follower)
    clk, hub = _SimClock(10_000.0), _HubTransport()
    plain_publish = hub.publish

    def publish(record, blob):
        if blob:
            pusher.push(str(record.blob_cid), blob)
        return plain_publish(record, blob)

    hub.publish = publish
    numel, H, tokens = 4096, 8, 1024
    views = _make_view(numel)
    g = torch.Generator().manual_seed(21)
    pub0 = (torch.randn(numel, generator=g).sign() * (0.5 + torch.rand(numel, generator=g))).to(torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    ids = list(range(1, n + 1))
    roster = {i: Member(incarnation=1, weight=1.0, owner=False) for i in ids}
    tp = {i: ThroughputClass(max_tokens_per_step=tokens * 4, nominal_tokens_per_step=tokens, active_for_mass=True) for i in ids}
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=H, tau=2, slack_steps=H, min_cohort=1, quorum_owners=0, small_fleet_cohort=False,
        dynamic_roster=True, live_roster_rounds=True, allow_ownerless_dynamic_roster=True, step_s_init=1.0,
        weight_quality_exp=0.0, exact_publication=True, publication_zstd_level=3, max_cohort_per_round=1,
        fixed_round_clock_s=3.0, evict_silent_periods=100000, live_horizon_periods=100000.0,
        coverage_spread=bool(rotation),
    )
    cfg = SyncerConfig(H=H, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0,
                       min_cohort=1, weight_quality_exp=0.0, density_schedule="0:1.0", sensitive_density=1.0)
    home = TrunkSyncer(transport=hub, states={0: st0}, roster=roster, throughput=tp,
                       bounds=Bounds(bounds_id="real6-period", min_quorum_owners=0), run_epoch=0,
                       loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk, wall_clock=clk)
    home.start(clk())
    learners, params, transports = {}, {}, {}
    for i in ids:
        params[i] = {"w0": pub0.clone()}
        lcfg = LearnerConfig(
            H=H, tau=2, density_schedule=((0, 1.0),), sensitive_density=1.0, debt_density_ratio=0.0,
            anchor_windows=True, fold_on_install=True, schedule_by_version=True, poll_interval_s=0.0, poll_workers=1,
            rewarm_steps=0, run_epoch=0, block_size=32, csrda=CoupledSparseRDAConfig(), coverage_spread=bool(rotation),
            keep_blobs=8, sync_compact_max_chain=int(max_chain), sync_compact_period_s=float(period_s),
        )
        transports[i] = dist.MirrorBlobTransport(_Relay(hub), tier.fetcher(follower, i))
        learners[i] = TrunkLearner(
            fragments=[[TensorFragmentView("w0")]], params=params[i], node_id=i, incarnation=1, is_owner=False,
            cfg=lcfg, transport=transports[i], device=torch.device("cpu"), term=1,
            on_reset=lambda _fid, _views: None, clock=clk, wall_clock=clk,
        )
    # the home runs alone first (a run started with zero learners): its rounds close without an offer
    for _ in range(int(home_alone_s / 0.5)):
        home.tick(clk.advance(0.5))
    head_at_first_step = int(home.state(0).version)
    bump = torch.full((numel,), 2e-5)
    bump[::20] = 0.05
    # the second learner's steps fall half a step after the first's, so their boundaries interleave
    next_step = {i: clk() + 1.0 + 0.5 * (i - 1) for i in ids}
    steps = {i: 0 for i in ids}
    trained_on = {i: [] for i in ids}             # (step, installed version, head version) at every training step
    installs = {i: [] for i in ids}               # (step, version installed, versions it covered)
    first_offer_step: list[int] = []              # the step at which learner 1 first captured an offer
    for _ in range(ticks):
        now = clk.advance(0.5)
        for i in ids:
            lrn = learners[i]
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                before = int(lrn._slots[0].version)
                lrn.swap_installs(ready)
                after = int(lrn._slots[0].version)
                if after != before:
                    installs[i].append((steps[i], after, after - before))
            if now >= next_step[i] - 1e-9:
                next_step[i] += 1.0
                steps[i] += 1
                trained_on[i].append((steps[i], int(lrn._slots[0].version), int(home.state(0).version)))
                with torch.no_grad():
                    params[i]["w0"].copy_((params[i]["w0"].float() + bump).to(torch.bfloat16))
                lrn.on_step_completed(steps[i], tokens, step_s=1.0)
                if i == 1 and not first_offer_step and int(_metrics(lrn).get("offers_sent", 0)) + (1 if lrn._slots[0].pending is not None else 0) > 0:
                    first_offer_step.append(steps[i])
            lrn.process_once()
        home.tick(now)
    records = list(hub.records.get(0, []))
    rows = [(str(c.disposition), int(c.node_id)) for r, _b in records for c in r.contributors]
    lags = [head - have for i in ids for _s, have, head in trained_on[i]]
    out = {
        "learners": n, "period_s": period_s, "max_chain": max_chain, "rotation": bool(rotation),
        "classes_of_the_rotation": sorted({int(float(r.stats.get("cov.m", 1))) for r, _b in records}),
        "head": int(home.state(0).version), "updates": sum(1 for _r, b in records if b),
        "accepted": sum(1 for d, _n in rows if d == "accepted"),
        "stale": sum(1 for d, _n in rows if "stale" in d),
        "published_bytes": sum(len(b) for _r, b in records if b),
        "learner_blob_bytes": sum(int(t.dist_counters["bytes_from_mirrors"]) + int(t.dist_counters["bytes_from_relay"])
                                  + int(t.dist_fetcher.counters.get("compose_bytes", 0)) for t in transports.values()),
        "composed_installs": sum(int(_metrics(l).get("sync_compact_installs", 0)) for l in learners.values()),
        "composed_versions": sum(int(_metrics(l).get("sync_compact_versions", 0)) for l in learners.values()),
        "deferred_polls": sum(int(_metrics(l).get("sync_deferred_polls", 0)) for l in learners.values()),
        "behind_skips": sum(int(_metrics(l).get("sync_behind_skips", 0)) for l in learners.values()),
        "offers_sent": sum(int(_metrics(l).get("offers_sent", 0)) for l in learners.values()),
        "digest_mismatches": sum(int(_metrics(l).get("digest_mismatches", 0)) for l in learners.values()),
        "training_steps": len(lags),
        "steps_trained_behind_the_head": sum(1 for x in lags if x > 0),
        "mean_versions_behind_while_training": round(sum(lags) / max(1, len(lags)), 4),
        "max_versions_behind_while_training": max(lags) if lags else 0,
        "installs_of_learner_1": installs[1],
        "head_at_the_learners_first_step": head_at_first_step,
        "noop_versions": sum(1 for r, b in records if not b),
        "first_offer_captured_at_step": first_offer_step[0] if first_offer_step else None,
    }
    clk.advance(max(1.0, float(period_s)) + 1.0)
    for i in ids:
        _drive(learners[i], clk, 4 * out["head"] + 40)
        assert int(learners[i]._slots[0].version) == out["head"], (i, learners[i]._slots[0].version)
        assert torch.equal(learners[i]._slots[0].pub.view(torch.int16), home.state(0).pub.reshape(-1).view(torch.int16))
    return out


def _write(name: str, doc: dict) -> None:
    out = os.environ.get("SYNC_PERIOD_OUT")
    if out:
        path = Path(out)
        prev = json.loads(path.read_text()) if path.exists() else {}
        prev[name] = doc
        path.write_text(json.dumps(prev, indent=1, sort_keys=True) + "\n")


def test_with_one_learner_the_period_defers_nothing_and_installs_are_what_they_are_without_the_key(tier: Tier):
    every = _run(tier, n=1, period_s=0.0, max_chain=0)
    turn = _run(tier, n=1, period_s=1260.0, max_chain=64)
    _write("one_learner", {"every_version": every, "with_period": turn})
    assert every["updates"] >= 12 and every["stale"] == 0 and turn["stale"] == 0
    assert turn["deferred_polls"] == 0 and turn["behind_skips"] == 0 and turn["composed_installs"] == 0, turn
    # the same versions installed at the same steps, the same offers accepted, the same bytes published
    assert turn["installs_of_learner_1"] == every["installs_of_learner_1"]
    for key in ("head", "updates", "accepted", "offers_sent", "published_bytes", "steps_trained_behind_the_head",
                "mean_versions_behind_while_training"):
        assert turn[key] == every[key], (key, every[key], turn[key])


def test_with_two_learners_and_no_rotation_the_period_still_defers_nothing(tier: Tier):
    # Without the rotation every learner offers on the fragment at every boundary of its own, so an offer of
    # its own waits for a record nearly all the time and the fragment is always due.
    every = _run(tier, n=2, period_s=0.0, max_chain=0)
    turn = _run(tier, n=2, period_s=1260.0, max_chain=64)
    _write("two_learners_no_rotation", {"every_version": every, "with_period": turn})
    for run in (every, turn):
        assert run["updates"] >= 12 and run["digest_mismatches"] == 0, run
    assert turn["deferred_polls"] == 0 and turn["composed_installs"] == 0, turn
    assert turn["installs_of_learner_1"] == every["installs_of_learner_1"]


def test_the_period_makes_learners_train_behind_the_head_only_under_the_rotation_and_by_its_depth(tier: Tier):
    # The rotation (coverage_spread, cohort cap 1) has ceil(n / 0.75) classes: 3 with two learners, 22 with
    # sixteen. Only there does a fragment wait for the learner's turn, and how far behind the head a learner
    # then trains grows with the number of classes: what a two-learner run can show is the depth-3 case.
    out = {}
    for n in (2, 16):
        every = _run(tier, n=n, period_s=0.0, max_chain=0, rotation=True, ticks=600)
        turn = _run(tier, n=n, period_s=1260.0, max_chain=64, rotation=True, ticks=600)
        out[n] = (every, turn)
        _write(f"rotation_{n}_learners", {"every_version": every, "with_period": turn})
        assert every["deferred_polls"] == 0 and every["digest_mismatches"] == 0 and turn["digest_mismatches"] == 0
        assert turn["deferred_polls"] > 0, turn
        assert turn["mean_versions_behind_while_training"] > every["mean_versions_behind_while_training"], (every, turn)
    assert max(out[2][1]["classes_of_the_rotation"]) <= 3 and max(out[16][1]["classes_of_the_rotation"]) >= 16, out
    assert out[16][1]["mean_versions_behind_while_training"] > 2 * out[2][1]["mean_versions_behind_while_training"], out


def test_noop_versions_published_before_the_learner_starts_do_not_hold_its_first_offer_back(tier: Tier):
    # a hardware run (hardware, 2026-12-17): the homes of a run started with zero learners close their rounds
    # without an offer and publish a no-op version each time. A learner that starts then is behind from its
    # first poll with no offer of its own waiting. Under the period it left the no-op versions where they
    # were and built no offer on a fragment it knew to be behind: it reached the head, and offered for the
    # first time, only when its window of H steps was nearly full and then the period had passed (26 minutes
    # after its first step on the hardware, against 5 without the key). A no-op version has no blob: nothing
    # is saved by leaving it. With the fix a chain without a blob is installed as without the key, and the
    # learner's first offer and its accepted offers are those of a run without the key.
    every = _run(tier, n=1, period_s=0.0, max_chain=0, home_alone_s=30.0)
    turn = _run(tier, n=1, period_s=60.0, max_chain=64, home_alone_s=30.0)
    _write("one_learner_after_noop_versions", {"every_version": every, "with_period": turn})
    assert every["head_at_the_learners_first_step"] >= 2 and turn["head_at_the_learners_first_step"] >= 2
    assert every["deferred_polls"] == 0 and every["first_offer_captured_at_step"] <= 10, every
    assert turn["first_offer_captured_at_step"] == every["first_offer_captured_at_step"], (every, turn)
    assert turn["accepted"] == every["accepted"] and turn["updates"] == every["updates"], (every, turn)
    assert turn["behind_skips"] == 0 and turn["installs_of_learner_1"] == every["installs_of_learner_1"], turn
