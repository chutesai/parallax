"""Sealed fragment-coverage schedule (TRUNK_COVERAGE.md).

  1. The schedule spreads 256 and 1,000 learners evenly over 24 fragments from
     any join pattern (all at once, staggered, half the fleet joining late in
     one burst): stated bounds on per-round cohorts, per-fragment totals,
     per-learner turns and fleet upload. Rounds are grouped in rotations of M
     rounds salted with the digest of the rotation's first version.
  2. The step-clocked sweep it replaces puts every learner that joined on the
     same step on ONE fragment (the starvation that was measured).
  3. Unsealed behaviour is unchanged: the sweep is the old formula, no new
     config key, env var or record stat appears, and the learner gate is off.
  4. On the real home: an offer outside its learner's turn is never merged
     (``rejected:not_scheduled``), a learner that offers every round gains
     nothing, the home stamps the next strata count in every record, and the
     independent oracle stays exact with every acknowledged offer reconciled.
  5. A sealed ``initial_round_window_s`` opens round 1 on that window instead
     of H * step_s_init; default unchanged.
  6. The real learner's gate follows the strata count stamped for its version.
"""
from __future__ import annotations

import statistics
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import trunk_authority as TA
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.learner import (
    COVERAGE_MAX_OFFERS_PER_STEP,
    SyntheticLearner,
    sweep_due_fragments,
)
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import coverage as COV, successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    ACCEPTED,
    FragmentSyncState,
    KIND_UPDATE,
    SyncerLoopConfig,
    TrunkSyncer,
)
from ops.a1 import genesis_manifest as gm
from scripts import trunk_independent_oracle as IO

N_FRAGMENTS = 24
CAP_K = 64
SEED = 0          # the run epoch


def _join_round(pattern: str, index: int, n: int) -> int:
    """The round at which learner ``index`` of ``n`` joins."""
    if pattern == "all_at_once":
        return 0
    if pattern == "staggered":
        return (index * 24) // n                 # spread evenly over the first 24 rounds
    if pattern == "late_burst_50pct":
        return 0 if index < n // 2 else 30       # half the fleet arrives together at round 30
    raise AssertionError(pattern)


def _simulate(n: int, pattern: str, rounds: int = 160):
    """Fleet model: every fragment closes one round per tick. A fragment runs
    rotations of ``M`` rounds salted with the "digest" of the rotation's first
    version; a learner is eligible in a rotation only if it had joined before
    the rotation started (or there is one stratum); each eligible learner
    offers exactly to the round it is scheduled for, always in the same
    arrival order (the worst case); the home admits the first 7/8 of the cap
    in arrival order, fills the reserve least-recently-merged first, and
    sizes the next rotation from the learners that took part plus the ones
    that joined meanwhile."""
    node_ids = [1000003 * (i + 1) % 2147483647 for i in range(n)]
    joins = [_join_round(pattern, i, n) for i in range(n)]
    rot = {p: {"m": 1, "start": 0, "salt": f"genesis-{p}", "took_part": set()} for p in range(N_FRAGMENTS)}
    arrivals: list[list[int]] = []               # [round][fragment]
    strata_log: list[list[int]] = []
    merged_rounds: dict[tuple[int, int], list[int]] = {}
    offers_per_round: list[int] = []
    last_merged: dict[tuple[int, int], int] = {}
    direct_cap = CAP_K - CAP_K // 8
    for r in range(rounds):
        present = [nid for nid, j in zip(node_ids, joins) if j <= r]
        row, sent = [], 0
        strata_log.append([rot[p]["m"] for p in range(N_FRAGMENTS)])
        for p in range(N_FRAGMENTS):
            st = rot[p]
            eligible = [nid for nid, j in zip(node_ids, joins)
                        if j <= r and (st["m"] == 1 or j < st["start"] or st["start"] == 0 and j == 0)]
            due = [nid for nid in eligible if COV.scheduled(st["salt"], p, r, nid, st["m"])]
            sent += len(due)
            st["took_part"].update(due)
            reserve = sorted(due[direct_cap:], key=lambda nid: (last_merged.get((nid, p), -1), nid))
            for nid in due[:direct_cap] + reserve[:CAP_K - direct_cap]:
                merged_rounds.setdefault((nid, p), []).append(r)
                last_merged[(nid, p)] = r
            row.append(len(due))
            if not COV.rotation_continues(st["m"], st["start"], r + 1):
                joined = len(present) - len(eligible) if st["m"] > 1 else 0
                m_next = COV.next_rotation_strata(st["m"], len(st["took_part"]) + joined, CAP_K, roster_n=len(present),
                                                  first_plan=(st["start"] == 0))
                rot[p] = {"m": m_next, "start": r + 1, "salt": f"digest-{p}-{r + 1}", "took_part": set()}
        arrivals.append(row)
        offers_per_round.append(sent)
    return node_ids, joins, arrivals, strata_log, merged_rounds, offers_per_round


@pytest.mark.parametrize("n", [256, 1000])
@pytest.mark.parametrize("pattern", ["all_at_once", "staggered", "late_burst_50pct"])
def test_schedule_covers_every_fragment_evenly_from_any_join_pattern(n: int, pattern: str):
    node_ids, joins, arrivals, strata_log, merged_rounds, offers_per_round = _simulate(n, pattern)
    full = COV.strata_for_fleet(n, CAP_K)        # 6 at 256 learners, 21 at 1,000
    settle = max(joins) + 2 * full + 2           # everyone has been through one whole rotation
    window = range(settle, len(arrivals))
    target = n / full                            # learners per round per fragment: about 3/4 of the cap
    assert 0.65 * CAP_K <= target <= 0.75 * CAP_K
    assert {m for r in window for m in strata_log[r]} == {full}      # the strata count is steady

    # (a) every fragment gets a cohort in EVERY round, and it is near the target: within +-60%
    #     over thousands of rounds (a hash class of N / M learners has a standard deviation of
    #     about sqrt(N / M), 14% here, and every rotation draws new classes); 95% within +-30%.
    cohorts = [arrivals[r][p] for r in window for p in range(N_FRAGMENTS)]
    assert min(cohorts) >= 0.4 * target, (min(cohorts), target)
    assert max(cohorts) <= 1.6 * target, (max(cohorts), target)
    inside = sum(1 for c in cohorts if 0.7 * target <= c <= 1.3 * target)
    assert inside >= 0.95 * len(cohorts), (inside, len(cohorts))
    over_cap = sum(1 for c in cohorts if c > CAP_K)
    assert over_cap <= 0.02 * len(cohorts), (over_cap, len(cohorts))       # a class rarely exceeds the cap
    assert abs(statistics.mean(cohorts) - target) <= 0.02 * target

    # (b) fragments are served evenly: total offers per fragment within +-6% of the mean.
    per_fragment = [sum(arrivals[r][p] for r in window) for p in range(N_FRAGMENTS)]
    mean = statistics.mean(per_fragment)
    assert max(per_fragment) <= 1.06 * mean and min(per_fragment) >= 0.94 * mean, per_fragment

    # (c) at any single moment the offering learners are spread over all 24 fragments:
    #     in each round the busiest fragment has at most 3x the quietest one's offers.
    for r in window:
        assert max(arrivals[r]) <= 3.0 * min(arrivals[r]), (r, arrivals[r])

    # (d) fleet upload is bounded by the cap, not by the fleet size: at most 0.85 x K per fragment round.
    assert max(offers_per_round[r] for r in window) <= 0.85 * CAP_K * N_FRAGMENTS

    # (e) every learner is merged on every fragment, and its turns are never further apart than
    #     two rotations (it has exactly one turn per rotation; a class above the cap defers a few).
    for nid in node_ids:
        for p in range(N_FRAGMENTS):
            turns = [r for r in merged_rounds.get((nid, p), []) if r >= settle - full]
            assert turns, f"learner {nid} never merged on fragment {p}"
            gaps = [b - a for a, b in zip(turns, turns[1:])]
            assert max(gaps) <= 3 * full, (nid, p, max(gaps), full)

    # (f) no learner gets more than its share: merges per learner within +-12% of the mean.
    per_learner = [
        sum(1 for p in range(N_FRAGMENTS) for r in merged_rounds.get((nid, p), []) if r >= settle)
        for nid in node_ids
    ]
    lmean = statistics.mean(per_learner)
    assert max(per_learner) <= 1.12 * lmean and min(per_learner) >= 0.88 * lmean, (min(per_learner), lmean, max(per_learner))


def test_late_burst_waits_for_the_next_rotation_and_never_stampedes():
    """Half of 1,000 learners join in one round. They are not eligible in the
    rotations already running (their salt predates them), so no round is
    overrun; each fragment's next rotation is sized for the whole fleet."""
    _ids, _joins, arrivals, strata_log, _merged, _sent = _simulate(1000, "late_burst_50pct")
    assert set(strata_log[29]) == {11}                    # 500 learners: ceil(500 / 48)
    assert max(max(row) for row in arrivals[25:]) <= 1.65 * (500 / 11)     # never more than a normal class
    assert set(strata_log[30 + 11 + 1]) == {21}           # one rotation later: ceil(1000 / 48)
    assert min(min(row) for row in arrivals[30 + 2 * 11:]) >= 0.4 * (1000 / 21)


def test_step_clocked_sweep_piles_a_lockstep_fleet_onto_one_fragment():
    """What the schedule replaces: every learner that joined on the same step
    is due on the SAME single fragment, from the highest index down."""
    frag_ids = list(range(N_FRAGMENTS))
    seen = []
    for step in range(1, 25):
        due = sweep_due_fragments(step, frag_ids, 24)
        assert len(due) == 1                              # the whole lockstep fleet is here
        seen.append(due[0])
    assert seen == list(range(23, -1, -1))


def test_unsealed_behaviour_is_unchanged():
    # the synthetic sweep is the formula that was inline before
    frag_ids = list(range(N_FRAGMENTS))
    for H in (4, 24, 48):
        for step in range(1, 200):
            old = [fid for idx, fid in enumerate(frag_ids) if (step + idx) % H == 0]
            assert sweep_due_fragments(step, frag_ids, H) == old
    # no key, env var or config field appears unless sealed
    cfg = SyncerLoopConfig()
    assert cfg.coverage_spread is False and cfg.initial_round_window_s == 0.0 and cfg.coverage_min_strata == 0
    assert not {"coverage_spread", "initial_round_window_s", "coverage_min_strata"} & set(cfg.to_dict())
    base_ro = {"trunk_authority": "legacy_home",
               "legacy_trunk_home": {"v": 1, "run_id": "r-coverage", "relays": ["127.0.0.1:10001"]}}
    TA.validate(base_ro)
    assert TA.sealed_scale_env(base_ro) == {}
    assert TA.verify_env_against_sealed_policy(base_ro, {"MESH_TRUNK_COVERAGE_SPREAD": "1"}) != []
    assert LearnerConfig().coverage_spread is False
    assert LearnerConfig.from_env().coverage_spread is False
    # selected: validated, exported, and refused without a cohort cap
    sealed = {"trunk_authority": "legacy_home",
              "legacy_trunk_home": {"v": 1, "run_id": "r-coverage", "relays": ["127.0.0.1:10001"],
                                    "max_cohort_per_round": 64, "coverage_spread": True,
                                    "coverage_min_strata": 8, "initial_round_window_s": "20.0"}}
    TA.validate(sealed)
    env = TA.sealed_scale_env(sealed)
    assert env["MESH_TRUNK_COVERAGE_SPREAD"] == "1" and float(env["MESH_TRUNK_INITIAL_ROUND_WINDOW_S"]) == 20.0
    assert env["MESH_TRUNK_COVERAGE_MIN_STRATA"] == "8"
    assert SyncerLoopConfig.from_env({**env}).coverage_min_strata == 8
    with pytest.raises(Exception):
        TA.validate({"trunk_authority": "legacy_home",
                     "legacy_trunk_home": {"v": 1, "run_id": "r-coverage", "relays": ["127.0.0.1:10001"],
                                           "max_cohort_per_round": 64, "coverage_min_strata": 8}})
    with pytest.raises(ValueError):
        SyncerLoopConfig(max_cohort_per_round=64, coverage_min_strata=8)
    assert TA.verify_env_against_sealed_policy(sealed, env) == []
    assert SyncerLoopConfig.from_env({**env}).coverage_spread is True
    bad = {"trunk_authority": "legacy_home",
           "legacy_trunk_home": {"v": 1, "run_id": "r-coverage", "relays": ["127.0.0.1:10001"],
                                 "coverage_spread": True}}
    with pytest.raises(Exception):
        TA.validate(bad)
    with pytest.raises(ValueError):
        SyncerLoopConfig(coverage_spread=True)
    assert {"MESH_TRUNK_COVERAGE_SPREAD", "MESH_TRUNK_INITIAL_ROUND_WINDOW_S", "MESH_TRUNK_COVERAGE_MIN_STRATA"}.isdisjoint(
        successor.pins("home", profile="eight-bee-successor-v4"))


def test_controller_bounds():
    assert COV.strata_for_fleet(256, 64) == 6 and COV.strata_for_fleet(1000, 64) == 21
    assert COV.strata_for_fleet(48, 64) == 1 and COV.strata_for_fleet(0, 64) == 1
    assert COV.next_rotation_strata(1, 252, 64, roster_n=252) == 6      # the genesis round sizes the fleet at once
    assert COV.next_rotation_strata(6, 256, 64) == 6 and COV.next_rotation_strata(6, 240, 64) == 5
    assert COV.next_rotation_strata(16, 0, 64) == 12                    # a silent rotation gives up a quarter at most
    assert COV.next_rotation_strata(6, 2000, 64, roster_n=1000) == 21   # never above what the roster can fill
    assert COV.next_rotation_strata(3, 10, 0) == 1
    # learners that cannot keep up: 64 took part in a one-round rotation, 32 of them late -> ask each for less
    assert COV.next_rotation_strata(1, 64, 64, roster_n=64, late=32) == 2
    assert COV.next_rotation_strata(2, 64, 64, roster_n=64, late=32) == 3
    assert COV.next_rotation_strata(4, 64, 64, roster_n=64, late=8) == 4        # 12.5% late: hold
    assert COV.next_rotation_strata(4, 64, 64, roster_n=64, late=1) == 3        # nearly nobody late: come down
    assert COV.next_rotation_strata(8, 64, 64, roster_n=64, late=40) == 4       # at most twice the head count's answer
    assert COV.next_rotation_strata(12, 256, 64, roster_n=256, late=120) == 12  # (measured: one fragment had reached 26)
    assert COV.next_rotation_strata(4, 64, 64, roster_n=64, late=40, floor=4) == 4
    assert COV.next_rotation_strata(21, 1000, 64, roster_n=1000, late=0) == 21  # the head count holds it up
    # the sealed bound on a learner's offers per round: at least this many strata, unless the fleet is too small
    assert COV.next_rotation_strata(1, 60, 64, roster_n=64, floor=4) == 4
    assert COV.next_rotation_strata(1, 16, 64, roster_n=16, floor=4) == 2       # 16 learners: 8 a round at most
    assert COV.next_rotation_strata(1, 3, 64, roster_n=3, floor=12) == 1        # a tiny fleet is never starved
    assert COV.next_rotation_strata(21, 1000, 64, roster_n=1000, floor=8) == 21
    # the plan that follows the genesis rotation also counts the admitted roster: two offers in the genesis
    # round of a fleet of 1,024 is not a fleet of two (measured: that run never left one stratum)
    assert COV.next_rotation_strata(1, 2, 64, roster_n=1024, first_plan=True) == 22
    assert COV.next_rotation_strata(1, 2, 64, roster_n=1024) == 1
    assert COV.genesis_strata(0) == 1 and COV.genesis_strata(8) == 8
    # a rotation cut short on a thin round is re-planned from the head count, without the three-quarters rule
    assert COV.next_rotation_strata(6, 12, 64, roster_n=252, replan=True) == 1
    assert COV.next_rotation_strata(6, 12, 64, roster_n=252) == 4
    for m in (2, 3, 7, 16):                                              # each learner exactly once per rotation
        for nid in (5, 77, 2147480000):
            for p in (0, 23):
                assert sum(COV.scheduled("salt", p, v, nid, m) for v in range(100, 100 + m)) == 1
    # the salt moves a learner's class from one rotation to the next
    classes = {COV.coverage_class(f"digest-{i}", 3, 12345, 16) for i in range(64)}
    assert len(classes) >= 12
    # stamps: unstamped or malformed means one stratum starting at that version
    assert COV.plan_from_stats({"cov.m": 6.0, "cov.rot": 10.0}, 12) == (6, 10)
    assert COV.plan_from_stats({}, 12) == (1, 12) and COV.plan_from_stats(None, 12) == (1, 12)
    assert COV.plan_from_stats({"cov.m": 6.0, "cov.rot": 10.0}, 16) == (1, 16)      # past the rotation's end
    assert COV.rotation_continues(6, 10, 15) and not COV.rotation_continues(6, 10, 16)


class _Transport:
    def __init__(self, records):
        self.blobs: dict[str, bytes] = {}
        self._records = records

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return 1

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
        return []

    def fetch_blob(self, cid: str) -> bytes:
        return self.blobs[cid]

    def publish(self, rec, blob):
        self._records.append(rec)

    def put_checkpoint(self, ckpt, payloads):
        pass

    def retain_until(self, fragment_id, version):
        pass


def _home(tmp_path: Path, *, n: int, run_id: str, **loop_overrides):
    gen_dir = tmp_path / "gen"
    write_synthetic_genesis(gen_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=run_id, run_epoch=0,
                            n_fragments=24, H=4, router_family=True, seed=777)
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    fid = next(f for f, lay in sorted(layouts.items()) if "rda" in lay.classes and "avg" in lay.classes)
    manifest = gm.load_manifest(gen_dir)
    views = gm.class_views_of(manifest, fid, block_size=4096, value_bits=4)
    st0 = FragmentSyncState.genesis(fid, gm.load_pub(manifest, fid, verify=True), classes=sorted(views),
                                    digest=gm.manifest_digests(manifest)[fid], views=views)
    roster = {nid: Member(incarnation=1, weight=1.0, owner=(nid <= 4)) for nid in range(1, n + 1)}
    tp = {nid: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for nid in range(1, n + 1)}
    pins = dict(successor.pins("home", profile="eight-bee-successor-v4"))
    cfg = dc_replace(SyncerConfig.from_env(pins), min_cohort=2)
    loop_kwargs = dict(
        H=4, tau=1, quorum_owners=1, min_cohort=2, learner_weight=1.0, weight_quality_exp=0.0,
        fold_at_intake=True, live_roster_rounds=True, small_fleet_cohort=False, density_policy=True,
        deadline_participation=False, live_seed_roster=False, absolute_every=16,
    )
    loop_kwargs.update(loop_overrides)
    records: list = []
    tr = _Transport(records)
    now_ref = [100.0]
    syncer = TrunkSyncer(transport=tr, states={fid: st0}, roster=roster, throughput=tp,
                         bounds=Bounds("coverage-test", min_quorum_owners=1), run_epoch=0,
                         loop_cfg=SyncerLoopConfig(**loop_kwargs), cfg=cfg, views={fid: views},
                         clock=lambda: now_ref[0])
    syncer.start(now=now_ref[0])
    for nid in range(1, n + 1):
        syncer._live[nid] = (0.5, now_ref[0])
    return SimpleNamespace(syncer=syncer, tr=tr, records=records, now=now_ref, fid=fid, lay=layouts[fid],
                           gen_dir=gen_dir, run_id=run_id)


def _offer(h, nid: int, step: int, submissions: list, acked: list, *, base: tuple[int, str] | None = None) -> str:
    from mesh.runtime.trunk_syncer.wire import cid_of
    syncer = h.syncer
    cur_v, cur_dig = base if base is not None else (syncer.state(h.fid).version, syncer.state(h.fid).digest)
    built = build_trunk_offer(seed=777, participant_id=f"{nid:064x}", node_id=nid, incarnation=1, step=step,
                              layout=h.lay, run_epoch=0, term=syncer.term, version=cur_v, base_digest=cur_dig,
                              steps_in_window=4, tokens_in_window=4 * 8192, density=0.125,
                              debt_density_ratio=0.25, step_s=0.5)
    meta = dict(built.metadata)
    meta.update({"term": syncer.term, "base_digest": cur_dig, "c_steps": 4, "c_tokens": 4 * 8192,
                 "step_s": 0.5, "debt_density_ratio": 0.25, "is_owner": nid <= 4})
    submissions.append(meta)
    acked.append(meta)
    for (_c, _k), raw in built.packets.items():
        if raw:
            h.tr.blobs[cid_of(raw)] = raw
    return syncer.intake(built.envelope, built.packets, now=h.now[0])


def test_home_enforces_schedule_and_oracle_stays_exact(tmp_path: Path):
    N = 256
    h = _home(tmp_path, n=N, run_id="e" * 32, max_cohort_per_round=CAP_K, fixed_round_clock_s=20.0,
              streaming_intake_decode=True, coverage_spread=True)
    syncer, fid = h.syncer, h.fid
    submissions: list = []
    acked: list = []
    hostile = 200                                  # offers on every round, whatever the schedule says
    joiner = 300                                   # admitted while the first rotation is running
    merged: dict[int, list[int]] = {nid: [] for nid in list(range(1, N + 1)) + [joiner]}
    hostile_turns = 0
    plans = []
    not_scheduled_rounds = 0
    joiner_refused = 0
    for rnd_idx in range(13):
        version = syncer.state(fid).version
        rnd = syncer._rounds[fid]
        strata, start, salt = rnd.cov_m, rnd.cov_rot, rnd.cov_salt
        plans.append((strata, start))
        if rnd_idx == 0:
            assert (strata, start) == (1, 0)
        else:
            assert (strata, start) == COV.plan_from_stats(h.records[-1].stats, version)
            assert salt == next(str(r.digest) for r in h.records if int(r.version) == start)
        if rnd_idx == 3:
            syncer.update_roster(
                {joiner: Member(incarnation=1, weight=1.0, owner=False)},
                throughput={joiner: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192)},
            )
        due = [nid for nid in range(1, N + 1) if nid <= 4 or COV.scheduled(salt, fid, version, nid, strata)]
        hostile_due = hostile in due
        hostile_turns += int(hostile_due and rnd_idx > 0)
        senders = set(due) | {hostile} | ({joiner} if rnd_idx >= 3 else set())
        # scheduled learners arrive in ascending order (worst case for arrival-order selection)
        for nid in sorted(senders):
            disp = _offer(h, nid, rnd_idx * 4 + 4, submissions, acked)
            assert disp in ("admitted", "standby"), (nid, disp)
        h.now[0] += 20.5
        recs = syncer.tick(now=h.now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        rec = recs[0]
        accepted = {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED}
        refused = {int(c.node_id) for c in rec.contributors if c.disposition == "rejected:not_scheduled"}
        assert accepted - {joiner} <= set(due), "an offer outside its learner's turn was merged"
        assert len(accepted) <= CAP_K
        assert refused - {joiner} == (set() if hostile_due else {hostile})
        not_scheduled_rounds += int(not hostile_due)
        joiner_refused += int(joiner in refused)
        assert rec.stats["cov.m_round"] == float(strata) and rec.stats["cov.rot_round"] == float(start)
        if rnd_idx > 0:
            assert 25 <= len(accepted) <= 64, (rnd_idx, len(accepted))
        for nid in accepted:
            merged[nid].append(int(rec.version))
    # the genesis round called everybody (one stratum); its record sized the fleet, ceil(252 / 48) = 6,
    # and two rotations of six rounds followed, each salted with the digest of its first version
    assert plans == [(1, 0)] + [(6, 1)] * 6 + [(6, 7)] * 6
    # piling on bought nothing: merged once per rotation, like everyone else
    assert len([v for v in merged[hostile] if v > 1]) == hostile_turns == 2
    counts = [len([v for v in merged[nid] if v > 1]) for nid in range(5, N + 1)]
    assert set(counts) == {2}, sorted(set(counts))
    # the learner admitted during the first rotation was refused in all four of its remaining rounds
    # (whatever its hash class) and had exactly one turn in the second, whose salt it could not know
    assert joiner_refused == 4 + 5 and len(merged[joiner]) == 1 and merged[joiner][0] > 7

    def _check(records):
        return IO.verify_fleet_independent(
            genesis_dir=h.gen_dir,
            sealed_policy={"run_id": h.run_id, "successor_profile": "eight-bee-successor-v4",
                           "learner_weight": 1.0, "min_cohort": 2},
            records_by_fragment={fid: records}, submissions=submissions, acknowledged_offers=acked,
            owner_node_ids=[1, 2, 3, 4], replay_fragments=[fid] if records is h.records else [], seed=777,
        )

    rep = _check(h.records)
    assert rep.exact is True, f"oracle diverged: {rep.first_divergence}"
    assert rep.offer_accounting["reconciled"] is True
    assert not_scheduled_rounds == 10
    assert rep.offer_accounting["rejected_in_record_by_reason"].get("rejected:not_scheduled") == 10 + 9
    # the checker recomputed the schedule for every row of every record
    assert rep.coverage_rounds_checked == 13 and rep.coverage_rounds_without_salt == 0
    assert rep.coverage_rows_checked == sum(len(r.contributors) for r in h.records)
    # ... and split the refused-out-of-turn offers by its own class computation
    assert rep.coverage_not_scheduled_in_class + rep.coverage_not_scheduled_out_of_class == 10 + 9
    assert rep.coverage_not_scheduled_out_of_class >= 10      # the learner that offers every round

    # mutation 1: a home that ran a round on a strata count other than the stamped one is caught
    forged = list(h.records)
    forged[5] = dc_replace(forged[5], stats={**forged[5].stats, "cov.m_round": 3.0})
    assert "coverage_strata_not_as_stamped" in {d.kind for d in _check(forged).divergences}
    # mutation 2: a home that merged the out-of-turn learner is caught
    victim = next(i for i, r in enumerate(h.records)
                  if any(c.disposition == "rejected:not_scheduled" and int(c.node_id) == hostile
                         for c in r.contributors))
    donor = next(c for c in h.records[victim].contributors if c.disposition == ACCEPTED)
    rows = tuple(dc_replace(c, disposition=ACCEPTED, weight=donor.weight, per_class=donor.per_class)
                 if c.disposition == "rejected:not_scheduled" and int(c.node_id) == hostile else c
                 for c in h.records[victim].contributors)
    forged = list(h.records)
    forged[victim] = dc_replace(forged[victim], contributors=rows)
    divs = [d for d in _check(forged).divergences if d.kind == "coverage_merged_out_of_turn"]
    assert len(divs) == 1 and divs[0].node_id == hostile
    # mutation 3: a home that changes the strata count of a rotation while it runs is caught
    # (it may cut a rotation and start a new one, with a new salt; it may not resize one in place)
    forged = list(h.records)
    forged[3] = dc_replace(forged[3], stats={**forged[3].stats, "cov.m": 8.0, "cov.rot": 1.0})
    assert "coverage_rotation_rule_broken" in {d.kind for d in _check(forged).divergences}
    # mutation 4: a home that lets a rotation run past its last round is caught
    forged = list(h.records)
    forged[6] = dc_replace(forged[6], stats={**forged[6].stats, "cov.m": 6.0, "cov.rot": 1.0})
    kinds = {d.kind for d in _check(forged).divergences}
    assert "coverage_rotation_rule_broken" in kinds or "coverage_strata_not_as_stamped" in kinds


def test_records_carry_no_coverage_stats_when_unsealed(tmp_path: Path):
    h = _home(tmp_path, n=16, run_id="f" * 32, max_cohort_per_round=8, fixed_round_clock_s=20.0,
              streaming_intake_decode=True)
    subs: list = []
    acked: list = []
    for nid in range(1, 17):
        assert _offer(h, nid, 4, subs, acked) in ("admitted", "standby")
    assert h.syncer._rounds[h.fid].cov_m == 0 and len(h.syncer._rounds[h.fid].primary_stratum) == 8
    h.now[0] += 20.5
    (rec,) = h.syncer.tick(now=h.now[0])
    assert not [k for k in rec.stats if str(k).startswith("cov.")]
    assert sum(1 for c in rec.contributors if c.disposition == ACCEPTED) == 8
    assert sum(1 for c in rec.contributors if c.disposition == "rejected:deferred_cohort_cap") == 8
    assert h.syncer._cov_plan == {} and h.syncer._cov_rot == {}


def _first_close_at(tmp_path: Path, **loop_overrides) -> float:
    """Seconds after start at which round 1 commits with four learners that
    offered at once and one live member that never does."""
    h = _home(tmp_path, n=8, **loop_overrides)
    subs: list = []
    acked: list = []
    for nid in range(1, 5):
        assert _offer(h, nid, 4, subs, acked) == "admitted"
    start = h.now[0]
    while h.now[0] - start < 400.0:
        h.now[0] += 1.0
        if h.syncer.tick(now=h.now[0]):
            return h.now[0] - start
    raise AssertionError("round 1 never closed")


def test_initial_round_window_opens_round_one_promptly(tmp_path: Path):
    default_s = _first_close_at(tmp_path / "default", run_id="a" * 32, H=24, deadline_participation=True)
    sealed_s = _first_close_at(tmp_path / "sealed", run_id="b" * 32, H=24, deadline_participation=True,
                               initial_round_window_s=20.0)
    assert SyncerLoopConfig().step_s_init == 9.25
    print("first close: default", default_s, "sealed window", sealed_s)
    assert default_s >= 100.0, default_s           # waits out the nominal window seeded by 24 x 9.25 s = 222 s
    assert sealed_s <= 45.0, sealed_s              # the 20 s window, plus its grace
    # the seed only shortens the first window; the EMA then follows the live cadence as before
    h = _home(tmp_path / "seed", n=8, run_id="c" * 32, H=24, initial_round_window_s=20.0)
    assert h.syncer._clocks[h.fid].period_s == pytest.approx(20.0)
    h2 = _home(tmp_path / "seed_default", n=8, run_id="d" * 32, H=24)
    assert h2.syncer._clocks[h2.fid].period_s == pytest.approx(222.0)


def test_real_learner_gate_follows_the_stamped_plan():
    me = SimpleNamespace(run_epoch=0, node_id=12345,
                         cfg=SimpleNamespace(coverage_spread=True, p1_partial=False, coverage_min_strata=0))
    slot = SimpleNamespace(fragment_id=7, version=0, cov_version=-1, cov_m=1, cov_rot=0, cov_salt=None,
                           layout=SimpleNamespace(router=True))
    turn = lambda: TrunkLearner._coverage_turn(me, slot)  # noqa: E731
    note = TrunkLearner._note_coverage_stamp

    def record(version, strata, start):
        return SimpleNamespace(version=version, digest=f"digest-{version}",
                               stats={"cov.m": float(strata), "cov.rot": float(start)})

    assert turn() is True                                  # genesis: one stratum
    slot.version = 9
    assert turn() is None                                  # record of version 9 not seen: wait
    note(slot, record(9, 5, 9))                            # version 9 starts a rotation of 5 rounds
    assert (slot.cov_version, slot.cov_m, slot.cov_rot, slot.cov_salt) == (9, 5, 9, "digest-9")
    turns = [turn()]
    assert turns[0] is COV.scheduled("digest-9", 7, 9, 12345, 5)
    for version in range(10, 14):
        slot.version = version
        note(slot, record(version, 5, 9))
        assert slot.cov_salt == "digest-9"                 # the salt is the rotation's, not the round's
        turns.append(turn())
    assert turns.count(True) == 1                          # exactly one turn in the rotation
    note(slot, SimpleNamespace(version=13, stats={"density": 0.125}))      # a policy shim is not a record
    assert (slot.cov_version, slot.cov_m, slot.cov_salt) == (13, 5, "digest-9")
    slot.version = 14
    note(slot, SimpleNamespace(version=14, digest="digest-14", stats={}))
    assert slot.cov_m == 1 and turn() is True              # an unstamped record means one stratum
    # a learner that arrives in the middle of a rotation has no salt and sits it out
    late = SimpleNamespace(fragment_id=7, version=21, cov_version=-1, cov_m=1, cov_rot=0, cov_salt=None)
    note(late, record(21, 5, 19))
    assert late.cov_salt is None and TrunkLearner._coverage_turn(me, late) is False
    for version in (22, 23):
        late.version = version
        note(late, record(version, 5, 19))
        assert TrunkLearner._coverage_turn(me, late) is False
    late.version = 24
    note(late, record(24, 5, 24))                          # the next rotation starts: now it has a turn
    assert late.cov_salt == "digest-24"
    assert TrunkLearner._coverage_turn(me, late) is COV.scheduled("digest-24", 7, 24, 12345, 5)


def test_synthetic_learner_that_cannot_keep_up_still_serves_every_fragment_equally():
    """256 learners that all joined on the same step, every round open to all
    of them (strata 1), each able to send only two offers: their first offers
    land on all 24 fragments (not on one), and each learner walks all 24."""
    frag_ids = list(range(N_FRAGMENTS))
    first_offers = [0] * N_FRAGMENTS
    for i in range(256):
        fake = SimpleNamespace(
            telemetry=SimpleNamespace(node_id=1000003 * (i + 1) % 2147483647),
            endpoints=SimpleNamespace(run_epoch=0),
            _frag_version={f: 1 for f in frag_ids}, _frag_offered_v={f: 0 for f in frag_ids},
            _frag_cov={f: (1, 0, "genesis") for f in frag_ids}, _cov_cursor=None,
        )
        walked = []
        for step in range(1, 13):
            due = SyntheticLearner._coverage_due(fake, frag_ids, step)
            assert len(due) == COVERAGE_MAX_OFFERS_PER_STEP == 2
            for fid in due:
                SyntheticLearner._coverage_mark_offered(fake, frag_ids, fid)
            if step == 1:
                for fid in due:
                    first_offers[fid] += 1
            walked += due
        assert sorted(walked) == frag_ids                      # every fragment once, none twice
        assert SyntheticLearner._coverage_due(fake, frag_ids, 13) == []
        fake._frag_cov[5] = None                               # a version whose record was not seen: wait
        fake._frag_version[5] = 2
        assert SyntheticLearner._coverage_due(fake, frag_ids, 14) == []
        fake._frag_cov[5] = (4, 2, None)                       # joined after the rotation started: sit it out
        assert SyntheticLearner._coverage_due(fake, frag_ids, 14) == []
        fake._frag_cov[5] = (4, 2, "digest-2")
        expect = [5] if COV.scheduled("digest-2", 5, 2, fake.telemetry.node_id, 4) else []
        assert SyntheticLearner._coverage_due(fake, frag_ids, 14) == expect
    # 512 first offers over 24 fragments: 21.3 each on average; every fragment within 10..35
    assert sum(first_offers) == 512 and min(first_offers) >= 10 and max(first_offers) <= 35, first_offers


@pytest.mark.parametrize("coverage", [False, True])
def test_router_fragment_closes_on_the_fixed_clock_in_an_ownerless_fleet(tmp_path: Path, coverage: bool, monkeypatch):
    """The router fragment has no RDA lane, so the clock's RDA cohort stays 0;
    on the fixed clock its round must still close once its snapshots are in
    (it used to wait out the hard close: H x step_s_init + margin = 312 s)."""
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    gen_dir = tmp_path / "gen"
    write_synthetic_genesis(gen_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="9" * 32, run_epoch=0,
                            n_fragments=24, H=24, router_family=True, seed=777)
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    (fid,) = [f for f, lay in layouts.items() if tuple(sorted(lay.classes)) == ("router_avg",)]
    manifest = gm.load_manifest(gen_dir)
    views = gm.class_views_of(manifest, fid, block_size=4096, value_bits=4)
    st0 = FragmentSyncState.genesis(fid, gm.load_pub(manifest, fid, verify=True), classes=sorted(views),
                                    digest=gm.manifest_digests(manifest)[fid], views=views)
    n = 128
    roster = {nid: Member(incarnation=1, weight=1.0, owner=False) for nid in range(1, n + 1)}
    tp = {nid: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for nid in range(1, n + 1)}
    cfg = SyncerConfig.from_env(dict(successor.pins("home", profile="eight-bee-successor-v4")))
    loop = dict(H=24, tau=2, quorum_owners=1, min_cohort=3, learner_weight=1.0, weight_quality_exp=0.0,
                fold_at_intake=True, live_roster_rounds=True, small_fleet_cohort=True, density_policy=True,
                deadline_participation=True, live_seed_roster=True, dynamic_roster=True,
                allow_ownerless_dynamic_roster=True, learners_non_quorum=True, max_cohort_per_round=64,
                fixed_round_clock_s=15.0, streaming_intake_decode=True, close_margin_s=90.0, anchored_due=True)
    if coverage:
        loop["coverage_spread"] = True
    records: list = []
    tr = _Transport(records)
    now = [100.0]
    syncer = TrunkSyncer(transport=tr, states={fid: st0}, roster=roster, throughput=tp,
                         bounds=Bounds("router-clock", min_quorum_owners=0), run_epoch=0,
                         loop_cfg=SyncerLoopConfig(**loop), cfg=cfg, views={fid: views}, clock=lambda: now[0])
    syncer.start(now=now[0])
    h = SimpleNamespace(syncer=syncer, tr=tr, records=records, now=now, fid=fid, lay=layouts[fid],
                        gen_dir=gen_dir, run_id="9" * 32)
    subs: list = []
    acked: list = []
    for nid in range(1, n + 1):
        assert _offer(h, nid, 24, subs, acked) in ("admitted", "standby")
    assert syncer._clocks[fid].quorum_met() is False and syncer._clocks[fid].hard_s == pytest.approx(312.0)
    closed_at = None
    for _ in range(40):
        now[0] += 1.0
        recs = syncer.tick(now=now[0])
        if recs:
            closed_at = now[0] - 100.0
            assert recs[0].kind == KIND_UPDATE
            assert sum(1 for c in recs[0].contributors if c.disposition == ACCEPTED) == 64
            break
    assert closed_at is not None and closed_at <= 16.0, closed_at


def test_close_gap_is_off_under_the_schedule_and_unchanged_without_it(tmp_path: Path):
    """The successor profile pins a close gap of 0.9 x (H / fragments here) x step time between
    closes on one home, which also switches the parallel close off. Under the schedule the fixed
    clock spaces the rounds, so the gap is 0; without the schedule it is what it was."""
    plain = _home(tmp_path / "plain", n=8, run_id="1" * 32, max_cohort_per_round=8, fixed_round_clock_s=15.0,
                  close_gap_factor=0.9)
    assert plain.syncer.close_gap_s() == pytest.approx(0.9 * (4 / 1) * 9.25)
    sealed = _home(tmp_path / "sealed", n=8, run_id="2" * 32, max_cohort_per_round=8, fixed_round_clock_s=15.0,
                   close_gap_factor=0.9, coverage_spread=True)
    assert sealed.syncer.close_gap_s() == 0.0


def test_a_rotation_whose_learners_deliver_late_is_followed_by_one_that_asks_each_for_less(tmp_path: Path):
    """A fleet that cannot keep up delivers a good part of its scheduled offers
    after their round has closed. Late offers are participants too (the head
    count does not shrink), and with more than a fifth of them late the next
    rotation has more strata: fewer offers per learner per round."""
    N = 256
    h = _home(tmp_path, n=N, run_id="7" * 32, max_cohort_per_round=CAP_K, fixed_round_clock_s=20.0,
              streaming_intake_decode=True, coverage_spread=True)
    syncer, fid = h.syncer, h.fid
    subs: list = []
    acked: list = []
    for nid in range(1, N + 1):                                # genesis: everybody, one stratum
        assert _offer(h, nid, 4, subs, acked) in ("admitted", "standby")
    h.now[0] += 20.5
    (rec,) = syncer.tick(now=h.now[0])
    assert (rec.stats["cov.m"], rec.stats["cov.rot"]) == (6.0, 1.0)
    late_total = 0
    held_back: list[tuple[int, tuple[int, str]]] = []
    for rnd_idx in range(1, 7):                                # the rotation of six rounds
        rnd = syncer._rounds[fid]
        base = (syncer.state(fid).version, syncer.state(fid).digest)
        for nid, old_base in held_back:                        # last round's stragglers arrive now, too late
            assert _offer(h, nid, rnd_idx * 4, subs, acked, base=old_base) == "stale_version"
        due = [nid for nid in range(5, N + 1) if COV.scheduled(rnd.cov_salt, fid, rnd.version, nid, rnd.cov_m)]
        on_time, held = due[: len(due) // 2], due[len(due) // 2:]
        held_back = [(nid, base) for nid in held]
        late_total += len(held) if rnd_idx < 6 else 0          # the last round's stragglers land after the plan
        for nid in list(range(1, 5)) + on_time:
            assert _offer(h, nid, rnd_idx * 4 + 4, subs, acked) in ("admitted", "standby")
        h.now[0] += 20.5
        (rec,) = syncer.tick(now=h.now[0])
        assert rec.stats["cov.m_round"] == 6.0
    assert rec.stats["cov.late"] == float(late_total) and late_total > 80
    assert (rec.stats["cov.m"], rec.stats["cov.rot"]) == (9.0, 7.0)     # 6 + ceil(6 x late share), from version 7
    assert (syncer._rounds[fid].cov_m, syncer._rounds[fid].cov_rot) == (9, 7)
    assert syncer._rounds[fid].cov_salt == str(rec.digest)


def test_a_starved_round_cuts_the_rotation_when_it_closes_empty(tmp_path: Path):
    """A plan that is too thin for the learners that are really there (most of
    the roster gone) must not cost a whole rotation of starved rounds: a round
    of a multi-stratum rotation that closes without an update for lack of
    offers ends the rotation, and the next plan is sized from what was seen.
    The round is NOT closed early for it: an under-filled round stays open as
    it always did, because a slow fleet's offers are on their way (closing
    such rounds after two clock periods cost a launch-shape kit run 60 empty
    records in 133). A small round that still updates is left alone."""
    N = 256
    h = _home(tmp_path, n=N, run_id="8" * 32, max_cohort_per_round=CAP_K, fixed_round_clock_s=10.0,
              streaming_intake_decode=True, coverage_spread=True, close_margin_s=90.0)
    syncer, fid = h.syncer, h.fid
    subs: list = []
    acked: list = []

    def everybody(step):
        for nid in range(1, N + 1):
            assert _offer(h, nid, step, subs, acked) in ("admitted", "standby")
        h.now[0] += 10.5
        (record,) = syncer.tick(now=h.now[0])
        return record

    def wait_for_close():
        waited = 0.0
        while waited < 600.0:
            h.now[0] += 10.0
            waited += 10.0
            recs = syncer.tick(now=h.now[0])
            if recs:
                return waited, recs[0]
        raise AssertionError("the round never closed")

    rec = everybody(4)
    assert (rec.stats["cov.m"], rec.stats["cov.rot"]) == (6.0, 1.0)
    # round 1 of the rotation of six: the owners and two learners only. It updates, so the rotation goes on.
    rnd = syncer._rounds[fid]
    due = [nid for nid in range(5, N + 1) if COV.scheduled(rnd.cov_salt, fid, rnd.version, nid, rnd.cov_m)]
    for nid in [1, 2, 3, 4] + due[:2]:
        assert _offer(h, nid, 8, subs, acked) == "admitted"
    h.now[0] += 10.5
    (rec,) = syncer.tick(now=h.now[0])
    assert rec.kind == KIND_UPDATE and rec.stats["cov.arrivals"] == 2.0 and "cov.thin" not in rec.stats
    assert (rec.stats["cov.m"], rec.stats["cov.rot"]) == (6.0, 1.0)
    # round 2: nobody comes. It stays open past six clock periods and closes empty at the hard close;
    # that record cuts the rotation.
    waited, rec = wait_for_close()
    assert waited > 60.0
    assert rec.kind != KIND_UPDATE and rec.stats["cov.thin"] == 1.0
    assert (rec.stats["cov.m"], rec.stats["cov.rot"]) == (1.0, float(rec.version))      # two learners seen: one stratum
    # the fleet is back: the single-stratum round takes everybody and the next plan sizes it again
    rec = everybody(16)
    assert rec.kind == KIND_UPDATE and rec.stats["cov.m"] == 6.0 and rec.stats["cov.rot"] == float(rec.version)
    rep = IO.verify_fleet_independent(
        genesis_dir=h.gen_dir,
        sealed_policy={"run_id": h.run_id, "successor_profile": "eight-bee-successor-v4",
                       "learner_weight": 1.0, "min_cohort": 2},
        records_by_fragment={fid: h.records}, submissions=subs, acknowledged_offers=acked,
        owner_node_ids=[1, 2, 3, 4], replay_fragments=[fid], seed=777,
    )
    assert rep.exact is True, rep.first_divergence           # a cut rotation is legal; the checker accepts it


def test_state_files_survive_fragments_closing_side_by_side(tmp_path: Path):
    """Parallel closes write the same state files from several threads. With one
    temporary name per process two writers lost the file to each other
    (FileNotFoundError after the commit), and the fragment whose close raised
    never opened another round: f19 stayed at version 1 for a whole kit run."""
    import threading
    from mesh.runtime.trunk_syncer import syncer as S

    path = str(tmp_path / "density.json")
    errors: list[BaseException] = []

    def _writer(k: int) -> None:
        try:
            for i in range(200):
                S._write_atomic(path, f"{k}:{i}".encode())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert Path(path).read_bytes().split(b":")[1] == b"199"
    assert [p.name for p in tmp_path.iterdir()] == ["density.json"]          # no temporary left behind


def test_fragment_is_reopened_after_a_close_that_raised_past_its_commit(tmp_path: Path):
    """With the parallel close a failure after the commit used to leave the
    fragment without a round for good. It is alarmed and the next tick opens
    the next round; without the parallel close nothing changes."""
    h = _home(tmp_path, n=16, run_id="3" * 32, max_cohort_per_round=8, fixed_round_clock_s=20.0,
              streaming_intake_decode=True, coverage_spread=True, parallel_fragment_close=True)
    syncer, fid = h.syncer, h.fid
    subs: list = []
    acked: list = []
    for nid in range(1, 9):
        assert _offer(h, nid, 4, subs, acked) in ("admitted", "standby")
    real_after_commit = syncer._after_commit
    calls = []

    def _fail_once(*args, **kwargs):
        calls.append(1)
        syncer._after_commit = real_after_commit
        raise FileNotFoundError("density.json.tmp")

    syncer._after_commit = _fail_once
    h.now[0] += 20.5
    assert syncer.tick(now=h.now[0]) == []                 # the close raised; other fragments would carry on
    assert calls and len(h.records) == 1                   # ... after the record was published
    assert syncer.metrics.get("trunk_close_failed") == 1.0
    assert syncer._rounds[fid] is None and not syncer._clocks[fid].is_open      # orphaned: no round, no clock
    h.now[0] += 1.0
    assert syncer.tick(now=h.now[0]) == []                 # the next tick puts the fragment back on its feet
    assert syncer.metrics.get("trunk_round_reopened") == 1.0
    assert syncer._rounds[fid] is not None and syncer._clocks[fid].is_open
    assert syncer._rounds[fid].version == syncer.state(fid).version
    for nid in range(1, 9):                                # and it closes rounds again
        assert _offer(h, nid, 8, subs, acked) in ("admitted", "standby")
    h.now[0] += 20.5
    assert len(syncer.tick(now=h.now[0])) == 1


def test_sealed_minimum_strata_bounds_what_a_learner_is_asked_for(tmp_path: Path):
    """64 learners under a cap of 64 fit one stratum (each would be asked for
    every fragment on every round). With coverage_min_strata sealed at 4 the
    genesis rotation already has four strata, salted with the genesis digest,
    and the plans that follow keep four: a quarter of the fleet per round."""
    h = _home(tmp_path, n=64, run_id="4" * 32, max_cohort_per_round=CAP_K, fixed_round_clock_s=20.0,
              streaming_intake_decode=True, coverage_spread=True, coverage_min_strata=4)
    syncer, fid = h.syncer, h.fid
    genesis_digest = str(syncer.state(fid).digest)
    subs: list = []
    acked: list = []
    sizes = []
    merged: list[int] = []
    for rnd_idx in range(8):
        rnd = syncer._rounds[fid]
        if rnd_idx < 4:
            assert (rnd.cov_m, rnd.cov_rot, rnd.cov_salt) == (4, 0, genesis_digest)
        due = [nid for nid in range(1, 65)
               if nid <= 4 or COV.scheduled(rnd.cov_salt, fid, rnd.version, nid, rnd.cov_m)]
        for nid in due:
            assert _offer(h, nid, rnd_idx * 4 + 4, subs, acked) in ("admitted", "standby")
        h.now[0] += 20.5
        (rec,) = syncer.tick(now=h.now[0])
        accepted = [int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED and int(c.node_id) > 4]
        sizes.append((rnd.cov_m, rnd.cov_rot))
        merged += accepted
    assert sizes == [(4, 0)] * 4 + [(4, 4)] * 4
    assert sorted(merged[:60]) == list(range(5, 65))      # the genesis rotation: all 60 learners, once each
    assert sorted(merged[60:]) == list(range(5, 65))      # and again in the next one
    # the real learner reads the same genesis plan from its sealed config
    me = SimpleNamespace(node_id=17, cfg=SimpleNamespace(coverage_min_strata=4))
    slot = SimpleNamespace(fragment_id=fid, version=0, digest=genesis_digest, cov_version=-1, cov_m=1,
                           cov_rot=0, cov_salt=None)
    assert TrunkLearner._coverage_turn(me, slot) is COV.scheduled(genesis_digest, fid, 0, 17, 4)


def test_synthetic_learner_that_joins_after_a_version_was_published_reads_its_plan():
    """A whole fleet joining while the round of version 1 is open used to wait
    for the record of version 2, and the round of version 1 waited for the
    fleet: one update per fragment in a 1,024-learner kit run. The learner now
    reads the plan of the version it finds, and the genesis rotation's salt is
    the genesis digest, which every learner has."""
    from collections import Counter

    record = SimpleNamespace(version=1, digest="digest-1", term=1, stats={"cov.m": 8.0, "cov.rot": 0.0})

    class _T:
        calls = []

        def head_info(self, fid):
            return {"known": True, "version": 1, "digest": "digest-1", "term": 1}

        def poll_records(self, fid, since, *, max_records=0, include_blobs=True):
            self.calls.append((fid, since, max_records, include_blobs))
            return [(record, None)]

    fake = SimpleNamespace(
        _trunk_transport=_T(), _frag_version={3: 0}, _frag_digest={3: "genesis-3"}, _frag_term={3: 1},
        _frag_cov={3: (8, 0, "genesis-3")}, genesis_digests={3: "genesis-3"},
        telemetry=SimpleNamespace(fragment_versions={}, refusals_by_status=Counter()),
    )
    fake._read_coverage_plan = lambda fid: SyntheticLearner._read_coverage_plan(fake, fid)
    fake._coverage_plan_of = lambda fid, rec: SyntheticLearner._coverage_plan_of(fake, fid, rec)
    SyntheticLearner._poll_single_fragment(fake, 3, catchup=True)
    assert fake._frag_version[3] == 1
    assert fake._frag_cov[3] == (8, 0, "genesis-3")              # genesis rotation: everybody has its salt
    assert fake._trunk_transport.calls == [(3, 0, 1, False)]       # one record, no blob
    # a later rotation whose first record this learner did not see: no salt, it sits that rotation out
    mid = SimpleNamespace(version=7, digest="digest-7", stats={"cov.m": 6.0, "cov.rot": 5.0})
    fake._frag_cov[3] = None
    assert SyntheticLearner._coverage_plan_of(fake, 3, mid) == (6, 5, None)
    start = SimpleNamespace(version=11, digest="digest-11", stats={"cov.m": 6.0, "cov.rot": 11.0})
    assert SyntheticLearner._coverage_plan_of(fake, 3, start) == (6, 11, "digest-11")
