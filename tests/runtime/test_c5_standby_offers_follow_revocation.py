"""Offers waiting in a round's standby list obey revocation and supersession.

With a sealed cohort cap (``max_cohort_per_round``) an offer from outside the
round's primary stratum waits in ``standby`` and is promoted at the close when
fewer than K primary offers arrived. The eviction paths (revocation, a newer
incarnation, a newer fragment generation) used to look at ``admitted`` only,
and the close promoted standby entries with no check at all. So:

 - a learner revoked while its offer waited was promoted and MERGED;
 - a learner with an old-incarnation offer waiting and a new-incarnation offer
   beside it had both promoted: one node twice in one cohort.

Real syncer, real offers (the synthetic learner's builder), real genesis. The
hostile learner is its own actor: it only ever submits offers. The revocation
arrives through the same call the home's revocation watcher makes
(``TrunkSyncer.revoke_node``).
"""
from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path

from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, cid_of
from ops.a1 import genesis_manifest as gm

N, K = 8, 4


class _Transport:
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


class _Fleet:
    def __init__(self, tmp_path: Path):
        gen_dir = tmp_path / "gen"
        write_synthetic_genesis(gen_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="c" * 32, run_epoch=0,
                                n_fragments=24, H=4, router_family=True, seed=777)
        layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
        self.fid = next(f for f, lay in sorted(layouts.items()) if "rda" in lay.classes and "avg" in lay.classes)
        self.lay = layouts[self.fid]
        manifest = gm.load_manifest(gen_dir)
        views = gm.class_views_of(manifest, self.fid, block_size=4096, value_bits=4)
        st0 = FragmentSyncState.genesis(self.fid, gm.load_pub(manifest, self.fid, verify=True), classes=sorted(views),
                                        digest=gm.manifest_digests(manifest)[self.fid], views=views)
        roster = {nid: Member(incarnation=1, weight=1.0, owner=True) for nid in range(1, N + 1)}
        tp = {nid: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for nid in roster}
        cfg = dc_replace(SyncerConfig.from_env(dict(successor.pins("home", profile="eight-bee-successor-v4"))), min_cohort=2)
        loop_cfg = SyncerLoopConfig(
            H=4, tau=1, quorum_owners=1, min_cohort=2, learner_weight=1.0, weight_quality_exp=0.0, fold_at_intake=True,
            live_roster_rounds=True, small_fleet_cohort=False, density_policy=True, deadline_participation=False,
            live_seed_roster=False, max_cohort_per_round=K, fixed_round_clock_s=20.0, streaming_intake_decode=True,
            absolute_every=16,
        )
        self.tr = _Transport()
        self.now = [100.0]
        self.syncer = TrunkSyncer(transport=self.tr, states={self.fid: st0}, roster=roster, throughput=tp,
                                  bounds=Bounds("standby-test", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
                                  cfg=cfg, views={self.fid: views}, clock=lambda: self.now[0])
        self.syncer.start(now=self.now[0])
        for nid in roster:
            self.syncer._live[nid] = (0.5, self.now[0])
        # the round that is open was planned before the liveness seed: reopen it the way a tick would
        self.rnd = self.syncer._rounds[self.fid]
        self.primary = sorted(self.rnd.primary_stratum) or sorted(roster)[:K]
        self.others = sorted(set(roster) - set(self.primary))
        assert len(self.primary) == K and len(self.others) == N - K

    def offer(self, nid: int, *, incarnation: int = 1, generation: int = 0) -> str:
        """One learner's submission. Returns the syncer's answer."""
        s = self.syncer
        built = build_trunk_offer(
            seed=777, participant_id=f"{nid:064x}", node_id=nid, incarnation=incarnation, step=4, layout=self.lay,
            run_epoch=0, term=s.term, version=s.state(self.fid).version, base_digest=s.state(self.fid).digest,
            steps_in_window=4, tokens_in_window=4 * 8192, density=0.125, debt_density_ratio=0.25, step_s=0.5,
        )
        env = built.envelope
        if generation:
            env = dc_replace(env, fragment_generation=generation, offer_id=f"{env.offer_id}-g{generation}")
        for (_c, _k), raw in built.packets.items():
            if raw:
                self.tr.blobs[cid_of(raw)] = raw
        return s.intake(env, built.packets, now=self.now[0])

    def close(self):
        self.now[0] += 20.5
        recs = self.syncer.tick(now=self.now[0])
        assert len(recs) == 1, recs
        return recs[0]


def _accepted(rec):
    return sorted((int(c.node_id), int(c.incarnation)) for c in rec.contributors if c.disposition == ACCEPTED)


def _dispositions(rec, nid):
    return sorted((int(c.incarnation), c.disposition) for c in rec.contributors if int(c.node_id) == nid)


def test_a_learner_revoked_while_its_offer_waits_in_standby_is_never_merged(tmp_path: Path):
    f = _Fleet(tmp_path)
    hostile = f.others[0]
    honest = f.primary[:3]                       # one primary place stays empty: the close will backfill it
    for nid in honest:
        assert f.offer(nid) == "admitted"
    assert f.offer(hostile) == "standby"
    assert [int(a.env.node_id) for a in f.rnd.standby.values()] == [hostile]

    out = f.syncer.revoke_node(hostile, min_incarnation=1)

    assert not f.rnd.standby, "a revoked learner's offer is still waiting to be promoted"
    assert out["open_offers_dropped"] == 1
    rec = f.close()
    assert rec.kind == KIND_UPDATE
    assert _accepted(rec) == [(n, 1) for n in sorted(honest)], f"revoked learner merged: {_accepted(rec)}"
    assert _dispositions(rec, hostile) == [(1, "rejected:revoked")]
    assert f.syncer.metrics.get("trunk_standby_promoted", 0) == 0


def test_a_standby_offer_of_a_superseded_incarnation_is_dropped_not_promoted_twice(tmp_path: Path):
    f = _Fleet(tmp_path)
    node = f.others[0]
    honest = f.primary[:2]                       # two places empty: both of the node's offers would fit
    for nid in honest:
        assert f.offer(nid) == "admitted"
    assert f.offer(node, incarnation=1) == "standby"
    assert f.offer(node, incarnation=2) == "standby"          # the same machine restarted and sent again

    assert [int(a.env.incarnation) for a in f.rnd.standby.values()] == [2], "the dead incarnation's offer still waits"
    rec = f.close()                                           # used to raise: duplicate node_id in the cohort
    assert rec.kind == KIND_UPDATE
    assert _accepted(rec) == sorted([(n, 1) for n in honest] + [(node, 2)])
    assert _dispositions(rec, node) == [(1, "rejected:stale_incarnation"), (2, ACCEPTED)]


def test_a_standby_offer_of_an_older_fragment_generation_is_dropped(tmp_path: Path):
    f = _Fleet(tmp_path)
    node = f.others[0]
    honest = f.primary[:2]
    for nid in honest:
        assert f.offer(nid) == "admitted"
    assert f.offer(node, generation=0) == "standby"
    assert f.offer(node, generation=3) == "standby"

    assert [int(a.env.fragment_generation) for a in f.rnd.standby.values()] == [3]
    rec = f.close()
    assert rec.kind == KIND_UPDATE
    assert [n for n, _i in _accepted(rec)].count(node) == 1, "one node merged twice in one round"
    assert sorted(d for _i, d in _dispositions(rec, node)) == sorted([ACCEPTED, "rejected:stale_generation"])


def test_the_close_never_promotes_a_node_that_left_the_roster_or_is_already_in_the_cohort(tmp_path: Path):
    """The promotion itself re-checks: whatever path put an entry in standby, a node that is no
    longer a member, or whose incarnation is no longer the roster's, or that already has an
    admitted offer, is recorded as refused instead of merged."""
    f = _Fleet(tmp_path)
    gone, stale = f.others[0], f.others[1]
    honest = f.primary[:2]
    for nid in honest:
        assert f.offer(nid) == "admitted"
    assert f.offer(gone) == "standby"
    assert f.offer(stale) == "standby"
    # a roster reload that drops one node and reports a restart of the other (no offer of the new incarnation yet)
    new_roster = {n: m for n, m in f.syncer.roster.items() if n != gone}
    new_roster[stale] = Member(incarnation=5, weight=1.0, owner=True)
    f.syncer.update_roster(new_roster, replace=True)

    rec = f.close()
    assert _accepted(rec) == [(n, 1) for n in sorted(honest)], f"merged: {_accepted(rec)}"
    assert _dispositions(rec, gone) == [(1, "rejected:not_member")]
    assert _dispositions(rec, stale) == [(1, "rejected:stale_incarnation")]


def test_an_honest_standby_offer_is_still_promoted(tmp_path: Path):
    f = _Fleet(tmp_path)
    honest = f.primary[:3]
    for nid in honest:
        assert f.offer(nid) == "admitted"
    assert f.offer(f.others[0]) == "standby"
    rec = f.close()
    assert _accepted(rec) == sorted((n, 1) for n in honest + [f.others[0]])
    assert f.syncer.metrics["trunk_standby_promoted"] == 1
