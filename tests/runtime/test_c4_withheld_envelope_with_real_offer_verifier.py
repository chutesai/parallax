"""A payload-withheld envelope and the home's REAL offer verifier (skip_stale_pull + author check).

The home verifies the author of every offer (``HomeLearnerOfferVerifier.verify_offer``): the
signature covers the SHA-256 of each packet's bytes. Under sealed ``skip_stale_pull`` the relay
returns an envelope built for an already committed version WITHOUT its packets, so that
envelope cannot be signature-checked at all: handed to the verifier it is refused
(``learner_auth_sig_invalid``). The two must work together:

 - the home never asks the verifier about a payload-withheld envelope, so an honest slow learner
   is not refused, struck, written into a record, or evicted for it;
 - what such an envelope may still do is exactly one thing: refresh the last-heard time of a
   member the home already knows, when the header agrees with the roster (this run epoch, the
   roster's incarnation, a version below the head). No signature is needed for that to be safe:
   a relay (trusted for availability, not for authorship) can at most keep an existing member
   looking alive, which it could equally do by delaying that member's real offers; it cannot
   change an incarnation, a generation, a step time, a pacing report or a record;
 - the learner's next real offer is verified and merged.

Actors, all real: the control store binary with validator-quorum admission records, three owners
signing with the fleet's signer, a relay (real intake object on a real backbone store), the
home's verifier built the way the home builds it, the real syncer pulling over the page read.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mesh.runtime.backbone import trunk_home as TH
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import wire as W
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_c2_home_verifies_author import RUN_ID, World, _Key
from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for


class _Transport(_HomeSyncerTransport):
    """Page read as the home's real transport does it: the live mark is passed to the relay, and
    the author's statement stored beside the envelope is handed on with it."""

    live_pull = False

    def pull_envelope_pages(self, cursors):
        for fragment, cursor in cursors.items():
            rows = self.home.pull_envelopes(self.run_id, {int(fragment): int(cursor)}, live_only=bool(self.live_pull))
            page = []
            for r in rows:
                raw = dict(r["envelope"])
                learner_auth = raw.pop("_learner_auth", None)
                env = TH.from_plain(W.Envelope, TH.check_envelope(raw))
                if isinstance(learner_auth, dict) and learner_auth:
                    object.__setattr__(env, "_learner_auth", learner_auth)
                page.append((int(r["seq"]), env, {(str(c), str(k)): bytes(d) for c, k, _cid, d in r["packets"]}))
            yield fragment, page


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        w = World(tmp_path_factory.mktemp("c4real"), monkeypatch)
        try:
            w.second, w.slow = _Key(42), _Key(43)
            w._admit_and_join(w.second, owner=True)
            w._admit_and_join(w.slow, owner=True)
            yield w
        finally:
            w.close()


def test_an_honest_slow_learner_is_not_locked_out_by_its_withheld_stale_offer(world, tmp_path: Path, monkeypatch):
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    relay = homes["r0"]
    fid, views = 0, _views_for(0)
    keys = {k.nid: k for k in (world.owner, world.second, world.slow)}
    roster = {nid: Member(incarnation=1, weight=1.0, owner=True) for nid in keys}
    tp = {nid: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for nid in keys}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
        paged_ingest=True, skip_stale_pull=True,
    )
    now = [100.0]
    st = FragmentSyncState.genesis(fid, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _Transport(relay, run_id=RUN_ID, holder_id=100)
    syncer = TrunkSyncer(transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                         bounds=Bounds("ssp", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg, cfg=cfg,
                         views={fid: views}, clock=lambda: now[0])
    # the home's real author check, with a record of what it was asked
    real_guard = world.guard("two_tier")
    asked: list[tuple[int, int, int, str | None]] = []

    def guard(env, packets):
        verdict = real_guard(env, packets)
        asked.append((int(env.node_id), int(env.version), len(packets), verdict))
        return verdict

    syncer.offer_auth_guard = guard
    syncer.start(now=now[0])
    assert tr.live_pull is True

    def send(key, version, digest, seed):
        env, pkts = _make_offer(fragment_id=fid, version=version, node_id=key.nid, incarnation=1, base_digest=digest,
                                views=views, term=syncer.term, seed=seed)
        md = key.signer().submit_metadata(env.to_dict(), pkts)
        ack = relay.submit_envelope(RUN_ID, env, pkts, auth_md=md)
        assert ack["accepted"] is True, ack
        return env

    def close_round():
        syncer.tick(now=now[0])
        now[0] += 60.0
        recs = syncer.tick(now=now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE, recs
        return recs[0]

    slow = world.slow.nid
    d0 = syncer.state(fid).digest
    # round 0: the two fast owners; the slow one is still computing on version 0
    send(world.owner, 0, d0, 1)
    send(world.second, 0, d0, 2)
    rec1 = close_round()
    assert {int(c.node_id) for c in rec1.contributors if c.disposition == ACCEPTED} == {world.owner.nid, world.second.nid}
    assert all(v is None for *_x, v in asked), f"an honest signed offer was refused by the home's verifier: {asked}"
    assert slow not in syncer._live

    # round 1: the slow owner's offer for version 0 arrives now (signed, honest, too late);
    # the relay acknowledges it and the home's live pull receives the header only
    d1 = syncer.state(fid).digest
    send(world.slow, 0, d0, 3)
    send(world.owner, 1, d1, 4)
    send(world.second, 1, d1, 5)
    rec2 = close_round()
    assert syncer.metrics["trunk_stale_payload_skipped"] == 1
    assert relay.metrics["env_pull_stale_headers"] == 1
    assert not any(n == slow for n, *_x in asked), f"the home asked its verifier about a payload-withheld envelope: {asked}"
    # not refused by authentication, not struck, not in the record, not evicted, same incarnation
    assert not any(k.startswith("trunk_offer_auth_refused") for k in syncer.metrics), dict(syncer.metrics)
    assert all(int(c.node_id) != slow for c in rec2.contributors)
    assert slow in syncer.roster and int(syncer.roster[slow].incarnation) == 1
    assert syncer.metrics.get("trunk_node_evicted", 0) == 0 and syncer.metrics.get("trunk_incarnation_bump", 0) == 0
    # It did nothing at all. (This line used to pin that the member became live and heard through
    # the withheld header alone: the behaviour the second review's finding F9 describes. The home
    # has authenticated no offer of this member yet, so the header is only the relay's word.)
    assert slow not in syncer._live and slow not in syncer._heard
    assert syncer.metrics.get("trunk_stale_payload_header_unheard", 0) == 1

    # round 2: the slow owner has caught up; its real offer is verified and merged
    d2 = syncer.state(fid).digest
    send(world.slow, 2, d2, 6)
    send(world.owner, 2, d2, 7)
    rec3 = close_round()
    accepted = {int(c.node_id) for c in rec3.contributors if c.disposition == ACCEPTED}
    assert slow in accepted, f"the honest slow learner's next offer was not merged: {[(c.node_id, c.disposition) for c in rec3.contributors]}"
    assert (slow, 2, 4, None) in asked, f"its real offer was not verified by the home: {asked}"
    assert syncer._live[slow][0] == 1.0          # the step time of an AUTHENTICATED offer


def test_the_real_verifier_refuses_a_payload_withheld_envelope_if_asked(world):
    """Why the home must not ask: the verdict for a header without packets is a refusal."""
    env, packets = world.offer(world.owner)
    md = world.owner.signer().submit_metadata(env, packets)
    obj, pkts = world.through_the_relay(env, packets, md)
    guard = world.guard("two_tier")
    assert guard(obj, pkts) is None
    assert guard(obj, {}) is not None
