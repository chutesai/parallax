"""The home pays no decode for an offer it will refuse on identity, and a flood of refusals
cannot grow a version record without bound.

1. With ``intake_decode_workers`` sealed above 1, a pulled page was hashed and CSRC-decoded in a
   worker pool BEFORE ``intake`` looked at the sender: offers of non-members, of another run
   epoch, of a dead incarnation, exact resends, and offers the offer-authentication hook refuses
   were all decoded first.
2. Every refusal of an offer for the open version became a ``rejected`` row of the round's record
   (found by a linear scan over the rows so far), whoever sent it and however many there were.

The home side is the real syncer pulling from the real relay home object over its page read.
The flooder is a separate actor that only writes offers to the relay.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import merge as merge_mod
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_trunk_durable_takeover import _make_cluster, _make_offer, _views_for
from tests.runtime.test_trunk_skip_stale_pull import _LiveTransport

import itertools

_RUN_IDS = itertools.count(1)
MEMBERS = (1, 2, 3)
MAX_UNAUTHENTICATED_ROWS = 256      # TrunkSyncer.MAX_UNAUTHENTICATED_REJECTED_ROWS
MAX_ROWS_PER_NODE = 8               # TrunkSyncer.MAX_REJECTED_ROWS_PER_NODE


def _fleet(tmp_path: Path, monkeypatch, *, decode_workers: int):
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    roster = {n: Member(incarnation=1, weight=1.0, owner=(n <= 2)) for n in MEMBERS}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
        paged_ingest=True, intake_decode_workers=decode_workers,
        ingest_max_envelopes=100_000, ingest_max_pages=10_000,
    )
    now = [100.0]
    st = FragmentSyncState.genesis(fid, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _LiveTransport(homes["r0"], run_id=f"run-sec-m4-{next(_RUN_IDS)}", holder_id=100)
    syncer = TrunkSyncer(transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                         bounds=Bounds("ssp", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg, cfg=cfg,
                         views={fid: views}, clock=lambda: now[0])
    syncer.start(now=now[0])
    return homes["r0"], syncer, now, fid, views


def _send(home, syncer, fid, views, node, *, seed, **forged):
    env, pkts = _make_offer(fragment_id=fid, version=syncer.state(fid).version, node_id=node, incarnation=1,
                            base_digest=syncer.state(fid).digest, views=views, term=syncer.term, seed=seed)
    if forged:
        env = replace(env, **forged)
    ack = home.submit_envelope(syncer.transport.run_id, env, pkts)
    assert ack["accepted"] is True, ack
    return env


def _count_decodes(monkeypatch):
    """Instrument the real decoder (it still runs): which senders' packets were decoded."""
    real = merge_mod.decode_class_packet
    decoded: list[int] = []

    def counting(data, view, *, cls_name=None, binding=None, **kw):
        decoded.append(int(binding.box_id) if binding is not None else -1)
        return real(data, view, cls_name=cls_name, binding=binding, **kw)

    monkeypatch.setattr(merge_mod, "decode_class_packet", counting)
    return decoded


def test_offers_the_home_refuses_on_identity_are_never_decoded(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views = _fleet(tmp_path, monkeypatch, decode_workers=4)
    decoded = _count_decodes(monkeypatch)
    # the home's offer authentication (its own hook; here: sender 3 has no valid proof)
    asked: list[int] = []

    def offer_auth(env, _packets):
        asked.append(int(env.node_id))
        return "missing_learner_proof" if int(env.node_id) == 3 else None

    syncer.offer_auth_guard = offer_auth
    _send(home, syncer, fid, views, 1, seed=1)
    _send(home, syncer, fid, views, 2, seed=2)
    _send(home, syncer, fid, views, 3, seed=3)                                   # refused by the hook
    for i in range(6):
        _send(home, syncer, fid, views, 500 + i, seed=10 + i)                    # not members
    _send(home, syncer, fid, views, 2, seed=30, run_epoch=9, fragment_generation=1, offer_id="other-epoch")   # another run epoch

    syncer.tick(now=now[0])

    assert sorted(set(decoded)) == [1, 2], f"decoded before the sender was checked: {sorted(set(decoded))}"
    assert asked.count(3) == 1 and asked.count(1) == 1, f"the authentication hook ran more than once per offer: {asked}"
    now[0] += 60.0
    recs = syncer.tick(now=now[0])
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    assert {int(c.node_id) for c in recs[0].contributors if c.disposition == ACCEPTED} == {1, 2}


def test_parallel_decode_still_serves_honest_offers_and_gives_the_same_record(tmp_path: Path, monkeypatch):
    def run(workers, sub):
        home, syncer, now, fid, views = _fleet(tmp_path / sub, monkeypatch, decode_workers=workers)
        for n in MEMBERS:
            _send(home, syncer, fid, views, n, seed=40 + n)
        _send(home, syncer, fid, views, 900, seed=49)
        syncer.tick(now=now[0])
        now[0] += 60.0
        return syncer.tick(now=now[0])[0]

    a, b = run(0, "serial"), run(4, "pool")
    assert a.digest == b.digest and a.blob_cid == b.blob_cid
    assert [(c.node_id, c.disposition) for c in a.contributors] == [(c.node_id, c.disposition) for c in b.contributors]


def test_a_flood_of_refused_offers_from_non_members_adds_a_bounded_number_of_rows(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views = _fleet(tmp_path, monkeypatch, decode_workers=0)
    for n in (1, 2):
        _send(home, syncer, fid, views, n, seed=60 + n)
    flood = 700
    for i in range(flood):
        _send(home, syncer, fid, views, 10_000 + i, seed=1000 + i)
    syncer.tick(now=now[0])
    now[0] += 60.0
    rec = syncer.tick(now=now[0])[0]
    assert rec.kind == KIND_UPDATE, (rec.reason, dict(syncer.metrics))
    assert syncer.metrics["trunk_refused:not_member"] == flood, "every refusal is still counted"
    rejected = [c for c in rec.contributors if c.disposition != ACCEPTED]
    assert len(rejected) <= MAX_UNAUTHENTICATED_ROWS < flood, (
        f"{len(rejected)} rejected rows written into one record by senders nobody authenticated")
    assert syncer.metrics["trunk_rejected_rows_capped"] == flood - len(rejected)
    assert {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED} == {1, 2}


def test_one_member_cannot_fill_the_record_with_its_own_refusals(tmp_path: Path, monkeypatch):
    """An admitted learner re-sends under ever new fragment generations: every one supersedes the
    last, and each superseded offer used to become a row. The offers reach the home's relay as
    copies from another relay (which the relay's own per-learner limit does not judge): the
    home's bound must not depend on every relay being honest."""
    home, syncer, now, fid, views = _fleet(tmp_path, monkeypatch, decode_workers=0)
    for n in (1, 2):
        _send(home, syncer, fid, views, n, seed=70 + n)
    flood = 120
    for g in range(1, flood + 1):
        env, pkts = _make_offer(fragment_id=fid, version=syncer.state(fid).version, node_id=3, incarnation=1,
                                base_digest=syncer.state(fid).digest, views=views, term=syncer.term, seed=2000 + g)
        env = replace(env, fragment_generation=g, offer_id=f"n3-gen-{g}")
        assert home.submit_envelope(syncer.transport.run_id, env, pkts, from_peer=True)["accepted"] is True
    syncer.tick(now=now[0])
    now[0] += 60.0
    rec = syncer.tick(now=now[0])[0]
    rows_3 = [c for c in rec.contributors if int(c.node_id) == 3 and c.disposition != ACCEPTED]
    assert len(rows_3) <= MAX_ROWS_PER_NODE < flood, f"{len(rows_3)} rows for one node in one record"
    assert {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED} >= {1, 2}
    assert all(int(c.node_id) in (1, 2, 3) for c in rec.contributors)


def test_an_honest_refusal_is_still_a_row_of_the_record(tmp_path: Path, monkeypatch):
    home, syncer, now, fid, views = _fleet(tmp_path, monkeypatch, decode_workers=0)
    for n in (1, 2):
        _send(home, syncer, fid, views, n, seed=80 + n)
    env = _send(home, syncer, fid, views, 3, seed=83, c_steps=10_000, offer_id="too-many-steps")   # a bound refusal
    syncer.tick(now=now[0])
    now[0] += 60.0
    rec = syncer.tick(now=now[0])[0]
    rows = [(int(c.node_id), c.disposition) for c in rec.contributors if c.offer_id == env.offer_id]
    assert len(rows) == 1 and rows[0][0] == 3 and rows[0][1].startswith("rejected:"), rows
    assert syncer.metrics.get("trunk_rejected_rows_capped", 0) == 0
    assert (TrunkSyncer.MAX_UNAUTHENTICATED_REJECTED_ROWS, TrunkSyncer.MAX_REJECTED_ROWS_PER_NODE) == (
        MAX_UNAUTHENTICATED_ROWS, MAX_ROWS_PER_NODE)
