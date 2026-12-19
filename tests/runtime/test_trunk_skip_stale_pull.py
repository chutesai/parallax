"""Sealed ``skip_stale_pull``: the home's live loop does not read the packets
of offers it can only refuse.

An offer built for a version whose round has closed is still acknowledged by
the relay when it arrives (the learner cannot know), and the home then pulled
all of it (18 MB at launch shape) only to refuse it ``stale_version``. Measured
in the kit: about half of what a home pulled. With the key the home marks its
live pulls, and the relay returns such an envelope without its packets; the
home counts the refusal exactly as before. A replay (takeover) asks without
the mark and gets every payload.
"""
from __future__ import annotations

from pathlib import Path

import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, Envelope
from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for

RUN = "run-skip-stale-pull"


class _LiveTransport(_HomeSyncerTransport):
    """The test transport with the two things the real home transport has: the mark the syncer
    sets, and the per-fragment page read that passes it to the relay."""

    live_pull = False

    def pull_envelope_pages(self, cursors):
        for fragment, cursor in cursors.items():
            rows = self.home.pull_envelopes(self.run_id, {int(fragment): int(cursor)}, live_only=bool(self.live_pull))
            yield fragment, [
                (int(r["seq"]), Envelope.from_dict(r["envelope"]),
                 {(str(c), str(k)): bytes(d) for c, k, _cid, d in r["packets"]})
                for r in rows
            ]


def _fleet(tmp_path: Path, monkeypatch, *, skip: bool):
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    roster = {n: Member(incarnation=1, weight=1.0, owner=(n <= 2)) for n in (1, 2, 3)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
        density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
        paged_ingest=True, skip_stale_pull=skip,
    )
    now = [100.0]
    st = FragmentSyncState.genesis(fid, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _LiveTransport(homes["r0"], run_id=RUN, holder_id=100)
    syncer = TrunkSyncer(transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                         bounds=Bounds("ssp", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg, cfg=cfg,
                         views={fid: views}, clock=lambda: now[0])
    syncer.start(now=now[0])
    return homes["r0"], syncer, tr, now, fid, views


def _round(home, syncer, now, fid, views, version, nodes, *, late_from=None):
    """Offers of ``nodes`` for ``version``; with ``late_from`` an offer built for the version before."""
    dig = syncer.state(fid).digest
    for nid in nodes:
        env, pkts = _make_offer(fragment_id=fid, version=version, node_id=nid, incarnation=1, base_digest=dig,
                                views=views, term=syncer.term, seed=700 + 10 * version + nid)
        assert home.submit_envelope(RUN, env, pkts)["accepted"] is True
    if late_from is not None:
        nid, old_digest = late_from
        env, pkts = _make_offer(fragment_id=fid, version=version - 1, node_id=nid, incarnation=1,
                                base_digest=old_digest, views=views, term=syncer.term, seed=900 + version)
        assert home.submit_envelope(RUN, env, pkts)["accepted"] is True, "the relay acknowledges a late offer"
        late_bytes = sum(len(b) for _c, _k, b in pkts)
    else:
        late_bytes = 0
    syncer.tick(now=now[0])
    now[0] += 60.0
    recs = syncer.tick(now=now[0])
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE and recs[0].version == version + 1
    return recs[0], late_bytes


def _run(tmp_path, monkeypatch, skip: bool):
    home, syncer, tr, now, fid, views = _fleet(tmp_path, monkeypatch, skip=skip)
    assert tr.live_pull is skip                       # the syncer marks its own transport, only under the key
    d0 = syncer.state(fid).digest
    rec1, _ = _round(home, syncer, now, fid, views, 0, (1, 2))
    # round 1: nodes 1 and 2 on time; node 3 sends an offer built for version 0, whose round has closed
    rec2, late_bytes = _round(home, syncer, now, fid, views, 1, (1, 2), late_from=(3, d0))
    return home, syncer, rec1, rec2, late_bytes


def test_a_late_offer_is_counted_the_same_way_without_its_bytes(tmp_path: Path, monkeypatch):
    home_a, sync_a, rec1_a, rec2_a, late_bytes = _run(tmp_path / "plain", monkeypatch, skip=False)
    home_b, sync_b, rec1_b, rec2_b, _ = _run(tmp_path / "skip", monkeypatch, skip=True)
    # the same records either way: the late offer is in none of them
    for a, b in ((rec1_a, rec1_b), (rec2_a, rec2_b)):
        assert a.digest == b.digest and a.blob_cid == b.blob_cid
        assert [(c.node_id, c.disposition) for c in a.contributors] == [(c.node_id, c.disposition) for c in b.contributors]
    assert {int(c.node_id) for c in rec2_b.contributors if c.disposition == ACCEPTED} == {1, 2}
    assert all(int(c.node_id) != 3 for c in rec2_b.contributors)
    # refused as stale in both homes; only one of them read its packets
    assert sync_a.metrics["trunk_refused:stale_version"] == sync_b.metrics["trunk_refused:stale_version"] == 1
    assert sync_b.metrics["trunk_stale_payload_skipped"] == 1 and "trunk_stale_payload_skipped" not in sync_a.metrics
    assert home_b.metrics["env_pull_stale_headers"] == 1 and home_b.metrics["env_pull_stale_bytes_withheld"] == float(late_bytes)
    assert "env_pull_stale_headers" not in home_a.metrics and late_bytes > 0
    # The member that sent it has never had an offer authenticated by this home: under the key its
    # header (which nothing signs without the packets) makes nobody live. This line used to pin the
    # opposite, the behaviour the second review's finding F9 describes; a member the home already
    # knows is still kept alive by a late offer
    # (tests/runtime/test_f9_withheld_header_of_an_unheard_member.py).
    assert 3 in sync_a._live and 3 not in sync_b._live and 3 not in sync_b._heard


def test_a_replay_still_reads_every_payload(tmp_path: Path, monkeypatch):
    home, syncer, _rec1, _rec2, _late = _run(tmp_path, monkeypatch, skip=True)
    plain = home.pull_envelopes(RUN, {0: 0})                    # what a takeover replay asks
    live = home.pull_envelopes(RUN, {0: 0}, live_only=True)
    assert len(plain) == len(live) >= 5
    assert all(row["packets"] for row in plain)
    head = int(home.head(RUN, 0)["version"])
    for row in live:
        assert bool(row["packets"]) == (int(row["envelope"]["version"]) >= head)
    assert sum(1 for row in live if not row["packets"]) == len(live) - sum(
        1 for row in plain if int(row["envelope"]["version"]) >= head)


def test_key_is_absent_by_default():
    cfg = SyncerLoopConfig()
    assert cfg.skip_stale_pull is False and "skip_stale_pull" not in cfg.to_dict()
    assert SyncerLoopConfig.from_env({"MESH_TRUNK_SKIP_STALE_PULL": "1"}).skip_stale_pull is True
    assert "MESH_TRUNK_SKIP_STALE_PULL" not in TA.sealed_scale_env({"legacy_trunk_home": {"max_cohort_per_round": 64}})
    assert TA.sealed_scale_env({"legacy_trunk_home": {"skip_stale_pull": True}})["MESH_TRUNK_SKIP_STALE_PULL"] == "1"
    assert "MESH_TRUNK_SKIP_STALE_PULL" not in successor.pins("home", profile="eight-bee-successor-v4")


def test_withheld_offers_leave_the_relays_backlog_count(tmp_path: Path, monkeypatch):
    """The relay's backlog caps count an offer's bytes when it is accepted; a pull that withholds
    the packets must take the same bytes off, or the cap would fill with offers nobody holds."""
    home, syncer, tr, now, fid, views = _fleet(tmp_path, monkeypatch, skip=True)
    home.max_pending_bytes = 1 << 30
    home.max_pending_envelopes = 10_000
    d0 = syncer.state(fid).digest
    _round(home, syncer, now, fid, views, 0, (1, 2))
    _rec2, late_bytes = _round(home, syncer, now, fid, views, 1, (1, 2), late_from=(3, d0))
    assert late_bytes > 0 and home.metrics["env_pull_stale_headers"] == 1
    assert home._pending_bytes.get((RUN, fid), 0) == 0 and home._pending_count.get((RUN, fid), 0) == 0


def test_under_the_key_the_relay_refuses_an_offer_for_a_committed_round(tmp_path: Path, monkeypatch):
    """Without the key the relay acknowledges and stores an offer whose round is already committed
    (the home refuses it later); with it the learner is told stale_version at once and nothing is
    stored. A copy from another relay is never judged this way."""
    home, syncer, tr, now, fid, views = _fleet(tmp_path, monkeypatch, skip=True)
    d0 = syncer.state(fid).digest
    _round(home, syncer, now, fid, views, 0, (1, 2))                     # version 1 is committed
    stored_before = len(home.pull_envelopes(RUN, {0: 0}))

    def late(nid, seed):
        return _make_offer(fragment_id=fid, version=0, node_id=nid, incarnation=1, base_digest=d0,
                           views=views, term=syncer.term, seed=seed)

    env, pkts = late(3, 901)
    ack = home.submit_envelope(RUN, env, pkts, refuse_closed_round=True)
    assert ack["accepted"] is False and ack["reason"] == "stale_version"
    assert home.metrics["env_refused_closed_round"] == 1
    assert len(home.pull_envelopes(RUN, {0: 0})) == stored_before        # nothing was stored
    # an offer for the open round is accepted as always
    env_ok, pkts_ok = _make_offer(fragment_id=fid, version=1, node_id=3, incarnation=1,
                                  base_digest=syncer.state(fid).digest, views=views, term=syncer.term, seed=902)
    assert home.submit_envelope(RUN, env_ok, pkts_ok, refuse_closed_round=True)["accepted"] is True
    # a copy from another relay is stored whatever this relay's head says
    env_p2, pkts_p2 = _make_offer(fragment_id=fid, version=0, node_id=2, incarnation=2, base_digest=d0,
                                  views=views, term=syncer.term, seed=904)
    assert home.submit_envelope(RUN, env_p2, pkts_p2, from_peer=True, refuse_closed_round=True)["accepted"] is True
    # without the argument (the default call): acknowledged and stored, as before
    env_d, pkts_d = _make_offer(fragment_id=fid, version=0, node_id=3, incarnation=3, base_digest=d0,
                                views=views, term=syncer.term, seed=905)
    assert home.submit_envelope(RUN, env_d, pkts_d)["accepted"] is True
    assert home.metrics["env_refused_closed_round"] == 1


def test_a_relay_refuses_closed_rounds_only_when_the_run_seals_the_key(tmp_path: Path, monkeypatch):
    import socket
    from types import SimpleNamespace

    from mesh.runtime.backbone.server import BackboneConfig, serve

    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    try:
        def attach(lth):
            ro = {"run_id": RUN, "trunk_authority": "legacy_home", "legacy_trunk_home": {"expert_lane": True, **lth}}
            svc.dyn_dispatcher = SimpleNamespace(
                context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=ro)),
                close_store_when_idle=lambda store: store.close(),
            )

        assert svc._trunk_skip_stale_sealed(RUN) is False                      # no run object attached
        attach({})
        assert svc._trunk_skip_stale_sealed(RUN) is False                      # default: unchanged
        attach({"skip_stale_pull": False})
        assert svc._trunk_skip_stale_sealed(RUN) is False
        attach({"skip_stale_pull": True})
        assert svc._trunk_skip_stale_sealed(RUN) is True
        assert svc._trunk_skip_stale_sealed("another-run") is False
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)
