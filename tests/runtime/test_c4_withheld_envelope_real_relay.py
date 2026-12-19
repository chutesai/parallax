"""The withheld-envelope cases of ``test_c4_withheld_envelope_mutates_nothing.py`` over the real wire.

Second review, section 6 (stand-ins). That file and ``test_sec2_f9_...`` run the real ``TrunkSyncer``
against a real ``TrunkHome`` object, but through a test transport that calls the relay's methods in
process. What a home reads under sealed ``skip_stale_pull`` in a run comes through
``RelaySyncerTransport`` and the relay's RPCs (the live mark in the pull request, the row returned
without its packets, the parsing of that row), none of which the in-process transport exercises.

Here: the real relay (``serve`` on a port, durable store), the real home transport
(``RelaySyncerTransport``: lease, live pull, publish over RPC), the real ``TrunkSyncer``. Honest
learners submit their offers over the relay's RPC. The attacker has the position the trust model gives
a relay (trusted for availability, NOT for authorship) and nothing else: it writes ONE old-version
envelope row into the relay's own store, naming an honest learner or an absent roster member.
"""
from __future__ import annotations

import socket
from dataclasses import replace

import grpc
import pytest
import torch

from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from tests.runtime.test_trunk_durable_takeover import _make_offer, _views_for

RUN = "run-sec2-c4-real"
VICTIM, ABSENT = 1, 3


class Scene:
    def __init__(self, tmp_path, monkeypatch, **loop_overrides) -> None:
        monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
        for name in ("MESH_TRUNK_AUTH_FILE", "MESH_TRUNK_AUTH_REQUIRED", "MESH_TRUNK_HOME_MAP", "MESH_TRUNK_RELAYS",
                     "MESH_SUCCESSOR_PROFILE"):
            monkeypatch.delenv(name, raising=False)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        self.endpoint = f"127.0.0.1:{port}"
        self.srv, self.svc = serve(BackboneConfig(
            region="r0", self_endpoint=self.endpoint, peers=(), port=port,
            region_endpoints={"r0": self.endpoint}, store_path=str(tmp_path / "r0" / "store.sqlite")))
        self.channel = grpc.insecure_channel(self.endpoint)
        self.stub = pb_grpc.BackboneStub(self.channel)
        self.fid, self.views = 0, _views_for(0)
        roster = {n: Member(incarnation=1, weight=1.0, owner=(n <= 2)) for n in (1, 2, 3)}
        tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
        cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True,
                           debt_density_ratio=0.25)
        loop_cfg = SyncerLoopConfig(
            H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
            density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
            paged_ingest=True, **{"skip_stale_pull": True, **loop_overrides},
        )
        self.now = [100.0]
        st = FragmentSyncState.genesis(self.fid, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA),
                                       views=self.views)
        self.transport = RelaySyncerTransport([self.endpoint], run_id=RUN, holder_id=100, auto_renew=False,
                                              max_attempts=1)
        self.syncer = TrunkSyncer(transport=self.transport, states={self.fid: st}, roster=dict(roster),
                                  throughput=dict(tp), bounds=Bounds("ssp", min_quorum_owners=1), run_epoch=0,
                                  loop_cfg=loop_cfg, cfg=cfg, views={self.fid: self.views}, clock=lambda: self.now[0])
        self.syncer.start(now=self.now[0])
        if loop_cfg.skip_stale_pull:
            assert self.transport.live_pull is True, "the syncer did not mark its real transport for live pulls"
        self.d0 = self.syncer.state(self.fid).digest

    def close(self) -> None:
        self.transport.close()
        self.channel.close()
        self.svc.shutdown()
        self.srv.stop(grace=0.2)

    # -- honest learners: over the relay's RPC
    def offer(self, nid: int, version: int, *, base_digest=None, seed=None, **fields):
        env, pkts = _make_offer(fragment_id=self.fid, version=version, node_id=nid, incarnation=1,
                                base_digest=base_digest or self.syncer.state(self.fid).digest, views=self.views,
                                term=self.syncer.term, seed=seed if seed is not None else 700 + 10 * version + nid)
        if fields:
            env = replace(env, **fields)
        ack = self.stub.TrunkSubmitEnvelope(th.envelope_frames(RUN, env.to_dict(), pkts), timeout=10.0)
        assert ack.accepted, ack
        return env

    def round(self, version: int, nodes):
        for nid in nodes:
            self.offer(nid, version)
        self.syncer.tick(now=self.now[0])
        self.now[0] += 60.0
        recs = self.syncer.tick(now=self.now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE and recs[0].version == version + 1
        return recs[0]

    # -- the attacker: a row of the relay's own store
    def relay_writes_stale_header(self, nid: int, offer_id: str, **forged):
        env, pkts = _make_offer(fragment_id=self.fid, version=0, node_id=nid, incarnation=1, base_digest=self.d0,
                                views=self.views, term=self.syncer.term, seed=4242)
        env = replace(env, offer_id=offer_id, **forged)
        assert self.svc.trunk_home().submit_envelope(RUN, env, pkts)["accepted"] is True


@pytest.fixture()
def scene(tmp_path, monkeypatch):
    s = Scene(tmp_path, monkeypatch)
    try:
        rec1 = s.round(0, (1, 2))
        assert {int(c.node_id) for c in rec1.contributors if c.disposition == ACCEPTED} == {1, 2}
        yield s
    finally:
        s.close()


def _victim_still_merges(s):
    before = dict(s.syncer.metrics)
    rec = s.round(1, (1, 2))
    assert s.syncer.metrics["trunk_stale_payload_skipped"] >= 1, \
        "the forged envelope did not come back from the relay as a withheld row"
    accepted = {int(c.node_id) for c in rec.contributors if c.disposition == ACCEPTED}
    refused = [(int(c.node_id), c.disposition) for c in rec.contributors if c.disposition != ACCEPTED]
    assert VICTIM in accepted, f"honest learner locked out by an unauthenticated header: {accepted} {refused}"
    for key in ("trunk_refused:stale_incarnation", "trunk_refused:stale_generation"):
        assert s.syncer.metrics.get(key, 0) == before.get(key, 0)


def test_forged_incarnation_does_not_lock_out_the_learner(scene):
    scene.relay_writes_stale_header(VICTIM, "forged-inc", incarnation=1 << 40)
    _victim_still_merges(scene)
    assert int(scene.syncer.roster[VICTIM].incarnation) == 1
    assert scene.syncer.metrics.get("trunk_incarnation_bump", 0) == 0


def test_forged_generation_does_not_lock_out_the_learner(scene):
    scene.relay_writes_stale_header(VICTIM, "forged-gen", fragment_generation=1 << 60)
    _victim_still_merges(scene)
    assert scene.syncer._generations[scene.fid].get(f"{VICTIM}:1", 0) == 0
    assert scene.syncer.metrics.get("trunk_fragment_generation_bump", 0) == 0


def test_forged_step_time_of_an_absent_member_is_not_recorded(scene):
    scene.relay_writes_stale_header(ABSENT, "forged-step", step_s=86_400.0)
    scene.round(1, (1, 2))
    assert scene.syncer.metrics["trunk_stale_payload_skipped"] >= 1
    assert scene.syncer._live.get(ABSENT, (0.0, 0.0))[0] != 86_400.0
    assert ABSENT not in scene.syncer._clocks[scene.fid]._reported
    assert ABSENT not in scene.syncer._pacing_reports


def test_header_naming_an_absent_member_marks_nobody_live_or_heard(scene):
    assert ABSENT not in scene.syncer._live
    scene.relay_writes_stale_header(ABSENT, "forged-absent")
    scene.round(1, (1, 2))
    assert scene.syncer.metrics["trunk_stale_payload_skipped"] >= 1
    assert ABSENT not in scene.syncer._live and ABSENT not in scene.syncer._heard
    assert int(scene.syncer.roster[ABSENT].incarnation) == 1


def test_header_of_another_run_epoch_marks_nobody_live(scene):
    scene.relay_writes_stale_header(ABSENT, "forged-epoch", run_epoch=7)
    scene.round(1, (1, 2))
    assert ABSENT not in scene.syncer._live and ABSENT not in scene.syncer._heard
