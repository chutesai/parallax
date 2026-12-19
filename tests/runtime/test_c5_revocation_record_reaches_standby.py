"""End to end: a validator-signed revocation reaches an offer that waits in standby.

The companion file drives ``TrunkSyncer.revoke_node`` directly. Here nothing calls it by hand:
two identities are admitted by validator-quorum records, both send offers, and both are then
revoked by validator-quorum records written to the admission log. The home learns of it the way
it does in a run (the dynamic roster tracker reads the log during a tick). One of the two offers
was admitted, the other waited in standby behind the cohort cap. Before the fix the revocation
removed the admitted one, which made room, and the close promoted and MERGED the standby offer
of the other revoked identity.

Real syncer, real roster tracker, real admission and revocation records with real validator
signatures, and the REAL control store binary under the admission log (second review, section 6: this
file used the in-memory stand-in of the tracker's own tests, and a claim about revocation is a claim
about what the store's log says at a revision). The relay between learners and home is the in-memory
transport of the tracker's tests: the offers here are honest in form, what is tested is what the home
does with them once the log revokes their authors.
"""
from __future__ import annotations

import time

import torch
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.runtime.backbone import trunk_auth as ta
from mesh.runtime.canonical_root import Bounds
from mesh.runtime.trunk_syncer.dynamic_roster import DynamicRosterTracker
from mesh.runtime.trunk_syncer.merge import CLS_RDA, SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, pub_digest
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE
from mesh.wire import ids
from tests.runtime.test_trunk_dynamic_roster import _FakeClock, _make_offer, _make_run_object, _make_view, _MemTransport
from tests.control._real_etcd import running_etcd


def _admit(ro, reader, quorum_seeds, capacity_class: str, now_ms: int):
    pub = bytes(SigningKey.generate().verify_key)
    pid = ids.participant_id(pub)
    rec = OA.build_admission_record(
        run_object=ro, participant_id=pid, node_pubkey=pub, capacity_class=capacity_class,
        incarnation_min=1, incarnation_max=50, admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
        attestation_digest=b"\x00" * 32, validator_seeds=quorum_seeds,
    )
    reader.put_admission_record(rec, pid, now_ms=now_ms)
    return pid, ta.node_id_for_pubkey(pub)


def test_two_revoked_identities_one_admitted_one_in_standby_neither_is_merged(tmp_path):
    with running_etcd(tmp_path, name="c5rev") as (store, _url, _proc):
        _scene(store)


def _scene(store):
    ro, val_seeds = _make_run_object()
    quorum_seeds = {"val-0": val_seeds["val-0"], "val-1": val_seeds["val-1"]}
    reader = OA.OpenAdmissionStoreReader(store, ro)
    clk = _FakeClock(1000.0)
    tracker = DynamicRosterTracker.from_open_admission(ro, store, poll_interval_s=0.0, store_grace_s=30.0, clock=clk)
    transport = _MemTransport()
    views = _make_view(64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, slack_steps=4, min_cohort=1, quorum_owners=1, small_fleet_cohort=True,
        dynamic_roster=True, evict_silent_periods=2.0, close_budget="10", step_s_init=1.0,
        deadline_participation=False, max_cohort_per_round=2,
    )
    syncer = TrunkSyncer(
        transport=transport, states={0: st0}, roster={}, throughput={},
        bounds=Bounds(bounds_id="test-dyn", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=1),
        views={0: views}, clock=clk, roster_tracker=tracker,
    )
    syncer.start(clk())

    now_ms = int(time.time() * 1000)
    pid_owner, nid_owner = _admit(ro, reader, quorum_seeds, "spark-gb10-128", now_ms)
    pid_h1, nid_h1 = _admit(ro, reader, quorum_seeds, "m5max-128", now_ms)      # hostile identity 1
    pid_h2, nid_h2 = _admit(ro, reader, quorum_seeds, "m5max-128", now_ms)      # hostile identity 2
    tracker.owner_node_ids.add(nid_owner)

    # arrival order: the owner, hostile 1 (fills the cap of 2), hostile 2 (waits in standby)
    for nid, value in ((nid_owner, 0.1), (nid_h1, 0.4), (nid_h2, 0.4)):
        env, pkts = _make_offer(node_id=nid, version=0, base_digest=st0.digest, view=views[CLS_RDA],
                                delta=torch.full((64,), value))
        transport.submit(env, pkts)
    assert syncer.tick(clk.advance(1.0)) == []                 # ingested, round still open
    rnd = syncer._rounds[0]
    assert {int(a.env.node_id) for a in rnd.admitted.values()} == {nid_owner, nid_h1}
    assert {int(a.env.node_id) for a in rnd.standby.values()} == {nid_h2}

    # the validators revoke both hostile identities
    for pid in (pid_h1, pid_h2):
        rev = OA.build_revocation_record(run_object=ro, participant_id=pid, revoked_at_ms=now_ms + 1000,
                                         reason="operator-revoke", validator_seeds=quorum_seeds, min_incarnation=1)
        reader.put_revocation_record(rev, pid)

    recs = syncer.tick(clk.advance(11.0))                       # the tracker reads the log; the round closes
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
    accepted = {int(c.node_id) for c in recs[0].contributors if c.disposition == ACCEPTED}
    assert accepted == {nid_owner}, (
        f"a revoked identity was merged: hostile1={nid_h1 in accepted} hostile2(standby)={nid_h2 in accepted}")
    refused = {int(c.node_id): c.disposition for c in recs[0].contributors if c.disposition != ACCEPTED}
    assert refused == {nid_h1: "rejected:revoked", nid_h2: "rejected:revoked"}
    assert nid_h1 not in syncer.roster and nid_h2 not in syncer.roster
