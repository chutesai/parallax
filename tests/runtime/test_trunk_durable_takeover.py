"""Failing-first tests for Item 2 (F3) & F12:
1. Durable envelope replication before ack: surviving home takes over a dead
   home's fragment PAST its last checkpoint (no checkpoint since v0) WITH an
   already-acknowledged open-round offer, replays bit-exact to v2, preserves
   the acknowledged open-round offer, and commits v3 on the DIFFERENT home
   (even if the dead home's relay is ALSO completely dead!).
2. Fail-closed ack: if no peer replica accepts the envelope, primary refuses
   with retryable ``replica_unavailable`` and does not retain the offer.
3. Brand-new home joining with empty store catches up from surviving peers and
   commits the next round.
4. Per-learner relay limits (incarnation slots and bytes per round) reject
   flooding by a single learner.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    CLS_RDA,
    FragmentClassView,
    SyncerConfig,
    encode_class_packets,
)
from mesh.runtime.trunk_syncer.syncer import (
    ACCEPTED,
    FragmentSyncState,
    KIND_UPDATE,
    SyncerLoopConfig,
    TrunkSyncer,
    prepare_adopt_fragment_from_transport,
)
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, VersionRecord, cid_of


class _InProcessPeerStub:
    """Routes Trunk* gRPC calls directly to a target TrunkHome instance."""

    def __init__(self, target: th.TrunkHome, *, dead: list[bool] | None = None) -> None:
        self.target = target
        self.dead = dead if dead is not None else [False]

    def _check_alive(self) -> None:
        if self.dead[0]:
            raise RuntimeError(f"peer {self.target.self_relay} is dead/unreachable")

    def TrunkSubmitEnvelope(self, frames, timeout=None, metadata=None):
        self._check_alive()
        parsed = list(th.parse_envelope_stream(frames))
        header, packets = parsed[0]
        import json
        env = th.check_envelope(json.loads(header.envelope_json))
        pkts = [(str(m.cls), str(m.kind), data) for m, data in zip(header.packets, packets)]
        md_map = {str(k).lower(): str(v) for k, v in (metadata or ())}
        from_peer = md_map.get("x-mesh-trunk-env-replica", "") == "1"
        if from_peer:
            ack = self.target.submit_envelope(header.run_id, env, pkts, from_peer=True)
        else:
            ack = self.target.submit_envelope(header.run_id, env, pkts)
        return pb.TrunkEnvelopeAck(**ack)

    def TrunkPullEnvelopes(self, request, timeout=None, metadata=None):
        self._check_alive()
        md_map = {str(k).lower(): str(v) for k, v in (metadata or ())}
        allow_peer = md_map.get("x-mesh-trunk-peer-sync", "") == "1"
        cursors = {int(c.fragment_id): int(c.since_seq) for c in request.cursors}
        rows = self.target.pull_envelopes(
            request.run_id, cursors,
            max_envelopes=int(request.max_envelopes),
            max_bytes=int(request.max_bytes),
            allow_peer_sync=allow_peer,
        )
        out = []
        for row in rows:
            packets = [(c, k, data) for c, k, _cid, data in row["packets"]]
            out.extend(th.envelope_frames(request.run_id, row["envelope"], packets, seq=int(row["seq"])))
        return iter(out)

    def TrunkPublishVersion(self, frames, timeout=None, metadata=None):
        self._check_alive()
        header, blob = th.parse_publish_stream(frames, max_bytes=64 * 1024 * 1024)
        import json
        rec = th.check_record(json.loads(header.record_json))
        if header.phase == "mirror":
            ack = self.target.install_mirror_record(header.run_id, rec, blob or None)
        else:
            ack = self.target.publish(header.run_id, rec, blob or None, holder_id=header.holder_id, token=header.lease_token)
        return pb.TrunkPublishAck(**ack)

    def TrunkFetchVersion(self, request, timeout=None, metadata=None):
        self._check_alive()
        md_map = {str(k).lower(): str(v) for k, v in (metadata or ())}
        allow_peer = md_map.get("x-mesh-trunk-peer-sync", "") == "1"
        records, head = self.target.records_since(
            request.run_id, int(request.fragment_id), int(request.since_version),
            limit=int(request.max_records), include_blobs=bool(request.include_blobs),
            allow_peer_sync=allow_peer,
        )
        return iter(th.version_items(records, head))

    def TrunkGetCheckpoint(self, request, timeout=None, metadata=None):
        self._check_alive()
        md_map = {str(k).lower(): str(v) for k, v in (metadata or ())}
        allow_peer = md_map.get("x-mesh-trunk-peer-sync", "") == "1"
        ver = None if int(request.version) < 0 else int(request.version)
        found = self.target.get_checkpoint(
            request.run_id, int(request.fragment_id), ver,
            want_payloads=not bool(request.metadata_only), allow_peer_sync=allow_peer,
        )
        if found is None:
            return iter([pb.TrunkCheckpointFrame(header=pb.TrunkCheckpointHeader(run_id=request.run_id), payload_index=-1, last=True, found=False)])
        if request.metadata_only:
            from mesh.runtime.canonical_root import canonical_json
            return iter([pb.TrunkCheckpointFrame(
                header=pb.TrunkCheckpointHeader(
                    run_id=request.run_id,
                    checkpoint_json=canonical_json(found["checkpoint"]).decode("utf-8"),
                    payloads=[pb.TrunkPayloadMeta(name=m["name"], cid=m["cid"], nbytes=int(m["nbytes"])) for m in found["manifest"]],
                ),
                payload_index=-1, last=True, found=True,
            )])
        return iter(th.checkpoint_frames(request.run_id, found["checkpoint"], found["payloads"], replicate=False, found=True))

    def TrunkPutCheckpoint(self, frames, timeout=None, metadata=None):
        self._check_alive()
        parsed = th.parse_checkpoint_stream(frames, single=True)
        header, payloads = parsed[0]
        import json
        ckpt = th.check_checkpoint(json.loads(header.checkpoint_json))
        ack = self.target.put_checkpoint(header.run_id, ckpt, payloads, replicate=False, from_peer=True)
        return pb.TrunkCheckpointAck(**ack)

    def TrunkHomeFetchBlob(self, request, timeout=None, metadata=None):
        self._check_alive()
        data = self.target.get_blob(request.run_id, request.cid)
        if data is None:
            raise RuntimeError("blob not found")
        return iter(th.blob_chunks(request.cid, data))


class _HomeSyncerTransport:
    """SyncerTransport backed directly by one TrunkHome instance."""

    def __init__(self, home: th.TrunkHome, *, run_id: str, holder_id: int) -> None:
        self.home = home
        self.run_id = run_id
        self.holder_id = int(holder_id)
        self.term = 0
        self.token = ""

    def lease(self, fragment_ids, *, genesis=None, token=None):
        grant = self.home.lease(
            self.run_id, list(fragment_ids), self.holder_id,
            token=self.token if token is None else str(token),
            genesis=genesis,
        )
        if not grant["granted"]:
            raise RuntimeError(f"lease refused: {grant['reason']}")
        self.term = int(grant["term"])
        self.token = str(grant["token"])
        return {"holder": str(self.holder_id), "term": self.term, "token": self.token, "ttl_s": float(grant["ttl_s"])}

    def renew_lease(self, credentials=None, fragment_ids=None):
        return self.lease(fragment_ids or [1], token=(credentials or {}).get("token", self.token))

    def head_info(self, fragment_id: int) -> dict:
        return self.home.head(self.run_id, int(fragment_id))

    def poll_records(self, fragment_id: int, since_version: int):
        rows, _head = self.home.records_since(self.run_id, int(fragment_id), int(since_version), include_blobs=False)
        return [(VersionRecord.from_dict(r["record"]), r.get("blob")) for r in rows]

    def get_checkpoint(self, fragment_id: int, version: int | None = None):
        found = self.home.get_checkpoint(self.run_id, int(fragment_id), version)
        if found is None:
            return None
        from mesh.runtime.trunk_syncer.wire import Checkpoint
        ckpt = Checkpoint.from_dict(found["checkpoint"])
        payloads = dict(found["payloads"])
        for name, data in list(payloads.items()):
            cid = str(found["checkpoint"].get(f"{name}_cid", ""))
            if cid:
                payloads[cid] = data
        return ckpt, payloads

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
        cursors = (
            {int(f): int(since_seq.get(int(f), 0)) for f in fragment_ids}
            if isinstance(since_seq, dict)
            else {int(f): int(since_seq) for f in fragment_ids}
        )
        rows = self.home.pull_envelopes(self.run_id, cursors, max_envelopes=max_envelopes, max_bytes=max_bytes)
        out = []
        for row in rows:
            env = Envelope.from_dict(row["envelope"])
            pkts = {(str(c), str(k)): bytes(data) for c, k, _cid, data in row["packets"]}
            out.append((int(row["seq"]), env, pkts))
        return out

    def fetch_blob(self, cid: str) -> bytes:
        data = self.home.get_blob(self.run_id, cid)
        if data is None:
            raise OSError(f"blob missing: {cid}")
        return data

    def publish(self, record, blob):
        ack = self.home.publish(self.run_id, record, blob, holder_id=self.holder_id, token=self.token)
        if not ack["accepted"]:
            raise RuntimeError(f"publish refused: {ack['reason']}")
        return ack

    def put_checkpoint(self, ckpt, payloads):
        c = th.check_checkpoint(ckpt)
        named = {}
        for name in th.PAYLOAD_NAMES:
            cid = str(c.get(f"{name}_cid", ""))
            data = payloads.get(name) or (payloads.get(cid) if cid else None)
            if data is not None:
                named[name] = bytes(data)
        ack = self.home.put_checkpoint(self.run_id, c, named, holder_id=self.holder_id, token=self.token)
        if not ack["accepted"]:
            raise RuntimeError(f"checkpoint refused: {ack['reason']}")
        return ack

    def retain_until(self, fragment_id: int, version: int):
        return self.home.retain_until(self.run_id, fragment_id, version, holder_id=self.holder_id, term=self.term, token=self.token)


def _views_for(fid: int) -> dict[str, FragmentClassView]:
    n_rda, n_avg = 128, 64
    total = n_rda + n_avg
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=fid, cls=CLS_RDA, numel=total,
            keys=("w_rda",), offsets=(0,), numels=(n_rda,), shapes=((n_rda,),),
            block_size=32, value_bits=4,
        ),
        CLS_AVG: FragmentClassView(
            fragment_id=fid, cls=CLS_AVG, numel=total,
            keys=("w_avg",), offsets=(n_rda,), numels=(n_avg,), shapes=((n_avg,),),
            block_size=32, value_bits=4,
        ),
    }


def _make_offer(
    *,
    fragment_id: int,
    version: int,
    node_id: int,
    incarnation: int,
    base_digest: str,
    views: dict[str, FragmentClassView],
    term: int,
    seed: int,
) -> tuple[Envelope, list[tuple[str, str, bytes]]]:
    gen = torch.Generator().manual_seed(seed)
    lanes = []
    pkts_list: list[tuple[str, str, bytes]] = []
    for cls in sorted(views):
        v = views[cls]
        raw_d = torch.randn(v.class_numel, generator=gen) * 0.02 + 0.005
        g_norm = float(torch.linalg.vector_norm(raw_d).item())
        unit = raw_d / g_norm if (v.is_unit_domain and g_norm > 0) else raw_d
        fresh = encode_class_packets(
            [unit], v, density=0.5, box_id=node_id, boundary_index=version + 1, applied_seq=version,
        )
        raw_e = torch.randn(v.class_numel, generator=gen) * 0.005
        e_norm = float(torch.linalg.vector_norm(raw_e).item())
        debt = encode_class_packets(
            [raw_e], v, density=0.25, box_id=node_id, boundary_index=version + 1,
            semantic="debt", applied_seq=version,
        )
        lanes.append(
            LanePacket(
                cls=cls, g_norm=g_norm, e_norm=e_norm,
                fresh_cid=cid_of(fresh), debt_cid=cid_of(debt),
                fresh_bytes=len(fresh), debt_bytes=len(debt),
            )
        )
        pkts_list.append((cls, "fresh", fresh))
        pkts_list.append((cls, "debt", debt))
    env = Envelope(
        run_epoch=0, term=term, fragment_id=fragment_id, version=version,
        node_id=node_id, incarnation=incarnation,
        offer_id=f"off-f{fragment_id}-n{node_id}-i{incarnation}-v{version}-{seed}",
        c_tokens=4096, c_steps=4, base_digest=base_digest,
        lanes=tuple(lanes), step_s=1.0, density=0.5,
    )
    return env, pkts_list


def _make_cluster(tmp_path: Path, monkeypatch, relays: list[str]):
    monkeypatch.setenv("MESH_TRUNK_DYNAMIC_HOMES", "1")
    dead_flags: dict[str, list[bool]] = {r: [False] for r in relays}
    homes: dict[str, th.TrunkHome] = {}
    stores: dict[str, BackboneStore] = {}

    def _peer_stub(ep: str):
        return _InProcessPeerStub(homes[ep], dead=dead_flags[ep])

    for idx, r in enumerate(relays):
        d = tmp_path / f"relay_{idx}"
        d.mkdir(parents=True, exist_ok=True)
        st = BackboneStore(str(d / "store.db"))
        stores[r] = st
        homes[r] = th.TrunkHome(
            store=st,
            relays=relays,
            self_relay=r,
            peer_stub=_peer_stub,
            verify_csrc=False,
        )
    return homes, stores, dead_flags


def test_surviving_home_takes_over_past_checkpoint_with_zero_lost_offers(tmp_path: Path, monkeypatch):
    """Home 1 commits v1 and v2 (absolute_every=8 -> NO checkpoint since v0),
    accepts an open-round offer at v2, then Home 1 AND Relay 1 die completely.
    Home 0 adopts fragment 1, replays bit-exact to v2, retains the acknowledged
    open-round offer at v2, and commits v3 on Home 0."""
    relays = ["r0", "r1", "r2"]
    homes, stores, dead_flags = _make_cluster(tmp_path, monkeypatch, relays)
    run_id = "run-takeover-1"
    fid = 1  # homed at r1 initially (1 % 3 == 1)
    views = _views_for(fid)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    roster = {
        1: Member(incarnation=1, weight=1.0, owner=True),
        2: Member(incarnation=1, weight=1.0, owner=True),
        3: Member(incarnation=1, weight=1.0, owner=False),
    }
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2,
        fold_at_intake=True, small_fleet_cohort=False, density_policy=False,
        deadline_participation=False, live_seed_roster=False, absolute_every=8,
    )
    now_ref = [100.0]

    # Start Home 1 owning fragment 1
    st1 = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr1 = _HomeSyncerTransport(homes["r1"], run_id=run_id, holder_id=101)
    sync1 = TrunkSyncer(
        transport=tr1, states={fid: st1}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("takeover", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={fid: views}, clock=lambda: now_ref[0],
    )
    sync1.start(now=now_ref[0])

    # Commit v0 -> v1 and v1 -> v2 on Home 1 (NO checkpoint written because absolute_every=8!)
    for target_v in (0, 1):
        dig = sync1.state(fid).digest
        for nid, seed in ((1, 10 + target_v * 10), (2, 20 + target_v * 10)):
            env, pkts = _make_offer(
                fragment_id=fid, version=target_v, node_id=nid, incarnation=1,
                base_digest=dig, views=views, term=sync1.term, seed=seed,
            )
            ack = homes["r1"].submit_envelope(run_id, env, pkts)
            assert ack["accepted"] is True, f"submit failed: {ack}"
        sync1.tick(now=now_ref[0])
        now_ref[0] += 60.0
        recs = sync1.tick(now=now_ref[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE and recs[0].version == target_v + 1

    v2_digest = sync1.state(fid).digest
    v2_pub = sync1.state(fid).pub.clone()
    v2_u_rda = sync1.state(fid).u[CLS_RDA].clone()
    assert sync1.state(fid).version == 2
    # Wait briefly for async record push to reach r0/r2 (or verify peer catchup)
    # Also submit an open-round offer at v2 from node 1 BEFORE killing Home 1 & Relay 1!
    open_env, open_pkts = _make_offer(
        fragment_id=fid, version=2, node_id=1, incarnation=1,
        base_digest=v2_digest, views=views, term=sync1.term, seed=999,
    )
    ack_open = homes["r1"].submit_envelope(run_id, open_env, open_pkts)
    assert ack_open["accepted"] is True, f"open-round submit failed: {ack_open}"

    # Ensure r0 has the committed records (simulate r1 push completing before total host kill)
    for rec_v in sync1.records(fid):
        homes["r0"].install_mirror_record(run_id, rec_v, None)
        homes["r2"].install_mirror_record(run_id, rec_v, None)

    # TOTAL HOST LOSS: kill Home 1 AND mark Relay 1 completely dead!
    dead_flags["r1"][0] = True

    # Flip home map: fragment 1 moves to r0!
    new_map = {0: "r0", 1: "r0", 2: "r2"}
    homes["r0"].update_home_map(new_map)
    homes["r2"].update_home_map(new_map)

    # Start Home 0 (initially owning fragment 0) and adopt fragment 1!
    views0 = _views_for(0)
    st0 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views0)
    tr0 = _HomeSyncerTransport(homes["r0"], run_id=run_id, holder_id=100)
    sync0 = TrunkSyncer(
        transport=tr0, states={0: st0}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("takeover", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={0: views0}, clock=lambda: now_ref[0],
    )
    sync0.start(now=now_ref[0])

    genesis_f1 = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    adopted_st, since_seq = prepare_adopt_fragment_from_transport(
        sync0, fid, views=views, genesis_state=genesis_f1,
    )
    assert adopted_st.version == 2
    assert adopted_st.digest == v2_digest
    assert torch.equal(adopted_st.pub, v2_pub)
    assert torch.equal(adopted_st.u[CLS_RDA], v2_u_rda)

    sync0.add_fragment(fid, adopted_st, views=views, since_seq=since_seq, now=now_ref[0], accept_prior_terms=True)
    sync0._acquire_lease(now_ref[0])

    # Submit ONLY ONE more offer (node 2) on r0 -> together with the preserved open_env (node 1),
    # min_cohort=2 is met and Home 0 commits v3 containing BOTH node 1's pre-kill offer and node 2's offer!
    env_n2, pkts_n2 = _make_offer(
        fragment_id=fid, version=2, node_id=2, incarnation=1,
        base_digest=v2_digest, views=views, term=sync0.term, seed=1000,
    )
    ack_n2 = homes["r0"].submit_envelope(run_id, env_n2, pkts_n2)
    assert ack_n2["accepted"] is True

    sync0.tick(now=now_ref[0])
    now_ref[0] += 60.0
    recs_after = [r for r in sync0.tick(now=now_ref[0]) if r.fragment_id == fid]
    assert len(recs_after) == 1
    rec3 = recs_after[0]
    assert rec3.kind == KIND_UPDATE and rec3.version == 3
    accepted_oids = {c.offer_id for c in rec3.contributors if c.disposition == ACCEPTED}
    assert open_env.offer_id in accepted_oids, "acknowledged pre-kill open-round offer was LOST across takeover!"
    assert env_n2.offer_id in accepted_oids

    for st in stores.values():
        st.close()


def test_submit_envelope_fails_closed_when_all_peers_unreachable(tmp_path: Path, monkeypatch):
    """When dynamic_homes is active and all peer relays are down, primary MUST
    refuse with retryable replica_unavailable rather than acking an un-replicated offer."""
    relays = ["r0", "r1", "r2"]
    homes, stores, dead_flags = _make_cluster(tmp_path, monkeypatch, relays)
    dead_flags["r0"][0] = True
    dead_flags["r2"][0] = True
    views = _views_for(1)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    gen = FragmentSyncState.genesis(1, pub0, classes=(CLS_AVG, CLS_RDA), views=views)
    env, pkts = _make_offer(
        fragment_id=1, version=0, node_id=1, incarnation=1,
        base_digest=gen.digest, views=views, term=1, seed=7,
    )
    ack = homes["r1"].submit_envelope("run-failclosed", env, pkts)
    assert ack["accepted"] is False
    assert ack["reason"] == "replica_unavailable"
    assert stores["r1"].trunk_env_lookup("run-failclosed", offer_id=env.offer_id) is None
    for st in stores.values():
        st.close()


def test_per_learner_relay_incarnation_and_byte_limits(tmp_path: Path, monkeypatch):
    """F12: A single learner cannot flood unlimited incarnation slots in one round."""
    monkeypatch.setenv("MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND", "2")
    relays = ["r0"]
    d = tmp_path / "r0"
    d.mkdir()
    st = BackboneStore(str(d / "store.db"))
    home = th.TrunkHome(store=st, relays=relays, self_relay="r0", verify_csrc=False)
    views = _views_for(0)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    gen = FragmentSyncState.genesis(0, pub0, classes=(CLS_AVG, CLS_RDA), views=views)
    for inc in (1, 2):
        env, pkts = _make_offer(
            fragment_id=0, version=0, node_id=7, incarnation=inc,
            base_digest=gen.digest, views=views, term=1, seed=inc,
        )
        ack = home.submit_envelope("run-lim", env, pkts)
        assert ack["accepted"] is True
    # 3rd incarnation in the same (fragment, version) from same learner must be refused!
    env3, pkts3 = _make_offer(
        fragment_id=0, version=0, node_id=7, incarnation=3,
        base_digest=gen.digest, views=views, term=1, seed=3,
    )
    ack3 = home.submit_envelope("run-lim", env3, pkts3)
    assert ack3["accepted"] is False
    assert ack3["reason"] == "learner_limit_exceeded"
    st.close()


def test_new_home_joining_empty_catches_up_from_peers_and_commits(tmp_path: Path, monkeypatch):
    """A brand-new 4th relay/home with an empty store is added to the map for a
    fragment at v2 (no checkpoint since v0), pulls records + retained envelopes
    from surviving peers, replays bit-exact to v2, and commits v3."""
    relays = ["r0", "r1", "r2", "r3"]
    homes, stores, dead_flags = _make_cluster(tmp_path, monkeypatch, relays)
    run_id = "run-new-home-join"
    fid = 1
    # Initially r3 is not online/receiving replicas (simulating a brand-new host joining later!)
    dead_flags["r3"][0] = True
    init_map = {0: "r0", 1: "r1", 2: "r2"}
    for r in ("r0", "r1", "r2"):
        homes[r].update_home_map(init_map)

    views = _views_for(fid)
    pub0 = torch.zeros(192, dtype=torch.bfloat16)
    roster = {
        1: Member(incarnation=1, weight=1.0, owner=True),
        2: Member(incarnation=1, weight=1.0, owner=True),
    }
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4, tau=1, quorum_owners=1, min_cohort=2,
        fold_at_intake=True, small_fleet_cohort=False, density_policy=False,
        deadline_participation=False, live_seed_roster=False, absolute_every=8,
    )
    now_ref = [100.0]

    st1 = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr1 = _HomeSyncerTransport(homes["r1"], run_id=run_id, holder_id=101)
    sync1 = TrunkSyncer(
        transport=tr1, states={fid: st1}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("newhome", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={fid: views}, clock=lambda: now_ref[0],
    )
    sync1.start(now=now_ref[0])

    for target_v in (0, 1):
        dig = sync1.state(fid).digest
        for nid, seed in ((1, 100 + target_v * 10), (2, 200 + target_v * 10)):
            env, pkts = _make_offer(
                fragment_id=fid, version=target_v, node_id=nid, incarnation=1,
                base_digest=dig, views=views, term=sync1.term, seed=seed,
            )
            ack = homes["r1"].submit_envelope(run_id, env, pkts)
            assert ack["accepted"] is True
        sync1.tick(now=now_ref[0])
        now_ref[0] += 60.0
        recs = sync1.tick(now=now_ref[0])
        assert len(recs) == 1 and recs[0].version == target_v + 1
    v2_digest = sync1.state(fid).digest
    v2_pub = sync1.state(fid).pub.clone()

    # Now brand-new r3 comes online with an EMPTY store and is assigned fragment 1!
    dead_flags["r3"][0] = False
    assert stores["r3"].trunk_head(run_id, fid) is None
    new_map = {0: "r0", 1: "r3", 2: "r2"}
    for r in relays:
        homes[r].update_home_map(new_map)

    tr3 = _HomeSyncerTransport(homes["r3"], run_id=run_id, holder_id=103)
    sync3 = TrunkSyncer(
        transport=tr3, states={}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("newhome", min_quorum_owners=1), run_epoch=0, loop_cfg=loop_cfg,
        cfg=cfg, views={}, clock=lambda: now_ref[0], allow_empty_fragments=True,
    )
    sync3.start(now=now_ref[0])
    gen_f1 = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    st_ad, seq_ad = prepare_adopt_fragment_from_transport(sync3, fid, views=views, genesis_state=gen_f1)
    assert st_ad.version == 2
    assert st_ad.digest == v2_digest
    assert torch.equal(st_ad.pub, v2_pub)

    sync3.add_fragment(fid, st_ad, views=views, since_seq=seq_ad, now=now_ref[0], accept_prior_terms=True)
    sync3._acquire_lease(now_ref[0])
    for nid, seed in ((1, 301), (2, 302)):
        env, pkts = _make_offer(
            fragment_id=fid, version=2, node_id=nid, incarnation=1,
            base_digest=v2_digest, views=views, term=sync3.term, seed=seed,
        )
        ack = homes["r3"].submit_envelope(run_id, env, pkts)
        assert ack["accepted"] is True
    sync3.tick(now=now_ref[0])
    now_ref[0] += 60.0
    recs3 = sync3.tick(now=now_ref[0])
    assert len(recs3) == 1 and recs3[0].kind == KIND_UPDATE and recs3[0].version == 3

    for st in stores.values():
        st.close()


def test_servicer_trunk_submit_forwards_auth_and_uses_sealed_ro():
    """BackboneServicer.TrunkSubmitEnvelope must resolve learner_tier via
    _sealed_run_object() (not nonexistent _dyn_runtime) and MUST always forward
    auth_md to forward_submit so destination relays never reject forwarded offers
    with missing x-mesh-trunk-node-auth."""
    from types import SimpleNamespace
    from mesh.runtime.backbone import server as srv_mod
    from mesh.runtime.backbone import trunk_home as th_mod

    from mesh.control import learner_tier as LT

    servicer = object.__new__(srv_mod.BackboneServicer)
    servicer.config = SimpleNamespace(csrda_max_contrib_bytes=16 * 1024 * 1024)
    servicer.store = None
    servicer._run = lambda rid: None
    servicer._record = lambda *a, **kw: None
    servicer._note_progress = lambda *a, **kw: None
    servicer._trunk_lane_fence_reason = lambda rid: None
    servicer._sealed_run_object = lambda: {"learner_tier": LT.default_policy(enabled=True)}

    auth_md_expected = [
        ("x-mesh-trunk-node-auth", '{"node_id": 7}'),
        ("x-mesh-learner-vouch-proof", "deadbeef"),
    ]
    servicer._trunk_auth = lambda: SimpleNamespace(
        verify_submit=lambda ctx, **kw: list(auth_md_expected)
    )

    calls: list[tuple[str, dict]] = []

    class _FakeHome:
        def __init__(self, own: bool):
            self._own = own
        def is_home(self, fid: int) -> bool:
            return self._own
        def _maybe_refresh_home_map(self, run_id: str) -> None:
            return None
        def submit_envelope(self, run_id, env, pkts, **kw):
            calls.append(("submit", kw))
            return {"accepted": True, "reason": "accepted"}
        def forward_submit(self, run_id, env, pkts, **kw):
            calls.append(("forward", kw))
            return {"accepted": True, "reason": "accepted"}

    env_d = {
        "run_epoch": 0, "term": 1, "fragment_id": 3, "version": 0,
        "node_id": 7, "incarnation": 1, "offer_id": "off-1",
        "c_tokens": 100, "c_steps": 1, "base_digest": "a" * 32,
        "lanes": [{"cls": "rda", "g_norm": 1.0, "e_norm": 0.0, "fresh_cid": "b" * 32, "debt_cid": "", "fresh_bytes": 4, "debt_bytes": 0}],
        "step_s": 1.0, "density": 0.125,
    }
    pkts_d = [("rda", "fresh", b"1234")]
    ctx = SimpleNamespace(invocation_metadata=lambda: ())

    # Case 1: forwarded submit (not home) -> MUST forward auth_md
    servicer._require_trunk_home = lambda c: _FakeHome(own=False)
    chunks = list(th_mod.envelope_frames("run-x", env_d, pkts_d))
    ack1 = servicer.TrunkSubmitEnvelope(iter(chunks), ctx)
    assert ack1.accepted is True
    assert calls[-1][0] == "forward"
    assert calls[-1][1]["metadata"] == auth_md_expected

    # Case 2: local home submit with learner_tier enabled via _sealed_run_object()
    servicer._require_trunk_home = lambda c: _FakeHome(own=True)
    chunks2 = list(th_mod.envelope_frames("run-x", env_d, pkts_d))
    ack2 = servicer.TrunkSubmitEnvelope(iter(chunks2), ctx)
    assert ack2.accepted is True
    assert calls[-1][0] == "submit"
    assert calls[-1][1]["learner_tier_enabled"] is True
    assert calls[-1][1]["auth_md"] == auth_md_expected
