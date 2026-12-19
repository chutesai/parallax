"""Failing-first regression tests for Item 1 (F7): fetch-failed offers must be
recorded as rejected (weight 0.0), never ACCEPTED, and replay must stay exact
even if the missing blob later becomes available.
"""
from __future__ import annotations

import torch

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
    KIND_NOOP,
    KIND_UPDATE,
    REASON_QUORUM,
    SyncerLoopConfig,
    TrunkSyncer,
    replay_streaming_from_state,
)
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of, rejected


def _make_offer(
    *,
    fragment_id: int,
    version: int,
    node_id: int,
    incarnation: int,
    base_digest: str,
    views: dict[str, FragmentClassView],
    term: int = 1,
    seed: int = 1,
) -> tuple[Envelope, dict[tuple[str, str], bytes]]:
    gen = torch.Generator().manual_seed(seed)
    lanes = []
    pkts: dict[tuple[str, str], bytes] = {}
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
                cls=cls,
                g_norm=g_norm,
                e_norm=e_norm,
                fresh_cid=cid_of(fresh),
                debt_cid=cid_of(debt),
                fresh_bytes=len(fresh),
                debt_bytes=len(debt),
            )
        )
        pkts[(cls, "fresh")] = fresh
        pkts[(cls, "debt")] = debt
    env = Envelope(
        run_epoch=0,
        term=term,
        fragment_id=fragment_id,
        version=version,
        node_id=node_id,
        incarnation=incarnation,
        offer_id=f"off-n{node_id}-i{incarnation}-v{version}-{seed}",
        c_tokens=4096,
        c_steps=4,
        base_digest=base_digest,
        lanes=tuple(lanes),
        step_s=1.0,
        density=0.5,
    )
    return env, pkts


class _FakeBlobTransport:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.fail_cids: set[str] = set()
        self.envelopes: list[tuple[int, Envelope, dict[tuple[str, str], bytes]]] = []
        self.records: list = []
        self._seq = 0

    def add_offer(self, env: Envelope, packets: dict[tuple[str, str], bytes]) -> None:
        self._seq += 1
        for (_cls, _kind), raw in packets.items():
            if raw:
                self.blobs[cid_of(raw)] = bytes(raw)
        self.envelopes.append((self._seq, env, dict(packets)))

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return 1

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
        fset = set(fragment_ids)
        return [
            (seq, env, pkts)
            for seq, env, pkts in self.envelopes
            if env.fragment_id in fset and seq > int(since_seq)
        ]

    def fetch_blob(self, cid: str) -> bytes:
        if cid in self.fail_cids:
            raise OSError(f"simulated blob fetch failure for {cid}")
        return self.blobs[cid]

    def publish(self, record, blob) -> None:
        self.records.append(record)

    def put_checkpoint(self, ckpt, payloads) -> None:
        pass

    def retain_until(self, fragment_id, version) -> None:
        pass


def _build_syncer(*, quorum_owners: int = 1, min_cohort: int = 2):
    n_rda, n_avg = 128, 64
    total = n_rda + n_avg
    views = {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=total,
            keys=("w_rda",), offsets=(0,), numels=(n_rda,), shapes=((n_rda,),),
            block_size=32, value_bits=4,
        ),
        CLS_AVG: FragmentClassView(
            fragment_id=0, cls=CLS_AVG, numel=total,
            keys=("w_avg",), offsets=(n_rda,), numels=(n_avg,), shapes=((n_avg,),),
            block_size=32, value_bits=4,
        ),
    }
    pub = torch.zeros(total, dtype=torch.bfloat16)
    st = FragmentSyncState.genesis(0, pub, classes=(CLS_AVG, CLS_RDA), views=views)
    roster = {
        1: Member(incarnation=1, weight=1.0, owner=True),
        2: Member(incarnation=1, weight=1.0, owner=True),
        3: Member(incarnation=1, weight=1.0, owner=False),
    }
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=min_cohort, debt_lane=True, debt_density_ratio=0.25)
    loop_cfg = SyncerLoopConfig(
        H=4,
        tau=1,
        quorum_owners=quorum_owners,
        min_cohort=min_cohort,
        fold_at_intake=True,
        small_fleet_cohort=False,
        density_policy=False,
        deadline_participation=False,
        live_seed_roster=False,
        absolute_every=16,
    )
    tr = _FakeBlobTransport()
    now_ref = [100.0]
    syncer = TrunkSyncer(
        transport=tr,
        states={0: st},
        roster=roster,
        throughput=tp,
        bounds=Bounds("test-fetch-fail", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=cfg,
        views={0: views},
        clock=lambda: now_ref[0],
    )
    syncer.start(now=now_ref[0])
    return syncer, tr, views, cfg, pub, now_ref


def test_fetch_failed_offer_recorded_as_rejected_and_replay_exact(monkeypatch):
    monkeypatch.setenv("MESH_TRUNK_ROUND_SPOOL_MAX_BYTES", "0")
    syncer, tr, views, cfg, pub0, now_ref = _build_syncer(quorum_owners=1, min_cohort=2)
    gen_digest = syncer.state(0).digest

    # 3 valid offers; simulate blob fetch failure on node 3's 'avg' packet at close time.
    o1, p1 = _make_offer(fragment_id=0, version=0, node_id=1, incarnation=1, base_digest=gen_digest, views=views, seed=11)
    o2, p2 = _make_offer(fragment_id=0, version=0, node_id=2, incarnation=1, base_digest=gen_digest, views=views, seed=22)
    o3, p3 = _make_offer(fragment_id=0, version=0, node_id=3, incarnation=1, base_digest=gen_digest, views=views, seed=33)
    for env, pkts in ((o1, p1), (o2, p2), (o3, p3)):
        tr.add_offer(env, pkts)
        assert syncer.intake(env, pkts, now=now_ref[0]) == "admitted"

    # Fail fetching node 3's 'avg' packet at close (while 'rda' succeeds -> both classes must stay consistent!).
    avg_lane_3 = next(l for l in o3.lanes if l.cls == CLS_AVG)
    tr.fail_cids.add(avg_lane_3.fresh_cid)

    now_ref[0] += 30.0
    recs = syncer.tick(now=now_ref[0])
    assert len(recs) == 1
    rec = recs[0]
    assert rec.kind == KIND_UPDATE

    by_oid = {c.offer_id: c for c in rec.contributors}
    assert by_oid[o1.offer_id].disposition == ACCEPTED
    assert by_oid[o2.offer_id].disposition == ACCEPTED
    assert by_oid[o3.offer_id].disposition == rejected("fetch_failed"), (
        f"fetch-failed offer must be rejected:fetch_failed, got {by_oid[o3.offer_id].disposition!r}"
    )
    assert by_oid[o3.offer_id].weight == 0.0

    # Now make the blob fetchable again and verify replay matches bit-for-bit!
    tr.fail_cids.clear()
    genesis_replay = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    replayed = replay_streaming_from_state(
        genesis_replay,
        [rec],
        tr,
        fragment_id=0,
        run_epoch=0,
        cfg=cfg,
        bounds=Bounds("test-fetch-fail", min_quorum_owners=1),
        views=views,
    )
    assert replayed.version == 1
    assert replayed.digest == rec.digest
    assert torch.equal(replayed.pub, syncer.state(0).pub)


def test_fetch_failed_dropping_owner_below_quorum_commits_noop(monkeypatch):
    monkeypatch.setenv("MESH_TRUNK_ROUND_SPOOL_MAX_BYTES", "0")
    syncer, tr, views, _cfg, _pub0, now_ref = _build_syncer(quorum_owners=2, min_cohort=2)
    gen_digest = syncer.state(0).digest

    o1, p1 = _make_offer(fragment_id=0, version=0, node_id=1, incarnation=1, base_digest=gen_digest, views=views, seed=41)
    o2, p2 = _make_offer(fragment_id=0, version=0, node_id=2, incarnation=1, base_digest=gen_digest, views=views, seed=42)
    o3, p3 = _make_offer(fragment_id=0, version=0, node_id=3, incarnation=1, base_digest=gen_digest, views=views, seed=43)
    for env, pkts in ((o1, p1), (o2, p2), (o3, p3)):
        tr.add_offer(env, pkts)
        assert syncer.intake(env, pkts, now=now_ref[0]) == "admitted"

    # Fail fetching owner node 2's 'rda' packet -> only 1 owner remains (< quorum_owners=2).
    rda_lane_2 = next(l for l in o2.lanes if l.cls == CLS_RDA)
    tr.fail_cids.add(rda_lane_2.fresh_cid)

    now_ref[0] += 30.0
    recs = syncer.tick(now=now_ref[0])
    assert len(recs) == 1
    rec = recs[0]
    assert rec.kind == KIND_NOOP
    assert rec.reason == REASON_QUORUM
    by_oid = {c.offer_id: c for c in rec.contributors}
    assert by_oid[o2.offer_id].disposition == rejected("fetch_failed")
    assert by_oid[o2.offer_id].weight == 0.0
