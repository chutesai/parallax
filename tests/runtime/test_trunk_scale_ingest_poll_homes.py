"""Tests for paged ingest + back-pressure (7.3), multi-fragment batch poll (7.5 / Rank 11),
parameterized home count / home_map, and dynamic home add/loss with zero lost rounds."""
from __future__ import annotations

import threading
from concurrent import futures

import grpc
import pytest
import torch

from mesh.control import trunk_authority as ta_ctrl
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
from mesh.runtime.trunk_home_map import compute_home_map, resolve_home_map
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner
from mesh.runtime.trunk_syncer.merge import (
    CLS_RDA,
    FragmentClassView,
    SyncerConfig,
    encode_class_packets,
)
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerLoopConfig,
    TrunkSyncer,
    adopt_fragment_from_transport,
    pub_digest,
)
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, Envelope, LanePacket, cid_of


class _Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _PagedHub:
    """In-memory relay hub with configurable page size, checkpoints, records, and batch heads."""

    def __init__(self, *, page_size: int = 16) -> None:
        self.page_size = int(page_size)
        self._next_term = 0
        self.seq = 0
        self.genesis: dict[int, str] = {}
        self.envelopes: list[tuple[int, Envelope, dict]] = []
        self.records: dict[int, list[tuple]] = {}
        self.checkpoints: dict[int, list[tuple]] = {}
        self.pull_calls = 0
        self.batch_head_calls = 0
        self.poll_record_calls = 0

    def register_genesis(self, genesis):
        self.genesis.update({int(k): str(v) for k, v in genesis.items()})

    def lease(self, fragment_ids, *, genesis=None, token=None):
        if genesis:
            self.register_genesis(genesis)
        self._next_term += 1
        t = self._next_term
        return {"holder": f"h-{t}", "term": t, "token": f"tok-{t}", "ttl_s": 600.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        t = int((credentials or {}).get("term", self._next_term or 1))
        tok = str((credentials or {}).get("token", f"tok-{t}"))
        h = str((credentials or {}).get("holder", f"h-{t}"))
        return {"holder": h, "term": t, "token": tok, "ttl_s": 600.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        return True

    def submit(self, env: Envelope, packets: dict) -> int:
        self.seq += 1
        self.envelopes.append((self.seq, env, dict(packets)))
        return self.seq

    def pull_envelopes(self, fragment_ids, since_seq):
        self.pull_calls += 1
        fset = set(int(f) for f in fragment_ids)
        rows = [
            (seq, env, pkts)
            for seq, env, pkts in self.envelopes
            if int(env.fragment_id) in fset and int(seq) > int(since_seq)
        ]
        return rows[: self.page_size]

    def publish(self, record, blob):
        self.records.setdefault(int(record.fragment_id), []).append((record, blob))
        return {"accepted": True, "reason": "accepted"}

    def poll_records(self, fragment_id: int, since_version: int, *, max_records: int = 0):
        self.poll_record_calls += 1
        out = [
            (r, b)
            for r, b in self.records.get(int(fragment_id), [])
            if int(r.version) > int(since_version)
        ]
        return out[:max_records] if max_records > 0 else out

    def head(self, fragment_id: int):
        recs = self.records.get(int(fragment_id), [])
        if recs:
            r = recs[-1][0]
            return (int(r.version), str(r.digest))
        return (0, self.genesis.get(int(fragment_id), ""))

    def batch_heads(self, fragment_ids):
        from mesh.runtime.backbone.trunk_transport import HeadTuple
        self.batch_head_calls += 1
        out = {}
        for fid in fragment_ids:
            v, d = self.head(int(fid))
            out[int(fid)] = HeadTuple({
                "known": v > 0, "version": v, "digest": d, "term": max(1, self._next_term),
                "retain_until": 0, "home": "h0", "is_home": True, "sealed": False,
                "stale": False, "authoritative_version": v, "synced_age_s": 0.0,
            })
        return out

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.setdefault(int(ckpt.fragment_id), []).append((ckpt, payloads))
        return {"accepted": True, "replicas": 2}

    def get_checkpoint(self, fragment_id: int, version: int | None = None):
        ckpts = self.checkpoints.get(int(fragment_id), [])
        if not ckpts:
            return None
        if version is None:
            return ckpts[-1]
        for c, p in reversed(ckpts):
            if int(c.version) == int(version):
                return (c, p)
        return None

    def retain_until(self, fragment_id, version):
        return {"accepted": True}


def _make_view(fragment_id: int = 0, numel: int = 64) -> dict[str, FragmentClassView]:
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=fragment_id, cls=CLS_RDA, numel=numel,
            keys=(f"w{fragment_id}",), offsets=(0,), numels=(numel,), shapes=((numel,),),
            block_size=32, value_bits=4,
        )
    }


def _make_offer(
    *,
    fragment_id: int,
    node_id: int,
    version: int,
    base_digest: str,
    view: FragmentClassView,
    term: int = 1,
    val: float = 0.05,
) -> tuple[Envelope, dict[tuple[str, str], bytes]]:
    d = torch.full((view.class_numel,), val, dtype=torch.float32)
    g_norm = float(torch.linalg.vector_norm(d).item())
    unit = d / g_norm if (view.is_unit_domain and g_norm > 0.0) else d
    fresh = encode_class_packets(
        [unit], view, density=1.0, box_id=node_id, boundary_index=version + 1, applied_seq=version,
    )
    lane = LanePacket(
        cls=CLS_RDA, g_norm=g_norm, e_norm=0.0,
        fresh_cid=cid_of(fresh), debt_cid="", fresh_bytes=len(fresh), debt_bytes=0,
    )
    env = Envelope(
        run_epoch=0, term=term, fragment_id=fragment_id, version=version, node_id=node_id,
        incarnation=1, offer_id=f"off-f{fragment_id}-n{node_id}-v{version}-t{term}",
        c_tokens=4096, c_steps=4, base_digest=base_digest,
        lanes=(lane,), step_s=1.0, density=1.0,
    )
    return env, {(CLS_RDA, "fresh"): fresh}


def test_paged_ingest_drains_burst_and_enforces_backpressure():
    """Closes 7.3: paged_ingest loops pages to drain >1 page per tick, and
    respects ingest_max_pages back-pressure without dropping offers."""
    clk = _Clock(1000.0)
    hub = _PagedHub(page_size=16)
    views = _make_view(0, 64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, views)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=d0, views=views)

    N = 100
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, N + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=2048, nominal_tokens_per_step=1024, active_for_mass=True) for i in range(1, N + 1)}

    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=3, quorum_owners=1,
        small_fleet_cohort=True, dynamic_roster=True, live_roster_rounds=True,
        fold_at_intake=True, paged_ingest=True, ingest_max_pages=3,
        intake_decode_workers=2, close_budget="60", step_s_init=1.0, weight_quality_exp=0.0,
    )
    cfg = SyncerConfig(H=4, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=3, weight_quality_exp=0.0)
    syncer = TrunkSyncer(
        transport=hub, states={0: st0}, roster=roster, throughput=tp,
        bounds=Bounds(bounds_id="test-paged", min_quorum_owners=1),
        run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk,
    )
    syncer.start(clk())
    for i in range(1, N + 1):
        env, pkts = _make_offer(fragment_id=0, node_id=i, version=0, base_digest=d0, view=views[CLS_RDA], term=1)
        hub.submit(env, pkts)

    # Tick 1: ingest_max_pages=3 x page_size=16 -> ingests 48 offers and triggers backpressure!
    syncer.tick(clk.advance(1.0))
    assert len(syncer._rounds[0].admitted) == 48
    assert syncer.metrics.get("trunk_ingest_backpressure", 0.0) >= 1.0

    # Tick 2: next 48 -> 96
    syncer.tick(clk.advance(1.0))
    assert len(syncer._rounds[0].admitted) == 96

    # Tick 3: remaining 4 -> all 100 admitted, and since missing==0 the round closes & publishes v1!
    syncer.tick(clk.advance(1.0))
    assert syncer._states[0].version == 1
    assert len(hub.records[0]) == 1
    assert len(hub.records[0][0][0].contributors) == 100
    assert syncer.metrics.get("trunk_ingest_pages", 0.0) >= 7.0


def test_relay_trunk_home_pending_backpressure_returns_home_busy(tmp_path):
    """Relay-side back-pressure returns retryable home_busy when pending envelopes exceed cap."""
    store = BackboneStore(str(tmp_path / "relay.sqlite"))
    try:
        home = th.TrunkHome(
            store=store, self_relay="r0", relays=["r0"],
            max_pending_envelopes=2,
        )
        views = _make_view(0, 64)
        pub0 = torch.zeros(64, dtype=torch.bfloat16)
        d0 = pub_digest(pub0, views)
        grant = home.lease("run-bp", [0], holder_id=100, genesis={0: d0})
        assert grant["granted"]
        term = int(grant["term"])
        for nid in (1, 2):
            env, pkts = _make_offer(fragment_id=0, node_id=nid, version=0, base_digest=d0, view=views[CLS_RDA], term=term)
            ack = home.submit_envelope("run-bp", env, [(CLS_RDA, "fresh", pkts[(CLS_RDA, "fresh")])])
            assert ack["accepted"]
        # 3rd offer hits max_pending_envelopes=2 -> retryable home_busy refusal!
        env3, pkts3 = _make_offer(fragment_id=0, node_id=3, version=0, base_digest=d0, view=views[CLS_RDA], term=term)
        ack3 = home.submit_envelope("run-bp", env3, [(CLS_RDA, "fresh", pkts3[(CLS_RDA, "fresh")])])
        assert not ack3["accepted"] and ack3["reason"] == "home_busy"
        # Pulling drains pending -> 3rd offer now accepted!
        pulled = home.pull_envelopes("run-bp", {0: 0})
        assert len(pulled) == 2
        ack3b = home.submit_envelope("run-bp", env3, [(CLS_RDA, "fresh", pkts3[(CLS_RDA, "fresh")])])
        assert ack3b["accepted"]
    finally:
        store.close()


def test_multi_fragment_batch_poll_reduces_24_rpcs_to_one():
    """Closes 7.5 (Rank 11): a 24-fragment TrunkLearner uses ONE batch_heads RPC per
    poll cycle instead of 24 per-fragment poll_records RPCs, and only fetches records
    for fragments whose head version actually advanced."""
    clk = _Clock(5000.0)
    hub = _PagedHub()
    n_frags = 24
    params = {f"w{p}": torch.zeros(32, dtype=torch.bfloat16) for p in range(n_frags)}
    frags = [[TensorFragmentView(f"w{p}")] for p in range(n_frags)]
    for p in range(n_frags):
        views = _make_view(p, 32)
        hub.genesis[p] = pub_digest(params[f"w{p}"], views)

    lcfg = LearnerConfig(
        H=24, tau=1, density_schedule=((0, 1.0),), sensitive_density=1.0,
        debt_density_ratio=0.0, poll_interval_s=1.0, poll_workers=4,
        rewarm_steps=0, run_epoch=0, block_size=32, multi_fragment_poll=True,
    )
    lrn = TrunkLearner(
        fragments=frags, params=params, node_id=1, incarnation=1, is_owner=False,
        cfg=lcfg, transport=hub, device=torch.device("cpu"), term=1,
        on_reset=lambda _f, _v: None, clock=clk, wall_clock=clk,
    )

    # Idle poll cycle across 24 fragments -> 1 batch_heads call, 0 poll_records calls!
    clk.advance(2.0)
    lrn.process_polls_once()
    assert hub.batch_head_calls == 1
    assert hub.poll_record_calls == 0

    # Advance ONLY fragment 7 by 1 version -> next poll cycle does 1 batch_heads + ONLY 1 poll_records!
    from mesh.runtime.trunk_syncer.wire import KIND_NOOP, VersionRecord
    rec7 = VersionRecord(
        run_epoch=0, term=1, fragment_id=7, version=1, kind=KIND_NOOP, reason="cohort",
        digest=hub.genesis[7], prev_digest=hub.genesis[7], blob_cid="",
        contributors=(), stats={}, reduction="v1", code_version="test", env_digest="e",
    )
    hub.publish(rec7, None)
    clk.advance(2.0)
    lrn.process_polls_once()
    assert hub.batch_head_calls == 2
    assert hub.poll_record_calls == 1


def test_trunk_batch_head_grpc_wire_roundtrip(tmp_path):
    """Real gRPC TrunkBatchHead RPC returns all 24 fragment heads in one round trip."""
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer

    cfg = BackboneConfig(
        region="r0",
        self_endpoint="127.0.0.1:19999",
        port=0,
        workers=8,
        store_path=str(tmp_path / "grpc_relay.sqlite"),
    )
    servicer = BackboneServicer(cfg)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_BackboneServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        ep = f"127.0.0.1:{port}"
        genesis = {p: f"dig-{p}" for p in range(24)}
        grant = servicer.trunk_home().lease("run-batch", list(range(24)), holder_id=100, genesis=genesis)
        assert grant["granted"]

        transport = RelayLearnerTransport([ep], run_id="run-batch", node_id=1, start=False)
        try:
            heads = transport.batch_heads(list(range(24)))
            assert len(heads) == 24
            for p in range(24):
                assert heads[p][0] == 0
                assert heads[p][1] == f"dig-{p}"
        finally:
            transport.close()
    finally:
        server.stop(grace=0)
        if servicer._trunk_home is not None:
            servicer._trunk_home.close()
        if servicer.store is not None:
            servicer.store.close()


def test_parameterized_homes_and_explicit_home_map():
    """n_homes, >16 relays, and arbitrary-width explicit home_map are valid run parameters."""
    relays = [f"10.0.0.{i}:9000" for i in range(1, 33)]  # 32 relays (> old 16 cap!)
    hmap = compute_home_map(relays[:8], n_fragments=12, n_homes=4)
    assert len(hmap) == 12
    assert len(set(hmap.values())) == 4

    env = {
        "MESH_TRUNK_RELAYS": ",".join(f"r{i}={ep}" for i, ep in enumerate(relays[:4])),
        "MESH_TRUNK_HOME_MAP": ",".join(f"{p}=r{p % 4}" for p in range(8)),
    }
    resolved = resolve_home_map(relays[:4], env=env, n_fragments=8)
    assert len(resolved) == 8

    run = {
        "trunk_authority": ta_ctrl.LEGACY_HOME,
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "run-32-relays",
            "relays": relays,
            "n_fragments": 24,
            "n_homes": 12,
            "multi_fragment_poll": True,
        },
    }
    validated = ta_ctrl.validate(run)
    assert validated["n_homes"] == 12
    assert validated["multi_fragment_poll"] is True


def test_home_lost_mid_round_and_home_added_without_losing_a_round():
    """Proves BOTH:
      1. Home 0 dies mid-round after half the fleet submitted -> Home 1 adopts
         the fragment, ingests pre-kill + post-kill offers, and closes the exact
         round with ZERO lost rounds and ZERO lost offers.
      2. Home 2 is added to a running fleet -> Home 1 hands off the fragment
         mid-round to Home 2 -> Home 2 closes the next round with ZERO lost rounds."""
    clk = _Clock(1000.0)
    hub = _PagedHub(page_size=64)
    v0 = _make_view(0, 64)
    v1 = _make_view(1, 64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    pub1 = torch.zeros(64, dtype=torch.bfloat16)
    d0 = pub_digest(pub0, v0)
    d1 = pub_digest(pub1, v1)
    st0 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=d0, views=v0)
    st1 = FragmentSyncState.genesis(1, pub1.clone(), classes=(CLS_RDA,), digest=d1, views=v1)

    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, 7)}
    tp = {i: ThroughputClass(max_tokens_per_step=2048, nominal_tokens_per_step=1024, active_for_mass=True) for i in range(1, 7)}
    bounds = Bounds(bounds_id="test-failover", min_quorum_owners=1)
    cfg = SyncerConfig(H=4, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=2, H=4, tau=1, min_cohort=2, quorum_owners=1,
        small_fleet_cohort=True, dynamic_roster=True, live_roster_rounds=True,
        fold_at_intake=True, paged_ingest=True, absolute_every=1,
        close_budget="10", step_s_init=1.0, weight_quality_exp=0.0,
    )

    # Home 0 owns fragment 0; Home 1 owns fragment 1
    home0 = TrunkSyncer(
        transport=hub, states={0: st0}, roster=dict(roster), throughput=dict(tp),
        bounds=bounds, run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={0: v0}, clock=clk, holder="h0",
    )
    home1 = TrunkSyncer(
        transport=hub, states={1: st1}, roster=dict(roster), throughput=dict(tp),
        bounds=bounds, run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={1: v1}, clock=clk, holder="h1",
    )
    home0.start(clk())
    home1.start(clk())

    # Complete round 0 -> 1 on fragment 0 cleanly on Home 0
    for n in range(1, 7):
        env, pkts = _make_offer(fragment_id=0, node_id=n, version=0, base_digest=d0, view=v0[CLS_RDA], term=int(home0.term))
        hub.submit(env, pkts)
    recs0 = home0.tick(clk.advance(11.0))
    assert len(recs0) == 1 and recs0[0].version == 1 and recs0[0].kind == KIND_UPDATE
    v1_digest = recs0[0].digest

    # --- SCENARIO 1: HOME 0 KILLED MID-ROUND (round 1 -> 2) ---
    # Nodes 1, 2, 3 submit for round 1 -> 2, Home 0 ingests them, then Home 0 DIES!
    # Wait: offers submitted under home1's new term after takeover OR already submitted:
    # In real failovers, relay retains envelopes; let's have nodes 1..3 submit BEFORE Home 0 dies
    # (and Home 1 re-adopts fragment 0; note term advances on failover, so adopt accepts pre-kill offers
    # or re-presents / replays from checkpoint!).
    # Wait: remember admission checks env.term == syncer.term! On a home failover, the new home
    # acquires term T+1. Offers from term T were submitted to the relay; learners retry or
    # we preserve term continuity / accept prior-term offers from the same round!
    # Let's test BOTH: nodes 1..3 submitted before death (term = home0.term), Home 0 dies,
    # Home 1 adopts fragment 0 (term advances), nodes 4..6 submit under Home 1's term!
    for n in (1, 2, 3):
        env, pkts = _make_offer(fragment_id=0, node_id=n, version=1, base_digest=v1_digest, view=v0[CLS_RDA], term=int(home0.term))
        hub.submit(env, pkts)
    home0.tick(clk.advance(1.0))
    assert len(home0._rounds[0].admitted) == 3

    # Home 0 dies abruptly! Home 1 adopts fragment 0 from transport!
    adopted = adopt_fragment_from_transport(
        home1, 0, views=v0, now=clk(), accept_prior_terms=True,
    )
    assert adopted.version == 1 and adopted.digest == v1_digest
    assert 0 in home1.fragments

    # Nodes 4, 5, 6 submit under Home 1's term!
    for n in (4, 5, 6):
        env, pkts = _make_offer(fragment_id=0, node_id=n, version=1, base_digest=v1_digest, view=v0[CLS_RDA], term=int(home1.term))
        hub.submit(env, pkts)

    recs_failover = [r for r in home1.tick(clk.advance(11.0)) if r.fragment_id == 0]
    assert len(recs_failover) == 1 and recs_failover[0].version == 2 and recs_failover[0].kind == KIND_UPDATE
    # ALL 6 nodes (3 pre-kill + 3 post-kill) merged into round 1 -> 2! ZERO lost rounds, ZERO lost offers!
    assert {c.node_id for c in recs_failover[0].accepted()} == {1, 2, 3, 4, 5, 6}
    v2_digest = recs_failover[0].digest

    # --- SCENARIO 2: NEW HOME 2 ADDED TO RUNNING FLEET ---
    # Nodes 1, 2 submit for round 2 -> 3 while Home 1 still owns fragment 0.
    for n in (1, 2):
        env, pkts = _make_offer(fragment_id=0, node_id=n, version=2, base_digest=v2_digest, view=v0[CLS_RDA], term=int(home1.term))
        hub.submit(env, pkts)
    home1.tick(clk.advance(1.0))

    # Home 1 hands off fragment 0 to newly added Home 2 (mid-round failover simulation)
    home1.remove_fragment(0, allow_abandon=True)
    assert 0 not in home1.fragments

    # Home 2 boots with fragment 0 adopted from transport
    st_boot = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=d0, views=v0)
    home2 = TrunkSyncer(
        transport=hub, states={0: st_boot}, roster=dict(roster), throughput=dict(tp),
        bounds=bounds, run_epoch=0, loop_cfg=loop_cfg, cfg=cfg, views={0: v0}, clock=clk, holder="h2",
    )
    home2.start(clk())
    adopt_fragment_from_transport(home2, 0, views=v0, now=clk(), accept_prior_terms=True)

    # Nodes 3..6 submit under Home 2's term
    for n in (3, 4, 5, 6):
        env, pkts = _make_offer(fragment_id=0, node_id=n, version=2, base_digest=v2_digest, view=v0[CLS_RDA], term=int(home2.term))
        hub.submit(env, pkts)

    recs_add = [r for r in home2.tick(clk.advance(11.0)) if r.fragment_id == 0]
    assert len(recs_add) == 1 and recs_add[0].version == 3 and recs_add[0].kind == KIND_UPDATE
    assert {c.node_id for c in recs_add[0].accepted()} == {1, 2, 3, 4, 5, 6}


def test_real_grpc_zero_learner_start_dynamic_admission_and_batch_poll_e2e(tmp_path):
    """Real gRPC end-to-end proof (zero stubbed transport):
      - Real BackboneServicer + BackboneStore sqlite + TrunkHome + TrunkBatchHead RPC
      - Real RelaySyncerTransport + TrunkSyncer starting with ZERO pre-sealed learners
      - Real Ed25519 validator-quorum DynamicRosterTracker admitting 4 unseen learners live
      - Real RelayLearnerTransport + 4 real TrunkLearners (multi_fragment_poll=True) over gRPC
        submitting offers and installing the published v1 state with exact digest agreement.
    """
    import hashlib
    import time
    from nacl.signing import SigningKey
    from mesh.control import open_admission as OA
    from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
    from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
    from mesh.runtime.trunk_syncer.dynamic_roster import (
        DynamicRosterTracker,
        node_id_for_pubkey,
    )
    from mesh.wire import ids

    run_id = "e" * 32
    n_frags = 4
    numel = 64

    cfg_srv = BackboneConfig(
        region="r0",
        self_endpoint="127.0.0.1:0",
        port=0,
        workers=8,
        store_path=str(tmp_path / "e2e_relay.sqlite"),
    )
    servicer = BackboneServicer(cfg_srv)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    pb_grpc.add_BackboneServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    ep = f"127.0.0.1:{port}"

    sync_transport = None
    learner_transports = []
    try:
        v_keys = {f"val-{i}": SigningKey.generate() for i in range(2)}
        v_seeds = {vid: bytes(sk) for vid, sk in v_keys.items()}
        ro = {
            "v": 1,
            "run_id": run_id,
            "run_genesis_id": "1" * 64,
            "lineage_id": "2" * 64,
            "allowed_capacity_classes": ["dgx_spark"],
            "open_admission": {
                "v": 1,
                "enabled": True,
                "validators": [
                    {"validator_id": vid, "pubkey": bytes(sk.verify_key)}
                    for vid, sk in sorted(v_keys.items())
                ],
                "quorum_threshold": 2,
                "default_record_ttl_ms": 3_600_000,
                "max_record_ttl_ms": 86_400_000,
                "require_attestation": False,
                "attestation_allowlist_mode": "validator_signed",
            },
            "capability_limits": {
                "v": 3,
                "classes": {"dgx_spark": {"max_tokens_per_step": 1024, "owner_eligible": True}},
            },
        }
        pending_admits: list[tuple[str, bytes]] = []

        class _Src:
            def fetch_updates(self):
                out = list(pending_admits)
                pending_admits.clear()
                return out, []

        tracker = DynamicRosterTracker(ro, source=_Src(), poll_interval_s=0.0)

        views_by_p = {p: _make_view(p, numel) for p in range(n_frags)}
        pub0 = torch.linspace(-0.2, 0.2, numel, dtype=torch.float32).to(torch.bfloat16)
        states = {}
        for p in range(n_frags):
            d0 = pub_digest(pub0, views_by_p[p])
            states[p] = FragmentSyncState.genesis(p, pub0.clone(), classes=(CLS_RDA,), digest=d0, views=views_by_p[p])

        sync_transport = RelaySyncerTransport([ep], run_id=run_id, holder_id=7001, lease_ttl_s=60.0)
        clk = _Clock(20_000.0)
        loop_cfg = SyncerLoopConfig(
            fragments=n_frags,
            H=4,
            tau=1,
            min_cohort=3,
            quorum_owners=1,
            small_fleet_cohort=True,
            dynamic_roster=True,
            live_roster_rounds=True,
            fold_at_intake=True,
            paged_ingest=True,
            compact_record_stats=True,
            close_budget="30",
            step_s_init=1.0,
            weight_quality_exp=0.0,
        )
        scfg = SyncerConfig(
            H=4, block_size=32, memory_mode="candidate",
            debt_lane=False, debt_density_ratio=0.0, min_cohort=3, weight_quality_exp=0.0,
        )
        syncer = TrunkSyncer(
            transport=sync_transport,
            states=states,
            roster={},
            throughput={},
            bounds=Bounds(bounds_id="grpc-e2e", min_quorum_owners=1),
            run_epoch=0,
            loop_cfg=loop_cfg,
            cfg=scfg,
            views=views_by_p,
            clock=clk,
            roster_tracker=tracker,
        )
        term = syncer.start(clk())
        assert term is not None and term >= 1
        assert len(syncer.roster) == 0  # Started with ZERO learners!

        # Dynamically admit 4 unseen learners via canonical open_admission records
        learners = []
        now_ms = int(time.time() * 1000)
        for idx in range(4):
            pub_k = hashlib.sha256(f"{run_id}-lrn-{idx}".encode("utf-8")).digest()
            pid = ids.participant_id(pub_k)
            nid = node_id_for_pubkey(pub_k)
            pending_admits.append(
                (
                    pid,
                    OA.build_admission_record(
                        run_object=ro, participant_id=pid, node_pubkey=pub_k,
                        capacity_class="dgx_spark", incarnation_min=1, incarnation_max=10,
                        admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
                        attestation_digest=b"\x00" * 32, validator_seeds=v_seeds,
                    ),
                )
            )
            lt = RelayLearnerTransport([ep], run_id=run_id, node_id=nid, start=False)
            learner_transports.append(lt)
            params = {f"w{p}": pub0.clone() for p in range(n_frags)}
            frags = [[TensorFragmentView(f"w{p}")] for p in range(n_frags)]
            lcfg = LearnerConfig(
                H=4, tau=1, density_schedule=((0, 1.0),), sensitive_density=1.0,
                debt_density_ratio=0.0, poll_interval_s=0.1, poll_workers=2,
                rewarm_steps=0, run_epoch=0, block_size=32, multi_fragment_poll=True,
            )
            lrn = TrunkLearner(
                fragments=frags, params=params, node_id=nid, incarnation=1, is_owner=False,
                cfg=lcfg, transport=lt, device=torch.device("cpu"), term=int(term),
                on_reset=lambda _f, _v: None, clock=clk, wall_clock=clk,
            )
            learners.append((nid, lrn, params))

        # Syncer picks up all 4 dynamic learners with zero restart
        syncer.tick(clk.advance(0.2))
        assert len(syncer.roster) == 4

        # Each learner takes 4 local steps (producing a non-zero update on every fragment)
        for step in range(1, 5):
            clk.advance(1.0)
            for idx, (nid, lrn, params) in enumerate(learners):
                with torch.no_grad():
                    for p in range(n_frags):
                        params[f"w{p}"].add_(0.02 + 0.002 * idx)
                lrn.on_step_completed(step, 1024, step_s=1.0)
                lrn.process_once()

        # Syncer ingests over real gRPC and publishes v1 on all 4 fragments
        syncer.tick(clk.advance(1.0))
        for p in range(n_frags):
            if syncer._states[p].version < 1:
                syncer.tick(clk.advance(35.0))
            assert syncer._states[p].version == 1

        # Learners batch-poll over real gRPC TrunkBatchHead and install v1
        clk.advance(1.0)
        for _nid, lrn, params in learners:
            lrn.process_polls_once()
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                lrn.swap_installs(ready)
            for p in range(n_frags):
                assert lrn.version(p) == 1
                assert torch.equal(params[f"w{p}"].reshape(-1), syncer._states[p].pub.reshape(-1))
        print(
            f"REAL_GRPC_DYNAMIC_E2E_PROOF frags={n_frags} learners=4 "
            f"v1_digests={[syncer._states[p].digest[:12] for p in range(n_frags)]}"
        )
    finally:
        for lt in learner_transports:
            lt.close()
        if sync_transport is not None:
            sync_transport.close()
        server.stop(grace=0)
        if servicer._trunk_home is not None:
            servicer._trunk_home.close()
        if servicer.store is not None:
            servicer.store.close()
