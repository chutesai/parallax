"""Failing-first tests for Item 5 (no evict/re-add loop) and Item 6 (bounded memory
for restart, adoption, and mid-round rebuild)."""
from __future__ import annotations

import time
import pytest
import torch
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.runtime.backbone import trunk_auth as ta
from mesh.runtime.canonical_root import Bounds
from mesh.runtime.trunk_syncer.dynamic_roster import DynamicRosterTracker
from mesh.runtime.trunk_syncer.merge import (
    CLS_RDA,
    FragmentClassView,
    SyncerConfig,
    encode_class_packets,
)
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    ReplayError,
    SyncerLoopConfig,
    TrunkSyncer,
    adopt_fragment_from_transport,
    pub_digest,
)
from mesh.runtime.trunk_syncer.wire import (
    KIND_UPDATE,
    Envelope,
    LanePacket,
    cid_of,
)
from mesh.wire import ids


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _MemRow:
    def __init__(self, key: str, value: bytes, mod_revision: int = 1):
        self.key = key
        self.value = value
        self.mod_revision = mod_revision
        self.lease = 0


class _MemStore:
    def __init__(self) -> None:
        self.data: dict[str, tuple[bytes, int]] = {}
        self.rev = 1

    def put(self, key: str, value: bytes) -> int:
        self.rev += 1
        self.data[key] = (bytes(value), self.rev)
        return self.rev

    def get(self, key: str, *, revision: int | None = None):
        entry = self.data.get(key)
        r = self.rev if revision is None else revision
        if entry is None:
            return None, r
        return _MemRow(key, entry[0], entry[1]), r

    def get_prefix(self, prefix: str, *, revision: int | None = None):
        r = self.rev if revision is None else revision
        rows = [_MemRow(k, v[0], v[1]) for k, v in sorted(self.data.items()) if k.startswith(prefix)]
        return rows, r


class _PagedMemTransport:
    """In-memory transport that tracks max envelopes returned per pull_envelopes call."""

    def __init__(self, *, page_cap: int = 8) -> None:
        self.term = 1
        self.seq = 0
        self.page_cap = int(page_cap)
        self.envelopes: list[tuple[int, Envelope, dict]] = []
        self.records: list = []
        self.checkpoints: list = []
        self.max_pull_batch = 0
        self.pull_calls = 0

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 300.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        return {"holder": "h0", "term": self.term, "token": "tok-1", "ttl_s": 300.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        return True

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes: int | None = None, max_bytes: int | None = None):
        self.pull_calls += 1
        fset = set(int(f) for f in fragment_ids)
        matched = [
            (seq, env, pkts)
            for seq, env, pkts in self.envelopes
            if int(env.fragment_id) in fset and int(seq) > int(since_seq)
        ]
        limit = min(self.page_cap, int(max_envelopes)) if max_envelopes else self.page_cap
        batch = matched[:limit]
        self.max_pull_batch = max(self.max_pull_batch, len(batch))
        return batch

    def submit(self, env: Envelope, packets: dict) -> int:
        self.seq += 1
        self.envelopes.append((self.seq, env, packets))
        return self.seq

    def publish(self, record, blob):
        self.records.append((record, blob))
        return {"accepted": True, "reason": "accepted"}

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.append((ckpt, payloads))
        return {"accepted": True, "replicas": 2}

    def get_checkpoint(self, fragment_id: int):
        for ckpt, payloads in reversed(self.checkpoints):
            if int(ckpt.fragment_id) == int(fragment_id):
                return ckpt, payloads
        return None

    def poll_records(self, fragment_id: int, since_version: int):
        return [
            (rec, blob)
            for rec, blob in self.records
            if int(rec.fragment_id) == int(fragment_id) and int(rec.version) > int(since_version)
        ]

    def head_info(self, fragment_id: int):
        recs = [r for r, _ in self.records if int(r.fragment_id) == int(fragment_id)]
        if not recs:
            return {"known": False, "version": 0, "digest": "", "stale": False}
        last = recs[-1]
        return {"known": True, "version": int(last.version), "digest": str(last.digest), "stale": False}

    def retain_until(self, fragment_id, version):
        return {"accepted": True}


def _make_ro():
    seeds = {f"v{i}": bytes(SigningKey.generate()) for i in range(3)}
    vals = [{"validator_id": vid, "pubkey": OA.public_from_seed(s)} for vid, s in sorted(seeds.items())]
    ro = {
        "v": 1,
        "run_id": "a" * 32,
        "run_genesis_id": "b" * 64,
        "lineage_id": "c" * 64,
        "allowed_capacity_classes": ["spark-gb10-128", "m5max-128"],
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": vals,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 3_600_000,
            "max_record_ttl_ms": 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
        "capability_limits": {
            "v": 3,
            "classes": {
                "spark-gb10-128": {"max_tokens_per_step": 16384, "owner_eligible": True},
                "m5max-128": {"max_tokens_per_step": 16384, "owner_eligible": False},
            },
        },
    }
    return ro, seeds


def _make_view(numel: int = 64) -> dict[str, FragmentClassView]:
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=numel,
            keys=("w0",), offsets=(0,), numels=(numel,), shapes=((numel,),),
            block_size=32, value_bits=4,
        )
    }


def _make_offer(node_id: int, version: int, base_digest: str, view: FragmentClassView, seed: int, *, steps: int = 4, tokens: int = 4 * 16384):
    gen = torch.Generator().manual_seed(seed)
    vec = torch.randn(view.numel, generator=gen, dtype=torch.float32) * 0.05
    g_norm = float(torch.linalg.vector_norm(vec).item())
    unit = vec / g_norm if (view.is_unit_domain and g_norm > 0.0) else vec
    fb = encode_class_packets([unit], view, density=1.0, box_id=node_id, boundary_index=version + 1, applied_seq=version)
    lane = LanePacket(cls=CLS_RDA, g_norm=g_norm, e_norm=0.0, fresh_cid=cid_of(fb), debt_cid="", fresh_bytes=len(fb), debt_bytes=0)
    env = Envelope(
        run_epoch=0, term=1, fragment_id=0, version=version, base_digest=base_digest,
        node_id=node_id, incarnation=1, offer_id=f"off-n{node_id}-v{version}-{seed}",
        c_tokens=tokens, c_steps=steps, step_s=0.25, density=1.0, lanes=(lane,),
    )
    return env, {(CLS_RDA, "fresh"): fb}


def test_silent_departed_learners_stay_evicted_no_readd_loop():
    """Item 5: 6 admitted learners (including owners & non-owners), 3 go silent without
    revocation. After bounded evict_silent_periods, the 3 silent learners are dropped
    and stay out (NO evict/re-add oscillation!), so subsequent rounds close promptly
    at full mass. A departed learner re-enters ONLY when it offers again."""
    ro, val_seeds = _make_ro()
    qseeds = {"v0": val_seeds["v0"], "v1": val_seeds["v1"]}
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    clk = _FakeClock(1000.0)
    now_ms = int(time.time() * 1000)

    # 3 active (2 spark owners + 1 m5 learner) and 3 silent (1 spark owner + 2 m5 learners)
    nodes = []
    for i, cclass in enumerate(["spark-gb10-128", "spark-gb10-128", "m5max-128", "spark-gb10-128", "m5max-128", "m5max-128"]):
        pub = bytes(SigningKey.generate().verify_key)
        pid = ids.participant_id(pub)
        nid = ta.node_id_for_pubkey(pub)
        raw = OA.build_admission_record(
            run_object=ro, participant_id=pid, node_pubkey=pub,
            capacity_class=cclass, incarnation_min=1, incarnation_max=10,
            admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
            attestation_digest=b"\x00" * 32, validator_seeds=qseeds,
        )
        reader.put_admission_record(raw, pid, now_ms=now_ms)
        nodes.append(nid)

    active_nodes = nodes[:3]
    silent_nodes = nodes[3:]

    tracker = DynamicRosterTracker.from_open_admission(
        ro, store, poll_interval_s=0.0, clock=clk, owner_node_ids=set(active_nodes),
    )
    transport = _PagedMemTransport(page_cap=64)
    views = _make_view(64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1,
        dynamic_roster=True, live_roster_rounds=True,
        evict_silent_periods=2.0,
        close_budget="10.0", step_s_init=0.25, grace_gamma=0.1,
        deadline_participation=True,
    )
    syncer = TrunkSyncer(
        transport=transport, states={0: st0}, roster={}, throughput={},
        bounds=Bounds("test-evict", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2),
        views={0: views}, clock=clk, roster_tracker=tracker,
    )
    syncer.start(clk())
    syncer.tick(clk())
    assert len(syncer.roster) == 6

    round_durations = []
    round_masses = []
    roster_sizes_after_evict = []
    late_durations = []
    late_masses = []
    evict_horizon = syncer._clocks[0].period() * float(loop_cfg.evict_silent_periods)

    for r in range(30):
        t_start = clk()
        cur_v = syncer._states[0].version
        cur_dig = syncer._states[0].digest
        for idx, nid in enumerate(active_nodes):
            env, pkts = _make_offer(nid, cur_v, cur_dig, views[CLS_RDA], seed=1000 + r * 10 + idx)
            transport.submit(env, pkts)
        # Step clock in 0.5s increments until round closes
        closed = None
        for _ in range(30):
            clk.advance(0.5)
            recs = syncer.tick(clk())
            if recs:
                closed = recs[0]
                break
        assert closed is not None and closed.kind == KIND_UPDATE
        dur = clk() - t_start
        mass = float(closed.stats.get("rda.mass", 0.0))
        round_durations.append(dur)
        round_masses.append(mass)
        if (clk() - 1000.0) > evict_horizon + 1.5:
            roster_sizes_after_evict.append(len(syncer.roster))
            late_durations.append(dur)
            late_masses.append(mass)

    # After eviction horizon, roster stays at 3 across many rounds (NO oscillation back to 6!)
    assert len(roster_sizes_after_evict) >= 6, f"expected >=6 rounds past evict_horizon={evict_horizon}"
    assert all(sz == 3 for sz in roster_sizes_after_evict), f"evict/re-add oscillation: {roster_sizes_after_evict}"
    # Rounds past eviction close quickly (< 3.0s, NOT waiting the 10s deadline) and at full mass (~1.0)!
    assert all(d < 3.0 for d in late_durations), f"rounds waited full deadline: {late_durations}"
    assert all(m >= 0.99 for m in late_masses), f"mass depressed by silent nodes: {late_masses}"

    # Departed learner returns by sending a fresh offer -> re-enters roster!
    returning = silent_nodes[0]
    assert returning not in syncer.roster
    env_ret, pkts_ret = _make_offer(returning, syncer._states[0].version, syncer._states[0].digest, views[CLS_RDA], seed=9999)
    assert syncer.intake(env_ret, pkts_ret, clk()) == "admitted"
    assert returning in syncer.roster


def test_streaming_replay_and_adoption_bound_packet_memory():
    """Item 6: replay_streaming and adopt_fragment_from_transport stream retained
    envelopes page-by-page without loading all retained packets into memory,
    matching the published chain digest bit-for-bit."""
    from mesh.runtime.trunk_syncer import syncer as S_mod

    assert hasattr(S_mod, "replay_streaming"), "replay_streaming must be implemented"

    ro, val_seeds = _make_ro()
    qseeds = {"v0": val_seeds["v0"], "v1": val_seeds["v1"]}
    store = _MemStore()
    reader = OA.OpenAdmissionStoreReader(store, ro)
    clk = _FakeClock(1000.0)
    now_ms = int(time.time() * 1000)

    nids = []
    for i in range(8):
        pub = bytes(SigningKey.generate().verify_key)
        pid = ids.participant_id(pub)
        nid = ta.node_id_for_pubkey(pub)
        raw = OA.build_admission_record(
            run_object=ro, participant_id=pid, node_pubkey=pub,
            capacity_class="spark-gb10-128", incarnation_min=1, incarnation_max=10,
            admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
            attestation_digest=b"\x00" * 32, validator_seeds=qseeds,
        )
        reader.put_admission_record(raw, pid, now_ms=now_ms)
        nids.append(nid)

    tracker = DynamicRosterTracker.from_open_admission(
        ro, store, poll_interval_s=0.0, clock=clk, owner_node_ids={nids[0]},
    )
    transport = _PagedMemTransport(page_cap=4)
    views = _make_view(64)
    pub0 = torch.zeros(64, dtype=torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0, classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1,
        dynamic_roster=True, live_roster_rounds=True, fold_at_intake=True,
        paged_ingest=True, ingest_max_pages=16,
        close_budget="10.0", step_s_init=0.25, grace_gamma=0.1,
        absolute_every=100,  # force replay over multiple rounds from v0 checkpoint
    )
    syncer = TrunkSyncer(
        transport=transport, states={0: st0}, roster={}, throughput={},
        bounds=Bounds("test-replay", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk, roster_tracker=tracker,
    )
    syncer.start(clk())
    syncer.tick(clk())
    # Force an initial checkpoint at v0 so replay must traverse v1..v4 (32 envelopes across 8 pages)
    syncer.checkpoint_now(0)
    assert len(transport.checkpoints) >= 1

    for r in range(4):
        cur_v = syncer._states[0].version
        cur_dig = syncer._states[0].digest
        for idx, nid in enumerate(nids):
            env, pkts = _make_offer(nid, cur_v, cur_dig, views[CLS_RDA], seed=5000 + r * 20 + idx)
            transport.submit(env, pkts)
        clk.advance(12.0)
        recs = syncer.tick(clk())
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE

    expected_v = syncer._states[0].version
    expected_dig = syncer._states[0].digest
    assert expected_v == 4
    assert len(transport.envelopes) == 32

    # Replay via streaming helper with page cap 4 -> must match v4 digest bit-for-bit,
    # run 4 streaming merges (0 buffered merges), and pull exactly 32 envelopes (monotonic cursor, not 80!).
    import inspect
    from mesh.runtime.trunk_syncer import merge as M_mod

    assert "acc_dtype" not in inspect.signature(M_mod.merge_class).parameters
    assert "acc_dtype" not in inspect.signature(S_mod.SyncerEngine.compute).parameters

    orig_finalize = M_mod.IncrementalRoundAccumulator.finalize_merges
    orig_cohort = S_mod.cohort_from_record
    orig_pull = transport.pull_envelopes
    counts = {"streaming": 0, "buffered": 0, "pulled": 0}

    def _counted_finalize(self_acc, *a, **kw):
        counts["streaming"] += 1
        return orig_finalize(self_acc, *a, **kw)

    def _counted_cohort(*a, **kw):
        counts["buffered"] += 1
        return orig_cohort(*a, **kw)

    def _counted_pull(*a, **kw):
        items = orig_pull(*a, **kw)
        counts["pulled"] += len(items)
        return items

    M_mod.IncrementalRoundAccumulator.finalize_merges = _counted_finalize
    S_mod.cohort_from_record = _counted_cohort
    transport.pull_envelopes = _counted_pull
    try:
        ckpt0, payloads0 = transport.checkpoints[0]
        recs = [r for r, _ in transport.poll_records(0, int(ckpt0.version))]
        transport.max_pull_batch = 0
        replayed = S_mod.replay_streaming(
            ckpt0, payloads0, recs, transport,
            fragment_id=0, cfg=cfg, bounds=Bounds("test-replay", min_quorum_owners=1),
            views=views, max_page_envelopes=4,
        )
        assert replayed.version == expected_v
        assert replayed.digest == expected_dig
        assert transport.max_pull_batch <= 4
        assert counts["streaming"] == 4, f"expected 4 streaming merges, got {counts}"
        assert counts["buffered"] == 0, f"expected 0 buffered merges, got {counts}"
        assert counts["pulled"] == 32, f"expected 32 envelopes pulled (monotonic cursor), got {counts}"

        # Adopt onto a fresh home via adopt_fragment_from_transport (also streaming + monotonic cursor!)
        counts["streaming"] = 0
        counts["buffered"] = 0
        counts["pulled"] = 0
        st_dummy = FragmentSyncState.genesis(1, pub0.clone(), classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
        home2 = TrunkSyncer(
            transport=transport, states={1: st_dummy}, roster={}, throughput={},
            bounds=Bounds("test-replay", min_quorum_owners=1), run_epoch=0,
            loop_cfg=loop_cfg, cfg=cfg, views={1: views}, clock=clk, roster_tracker=tracker,
        )
        home2.start(clk())
        transport.max_pull_batch = 0
        adopted = adopt_fragment_from_transport(home2, 0, views=views, now=clk())
        assert adopted.version == expected_v
        assert adopted.digest == expected_dig
        assert transport.max_pull_batch <= 4
        assert counts["streaming"] == 4, f"adopt expected 4 streaming merges, got {counts}"
        assert counts["buffered"] == 0, f"adopt expected 0 buffered merges, got {counts}"
        assert counts["pulled"] == 32, f"adopt expected 32 envelopes pulled, got {counts}"
    finally:
        M_mod.IncrementalRoundAccumulator.finalize_merges = orig_finalize
        S_mod.cohort_from_record = orig_cohort
        transport.pull_envelopes = orig_pull
