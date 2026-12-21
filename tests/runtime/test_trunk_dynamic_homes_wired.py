"""Failing-first tests for Item 7: parameterized n_homes via compute_home_map,
wired Home.apply_home_map (calling add_fragment, remove_fragment, and
adopt_fragment_from_transport), control-store home-map watcher, and POST /rebalance."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_home_map import compute_home_map
from mesh.runtime.trunk_syncer.admission import ThroughputClass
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
    pub_digest,
)
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, Envelope, LanePacket, cid_of
from ops.a1 import run_syncer_home as RSH


class _Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _SharedHub:
    """Shared durable transport across multiple Homes (with real term/lease handoff)."""

    def __init__(self) -> None:
        self.terms: dict[int, int] = {}
        self.leases: dict[int, tuple[str, int, str]] = {}
        self.seq = 0
        self.envelopes: list[tuple[int, Envelope, dict]] = []
        self.records: dict[int, list] = {}
        self.checkpoints: dict[int, list] = {}

    def lease(self, fragment_ids, *, genesis=None, token=None, holder="h"):
        max_term = 0
        for p in fragment_ids:
            p = int(p)
            t = self.terms.get(p, 0) + 1
            self.terms[p] = t
            self.leases[p] = (str(holder), t, f"tok-{p}-{t}")
            max_term = max(max_term, t)
        return {"holder": str(holder), "term": max_term, "token": f"tok-{max_term}", "ttl_s": 300.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        term = max(self.terms.values(), default=1)
        return {"holder": "h", "term": term, "token": f"tok-{term}", "ttl_s": 300.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        for p in (fragment_ids or ()):
            self.leases.pop(int(p), None)
        return True

    def submit(self, env: Envelope, pkts: dict) -> int:
        self.seq += 1
        self.envelopes.append((self.seq, env, pkts))
        return self.seq

    def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=None, max_bytes=None):
        fset = {int(f) for f in fragment_ids}
        out = [(s, e, pk) for s, e, pk in self.envelopes if int(e.fragment_id) in fset and int(s) > int(since_seq)]
        if max_envelopes:
            out = out[: int(max_envelopes)]
        return out

    def publish(self, rec, blob):
        self.records.setdefault(int(rec.fragment_id), []).append((rec, blob))
        return {"accepted": True, "reason": "accepted"}

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.setdefault(int(ckpt.fragment_id), []).append((ckpt, payloads))
        return {"accepted": True, "replicas": 2}

    def get_checkpoint(self, fragment_id: int):
        rows = self.checkpoints.get(int(fragment_id), [])
        return rows[-1] if rows else None

    def poll_records(self, fragment_id: int, since_version: int):
        return [
            (r, b) for r, b in self.records.get(int(fragment_id), [])
            if int(r.version) > int(since_version)
        ]

    def retain_until(self, fragment_id, version):
        return {"accepted": True}


def _make_view(fid: int, numel: int = 64) -> dict[str, FragmentClassView]:
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=fid, cls=CLS_RDA, numel=numel,
            keys=(f"f{fid}.w0",), offsets=(0,), numels=(numel,), shapes=((numel,),),
            block_size=32, value_bits=4,
        )
    }


def _make_offer(fid: int, node_id: int, version: int, base_digest: str, view: FragmentClassView, seed: int, term: int = 1):
    gen = torch.Generator().manual_seed(seed)
    vec = torch.randn(view.numel, generator=gen, dtype=torch.float32) * 0.05
    g_norm = float(torch.linalg.vector_norm(vec).item())
    unit = vec / g_norm if (view.is_unit_domain and g_norm > 0.0) else vec
    fb = encode_class_packets([unit], view, density=1.0, box_id=node_id, boundary_index=version + 1, applied_seq=version)
    lane = LanePacket(cls=CLS_RDA, g_norm=g_norm, e_norm=0.0, fresh_cid=cid_of(fb), debt_cid="", fresh_bytes=len(fb), debt_bytes=0)
    env = Envelope(
        run_epoch=0, term=term, fragment_id=fid, version=version, base_digest=base_digest,
        node_id=node_id, incarnation=1, offer_id=f"off-f{fid}-n{node_id}-v{version}-{seed}",
        c_tokens=4 * 16384, c_steps=4, step_s=0.25, density=1.0, lanes=(lane,),
    )
    return env, {(CLS_RDA, "fresh"): fb}


def test_home_config_uses_compute_home_map_and_n_homes(tmp_path):
    """HomeConfig must honor MESH_TRUNK_N_HOMES via compute_home_map when no explicit map is set."""
    env = {
        "MESH_TRUNK_RUN_ID": "run-nhomes",
        "MESH_TRUNK_RELAYS": "r0=127.0.0.1:9001,r1=127.0.0.1:9002,r2=127.0.0.1:9003,r3=127.0.0.1:9004",
        "MESH_TRUNK_SELF_RELAY": "127.0.0.1:9001",
        "MESH_TRUNK_GENESIS_DIR": str(tmp_path),
        "MESH_TRUNK_DYNAMIC_ROSTER": "1",
        "MESH_TRUNK_FRAGMENTS": "8",
        "MESH_TRUNK_N_HOMES": "2",
    }
    cfg = RSH.HomeConfig(env)
    assert cfg.n_homes == 2
    expected = compute_home_map(
        ["127.0.0.1:9001", "127.0.0.1:9002", "127.0.0.1:9003", "127.0.0.1:9004"],
        n_fragments=8, n_homes=2,
    )
    assert cfg.home_map == expected
    assert set(cfg.home_map.values()) == {"127.0.0.1:9001", "127.0.0.1:9002"}
    assert cfg.home_fragments() == [0, 2, 4, 6]


def test_home_process_apply_home_map_handles_add_and_loss_without_losing_round():
    """Home.apply_home_map wires remove_fragment + adopt_fragment_from_transport + add_fragment
    so adding Home C and losing Home B moves fragments cleanly without losing a round."""
    assert hasattr(RSH.Home, "apply_home_map"), "Home must expose apply_home_map"

    hub = _SharedHub()
    clk = _Clock(1000.0)
    views_all = {f: _make_view(f, 64) for f in range(4)}
    pubs = {f: torch.zeros(64, dtype=torch.bfloat16) for f in range(4)}
    digs = {f: pub_digest(pubs[f], views_all[f]) for f in range(4)}

    roster = {1: Member(1, 1.0, owner=True), 2: Member(1, 1.0, owner=False)}
    tp = {1: ThroughputClass(16384, 16384, True), 2: ThroughputClass(16384, 16384, True)}
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=4, H=4, tau=1, min_cohort=2, quorum_owners=1,
        dynamic_roster=False, live_roster_rounds=True, fold_at_intake=True,
        close_budget="5.0", step_s_init=0.25, grace_gamma=0.1,
    )

    def _make_home(ep: str, initial_fids: list[int]):
        states = {
            f: FragmentSyncState.genesis(f, pubs[f].clone(), classes=(CLS_RDA,), digest=digs[f], views=views_all[f])
            for f in initial_fids
        }
        s = TrunkSyncer(
            transport=hub, states=states, roster=dict(roster), throughput=dict(tp),
            bounds=Bounds("test-homes", min_quorum_owners=1), run_epoch=0,
            loop_cfg=loop_cfg, cfg=cfg, views={f: views_all[f] for f in initial_fids},
            clock=clk, holder=ep, allow_empty_fragments=True,
        )
        s.start(clk())
        h = object.__new__(RSH.Home)
        h.cfg = SimpleNamespace(self_relay=ep, fragments=4, home_map={}, dynamic_homes=True, run_id="r1")
        h.syncer = s
        h.syncer_cfg = cfg
        h.fragments = list(initial_fids)
        h.views = {f: views_all[f] for f in initial_fids}
        h.service = {f: RSH.collections.deque(maxlen=16) for f in initial_fids}
        h.close_reasons = {f: RSH.collections.Counter() for f in initial_fids}
        h.recent = {f: RSH.collections.deque(maxlen=16) for f in initial_fids}
        h.last_record = {}
        h.origin = {f: "genesis" for f in initial_fids}
        h.finalized = {}
        h._lock = RSH.threading.RLock()
        h._views_for_fragment = lambda fid: views_all[int(fid)]
        h._genesis_state_for_fragment = lambda fid: FragmentSyncState.genesis(
            int(fid), pubs[int(fid)].clone(), classes=(CLS_RDA,), digest=digs[int(fid)], views=views_all[int(fid)]
        )
        return h

    # Start with 2 homes: A owns [0, 2], B owns [1, 3]
    map_ab = compute_home_map(["hA:1", "hB:1"], n_fragments=4)
    home_a = _make_home("hA:1", [p for p, ep in map_ab.items() if ep == "hA:1"])
    home_b = _make_home("hB:1", [p for p, ep in map_ab.items() if ep == "hB:1"])
    assert sorted(home_a.fragments) == [0, 2]
    assert sorted(home_b.fragments) == [1, 3]

    # Round 1 on all 4 fragments -> v1
    for f in range(4):
        for nid in (1, 2):
            env, pk = _make_offer(f, nid, 0, digs[f], views_all[f][CLS_RDA], seed=100 + f * 10 + nid, term=hub.terms[f])
            hub.submit(env, pk)
    clk.advance(6.0)
    home_a.syncer.tick(clk())
    home_b.syncer.tick(clk())
    for f in range(4):
        assert len(hub.records[f]) == 1 and hub.records[f][0][0].kind == KIND_UPDATE

    # --- LIVE HOME ADDED: Home C joins! ---
    map_abc = compute_home_map(["hA:1", "hB:1", "hC:1"], n_fragments=4)
    home_c = _make_home("hC:1", [])
    # Rebalance: A and B release moved fragments (with checkpoint!), then C adopts them
    res_a = home_a.apply_home_map(map_abc)
    res_b = home_b.apply_home_map(map_abc)
    res_c = home_c.apply_home_map(map_abc)
    assert res_c["adopted"] == [2]
    assert sorted(home_a.fragments + home_b.fragments + home_c.fragments) == [0, 1, 2, 3]
    assert home_c.syncer._states[2].version == 1

    # Submit v1 offers for fragment 2 -> Home C closes v2 cleanly!
    d2_v1 = hub.records[2][-1][0].digest
    for nid in (1, 2):
        env, pk = _make_offer(2, nid, 1, d2_v1, views_all[2][CLS_RDA], seed=200 + nid, term=hub.terms[2])
        hub.submit(env, pk)
    clk.advance(6.0)
    home_c.syncer.tick(clk())
    assert len(hub.records[2]) == 2 and hub.records[2][-1][0].version == 2

    # --- LIVE HOME LOST MID-ROUND: offers submitted to fragment 1 (owned by Home B), then Home B dies! ---
    d1_v1 = hub.records[1][-1][0].digest
    for nid in (1, 2):
        env, pk = _make_offer(1, nid, 1, d1_v1, views_all[1][CLS_RDA], seed=300 + nid, term=hub.terms[1])
        hub.submit(env, pk)
    # Home B dies without ticking (no release)! Fleet rebalances onto [hA:1, hC:1]
    map_ac = compute_home_map(["hA:1", "hC:1"], n_fragments=4)
    home_a.apply_home_map(map_ac)
    home_c.apply_home_map(map_ac)
    new_owner_f1 = home_a if 1 in home_a.fragments else home_c
    assert 1 in new_owner_f1.fragments
    # New owner adopts fragment 1, pulls the already-submitted v1 offers, and closes v2 WITHOUT losing the round!
    clk.advance(6.0)
    new_owner_f1.syncer.tick(clk())
    assert len(hub.records[1]) == 2 and hub.records[1][-1][0].version == 2


def test_rebalance_http_endpoint_wired():
    """POST /rebalance on the home status server invokes apply_home_map with token auth."""
    called = []

    class FakeHome:
        control_token = "secret-tok"
        cfg = SimpleNamespace(fragments=4, relays=["h0:1", "h1:1"])

        def apply_home_map(self, new_map, *, epoch=None):
            called.append(dict(new_map))
            return {"adopted": [1], "removed": [], "fragments": [0, 1]}

        def status(self):
            return {"ok": True}

        def healthy(self):
            return True

    srv = RSH.serve_status(FakeHome(), "127.0.0.1", 0)
    port = srv.server_address[1]
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rebalance",
            data=json.dumps({"active_homes": ["h0:1", "h1:1"]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Mesh-Control-Token": "secret-tok"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["adopted"] == [1]
        assert len(called) == 1
        assert called[0] == compute_home_map(["h0:1", "h1:1"], n_fragments=4)
    finally:
        srv.shutdown()
        srv.server_close()


def _make_signed_map_ro():
    from mesh.control import open_admission as OA
    val_seeds = {}
    validators = []
    for i in range(3):
        vid = f"v{i}"
        seed = bytes([40 + i]) * 32
        val_seeds[vid] = seed
        validators.append({"validator_id": vid, "pubkey": OA.public_from_seed(seed)})
    ro = {
        "v": 1,
        "run_id": "b" * 32,
        "run_genesis_id": "g" * 64,
        "lineage_id": "l" * 64,
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": validators,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 3_600_000,
            "max_record_ttl_ms": 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }
    return ro, val_seeds


def test_signed_home_map_verification_rejects_unsigned_and_accepts_validator_quorum():
    """Both Home._poll_home_map and TrunkHome._maybe_refresh_home_map require
    validator-quorum-signed home maps and reject unsigned JSON fail-closed with alarms."""
    from mesh.runtime.backbone import trunk_home as TH
    from mesh.runtime.trunk_home_map import build_signed_home_map, verify_signed_home_map
    from mesh.wire.status import DynError

    ro, val_seeds = _make_signed_map_ro()
    hmap = compute_home_map(["hA:1", "hB:1"], n_fragments=4)
    signed = build_signed_home_map(
        run_object=ro,
        epoch=1,
        home_map=hmap,
        validator_seeds={"v0": val_seeds["v0"], "v1": val_seeds["v1"]},
    )
    verified = verify_signed_home_map(signed, run_object=ro, min_epoch=1, n_fragments=4)
    assert verified["epoch"] == 1
    assert verified["home_map"] == hmap

    # Unsigned JSON is rejected fail-closed
    unsigned = json.dumps({"epoch": 1, "home_map": {str(k): v for k, v in hmap.items()}}).encode("utf-8")
    with pytest.raises(DynError):
        verify_signed_home_map(unsigned, run_object=ro, min_epoch=1, n_fragments=4)

    # Insufficient quorum (1 of 2) is rejected fail-closed
    bad_sig = build_signed_home_map(
        run_object=ro,
        epoch=1,
        home_map=hmap,
        validator_seeds={"v0": val_seeds["v0"]},
    )
    with pytest.raises(DynError):
        verify_signed_home_map(bad_sig, run_object=ro, min_epoch=1, n_fragments=4)

    # Test Home._poll_home_map: unsigned triggers alarm; signed succeeds
    class _Store:
        def __init__(self, val):
            self.val = val

        def get(self, key):
            return SimpleNamespace(key=key, value=self.val), 1

    alarms: list[str] = []
    applied: list[tuple[dict, int]] = []
    h = object.__new__(RSH.Home)
    h.cfg = SimpleNamespace(self_relay="hA:1", fragments=4, dynamic_homes=True, run_id=ro["run_id"])
    h._oa_store = _Store(unsigned)
    h._oa_run_object = ro
    h._home_map_epoch = 0
    h._last_home_map_poll = 0.0
    h.syncer = SimpleNamespace(_alarm=lambda msg: alarms.append(str(msg)))
    h.apply_home_map = lambda m, epoch=None: (applied.append((m, epoch)) or {"adopted": [], "removed": [], "deferred": [], "failed_adopt": {}, "fragments": [0, 2]})

    h._poll_home_map()
    assert not applied
    assert any("home_map_invalid" in a for a in alarms), f"expected home_map_invalid alarm, got {alarms}"

    h._oa_store = _Store(signed)
    h._last_home_map_poll = 0.0
    h._poll_home_map()
    assert len(applied) == 1 and applied[0] == (hmap, 1)
    assert h._home_map_epoch == 1

    # Test TrunkHome._maybe_refresh_home_map: unsigned rejected, signed applied
    th_obj = object.__new__(TH.TrunkHome)
    th_obj._dynamic_homes_enabled = True
    th_obj._home_map_lock = RSH.threading.Lock()
    th_obj._home_map_poll_t = 0.0
    th_obj._home_map_epoch = 0
    th_obj._home_map_store = _Store(unsigned)
    th_obj._home_map_run_object = ro
    th_obj._dynamic_home_map = None
    th_obj.metrics = {}
    th_obj.store = SimpleNamespace(metrics={})
    th_obj._maybe_refresh_home_map(ro["run_id"], force=True)
    assert th_obj._dynamic_home_map is None
    assert th_obj.metrics.get("home_map_verify_failed", 0) >= 1

    th_obj._home_map_store = _Store(signed)
    th_obj._maybe_refresh_home_map(ro["run_id"], force=True)
    assert th_obj._dynamic_home_map == hmap
    assert th_obj._home_map_epoch == 1


def test_live_fragment_move_waits_for_round_boundary_and_alarms_on_failed_adopt():
    """A live fragment move MUST NOT abandon an open round with admitted offers:
    it stages removal until the open round commits, then detaches at the round
    boundary; and failed adoptions emit alarms with bounded retries."""
    from mesh.runtime.trunk_syncer.syncer import SyncerError

    clk = _Clock(1000.0)
    hub = _SharedHub()
    views_all = {f: _make_view(f, 32) for f in range(2)}
    pubs = {f: torch.zeros(32, dtype=torch.bfloat16) for f in range(2)}
    digs = {f: pub_digest(pubs[f], views_all[f]) for f in range(2)}
    roster = {1: Member(1, 1.0, True), 2: Member(1, 1.0, False)}
    tp = {n: ThroughputClass(max_tokens_per_step=16384, active_for_mass=True) for n in roster}
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=2, H=4, tau=1, min_cohort=2, quorum_owners=1,
        dynamic_roster=False, live_roster_rounds=True, fold_at_intake=True,
        close_budget="5.0", step_s_init=0.25, grace_gamma=0.1,
    )
    states_a = {
        f: FragmentSyncState.genesis(f, pubs[f].clone(), classes=(CLS_RDA,), digest=digs[f], views=views_all[f])
        for f in (0, 1)
    }
    sa = TrunkSyncer(
        transport=hub, states=states_a, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("test-boundary", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views=dict(views_all), clock=clk, holder="hA:1",
        allow_empty_fragments=True,
    )
    sa.start(clk())
    ha = object.__new__(RSH.Home)
    ha.cfg = SimpleNamespace(self_relay="hA:1", fragments=2, home_map={0: "hA:1", 1: "hA:1"}, dynamic_homes=True, run_id="r1")
    ha.syncer = sa
    ha.syncer_cfg = cfg
    ha.fragments = [0, 1]
    ha.views = dict(views_all)
    ha.service = {f: RSH.collections.deque(maxlen=16) for f in (0, 1)}
    ha.close_reasons = {f: RSH.collections.Counter() for f in (0, 1)}
    ha.recent = {f: RSH.collections.deque(maxlen=16) for f in (0, 1)}
    ha.last_record = {}
    ha.origin = {0: "genesis", 1: "genesis"}
    ha.finalized = {}
    ha._lock = RSH.threading.RLock()
    ha._pending_home_removals = set()
    ha._adopt_failures = {}
    ha._views_for_fragment = lambda fid: views_all[int(fid)]
    ha._genesis_state_for_fragment = lambda fid: FragmentSyncState.genesis(
        int(fid), pubs[int(fid)].clone(), classes=(CLS_RDA,), digest=digs[int(fid)], views=views_all[int(fid)]
    )

    # Submit 1 offer (of 2) to fragment 1 -> round is OPEN with an admitted offer!
    env1, pk1 = _make_offer(1, 1, 0, digs[1], views_all[1][CLS_RDA], seed=701, term=hub.terms[1])
    hub.submit(env1, pk1)
    sa.tick(clk.advance(0.5))
    assert sa.has_open_offers(1) is True

    # Direct remove_fragment refuses to abandon open round!
    with pytest.raises(SyncerError, match="refusing to abandon open round"):
        sa.remove_fragment(1)

    # apply_home_map stages fragment 1 instead of dropping its admitted offer!
    new_map = {0: "hA:1", 1: "hB:1"}
    res = ha.apply_home_map(new_map, epoch=2)
    assert res["deferred"] == [1]
    assert res["removed"] == []
    assert 1 in ha.fragments

    # Second offer arrives and round closes -> commits v1 with BOTH offers, then detaches at boundary!
    env2, pk2 = _make_offer(1, 2, 0, digs[1], views_all[1][CLS_RDA], seed=702, term=hub.terms[1])
    hub.submit(env2, pk2)
    sa.tick(clk.advance(6.0))
    assert len(hub.records[1]) == 1 and hub.records[1][0][0].version == 1
    assert {c.node_id for c in hub.records[1][0][0].accepted()} == {1, 2}
    # No new round was opened on fragment 1; _complete_pending_removals detaches cleanly!
    detached = ha._complete_pending_removals()
    assert detached == [1]
    assert 1 not in ha.fragments
    assert 1 not in sa.fragments

    # Failed adoption on a home raises an alarm (never silent debug)
    def _boom(_fid):
        raise RuntimeError("relay checkpoint unavailable")

    ha._views_for_fragment = _boom
    res_fail = ha.apply_home_map({0: "hA:1", 1: "hA:1"}, epoch=3)
    assert 1 in res_fail["failed_adopt"]
    assert any("home_map_adopt_failed:f1:epoch=3" in str(a) for a in sa.alarms)


def test_adopt_before_first_checkpoint_replays_from_genesis_and_refuses_stale_head():
    """Adopting a fragment with v>0 and no checkpoint yet must streaming-replay
    from genesis+records when envelopes exist, and refuse stale genesis_state
    when head.version > adopted.version (never silently adopting v0)."""
    from mesh.runtime.trunk_syncer.syncer import ReplayError, prepare_adopt_fragment_from_transport

    clk = _Clock(1000.0)
    hub = _SharedHub()
    views0 = _make_view(0, 32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    dig0 = pub_digest(pub0, views0)
    roster = {1: Member(1, 1.0, True), 2: Member(1, 1.0, False)}
    tp = {n: ThroughputClass(max_tokens_per_step=16384, active_for_mass=True) for n in roster}
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    # absolute_every=8 -> v1 commits WITHOUT writing any checkpoint yet!
    lcfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1, step_s_init=0.25,
        close_budget="5.0", grace_gamma=0.1, absolute_every=8,
        live_roster_rounds=True, fold_at_intake=True,
    )
    sa = TrunkSyncer(
        transport=hub,
        states={0: FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=dig0, views=views0)},
        roster=dict(roster),
        throughput=dict(tp),
        bounds=Bounds("test-adopt-preckpt", min_quorum_owners=1),
        run_epoch=0,
        cfg=cfg,
        loop_cfg=lcfg,
        views={0: views0},
        clock=clk,
        holder="hA:1",
        allow_empty_fragments=True,
    )
    sa.start(clk())
    for nid in (1, 2):
        env, pk = _make_offer(0, nid, 0, dig0, views0[CLS_RDA], seed=900 + nid, term=hub.terms[0])
        hub.submit(env, pk)
    sa.tick(clk.advance(6.0))
    assert len(hub.records[0]) == 1 and hub.records[0][0][0].version == 1
    hub.checkpoints.pop(0, None)  # simulate no checkpoint persisted yet
    assert hub.get_checkpoint(0) is None

    # 1. Adopting with records+envelopes present replays cleanly from genesis to v1!
    sb = TrunkSyncer(
        transport=hub,
        states={},
        roster=dict(roster),
        throughput=dict(tp),
        bounds=Bounds("test-adopt-preckpt", min_quorum_owners=1),
        run_epoch=0,
        cfg=cfg,
        loop_cfg=lcfg,
        views={},
        clock=clk,
        holder="hB:1",
        allow_empty_fragments=True,
    )
    sb.start(clk())
    gen_st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=dig0, views=views0)
    st_adopted, since_seq = prepare_adopt_fragment_from_transport(sb, 0, views=views0, genesis_state=gen_st)
    assert st_adopted.version == 1
    assert st_adopted.digest == hub.records[0][0][0].digest
    assert since_seq == 0

    # 2. If relay head is v1 but records are not visible yet, adopting MUST fail closed (never adopt stale v0)!
    class _StaleHeadTransport:
        def head_info(self, _p):
            return {"known": True, "version": 1, "digest": hub.records[0][0][0].digest}

        def get_checkpoint(self, _p):
            return None

        def poll_records(self, _p, _since):
            return []

    sc = TrunkSyncer(
        transport=_StaleHeadTransport(),
        states={},
        roster=dict(roster),
        throughput=dict(tp),
        bounds=Bounds("test-adopt-preckpt", min_quorum_owners=1),
        run_epoch=0,
        cfg=cfg,
        loop_cfg=lcfg,
        views={},
        clock=clk,
        holder="hC:1",
        allow_empty_fragments=True,
    )
    with pytest.raises(ReplayError, match="relay head v1 > adopted v0"):
        prepare_adopt_fragment_from_transport(
            sc,
            0,
            views=views0,
            genesis_state=FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=dig0, views=views0),
        )


def test_two_phase_handoff_closes_boundary_and_replicates_before_map_flip(tmp_path):
    """POST /handoff stages a departing fragment with an open quorum-met round,
    closes it immediately at the round boundary (bypassing period_s wait), writes
    a departure checkpoint, and detaches cleanly before the signed home_map flips."""
    import urllib.request
    from ops.launch.fine3.launch_common import _handoff_departing_homes

    clk = _Clock(1000.0)
    hub = _SharedHub()
    views0 = _make_view(0, 32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    dig0 = pub_digest(pub0, views0)
    roster = {1: Member(1, 1.0, True), 2: Member(1, 1.0, False)}
    tp = {n: ThroughputClass(max_tokens_per_step=16384, active_for_mass=True) for n in roster}
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    # Long period (120s) + absolute_every=8 so without handoff_fast_close this would not close at t+1s
    lcfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1, step_s_init=1.0,
        close_budget="120.0", grace_gamma=0.1, absolute_every=8,
        live_roster_rounds=True, fold_at_intake=True,
    )
    sa = TrunkSyncer(
        transport=hub,
        states={0: FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=dig0, views=views0)},
        roster=dict(roster),
        throughput=dict(tp),
        bounds=Bounds("test-handoff", min_quorum_owners=1),
        run_epoch=0,
        cfg=cfg,
        loop_cfg=lcfg,
        views={0: views0},
        clock=clk,
        holder="hA:1",
        allow_empty_fragments=True,
    )
    sa.start(clk())
    for nid in (1, 2):
        env, pk = _make_offer(0, nid, 0, dig0, views0[CLS_RDA], seed=700 + nid, term=hub.terms[0])
        hub.submit(env, pk)
    # Ingest at t+1s (far before 120s period_s) -> round stays open with 2 admitted offers
    sa.tick(clk.advance(1.0))
    assert sa.has_open_offers(0)
    assert len(hub.records.get(0, [])) == 0

    ha = object.__new__(RSH.Home)
    ha.cfg = SimpleNamespace(self_relay="hA:1", fragments=1, dynamic_homes=True, run_id="r" * 32, tick_s=0.05)
    ha.syncer = sa
    ha.fragments = [0]
    ha.views = {0: views0}
    ha.service = {0: RSH.collections.deque(maxlen=16)}
    ha.close_reasons = {0: RSH.collections.Counter()}
    ha.recent = {0: RSH.collections.deque(maxlen=16)}
    ha.last_record = {}
    ha.origin = {0: "genesis"}
    ha.records_seen = 0
    ha.ticks = 0
    ha.tick_s_window = RSH.collections.deque(maxlen=16)
    ha._checkpoint_wave_worker = None
    ha._lock = RSH.threading.RLock()
    ha._pending_home_removals = set()
    ha._adopt_failures = {}
    ha._home_map_epoch = 0
    ha.control_token = "tok-handoff-123"
    # (the schema field: what every real trunk home's /status carries; the launcher posts its control token
    # only to a peer that answers as a home, tests/ops/test_relay_port_taken.py)
    ha.status = lambda: {"schema": "syncer-home-status-v1", "fragments": list(ha.fragments)}
    ha.healthy = lambda: True

    state_dir = tmp_path / "home0_state"
    state_dir.mkdir()
    (state_dir / "control.token").write_text("tok-handoff-123\n", encoding="utf-8")

    srv = RSH.serve_status(ha, "127.0.0.1", 0)
    port = srv.server_address[1]
    stop_tick = RSH.threading.Event()

    def _tick_loop():
        while not stop_tick.is_set():
            with ha._lock:
                sa.tick(clk.advance(0.1))
            ha._complete_pending_removals()
            RSH.time.sleep(0.05)

    t = RSH.threading.Thread(target=_tick_loop, daemon=True)
    t.start()
    try:
        res = _handoff_departing_homes(
            {"homes": [
                {"self_relay": "hA:1", "status_port": port, "state_dir": str(state_dir)},
                # Dead/unreachable home must be skipped cleanly without raising
                {"self_relay": "hDead:1", "status_port": 1, "state_dir": str(state_dir)},
            ]},
            {0: "hB:1"},
            timeout_s=5.0,
        )
    finally:
        stop_tick.set()
        t.join(timeout=2.0)
        srv.shutdown()
        srv.server_close()

    assert res["hA:1"]["detached"] == [0]
    assert res["hA:1"]["pending"] == []
    assert ha.fragments == []
    assert 0 not in sa.fragments
    # Boundary round committed to v1 AND departure checkpoint written at v1!
    assert len(hub.records[0]) == 1 and hub.records[0][0][0].version == 1
    assert hub.get_checkpoint(0) is not None
    assert hub.get_checkpoint(0)[0].version == 1


def test_mixed_homes_lease_loss_recovers_after_departing_fragment_detaches():
    """Regression: when a relay flips a departing fragment before the old home detaches it,
    lease renewal returns mixed_homes -> lease_lost=True. Once the departing fragment detaches
    (or on subsequent ticks under dynamic_homes), mixed_homes MUST NOT cause terminal lease loss,
    and removing/detaching the departing fragment MUST immediately re-acquire the lease on the
    clean remaining fragments so subsequent closes and handoffs succeed."""
    clk = _Clock(1000.0)
    hub = _SharedHub()
    # Simulate relay rejecting any lease/renew request that includes fragment 1 (already cut over).
    orig_lease = hub.lease
    orig_renew = hub.renew_lease

    def _mixed_lease(fragment_ids, *, genesis=None, token=None):
        if 1 in [int(f) for f in fragment_ids]:
            raise RuntimeError("mixed_homes")
        return orig_lease(fragment_ids, genesis=genesis, token=token)

    def _mixed_renew(credentials=None, fragment_ids=None):
        if fragment_ids and 1 in [int(f) for f in fragment_ids]:
            raise RuntimeError("mixed_homes")
        return orig_renew(credentials=credentials, fragment_ids=fragment_ids)

    views_all = {f: _make_view(f, 32) for f in range(2)}
    pubs = {f: torch.zeros(32, dtype=torch.bfloat16) for f in range(2)}
    digs = {f: pub_digest(pubs[f], views_all[f]) for f in range(2)}
    roster = {1: Member(1, 1.0, True), 2: Member(1, 1.0, False)}
    tp = {n: ThroughputClass(max_tokens_per_step=16384, active_for_mass=True) for n in roster}
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=2, H=4, tau=1, min_cohort=2, quorum_owners=1,
        dynamic_roster=False, live_roster_rounds=True, fold_at_intake=True,
        close_budget="5.0", step_s_init=0.25, grace_gamma=0.1, lease_reacquire_max=3,
    )
    states_a = {
        f: FragmentSyncState.genesis(f, pubs[f].clone(), classes=(CLS_RDA,), digest=digs[f], views=views_all[f])
        for f in (0, 1)
    }
    sa = TrunkSyncer(
        transport=hub, states=states_a, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("test-mixed", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views=dict(views_all), clock=clk, holder="hA:1",
        allow_empty_fragments=True,
    )
    sa.start(clk())

    ha = object.__new__(RSH.Home)
    ha.cfg = SimpleNamespace(self_relay="hA:1", fragments=2, home_map={0: "hA:1", 1: "hA:1"}, dynamic_homes=True, run_id="r1")
    ha.syncer = sa
    ha.syncer_cfg = cfg
    ha.fragments = [0, 1]
    ha.views = dict(views_all)
    ha.service = {f: RSH.collections.deque(maxlen=16) for f in (0, 1)}
    ha.close_reasons = {f: RSH.collections.Counter() for f in (0, 1)}
    ha.recent = {f: RSH.collections.deque(maxlen=16) for f in (0, 1)}
    ha.last_record = {}
    ha.origin = {0: "genesis", 1: "genesis"}
    ha.records_seen = 0
    ha.ticks = 0
    ha.tick_s_window = RSH.collections.deque(maxlen=16)
    ha._checkpoint_wave_worker = None
    ha._lock = RSH.threading.RLock()
    ha._pending_home_removals = set()
    ha._adopt_failures = {}
    ha._home_map_epoch = 0

    # Relay cuts fragment 1 over to hB before hA removes it -> mixed_homes triggers lease_lost!
    hub.lease = _mixed_lease
    hub.renew_lease = _mixed_renew
    sa._lose_lease("renew:mixed_homes", clk())
    assert sa.lease_lost is True

    # Even after > lease_reacquire_max ticks with mixed_homes, dynamic_homes must NOT go terminal!
    for _ in range(5):
        clk.advance(1.0)
        sa.tick(clk())
    assert sa._lease_terminal is False, "mixed_homes under dynamic_homes must not cause permanent _lease_terminal"

    # Now hA applies the new map removing fragment 1 -> lease MUST immediately re-acquire for [0]!
    res = ha.apply_home_map({0: "hA:1", 1: "hB:1"}, epoch=2)
    assert res["removed"] == [1]
    assert ha.fragments == [0]
    assert sa.lease_lost is False, "removing mixed fragment must immediately re-acquire lease"
    assert sa._lease_terminal is False


def test_prepare_adopt_polls_records_without_blobs_and_inherits_live_step_ema():
    """Regression:
    1) prepare_adopt_fragment_from_transport MUST call poll_records(..., include_blobs=False)
       so adoption never stalls when historical published blobs were GC'd or unreplicated.
    2) add_fragment on a freshly respawned home (closed=0) MUST inherit step_ema from
       self._live learner step times when available instead of falling back to 3.3s cold-start."""
    from mesh.runtime.trunk_syncer.syncer import prepare_adopt_fragment_from_transport

    clk = _Clock(1000.0)
    hub = _SharedHub()
    views_0 = _make_view(0, 32)
    pub0 = torch.zeros(32, dtype=torch.bfloat16)
    dig0 = pub_digest(pub0, views_0)
    roster = {1: Member(1, 1.0, True), 2: Member(1, 1.0, False)}
    tp = {n: ThroughputClass(max_tokens_per_step=16384, active_for_mass=True) for n in roster}
    cfg = SyncerConfig(H=4, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0, min_cohort=2, weight_quality_exp=0.0)
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=4, tau=1, min_cohort=2, quorum_owners=1,
        dynamic_roster=False, live_roster_rounds=True, fold_at_intake=True,
        close_budget="5.0", step_s_init=3.5, grace_gamma=0.1,
    )
    sa = TrunkSyncer(
        transport=hub, states={}, roster=dict(roster), throughput=dict(tp),
        bounds=Bounds("test-adopt-meta", min_quorum_owners=1), run_epoch=0,
        loop_cfg=loop_cfg, cfg=cfg, views={0: views_0}, clock=clk, holder="hNew:1",
        allow_empty_fragments=True,
    )
    sa.start(clk())
    # Record live learner step_s=0.25s on freshly respawned home (no closed clocks yet)
    sa._live[1] = (0.25, clk())
    sa._live[2] = (0.25, clk())

    # Wrap transport.poll_records to assert include_blobs=False is passed!
    seen_include_blobs: list[bool] = []
    orig_poll = hub.poll_records

    def _checked_poll(fragment_id: int, since_version: int, *, include_blobs: bool = True):
        seen_include_blobs.append(bool(include_blobs))
        if include_blobs:
            # Simulate GC'd historical published blob causing empty return when include_blobs=True
            return []
        return orig_poll(fragment_id, since_version)

    hub.poll_records = _checked_poll
    gen_st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=dig0, views=views_0)
    st_p, _seq = prepare_adopt_fragment_from_transport(sa, 0, views=views_0, genesis_state=gen_st)
    assert seen_include_blobs == [False], f"expected include_blobs=False, got {seen_include_blobs}"

    sa.add_fragment(0, st_p, views=views_0, since_seq=0, now=clk())
    assert sa._clocks[0].step_ema == pytest.approx(0.25), f"expected inherited live step_ema=0.25, got {sa._clocks[0].step_ema}"



