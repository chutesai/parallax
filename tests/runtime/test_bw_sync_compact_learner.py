"""Sealed ``legacy_trunk_home.sync_compact`` end to end: the REAL learner object, a real home (the
harness of test_trunk_exact_publication.py), real mirror PROCESSES (dist.py) that compose, and a
hostile mirror process of its own (tests/runtime/_bw_compose_attacker.py).

The test process plays the operator (it holds the distribution key and pushes the home's published
blobs to the mirrors, as the home's pusher does in a run) and reads results.

1. A learner that is many versions behind installs ONE composed delta and holds the same parameter
   bits and the same signed digest as a learner that installs every version; it reads a fraction of
   the bytes; the mirror built the composition once for two learners.
2. A mirror that forges the composition costs one transfer: the learner refuses it (digest of the
   signed record), sets the mirror aside and installs the chain blob by blob. Without the fix (no
   check) the forged state would be installed: the assertion on the final digest is what fails.
3. With a period the learner leaves the fragment where it is, offers nothing on a version it knows
   is behind, and installs when the chain limit, the period or its own boundary says so.
4. Without the key nothing changes: no request to compose is made.
5. The sealed key's validation and defaults.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer import compact as C
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import zblob
from mesh.wire.status import DynError
from tests.runtime.test_dist_mirrors import REPO, RUN, Tier, tier  # noqa: F401  (the fixture)
from tests.runtime.test_trunk_exact_publication import _real_learner_run


class _Relay:
    """The relay transport's read side over the home's hub: records with or without their blobs, and a
    count of the blob bytes it had to send itself."""

    def __init__(self, hub) -> None:
        self._hub = hub
        self.blob_bytes = 0
        self.record_polls = 0
        self.envelopes_before = len(hub.envelopes)

    def __getattr__(self, name):
        return getattr(self._hub, name)

    def poll_records(self, fragment_id, since_version, *, max_records=0, include_blobs=True):
        rows = self._hub.poll_records(fragment_id, since_version, max_records=max_records)
        self.record_polls += 1
        if not include_blobs:
            return [(r, None) for r, _b in rows]
        self.blob_bytes += sum(len(b) for _r, b in rows if b)
        return rows

    def poll_next_record(self, fragment_id, since_version):
        return self.poll_records(fragment_id, since_version, max_records=1)


def _run_home():
    """A home and four real learners with compressed exact deltas; returns the home, its records and
    the genesis state (the same construction as the harness: its generator and seed)."""
    records, _bits, home = _real_learner_run(True, zstd_level=3)
    g = torch.Generator().manual_seed(21)
    pub0 = (torch.randn(4096, generator=g).sign() * (0.5 + torch.rand(4096, generator=g))).to(torch.bfloat16)
    return home, records, pub0


def _late_learner(home, pub0, transport, *, node_id, max_chain=0, period_s=0.0, H=8, clock=None, keep_blobs=256):
    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner

    params = {"w0": pub0.clone()}
    lcfg = LearnerConfig(
        H=H, tau=2, density_schedule=((0, 1.0),), sensitive_density=1.0, debt_density_ratio=0.0,
        anchor_windows=True, fold_on_install=True, schedule_by_version=True, p1_partial=True, p1_margin_s=0.5,
        p1_phase_jitter=False, poll_interval_s=0.0, poll_workers=1, rewarm_steps=0, run_epoch=0, block_size=32,
        csrda=CoupledSparseRDAConfig(), keep_blobs=int(keep_blobs), sync_compact_max_chain=int(max_chain),
        sync_compact_period_s=float(period_s),
    )
    clk = clock if clock is not None else home._clock
    lrn = TrunkLearner(
        fragments=[[TensorFragmentView("w0")]], params=params, node_id=node_id, incarnation=1, is_owner=False,
        cfg=lcfg, transport=transport, device=torch.device("cpu"), term=1, on_reset=lambda _fid, _views: None,
        clock=clk, wall_clock=clk,
    )
    return lrn, params


def _drive(lrn, clk, rounds):
    staged = 0
    for _ in range(rounds):
        clk.advance(0.5)
        lrn.process_once()
        ready = lrn.poll_installs()
        if ready:
            staged += len(ready)
            lrn.swap_installs(ready)
    return staged


def _metrics(lrn) -> dict:
    return lrn.metrics() if callable(getattr(lrn, "metrics", None)) else dict(getattr(lrn, "_m", {}))


def _push_all(tier, follower, records):
    pusher = tier.pusher(follower)
    stats = {}
    for rec, blob in records:
        if blob:
            stats[int(rec.version)] = pusher.push(str(rec.blob_cid), blob)
    return stats


def _health(tier, name):
    return tier.health(name)


def test_a_learner_far_behind_installs_one_composed_delta_to_the_same_bits(tier: Tier):
    from mesh.runtime.trunk_syncer import dist
    home, records, pub0 = _run_home()
    clk = home._clock
    head = int(home.state(0).version)
    updates = [(r, b) for r, b in records if b]
    assert head >= 6 and len(updates) >= 4
    assert all(XD.is_exact_delta(zblob.unwrap(b, numel=4096) if zblob.is_zblob(b) else b) for _r, b in updates[1:])
    a = tier.start("a", extra=["--compose"])
    signed = tier.publish_list(["a"])
    follower = tier.follower([a], signed)
    _push_all(tier, follower, records)

    # every version by itself (no key): the reference
    relay0 = _Relay(home.transport)
    t0 = dist.MirrorBlobTransport(relay0, tier.fetcher(follower, 501))
    ref, ref_params = _late_learner(home, pub0, t0, node_id=501)
    ref_staged = _drive(ref, clk, 4 * head + 40)
    ref_bytes = int(t0.dist_counters["bytes_from_mirrors"]) + int(t0.dist_counters["bytes_from_relay"])
    assert int(ref._slots[0].version) == head and ref_staged >= len(updates)
    assert _health(tier, "a").get("compose_gets", 0) == 0          # without the key nobody asks a mirror to compose

    got = {}
    for node in (502, 503):
        relay = _Relay(home.transport)
        fetcher = tier.fetcher(follower, node)
        t = dist.MirrorBlobTransport(relay, fetcher)
        lrn, params = _late_learner(home, pub0, t, node_id=node, max_chain=64)
        staged = _drive(lrn, clk, 4 * head + 40)
        m = _metrics(lrn)
        got[node] = (lrn, params, staged, m, relay, t, fetcher)
        assert int(lrn._slots[0].version) == head
        assert str(lrn._slots[0].digest) == str(home.state(0).digest) == str(ref._slots[0].digest)
        assert torch.equal(params["w0"].view(torch.int16), ref_params["w0"].view(torch.int16))
        assert torch.equal(lrn._slots[0].pub.view(torch.int16), home.state(0).pub.reshape(-1).view(torch.int16))
        assert int(m.get("sync_compact_installs", 0)) >= 1 and int(m.get("sync_compact_refused", 0)) == 0
        assert staged < ref_staged
        composed_bytes = int(fetcher.counters.get("compose_bytes", 0))
        total = composed_bytes + int(t.dist_counters["bytes_from_mirrors"]) + int(t.dist_counters["bytes_from_relay"])
        assert 0 < total < ref_bytes, (total, ref_bytes)
        assert relay.blob_bytes == 0                                # nothing of it came from the relay
    c = _health(tier, "a")
    assert c.get("compose_gets", 0) >= 2 and c.get("compose_built", 0) < c.get("compose_gets", 0)   # built once, served twice
    Path(os.environ.get("BW_SYNC_COMPACT_OUT", os.devnull)).write_text(json.dumps({
        "head_version": head, "update_versions": len(updates), "bytes_every_version": ref_bytes,
        "bytes_composed": int(got[502][6].counters.get("compose_bytes", 0)) + int(got[502][5].dist_counters["bytes_from_mirrors"]),
        "installs_every_version": ref_staged, "installs_composed": got[502][2], "mirror_counters": c,
    }, sort_keys=True))


def _start_attacker(tier: Tier, name: str) -> str:
    port_file = tier.tmp / f"{name}.port.json"
    cmd = [sys.executable, "-m", "tests.runtime._bw_compose_attacker", "mirror", "--directory", str(tier.tmp / f"store_{name}"),
           "--run-id", RUN, "--sealed-json", str(tier.sealed_path), "--port-file", str(port_file), "--port", "0",
           "--status-out", str(tier.tmp / f"{name}.status.json")]
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1"),
                            stdout=open(tier.tmp / f"{name}.log", "wb"), stderr=subprocess.STDOUT)
    tier.procs[name] = proc
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not port_file.is_file():
        assert proc.poll() is None, (tier.tmp / f"{name}.log").read_text()
        time.sleep(0.05)
    url = f"http://127.0.0.1:{json.loads(port_file.read_text())['port']}"
    tier.urls[name] = url
    return url


def test_a_mirror_that_forges_the_composition_costs_one_transfer_and_nothing_wrong_is_installed(tier: Tier):
    from mesh.runtime.trunk_syncer import dist
    home, records, pub0 = _run_home()
    clk = home._clock
    head = int(home.state(0).version)
    evil = _start_attacker(tier, "evil")
    signed = tier.publish_list(["evil"])
    follower = tier.follower([evil], signed)
    _push_all(tier, follower, records)
    relay = _Relay(home.transport)
    fetcher = tier.fetcher(follower, 601)
    t = dist.MirrorBlobTransport(relay, fetcher)
    # keep_blobs 8, the profile's value, with the head further ahead than that: the refused composition
    # must lead to the chain read blob by blob, NOT to a hydrate from an absolute
    assert head > 8
    lrn, params = _late_learner(home, pub0, t, node_id=601, max_chain=64, keep_blobs=8)
    _drive(lrn, clk, 6 * head + 60)
    m = _metrics(lrn)
    assert _health(tier, "evil").get("forged_compositions", 0) >= 1, "the attacker was never asked: the test proves nothing"
    assert int(m.get("sync_compact_refused", 0)) >= 1 and int(m.get("sync_compact_installs", 0)) == 0
    # nothing wrong was installed: the learner holds the home's state and signed digest
    assert int(lrn._slots[0].version) == head and str(lrn._slots[0].digest) == str(home.state(0).digest)
    assert torch.equal(lrn._slots[0].pub.view(torch.int16), home.state(0).pub.reshape(-1).view(torch.int16))
    assert int(m.get("digest_mismatches", 0)) == 0 and int(m.get("hydrates_completed", 0)) == 0
    assert not any(k.startswith("hydrate_flag_") and int(v) for k, v in m.items()), m
    # the forging mirror was set aside for it (the longest avoidance at once)
    assert any(why == "compose_garbage" for _url, why, _s in fetcher.avoid_events)
    assert int(fetcher.by_mirror[evil].get("compose_garbage", 0)) == 1


def test_with_a_period_the_fragment_waits_and_no_offer_is_built_on_a_version_known_to_be_behind(tier: Tier):
    from mesh.runtime.trunk_syncer import dist
    home, records, pub0 = _run_home()
    clk = home._clock
    head = int(home.state(0).version)
    assert head >= 6
    a = tier.start("a", extra=["--compose"])
    signed = tier.publish_list(["a"])
    follower = tier.follower([a], signed)
    _push_all(tier, follower, records)
    relay = _Relay(home.transport)
    t = dist.MirrorBlobTransport(relay, tier.fetcher(follower, 701))
    first = head - 2
    lrn, _params = _late_learner(home, pub0, t, node_id=701, max_chain=first, period_s=500.0, H=64)
    # the first poll sees a chain as long as a mirror composes: brought forward by exactly that
    _drive(lrn, clk, 3)
    assert int(lrn._slots[0].version) == first and int(_metrics(lrn).get("sync_compact_installs", 0)) == 1
    # the rest waits: not the learner's boundary (64 steps), the period has not passed, no offer of its own
    _drive(lrn, clk, 40)
    m = _metrics(lrn)
    assert int(lrn._slots[0].version) == first and int(m.get("sync_deferred_polls", 0)) >= 10
    assert relay.blob_bytes == 0
    # a step boundary while behind: no offer is built on the old version (the home would refuse it as stale)
    sent_before = len(home.transport.envelopes)
    lrn._slots[0].c_steps = 64
    lrn.on_step_completed(64, 1024, step_s=1.0)
    assert int(_metrics(lrn).get("sync_behind_skips", 0)) >= 1 and len(home.transport.envelopes) == sent_before
    # ... and that boundary makes the fragment due: it is brought to the head
    staged = _drive(lrn, clk, 8)
    assert int(lrn._slots[0].version) == head and 1 <= staged <= 2
    assert str(lrn._slots[0].digest) == str(home.state(0).digest)


def test_the_period_alone_brings_a_waiting_fragment_forward(tier: Tier):
    from mesh.runtime.trunk_syncer import dist
    home, records, pub0 = _run_home()
    clk = home._clock
    head = int(home.state(0).version)
    a = tier.start("a", extra=["--compose"])
    follower = tier.follower([a], tier.publish_list(["a"]))
    _push_all(tier, follower, records)
    t = dist.MirrorBlobTransport(_Relay(home.transport), tier.fetcher(follower, 801))
    lrn, _params = _late_learner(home, pub0, t, node_id=801, max_chain=64, period_s=30.0, H=64)
    _drive(lrn, clk, 20)                                   # 10 s: inside the period
    assert int(lrn._slots[0].version) == 0
    _drive(lrn, clk, 50)                                   # 35 s in all
    assert int(lrn._slots[0].version) == head and int(_metrics(lrn).get("sync_compact_installs", 0)) == 1


def test_the_key_validates_needs_exact_deltas_and_mirrors_and_is_absent_by_default():
    from mesh.runtime.trunk_syncer.learner import LearnerConfig

    def run(**lth):
        return {"trunk_authority": "legacy_home",
                "legacy_trunk_home": {"v": 1, "run_id": "r-sync-compact", "relays": ["127.0.0.1:10001"], **lth}}
    assert LearnerConfig().sync_compact_max_chain == 0 and LearnerConfig().sync_compact_period_s == 0.0
    mirrors = {"v": 1, "keys": ["11" * 32]}
    good = {"v": 1, "max_chain": 64, "period_s": 900}
    TA.validate(run(exact_publication=True, dist_mirrors=mirrors, sync_compact=good))
    assert TA.sealed_scale_env(run(exact_publication=True, dist_mirrors=mirrors, sync_compact=good)) == {
        "MESH_TRUNK_EXACT_PUBLICATION": "1"}                  # the map derives no environment variable
    for bad in ({"v": 1}, {"v": 2, "max_chain": 8}, {"v": 1, "max_chain": 1}, {"v": 1, "max_chain": 129},
                {"v": 1, "max_chain": 8, "period_s": -1}, {"v": 1, "max_chain": 8, "period_s": 1.5},
                {"v": 1, "max_chain": True}, {"v": 1, "max_chain": 8, "x": 1}, "yes"):
        with pytest.raises(DynError):
            TA.validate(run(exact_publication=True, dist_mirrors=mirrors, sync_compact=bad))
    TA.validate(run(exact_publication=True, dist_mirrors=mirrors, sync_compact={"v": 1, "max_chain": 64, "dyadic": 1}))
    for bad in ({"v": 1, "max_chain": 8, "dyadic": 2}, {"v": 1, "max_chain": 8, "dyadic": True}):
        with pytest.raises(DynError):
            TA.validate(run(exact_publication=True, dist_mirrors=mirrors, sync_compact=bad))
    with pytest.raises(DynError):
        TA.validate(run(dist_mirrors=mirrors, sync_compact=good))              # not without exact deltas
    with pytest.raises(DynError):
        TA.validate(run(exact_publication=True, sync_compact=good))            # not without mirrors
    assert "sync_compact" in TA._OPTIONAL_CONFIG_KEYS and "sync_compact" in TA.SEALED_SCALE_MAP_KEYS
    with pytest.raises(ValueError):
        C.validate_sealed({"v": 1, "max_chain": 0})


def test_under_the_rotation_a_waiting_fragment_is_due_exactly_when_the_newest_round_is_this_learners_turn():
    """``_sync_due`` with ``coverage_spread``: the plan of the round that opens at the newest waiting version
    is read from the waiting records themselves (the stamps the home writes into every record), and the
    fragment is due for exactly the learners the home schedules for that round."""
    from types import SimpleNamespace

    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
    from mesh.runtime.trunk_syncer import coverage as COV
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner

    class NoRelay:
        def head(self, fragment_id):
            return None

    strata, rot = 5, 10                                     # a rotation of 5 classes that started at version 10
    recs = [SimpleNamespace(version=v, digest=f"d{v}", prev_digest=f"d{v - 1}",
                            stats={COV.STAT_M: float(strata), COV.STAT_ROT: float(rot)}) for v in range(10, 14)]
    salt = "d10"                                            # the digest of the rotation's first record
    due_nodes, not_due_nodes = [], []
    for node in range(1, 41):
        params = {"w0": torch.zeros(4096, dtype=torch.bfloat16)}
        lcfg = LearnerConfig(H=64, tau=2, density_schedule=((0, 1.0),), sensitive_density=1.0, debt_density_ratio=0.0,
                             anchor_windows=True, poll_interval_s=0.0, poll_workers=1, rewarm_steps=0, run_epoch=0,
                             block_size=32, csrda=CoupledSparseRDAConfig(), coverage_spread=True,
                             sync_compact_max_chain=64, sync_compact_period_s=10_000.0)
        lrn = TrunkLearner(fragments=[[TensorFragmentView("w0")]], params=params, node_id=node, incarnation=1,
                           is_owner=False, cfg=lcfg, transport=NoRelay(), device=torch.device("cpu"), term=1,
                           on_reset=lambda _fid, _views: None, clock=lambda: 100.0, wall_clock=lambda: 100.0)
        slot = lrn._slots[0]
        slot.version = 9                                    # installed before the rotation began: no plan held for it
        got = lrn._sync_due(slot, recs, 100.0)
        want = COV.scheduled(salt, 0, 13, node, strata)     # the round that opens at version 13
        assert got == want, (node, got, want)
        (due_nodes if got else not_due_nodes).append(node)
    assert due_nodes and not_due_nodes                      # both cases occurred among the 40 learners
    # a learner that joined mid-rotation holds no salt for it: it sits the rotation out, so nothing is due
    late = [SimpleNamespace(version=v, digest=f"d{v}", prev_digest=f"d{v - 1}",
                            stats={COV.STAT_M: float(strata), COV.STAT_ROT: float(rot)}) for v in range(12, 14)]
    params = {"w0": torch.zeros(4096, dtype=torch.bfloat16)}
    lrn = TrunkLearner(fragments=[[TensorFragmentView("w0")]], params=params, node_id=due_nodes[0], incarnation=1,
                       is_owner=False, cfg=lcfg, transport=NoRelay(), device=torch.device("cpu"), term=1,
                       on_reset=lambda _fid, _views: None, clock=lambda: 100.0, wall_clock=lambda: 100.0)
    lrn._slots[0].version = 11
    assert lrn._sync_due(lrn._slots[0], late, 100.0) is False


def _rotation_run(tier: Tier, *, period_s: float, max_chain: int, n: int = 16, cap: int = 4, ticks: int = 500):
    """A home with the sealed rotation (coverage_spread, a cohort cap, a fixed round clock) and ``n`` REAL
    learner objects in simulated time, every one reading through a mirror transport; the test process
    pushes each published blob to the mirror process as the home's pusher does in a run."""
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
    from mesh.runtime.trunk_syncer import dist
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner
    from mesh.runtime.trunk_syncer.merge import CLS_RDA, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, pub_digest
    from tests.runtime.test_trunk_live_rounds_hetero import _HubTransport, _make_view, _SimClock

    name = f"m{int(period_s)}_{max_chain}"
    url = tier.start(name, extra=["--compose"])
    follower = tier.follower([url], tier.publish_list([name]))
    pusher = tier.pusher(follower)
    clk, hub = _SimClock(10_000.0), _HubTransport()
    plain_publish = hub.publish

    def publish(record, blob):
        if blob:
            pusher.push(str(record.blob_cid), blob)            # on the mirror before the record is readable
        return plain_publish(record, blob)

    hub.publish = publish
    numel, H, tokens = 4096, 8, 1024
    views = _make_view(numel)
    g = torch.Generator().manual_seed(21)
    pub0 = (torch.randn(numel, generator=g).sign() * (0.5 + torch.rand(numel, generator=g))).to(torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    ids = list(range(1, n + 1))
    roster = {i: Member(incarnation=1, weight=1.0, owner=False) for i in ids}
    tp = {i: ThroughputClass(max_tokens_per_step=tokens * 4, nominal_tokens_per_step=tokens, active_for_mass=True) for i in ids}
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=H, tau=2, slack_steps=H, min_cohort=1, quorum_owners=0, small_fleet_cohort=False,
        dynamic_roster=True, live_roster_rounds=True, allow_ownerless_dynamic_roster=True, step_s_init=1.0,
        weight_quality_exp=0.0, exact_publication=True, publication_zstd_level=3, max_cohort_per_round=cap,
        coverage_spread=True, fixed_round_clock_s=3.0, evict_silent_periods=100000, live_horizon_periods=100000.0,
    )
    cfg = SyncerConfig(H=H, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0,
                       min_cohort=1, weight_quality_exp=0.0, density_schedule="0:1.0", sensitive_density=1.0)
    home = TrunkSyncer(transport=hub, states={0: st0}, roster=roster, throughput=tp,
                       bounds=Bounds(bounds_id="bw-rotation", min_quorum_owners=0), run_epoch=0,
                       loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk, wall_clock=clk)
    home.start(clk())
    learners, params, relays, transports = {}, {}, {}, {}
    for i in ids:
        params[i] = {"w0": pub0.clone()}
        lcfg = LearnerConfig(
            H=H, tau=2, density_schedule=((0, 1.0),), sensitive_density=1.0, debt_density_ratio=0.0,
            anchor_windows=True, fold_on_install=True, schedule_by_version=True, poll_interval_s=0.0, poll_workers=1,
            rewarm_steps=0, run_epoch=0, block_size=32, csrda=CoupledSparseRDAConfig(), coverage_spread=True,
            keep_blobs=8, sync_compact_max_chain=int(max_chain), sync_compact_period_s=float(period_s),
        )
        relays[i] = _Relay(hub)
        transports[i] = dist.MirrorBlobTransport(relays[i], tier.fetcher(follower, i))
        learners[i] = TrunkLearner(
            fragments=[[TensorFragmentView("w0")]], params=params[i], node_id=i, incarnation=1, is_owner=False,
            cfg=lcfg, transport=transports[i], device=torch.device("cpu"), term=1,
            on_reset=lambda _fid, _views: None, clock=clk, wall_clock=clk,
        )
    bump = torch.full((numel,), 2e-5)
    bump[::20] = 0.05
    next_step = {i: clk() + 1.0 for i in ids}
    steps = {i: 0 for i in ids}
    for _ in range(ticks):
        now = clk.advance(0.5)
        for i in ids:
            lrn = learners[i]
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                lrn.swap_installs(ready)
            if now >= next_step[i] - 1e-9:
                next_step[i] += 1.0
                steps[i] += 1
                with torch.no_grad():
                    params[i]["w0"].copy_((params[i]["w0"].float() + bump).to(torch.bfloat16))
                lrn.on_step_completed(steps[i], tokens, step_s=1.0)
            lrn.process_once()
        home.tick(now)
    records = list(hub.records.get(0, []))
    rows = [(str(c.disposition), int(c.node_id)) for r, _b in records for c in r.contributors]
    out = {
        "head": int(home.state(0).version), "updates": sum(1 for _r, b in records if b),
        "strata": sorted({int(float(r.stats.get("cov.m", 1))) for r, _b in records}),
        "accepted": sum(1 for d, _n in rows if d == "accepted"),
        "stale": sum(1 for d, _n in rows if "stale" in d),
        "dispositions": sorted({d for d, _n in rows}),
        "published_bytes": sum(len(b) for _r, b in records if b),
        "learner_blob_bytes": sum(int(t.dist_counters["bytes_from_mirrors"]) + int(t.dist_counters["bytes_from_relay"])
                                  + int(t.dist_fetcher.counters.get("compose_bytes", 0)) for t in transports.values()),
        "composed_installs": sum(int(_metrics(l).get("sync_compact_installs", 0)) for l in learners.values()),
        "composed_versions": sum(int(_metrics(l).get("sync_compact_versions", 0)) for l in learners.values()),
        "deferred_polls": sum(int(_metrics(l).get("sync_deferred_polls", 0)) for l in learners.values()),
        "behind_skips": sum(int(_metrics(l).get("sync_behind_skips", 0)) for l in learners.values()),
        "offers_sent": sum(int(_metrics(l).get("offers_sent", 0)) for l in learners.values()),
        "digest_mismatches": sum(int(_metrics(l).get("digest_mismatches", 0)) for l in learners.values()),
        "refused_compositions": sum(int(_metrics(l).get("sync_compact_refused", 0)) for l in learners.values()),
        "hydrate_flags": sum(int(v) for l in learners.values() for k, v in _metrics(l).items() if k.startswith("hydrate_flag_")),
    }
    # the home stops; every learner then comes to the head (the period is over for the waiting ones)
    clk.advance(max(1.0, float(period_s)) + 1.0)
    digest_of = {int(r.version): str(r.digest) for r, _b in records}
    for i in ids:
        _drive(learners[i], clk, 4 * out["head"] + 40)
        slot = learners[i]._slots[0]
        assert int(slot.version) == out["head"] and str(slot.digest) == digest_of[out["head"]], (i, slot.version)
        assert torch.equal(slot.pub.view(torch.int16), home.state(0).pub.reshape(-1).view(torch.int16))
    return out


def test_live_rounds_with_the_rotation_real_learners_that_wait_for_their_turn_are_admitted_as_before(tier: Tier):
    """The same home and sixteen real learners under the sealed rotation, (a) every version installed as it
    appears, (b) with sync_compact and a period: a fragment waits for the learner's turn. With (b) the
    learners' offers are admitted as with (a) (none refused for a stale version), they read fewer blob
    bytes than were published per learner, and every learner ends on the home's state bit for bit."""
    every = _rotation_run(tier, period_s=0.0, max_chain=0)
    turn = _rotation_run(tier, period_s=1000.0, max_chain=64)
    out = os.environ.get("BW_ROTATION_OUT")
    if out:
        Path(out).write_text(json.dumps({"every_version": every, "on_turn": turn}, indent=1, sort_keys=True) + "\n")
    for run in (every, turn):
        assert max(run["strata"]) >= 3 and run["updates"] >= 12, run
        assert run["digest_mismatches"] == 0 and run["hydrate_flags"] == 0 and run["refused_compositions"] == 0, run
        assert run["stale"] == 0, run
    assert every["composed_installs"] == 0 and every["deferred_polls"] == 0
    assert turn["composed_installs"] >= 16 and turn["composed_versions"] > 2 * turn["composed_installs"] - 16, turn
    assert turn["deferred_polls"] > 0
    # admitted as before: the same number of versions and of accepted offers, within a fifth
    assert turn["updates"] >= 0.8 * every["updates"], (every, turn)
    assert turn["accepted"] >= 0.8 * every["accepted"], (every, turn)
    # and fewer bytes for it: against every version read by every learner
    assert every["learner_blob_bytes"] >= 0.9 * 16 * every["published_bytes"], every
    assert turn["learner_blob_bytes"] < 0.8 * 16 * turn["published_bytes"], turn


def test_the_router_fragment_is_brought_forward_with_one_composed_delta_too(tier: Tier, monkeypatch):
    """A home that publishes the fp32 router family as deltas (sealed router_delta and zstd), a mirror
    process, and two REAL learner objects that are several versions behind: one installs every version, one
    asks for the composed delta. Same state bits, same signed digest, same parameters; fewer installs."""
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.coupled_sparse_rda import TensorFragmentView
    from mesh.runtime.trunk_syncer import dist
    from mesh.runtime.trunk_syncer import router_avg as R
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.learner import FragmentLayout, LearnerConfig, TrunkLearner
    from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
    from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of
    from tests.runtime.test_trunk_syncer_s1a import CoarseTransport

    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    gate_name, beta_name = "layers.0.router.gate.weight", "layers.0.router.qb_beta"
    g = torch.Generator().manual_seed(6)
    gate0 = torch.randn(96, 64, generator=g) * 0.02
    beta0 = torch.randn(96, generator=g) * 0.3

    def fresh_params():
        return {gate_name: torch.nn.Parameter(gate0.clone()), beta_name: torch.nn.Parameter(beta0.clone(), requires_grad=False)}

    params0 = fresh_params()
    layout = FragmentLayout.from_views(0, [TensorFragmentView(gate_name), TensorFragmentView(beta_name)], params0)
    views = class_views(layout)
    pub0 = torch.cat([params0[k].detach().reshape(-1) for k in layout.key_order]).float()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(R.FAMILY,), views=views)
    coarse = CoarseTransport(term=1)
    home = TrunkSyncer(
        states={0: st}, transport=coarse, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
        roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(3)},
        throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(3)},
        views={0: views}, run_epoch=0,
        loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24., router_delta=True,
                                  publication_zstd_level=3), clock=lambda: 0.)
    home.start(now=0.)
    a = tier.start("a", extra=["--compose"])
    follower = tier.follower([a], tier.publish_list(["a"]))
    pusher = tier.pusher(follower)
    rows, now, n = [], 24.0, int(pub0.numel())
    for rnd in range(6):
        for node in range(3):
            vals = st.pub.clone().reshape(-1) + torch.randn(n, generator=g) * 1e-4
            kw = dict(run_epoch=0, term=1, fragment_id=0, version=st.version, node_id=node, incarnation=1,
                      offer_id=f"{node}-{rnd}-{st.version}")
            blob = R.encode(vals, **kw, keys=list(layout.key_order))
            env = Envelope(**kw, c_tokens=24 * (node + 1), c_steps=24, base_digest=st.digest,
                           lanes=(LanePacket(R.FAMILY, float(vals.norm()), 0., cid_of(blob), "", len(blob), 0),),
                           fragment_generation=rnd + 1)
            assert home.intake(env, {(R.FAMILY, "fresh"): blob}, now=now) == "admitted"
        now += 24.0
        home._clock = lambda: now
        rec = home.tick(now=now)[0]
        blob = coarse.blobs[rec.blob_cid]
        assert zblob.is_zblob(blob) and R.is_bit_delta(zblob.unwrap(blob, numel=n))
        pusher.push(str(rec.blob_cid), blob)
        rows.append((rec, blob))
        now += 1.0

    class Relay:
        def __init__(self):
            self.blob_bytes = 0

        def poll_records(self, fragment_id, since_version, *, max_records=0, include_blobs=True):
            page = [(r, b) for r, b in rows if int(r.version) > int(since_version)]
            page = page[:max_records] if max_records else page
            if include_blobs:
                self.blob_bytes += sum(len(b) for _r, b in page)
                return page
            return [(r, None) for r, _b in page]

        def poll_next_record(self, fragment_id, since_version):
            return self.poll_records(fragment_id, since_version, max_records=1)

        def head(self, fragment_id):
            return (int(rows[-1][0].version), str(rows[-1][0].digest))

        def close(self):
            pass

    got = {}
    for name, max_chain in (("every", 0), ("composed", 64)):
        params = fresh_params()
        t = dist.MirrorBlobTransport(Relay(), tier.fetcher(follower, 900 + max_chain))
        lrn = TrunkLearner(fragments=[[TensorFragmentView(gate_name), TensorFragmentView(beta_name)]], params=params,
                           node_id=900 + max_chain, incarnation=1, is_owner=False, device="cpu", transport=t, term=1,
                           optimizer=torch.optim.AdamW([params[gate_name]], lr=3e-4),
                           cfg=LearnerConfig(H=24, require_adapter=True, auto_hydrate=False, poll_interval_s=0.0,
                                             keep_blobs=64, sync_compact_max_chain=max_chain),
                           clock=lambda: 1000.0, wall_clock=lambda: 1000.0)
        staged = 0
        for _ in range(40):
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                staged += len(ready)
                lrn.swap_installs(ready)
        slot = lrn._slots[0]
        assert slot.layout.router and int(slot.version) == 6 and str(slot.digest) == str(st.digest)
        assert torch.equal(slot.pub.reshape(-1).view(torch.int32), st.pub.reshape(-1).view(torch.int32))
        got[name] = (staged, {k: v.detach().clone() for k, v in params.items()}, _metrics(lrn))
    assert got["every"][0] == 6 and got["composed"][0] < 6
    assert int(got["composed"][2].get("sync_compact_installs", 0)) >= 1
    assert int(got["composed"][2].get("sync_compact_refused", 0)) == 0
    for k in got["every"][1]:
        assert torch.equal(got["every"][1][k], got["composed"][1][k]), k


def test_a_router_chain_that_holds_the_learners_own_accepted_capture_ends_where_single_installs_end(tier: Tier, monkeypatch):
    """The REAL learner captures and sends a router snapshot (its own offer worker), the home accepts it
    in the next version and publishes three more versions from other nodes while the learner goes on
    training. A learner that installs every version and one that installs the four with one composed
    delta end with the same parameters, the same held state and digest, no capture left over."""
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.coupled_sparse_rda import TensorFragmentView
    from mesh.runtime.trunk_syncer import dist
    from mesh.runtime.trunk_syncer import router_avg as R
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.learner import FragmentLayout, LearnerConfig, TrunkLearner
    from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
    from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of
    from tests.runtime.test_trunk_syncer_s1a import CoarseTransport

    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    gate_name = "layers.0.router.gate.weight"
    url = tier.start("a", extra=["--compose"])
    follower = tier.follower([url], tier.publish_list(["a"]))
    pusher = tier.pusher(follower)

    def run(max_chain: int):
        g = torch.Generator().manual_seed(31)
        param = torch.nn.Parameter((torch.randn(96, 64, generator=g) * 0.05).bfloat16().float())
        layout = FragmentLayout.from_views(0, [TensorFragmentView(gate_name)], {gate_name: param})
        views = class_views(layout)
        st = FragmentSyncState.genesis(0, param.detach().reshape(-1).to(torch.bfloat16).clone(), classes=(R.FAMILY,), views=views)
        coarse = CoarseTransport(term=1)
        home = TrunkSyncer(
            states={0: st}, transport=coarse, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
            roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(3)},
            throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(3)},
            views={0: views}, run_epoch=0,
            loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24., router_delta=True,
                                      publication_zstd_level=3), clock=lambda: 0.)
        home.start(now=0.)
        rows: list = []
        serve = {"upto": 0}                       # the relay shows the learner only the first `upto` versions

        class Relay:
            def __init__(self):
                self.sent = []

            def send(self, env, packets):
                self.sent.append((env, dict(packets)))

            def poll_records(self, fragment_id, since_version, *, max_records=0, include_blobs=True):
                page = [(r, b) for r, b in rows[: serve["upto"]] if int(r.version) > int(since_version)]
                page = page[:max_records] if max_records else page
                return page if include_blobs else [(r, None) for r, _b in page]

            def poll_next_record(self, fragment_id, since_version):
                return self.poll_records(fragment_id, since_version, max_records=1)

            def head(self, fragment_id):
                shown = rows[: serve["upto"]]
                return (int(shown[-1][0].version), str(shown[-1][0].digest)) if shown else (0, str(genesis_digest))

            def close(self):
                pass

        genesis_digest = st.digest
        relay = Relay()
        t = dist.MirrorBlobTransport(relay, tier.fetcher(follower, 950 + max_chain))
        opt = torch.optim.AdamW([param], lr=3e-3)
        clock = {"now": 1000.0}
        lrn = TrunkLearner(fragments=[list(layout.views)], params={gate_name: param}, node_id=0, incarnation=1,
                           is_owner=False, device="cpu", optimizer=opt, transport=t, term=1,
                           cfg=LearnerConfig(H=24, require_adapter=True, auto_hydrate=False, poll_interval_s=0.0,
                                             keep_blobs=64, sync_compact_max_chain=max_chain, sync_compact_period_s=0.0),
                           clock=lambda: clock["now"], wall_clock=lambda: clock["now"])
        gg = torch.Generator().manual_seed(32)

        def local_steps(first, last):
            for step in range(first, last + 1):
                param.grad = torch.randn(96, 64, generator=gg) * (torch.rand(96, 64, generator=gg) < 0.05)
                opt.step()
                lrn.on_step_completed(step, 1)

        local_steps(1, 24)                                           # the boundary: the learner captures its router state
        for _ in range(20):
            lrn.process_once()
            if relay.sent:
                break
        assert len(relay.sent) == 1, "the real learner did not send its router snapshot"
        env, packets = relay.sent[0]
        now = 1.0
        assert home.intake(env, packets, now=now) == "admitted"
        n = int(st.pub.numel())

        def others(rnd):
            for node in (1, 2):
                vals = st.pub.float().clone().reshape(-1)
                idx = torch.randperm(n, generator=g)[: n // 20]
                vals[idx] += torch.randn(idx.numel(), generator=g) * 0.01
                kw = dict(run_epoch=0, term=1, fragment_id=0, version=st.version, node_id=node, incarnation=1,
                          offer_id=f"{node}-{rnd}-{st.version}")
                blob = R.encode(vals, **kw, keys=list(layout.key_order))
                e = Envelope(**kw, c_tokens=24, c_steps=24, base_digest=st.digest,
                             lanes=(LanePacket(R.FAMILY, float(vals.norm()), 0., cid_of(blob), "", len(blob), 0),),
                             fragment_generation=rnd + 1)
                assert home.intake(e, {(R.FAMILY, "fresh"): blob}, now=now) == "admitted"

        for rnd in range(4):
            others(rnd)
            now += 24.0
            home._clock = lambda: now
            rec = home.tick(now=now)[0]
            blob = coarse.blobs[rec.blob_cid]
            pusher.push(str(rec.blob_cid), blob)
            rows.append((rec, blob))
            now += 1.0
        accepted_first = [str(c.disposition) for c in rows[0][0].contributors if int(c.node_id) == 0]
        assert accepted_first == ["accepted"], accepted_first
        local_steps(25, 30)                                          # work after the capture, before anything is installed
        serve["upto"] = 4
        staged = 0
        for _ in range(40):
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                staged += len(ready)
                lrn.swap_installs(ready)
        slot = lrn._slots[0]
        assert int(slot.version) == 4 and str(slot.digest) == str(st.digest)
        assert torch.equal(slot.pub.reshape(-1).view(torch.int16), st.pub.reshape(-1).view(torch.int16))
        return staged, param.detach().clone(), dict(slot.router_captures), slot.pending, _metrics(lrn)

    every = run(0)
    composed = run(64)
    assert every[0] == 4 and composed[0] < 4
    assert int(composed[4].get("sync_compact_installs", 0)) >= 1
    assert torch.equal(every[1], composed[1]), "the composed install left other router parameters than four single installs"
    assert sorted(every[2]) == sorted(composed[2]) and (every[3] is None) == (composed[3] is None)


def test_a_mirror_that_was_not_started_to_compose_answers_as_before(tier: Tier):
    """The route exists only on a mirror started with --compose (a run that seals sync_compact starts its
    mirrors so). Any other mirror answers a request to compose with the 404 it gave before the route
    existed, and a learner under the key then reads the chain blob by blob."""
    import http.client
    from urllib.parse import urlsplit

    from mesh.runtime.trunk_syncer import dist
    home, records, pub0 = _run_home()
    clk = home._clock
    head = int(home.state(0).version)
    plain = tier.start("plain")                             # no --compose
    follower = tier.follower([plain], tier.publish_list(["plain"]))
    _push_all(tier, follower, records)
    names = [dist.name_of_cid(str(r.blob_cid)) for r, b in records if b][:3]
    conn = http.client.HTTPConnection(urlsplit(plain).netloc, timeout=5)
    try:
        conn.request("GET", "/c/" + ",".join(names))
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404
    finally:
        conn.close()
    assert tier.health("plain").get("compose_gets", 0) == 0 and tier.health("plain").get("compose_built", 0) == 0
    t = dist.MirrorBlobTransport(_Relay(home.transport), tier.fetcher(follower, 990))
    lrn, _params = _late_learner(home, pub0, t, node_id=990, max_chain=64)
    _drive(lrn, clk, 4 * head + 40)
    m = _metrics(lrn)
    assert int(lrn._slots[0].version) == head and str(lrn._slots[0].digest) == str(home.state(0).digest)
    assert int(m.get("sync_compact_installs", 0)) == 0 and int(m.get("sync_compact_unavailable", 0)) >= 1


def test_aligned_pieces_cover_a_chain_exactly_and_are_the_same_for_every_reader():
    """``compact.aligned_pieces``: versions lo+1 .. hi cut at power-of-two aligned boundaries. Every piece is
    [a * 2^j + 1, (a + 1) * 2^j]; two readers with different bases share every piece that lies in both."""
    for lo in range(0, 40):
        for hi in range(lo + 1, lo + 70):
            pieces = C.aligned_pieces(lo, hi)
            assert pieces[0][0] == lo and pieces[-1][1] == hi
            for (a, b), (c, _d) in zip(pieces, pieces[1:]):
                assert b == c
            for a, b in pieces:
                size = b - a
                assert size & (size - 1) == 0 and a % size == 0
            assert len(pieces) <= 2 * max(1, (hi - lo).bit_length())
    assert C.aligned_pieces(16, 37) == [(16, 32), (32, 36), (36, 37)]          # 16 + 4 + 1 when the base is aligned
    assert C.aligned_pieces(11, 32) == [(11, 12), (12, 16), (16, 32)]
    shared = set(C.aligned_pieces(3, 40)) & set(C.aligned_pieces(9, 40))
    assert (16, 32) in shared and (32, 40) in shared


def test_with_the_dyadic_option_readers_with_different_bases_ask_the_mirror_for_the_same_pieces(tier: Tier):
    """Sealed ``sync_compact.dyadic``: a learner asks for aligned pieces and composes them itself. Two
    learners at different versions then ask for the same compositions where their chains overlap (the
    mirror builds each once), both end on the home's state and signed digest."""
    from mesh.runtime.trunk_syncer import dist
    home, records, pub0 = _run_home()
    clk = home._clock
    head = int(home.state(0).version)
    assert head >= 9
    a = tier.start("a", extra=["--compose"])
    follower = tier.follower([a], tier.publish_list(["a"]))
    _push_all(tier, follower, records)

    def late(node, start_version, dyadic):
        t = dist.MirrorBlobTransport(_Relay(home.transport), tier.fetcher(follower, node))
        lrn, params = _late_learner(home, pub0, t, node_id=node, max_chain=0)
        # bring it to its starting version the plain way, then switch the key on
        while int(lrn._slots[0].version) < start_version:
            _drive(lrn, clk, 1)
        lrn.cfg = type(lrn.cfg)(**{**lrn.cfg.__dict__, "sync_compact_max_chain": 64, "sync_compact_dyadic": dyadic})
        return lrn, params

    built0 = tier.health("a").get("compose_built", 0)
    one, _p1 = late(1101, 1, True)
    two, _p2 = late(1102, 3, True)
    for lrn in (one, two):
        _drive(lrn, clk, 4 * head + 40)
        assert int(lrn._slots[0].version) == head and str(lrn._slots[0].digest) == str(home.state(0).digest)
        assert torch.equal(lrn._slots[0].pub.view(torch.int16), home.state(0).pub.reshape(-1).view(torch.int16))
        assert int(_metrics(lrn).get("sync_compact_installs", 0)) >= 1 and int(_metrics(lrn).get("sync_compact_refused", 0)) == 0
    h = tier.health("a")
    asked, built = h.get("compose_gets", 0), h.get("compose_built", 0) - built0
    want = {p for p in C.aligned_pieces(1, head) + C.aligned_pieces(3, head) if p[1] - p[0] >= 2}
    assert built <= len(want) and asked > built, (asked, built, sorted(want))
    # the same two learners WITHOUT the option ask for two different chains: nothing shared
    three, _p3 = late(1103, 1, False)
    four, _p4 = late(1104, 3, False)
    built1 = tier.health("a").get("compose_built", 0)
    for lrn in (three, four):
        _drive(lrn, clk, 4 * head + 40)
        assert int(lrn._slots[0].version) == head
    assert tier.health("a").get("compose_built", 0) - built1 == 2
