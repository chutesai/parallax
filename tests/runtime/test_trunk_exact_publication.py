"""Sealed ``exact_publication``: a version is published as the exact change of
the bf16 state when that is smaller than the 4-bit blob (TRUNK_DOWNLINK.md).

1. The encoding is exact for every bf16 bit pattern and is a pure function of
   the two states; malformed blobs are refused.
2. ``publish`` gives the same ``Pub'``, digest and statistics with and without
   it; only the blob differs, it is never larger, and ``install`` of either
   blob gives the same bytes. Default: the blob is byte for byte the old one.
3. A home loop with the key commits records whose blobs install to the home's
   own state; a replay rebuilds the same blobs from the records, whatever the
   replaying process's own setting; the independent checker verifies the blob
   with its own decoder and catches a wrong one.
4. Parity of the sealed key.
"""
from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.install import blob_numel, install
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig


def _bf16_from_bits(bits) -> torch.Tensor:
    return torch.from_numpy(np.asarray(bits, dtype=np.uint16).astype(np.int16)).view(torch.bfloat16)


def _bits(t: torch.Tensor) -> np.ndarray:
    return t.reshape(-1).view(torch.int16).numpy().astype(np.uint16)


def test_encoding_is_exact_for_every_kind_of_bf16_value_and_deterministic():
    rng = np.random.default_rng(11)
    n = 70000
    old_bits = rng.integers(0, 65536, n, dtype=np.uint16)
    new_bits = old_bits.copy()
    # a few percent change by one or two steps; some by anything at all (sign flips, infinities, NaN payloads)
    small = rng.choice(n, 3000, replace=False)
    new_bits[small] = (new_bits[small].astype(np.int32) + rng.choice([-2, -1, 1, 2], small.size)).astype(np.uint16)
    wild = rng.choice(n, 400, replace=False)
    new_bits[wild] = rng.integers(0, 65536, wild.size, dtype=np.uint16)
    # special values on both sides, and two changes more than 255 positions apart
    old_bits[:6] = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x0001]
    new_bits[:6] = [0x8000, 0x0000, 0xFF80, 0x7FC1, 0x7F80, 0xFFFF]
    old_bits[60000:61000] = new_bits[60000:61000]
    old, new = _bf16_from_bits(old_bits), _bf16_from_bits(new_bits)

    blob = XD.encode(old, new)
    assert XD.is_exact_delta(blob) and blob == XD.encode(old, new)             # a pure function of the two states
    got = XD.apply(old, blob)
    assert got.dtype == torch.bfloat16 and np.array_equal(_bits(got), new_bits)
    assert np.array_equal(_bits(install(old, blob)), new_bits)                 # the install contract dispatches on it
    assert blob_numel(blob) == n
    changed = int(np.count_nonzero(old_bits != new_bits))
    assert XD.changed_count(blob) == changed
    assert len(blob) <= 40 + 2 * changed + 4 * changed + 2 * changed           # at most gap, value and both escapes
    assert len(blob) < 2 * n // 4 * 3                                           # far below the state itself here
    # nothing changed: a header and nothing else
    same = XD.encode(old, old)
    assert len(same) == 40 and np.array_equal(_bits(XD.apply(old, same)), old_bits)
    # shape and device of the result follow Pub
    assert XD.apply(old.reshape(700, 100), blob).shape == (700, 100)
    # the size bound is decided before the encoding is built
    assert XD.encode(old, new, max_bytes=len(blob)) is None and XD.encode(old, new, max_bytes=len(blob) + 1) == blob


def test_malformed_blobs_are_refused():
    old = _bf16_from_bits(np.arange(1000, dtype=np.uint16))
    new = old.clone()
    new.view(torch.int16)[[3, 500, 999]] += 1
    blob = XD.encode(old, new)
    for bad in (
        blob[:-1], blob + b"\x00", b"XXXX" + blob[4:], blob[:4] + b"\x02" + blob[5:],
        blob[:16] + (4).to_bytes(8, "little") + blob[24:],            # claims a change that is not carried
    ):
        with pytest.raises(XD.ExactDeltaError):
            XD.apply(old, bad)
    with pytest.raises(XD.ExactDeltaError):
        XD.apply(old[:999], blob)                                     # another fragment's size
    zero_gap = bytearray(blob)
    zero_gap[40 + 1] = 0                                              # a position repeated
    with pytest.raises(XD.ExactDeltaError):
        XD.apply(old, bytes(zero_gap))
    with pytest.raises(TypeError):
        XD.apply(old.float(), blob)


def _publish_pair(exact: str):
    from tests.runtime.test_trunk_durable_takeover import _views_for
    from mesh.runtime.trunk_syncer import merge as M, outer, publish as P
    from mesh.runtime.trunk_syncer.merge import SyncerConfig

    views = _views_for(0)
    g = torch.Generator().manual_seed(5)
    pub = (torch.randn(192, generator=g) * 0.05).to(torch.bfloat16)
    # an update that moves about a tenth of the parameters by a bf16 step or more and rounds away elsewhere
    d = torch.randn(192, generator=g) * 2e-5
    d[::9] = torch.randn(22, generator=g)[: d[::9].numel()] * 5e-3
    steps = {}
    for cls, view in views.items():
        vec = torch.zeros(192)
        for off, n in zip(view.offsets, view.numels):
            vec[off:off + n] = d[off:off + n]
        steps[cls] = type("S", (), {"D_exact": vec, "M": torch.zeros(192), "D": vec, "merge": None})()
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2)
    kwargs = {"exact_delta": exact} if exact else {}
    return pub, P.publish(pub, steps, cfg, views=views, version=1, **kwargs)


def test_publish_gives_the_same_state_and_only_a_smaller_blob():
    pub, base = _publish_pair("")
    _pub, auto = _publish_pair("auto")
    _pub2, off = _publish_pair("off")
    assert base.is_update and auto.is_update
    assert off.blob == base.blob and "xdelta" not in base.stats             # default: byte for byte the old blob
    assert torch.equal(base.pub_new.view(torch.int16), auto.pub_new.view(torch.int16)) and base.digest == auto.digest
    assert XD.is_exact_delta(auto.blob) and not XD.is_exact_delta(base.blob)
    assert len(auto.blob) < len(base.blob) and auto.stats["hq4_bytes"] == float(len(base.blob))
    assert auto.stats["xdelta"] == 1.0 and auto.stats["bytes"] == float(len(auto.blob))
    for key in ("rms", "max_abs", "update_norm", "requant_norm", "zero_update"):
        assert auto.stats[key] == base.stats[key]
    for blob in (base.blob, auto.blob):                                      # either blob installs to the same bytes
        assert torch.equal(install(pub, blob).view(torch.int16), base.pub_new.view(torch.int16))
    changed = int((base.pub_new.view(torch.int16) != pub.view(torch.int16)).sum())
    assert auto.stats["xdelta_changed"] == float(changed) and 0 < changed < 192
    # a replay that must rebuild a record's blob gets the same bytes
    _pub3, forced = _publish_pair("force")
    assert forced.blob == auto.blob


def test_a_dense_change_keeps_the_standard_blob():
    from tests.runtime.test_trunk_durable_takeover import _views_for
    from mesh.runtime.trunk_syncer import publish as P
    from mesh.runtime.trunk_syncer.merge import SyncerConfig

    views = _views_for(0)
    g = torch.Generator().manual_seed(6)
    pub = (torch.randn(192, generator=g) * 0.05).to(torch.bfloat16)
    d = torch.randn(192, generator=g) * 2e-2                                 # every parameter moves by many steps
    steps = {cls: type("S", (), {"D_exact": d * 0.5, "M": torch.zeros(192), "D": d * 0.5, "merge": None})() for cls in views}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2)
    base = P.publish(pub, steps, cfg, views=views, version=1)
    auto = P.publish(pub, steps, cfg, views=views, version=1, exact_delta="auto")
    assert base.is_update and auto.blob == base.blob and "xdelta" not in auto.stats   # never larger than before
    # the share that decided it is recorded all the same
    changed = int((base.pub_new.view(torch.int16) != pub.view(torch.int16)).sum())
    assert auto.stats["xdelta_changed"] == float(changed) and changed > 192 // 4
    assert "xdelta_changed" not in base.stats


def test_home_loop_records_replay_and_checker(tmp_path: Path, monkeypatch):
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer, prepare_adopt_fragment_from_transport
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, cid_of
    from scripts.trunk_independent_oracle import _independent_exact_delta_apply
    from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for

    run = "run-exact-publication"
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    g = torch.Generator().manual_seed(3)
    pub0 = (torch.randn(192, generator=g) * 0.5).to(torch.bfloat16)        # weights large against the updates
    roster = {1: Member(incarnation=1, weight=1.0, owner=True), 2: Member(incarnation=1, weight=1.0, owner=True)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)

    def loop(exact: bool):
        return SyncerLoopConfig(
            H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
            density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
            exact_publication=exact,
        )

    now = [100.0]
    st = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    tr = _HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100)
    home = TrunkSyncer(transport=tr, states={fid: st}, roster=dict(roster), throughput=dict(tp),
                       bounds=Bounds("xd", min_quorum_owners=1), run_epoch=0, loop_cfg=loop(True), cfg=cfg,
                       views={fid: views}, clock=lambda: now[0])
    home.start(now=now[0])
    states = {0: pub0.clone().reshape(-1)}
    for v in range(4):
        dig = home.state(fid).digest
        for nid in (1, 2):
            env, pkts = _make_offer(fragment_id=fid, version=v, node_id=nid, incarnation=1, base_digest=dig,
                                    views=views, term=home.term, seed=500 + 10 * v + nid)
            assert homes["r0"].submit_envelope(run, env, pkts)["accepted"] is True
        home.tick(now=now[0])
        now[0] += 60.0
        recs = home.tick(now=now[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE
        states[v + 1] = home.state(fid).pub.clone().reshape(-1)

    rows, _head = homes["r0"].records_since(run, fid, 0, include_blobs=True)
    assert len(rows) == 4
    exact_versions = 0
    for row in rows:
        rec, blob, v = row["record"], row["blob"], int(row["version"])
        assert cid_of(blob) == rec["blob_cid"]
        installed = install(states[v - 1], blob)
        assert torch.equal(installed.view(torch.int16), states[v].view(torch.int16)), "a published blob does not install to the home's state"
        if XD.is_exact_delta(blob):
            exact_versions += 1
            assert rec["stats"]["pub.xdelta"] == 1.0 and rec["stats"]["pub.bytes"] == float(len(blob))
            assert len(blob) < rec["stats"]["pub.hq4_bytes"]
            # the independent checker's own decoder agrees, and notices a blob that changes one more parameter
            old_raw = states[v - 1].view(torch.int16).numpy().astype("<i2").tobytes()
            new_raw = states[v].view(torch.int16).numpy().astype("<i2").tobytes()
            assert _independent_exact_delta_apply(old_raw, blob) == new_raw
            other = states[v].clone()
            other.view(torch.int16)[7] += 1
            assert _independent_exact_delta_apply(old_raw, XD.encode(states[v - 1], other)) != new_raw
        else:
            assert "pub.xdelta" not in rec["stats"]
    assert exact_versions >= 1, "no version of this run was published as an exact delta"

    # A home WITHOUT the key replays the fragment from the records (an adoption): it must rebuild the
    # same blobs, so the blob form comes from each record, not from the replaying process.
    for peer in ("r1", "r2"):
        for row in rows:
            from mesh.runtime.trunk_syncer.wire import VersionRecord
            homes[peer].install_mirror_record(run, VersionRecord.from_dict(row["record"]), None)
    views1 = _views_for(1)
    st1 = FragmentSyncState.genesis(1, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views1)
    other_home = TrunkSyncer(
        transport=_HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100), states={1: st1}, roster=dict(roster),
        throughput=dict(tp), bounds=Bounds("xd", min_quorum_owners=1), run_epoch=0, loop_cfg=loop(False), cfg=cfg,
        views={1: views1}, clock=lambda: now[0],
    )
    genesis = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    adopted, _seq = prepare_adopt_fragment_from_transport(other_home, fid, views=views, genesis_state=genesis)
    assert adopted.version == 4 and torch.equal(adopted.pub.reshape(-1).view(torch.int16), states[4].view(torch.int16))


def test_key_is_absent_by_default():
    cfg = SyncerLoopConfig()
    assert cfg.exact_publication is False and "exact_publication" not in cfg.to_dict()
    assert SyncerLoopConfig.from_env({}).exact_publication is False
    assert SyncerLoopConfig.from_env({"MESH_TRUNK_EXACT_PUBLICATION": "1"}).exact_publication is True
    base = {"legacy_trunk_home": {"max_cohort_per_round": 64}}
    assert "MESH_TRUNK_EXACT_PUBLICATION" not in TA.sealed_scale_env(base)
    sealed = {"legacy_trunk_home": {"exact_publication": True}}
    assert TA.sealed_scale_env(sealed)["MESH_TRUNK_EXACT_PUBLICATION"] == "1"
    assert "exact_publication" in TA._OPTIONAL_CONFIG_KEYS
    assert "MESH_TRUNK_EXACT_PUBLICATION" not in successor.pins("home", profile="eight-bee-successor-v4")


def _real_learner_run(exact: bool, zstd_level: int = 0, late_keep_blobs: tuple = (), absolute_wrapper=None,
                      late_head_term: int = 0, late_history_across_terms: bool = False):
    """Four real TrunkLearner objects and one home in simulated time (the harness of
    test_trunk_live_rounds_hetero.py), with or without the key. Returns (records with blobs,
    each learner's parameter bits, each learner's installed version)."""
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, TensorFragmentView
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner
    from mesh.runtime.trunk_syncer.merge import CLS_RDA, SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer, pub_digest
    from tests.runtime.test_trunk_live_rounds_hetero import _HubTransport, _make_view, _SimClock

    clk, hub = _SimClock(10_000.0), _HubTransport()
    numel, H, tokens = 4096, 8, 1024
    views = _make_view(numel)
    g = torch.Generator().manual_seed(21)
    pub0 = (torch.randn(numel, generator=g).sign() * (0.5 + torch.rand(numel, generator=g))).to(torch.bfloat16)
    st0 = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA,), digest=pub_digest(pub0, views), views=views)
    ids = [1, 2, 3, 4]
    roster = {n: Member(incarnation=1, weight=1.0, owner=(n == 1)) for n in ids}
    tp = {n: ThroughputClass(max_tokens_per_step=tokens * 4, nominal_tokens_per_step=tokens, active_for_mass=True) for n in ids}
    loop_cfg = SyncerLoopConfig(
        fragments=1, H=H, tau=2, slack_steps=H, min_cohort=3, quorum_owners=1, small_fleet_cohort=True,
        dynamic_roster=True, live_roster_rounds=True, p1_partial=True, anchored_due=True, slow_cap=2.0,
        close_budget="period+2.0", step_s_init=1.0, deadline_participation=True, weight_quality_exp=0.0,
        exact_publication=exact, publication_zstd_level=int(zstd_level),
    )
    cfg = SyncerConfig(H=H, block_size=32, memory_mode="candidate", debt_lane=False, debt_density_ratio=0.0,
                       min_cohort=3, weight_quality_exp=0.0, density_schedule="0:1.0", sensitive_density=1.0)
    syncer = TrunkSyncer(transport=hub, states={0: st0}, roster=roster, throughput=tp,
                         bounds=Bounds(bounds_id="xd-real-learner", min_quorum_owners=1), run_epoch=0,
                         loop_cfg=loop_cfg, cfg=cfg, views={0: views}, clock=clk, wall_clock=clk)
    syncer.start(clk())
    learners, params = {}, {}
    for n in ids:
        params[n] = {"w0": pub0.clone()}
        lcfg = LearnerConfig(
            H=H, tau=2, density_schedule=((0, 1.0),), sensitive_density=1.0, debt_density_ratio=0.0,
            anchor_windows=True, fold_on_install=True, schedule_by_version=True, p1_partial=True, p1_margin_s=0.5,
            p1_phase_jitter=False, poll_interval_s=0.0, poll_workers=1, rewarm_steps=0, run_epoch=0, block_size=32,
            csrda=CoupledSparseRDAConfig(),
        )
        learners[n] = TrunkLearner(
            fragments=[[TensorFragmentView("w0")]], params=params[n], node_id=n, incarnation=1, is_owner=False,
            cfg=lcfg, transport=hub, device=torch.device("cpu"), term=1, on_reset=lambda _fid, _views: None,
            clock=clk, wall_clock=clk,
        )
    # a local step moves one parameter in twenty by several bf16 steps and the rest by far less than one
    bump = torch.full((numel,), 2e-5)
    bump[::20] = 0.05
    next_step = {n: clk() + 1.0 for n in ids}
    steps = {n: 0 for n in ids}
    for _ in range(160):
        now = clk.advance(0.5)
        for n in ids:
            lrn = learners[n]
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                lrn.swap_installs(ready)
            if now >= next_step[n] - 1e-9:
                next_step[n] += 1.0
                steps[n] += 1
                with torch.no_grad():
                    params[n]["w0"].copy_((params[n]["w0"].float() + bump).to(torch.bfloat16))
                lrn.on_step_completed(steps[n], tokens, step_s=1.0)
            lrn.process_once()
        syncer.tick(now)
    records = list(hub.records.get(0, []))
    bits = {n: params[n]["w0"].clone().view(torch.int16) for n in ids}
    # Learners that start at genesis when the run is over (the home no longer ticks), each with its
    # own chain limit (keep_blobs: the sealed retention; further behind than that it takes an absolute).
    late = {}
    head_version = int(syncer.state(0).version)
    absolutes = []

    def fetch_absolute(_p, _v):
        raw = syncer.state(0).pub.detach().reshape(-1).view(torch.int16).numpy().tobytes()
        absolutes.append(len(raw))
        # absolute_wrapper: what the relay does to the absolute on the way out (sealed: zstd)
        return head_version, (raw if absolute_wrapper is None else absolute_wrapper(raw))

    polled = {"calls": 0, "blob_bytes": 0}
    plain_poll, plain_head = hub.poll_records, hub.head

    def counted_poll(fragment_id, since_version, **kw):
        out = plain_poll(fragment_id, since_version, **kw)
        polled["calls"] += 1
        # the relay transport's steady read fetches ONE record and its blob (poll_next_record): count that one
        polled["blob_bytes"] += sum(len(b) for r, b in out if b and int(r.version) == int(since_version) + 1)
        return out

    class _Head(tuple):                    # what the relay transport's head is: (version, digest) with a term
        term = int(late_head_term)
        stale = False

    hub.poll_records = counted_poll
    if late_head_term:
        hub.head = lambda fragment_id: _Head(plain_head(fragment_id))   # the fragment's home has moved since
    for k in late_keep_blobs:
        hub.fetch_absolute = fetch_absolute
        hub.capture_policy_record = lambda _p, v: next(r for r, _b in hub.records[int(_p)] if int(r.version) == int(v))
        del absolutes[:]
        p_late = {"w0": pub0.clone()}
        lcfg = LearnerConfig(
            H=H, tau=2, density_schedule=((0, 1.0),), sensitive_density=1.0, debt_density_ratio=0.0,
            anchor_windows=True, fold_on_install=True, schedule_by_version=True, p1_partial=True, p1_margin_s=0.5,
            p1_phase_jitter=False, poll_interval_s=0.0, poll_workers=1, rewarm_steps=0, run_epoch=0, block_size=32,
            csrda=CoupledSparseRDAConfig(), keep_blobs=int(k), history_across_terms=bool(late_history_across_terms),
        )
        lrn = TrunkLearner(
            fragments=[[TensorFragmentView("w0")]], params=p_late, node_id=90 + int(k), incarnation=1, is_owner=False,
            cfg=lcfg, transport=hub, device=torch.device("cpu"), term=1, on_reset=lambda _fid, _views: None,
            clock=clk, wall_clock=clk,
        )
        staged = 0
        polled.update(calls=0, blob_bytes=0)
        if late_head_term:
            # a learner reads every fragment's head when it starts (TrunkLearner._verify_protocol under a sealed
            # successor profile, and every head check after): that is where it adopts the head's term
            for slot in lrn._slots:
                lrn._check_head(slot)
        for _ in range(4 * head_version + 40):
            clk.advance(0.5)
            lrn.process_once()
            ready = lrn.poll_installs()
            if ready:
                staged += len(ready)
                lrn.swap_installs(ready)
        m = lrn.metrics() if callable(getattr(lrn, "metrics", None)) else dict(getattr(lrn, "_m", {}))
        late[int(k)] = {
            "version": int(lrn._slots[0].version), "digest": str(lrn._slots[0].digest), "installs_staged": staged,
            "absolutes_fetched": len(absolutes), "hydrates_completed": int(m.get("hydrates_completed", 0)),
            "hydrate_failures": int(m.get("hydrate_failures", 0)),
            "records_ignored_term": int(m.get("records_ignored_term", 0)),
            "records_installed_across_terms": int(m.get("records_installed_across_terms", 0)),
            "poll_calls": int(polled["calls"]), "blob_bytes_polled": int(polled["blob_bytes"]), "term": int(lrn._slots[0].term),
            "bits": p_late["w0"].clone().view(torch.int16), "digest_mismatches": int(m.get("digest_mismatches", 0)),
        }
    hub.poll_records, hub.head = plain_poll, plain_head
    syncer.late = late
    syncer.chain_blob_bytes = sum(len(b) for _r, b in records if b)
    syncer.head_version = head_version
    syncer.installed = {n: (int(learners[n]._slots[0].version), str(learners[n]._slots[0].digest)) for n in ids}
    return records, bits, syncer


def test_the_real_learner_installs_exact_publications_to_the_same_bits():
    plain_recs, plain_bits, plain_home = _real_learner_run(False)
    exact_recs, exact_bits, exact_home = _real_learner_run(True)
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE as _UPD

    updates_plain = [(r, b) for r, b in plain_recs if r.kind == _UPD]
    updates_exact = [(r, b) for r, b in exact_recs if r.kind == _UPD]
    assert len(updates_plain) == len(updates_exact) >= 4
    # the same chain of states and the same cohorts: the key changes the blob and nothing else
    for (ra, ba), (rb, bb) in zip(updates_plain, updates_exact):
        assert ra.version == rb.version and ra.digest == rb.digest
        assert [(c.node_id, c.disposition) for c in ra.contributors] == [(c.node_id, c.disposition) for c in rb.contributors]
        assert not XD.is_exact_delta(ba)
    exact_blobs = [(r, b) for r, b in updates_exact if XD.is_exact_delta(b)]
    assert len(exact_blobs) >= 2, "no version of the run was published as an exact delta"
    for r, b in exact_blobs:
        assert len(b) < r.stats["pub.hq4_bytes"] and r.stats["pub.xdelta"] == 1.0
    # every real learner ends with the same parameter bits in both runs, and they installed versions
    for n in plain_bits:
        assert torch.equal(plain_bits[n], exact_bits[n]), f"learner {n} holds different parameters under exact publication"
    assert plain_home.state(0).digest == exact_home.state(0).digest
    assert torch.equal(plain_home.state(0).pub.view(torch.int16), exact_home.state(0).pub.view(torch.int16))
    # each learner verified the digest of what it installed against the record of that version
    digest_of = {int(r.version): str(r.digest) for r, _b in exact_recs}
    first_exact = min(int(r.version) for r, _b in exact_blobs)
    for n, (version, digest) in exact_home.installed.items():
        assert version >= first_exact and digest == digest_of[version], (n, version)
    assert exact_home.installed == plain_home.installed


def _oracle_apply(old_bits: np.ndarray, blob: bytes) -> np.ndarray:
    """The independent checker's OWN decoder (it imports nothing from the trunk code)."""
    import importlib.util
    import sys as _sys
    name = "trunk_independent_oracle_for_xd_test"
    if name not in _sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().parents[2] / "scripts" / "trunk_independent_oracle.py")
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    raw = _sys.modules[name]._independent_exact_delta_apply(old_bits.astype("<u2").tobytes(), blob)
    return np.frombuffer(raw, dtype="<u2")


@pytest.mark.parametrize("share,step,want_version,want_bits", [
    (0.01, 1, 1, 0),      # few changes: positions as gaps
    (0.25, 1, 2, 4),      # a quarter of the parameters by one step: bitmap and 4-bit differences
    (0.25, 40, 2, 8),     # a quarter by tens of steps: bitmap and 8-bit differences
])
def test_the_smallest_of_the_three_forms_is_built_and_every_form_is_exact(share, step, want_version, want_bits):
    rng = np.random.default_rng(5)
    n = 100_003                                            # not a multiple of 8: the last bitmap byte is partial
    old_bits = rng.integers(0, 65536, n, dtype=np.uint16)
    new_bits = old_bits.copy()
    idx = rng.choice(n, int(n * share), replace=False)
    delta = rng.choice(np.array([-step, step], dtype=np.int32), idx.size)
    delta[:50] = rng.choice(np.array([-3000, 9, -9, 200, -200, 30000], dtype=np.int32), 50)     # escapes of every kind
    new_bits[idx] = (new_bits[idx].astype(np.int32) + delta).astype(np.uint16)
    new_bits[n - 1] = old_bits[n - 1] ^ 1                  # the last parameter changes
    old, new = _bf16_from_bits(old_bits), _bf16_from_bits(new_bits)

    blob = XD.encode(old, new)
    assert blob == XD.encode(old, new)
    assert (blob[4], blob[5]) == (want_version, want_bits)
    changed = int(np.count_nonzero(old_bits != new_bits))
    assert XD.changed_count(blob) == changed
    assert np.array_equal(_bits(XD.apply(old, blob)), new_bits)
    assert np.array_equal(_bits(install(old, blob)), new_bits) and blob_numel(blob) == n
    assert np.array_equal(_oracle_apply(old_bits, blob), new_bits)          # the checker's own decoder agrees
    standard = (n + 1) // 2 + 4 * ((n + 4095) // 4096)
    if want_version == 2:
        # one bit per parameter plus the differences: below the standard 4 bits per parameter
        assert len(blob) < standard and len(blob) < 40 + 2 * changed
    assert XD.encode(old, new, max_bytes=len(blob)) is None and XD.encode(old, new, max_bytes=len(blob) + 1) == blob


def test_malformed_bitmap_blobs_are_refused():
    n = 1001
    old = _bf16_from_bits(np.arange(n, dtype=np.uint16))
    new_bits = np.arange(n, dtype=np.uint16)
    new_bits[::3] += 1                                     # 334 changes by one step: the 4-bit bitmap form
    new_bits[7 * 3] += 500                                 # one escaped difference
    new = _bf16_from_bits(new_bits)
    blob = XD.encode(old, new)
    assert (blob[4], blob[5]) == (2, 4) and np.array_equal(_bits(XD.apply(old, blob)), new_bits)
    head, n_map = 40, (n + 7) // 8
    spare_bit = bytearray(blob)
    spare_bit[head + n_map - 1] |= 0x80                    # a bit past the last parameter
    extra_mark = bytearray(blob)
    extra_mark[head] |= 0x02                               # one more marked parameter than the header names
    zero_value = bytearray(blob)
    zero_value[head + n_map] &= 0xF0                       # a carried difference of zero
    for bad in (
        blob[:-1], blob + b"\x00", blob[:5] + b"\x05" + blob[6:],            # truncated, padded, unknown value width
        blob[:24] + (1).to_bytes(8, "little") + blob[32:],                    # the unused header field is not zero
        bytes(spare_bit), bytes(extra_mark), bytes(zero_value),
    ):
        with pytest.raises(XD.ExactDeltaError):
            XD.apply(old, bad)
