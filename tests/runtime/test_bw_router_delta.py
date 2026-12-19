"""Sealed ``legacy_trunk_home.router_delta``: the router fragment's version is published as the exact
change of its bf16 state (and through zstd when ``publication_zstd_level`` is sealed too) instead of
the whole snapshot, when that is smaller (BANDWIDTH_LEVERS.md lever D).

1. A home with the key commits router versions whose blobs are smaller than the snapshot and install
   (the contract every learner runs) to the home's own state bit for bit; the digest is the one the
   snapshot gives.
2. A replay rebuilds the same blob from the record, whatever the replaying process's own setting.
3. Without the key the published blob is byte for byte the snapshot, as before.
4. A router family that is fp32 on the wire keeps its snapshot.
5. The key validates as a yes or no, is absent by default and derives one environment variable.
"""
from __future__ import annotations

import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.coupled_sparse_rda import TensorFragmentView
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import router_avg as R
from mesh.runtime.trunk_syncer import successor, zblob
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.install import install
from mesh.runtime.trunk_syncer.learner import FragmentLayout
from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState, SyncerLoopConfig, TrunkSyncer, cohort_from_record, replayed_blob_matches_record,
)
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of
from mesh.wire.status import DynError
from tests.runtime.test_trunk_syncer_s1a import CoarseTransport

NAME = "layers.0.router.gate.weight"
ROWS, COLS = 96, 64
N = ROWS * COLS


def _home(monkeypatch, *, boxes=3, **loop):
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    g = torch.Generator().manual_seed(5)
    pub0 = (torch.randn(N, generator=g) * 0.05).to(torch.bfloat16)
    param = torch.nn.Parameter(pub0.float().reshape(ROWS, COLS).clone())
    layout = FragmentLayout.from_views(0, [TensorFragmentView(NAME)], {NAME: param})
    views = class_views(layout)
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(R.FAMILY,), views=views)
    transport = CoarseTransport(term=1)
    syncer = TrunkSyncer(
        states={0: st}, transport=transport, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
        roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(boxes)},
        throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(boxes)},
        views={0: views}, run_epoch=0,
        loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24., **loop),
        clock=lambda: 0.)
    syncer.start(now=0.)
    return layout, st, transport, syncer, pub0


def _offer(st, layout, node, values, capture):
    kw = dict(run_epoch=0, term=1, fragment_id=0, version=st.version, node_id=node, incarnation=1,
              offer_id=f"{node}-{capture}-{st.version}")
    blob = R.encode(values, **kw, keys=list(layout.key_order))
    lane = LanePacket(R.FAMILY, float(values.float().norm()), 0., cid_of(blob), "", len(blob), 0)
    env = Envelope(**kw, c_tokens=24 * (node + 1), c_steps=24, base_digest=st.digest, lanes=(lane,),
                   fragment_generation=capture)
    return env, {(R.FAMILY, "fresh"): blob}


def _rounds(syncer, st, layout, transport, n_rounds=3, boxes=3):
    """n_rounds router versions; every box sends the published state plus a small change of its own on a
    twentieth of the parameters. Returns [(record, blob, state before, state after)]."""
    out = []
    g = torch.Generator().manual_seed(9)
    now = 24.0
    for rnd in range(n_rounds):
        before = st.pub.clone().reshape(-1)
        packets = {}
        for node in range(boxes):
            vals = before.float().clone()
            idx = torch.randperm(N, generator=g)[: N // 20]
            vals[idx] += torch.randn(idx.numel(), generator=g) * 0.01
            env, pk = _offer(st, layout, node, vals, capture=rnd + 1)
            syncer._clock = lambda: now
            assert syncer.intake(env, pk, now=now) == "admitted"
            packets[(env.offer_id, R.FAMILY)] = (pk[(R.FAMILY, "fresh")], b"")
        now += 24.0
        syncer._clock = lambda: now
        recs = syncer.tick(now=now)
        assert len(recs) == 1, recs
        rec = recs[0]
        out.append((rec, transport.blobs[rec.blob_cid], before, st.pub.clone().reshape(-1), packets))
        now += 1.0
    return out


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.reshape(-1).view(torch.int16), b.reshape(-1).view(torch.int16))


def test_without_the_key_the_router_version_is_the_snapshot_as_before(monkeypatch):
    layout, st, transport, syncer, _pub0 = _home(monkeypatch)
    for rec, blob, before, after, _pk in _rounds(syncer, st, layout, transport):
        assert blob.startswith(R.MAGIC) and len(blob) > 2 * N
        assert "pub.xdelta" not in rec.stats and "pub.z" not in rec.stats
        assert _same_bits(install(before, blob), after)
        # byte for byte what the base commit publishes: the encoded mean
        want = R.encode(after, fragment_id=0, version=int(rec.version), keys=list(layout.key_order), publication=True)
        assert blob == want


def test_with_the_key_a_router_version_is_an_exact_delta_that_installs_to_the_same_bits(monkeypatch):
    plain = _rounds(*(lambda l, s, t, y, _p: (y, s, l, t))(*_home(monkeypatch)))
    layout, st, transport, syncer, _pub0 = _home(monkeypatch, router_delta=True)
    rows = _rounds(syncer, st, layout, transport)
    for (rec, blob, before, after, packets), (rec0, blob0, _b0, after0, _p0) in zip(rows, plain):
        assert XD.is_exact_delta(blob), "the router version was not published as an exact delta"
        assert rec.stats["pub.xdelta"] == 1.0 and rec.stats["pub.bytes"] == float(len(blob))
        assert rec.stats["pub.snapshot_bytes"] == float(len(blob0))
        assert len(blob) < len(blob0) / 3
        assert cid_of(blob) == rec.blob_cid
        # the state and its signed digest are the ones the snapshot gives
        assert _same_bits(after, after0) and rec.digest == rec0.digest
        assert _same_bits(install(before, blob), after)
        # a replay rebuilds the blob from the record with an engine that does NOT have the key
        cohort = cohort_from_record(rec, packets)
        from mesh.runtime.trunk_syncer.syncer import SyncerEngine
        eng = SyncerEngine(cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"))
        base = FragmentSyncState.genesis(0, before.clone(), classes=(R.FAMILY,), views=class_views(layout))
        mode = "force" if rec.stats.get("pub.xdelta") == 1.0 else "off"
        cand = eng.compute(base, cohort, version=int(rec.version), views=class_views(layout),
                           exact_publication=mode, zstd_level=0)
        assert replayed_blob_matches_record(bytes(cand.publication.blob), rec)


def test_with_zstd_sealed_too_the_delta_travels_compressed_and_a_replay_checks_the_blob_inside(monkeypatch):
    layout, st, transport, syncer, _pub0 = _home(monkeypatch, router_delta=True, publication_zstd_level=3)
    from mesh.runtime.trunk_syncer.syncer import SyncerEngine
    seen = 0
    for rec, blob, before, after, packets in _rounds(syncer, st, layout, transport):
        assert _same_bits(install(before, blob), after)
        if not zblob.is_zblob(blob):
            continue
        seen += 1
        inner = zblob.unwrap(blob, numel=N)
        assert XD.is_exact_delta(inner) and rec.stats["pub.z"] == 3.0 and rec.stats["pub.z_raw_bytes"] == float(len(inner))
        eng = SyncerEngine(cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"))
        base = FragmentSyncState.genesis(0, before.clone(), classes=(R.FAMILY,), views=class_views(layout))
        cand = eng.compute(base, cohort_from_record(rec, packets), version=int(rec.version), views=class_views(layout),
                           exact_publication="force", zstd_level=0)
        assert bytes(cand.publication.blob) == inner and replayed_blob_matches_record(inner, rec)
    assert seen >= 1


def test_a_wrong_delta_is_not_installed_to_the_signed_digest(monkeypatch):
    layout, st, transport, syncer, _pub0 = _home(monkeypatch, router_delta=True)
    from mesh.runtime.trunk_syncer.publish import publication_digest
    rec, blob, before, after, _pk = _rounds(syncer, st, layout, transport, n_rounds=1)[0]
    other = after.clone()
    other.view(torch.int16)[11] += 1
    forged = XD.encode(before, other)
    assert publication_digest(install(before, forged), class_views(layout)) != rec.digest
    assert publication_digest(install(before, blob), class_views(layout)) == rec.digest


BETA = "layers.0.router.qb_beta"


def _fp32_home(monkeypatch, **loop):
    """The launch shape's router family: gate weights and the committed quantile beta, fp32 on the wire."""
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    g = torch.Generator().manual_seed(6)
    gate = torch.nn.Parameter(torch.randn(ROWS, COLS, generator=g) * 0.02)
    beta = torch.nn.Parameter(torch.randn(ROWS, generator=g) * 0.3, requires_grad=False)
    params = {NAME: gate, BETA: beta}
    layout = FragmentLayout.from_views(0, [TensorFragmentView(NAME), TensorFragmentView(BETA)], params)
    views = class_views(layout)
    assert R.wire_dtype(views[R.FAMILY].keys) is torch.float32
    pub0 = torch.cat([params[k].detach().reshape(-1) for k in layout.key_order]).float()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(R.FAMILY,), views=views)
    transport = CoarseTransport(term=1)
    syncer = TrunkSyncer(
        states={0: st}, transport=transport, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
        roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(3)},
        throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(3)},
        views={0: views}, run_epoch=0,
        loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24., **loop), clock=lambda: 0.)
    syncer.start(now=0.)
    return layout, st, transport, syncer


def _fp32_rounds(syncer, st, layout, transport, n_rounds=3):
    out = []
    g = torch.Generator().manual_seed(10)
    now = 24.0
    n = int(st.pub.numel())
    for rnd in range(n_rounds):
        before = st.pub.clone().reshape(-1)
        packets = {}
        for node in range(3):
            vals = before.clone() + torch.randn(n, generator=g) * 1e-4        # every parameter moves a little
            env, pk = _offer(st, layout, node, vals, capture=rnd + 1)
            assert syncer.intake(env, pk, now=now) == "admitted"
            packets[(env.offer_id, R.FAMILY)] = (pk[(R.FAMILY, "fresh")], b"")
        now += 24.0
        syncer._clock = lambda: now
        recs = syncer.tick(now=now)
        assert len(recs) == 1, recs
        out.append((recs[0], transport.blobs[recs[0].blob_cid], before, st.pub.clone().reshape(-1), packets))
        now += 1.0
    return out


def _same_f32_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype == torch.float32 and torch.equal(a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32))


def test_an_fp32_router_family_is_published_as_an_exact_bit_delta_through_zstd(monkeypatch):
    from mesh.runtime.trunk_syncer.syncer import SyncerEngine
    plain = _fp32_rounds(*(lambda l, s, t, y: (y, s, l, t))(*_fp32_home(monkeypatch)))
    layout, st, transport, syncer = _fp32_home(monkeypatch, router_delta=True, publication_zstd_level=3)
    rows = _fp32_rounds(syncer, st, layout, transport)
    n = int(st.pub.numel())
    for (rec, blob, before, after, packets), (rec0, blob0, _b, after0, _p) in zip(rows, plain):
        assert blob0.startswith(R.MAGIC) and len(blob0) > 4 * n
        assert zblob.is_zblob(blob), "the fp32 router version was not published as a compressed delta"
        inner = zblob.unwrap(blob, numel=n)
        assert R.is_bit_delta(inner) and rec.stats["pub.xdelta"] == 1.0 and rec.stats["pub.z"] == 3.0
        assert rec.stats["pub.snapshot_bytes"] == float(len(blob0)) and rec.stats["pub.bytes"] == float(len(blob))
        assert len(blob) < 0.75 * len(blob0)
        # the same state and signed digest as the snapshot gives, bit for bit, through the install contract
        assert _same_f32_bits(after, after0) and rec.digest == rec0.digest
        assert _same_f32_bits(install(before, blob), after) and _same_f32_bits(install(before, inner), after)
        # a replay without the key rebuilds the blob inside and checks it against the record
        eng = SyncerEngine(cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"))
        base = FragmentSyncState.genesis(0, before.clone(), classes=(R.FAMILY,), views=class_views(layout))
        cand = eng.compute(base, cohort_from_record(rec, packets), version=int(rec.version), views=class_views(layout),
                           exact_publication="force", zstd_level=0)
        assert bytes(cand.publication.blob) == inner and replayed_blob_matches_record(inner, rec)


def test_an_fp32_router_family_without_zstd_keeps_its_snapshot(monkeypatch):
    layout, st, transport, syncer = _fp32_home(monkeypatch, router_delta=True)
    for rec, blob, before, after, _pk in _fp32_rounds(syncer, st, layout, transport, n_rounds=1):
        assert blob.startswith(R.MAGIC) and "pub.xdelta" not in rec.stats
        assert _same_f32_bits(install(before, blob), after)


def test_the_bit_delta_is_exact_for_every_fp32_value_and_malformed_blobs_are_refused():
    import numpy as np
    rng = np.random.default_rng(3)
    n = 5000
    old_bits = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
    new_bits = old_bits.copy()
    some = rng.choice(n, 2000, replace=False)
    new_bits[some] = (new_bits[some].astype(np.int64) + rng.integers(-300, 300, some.size)).astype(np.uint32)
    new_bits[:4] = [0x00000000, 0x80000000, 0x7F800000, 0x7FC00001]          # zeros of both signs, infinity, a NaN payload
    old = torch.from_numpy(old_bits.view(np.int32).copy()).view(torch.float32)
    new = torch.from_numpy(new_bits.view(np.int32).copy()).view(torch.float32)
    blob = R.bit_delta_encode(old, new)
    assert R.is_bit_delta(blob) and blob == R.bit_delta_encode(old, new)
    got = R.bit_delta_apply(old, blob)
    assert np.array_equal(got.view(torch.int32).numpy().view(np.uint32), new_bits)
    assert R.bit_delta_apply(old.reshape(50, 100), blob).shape == (50, 100)
    for bad in (blob[:-1], blob + b"\x00", b"XXXX" + blob[4:], blob[:4] + b"\x09" + blob[5:], blob[:5] + b"\x02" + blob[6:]):
        with pytest.raises(ValueError):
            R.bit_delta_apply(old, bad)
    with pytest.raises(ValueError):
        R.bit_delta_apply(old[:-1], blob)                                      # another fragment's size
    with pytest.raises(TypeError):
        R.bit_delta_encode(old.to(torch.bfloat16), new.to(torch.bfloat16))


def test_the_key_is_a_sealed_yes_or_no_absent_by_default():
    def run(**lth):
        return {"trunk_authority": "legacy_home",
                "legacy_trunk_home": {"v": 1, "run_id": "r-router-delta", "relays": ["127.0.0.1:10001"], **lth}}
    cfg = SyncerLoopConfig()
    assert cfg.router_delta is False and "router_delta" not in cfg.to_dict()
    assert SyncerLoopConfig.from_env({}).router_delta is False
    assert SyncerLoopConfig.from_env({"MESH_TRUNK_ROUTER_DELTA": "1"}).router_delta is True
    TA.validate(run())
    assert "MESH_TRUNK_ROUTER_DELTA" not in TA.sealed_scale_env(run())
    TA.validate(run(router_delta=True))
    assert TA.sealed_scale_env(run(router_delta=True))["MESH_TRUNK_ROUTER_DELTA"] == "1"
    with pytest.raises(DynError):
        TA.validate(run(router_delta="yes"))
    assert "router_delta" in TA._OPTIONAL_CONFIG_KEYS
    assert "MESH_TRUNK_ROUTER_DELTA" not in successor.pins("home", profile="eight-bee-successor-v4")


@pytest.mark.parametrize("zstd_level", [0, 3])
def test_the_real_learner_installs_a_router_delta_as_it_installs_a_snapshot(monkeypatch, zstd_level):
    """The real learner object (its own capture, offer and install), a home with and without the key:
    the same parameters, optimizer moments and held digest after the install."""
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner

    def run(**loop):
        monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
        g = torch.Generator().manual_seed(21)
        param = torch.nn.Parameter((torch.randn(ROWS, COLS, generator=g) * 0.05).bfloat16().float())
        layout = FragmentLayout.from_views(0, [TensorFragmentView(NAME)], {NAME: param})
        views = class_views(layout)
        st = FragmentSyncState.genesis(0, param.detach().reshape(-1).to(torch.bfloat16).clone(), classes=(R.FAMILY,), views=views)
        transport = CoarseTransport(term=1)
        syncer = TrunkSyncer(
            states={0: st}, transport=transport, cfg=SyncerConfig(), bounds=Bounds(bounds_id="test"),
            roster={i: Member(incarnation=1, weight=1., owner=False) for i in range(2)},
            throughput={i: ThroughputClass(max_tokens_per_step=10000) for i in range(2)},
            views={0: views}, run_epoch=0,
            loop_cfg=SyncerLoopConfig(fragments=1, H=24, step_s_init=1., close_budget=24., **loop), clock=lambda: 0.)
        syncer.start(now=0.)

        class Transport:
            def head(self, fragment_id):
                return None
        opt = torch.optim.AdamW([param], lr=3e-3)
        learner = TrunkLearner(fragments=[list(layout.views)], params={NAME: param}, node_id=0, incarnation=1,
                               is_owner=False, device="cpu", optimizer=opt, transport=Transport(), term=1,
                               cfg=LearnerConfig(H=24, require_adapter=True, auto_hydrate=False))
        gg = torch.Generator().manual_seed(22)
        for step in range(1, 25):
            param.grad = torch.randn(ROWS, COLS, generator=gg) * (torch.rand(ROWS, COLS, generator=gg) < 0.05)
            opt.step()
            learner.on_step_completed(step, 1)
        slot = learner._slots[0]
        env, packets = learner._build_offer(slot, slot.pending, slot.job, slot.pub, slot.e, pre_scale={}, forced={}, term=1)[:2]
        st.pub, st.digest = slot.pub.clone(), slot.digest
        assert syncer.intake(env, packets, now=1.) == "admitted"
        syncer._clock = lambda: 24.
        rec = syncer.tick(now=24.)[0]
        blob = transport.blobs[rec.blob_cid]
        assert learner._apply_record(slot, rec, blob, expect_version=0, expect_pub=slot.pub, expect_digest=slot.digest)
        learner.swap_installs(learner.poll_installs())
        moments = {k: v.clone() for k, v in opt.state[param].items() if torch.is_tensor(v)}
        return blob, rec, param.detach().clone(), slot.pub.clone(), slot.digest, moments

    blob0, rec0, p0, pub0, d0, m0 = run()
    blob1, rec1, p1, pub1, d1, m1 = run(router_delta=True, publication_zstd_level=zstd_level)
    assert blob0.startswith(R.MAGIC) and not blob1.startswith(R.MAGIC) and len(blob1) < len(blob0)
    assert (zblob.is_zblob(blob1) or XD.is_exact_delta(blob1)) and rec1.stats["pub.xdelta"] == 1.0
    assert rec0.digest == rec1.digest == d0 == d1
    assert torch.equal(p0, p1) and _same_bits(pub0, pub1)
    assert m0.keys() == m1.keys() and all(torch.equal(m0[k], m1[k]) for k in m0)


def test_blob_numel_reads_a_router_delta():
    from mesh.runtime.trunk_syncer.install import blob_numel
    old = torch.zeros(300, dtype=torch.float32)
    new = old + 1.5
    inner = R.bit_delta_encode(old, new)
    assert blob_numel(inner) == 300 and blob_numel(zblob.wrap(inner, 3), max_numel=300) == 300
