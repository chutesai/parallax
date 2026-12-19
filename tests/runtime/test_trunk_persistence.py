"""Direction-persistence telemetry of the published trunk update (mesh/runtime/trunk_syncer/persistence.py)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from mesh.runtime.trunk_syncer import persistence as per
from mesh.runtime.trunk_syncer.syncer import KIND_UPDATE, base_record_stats
from tests.runtime.test_trunk_syncer_s1a import build, fake_outer_step, send


def _steps(**by_cls):
    return {cls: SimpleNamespace(D=d) for cls, d in by_cls.items()}


def _cos(a, b):
    a, b = a.double(), b.double()
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def _adv(state, steps, views=None, h=5.0):
    """One committed UPDATE: stats from the committed state, then the in-place fold."""
    plan, stats = per.step(state, steps, views, half_life_updates=h)
    per.commit(state, plan, half_life_updates=h)
    return stats


def test_constant_direction_is_fully_persistent_and_coherent():
    d = torch.randn(1000, generator=torch.Generator().manual_seed(1))
    state = {}
    stats = _adv(state, _steps(rda=d))
    assert stats == {"rda.persist_cos_prev": 0.0, "rda.persist_cos_ema": 0.0,
                     "rda.persist_coherence": pytest.approx(1.0, abs=1e-6), "rda.persist_n": 0.0}
    for k in range(1, 6):
        stats = _adv(state, _steps(rda=d * (1.0 + k)))          # norms vary; cosines are scale-free
        assert stats["rda.persist_n"] == float(k)
        assert stats["rda.persist_cos_prev"] == pytest.approx(1.0, abs=1e-2)   # bf16 storage
        assert stats["rda.persist_cos_ema"] == pytest.approx(1.0, abs=1e-2)
        assert stats["rda.persist_coherence"] == pytest.approx(1.0, abs=1e-2)
    assert state["rda"].prev.dtype == torch.bfloat16 and state["rda"].n == 6


def test_sign_flip_and_independent_directions():
    g = torch.Generator().manual_seed(2)
    d = torch.randn(4096, generator=g)
    state = {}
    _adv(state, _steps(rda=d))
    assert _adv(state, _steps(rda=-d))["rda.persist_cos_prev"] == pytest.approx(-1.0, abs=1e-2)
    # independent directions: cosines ~ 0, coherence -> sqrt((1 - a) / (1 + a)) (0.263 at h = 5)
    state = {}
    cos_prev = []
    for _ in range(200):
        st = _adv(state, _steps(rda=torch.randn(4096, generator=g)))
        cos_prev.append(st["rda.persist_cos_prev"])
    a = 0.5 ** (1.0 / 5.0)
    assert abs(sum(cos_prev[1:]) / len(cos_prev[1:])) < 0.01
    assert st["rda.persist_coherence"] == pytest.approx(math.sqrt((1 - a) / (1 + a)), rel=0.25)


def test_ema_cosine_matches_a_direct_fp64_reference():
    g = torch.Generator().manual_seed(3)
    base = torch.randn(2048, generator=g)
    ds = [base + 0.8 * torch.randn(2048, generator=g) for _ in range(12)]
    a = 0.5 ** (1.0 / 5.0)
    state, ema, norm_ema = {}, None, 0.0
    for i, d in enumerate(ds):
        st = _adv(state, _steps(avg=d))
        if i:
            assert st["avg.persist_cos_prev"] == pytest.approx(_cos(d, ds[i - 1]), abs=5e-3)
            assert st["avg.persist_cos_ema"] == pytest.approx(_cos(d, ema), abs=5e-3)
        ema = (1 - a) * d.double() if ema is None else a * ema + (1 - a) * d.double()
        norm_ema = a * norm_ema + (1 - a) * float(d.norm())
        assert st["avg.persist_coherence"] == pytest.approx(min(1.0, float(ema.norm()) / norm_ema), rel=5e-3)


def test_large_finite_vectors_do_not_overflow_and_chunks_agree(monkeypatch):
    big = torch.full((2,), 3e38)
    state = {}
    _adv(state, _steps(rda=big))
    st = _adv(state, _steps(rda=big))
    assert st["rda.persist_cos_prev"] == pytest.approx(1.0) and st["rda.persist_coherence"] == pytest.approx(1.0)
    # chunking changes nothing but the working set
    g = torch.Generator().manual_seed(5)
    ds = [torch.randn(1000, generator=g) for _ in range(4)]
    whole, tiny = {}, {}
    ref = [_adv(whole, _steps(rda=d)) for d in ds]
    monkeypatch.setattr(per, "CHUNK", 7)
    got = [_adv(tiny, _steps(rda=d)) for d in ds]
    for r, x in zip(ref, got):
        assert x == pytest.approx(r, abs=1e-9)
    assert torch.equal(whole["rda"].ema, tiny["rda"].ema) and torch.equal(whole["rda"].prev, tiny["rda"].prev)


def test_step_only_reads_state_and_absent_classes_keep_theirs():
    d = torch.ones(64)
    state = {}
    _adv(state, _steps(rda=d, avg=d))
    before = {k: (v.prev.clone(), v.ema.clone(), v.n, v.norm_ema) for k, v in state.items()}
    plan, stats = per.step(state, _steps(rda=-d), None, half_life_updates=5.0)
    for k, (prev, ema, n, ne) in before.items():                      # compute never mutates the committed state
        assert torch.equal(state[k].prev, prev) and torch.equal(state[k].ema, ema)
        assert state[k].n == n and state[k].norm_ema == ne
    assert set(plan) == {"rda"} and not any(k.startswith("avg.") for k in stats)
    assert plan["rda"].d.data_ptr() == d.data_ptr() or plan["rda"].d.numel() == 64   # a reference, not a copy
    per.commit(state, plan, half_life_updates=5.0)
    assert state["rda"].n == 2 and state["avg"].n == 1
    # a non-finite step never enters the plan (the version halts anyway)
    bad_plan, bad_stats = per.step(state, _steps(rda=torch.full((64,), float("nan"))), None, half_life_updates=5.0)
    assert bad_plan == {} and bad_stats == {}
    # disabled: no plan, no stats
    assert per.step(state, _steps(rda=d), None, half_life_updates=0.0) == ({}, {})


def test_class_support_slices_the_fragment_view():
    d = torch.arange(10, dtype=torch.float32)
    view = SimpleNamespace(offsets=(1, 6), numels=(2, 3), numel=10)
    assert per.class_support(d, view).tolist() == [1.0, 2.0, 6.0, 7.0, 8.0]
    assert per.class_support(d, None).numel() == 10
    stale = SimpleNamespace(offsets=(0,), numels=(4,), numel=99)
    assert per.class_support(d, stale) is None                      # never measured outside the class support
    state = {}
    _adv(state, _steps(rda=d), {"rda": view})
    assert state["rda"].prev.tolist() == [1.0, 2.0, 6.0, 7.0, 8.0]
    kept = state["rda"]
    assert _adv(state, _steps(rda=d), {"rda": stale}) == {} and state["rda"] is kept
    # geometry change restarts the class
    assert _adv(state, _steps(rda=d), None)["rda.persist_n"] == 0.0 and state["rda"].prev.numel() == 10


def test_a_failed_commit_resets_the_planned_classes(monkeypatch):
    d = torch.ones(16)
    state = {}
    _adv(state, _steps(rda=d, avg=d))
    plan, _ = per.step(state, _steps(rda=d), None, half_life_updates=5.0)

    def boom(*a, **k):
        raise RuntimeError("fold bug")

    monkeypatch.setattr(per, "commit", boom)
    per.safe_commit(state, plan, half_life_updates=5.0)
    assert "rda" not in state and state["avg"].n == 1


def test_half_life_env():
    assert per.half_life({}) == per.DEFAULT_HALF_LIFE == 5.0
    assert per.half_life({per.ENV_HALF_LIFE: "8"}) == 8.0
    assert per.half_life({per.ENV_HALF_LIFE: "0"}) == 0.0
    for bad in ("-1", "nan", "x"):
        with pytest.raises(ValueError):
            per.half_life({per.ENV_HALF_LIFE: bad})


def test_syncer_records_persistence_per_class_on_every_update():
    assert {f"{c}.{k}" for c in ("rda", "avg") for k in per.STAT_KEYS} <= set(base_record_stats())
    s, t, clock, cfg = build()

    def outer_with_d(u, merge, cfg_, ctl, *, version, cls):
        step = fake_outer_step(u, merge, cfg_, ctl, version=version, cls=cls)
        step.D = step.D_exact + step.M
        return step

    s.engine._outer = outer_with_d
    s.start()
    records = []
    for _ in range(3):
        for n in (1, 2, 3, 4):
            send(s, t, n)
        rec = s.tick()[0]
        assert rec.kind == KIND_UPDATE
        records.append(rec)
    first, second, third = records
    for cls in ("rda", "avg"):
        assert first.stats[f"{cls}.persist_n"] == 0.0 and first.stats[f"{cls}.persist_cos_prev"] == 0.0
        assert second.stats[f"{cls}.persist_n"] == 1.0 and third.stats[f"{cls}.persist_n"] == 2.0
        for rec in (second, third):
            assert -1.0 <= rec.stats[f"{cls}.persist_cos_prev"] <= 1.0
            assert rec.stats[f"{cls}.persist_cos_prev"] != 0.0
            assert 0.0 < rec.stats[f"{cls}.persist_coherence"] <= 1.0 + 1e-6
    st = s._states[0]
    assert st.persist["rda"].n == 3


def _build_with_d():
    s, t, clock, cfg = build()

    def outer_with_d(u, merge, cfg_, ctl, *, version, cls):
        step = fake_outer_step(u, merge, cfg_, ctl, version=version, cls=cls)
        step.D = step.D_exact + step.M
        return step

    s.engine._outer = outer_with_d
    s.start()
    return s, t, clock, cfg


def _round(s, t):
    for n in (1, 2, 3, 4):
        send(s, t, n)
    return s.tick()[0]


def test_halts_never_advance_the_persistence_state():
    from mesh.runtime.trunk_syncer.syncer import KIND_NOOP, REASON_HALT
    s, t, clock, cfg = _build_with_d()
    assert _round(s, t).kind == KIND_UPDATE
    before = s._states[0].persist["rda"]
    cfg.poison = True
    rec = _round(s, t)
    assert rec.kind == KIND_NOOP and rec.reason == REASON_HALT
    assert rec.stats["rda.persist_n"] == 0.0                   # a halt records no persistence (full key set, 0.0)
    assert s._states[0].persist["rda"] is before               # and the committed state is untouched
    cfg.poison = False
    assert _round(s, t).stats["rda.persist_n"] == 1.0          # the next UPDATE continues from the last commit


def test_a_telemetry_failure_never_fails_the_version(monkeypatch):
    s, t, clock, cfg = _build_with_d()
    assert _round(s, t).kind == KIND_UPDATE
    before = s._states[0].persist["rda"]

    def boom(*a, **k):
        raise RuntimeError("telemetry bug")

    monkeypatch.setattr(per, "step", boom)
    rec = _round(s, t)
    assert rec.kind == KIND_UPDATE and rec.stats["rda.persist_n"] == 0.0 and rec.stats["rda.persist_cos_prev"] == 0.0
    assert s._states[0].persist["rda"] is before
    monkeypatch.undo()
    assert _round(s, t).stats["rda.persist_n"] == 1.0


def test_invalid_env_disables_instead_of_refusing_to_start(monkeypatch):
    monkeypatch.setenv(per.ENV_HALF_LIFE, "banana")
    s, t, clock, cfg = _build_with_d()
    assert s.engine.persist_half_life == 0.0
    rec = _round(s, t)
    assert rec.kind == KIND_UPDATE and rec.stats["rda.persist_n"] == 0.0 and s._states[0].persist == {}


def test_real_stack_records_bounded_stats_and_replay_rebuilds_the_state():
    """Real S1b merge/outer/publish on a class-view geometry: finite, bounded stats on every UPDATE; replay from
    a checkpoint rebuilds the (non-checkpointed) state from the records it applies."""
    from mesh.runtime.canonical_root import Bounds
    from mesh.runtime.trunk_syncer.merge import SyncerConfig
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer, replay
    from tests.runtime.test_trunk_syncer_s1a import (
        RUN_EPOCH, FakeClock, FakeTransport, TinyGeometry, loop_cfg, roster_owners, throughput_for,
    )

    geom = TinyGeometry()
    p = geom.fragment_id
    gen = torch.Generator().manual_seed(7)
    pub0 = (torch.randn(geom.numel, generator=gen) * 0.1).to(torch.bfloat16)
    cfg = SyncerConfig(memory_mode="control", block_size=128, min_cohort=3, density_schedule="0:0.25")
    roster = roster_owners(1, 2, 3, learners=(4,))
    t = FakeTransport()
    bounds = Bounds("real", cumulative_window=4)
    s = TrunkSyncer(
        transport=t, states={p: FragmentSyncState.genesis(p, pub0, views=geom.views)}, roster=roster,
        throughput=throughput_for(roster), bounds=bounds, run_epoch=RUN_EPOCH, loop_cfg=loop_cfg(absolute_every=2),
        cfg=cfg, views={p: geom.views}, clock=FakeClock(), code_version="test", holder="syncer-test",
    )
    t.syncer = s
    s.start()
    history = []
    for v in range(4):
        for n in (1, 2, 3, 4):
            env, pk = geom.envelope(n, v, s.head(p)[1], gen)
            t.push(env, pk)
        rec = s.tick()[0]
        assert rec.kind == KIND_UPDATE
        history.append(rec)
        for cls in ("rda", "avg"):
            assert rec.stats[f"{cls}.persist_n"] == float(v)
            assert -1.0 <= rec.stats[f"{cls}.persist_cos_prev"] <= 1.0 and -1.0 <= rec.stats[f"{cls}.persist_cos_ema"] <= 1.0
            assert 0.0 <= rec.stats[f"{cls}.persist_coherence"] <= 1.0
    live = s.state(p)
    support = {cls: sum(geom.views[cls].numels) for cls in ("rda", "avg")}
    assert {cls: live.persist[cls].prev.numel() for cls in support} == support     # class support only
    ck0, payloads0 = t.checkpoints[0]
    st = replay(ck0, payloads0, history, t.packets, cfg=cfg, bounds=bounds, views=geom.views)
    assert st.digests() == live.digests()
    for cls in support:
        assert st.persist[cls].n == live.persist[cls].n == 4
        assert torch.equal(st.persist[cls].prev, live.persist[cls].prev)
        assert torch.equal(st.persist[cls].ema, live.persist[cls].ema)
    assert all(rec.stats["persist_half_life"] == 5.0 for rec in history)
    # replay rebuilds with the RECORDED half-life, whatever the replaying process's environment says
    import os
    saved = os.environ.get(per.ENV_HALF_LIFE)
    os.environ[per.ENV_HALF_LIFE] = "2"
    try:
        other = replay(ck0, payloads0, history, t.packets, cfg=cfg, bounds=bounds, views=geom.views)
    finally:
        if saved is None:
            os.environ.pop(per.ENV_HALF_LIFE, None)
        else:
            os.environ[per.ENV_HALF_LIFE] = saved
    assert torch.equal(other.persist["rda"].ema, live.persist["rda"].ema)
    ck2, payloads2 = t.checkpoints[1]                                               # not checkpointed: restarts
    assert replay(ck2, payloads2, history, t.packets, cfg=cfg, bounds=bounds, views=geom.views).persist["rda"].n == 2
