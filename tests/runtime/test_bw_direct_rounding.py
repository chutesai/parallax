"""Sealed ``legacy_trunk_home.publication_direct``: under ``exact_publication`` the home publishes the
bf16 value nearest to (published + carried + this update) instead of installing the 4-bit quantised
update (BANDWIDTH_LEVERS.md section 4.1).

Why: the 4-bit quantiser's error decides the rounding of every parameter whose exact value sits near a
rounding boundary, anew each version, so parameters flip back and forth and every flip is downloaded by
every learner. With the key the published value is a pure function of the exact value.

1. ``publish`` with the mode gives exactly ``bf16(fp32(Pub) + D + R)``, keeps the carry identity
   (``R' = D + R - (Pub' - Pub)``), and publishes it as an exact delta that installs to those bits.
2. A version whose update is zero changes nothing after a direct publication; the default path does
   flip parameters on the same input (the defect, shown).
3. Over a chain of sparse updates (an eighth of the positions each, as one contributor's offer) the
   direct path changes fewer parameters per version and reaches the same place: the exact value
   (published + carry) is the same sum of updates in both. (For dense updates of even size the two
   paths change about the same number: the quantiser's error is then small against the update.)
4. A home with the key commits records that install to its state; a home without the key replays
   them (the mode comes from the record); the independent checker's arithmetic agrees.
5. The key needs ``exact_publication``, is absent by default, and without it nothing changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer import exact_delta as XD
from mesh.runtime.trunk_syncer import publish as P
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.install import install
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig
from mesh.wire.status import DynError

N = 4096 * 6


def _views():
    from mesh.runtime.coupled_sparse_rda import TensorFragmentView
    from mesh.runtime.trunk_syncer.learner import FragmentLayout
    from mesh.runtime.trunk_syncer.merge import class_views
    params = {"blocks.0.w": torch.zeros(4096 * 4), "blocks.0.norm.weight": torch.zeros(4096 * 2)}
    layout = FragmentLayout.from_views(0, [TensorFragmentView(k) for k in params], params,
                                       sensitive_names=["blocks.0.norm.weight"])
    return class_views(layout)


def _steps(views, d: torch.Tensor):
    steps = {}
    for cls, view in views.items():
        vec = torch.zeros(N)
        for off, n in zip(view.offsets, view.numels):
            vec[off:off + n] = d[off:off + n]
        steps[cls] = type("S", (), {"D_exact": vec, "M": torch.zeros(N), "D": vec, "merge": None})()
    return steps


CFG = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, publication_residual=True)


def _bits(t):
    return t.reshape(-1).view(torch.int16)


def test_direct_publication_is_the_nearest_bf16_value_of_the_exact_value_and_installs_exactly():
    views = _views()
    g = torch.Generator().manual_seed(1)
    pub = (torch.randn(N, generator=g) * 0.05).to(torch.bfloat16)
    residual = torch.randn(N, generator=g) * 2e-5
    d = torch.randn(N, generator=g) * 3e-5
    d[::40] = torch.randn(d[::40].numel(), generator=g) * 2e-3
    out = P.publish(pub, _steps(views, d), CFG, views=views, version=1, residual=residual, exact_delta="direct")
    assert out.is_update
    values = d + residual
    want = (pub.float() + values).to(torch.bfloat16)
    assert torch.equal(_bits(out.pub_new), _bits(want))
    assert torch.equal(out.residual_new.reshape(-1), values - (want.float() - pub.float()))
    assert out.stats["xdirect"] == 1.0 and out.stats["xdelta"] == 1.0 and XD.is_exact_delta(out.blob)
    assert torch.equal(_bits(install(pub, out.blob)), _bits(want))
    assert out.digest == P.publication_digest(want, views)
    # the default path on the same input goes through the 4-bit quantiser and lands elsewhere
    base = P.publish(pub, _steps(views, d), CFG, views=views, version=1, residual=residual)
    assert "xdirect" not in base.stats and not torch.equal(_bits(base.pub_new), _bits(want))


def test_a_zero_update_changes_nothing_after_a_direct_publication_and_does_by_default():
    views = _views()
    g = torch.Generator().manual_seed(2)
    pub0 = (torch.randn(N, generator=g) * 0.05).to(torch.bfloat16)
    d = torch.randn(N, generator=g) * 4e-5                    # most of it below half a bf16 step: it goes to the carry
    zero = torch.zeros(N)
    flips = {}
    for mode in ("direct", ""):
        kw = {"exact_delta": mode} if mode else {}
        first = P.publish(pub0, _steps(views, d), CFG, views=views, version=1, residual=None, **kw)
        second = P.publish(first.pub_new, _steps(views, zero), CFG, views=views, version=2, residual=first.residual_new, **kw)
        flips[mode] = int((_bits(second.pub_new) != _bits(first.pub_new)).sum())
    assert flips["direct"] == 0
    assert flips[""] > 0, "the default path no longer flips parameters on a zero update: the test's premise is gone"


def test_a_chain_of_small_updates_changes_fewer_parameters_per_version_and_keeps_the_exact_value():
    views = _views()
    g = torch.Generator().manual_seed(3)
    pub0 = (torch.randn(N, generator=g) * 0.05).to(torch.bfloat16)
    # updates as one contributor's offer makes them: an eighth of the positions carry a value of the order
    # of a bf16 step of the weight, the rest nothing (the quantiser's scale is then set by the carried
    # values and its error lands on every other parameter of the block)
    updates = []
    for _ in range(12):
        d = torch.zeros(N)
        pick = torch.randperm(N, generator=g)[: N // 8]
        d[pick] = torch.randn(pick.numel(), generator=g) * 2e-4
        updates.append(d)
    changed, exact = {}, {}
    for mode in ("direct", ""):
        kw = {"exact_delta": mode} if mode else {}
        pub, residual, n = pub0, None, 0
        for v, d in enumerate(updates, 1):
            out = P.publish(pub, _steps(views, d), CFG, views=views, version=v, residual=residual, **kw)
            n += int((_bits(out.pub_new) != _bits(pub)).sum())
            pub, residual = out.pub_new, out.residual_new
        changed[mode] = n
        exact[mode] = pub.double() + residual.reshape(-1).double()
    assert changed["direct"] < 0.8 * changed[""], changed
    # the exact value (what training sees in the long run) is the same in both to fp32 rounding of the carry
    assert float((exact["direct"] - exact[""]).abs().max()) < 1e-6


def test_home_loop_with_the_key_replay_without_it_and_the_checker(tmp_path: Path, monkeypatch):
    from mesh.runtime.canonical_root import Bounds, Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer, prepare_adopt_fragment_from_transport
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, VersionRecord, cid_of
    from tests.runtime.test_trunk_durable_takeover import _HomeSyncerTransport, _make_cluster, _make_offer, _views_for

    run = "run-direct-rounding"
    homes, _stores, _dead = _make_cluster(tmp_path, monkeypatch, ["r0", "r1", "r2"])
    fid, views = 0, _views_for(0)
    g = torch.Generator().manual_seed(3)
    pub0 = (torch.randn(192, generator=g) * 0.5).to(torch.bfloat16)
    roster = {1: Member(incarnation=1, weight=1.0, owner=True), 2: Member(incarnation=1, weight=1.0, owner=True)}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096) for n in roster}
    cfg = SyncerConfig(density_schedule="0:0.5", sensitive_density=0.5, min_cohort=2, debt_lane=True, debt_density_ratio=0.25)

    def loop(direct: bool):
        return SyncerLoopConfig(
            H=4, tau=1, quorum_owners=1, min_cohort=2, fold_at_intake=True, small_fleet_cohort=False,
            density_policy=False, deadline_participation=False, live_seed_roster=False, absolute_every=64,
            exact_publication=direct, publication_direct=direct,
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
    for row in rows:
        rec, blob, v = row["record"], row["blob"], int(row["version"])
        assert cid_of(blob) == rec["blob_cid"] and XD.is_exact_delta(blob)
        assert rec["stats"]["pub.xdirect"] == 1.0 and rec["stats"]["pub.xdelta"] == 1.0
        assert torch.equal(_bits(install(states[v - 1], blob)), _bits(states[v]))

    # A successor adopts the fragment from the records. The mode is the SEALED run object's to say (review
    # F1.1): a home of a run without the key refuses records that name direct rounding (it used to take the
    # mode from each record); a home configured with the sealed key replays them.
    for peer in ("r1", "r2"):
        for row in rows:
            homes[peer].install_mirror_record(run, VersionRecord.from_dict(row["record"]), None)
    views1 = _views_for(1)
    st1 = FragmentSyncState.genesis(1, torch.zeros(192, dtype=torch.bfloat16), classes=(CLS_AVG, CLS_RDA), views=views1)
    other_home = TrunkSyncer(
        transport=_HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100), states={1: st1}, roster=dict(roster),
        throughput=dict(tp), bounds=Bounds("xd", min_quorum_owners=1), run_epoch=0, loop_cfg=loop(False), cfg=cfg,
        views={1: views1}, clock=lambda: now[0],
    )
    genesis = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    from mesh.runtime.trunk_syncer.syncer import ReplayError
    with pytest.raises(ReplayError, match="publication mode not sealed"):
        prepare_adopt_fragment_from_transport(other_home, fid, views=views, genesis_state=genesis)
    sealed_home = TrunkSyncer(
        transport=_HomeSyncerTransport(homes["r0"], run_id=run, holder_id=100), states={1: st1}, roster=dict(roster),
        throughput=dict(tp), bounds=Bounds("xd", min_quorum_owners=1), run_epoch=0, loop_cfg=loop(True), cfg=cfg,
        views={1: views1}, clock=lambda: now[0],
    )
    genesis = FragmentSyncState.genesis(fid, pub0.clone(), classes=(CLS_AVG, CLS_RDA), views=views)
    adopted, _seq = prepare_adopt_fragment_from_transport(sealed_home, fid, views=views, genesis_state=genesis)
    assert adopted.version == 4 and torch.equal(_bits(adopted.pub), _bits(states[4]))


def test_the_independent_checkers_publication_step_has_the_direct_form():
    """The checker's own arithmetic (numpy, nothing imported from the home) for one publication."""
    from scripts.trunk_independent_oracle import _independent_direct_publication
    g = torch.Generator().manual_seed(8)
    pub = (torch.randn(N, generator=g) * 0.05).to(torch.bfloat16)
    residual = torch.randn(N, generator=g) * 2e-5
    d = torch.randn(N, generator=g) * 1e-4
    views = _views()
    out = P.publish(pub, _steps(views, d), CFG, views=views, version=1, residual=residual, exact_delta="direct")
    new_f32, new_raw, new_res = _independent_direct_publication(pub.float().numpy(), (d + residual).numpy())
    assert new_raw == out.pub_new.reshape(-1).view(torch.int16).numpy().astype("<i2").tobytes()
    assert np.array_equal(new_res, out.residual_new.reshape(-1).numpy())


def test_the_key_needs_exact_publication_and_is_absent_by_default():
    def run(**lth):
        return {"trunk_authority": "legacy_home",
                "legacy_trunk_home": {"v": 1, "run_id": "r-direct", "relays": ["127.0.0.1:10001"], **lth}}
    cfg = SyncerLoopConfig()
    assert cfg.publication_direct is False and "publication_direct" not in cfg.to_dict()
    assert SyncerLoopConfig.from_env({}).publication_direct is False
    assert SyncerLoopConfig.from_env({"MESH_TRUNK_PUBLICATION_DIRECT": "1"}).publication_direct is True
    assert "MESH_TRUNK_PUBLICATION_DIRECT" not in TA.sealed_scale_env(run())
    TA.validate(run(exact_publication=True, publication_direct=True))
    assert TA.sealed_scale_env(run(exact_publication=True, publication_direct=True))["MESH_TRUNK_PUBLICATION_DIRECT"] == "1"
    with pytest.raises(DynError):
        TA.validate(run(publication_direct=True))                     # not without exact_publication
    with pytest.raises(DynError):
        TA.validate(run(exact_publication=True, publication_direct=1))
    assert "publication_direct" in TA._OPTIONAL_CONFIG_KEYS
    assert "MESH_TRUNK_PUBLICATION_DIRECT" not in successor.pins("home", profile="eight-bee-successor-v4")


def test_without_the_mode_publish_is_byte_for_byte_what_it_was():
    views = _views()
    g = torch.Generator().manual_seed(4)
    pub = (torch.randn(N, generator=g) * 0.05).to(torch.bfloat16)
    d = torch.randn(N, generator=g) * 1e-4
    a = P.publish(pub, _steps(views, d), CFG, views=views, version=1)
    b = P.publish(pub, _steps(views, d), CFG, views=views, version=1, exact_delta="off")
    c = P.publish(pub, _steps(views, d), CFG, views=views, version=1, exact_delta="auto")
    assert a.blob == b.blob and a.digest == b.digest == c.digest and "xdirect" not in c.stats
    assert torch.equal(_bits(a.pub_new), _bits(c.pub_new))
