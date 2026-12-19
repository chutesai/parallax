"""The sealed lean fold of an owner slot changes no bit of any expert version.

``MESH_EVL_OWNER_HOST_FOLD_LEAN=1`` in the expert profile's map: every
contributor's product is built once instead of twice unless a contributor is
clipped, and the fold's diagnostics are not computed.  The one-pass merge is
compared with the kit's own merge on the same inputs; then two real slot
workers, one plain and one lean, fold the same evidence.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_host_merge as SM
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config
from tests.runtime.test_expert_owner_host_check import _Owner
from tests.runtime.test_expert_owner_host_merge import _bits, _inputs


@pytest.mark.parametrize("chunk", [32, 16, 8])
def test_one_pass_merge_equals_the_kit_merge_bit_for_bit(monkeypatch, chunk):
    owner = _Owner(monkeypatch)
    try:
        co = owner.bridge.coordinator
        kit = co._merge_dense_clients_chunked
        cases = 0
        counters: dict = {}
        for n in (1, 2, 3, 4, 5, 15, 16, 17, 18, 22, 31, 32, 33, 40, 48, 49, 64, 70):
            for anchors in (False, True):
                for outlier in (False, True):
                    fp, ap, w = _inputs(n, 64, 32, 4, 1000 * n + 10 * anchors + outlier, anchors=anchors, outlier=outlier)
                    kw = dict(chunk=chunk, stats={}, collect_diagnostics=False, clip_multiplicity=None,
                              clip_multiplier=None, owner_dense=None)
                    clip_a: list = []
                    clip_b: list = []
                    before = (co.robust_merge_clipped, co.robust_merge_considered)
                    want, _ = kit(owner.runtime, fp, ap, w, clip_scales_out=clip_a, **kw)
                    kit_counts = (co.robust_merge_clipped - before[0], co.robust_merge_considered - before[1])
                    before = (co.robust_merge_clipped, co.robust_merge_considered)
                    again_before = counters.get("projections_summed_again", 0)
                    got, _ = SM.one_pass_merge(co, kit, owner.runtime, fp, ap, w, clip_scales_out=clip_b,
                                               counters=counters, **kw)
                    # the kit's clip counters move as they do for the kit's merge: the factors are asked for once
                    assert (co.robust_merge_clipped - before[0], co.robust_merge_considered - before[1]) == kit_counts
                    for p, (x, y) in enumerate(zip(want, got, strict=True)):
                        diff = int((_bits(x) != _bits(y)).sum())
                        assert diff == 0, f"n={n} chunk={chunk} anchors={anchors} outlier={outlier} projection {p}: {diff} values differ"
                    assert len(clip_a) == len(clip_b)
                    for x, y in zip(clip_a, clip_b, strict=True):
                        assert (x is None) == (y is None)
                        if x is not None:
                            assert np.array_equal(_bits(x), _bits(y))
                    clipped = any(x is not None and float(x.min()) < 1.0 for x in clip_a)
                    if outlier and n >= 4:
                        assert clipped                                    # the clip really acted
                    # a projection is summed again exactly when one of its contributors is clipped
                    summed_again = counters.get("projections_summed_again", 0) - again_before
                    assert summed_again == sum(1 for x in clip_a if x is not None and float(x.min()) < 1.0)
                    cases += 1
        assert cases == 72
        assert counters["projections_summed_once"] > 0 and counters["projections_summed_again"] > 0
    finally:
        owner.controller.close()


def test_a_clip_factor_that_is_not_a_number_is_not_taken_for_one(monkeypatch):
    """The test for "nobody is clipped" must be equality with 1.0: a factor that is not a number
    compares unequal and the projection is summed again with the factors, as the kit does."""
    owner = _Owner(monkeypatch)
    try:
        co = owner.bridge.coordinator
        kit = co._merge_dense_clients_chunked
        fp, ap, w = _inputs(6, 64, 32, 4, 4242, anchors=True, outlier=False)
        real = co._clip_client_scales

        def poisoned(norms, participating, **kw):
            out = real(norms, participating, **kw)
            out[0] = out[0].clone()
            out[0][2] = float("nan")
            return out

        monkeypatch.setattr(co, "_clip_client_scales", poisoned)
        kw = dict(chunk=16, stats={}, collect_diagnostics=False, clip_multiplicity=None, clip_multiplier=None,
                  owner_dense=None)
        want, _ = kit(owner.runtime, fp, ap, w, **kw)
        counters: dict = {}
        got, _ = SM.one_pass_merge(co, kit, owner.runtime, fp, ap, w, counters=counters, **kw)
        assert counters.get("projections_summed_again") == 1
        for x, y in zip(want, got, strict=True):
            assert np.array_equal(_bits(x), _bits(y))
        assert bool(torch.isnan(got[0]).any())
    finally:
        owner.controller.close()


SLOTS, SLOT, WIRE_EXPERT = 2, 1, 5


def _worker(tmp_path: Path, monkeypatch, *, name: str, merge: str, lean: bool) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "18"
    if lean:
        cfg["env"][SM.SEALED_FOLD_LEAN] = "1"
    ro = {"run_id": "cd" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=1, state_dir=str(tmp_path / name / "state"), work_dir=str(tmp_path / name / "work"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / name / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
        checkpoint_every_folds=0, checkpoint_every_s=0.0, journal_history="keep", merge=merge,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def test_a_lean_slot_worker_and_a_kit_slot_worker_make_the_same_versions(tmp_path: Path, monkeypatch):
    a = _worker(tmp_path, monkeypatch, name="kit", merge="kit", lean=False)
    b = _worker(tmp_path, monkeypatch, name="lean", merge="stream", lean=True)
    try:
        assert b.fold_lean and not a.fold_lean
        width = 2 * a.shape["rank"] * (a.shape["inter"] + a.shape["d_in"])
        for version in range(4):
            st = a._state(0, WIRE_EXPERT)
            assert st.checksum == b._state(0, WIRE_EXPERT).checksum
            for n in range(22):                           # more than one block of 16
                common = torch.Generator().manual_seed(500 + version)
                own = torch.Generator().manual_seed(n * 31 + version)
                # versions 0 and 1: nobody is clipped (every product built once); versions 2 and 3: one
                # contributor far outside the cohort (clipped: its projections are summed again).  The
                # outlier comes last because a row is taken against its sender's previous row.
                scale = 14.0 if (n == 3 and version >= 2) else 1.0
                vec = ((torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2) * scale).to(torch.bfloat16)
                art = encode_federated_head_evidence(
                    vec, run_id=a.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), composer_id=20_000 + n,
                    base_version=version, base_checksum=st.checksum, snapshot_sequence=version + 1, source_step=version + 1,
                    assignment_count=100 + n, total_assignment_count=100 + n, codec=a.policy.evidence_codec,
                    semantics=a.policy.evidence_semantics, adapter_scaling="rslora",
                ).artifact
                for w in (a, b):
                    assert "admitted" in str(EOH._ControllerView(w).receive_evidence(20_000 + n, art)).lower()
            for w in (a, b):
                w.step += 1
                seen, bumped, dl = len(w.folds), time.monotonic(), time.monotonic() + 30
                while time.monotonic() < dl and int(w._state(0, WIRE_EXPERT, checksum=False).base_version) <= version:
                    if len(w.folds) > seen or time.monotonic() - bumped >= 0.3:
                        seen, bumped = len(w.folds), time.monotonic()
                        w.step += 1
                    w._drive()
                    time.sleep(0.005)
                assert int(w._state(0, WIRE_EXPERT).base_version) == version + 1
                assert len(w.folds[-1]["contributors"]) == 22
        sa, sb = a._state(0, WIRE_EXPERT), b._state(0, WIRE_EXPERT)
        assert sa.checksum == sb.checksum and torch.equal(sa.codes, sb.codes)
        j = (WIRE_EXPERT - SLOT) // SLOTS
        for name in ("masters_up", "masters_dn"):
            x, y = getattr(a.runtimes[0].state, name)[j], getattr(b.runtimes[0].state, name)[j]
            assert np.array_equal(_bits(x), _bits(y)), name
        # the kit's own function is back in place after every lean requantization
        import mesh.model.federated_relora as kit

        assert kit._ternary_flip_classes is not SM._no_flip_classes
        counters = b.bridge.coordinator._lean_fold_counters
        assert counters.get("projections_summed_once", 0) > 0, counters
        assert counters.get("projections_summed_again", 0) > 0, counters
        # the clip counters of the two workers agree: the lean fold asks for the factors once per fold
        assert a.bridge.coordinator.robust_merge_clipped == b.bridge.coordinator.robust_merge_clipped > 0
        assert a.bridge.coordinator.robust_merge_considered == b.bridge.coordinator.robust_merge_considered
    finally:
        for w in (a, b):
            w.controller.close()
            w.journal.close()


def test_without_the_sealed_key_nothing_of_the_lean_fold_is_installed(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, name="plain", merge="stream", lean=False)
    try:
        co = w.bridge.coordinator
        assert not w.fold_lean
        assert co._aggregate_owner_deltas.__func__ is type(co)._aggregate_owner_deltas
        assert co._requantize_item.__func__ is type(co)._requantize_item
        assert co._lean_fold_counters == {}
    finally:
        w.controller.close()
        w.journal.close()
    k = _worker(tmp_path, monkeypatch, name="plain_kit", merge="kit", lean=False)
    try:
        assert not hasattr(k.bridge.coordinator, "_streaming_merge_original")
    finally:
        k.controller.close()
        k.journal.close()
