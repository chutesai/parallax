"""A slot's takeover (checkpoint, journal replay, first folds of the new holder) under the sealed fixed-order
fold arithmetic.

The expert lane's own takeover and checkpoint tests (real `SlotWorker` objects in process) are run again
with the expert profile sealing the lean fold alone and the lean fold with `MESH_EVL_OWNER_HOST_FOLD_ARITH`:
a holder restored from a checkpoint, or rebuilding from the journal, must fold exactly as the holder it
replaced under each of them.
"""
from __future__ import annotations

import pytest

import tests.runtime.test_expert_owner_host_checkpoint as CK
import tests.runtime.test_expert_owner_host_slot_worker as SW
import tests.runtime.test_expert_owner_host_takeover_fold_equal as TF

PROFILES = {
    "lean": {"MESH_EVL_OWNER_HOST_FOLD_LEAN": "1"},
    "lean_and_fixed_order": {"MESH_EVL_OWNER_HOST_FOLD_LEAN": "1", "MESH_EVL_OWNER_HOST_FOLD_ARITH": "1"},
}


@pytest.fixture(params=sorted(PROFILES))
def sealed(request, monkeypatch):
    extra = PROFILES[request.param]
    for mod in (CK, SW):
        real = mod.scale_1k_expert_lane_config

        def profile(*a, _real=real, **kw):
            cfg = _real(*a, **kw)
            cfg["env"].update(extra)
            return cfg

        monkeypatch.setattr(mod, "scale_1k_expert_lane_config", profile)
    return request.param


def _folds_went_through_the_lean_path(worker) -> bool:
    counters = getattr(worker.bridge.coordinator, "_lean_fold_counters", None) or {}
    return int(counters.get("requantized_lean", 0)) > 0


def test_first_fold_after_takeover_equals_the_fold_without_one(tmp_path, monkeypatch, sealed):
    TF.test_first_fold_after_takeover_equals_the_fold_without_one(tmp_path, monkeypatch)


def test_a_new_holder_starts_from_the_checkpoint_and_replays_only_what_follows(tmp_path, monkeypatch, sealed):
    CK.test_a_new_holder_starts_from_the_checkpoint_and_replays_only_what_follows(tmp_path, monkeypatch)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_restored_holder_folds_like_one_that_never_lost_the_slot(tmp_path, monkeypatch, sealed, seed):
    CK.test_a_restored_holder_folds_like_one_that_never_lost_the_slot_with_absent_and_lagging_learners(tmp_path, monkeypatch, seed)


def test_a_checkpoint_takes_the_settled_experts_and_the_rest_is_replayed(tmp_path, monkeypatch, sealed):
    CK.test_a_checkpoint_takes_the_experts_that_have_settled_and_the_rest_is_replayed(tmp_path, monkeypatch)


def test_the_profile_reaches_the_worker(tmp_path, monkeypatch, sealed):
    w = SW._worker(tmp_path, monkeypatch)
    assert w.fold_lean is True
    assert w.fold_arithmetic == (1 if sealed == "lean_and_fixed_order" else 0)
