"""The export of a fragment's live guard windows (sealed ``legacy_trunk_home.guard_windows_live_only``) reads
the validator's pending windows while another fragment's commit may add one.

``TrunkUpdateGuard.record_commit`` enters a window (``observe_sketch_submission``) without the guard's lock,
and under ``parallel_fragment_close`` two fragments of one home close on two threads: the commit of one and
the checkpoint description of the other run side by side. Before the key the export took the list in one
step (``list(self._pending.items())``); the live-only export filters key by key, and a window added between
two keys ended it with ``RuntimeError: dictionary changed size during iteration`` (the fragment's close
with it). Here the addition is made at exactly that point, without a second thread: the key parser, which
both loops call for every key, adds a window of another fragment when it is first called.
"""
from __future__ import annotations

import numpy as np

from mesh.control import update_guards as UG
from mesh.guards import math_validation as MV


def _validator() -> MV.RedundantAssignmentValidator:
    policy = UG.UpdateGuardsPolicy(math_validation_mode="redundant_assignment", redundant_assign_rate=0.05)
    return MV.RedundantAssignmentValidator(policy, secret_seed=b"s" * 32)


def _key(fragment: int, version: int, n: int = 0) -> str:
    return f"win:{n:032x}:f{fragment}:trunk:v{version}"


def _fill(val: MV.RedundantAssignmentValidator) -> None:
    for v in range(1, 9):
        val.observe_sketch_submission(grant_id=_key(3, v, v), identity=f"id{v}", sketch=np.full(8, float(v), dtype=np.float32), round_id=v)


def _adding_parser(val: MV.RedundantAssignmentValidator, monkeypatch) -> None:
    real = MV._window_key_parts
    state = {"done": False}

    def parts(key):
        if not state["done"]:
            state["done"] = True
            # another fragment's commit, between two keys of this loop
            val.observe_sketch_submission(grant_id=_key(5, 99, 99), identity="other", sketch=np.ones(8, dtype=np.float32), round_id=99)
        return real(key)

    monkeypatch.setattr(MV, "_window_key_parts", parts)


def test_forgetting_passed_windows_survives_a_window_added_meanwhile(monkeypatch):
    val = _validator()
    _fill(val)
    _adding_parser(val, monkeypatch)
    assert val.forget_committed_windows(3, 4) == 4
    assert sorted(val._pending) == sorted([_key(3, v, v) for v in range(5, 9)] + [_key(5, 99, 99)])


def test_the_live_only_description_survives_a_window_added_meanwhile(monkeypatch):
    val = _validator()
    _fill(val)
    _adding_parser(val, monkeypatch)
    state = val.to_state_dict(fragment_id=3, committed_version=4, live_only=True)
    assert sorted(state["pending"]) == sorted(_key(3, v, v) for v in range(5, 9))
    assert _key(5, 99, 99) in val._pending          # the other fragment's window is not lost, only not written here
