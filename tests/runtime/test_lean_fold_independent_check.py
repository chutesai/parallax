"""The independent fold check against an owner that folds with the sealed lean fold.

``tests/runtime/test_expert_owner_host_check.py`` runs the kit's real owner and recomputes its folds from
the learners' signed rows with code that imports nothing of the kit.  Here the same owner has the lean fold
installed (one-pass merge, lean requantization, no diagnostics: ``MESH_EVL_OWNER_HOST_FOLD_LEAN``) and the
same check must be exact, and must still catch an owner that folds something else than it journalled.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from mesh.runtime import expert_owner_host_merge as merge

_spec = importlib.util.spec_from_file_location(
    "owner_host_check_harness", Path(__file__).with_name("test_expert_owner_host_check.py"))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


@pytest.fixture
def lean_owner(monkeypatch):
    made = []
    plain_init = C._Owner.__init__

    def init(self, mp, *, lie: str = ""):
        plain_init(self, mp, lie=lie)
        merge.install(self.bridge.coordinator, lean=True)
        made.append(self)

    monkeypatch.setattr(C._Owner, "__init__", init)
    return made


def test_the_independent_check_is_exact_for_a_lean_owner(monkeypatch, lean_owner):
    rep, *_ = C._run(monkeypatch)
    assert rep.exact, rep.divergences
    assert rep.folds_recomputed == 2 and rep.rows_folded == 8 and rep.parameters_changed > 0
    counters = lean_owner[0].bridge.coordinator._lean_fold_counters
    assert counters.get("requantized_lean", 0) == 2, counters          # both folds took the lean path
    assert counters.get("projections_summed_once", 0) + counters.get("projections_summed_again", 0) == 4, counters


@pytest.mark.parametrize("lie", ["drop_one", "scale_one", "swap_two"])
def test_a_lean_owner_that_folds_something_else_is_caught(monkeypatch, lean_owner, lie):
    rep, *_ = C._run(monkeypatch, lie=lie)
    assert not rep.exact
