"""Sealed `publication_additive.outlier_floor` through a REAL home: the home publishes with it, every
record names the whole rule, both independent checkers rebuild every version and the remainder bit for
bit, and a successor's replay rebuilds the state. (The rule itself and the bypass it closes:
tests/runtime/test_c_additive_outlier_floor_and_router_hot_parity.py.)"""
from __future__ import annotations

import numpy as np
import pytest

from mesh.runtime.trunk_syncer import pub_additive as A
from tests.sim.test_r2_merged_additive import _home_run, _replay, _stat

RULES = {
    "floor": {"v": 1, "per_block": 8, "value_bits": 1, "outlier_x8": 12, "outlier_floor": 1},
    "floor_cap_hot": {"v": 1, "per_block": 8, "value_bits": 2, "outlier_x8": 12, "outlier_floor": 1, "remainder_cap_x8": 24,
                      "remainder_keep_x256": 240, "hot_x8": 9, "hot_per_block": 24},
}


@pytest.fixture(scope="module", params=sorted(RULES))
def run(request, tmp_path_factory):
    return request.param, _home_run(tmp_path_factory.mktemp(request.param), RULES[request.param], None, rounds=8)


def test_every_record_names_the_rule_and_outliers_were_published(run):
    name, sc = run
    rule = A.validate_sealed(RULES[name])
    recs = [r for f in sc.fids for r in sc.records[f]]
    assert recs and all(r.kind == "UPDATE" for r in recs)
    for r in recs:
        assert A.mode_of_record_stats(r.stats) == rule.mode and float(r.stats["pub.xadd_outlier_floor"]) == 1.0
    assert sum(_stat(sc, "xadd_outliers")) > 0


@pytest.mark.parametrize("which", ["simulator", "kit"])
def test_both_checkers_rebuild_every_version_and_the_remainder(run, which):
    _name, sc = run
    rep, state = sc.check(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual[:300]) for d in rep.divergences][:4]
    assert sc.state_differences(state) == []
    for fid, st in sc.states.items():
        assert np.asarray(state[fid]["residual"], dtype=np.float32).tobytes() == \
            st.publication_residual.detach().cpu().numpy().astype(np.float32).tobytes()


def test_a_successors_replay_rebuilds_the_state(run):
    _name, sc = run
    for fid in sc.fids:
        st = _replay(sc, fid)
        assert st.version == sc.states[fid].version and st.digest == sc.states[fid].digest
