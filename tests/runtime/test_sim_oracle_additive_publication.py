"""The simulator's exactness checker replays a version published as a sparse additive update.

The simulator's end check (mesh/sim/runner.py, the settling driver's ``d_oracle_exact``) replays every
committed record with ``mesh/participant/backends/synthetic/independent_oracle.py``. Before this change
that checker knew one way to publish (4-bit blocks): with ``legacy_trunk_home.publication_additive``
sealed, every record's digest differed from its replay. A record names the rule in its statistics
(``pub.xadd``, ``pub.xadd_per_block``, ``pub.xadd_form``); the checker now follows it.

The reference here is the home's own code (``pub_additive.build`` and ``apply_bits``): the checker's
published bytes and carried remainder must equal what the home publishes and keeps.
"""
from __future__ import annotations

import numpy as np
import pytest

from mesh.participant.backends.synthetic import independent_oracle as IO
from mesh.participant.backends.synthetic.layout import KeySlice, SyntheticFragmentLayout
from mesh.runtime.trunk_syncer import pub_additive

NUMEL = 3 * 4096 + 517          # three whole blocks and a short one


def _machine(seed: int):
    rng = np.random.default_rng(seed)
    layout = SyntheticFragmentLayout(
        fragment_id=3, numel=NUMEL,
        keys=(KeySlice(key="blocks.0.w", offset=0, numel=NUMEL, shape=(NUMEL,), cls="rda"),))
    pub = rng.standard_normal(NUMEL).astype(np.float32) * np.float32(0.05)
    _f32, raw = IO._f32_round_bf16_f32(pub)
    machine = IO._IndependentFragmentMachine(layout=layout, pub_raw=raw, policy=IO.IndependentPolicy())
    # what the outer step hands to publication in a version with no admitted offer: the carried remainder
    machine.residual = (rng.standard_normal(NUMEL) * 1e-3).astype(np.float32)
    machine.residual[rng.random(NUMEL) < 0.3] = 0.0
    return machine


def test_a_record_names_the_rule_in_its_statistics():
    assert IO._additive_of_record({"pub.xadd": 1.0, "pub.xadd_per_block": 205.0, "pub.xadd_form": 1.0}) == (205, 1)
    for stats in (None, {}, {"pub.xadd": 0.0}, {"pub.xdelta": 1.0, "pub.bytes": 9.0}):
        assert IO._additive_of_record(stats) is None


@pytest.mark.parametrize("per_block,form", [(205, 1), (128, 2), (64, 4)])
def test_the_replay_of_an_additive_version_gives_the_homes_bytes_and_remainder(per_block, form):
    machine = _machine(per_block + form)
    old_bits = np.frombuffer(machine.pub_raw, dtype="<u2").copy()
    for _version in (1, 2, 3):
        values = machine.residual.copy()
        _blob, want_bits, _counts = pub_additive.build(old_bits, values, pub_additive.PublicationAdditive(per_block, form))
        want_bits = np.asarray(want_bits).view(np.uint16)
        machine.step_regular(version=_version, contributors=[], w_full=1.0, min_cohort_eff=1, additive=(per_block, form))
        assert machine.pub_raw == want_bits.astype("<u2").tobytes()
        want_disp = IO._bf16_bytes_to_f32(machine.pub_raw) - IO._bf16_bytes_to_f32(old_bits.astype("<u2").tobytes())
        assert np.array_equal(machine.residual, (values - want_disp).astype(np.float32))
        assert int(np.count_nonzero(want_bits != old_bits)) > 0          # the version moved something
        old_bits = want_bits.copy()


def test_without_the_rule_the_replay_is_the_four_bit_publication_as_before():
    a, b = _machine(7), _machine(7)
    a.step_regular(version=1, contributors=[], w_full=1.0, min_cohort_eff=1)
    b.step_regular(version=1, contributors=[], w_full=1.0, min_cohort_eff=1, additive=None)
    assert a.pub_raw == b.pub_raw and a.digest == b.digest
    c = _machine(7)
    c.step_regular(version=1, contributors=[], w_full=1.0, min_cohort_eff=1, additive=(205, 1))
    assert c.pub_raw != a.pub_raw


def test_the_replay_follows_the_bounded_remainder_parameters():
    """an internal lane: outliers published exactly and the remainder cap, in the checker's own arithmetic, against the
    home's ``build`` and ``cap_remainder``. A version with no admitted offer has a zero step: the remainder
    may then keep at most the sealed share of its norm (keep 128/256 here), version after version."""
    from mesh.runtime.trunk_syncer.merge import f64_norm
    rule = pub_additive.PublicationAdditive(64, 1, outlier_x8=24, remainder_cap_x8=8, remainder_keep_x256=128)
    assert IO._additive_of_record({"pub.xadd": 1.0, "pub.xadd_per_block": 64.0, "pub.xadd_form": 1.0, "pub.xadd_outlier_x8": 24.0,
                                   "pub.xadd_cap_x8": 8.0, "pub.xadd_keep_x256": 128.0}) == (64, 1, 24, 8, 128)
    machine = _machine(11)
    machine.residual[::97] *= np.float32(40.0)                       # outliers in every block
    old_bits = np.frombuffer(machine.pub_raw, dtype="<u2").copy()
    bound = 0
    for _version in (1, 2, 3, 4):
        values = machine.residual.copy()
        _blob, want_bits, info = pub_additive.build(old_bits, values, rule)
        want_bits = np.asarray(want_bits).view(np.uint16)
        want_disp = IO._bf16_bytes_to_f32(want_bits.astype("<u2").tobytes()) - IO._bf16_bytes_to_f32(old_bits.astype("<u2").tobytes())
        want_res, cap = pub_additive.cap_remainder((values - want_disp).astype(np.float32), f64_norm(values), 0.0, rule)
        bound += cap["xadd_cap_scale"] < 1.0
        machine.step_regular(version=_version, contributors=[], w_full=1.0, min_cohort_eff=1, additive=(64, 1, 24, 8, 128))
        assert machine.pub_raw == want_bits.astype("<u2").tobytes()
        assert np.array_equal(machine.residual, want_res)
        assert f64_norm(machine.residual) <= (1 + 2.0 ** -20) * 0.5 * f64_norm(values)
        assert info["outliers"] > 0 or _version > 1
        old_bits = want_bits.copy()
    assert bound >= 3
