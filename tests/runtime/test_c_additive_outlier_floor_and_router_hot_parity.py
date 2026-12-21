"""The additive publication's outlier rule, and the stand-alone checker's reading of a router version.

1. THE BYPASS. `outlier_x8` measures a block's outliers against the LOWER MEDIAN of its selected
   magnitudes, the value of the 103rd of 205 places. An update that puts 103 equal spikes into one block
   IS that median: nothing is an outlier, the spikes set the block's scale, and the 102 honest selected
   values are published at the spikes' magnitude (sign form) or not at all (ternary, four-bit). 103 spikes
   of 0.05 have an L2 norm of 0.51. Sealed `outlier_floor` (with `outlier_x8`) measures from the block's
   smallest selected magnitude instead: with one honest value selected every spike is an outlier.
   Without the new parameter every byte is what it was (pinned here, and by the lane's vector tests).

2. THE ROUTER. The stand-alone checker read a router version's additive rule without its hot-block
   parameters and rebuilt the version by the rule without them: an honest home of a run that seals
   `router_additive` with hot blocks was reported.
"""
from __future__ import annotations

import numpy as np
import pytest

from mesh.control import publication_additive_rule as R
from mesh.runtime.trunk_syncer import pub_additive as A
from scripts import trunk_independent_oracle as KIT

HONEST, SPIKE = np.float32(0.001), np.float32(0.05)


def _old(n=4096):
    old_u = A.bf16_rne(np.full(n, 0.01, dtype=np.float32))
    return old_u, (old_u.astype(np.uint32) << 16).view(np.float32)


def _disp(new_bits, old_f):
    return (new_bits.view(np.uint16).astype(np.uint32) << 16).view(np.float32) - old_f


def _block(spikes: int, honest: int = 205):
    v = np.zeros(4096, dtype=np.float32)
    v[:honest] = HONEST
    v[:spikes] = SPIKE
    return v


def test_without_the_parameter_the_rule_is_what_it_was_and_103_spikes_pass_it():
    old_u, old_f = _old()
    v = _block(103)
    _b, new, info = A.build(old_u, v, A.PublicationAdditive(per_block=205, form=1, outlier_x8=32))
    assert info["outliers"] == 0                                           # the bypass, as the review found it
    assert float(np.mean((v - _disp(new, old_f))[103:205])) < -0.02        # honest values published 20 times too far
    for form in (2, 4):
        assert A.build(old_u, v, A.PublicationAdditive(per_block=205, form=form, outlier_x8=32))[2]["carried"] == 103
    # one spike was and is an outlier
    assert A.build(old_u, _block(1), A.PublicationAdditive(per_block=205, form=1, outlier_x8=32))[2]["outliers"] == 1


@pytest.mark.parametrize("spikes", [1, 102, 103, 150, 204])
def test_sealed_every_spike_is_an_outlier_and_the_honest_values_keep_their_scale(spikes):
    old_u, old_f = _old()
    v = _block(spikes)
    for form in (1, 2, 4):
        rule = A.PublicationAdditive(per_block=205, form=form, outlier_x8=32, outlier_floor=1)
        _b, new, info = A.build(old_u, v, rule)
        assert info["outliers"] == spikes and info["carried"] == 205, (form, info)
        left = (v - _disp(new, old_f))
        # every spike is published exactly (direct rounding: within half a bf16 step of the weight)
        assert float(np.max(np.abs(left[:spikes]))) < 1e-4
        # every honest selected value is published at its own magnitude: what is left of it is under one step
        assert float(np.max(np.abs(left[spikes:205]))) < 1e-4, (form, float(np.max(np.abs(left[spikes:205]))))


def test_sealed_a_block_whose_every_selected_place_is_a_spike_publishes_no_other_value_wrongly():
    old_u, old_f = _old()
    v = np.zeros(4096, dtype=np.float32)
    v[:205] = SPIKE
    v[205:410] = HONEST
    for form in (1, 2, 4):
        _b, new, info = A.build(old_u, v, A.PublicationAdditive(per_block=205, form=form, outlier_x8=32, outlier_floor=1))
        d = _disp(new, old_f)
        assert not d[205:].any()                              # the others wait in the remainder: none moved
        # the spikes share one scale, their own: each is published within two bf16 steps of the weight (2.4e-4 each)
        assert float(np.max(np.abs((v - d)[:205]))) < 5e-4


def test_the_parameter_is_sealed_with_the_outlier_multiple_and_has_one_spelling():
    rule = R.validate_sealed({"v": 1, "per_block": 205, "value_bits": 1, "outlier_x8": 32, "outlier_floor": 1})
    assert rule.outlier_floor == 1 and rule.mode.endswith(":32:0:0:0:0:1") and R.parse_mode(rule.mode) == rule
    assert rule.to_sealed() == {"v": 1, "per_block": 205, "value_bits": 1, "outlier_x8": 32, "outlier_floor": 1}
    assert rule.stats()["xadd_outlier_floor"] == 1.0
    assert R.mode_of_record_stats({f"pub.{k}": v for k, v in rule.stats().items()}) == rule.mode
    hot = R.PublicationAdditive(205, 2, outlier_x8=32, hot_x8=32, hot_per_block=819, outlier_floor=1)
    assert R.parse_mode(hot.mode) == hot and hot.mode.endswith(":32:0:0:32:819:1")
    for bad in ({"outlier_floor": 1}, {"outlier_x8": 32, "outlier_floor": 0}, {"outlier_x8": 32, "outlier_floor": True},
                {"outlier_x8": 32, "outlier_floor": 2}):
        with pytest.raises(R.AdditiveError):
            R.validate_sealed({"v": 1, "per_block": 205, "value_bits": 1, **bad})
    with pytest.raises(R.AdditiveError):
        R.parse_mode(rule.mode[:-1] + "0")                    # eight parts with the parameter off is not a spelling
    # nothing of an existing rule changed
    plain = R.PublicationAdditive(205, 1, outlier_x8=32)
    assert plain.mode.endswith(":205:1:32:0:0") and "xadd_outlier_floor" not in plain.stats() and "outlier_floor" not in plain.to_sealed()


def _vector(seed: int, n: int = 6 * 4096 + 777):
    rng = np.random.default_rng(seed)
    old_f = (rng.standard_normal(n) * 0.05).astype(np.float32)
    v = (rng.standard_normal(n) * 0.0008).astype(np.float32)
    v[4096:2 * 4096] *= np.float32(12.0)                      # a block of large values (hot)
    v[rng.integers(0, n, 160)] *= np.float32(60.0)            # spikes, some of them many in one block
    v[2 * 4096:2 * 4096 + 120] = np.float32(0.04)
    old_u = A.bf16_rne(old_f)
    return old_u, (old_u.astype(np.uint32) << 16).view(np.float32), v


def _checker(old_u, old32, v, stats, of_record):
    rule_t = of_record(stats)
    new_f, new_raw, res = KIT._independent_additive_publication(old32, old_u.astype("<u2").tobytes(), v, rule_t, step=v, carry=None)
    return np.frombuffer(new_raw, dtype="<u2"), rule_t


@pytest.mark.parametrize("form", [1, 2, 4])
@pytest.mark.parametrize("hot", [False, True])
def test_home_and_checker_publish_the_same_bits_with_the_parameter(form, hot):
    for seed in (1, 2, 3):
        old_u, old32, v = _vector(seed)
        rule = A.PublicationAdditive(per_block=205, form=form, outlier_x8=32, outlier_floor=1,
                                     **({"hot_x8": 32, "hot_per_block": 819} if hot else {}))
        _blob, new, info = A.build(old_u, v, rule)
        got, rule_t = _checker(old_u, old32, v, {f"pub.{k}": val for k, val in rule.stats().items()}, KIT._independent_additive_of_record)
        assert len(rule_t) == 8 and rule_t[7] == 1
        assert np.array_equal(got, new.view(np.uint16)), (form, hot, seed, info)
        assert info["outliers"] > 0
        # and the simulator's checker reads the same rule from the record
        from mesh.participant.backends.synthetic.independent_oracle import _additive_of_record
        assert _additive_of_record({f"pub.{k}": val for k, val in rule.stats().items()}) == rule_t


@pytest.mark.parametrize("floor", [0, 1])
def test_the_checker_rebuilds_a_router_version_with_its_hot_blocks(floor):
    """The statistics are the ones the router home writes (`router_avg.` before every name of the rule)."""
    old_u, old32, v = _vector(7)
    rule = A.PublicationAdditive(per_block=205, form=2, outlier_x8=32, hot_x8=32, hot_per_block=819, outlier_floor=floor)
    _blob, new, info = A.build(old_u, v, rule)
    assert info["hot_blocks"] >= 1
    stats = {"pub.router_avg.xadd": 1.0, **{f"pub.router_avg.{k}": val for k, val in rule.stats().items()}}
    got, rule_t = _checker(old_u, old32, v, stats, KIT._independent_router_additive_of_record)
    assert rule_t[5:7] == (32, 819)
    assert np.array_equal(got, new.view(np.uint16))
    # the rule without the hot blocks, as this checker read it before, gives another state
    wrong, _t = _checker(old_u, old32, v, stats, lambda _s: rule_t[:5])
    assert not np.array_equal(wrong, new.view(np.uint16))
    # a router record of a run that seals neither reads as before
    plain = A.PublicationAdditive(per_block=205, form=1)
    assert KIT._independent_router_additive_of_record(
        {"pub.router_avg.xadd": 1.0, **{f"pub.router_avg.{k}": val for k, val in plain.stats().items()}}) == (205, 1, 0, 0, 0)
