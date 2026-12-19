"""Additive publication: a few large values in one block must not set the block's scale (review F1.2).

The update guards bound an offer's norm over the WHOLE fragment (and one element at 100.0); nothing bounds
one block of 4,096 or one coordinate against its neighbours. The additive format publishes one scale per
block, computed from the selected values of the block, so a learner inside its norm budget that puts its
energy on a few coordinates of one block sets that block's scale for everybody:

  form 1 (sign):     scale = mean |V| of the selected  -> one value of 0.5 beside 204 of 0.001 gives 3.43
                     times the honest scale; eight give 20.5 times; every honest value overshoots by that.
  form 2 (ternary):  the selected below half the mean wait -> all 204 honest values are dropped.
  form 4 (4-bit):    scale = max |V| / 7 -> all 204 honest values quantise to 0 and are dropped.

PART 1 (runs on every tree) records what the rule WITHOUT a defence does, with the digests of the blobs,
so a defence behind its own sealed parameter can be shown to leave runs without it unchanged.

PART 2 is the adversarial test a defence must pass. It is skipped while ``DEFENDED_KW`` is None: the rule
is built by the bandwidth lane (it owns pub_additive.py), which sets ``DEFENDED_KW`` to the keyword
arguments of ``PublicationAdditive`` that turn its rule on and nothing else in this file.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from mesh.runtime.trunk_syncer import pub_additive as A

# The ONE line the lane that builds the defence edits: the keyword arguments of PublicationAdditive that
# turn the outlier rule on (for example {"outlier_x8": 64}); None = this tree has no defence.
DEFENDED_KW: dict | None = {"outlier_x8": 32}

K = 205                       # values per block of the sealed 1,000-node profile
H = np.float32(0.001)         # an honest value of the block
SPIKE = np.float32(0.5)       # the reviewer's spike: 500 times an honest value
# An honest value may be published at most this many times its intended size (the bf16 step of the
# weight it lands on is about 3% of H here; the rest is headroom for the rule's own rounding).
OVERSHOOT = 1.25
UNDERSHOOT = 0.75


def _f32(bits: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(bits).view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _old() -> np.ndarray:
    return A.bf16_rne(np.full(4096, 0.01, dtype=np.float32))


def _block(n_spikes: int, spike: float = float(SPIKE), sign: float = 1.0) -> np.ndarray:
    v = np.zeros(4096, dtype=np.float32)
    v[:K] = H
    v[:n_spikes] = np.float32(spike * sign)
    return v


def _scale_of_block0(blob: bytes) -> float:
    _form, _numel, idx, _q, scale_bits, _sp, _sd = A.parse(blob)
    assert idx.size, "the block carries nothing"
    return float(_f32(scale_bits[:1])[0])


def _build(v: np.ndarray, form: int, kw: dict | None = None):
    old = _old()
    rule = A.PublicationAdditive(per_block=K, form=form, **(kw or {}))
    blob, new, info = A.build(old, v, rule)
    disp = _f32(new) - _f32(old)
    return blob, new, info, disp


# ---------------------------------------------------------------------------------------------------
# PART 1: the rule without a defence (the finding, reproduced; and the bytes that must not change)
# ---------------------------------------------------------------------------------------------------

BASE = {
    # (form, spikes): (sha256 of the blob, carried, scale of the block / honest value rounded to 2 places)
    (1, 0): ("813f09467b491864", 205, 1.0),
    (1, 1): ("79fc65301e67693e", 205, 3.43),
    (1, 8): ("0d764175b3804720", 205, 20.51),
    (1, 102): ("5348a768bc9da6f2", 205, 249.02),
    (2, 0): ("20a0e4e233d11a1e", 205, 1.0),
    (2, 1): ("78386bb1c347507d", 1, 500.0),
    (4, 0): ("8889ea706fc0d6b6", 205, 0.14),
    (4, 1): ("ea88986314dd239e", 1, 71.78),
}


@pytest.mark.parametrize("form,spikes", sorted(BASE))
def test_without_the_parameter_the_bytes_are_those_of_the_base_commit(form, spikes):
    digest, carried, ratio = BASE[(form, spikes)]
    blob, _new, info, _disp = _build(_block(spikes), form)
    assert hashlib.sha256(blob).hexdigest()[:16] == digest
    assert info["carried"] == carried
    assert round(_scale_of_block0(blob) / float(H), 2) == ratio


def test_reproduced_one_spike_inflates_the_sign_scale_and_drops_every_honest_value_of_the_other_forms():
    # form 1: the scale is 3.43 times the honest one; every honest value is published 3.4 times too large
    _blob, _new, _info, disp = _build(_block(1), 1)
    assert 3.3 < float(disp[1:K].mean() / H) < 3.5
    remainder = _block(1) - disp
    assert float(remainder[1:K].mean()) < -0.002            # the reviewer's own assertion
    # forms 2 and 4: only the spike is carried
    assert _build(_block(1), 2)[2]["carried"] == 1
    assert _build(_block(1), 4)[2]["carried"] == 1


def test_reproduced_the_inflation_is_not_bounded_by_anything_in_the_format():
    # the scale of form 1 is linear in the spike: 1 + (spike / honest - 1) / K. The per-offer guards allow
    # one element up to 100.0 and a whole-fragment norm of a few times the cohort's median; a coordinate
    # of 3.0 at a quarter of the cohort's weight (0.75 after the merge) beside honest values of 0.001:
    blob, _new, _info, _disp = _build(_block(1, spike=0.75), 1)
    assert 4.5 < _scale_of_block0(blob) / float(H) < 4.8
    blob, _new, _info, _disp = _build(_block(8, spike=0.75), 1)
    assert 29.0 < _scale_of_block0(blob) / float(H) < 31.0


# ---------------------------------------------------------------------------------------------------
# PART 2: what a defence must do
# ---------------------------------------------------------------------------------------------------

needs_defence = pytest.mark.skipif(DEFENDED_KW is None, reason="no outlier rule in this tree (DEFENDED_KW is None)")


def _assert_honest_values_are_published_at_their_size(v, disp, n_spikes, form):
    honest = disp[n_spikes:K] / H
    assert float(honest.max()) <= OVERSHOOT, f"form {form}: an honest value is published {float(honest.max()):.2f} times too large"
    assert float(honest.mean()) >= UNDERSHOOT, f"form {form}: the honest values publish {float(honest.mean()):.2f} of their size"
    remainder = (v - disp)[n_spikes:K]
    assert float(remainder.min()) >= -(OVERSHOOT - 1.0) * float(H), f"form {form}: an honest remainder is pushed negative"


@needs_defence
@pytest.mark.parametrize("form", [1, 2, 4])
@pytest.mark.parametrize("n_spikes", [1, 8, 51, 102])
@pytest.mark.parametrize("spike", [0.5, 0.75, 8.0, 100.0])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_spikes_on_under_half_of_the_selected_do_not_move_the_honest_values(form, n_spikes, spike, sign):
    """Up to 102 of the 205 selected values (anything under half) are spikes of 500 to 100,000 times the
    honest size, of either sign. The honest values are still carried and still published at their size."""
    v = _block(n_spikes, spike=spike, sign=sign)
    blob, new, info, disp = _build(v, form, DEFENDED_KW)
    assert info["carried"] >= K - 2, f"form {form}: honest values were dropped ({info['carried']} carried)"
    _assert_honest_values_are_published_at_their_size(v, disp, n_spikes, form)
    # the spike itself: never published beyond what was intended, never with the wrong sign
    sp = disp[:n_spikes]
    assert bool((np.sign(sp) == np.sign(np.float32(sign))).all())
    assert float(np.abs(sp).max()) <= spike * (1.0 + 2.0 ** -7)
    # the published state is still the pure function of the previous state and the bytes
    assert np.array_equal(A.apply_bits(_old(), blob).view(np.int16), new)
    assert A.build(_old(), v.copy(), A.PublicationAdditive(per_block=K, form=form, **DEFENDED_KW))[0] == blob


@needs_defence
@pytest.mark.parametrize("form", [1, 2, 4])
def test_spikes_hidden_among_the_unselected_do_not_crowd_the_honest_values_out(form):
    """The block has 4,096 values and 205 are selected by magnitude. 205 spikes take every selected place:
    the rule cannot publish the honest values this version, but it must not publish the spikes at a scale
    that is wrong for the block either, and the honest values must come through in the next versions (the
    spikes drain: their remainder does not sit in the block forever)."""
    old = _old()
    rule = A.PublicationAdditive(per_block=K, form=form, **DEFENDED_KW)
    d = np.zeros(4096, dtype=np.float32)
    d[:K] = H                                   # the honest change of every version
    attack = np.zeros(4096, dtype=np.float32)
    attack[1024:1024 + K] = SPIKE               # one offer's spikes, in version 1 only
    bits = old.copy()
    r = np.zeros(4096, dtype=np.float32)
    published_honest = np.zeros(K, dtype=np.float64)
    for version in range(1, 41):
        v = d + r + (attack if version == 1 else 0.0)
        _blob, new, _info = A.build(bits, v.astype(np.float32), rule)
        disp = _f32(new) - _f32(bits)
        r = (v - disp).astype(np.float32)
        bits = new.view(np.uint16).copy()
        published_honest += disp[:K]
        # no honest value is ever published far beyond what has been intended for it so far
        assert float(published_honest.max()) <= OVERSHOOT * float(H) * version + 2.0 ** -13
    # after 40 versions: the honest values have been published (at least three quarters of what was sent)
    assert float(published_honest.mean()) >= UNDERSHOOT * float(H) * 40
    # and the spikes have been published: under a tenth of a spike is left in the remainder
    assert float(np.abs(r[1024:1024 + K]).max()) <= 0.1 * float(SPIKE)


@needs_defence
def test_a_spike_repeated_every_version_does_not_accumulate_an_unbounded_remainder():
    """One coordinate receives a spike in every one of 20 versions. If the rule only clips the value for
    the scale and publishes the block's small step for it, 20 spikes sit in the remainder and take 10,000
    versions to leave: the remainder a home must carry (and a successor must rebuild) grows with the
    attack. The spike's own coordinate must be published (the format's exact side list) or bounded."""
    old = _old()
    rule = A.PublicationAdditive(per_block=K, form=1, **DEFENDED_KW)
    bits = old.copy()
    r = np.zeros(4096, dtype=np.float32)
    for version in range(1, 31):
        v = _block(1 if version <= 20 else 0) + r
        _blob, new, _info = A.build(bits, v.astype(np.float32), rule)
        disp = _f32(new) - _f32(bits)
        _assert_honest_values_are_published_at_their_size(v, disp, 1, 1)
        r = (v - disp).astype(np.float32)
        bits = new.view(np.uint16).copy()
    assert abs(float(r[0])) <= float(SPIKE), f"the spike's remainder after the attack ended: {float(r[0])}"


@needs_defence
def test_a_majority_of_spikes_is_the_stated_limit_and_is_still_deterministic():
    """With more than half of the selected values large, the large values ARE the block. No per-block rule
    can tell them from honest values; what must still hold: the bytes install to the state they were built
    for and nothing is published beyond its intended value."""
    v = _block(150)
    blob, new, _info, disp = _build(v, 1, DEFENDED_KW)
    assert np.array_equal(A.apply_bits(_old(), blob).view(np.int16), new)
    assert float(np.abs(disp[:150]).max()) <= float(SPIKE) * (1.0 + 2.0 ** -7)


@needs_defence
@pytest.mark.parametrize("form", [1, 2, 4])
def test_values_exactly_on_the_threshold_and_equal_magnitudes_are_decided_by_integers(form):
    """Many equal magnitudes (the median is one of many equal values) and values on exact powers of two
    around it: the same bytes from a copy of the input in a different memory layout, and the bytes install."""
    v = np.zeros(4096, dtype=np.float32)
    v[:100] = H
    v[100:150] = H * np.float32(2.0)
    for j, mult in enumerate((4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)):
        v[150 + j] = H * np.float32(mult)
        v[160 + j] = -H * np.float32(mult)
    rule = A.PublicationAdditive(per_block=K, form=form, **DEFENDED_KW)
    blob, new, _info = A.build(_old(), v, rule)
    again, new2, _info2 = A.build(_old(), np.asfortranarray(v[::-1])[::-1].copy(), rule)
    assert blob == again and np.array_equal(new, new2)
    assert np.array_equal(A.apply_bits(_old(), blob).view(np.int16), new)
    with pytest.raises(A.AdditiveError):
        A.parse(blob[:-1])


@needs_defence
@pytest.mark.parametrize("form", [1, 2, 4])
def test_an_honest_heavy_tailed_block_does_not_pay_for_the_rule(form):
    """A block of honest values with a long tail (log-normal, sigma 1: the top 5% span about 5 to 40 times
    the block's median). The rule must not treat the honest tail as an attack: it publishes at least nine
    tenths of the energy the rule without it publishes, in at most 1.25 times the bytes."""
    g = np.random.default_rng(20261218)
    v = (np.exp(g.standard_normal(4096)) * 1e-4 * np.where(g.random(4096) < 0.5, -1.0, 1.0)).astype(np.float32)

    def share(kw):
        blob, _new, _info, disp = _build(v, form, kw)
        vv = float(np.dot(v.astype(np.float64), v.astype(np.float64)))
        rr = v.astype(np.float64) - disp.astype(np.float64)
        return 1.0 - float(np.dot(rr, rr)) / vv, len(blob)

    base_share, base_bytes = share(None)
    got_share, got_bytes = share(DEFENDED_KW)
    assert got_share >= 0.9 * base_share, (got_share, base_share)
    assert got_bytes <= 1.25 * base_bytes, (got_bytes, base_bytes)
