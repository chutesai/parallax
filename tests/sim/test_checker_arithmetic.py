"""The independent checker's own arithmetic against the trunk home's, value by value (label an internal lane).

Two places where the checker computed a number the home also computes, by another route, and got other
last bits. Neither is a guard decision; both feed what is folded.

1. The norm of a sent packet. The home sums the squares of EVERY decoded entry, explicit zeros included, in
   the fixed pairwise order; the checker dropped the zero entries before summing, which moves the pairwise
   blocks: the same values, other last bits in some packets. The norm is the clip scale's denominator, the
   direction weight (w / norm) and the radial mean.
2. The search for the new-identity ramp positions (`_guard_explain_weights`): each identity's count of
   earlier accepted rounds lives in the home's own state, so the checker finds counts inside the bounds the
   record chain gives that reproduce the recorded weights. The search failed when the cap on all new
   identities binds over mixed ramp positions while an established identity sits at the per-identity cap.
   The weights below are produced by the guards' own functions.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from mesh.control.update_guards import public_v1_policy
from mesh.guards.intake import cap_cohort_weight_shares, cap_young_cohort_weight_share
from mesh.participant.backends.synthetic import independent_oracle as O
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.trunk_syncer import merge as M
from ops.a1 import genesis_manifest as gm
from scripts import trunk_independent_oracle as KIT

RUN_ID = "check-arithmetic"
TOKENS = 24 * 4096
DECODERS = {"simulator": O._decode_csrc_to_sparse_coords, "kit": KIT._decode_csrc_to_sparse_coords}
NORMS = {"simulator": O._f64_norm, "kit": KIT._f64_norm}


@pytest.fixture(scope="module")
def genesis(tmp_path_factory):
    d = tmp_path_factory.mktemp("genesis")
    write_synthetic_genesis(d, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=RUN_ID, run_epoch=0, n_fragments=2,
                            H=24, router_family=False, seed=42)
    layouts, _digests, _man = load_layouts_from_genesis(d)
    manifest = gm.load_manifest(d)
    return d, layouts, manifest


@pytest.mark.parametrize("which", ["simulator", "kit"])
def test_the_norm_of_a_sent_packet_is_the_home_s_bit_for_bit(genesis, which):
    _d, layouts, manifest = genesis
    fid = 0
    lay = layouts[fid]
    views = gm.class_views_of(manifest, fid)
    digests = gm.manifest_digests(manifest)
    lanes = differing = with_zero_entries = 0
    for nid, r in itertools.product(range(2001, 2025), range(1, 6)):
        built = build_trunk_offer(
            seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24, layout=lay, run_epoch=0,
            term=1, version=r - 1, base_digest=digests[fid], steps_in_window=24, tokens_in_window=TOKENS,
            density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
            nominal_tokens_per_step=TOKENS // 24, nominal_sequence=1)
        for lp in built.envelope.lanes:
            fb = built.packets[(lp.cls, "fresh")]
            home = M.decode_class_packet(fb, views[lp.cls], cls_name=lp.cls)
            hv = home.vals.numpy()
            if lp.cls == "rda":
                hv = hv * np.float32(lp.g_norm)
            home_norm = M.f64_norm(hv)
            _idx, cv, _dens = DECODERS[which](fb, lay, lp.cls)
            cv = np.asarray(cv, dtype=np.float32)
            if lp.cls == "rda":
                cv = cv * np.float32(lp.g_norm)
            lanes += 1
            with_zero_entries += int(np.any(home.vals.numpy() == 0.0))
            differing += int(NORMS[which](cv) != home_norm)
    assert with_zero_entries > 0, "the scene needs packets that carry explicit zero entries"
    assert differing == 0, f"{differing} of {lanes} sent norms have other bits than the home's"


def _home_weights(base: dict[str, float], counts: dict[str, int], gp) -> dict[str, float]:
    """The guards' own weight rule (engine.py, prepare_class_merge step 3) for these ramp positions."""
    r, w0 = int(gp.young_ramp_rounds), float(gp.young_initial_weight)

    def scale(n: int) -> float:
        return 1.0 if n >= r else w0 + (1.0 - w0) * (float(n) / float(r))

    raw = {k: base[k] * scale(counts[k]) for k in base}
    young = {k for k in base if counts[k] < r}
    return cap_cohort_weight_shares(
        cap_young_cohort_weight_share(raw, young_keys=young, max_young_share=gp.young_cohort_max_share),
        max_share=gp.max_weight_share)


GP = O.IndependentGuardPolicy.from_sealed(public_v1_policy())
W = float(TOKENS)
# (name, ramp positions the home held, pre-ramp weight of each). `m` = established (at or past the ramp).
R = int(GP.young_ramp_rounds)
SCENES = [
    # the kept run r3, fragment 0, version 8: one established identity at the per-identity cap, eight new
    # identities at four different ramp positions scaled by the cap on all new identities
    ("one_established_capped_new_at_mixed_positions", [9, 9, R, 7, 9, 8, 7, 6, 9], [W] * 9),
    ("two_established_capped_new_at_mixed_positions", [R, 3, 5, R, 8, 2, 9, 6], [W] * 8),
    ("new_cap_binds_no_identity_cap", [R, R, R, R, R, R, 1, 4, 7, 9, 9, 2], [W] * 12),
    ("mixed_positions_and_unequal_work", [R, 9, 4, 6, 6, 1, 8, 3, R], [W, W / 2, W, W, W / 4, W, W, W / 2, W]),
    ("no_cap_binds", [R] * 10 + [3], [W] * 11),
    ("every_identity_new", [0, 3, 5, 9, 1], [W] * 5),
]


@pytest.mark.parametrize("name,counts,weights", SCENES, ids=[s[0] for s in SCENES])
def test_ramp_positions_are_found_and_reproduce_the_recorded_weights_bit_for_bit(name, counts, weights):
    keys = [f"offer-{i}" for i in range(len(counts))]
    base = dict(zip(keys, weights))
    held = dict(zip(keys, counts))
    recorded = _home_weights(base, held, GP)
    assert len(recorded) == len(keys)
    # what a record chain gives: at least the rounds on this fragment, at most the rounds anywhere
    bounds = {k: (max(0, min(held[k], R) - 3), held[k] + 40) for k in keys}
    found, why = O._guard_explain_weights(base, recorded, bounds, GP)
    assert found is not None, f"{name}: {why}"
    got = O._guard_weights_forward(base, found, GP)
    assert {k: got[k].hex() for k in keys} == {k: recorded[k].hex() for k in keys}
    assert all(bounds[k][0] <= found[k] <= bounds[k][1] or (found[k] >= R and bounds[k][1] >= R) for k in keys)


def test_a_position_outside_the_chain_s_bounds_is_refused():
    keys = [f"offer-{i}" for i in range(9)]
    base = {k: W for k in keys}
    held = dict(zip(keys, [9, 9, R, 7, 9, 8, 7, 6, 9]))
    recorded = _home_weights(base, held, GP)
    bounds = {k: (0, 40) for k in keys}
    bounds["offer-7"] = (0, 3)                      # the chain shows at most 3 accepted rounds; the weights need 6
    found, why = O._guard_explain_weights(base, recorded, bounds, GP)
    assert found is None and "outside" in why
