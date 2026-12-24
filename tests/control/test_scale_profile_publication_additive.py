"""Scale profile variants that seal the trunk home's sparse additive publication (``_pa5``).

``legacy_trunk_home.publication_additive`` (mesh/runtime/trunk_syncer/pub_additive.py) is a proof-only key.
A simulator run takes every sealed block from its profile name and refuses a run object whose blocks
disagree with the name, so the key can be sealed there only through a profile name. These tests pin:

  1. ``<any scale_1k_v2 name>_pa5`` is a profile name; it selects the base name's values plus
     ``{"v": 1, "per_block": 205, "value_bits": 1}`` and nothing else.
  2. No other profile name selects the key, and the names that existed before are all still there.
  3. A run object under the variant is coherent only with the key, at the profile's value.
  4. The trunk policy the simulator builds, with the profile applied, passes the trunk policy check: the
     key is not sealed beside publication_direct, publication_grid or sync_compact, and the publication
     residual the home needs for it is on.
  5. The variant is a proof-run name like every profile, and the key is on the proof-only list.
"""
from __future__ import annotations

import pytest

from mesh.control import production_policy as PP, scale_profile as SP, trunk_authority as TA
from mesh.runtime.trunk_syncer import pub_additive

SEALED = {"v": 1, "per_block": 205, "value_bits": 1}
BASES = ("scale_1k_v2", "scale_1k_v2_w2", "scale_1k_v2_w2_hs", "scale_1k_v2_qh", "scale_1k_v2_w3_hs_qh",
         "scale_1k_v2_pm", "scale_1k_v2_qh_pm", "scale_1k_v2_w4_hs_qh_pm")


@pytest.mark.parametrize("base", BASES)
def test_the_variant_selects_the_base_values_plus_the_key(base):
    name = base + "_pa5"
    assert name in SP.PROFILE_NAMES
    for learners, placement in ((32, SP.PLACEMENT_SPEC_HOSTS), (1024, SP.PLACEMENT_SPEC_HOSTS), (256, SP.PLACEMENT_ONE_HOST)):
        b, a = SP.derive(base, learners, placement), SP.derive(name, learners, placement)
        assert {k: v for k, v in a.items() if k != "name"} == {k: v for k, v in b.items() if k != "name"}
        want, got = SP.selected_blocks(b), SP.selected_blocks(a)
        assert got["legacy_trunk_home"].pop("publication_additive") == SEALED
        assert got == want                                   # every other value is the base name's
    rule = pub_additive.validate_sealed(SP.selected_blocks(SP.derive(name, 1024))["legacy_trunk_home"]["publication_additive"])
    assert (rule.per_block, rule.form) == (205, 1)
    assert SP.describe(name, 1024)["selects"]["legacy_trunk_home"]["publication_additive"] == SEALED


def test_no_other_name_selects_the_key_and_every_earlier_name_is_still_a_name():
    # (the seventh scale shift's relay death variants, "_rd" after any scale_1k_v2 name, are later names)
    # (and the latency lane's wide area variants, "_wa" after any scale_1k_v2 name and "_nr" after those, later still)
    # (and the store lane's store recovery variants, "_sr" after any scale_1k_v2 name, the latest)
    recovery = [n for n in SP.PROFILE_NAMES if n.endswith("_sr")]
    assert len(recovery) == 512 and all(n[:-3] in SP.PROFILE_NAMES for n in recovery)
    wide = [n for n in SP.PROFILE_NAMES if n.endswith(("_wa", "_wa_nr"))]
    assert len(wide) == 2 * 128 and all(n[:-3] in SP.PROFILE_NAMES for n in wide)
    # (and its voters-in-regions variants, "_vr" after any "_wa" name)
    regions = [n for n in SP.PROFILE_NAMES if n.endswith("_wa_vr")]      # ("_wa_vr_sr" names are counted above)
    assert len(regions) == 128 and all(n[:-3] in SP.PROFILE_NAMES for n in regions)
    wide = wide + recovery + regions
    names = [n for n in SP.PROFILE_NAMES if n not in wide]
    # (the relay capacity variants, one suffix after any "_rd" name, are later names again)
    capacity = [n for n in names if n in getattr(SP, "RELAY_CAPACITY_PROFILES", {})]
    assert all(SP.RELAY_CAPACITY_PROFILES[n] and n[:-len(SP.RELAY_CAPACITY_PROFILES[n])].endswith("_rd") for n in capacity)
    later = [n for n in names if n.endswith("_rd")]
    # (and the two offer path variants of scale_1k_v2_qh_rd, "_oc" and "_ok": test_scale_profile_offer_path.py)
    earlier = [n for n in names if not n.endswith("_pa5") and not n.endswith("_rd") and n not in capacity
               and n not in SP.OFFER_PATH_PROFILES]
    assert len(earlier) == 36 and len(set(SP.PROFILE_NAMES)) == len(SP.PROFILE_NAMES) == 36 + 32 + len(later) + 2 + len(capacity) + len(wide)
    assert len(later) == 64 and all(n[:-3] in SP.PROFILE_NAMES for n in later)
    for must in ("scale_1k_v1", "scale_1k_v2", "scale_1k_v1_diag_no_guards", "scale_1k_v2_w4", "scale_1k_v2_hs",
                 "scale_1k_v2_qh", "scale_1k_v2_w2_hs_qh_pm"):
        assert must in earlier
    for name in earlier:
        assert "publication_additive" not in SP.selected_blocks(SP.derive(name, 1024))["legacy_trunk_home"], name
    for bad in ("scale_1k_v1_pa5", "scale_1k_v1_diag_no_guards_pa5", "scale_1k_v2_pa5_qh", "scale_1k_v2_pa5_pa5", "scale_1k_v2_pa4"):
        with pytest.raises(SP.ScaleProfileError):
            SP.derive(bad, 1024)


def test_a_run_object_with_the_variant_is_coherent_only_with_the_key():
    block = SP.derive("scale_1k_v2_qh_pa5", 1024)
    run = {"scale_profile": block, **{k: v for k, v in SP.selected_blocks(block).items() if v is not None}}
    assert not any("legacy_trunk_home" in e for e in SP.coherence_errors(run))
    lth = dict(run["legacy_trunk_home"])
    run["legacy_trunk_home"] = {k: v for k, v in lth.items() if k != "publication_additive"}
    assert any("legacy_trunk_home.publication_additive" in e for e in SP.coherence_errors(run))
    run["legacy_trunk_home"] = {**lth, "publication_additive": {"v": 1, "per_block": 128, "value_bits": 1}}
    assert any("legacy_trunk_home.publication_additive" in e for e in SP.coherence_errors(run))


def test_the_simulators_trunk_policy_with_the_variant_applied_passes_the_trunk_policy_check():
    """The policy mesh/sim/cluster.py builds for its ceremony, then the profile applied to it."""
    lth = TA.lambda_profile_policy(
        run_id="ab" * 16, relays=["127.0.0.1:1"], profile="eight-bee-successor-v4", expert_lane=True,
        auth_mode="fleet_ed25519", install_mode="safe_point_journaled", small_fleet_cohort=True)
    lth.update({**SP.TRUNK_SCALE_FLAGS_SCALE_1K_V1, "tick_s": "1.0"})
    TA.seal_new_run_defaults(lth)
    spec = {"legacy_trunk_home": lth, "canon_corpus": {}}
    SP.apply_to_spec(spec, "scale_1k_v2_qh_pa5", 1024)
    sealed = spec["legacy_trunk_home"]
    assert sealed["publication_additive"] == SEALED and sealed["quorum_hold_s"] == "120.0"
    assert sealed["publication_residual"] is True            # the home refuses to start without it
    assert sealed.get("publication_direct") is not True
    assert "publication_grid" not in sealed and "sync_compact" not in sealed
    run = {"trunk_authority": TA.LEGACY_HOME, "legacy_trunk_home": sealed, "proof_run": True}
    assert TA.validate(run)["publication_additive"] == SEALED
    assert pub_additive.from_sealed(run).mode == pub_additive.PublicationAdditive(205, 1).mode
    # the key derives no environment variable: the home reads the verified run object
    base = {k: v for k, v in sealed.items() if k != "publication_additive"}
    assert TA.sealed_scale_env({"legacy_trunk_home": sealed}) == TA.sealed_scale_env({"legacy_trunk_home": base})


def test_the_variant_is_a_proof_run_name_and_the_key_requires_aggregate_bounds():
    row = PP.classify_key("legacy_trunk_home.publication_additive")
    assert row.policy_class is PP.PolicyClass.ALLOWED
    assert row.requires_keys == tuple(
        f"legacy_trunk_home.{k}" for k in PP.PUBLICATION_ADDITIVE_REQUIRED_BOUND_KEYS
    )
    assert "legacy_trunk_home.publication_additive" not in PP._active_proof_only_keys(
        {"legacy_trunk_home": {"publication_additive": dict(SEALED)}})
    with pytest.raises(PP.ProductionPolicyError, match="REFUSED_MISSING_CROSS_KEY_REQUIREMENT"):
        PP._check_additive_requires_aggregate_bounds(
            {"publication_additive": dict(SEALED)},
            additive_sealed=True,
            where="test",
            as_system_exit=False,
        )
    with pytest.raises(PP.ProductionPolicyError, match="REFUSED_PROOF_RUN_PROFILE"):
        PP.enforce_no_proof_only_keys({SP.BLOCK_KEY: {"name": "scale_1k_v2_qh_pa5"}}, where="test")
