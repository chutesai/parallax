"""Profile names that seal the sectioned head delivery differ from their base name in that one key only."""
import pytest

from mesh.control import head_sections as HS
from mesh.control import scale_profile as SP


@pytest.mark.parametrize("base", ["scale_1k_v2", "scale_1k_v2_w2", "scale_1k_v2_w3", "scale_1k_v2_w4"])
@pytest.mark.parametrize("learners", [85, 512, 1024, 2048])
def test_head_sections_profiles_are_their_base_plus_the_one_key(base, learners):
    name = base + "_hs"
    assert name in SP.PROFILE_NAMES
    want_block = SP.derive(base, learners)
    got_block = SP.derive(name, learners)
    assert {k: v for k, v in got_block.items() if k != "name"} == {k: v for k, v in want_block.items() if k != "name"}
    assert SP.validate(got_block) == got_block
    want = SP.selected_blocks(want_block)
    got = SP.selected_blocks(got_block)
    sealed = got["relay_tier_policy"].pop("head_sections")
    assert sealed == {"v": 1, "full_every": 8, "batched_inventory": True} and HS.validate(sealed) == sealed
    assert got == want


def test_other_profiles_seal_no_head_sections():
    for name in ("scale_1k_v1", "scale_1k_v2", "scale_1k_v2_w2", "scale_1k_v2_w3", "scale_1k_v2_w4"):
        assert "head_sections" not in SP.selected_blocks(SP.derive(name, 1024))["relay_tier_policy"]


def test_a_run_object_with_the_variant_is_coherent_only_with_the_key():
    block = SP.derive("scale_1k_v2_hs", 512)
    run = {"scale_profile": block, **{k: v for k, v in SP.selected_blocks(block).items() if v is not None}}
    before = SP.coherence_errors(run)
    run["relay_tier_policy"] = {k: v for k, v in run["relay_tier_policy"].items() if k != "head_sections"}
    after = SP.coherence_errors(run)
    assert any("relay_tier_policy" in e for e in after) and not any("relay_tier_policy" in e for e in before)
