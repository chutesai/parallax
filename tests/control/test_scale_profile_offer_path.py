"""The two offer path variants of scale_1k_v2_qh_rd and the 16-relay placement (measurement only).

``scale_1k_v2_qh_rd_oc`` also seals ``legacy_trunk_home.offer_coding`` compact1; ``scale_1k_v2_qh_rd_ok`` seals that
and ``legacy_trunk_home.offers_stay_compact``. Every other value of both is the value of ``scale_1k_v2_qh_rd``.
``spec_hosts_r16`` is the placement ``spec_hosts`` with 16 relays and nothing else changed. No earlier name
and no earlier placement changes.
"""
from __future__ import annotations

import pytest

from mesh.control import scale_profile as SP
from mesh.control import trunk_authority as TA

BASE = "scale_1k_v2_qh_rd"


@pytest.mark.parametrize("n", [256, 1024])
def test_the_two_names_add_the_offer_keys_to_the_base_names_values_and_nothing_else(n):
    assert SP.OFFER_PATH_PROFILES == (BASE + "_oc", BASE + "_ok")
    want = SP.selected_blocks(SP.derive(BASE, n))
    for name, keys in ((BASE + "_oc", {"offer_coding": "compact1"}),
                       (BASE + "_ok", {"offer_coding": "compact1", "offers_stay_compact": True})):
        block = SP.derive(name, n)
        assert {k: v for k, v in block.items() if k != "name"} == {k: v for k, v in SP.derive(BASE, n).items() if k != "name"}
        got = SP.selected_blocks(block)
        assert {k: got["legacy_trunk_home"].pop(k) for k in keys} == keys
        assert got == want
    # the keys are a valid sealed pair: the second needs the first
    pol = TA.lambda_profile_policy(run_id="r", relays=["127.0.0.1:1"], home_map="0=127.0.0.1:1", home_pubkeys={"100": "00" * 32},
                                   router_family=True, expert_lane=False, small_fleet_cohort=True,
                                   install_mode="safe_point_journaled", auth_mode="fleet_ed25519")
    pol.update({"offer_coding": "compact1", "offers_stay_compact": True})
    TA.validate({"run_id": "r", "execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": pol})


def test_no_other_name_selects_the_offer_keys():
    for name in SP.PROFILE_NAMES:
        lth = SP.selected_blocks(SP.derive(name, 1024))["legacy_trunk_home"]
        assert ("offer_coding" in lth) == (name in SP.OFFER_PATH_PROFILES)
        assert ("offers_stay_compact" in lth) == (name == BASE + "_ok")


@pytest.mark.parametrize("n", [256, 1024])
def test_the_sixteen_relay_placement_changes_the_relay_count_and_nothing_else(n):
    a, b = SP.derive(BASE, n), SP.derive(BASE, n, SP.PLACEMENT_SPEC_HOSTS_16_RELAYS)
    assert b["relays"] == 16 and b["trunk_homes"] == 12 and SP.validate(b) == b
    assert {k: v for k, v in a.items() if k not in ("relays", "placement", "trunk_homes")} == \
           {k: v for k, v in b.items() if k not in ("relays", "placement", "trunk_homes")}
    assert a["trunk_homes"] == min(12, a["relays"])
    sa, sb = SP.selected_blocks(a), SP.selected_blocks(b)
    assert sb["relay_tier_policy"].pop("relay_count") == 16 and sa["relay_tier_policy"].pop("relay_count") == a["relays"]
    assert sb["legacy_trunk_home"].pop("n_homes") == 12 and sa["legacy_trunk_home"].pop("n_homes") == a["trunk_homes"]
    assert sa == sb
    # the earlier placements give what they gave
    assert SP.derive(BASE, 1024)["relays"] == 12 and SP.derive(BASE, 2048)["relays"] == 24
    assert SP.derive(BASE, 256, SP.PLACEMENT_RELAY_BENCH)["relays"] == 3 and SP.derive(BASE, 256, SP.PLACEMENT_ONE_HOST)["relays"] == 6


@pytest.mark.parametrize("n", [256, 1024])
def test_the_dedicated_control_relay_placement_adds_three_relays_and_is_what_the_relays_read(n):
    a, b = SP.derive(BASE, n), SP.derive(BASE, n, SP.PLACEMENT_SPEC_HOSTS_CONTROL_RELAYS)
    assert b["relays"] == a["relays"] + 3 and b["trunk_homes"] == a["trunk_homes"] and SP.validate(b) == b
    assert {k: v for k, v in a.items() if k not in ("relays", "placement")} == {k: v for k, v in b.items() if k not in ("relays", "placement")}
    sa, sb = SP.selected_blocks(a), SP.selected_blocks(b)
    assert sb["relay_tier_policy"].pop("relay_count") == a["relays"] + 3 and sa["relay_tier_policy"].pop("relay_count") == a["relays"]
    assert sa == sb
    # a relay reads the sealed block of its run object: only this placement says the voters lead no grant shard
    assert SP.control_relays_dedicated({"scale_profile": b}) is True
    for other in (a, SP.derive(BASE, n, SP.PLACEMENT_SPEC_HOSTS_16_RELAYS), SP.derive(BASE, n, SP.PLACEMENT_ONE_HOST)):
        assert SP.control_relays_dedicated({"scale_profile": other}) is False
    assert SP.control_relays_dedicated({}) is False and SP.control_relays_dedicated(None) is False


def test_the_synthetic_learner_keeps_to_the_relays_it_is_given():
    from mesh.participant.backends.synthetic.learner import learner_relays
    eps = {b"a": "10.0.0.1:9000", b"b": "10.0.0.2:9001", b"c": "10.0.0.3:9002"}
    assert learner_relays([b"a", b"b", b"c"], eps.__getitem__, ["127.0.0.1:9001", "127.0.0.1:9002"]) == [b"b", b"c"]
    assert learner_relays([b"a"], eps.__getitem__, ["127.0.0.1:9002"]) == [b"a"]        # nothing left: as given
