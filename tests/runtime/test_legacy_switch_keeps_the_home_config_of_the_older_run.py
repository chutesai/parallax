"""A run sealed before the launch policy merge keeps its trunk home values when it is restarted with the switch.

Launchers before the merge read six home values from the work directory's ``trunk_home_config.json``; the merged
launcher reads them from the verified run object only. A run object sealed before the merge does not seal
``max_tokens_per_step``: restarted from the merged tree with ``--allow-legacy-unmarked-run-object`` its homes came
up, admitted the learner with a bound of 16,384 tokens a step (the run had 131,072) and never published a trunk
version again; no process ended and no line said why (start proof (e) of the sixth integration shift:
``an unpublished measurement``, and the same restart
all on the baseline tree, where the first version is committed after four training steps).

Rule pinned here: without the switch the launcher never reads the local config (the merge's rule); with it, a
key the run object does not seal is taken from the config; a sealed key always wins.
"""
from __future__ import annotations

import inspect

from ops.launch.fine3 import launch_common as LC

OLD_CFG = {"n_fragments": 24, "router_family": True, "gdn2_scalar_sync": "trunk_avg", "small_fleet_cohort": True,
           "p1_partial": False, "max_tokens_per_step": 131072}


def test_without_the_switch_the_local_home_config_is_never_read():
    vals, taken = LC._home_policy_values({}, dict(OLD_CFG, n_fragments=7, max_tokens_per_step=131072), allow_legacy_unmarked=False)
    assert taken == []
    assert vals == {"n_fragments": 24, "router_family": True, "gdn2_scalar_sync": "trunk_avg", "small_fleet_cohort": True,
                    "p1_partial": False, "max_tokens_per_step": 0}


def test_with_the_switch_a_value_the_run_object_does_not_seal_comes_from_the_config_the_run_was_started_with():
    vals, taken = LC._home_policy_values({"router_family": True}, OLD_CFG, allow_legacy_unmarked=True)
    assert vals["max_tokens_per_step"] == 131072 and taken == ["max_tokens_per_step"]
    cfg = dict(OLD_CFG, n_fragments=12, small_fleet_cohort=False, gdn2_scalar_sync="none", p1_partial=True)
    vals, taken = LC._home_policy_values({}, cfg, allow_legacy_unmarked=True)
    assert (vals["n_fragments"], vals["small_fleet_cohort"], vals["gdn2_scalar_sync"], vals["p1_partial"]) == (12, False, "none", True)
    assert sorted(taken) == ["gdn2_scalar_sync", "max_tokens_per_step", "n_fragments", "p1_partial", "small_fleet_cohort"]


def test_a_sealed_key_always_wins_over_the_local_config():
    sealed = {"n_fragments": 24, "max_tokens_per_step": 32768, "small_fleet_cohort": True, "p1_partial": False}
    cfg = dict(OLD_CFG, n_fragments=12, max_tokens_per_step=1 << 20, small_fleet_cohort=False, p1_partial=True)
    vals, taken = LC._home_policy_values(sealed, cfg, allow_legacy_unmarked=True)
    assert taken == []
    assert (vals["n_fragments"], vals["max_tokens_per_step"], vals["small_fleet_cohort"], vals["p1_partial"]) == (24, 32768, True, False)


def test_the_trunk_home_command_uses_the_rule_and_says_so_and_the_switch_stays_refused_with_production():
    src = inspect.getsource(LC)
    assert "allow_legacy_unmarked=bool(getattr(args, 'allow_legacy_unmarked_run_object', False))" in src
    assert "LEGACY_UNMARKED_RUN_OBJECT_HOME_CONFIG" in src
    assert "int(_hpv.get('max_tokens_per_step', 0) or 0)" in src
    assert "REFUSED_CONFLICTING_FLAGS" in src and "--allow-legacy-unmarked-run-object" in src
