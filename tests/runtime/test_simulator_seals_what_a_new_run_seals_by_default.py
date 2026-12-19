"""A proof run seals what a real run seals by default.

The launch tool seals ``legacy_trunk_home.outer_arithmetic = 1`` into every NEW run with no flag and no
template key (design ruling). The simulator builds its own run object and did not: every simulator run (the
256 and 1,024 rungs, the guarded takeover kit of the determinism lane) ran the library arithmetic of the
trunk outer step while real runs, and the checkers' default, are the fixed-order one. Found by the
determinism follow-up on a guarded kit run whose independent checker was not exact.

One table now says which trunk keys every new run seals by default
(``trunk_authority.NEW_RUN_DEFAULT_SEALED``); the launch tool and the simulator both apply it, and this
file fails when either stops, or when the launch tool grows a default of its own outside the table.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from mesh.control import trunk_authority as TA

REPO = Path(__file__).resolve().parents[2]


def test_the_table_and_its_one_function():
    assert TA.NEW_RUN_DEFAULT_SEALED == {"outer_arithmetic": 1}
    pol = {"n_fragments": 24}
    assert TA.seal_new_run_defaults(pol) is pol and pol == {"n_fragments": 24, "outer_arithmetic": 1}
    # a value already there is kept (finalize refuses a wrong one elsewhere; this function never overrides)
    assert TA.seal_new_run_defaults({"outer_arithmetic": 1}) == {"outer_arithmetic": 1}


def test_the_launch_tools_default_run_and_the_simulators_run_seal_the_same_default_keys():
    from ops.launch.fine3 import launch_common as LC

    by_launch = LC._apply_trunk_outer_arithmetic(SimpleNamespace(trunk_outer_arithmetic=None, production=False), {})
    by_sim_rule = TA.seal_new_run_defaults({})
    for key, value in TA.NEW_RUN_DEFAULT_SEALED.items():
        assert by_launch.get(key) == value, f"the launch tool's default run does not seal {key}={value!r}"
        assert by_sim_rule.get(key) == value
    assert by_launch == by_sim_rule
    # the launch tool's only way to leave a default out stays its explicit proof-only flag
    assert LC._apply_trunk_outer_arithmetic(SimpleNamespace(trunk_outer_arithmetic=0, production=False), {}) == {}


def test_the_simulator_applies_the_table_to_the_run_object_it_builds():
    src = (REPO / "mesh/sim/cluster.py").read_text(encoding="utf-8")
    at = src.index("lth_policy = lambda_profile_policy(")
    end = src.index('"legacy_trunk_home": lth_policy', at)
    assert "seal_new_run_defaults(lth_policy)" in src[at:end], (
        "the simulator builds its trunk policy without the keys every new run seals by default")


def test_the_launch_tool_has_no_default_of_its_own_outside_the_table():
    src = (REPO / "ops/launch/fine3/launch_common.py").read_text(encoding="utf-8")
    defaults = re.findall(r"lth_tmpl\.setdefault\(\s*['\"]([a-z_0-9]+)['\"]", src)
    assert defaults == [], f"a trunk key sealed by default outside trunk_authority.NEW_RUN_DEFAULT_SEALED: {defaults}"
    assert "seal_new_run_defaults(lth_tmpl)" in src
