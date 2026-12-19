"""The simulator cluster seals the trunk home tick it hands its homes.

The launch policy merge made ``trunk_authority.verify_env_against_sealed_policy`` fail closed: a home whose
environment carries one of the sealed duration variables (``MESH_TRUNK_TICK_S`` among them) WITHOUT the key in
the sealed run object is refused ("not sealed in RunObject"), by the simulator's own check and by the home
process. The simulator has always started its homes with ``MESH_TRUNK_TICK_S`` and never sealed ``tick_s``, so
after the merge no simulator cluster started: the 256 rung of the ladder ended in a minute with
``home-0 trunk_authority sealed-policy mismatch: ["MESH_TRUNK_TICK_S: not sealed in RunObject, env='0.5'"]``
(an unpublished measurement/). The real start that proves the fix is the rung on the fixed
tree; this file pins the rule and the simulator's side of it.
"""
from __future__ import annotations

import inspect
import re

from mesh.control import trunk_authority as TA
from mesh.sim import cluster as C


def test_an_unsealed_tick_in_a_home_environment_is_a_mismatch_and_a_sealed_one_is_not():
    pol = {"dynamic_roster": True}
    got = TA.verify_env_against_sealed_policy({"legacy_trunk_home": pol}, {"MESH_TRUNK_TICK_S": "0.5", "MESH_TRUNK_DYNAMIC_ROSTER": "1"})
    assert any("MESH_TRUNK_TICK_S: not sealed" in m for m in got), got
    sealed = dict(pol, tick_s="0.5")
    assert TA.verify_env_against_sealed_policy({"legacy_trunk_home": sealed}, {"MESH_TRUNK_TICK_S": "0.5", "MESH_TRUNK_DYNAMIC_ROSTER": "1"}) == []
    assert TA.sealed_scale_env({"legacy_trunk_home": sealed}).get("MESH_TRUNK_TICK_S") in ("0.5", "0.50")


def test_the_simulator_seals_the_tick_it_gives_its_homes():
    src = inspect.getsource(C.SimCluster)
    assert '"MESH_TRUNK_TICK_S": str(self.syncer_tick_s)' in src            # what the homes are started with
    assert '"tick_s": str(float(self.syncer_tick_s))' in src                # and the same value, sealed
    assert src.index('"tick_s": str(float(self.syncer_tick_s))') < src.index("self.run_object = ro_assembled")


def test_every_sealed_duration_or_count_variable_in_the_simulator_s_home_environment_has_its_key_sealed():
    """Whatever the simulator puts into a home's environment under a name the sealed-policy check knows as a
    duration or a count must be sealed by the simulator too (a flag is checked only when it is switched on)."""
    src = inspect.getsource(C.SimCluster)
    home_env = src[src.index("henv.update({"):src.index("ta_mismatches = _TA.verify_env_against_sealed_policy")]
    names = set(re.findall(r'"(MESH_TRUNK_[A-Z0-9_]+)":', home_env))
    checked = {env: key for key, env in (*TA._SEALED_SCALE_INT_TO_ENV, *TA._SEALED_SCALE_FLOAT_TO_ENV)}
    for name in sorted(names & set(checked)):
        assert f'"{checked[name]}":' in src[:src.index("self.run_object = ro_assembled")], (name, checked[name])
