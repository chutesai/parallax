"""Sealed relay storage keys (TRUNK_SWARM.md section 11): how many published blobs, absolutes and
checkpoint generations a relay keeps per fragment and whether offers are copied between relays were
settings of the operator's environment; they can now be sealed. Absent: nothing changes."""
from __future__ import annotations

import inspect

import pytest

from mesh.control import trunk_authority as TA
from ops.launch.fine3 import launch_common as LC


def test_absent_keys_select_nothing_and_are_not_in_the_home_or_learner_environment():
    base = {"legacy_trunk_home": {"max_cohort_per_round": 64, "coverage_spread": True}}
    assert TA.sealed_relay_storage_env(base) == {}
    assert TA.sealed_relay_storage_env(None) == {}
    assert LC._apply_sealed_trunk_scale_policy({}, base["legacy_trunk_home"], explicit_trunk_homes=None, n_homes=3) == {
        "max_cohort_per_round": 64, "coverage_spread": True}
    sealed = {"legacy_trunk_home": dict(base["legacy_trunk_home"], relay_keep_blobs=4, relay_keep_checkpoints=1,
                                       relay_keep_absolutes=1, relay_offer_copies=False)}
    # the keys reach relays only: a home's or a learner's MESH_TRUNK_KEEP_BLOBS is a pinned profile value
    assert TA.sealed_scale_env(sealed) == TA.sealed_scale_env(base)


def test_sealed_keys_become_the_relay_environment_and_are_carried_by_the_launcher():
    tmpl = {"relay_keep_blobs": 4, "relay_keep_checkpoints": 1, "relay_keep_absolutes": 3, "relay_offer_copies": False}
    pol = LC._apply_sealed_trunk_scale_policy({}, tmpl, explicit_trunk_homes=None, n_homes=3)
    assert pol == tmpl
    assert TA.sealed_relay_storage_env({"legacy_trunk_home": pol}) == {
        "MESH_TRUNK_KEEP_BLOBS": "4", "MESH_TRUNK_KEEP_CHECKPOINTS": "1", "MESH_TRUNK_KEEP_ABSOLUTES": "3",
        "MESH_TRUNK_ENVELOPE_REPLICATE": "0"}
    assert TA.sealed_relay_storage_env({"relay_offer_copies": True}) == {"MESH_TRUNK_ENVELOPE_REPLICATE": "1"}
    # the relay launcher applies them after its own defaults
    src = inspect.getsource(LC)
    at_defaults = src.index("renv['MESH_TRUNK_KEEP_BLOBS'] = os.environ.get('MESH_TRUNK_KEEP_BLOBS', '12')")
    assert src.index("renv.update(_relay_storage_env(_lth_r))") > at_defaults


def test_values_are_validated():
    src = inspect.getsource(TA.validate)
    for key in ("relay_keep_blobs", "relay_keep_absolutes", "relay_keep_checkpoints"):
        assert key in TA._OPTIONAL_CONFIG_KEYS and f'"{key}"' in src
    assert '_check_bool(cfg["relay_offer_copies"], "relay_offer_copies")' in src
    with pytest.raises(Exception):
        TA._check_positive_int(0, "relay_keep_blobs", max_value=4096)
    with pytest.raises(Exception):
        TA._check_positive_int(5000, "relay_keep_blobs", max_value=4096)
