"""What a trunk home keeps in memory per version and per offer can be sealed (an internal work item, item C).

A home keeps, for each of its fragments and for the life of its process, every version record it committed,
every checkpoint description and every alarm line, and the id of every offer it has seen. Its loop has had
two caps for them (``max_retained_records``, ``max_seen_offers``: the trunk lane's own tests run it with 8
and 200), but only a variable of the home's own environment could set them, a production run sets none, and
unset they mean unlimited. On the kit (run base1, three real homes, 990 versions an hour a relay) the homes
grew by 136 MiB an hour.

Sealed ``legacy_trunk_home.max_retained_records`` and ``legacy_trunk_home.max_seen_offers`` (absent by
default; proof-only): the launcher hands the home the variable its loop already reads, the home refuses to
start when its environment does not carry the sealed value, and an unsealed key says nothing (as with the
relay intake caps).
"""
from __future__ import annotations

import pytest

from mesh.control import production_policy as PP
from mesh.control import trunk_authority as TA
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig
from mesh.wire.status import DynError
from ops.launch.fine3 import launch_common as LC


def _run(**lth):
    return {"trunk_authority": "legacy_home",
            "legacy_trunk_home": {"v": 1, "run_id": "r-growth", "relays": ["127.0.0.1:10001"], **lth}}


def test_the_caps_are_sealed_integers_with_floors():
    TA.validate(_run())
    TA.validate(_run(max_retained_records=512, max_seen_offers=262144))
    TA.validate(_run(max_retained_records=64))
    for bad in (dict(max_retained_records=8), dict(max_retained_records=0), dict(max_retained_records=True),
                dict(max_retained_records="512"), dict(max_retained_records=(1 << 20) + 1),
                dict(max_seen_offers=200), dict(max_seen_offers=(1 << 28) + 1)):
        with pytest.raises(DynError):
            TA.validate(_run(**bad))
    for key in ("max_retained_records", "max_seen_offers"):
        assert PP.classify_key(f"legacy_trunk_home.{key}").policy_class is PP.PolicyClass.ALLOWED


def test_a_sealed_cap_becomes_the_variable_the_homes_loop_reads():
    assert TA.sealed_scale_env(_run()) == {}
    env = TA.sealed_scale_env(_run(max_retained_records=512, max_seen_offers=262144))
    assert env == {"MESH_TRUNK_MAX_RETAINED_RECORDS": "512", "MESH_TRUNK_MAX_SEEN_OFFERS": "262144"}
    cfg = SyncerLoopConfig.from_env(env)
    assert (cfg.max_retained_records, cfg.max_seen_offers) == (512, 262144)
    assert (SyncerLoopConfig.from_env({}).max_retained_records, SyncerLoopConfig.from_env({}).max_seen_offers) == (0, 0)
    # the launch tool carries the keys from the template into the sealed map, and nothing when absent
    tmpl = {"max_retained_records": 512, "max_seen_offers": 262144}
    assert LC._apply_sealed_trunk_scale_policy({}, tmpl, explicit_trunk_homes=None, n_homes=3) == tmpl
    assert LC._apply_sealed_trunk_scale_policy({}, {}, explicit_trunk_homes=None, n_homes=3) == {}


def test_a_home_whose_environment_lacks_a_sealed_cap_is_a_mismatch_and_an_unsealed_cap_says_nothing():
    run = _run(max_retained_records=512, max_seen_offers=262144)
    good = TA.sealed_scale_env(run)
    assert TA.verify_env_against_sealed_policy(run, good) == []
    missing = TA.verify_env_against_sealed_policy(run, {})
    assert any("MESH_TRUNK_MAX_RETAINED_RECORDS: sealed=512, env missing" in m for m in missing), missing
    assert any("MESH_TRUNK_MAX_SEEN_OFFERS: sealed=262144, env missing" in m for m in missing), missing
    wrong = TA.verify_env_against_sealed_policy(run, dict(good, MESH_TRUNK_MAX_RETAINED_RECORDS="8"))
    assert wrong == ["MESH_TRUNK_MAX_RETAINED_RECORDS: sealed=512, env='8'"], wrong
    # as before this change: a run that seals neither key does not judge the variables
    assert TA.verify_env_against_sealed_policy(_run(), {"MESH_TRUNK_MAX_RETAINED_RECORDS": "8", "MESH_TRUNK_MAX_SEEN_OFFERS": "200"}) == []
