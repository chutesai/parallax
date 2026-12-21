"""The sealed keys of the trunk transport (an internal lane) through the run-object validator itself.

``publication_zstd_level``, ``offer_coding``, ``relay_egress_budget``, ``history_across_terms``, the new
limits inside ``trunk_swarm``, and the rule between ``keep_blobs`` and ``relay_keep_blobs``: a run object
without any of them validates and derives nothing; each is accepted in its range and refused outside it;
the launcher carries each from a template into the sealed policy and writes none that the template lacks.
"""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import trunk_authority as TA
from mesh.wire.status import DynError
from ops.launch.fine3 import launch_common as LC


def _run(**lth):
    return {"trunk_authority": "legacy_home",
            "legacy_trunk_home": {"v": 1, "run_id": "r-transport-keys", "relays": ["127.0.0.1:10001"], **lth}}


def test_a_run_without_the_keys_validates_and_derives_nothing():
    base = _run()
    TA.validate(base)
    assert TA.sealed_scale_env(base) == {} and TA.sealed_relay_storage_env(base) == {}
    assert TA.offer_coding_of(base) == ""
    assert LC._apply_sealed_trunk_scale_policy({}, {}, explicit_trunk_homes=None, n_homes=3) == {}


def test_each_key_is_accepted_in_its_range_and_refused_outside_it():
    seed_key = bytes(SigningKey.generate().verify_key).hex()
    good = {
        "publication_zstd_level": [1, 3, 19],
        "offer_coding": ["compact1"],
        "history_across_terms": [True, False],
        "relay_egress_budget": [{"v": 1, "mib_per_learner_hour": 4096},
                                {"v": 1, "mib_per_learner_hour": 4096, "mib_per_address_hour": 8192, "refuse": True}],
        "trunk_swarm": [{"v": 1, "seed_keys": [seed_key]},
                        {"v": 1, "seed_keys": [seed_key], "ban_policy": 1},
                        {"v": 1, "seed_keys": [seed_key], "ban_policy": 2, "auth": 1, "ticket_ttl_s": 600, "clock_skew_s": 120,
                         "chunk_timeout_max_ms": 3000, "strike_decay_s": 30}],
    }
    bad = {
        "publication_zstd_level": [0, 20, -1, True, "3", 1.0],
        "offer_coding": ["", "compact2", 1, True, None],
        "history_across_terms": [1, "yes", None],
        "relay_egress_budget": [{}, {"v": 1}, {"v": 2, "mib_per_learner_hour": 1}, {"v": 1, "mib_per_learner_hour": 0},
                                {"v": 1, "mib_per_learner_hour": 8, "mib_per_address_hour": 4},
                                {"v": 1, "mib_per_learner_hour": 8, "refuse": "yes"}, 4096],
        "trunk_swarm": [{"v": 1, "seed_keys": [seed_key], "ban_policy": 3}, {"v": 1, "seed_keys": [seed_key], "auth": 2},
                        {"v": 1, "seed_keys": [seed_key], "ticket_ttl_s": 1}, {"v": 1, "seed_keys": [seed_key], "strike_decay_s": 0}],
    }
    for key, values in good.items():
        for value in values:
            TA.validate(_run(**{key: value}))
    for key, values in bad.items():
        for value in values:
            with pytest.raises(DynError):
                TA.validate(_run(**{key: value}))


def test_a_relay_that_keeps_fewer_blobs_than_the_learners_chain_limit_stays_a_valid_run():
    """A run sealed before this session with ``relay_keep_blobs`` below ``keep_blobs`` (the launch-shape storage
    tiers: 4 against 8) must stay valid: a learner further behind than the relay's chain takes an absolute. A
    rule that refused it was added in this session and taken out again (it refused those tiers)."""
    TA.validate(_run(keep_blobs=64, relay_keep_blobs=64))
    TA.validate(_run(keep_blobs=8, relay_keep_blobs=4))
    TA.validate(_run(relay_keep_blobs=4))


def test_what_each_key_derives_and_what_the_launcher_carries():
    sealed = _run(publication_zstd_level=1, offer_coding="compact1", history_across_terms=True,
                  relay_egress_budget={"v": 1, "mib_per_learner_hour": 4096}, exact_publication=True)
    TA.validate(sealed)
    env = TA.sealed_scale_env(sealed)
    # only the home's two switches become environment; the rest is read from the sealed policy by its user
    assert env == {"MESH_TRUNK_PUBLICATION_ZSTD_LEVEL": "1", "MESH_TRUNK_EXACT_PUBLICATION": "1"}
    assert TA.offer_coding_of(sealed) == "compact1"
    tmpl = {k: v for k, v in sealed["legacy_trunk_home"].items() if k not in ("v", "run_id", "relays")}
    pol = LC._apply_sealed_trunk_scale_policy({}, tmpl, explicit_trunk_homes=None, n_homes=3)
    assert pol == tmpl
    # a home whose environment lacks the sealed level, or carries one that is not sealed, is a mismatch
    assert any("PUBLICATION_ZSTD_LEVEL" in m for m in TA.verify_env_against_sealed_policy(sealed, {"MESH_TRUNK_EXACT_PUBLICATION": "1"}))
    assert any("PUBLICATION_ZSTD_LEVEL" in m for m in TA.verify_env_against_sealed_policy(_run(), {"MESH_TRUNK_PUBLICATION_ZSTD_LEVEL": "3"}))
