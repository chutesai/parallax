"""Owner rule of 2026-12-16 (the design record): "learners need to be push only ... push only to our trusted fleet".

A learner only opens outbound connections to the operator's trusted nodes; it never listens and never connects
to another learner. So the three sealed selections that make a learner serve or dial a peer are proof-run only
for good, and a ``--production`` finalize refuses each of them, one test per key:

- trunk distribution between learners: ``legacy_trunk_home.trunk_swarm`` (either wire);
- expert blobs from learner peers: ``MESH_EVL_SWARM`` and ``MESH_EVL_SWARM_SEED_KEYS_<n>`` in an expert
  profile's environment map;
- learner aggregators: ``MESH_EVL_AGG_GROUP_SIZE``, ``MESH_EVL_AGG_WINDOW_S``, ``MESH_EVL_AGG_FLUSH_S``,
  ``MESH_EVL_AGG_AUDIT_FRACTION``.

And nothing a default or production profile seals selects any of them: the launch templates, the default
trunk policy and the expert profile's defaults carry none of these keys.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import trunk_authority as TA
from mesh.runtime import legacy_expert_profile as EP
from ops.launch.fine3 import launch_common as LC

REPO = Path(__file__).resolve().parents[2]
PEER_KEYS = ["MESH_EVL_SWARM", "MESH_EVL_SWARM_SEED_KEYS_0", "MESH_EVL_SWARM_SEED_KEYS_7", "MESH_EVL_AGG_GROUP_SIZE",
             "MESH_EVL_AGG_WINDOW_S", "MESH_EVL_AGG_FLUSH_S", "MESH_EVL_AGG_AUDIT_FRACTION"]


def _args(production=True):
    return SimpleNamespace(production=production, trunk_publication_zstd_library=None)


@pytest.mark.parametrize("wire", [1, 2])
def test_production_refuses_trunk_distribution_between_learners(wire):
    from mesh.control import production_policy as PP

    lth = {"trunk_swarm": {"v": 1, "wire": wire}}
    with pytest.raises(SystemExit) as exc:
        PP._check_lth_mapping(lth, production=True)
    assert "REFUSED_EXPERIMENTAL_TRUNK_SWARM" in str(exc.value)
    PP._check_lth_mapping(lth, production=False)      # a proof run may seal it


@pytest.mark.parametrize("key", PEER_KEYS)
@pytest.mark.parametrize("where", ["legacy_trunk_home.expert_lane_config.env", "expert_lane_config.env", "legacy_trunk_home.env",
                                   "expert_lane_profile_env"])
def test_production_refuses_each_learner_peer_key_wherever_a_template_puts_it(key, where):
    from mesh.control import production_policy as PP

    template: dict = {"legacy_trunk_home": {}}
    node = template
    for part in where.split("."):
        node = node.setdefault(part, {})
    node[key] = "1"
    with pytest.raises(SystemExit) as exc:
        PP._check_template_learner_peers(template, production=True, as_system_exit=True)
    assert "REFUSED_LEARNER_PEER_PATH" in str(exc.value) and key in str(exc.value)
    PP._check_template_learner_peers(template, production=False, as_system_exit=True)


def test_a_template_without_those_keys_is_not_refused():
    from mesh.control import production_policy as PP

    PP._check_template_learner_peers(
        {"legacy_trunk_home": {"expert_lane_config": {"env": {"MESH_EVL_ROUTED_SYNC": "1"}}}},
        production=True,
        as_system_exit=True,
    )
    assert LC._learner_peer_keys({"a": [{"MESH_EVL_AGG_GROUP_SIZE": 4}], "b": {"MESH_EVL_SWARM": "{}"}}) == [
        "a[0].MESH_EVL_AGG_GROUP_SIZE", "b.MESH_EVL_SWARM"]


def test_the_refusal_runs_in_finalize_before_anything_is_sealed():
    import inspect
    src = inspect.getsource(LC._finalize_ceremony)
    assert src.index("enforce_finalize_policy(") < src.index("lambda_profile_policy(")


def test_no_launch_template_selects_a_learner_peer_path():
    templates = sorted((REPO / "ops/launch/fine3/templates").glob("*.json"))
    assert templates
    for path in templates:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert LC._learner_peer_keys(doc) == [], path.name
        assert "trunk_swarm" not in (doc.get("legacy_trunk_home") or {}), path.name


def test_the_default_trunk_policy_and_the_expert_profile_defaults_select_none():
    policy = TA.lambda_profile_policy(
        run_id="00" * 16, relays=["127.0.0.1:1"], profile="eight-bee-successor-v4", home_map="0=127.0.0.1:1",
        home_pubkeys={"100": "00" * 32}, genesis_sha256="00" * 32,
    )
    assert "trunk_swarm" not in policy and LC._learner_peer_keys(policy) == []
    cfg = EP.scale_1k_expert_lane_config()
    assert LC._learner_peer_keys(cfg) == [], "the expert profile seals no learner peer path unless a proof driver adds one"
