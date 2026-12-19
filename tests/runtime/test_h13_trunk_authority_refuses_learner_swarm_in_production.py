"""H13: trunk_authority.validate() must refuse learner swarm and learner-peer keys
under production_launch == True (push-only owner rule), while still allowing
non-production proof/sim runs whose execution_profile == "production".
"""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import trunk_authority as TA
from mesh.runtime import legacy_expert_profile as EP
from mesh.wire.status import DynError, DynStatus as D

PEER_KEYS = (
    "MESH_EVL_SWARM",
    "MESH_EVL_SWARM_SEED_KEYS_0",
    "MESH_EVL_AGG_GROUP_SIZE",
    "MESH_EVL_AGG_WINDOW_S",
    "MESH_EVL_AGG_FLUSH_S",
    "MESH_EVL_AGG_AUDIT_FRACTION",
)


def _base_run(
    execution_profile: str | None = "production",
    *,
    production_launch: bool = True,
    **lth_extra,
) -> dict:
    run: dict = {
        "trunk_authority": TA.LEGACY_HOME,
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "r-h13-test",
            "relays": ["127.0.0.1:10001"],
            "auth_mode": "fleet_ed25519",
            **lth_extra,
        },
    }
    if execution_profile is not None:
        run["execution_profile"] = execution_profile
    if production_launch:
        run["production_launch"] = True
    return run


@pytest.mark.parametrize("wire", [1, 2])
def test_production_profile_refuses_trunk_swarm_wire(wire: int):
    seed_key = bytes(SigningKey.generate().verify_key).hex()
    swarm_cfg = {"v": 1, "seed_keys": [seed_key], "wire": wire}
    with pytest.raises(DynError) as exc:
        TA.validate(_base_run("production", production_launch=True, trunk_swarm=swarm_cfg))
    assert exc.value.status == D.REFUSED_POLICY
    assert "trunk_swarm" in str(exc.value)
    # Non-production proof/sim runs (even with execution_profile="production") still validate the schema.
    TA.validate(_base_run("production", production_launch=False, trunk_swarm=swarm_cfg))
    TA.validate(_base_run("sim", production_launch=False, trunk_swarm=swarm_cfg))


@pytest.mark.parametrize("peer_key", PEER_KEYS)
def test_production_profile_refuses_learner_peer_expert_env_keys(peer_key: str):
    cfg = EP.signed_expert_lane_config()
    cfg["env"] = dict(cfg["env"], **{peer_key: "1"})
    with pytest.raises(DynError) as exc:
        TA.validate(_base_run("production", production_launch=True, expert_lane_config=cfg))
    assert exc.value.status == D.REFUSED_POLICY
    assert peer_key in str(exc.value)
    # Non-production proof/sim runs still validate the schema.
    TA.validate(_base_run("production", production_launch=False, expert_lane_config=cfg))
    TA.validate(_base_run("sim", production_launch=False, expert_lane_config=cfg))


def test_production_profile_allows_push_only_trunk_and_expert_config():
    cfg = EP.signed_expert_lane_config()
    TA.validate(_base_run("production", production_launch=True, expert_lane_config=cfg))
    TA.optional(_base_run("production", production_launch=True, expert_lane_config=cfg))
