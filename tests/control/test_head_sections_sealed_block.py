"""The sealed block ``relay_tier_policy.head_sections``: validated, and accepted by the run object schema.

Before this key existed the schema refused it (``UNKNOWN_FIELD``): a run object could not seal it.
"""
import pytest

from mesh.control import head_sections as HS
from mesh.control import schema as S
from mesh.wire.status import DynError

SEALED = {"v": 1, "full_every": 8}


def test_sealed_block_is_validated_and_the_run_object_schema_takes_it():
    assert HS.settings({"relay_tier_policy": {"v": 1}}) is None
    assert HS.settings({"v": 2}) is None and HS.settings(None) is None
    assert HS.settings({"relay_tier_policy": {"v": 1, "head_sections": dict(SEALED)}}) == SEALED
    for bad in ({"v": 1}, {"v": 2, "full_every": 8}, {"v": 1, "full_every": 3}, {"v": 1, "full_every": 33},
                {"v": 1, "full_every": 8, "x": 1}, {"v": 1, "full_every": True}):
        with pytest.raises(DynError):
            HS.validate(bad)
    S._relay_tier_policy_check({"relay_tier_policy": {"v": 1, "head_sections": dict(SEALED)}})
    with pytest.raises(DynError):
        S._relay_tier_policy_check({"relay_tier_policy": {"v": 1, "head_sections": {"v": 1, "full_every": 99}}})
