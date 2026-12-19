"""The run object schema accepts the sealed ``relay_tier_policy.worker_processes`` (1 to 16)."""
import pytest

from mesh.control import schema as S
from mesh.wire.status import DynError


@pytest.mark.parametrize("n", [1, 2, 4, 16])
def test_schema_accepts_the_worker_count(n):
    S._relay_tier_policy_check({"relay_tier_policy": {"v": 1, "worker_processes": n}})


@pytest.mark.parametrize("n", [0, 17, "2", True])
def test_schema_refuses_other_values(n):
    with pytest.raises(DynError):
        S._relay_tier_policy_check({"relay_tier_policy": {"v": 1, "worker_processes": n}})


def test_absent_is_still_valid():
    S._relay_tier_policy_check({"relay_tier_policy": {"v": 1}})
