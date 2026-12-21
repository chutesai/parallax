"""The grant queue's bound is the sealed ``relay_tier_policy.wide_area.grant_queue_ms`` when the run seals it,
and the fixed 4.2 s it always was when the run does not (mesh/runtime/backbone/dyn_handlers/g.py).

The rule behind the refusals at exactly 4.2 s seen with the control store's voters in three regions
(an unpublished measurement: "g.complete returned
REFUSED_DEADLINE stage=batch elapsed_s=4.195"): ``min(4.2, 0.85 x limits.rpc_query_deadline_ms)``, a literal.
"""
import time
from types import SimpleNamespace

import pytest

from mesh.control import wide_area as W
from mesh.runtime.backbone.dyn_handlers.g import GrantGroupCommitter


def bound(ro) -> float:
    now = time.monotonic()
    return GrantGroupCommitter._effective_deadline(SimpleNamespace(ro=ro), now + 60.0, now) - now


def test_unsealed_the_bound_is_the_fixed_one_whatever_the_query_deadline():
    assert bound({"limits": {"rpc_query_deadline_ms": 5000}}) == pytest.approx(4.2)
    assert bound({"limits": {"rpc_query_deadline_ms": 15000}}) == pytest.approx(4.2)     # the simulator's sealed 15 s
    assert bound({"limits": {"rpc_query_deadline_ms": 540000}, "relay_tier_policy": {"v": 1}}) == pytest.approx(4.2)
    assert bound({"limits": {"rpc_query_deadline_ms": 2000}}) == pytest.approx(1.7)      # 0.85 of a short deadline


def test_sealed_the_bound_follows_the_sealed_field_and_stays_under_the_query_deadline():
    def ro(ms, query=15000):
        return {"limits": {"rpc_query_deadline_ms": query}, "relay_tier_policy": {"v": 1, "wide_area": {"v": 1, "grant_queue_ms": ms}}}
    assert bound(ro(10000)) == pytest.approx(10.0)
    assert bound(ro(10000, query=5000)) == pytest.approx(4.25)        # never above 0.85 of the sealed query deadline
    assert bound(ro(1000)) == pytest.approx(1.0)
    # the caller's own deadline still wins when it is nearer
    now = time.monotonic()
    assert GrantGroupCommitter._effective_deadline(SimpleNamespace(ro=ro(10000)), now + 2.0, now) - now == pytest.approx(2.0)


def test_the_field_is_sealed_closed():
    assert W.value({"relay_tier_policy": {"v": 1}}, "grant_queue_ms") is None
    for bad in (999, 30001, True, "5000", 4200.0):
        with pytest.raises(Exception):
            W.validate({"v": 1, "grant_queue_ms": bad})
    W.validate({"v": 1, "grant_queue_ms": 12000})
