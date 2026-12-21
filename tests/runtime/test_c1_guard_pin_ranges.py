"""A record row cannot carry a guard pin outside the range the guards can produce (label an internal lane, finding C1,
third part of the review's smallest fix). A defence that does not depend on signatures: whatever the origin
of a record, a replay refuses a clip scale outside (0, 1], a negative or non-finite class weight and a
router mean weight outside [0, 1] when it parses the row, before any arithmetic."""
from __future__ import annotations

import math

import pytest

from mesh.runtime.trunk_syncer.wire import ACCEPTED, Contributor, WireError


def _row(cls: str, **pins) -> Contributor:
    return Contributor(node_id=7, incarnation=1, offer_id="o-7", c_tokens=24, c_steps=24, weight=1.0,
                       per_class={cls: {"g_norm": 1.0, "e_norm": 0.0, "n_used": 1.0, "s_debt": 0.0, **pins}},
                       disposition=ACCEPTED, step_s=0.25, density=0.125)


@pytest.mark.parametrize("cls, pins", [
    ("rda", {"guard_clip_scale": 0.5}), ("avg", {"guard_clip_scale": 1.0, "guard_weight": 0.25}),
    ("router_avg", {"guard_clip_scale": 0.7, "guard_router_weight": 0.2}), ("router_avg", {"guard_router_weight": 1.0}),
    ("router_avg", {"guard_router_weight": 0.0}), ("rda", {}),
])
def test_pins_the_guards_can_produce_are_accepted(cls, pins):
    assert _row(cls, **pins).accepted


@pytest.mark.parametrize("cls, pins", [
    ("avg", {"guard_clip_scale": -999.0}), ("avg", {"guard_clip_scale": 0.0}), ("avg", {"guard_clip_scale": 1.5}),
    ("avg", {"guard_clip_scale": math.nan}), ("rda", {"guard_weight": -1.0}), ("rda", {"guard_weight": math.inf}),
    ("router_avg", {"guard_router_weight": 50.0}), ("router_avg", {"guard_router_weight": 1e9}),
    ("router_avg", {"guard_router_weight": -0.1}), ("router_avg", {"guard_clip_scale": 6.0, "guard_router_weight": 0.2}),
])
def test_pins_outside_what_the_guards_can_produce_are_refused(cls, pins):
    with pytest.raises(WireError):
        _row(cls, **pins)
