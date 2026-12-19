"""A run cannot seal a relay-loss wait that the supervisor's own watchdog would cut short.

The supervisor ends a training process without progress after ``timing.T_rank`` whatever
``legacy_trunk_home.outage.relay_loss_wait_s`` says (unpublished engineering notes, item 11). Before this test's
fix nothing compared the two when a run was sealed: a run could promise its learners a wait of two hours
and end them after one.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mesh.control import trunk_outage
from ops.launch.fine3 import launch_common

TIMING = {"T_hb": 10_000, "T_rank": 7_200_000}


def test_a_wait_below_the_watchdog_is_sealed_as_given():
    args = SimpleNamespace(trunk_outage="relay_loss_wait_s=3600")
    assert launch_common._sealed_trunk_outage(args, {}, timing=TIMING) == {"relay_loss_wait_s": 3600}


@pytest.mark.parametrize("wait_s", [7200, 7201, 86400])
def test_a_wait_that_reaches_the_watchdog_is_refused_when_the_run_is_sealed(wait_s):
    args = SimpleNamespace(trunk_outage=f"relay_loss_wait_s={wait_s}")
    with pytest.raises(ValueError, match="T_rank"):
        launch_common._sealed_trunk_outage(args, {}, timing=TIMING)
    with pytest.raises(ValueError, match="T_rank"):
        launch_common._sealed_trunk_outage(SimpleNamespace(trunk_outage=None), {"outage": {"relay_loss_wait_s": wait_s}}, timing=TIMING)


def test_a_run_without_the_field_is_not_looked_at():
    args = SimpleNamespace(trunk_outage="stall_alarm_s=720")
    assert launch_common._sealed_trunk_outage(args, {}, timing={"T_rank": 1}) == {"stall_alarm_s": 720}
    assert launch_common._sealed_trunk_outage(SimpleNamespace(trunk_outage=None), {}, timing={"T_rank": 1}) is None


def test_the_rule_itself():
    trunk_outage.check_against_timing({"relay_loss_wait_s": 7199}, TIMING)
    trunk_outage.check_against_timing(None, TIMING)
    trunk_outage.check_against_timing({"relay_loss_wait_s": 7200}, {})
    with pytest.raises(ValueError, match="7200 s"):
        trunk_outage.check_against_timing({"relay_loss_wait_s": 7200}, TIMING)
