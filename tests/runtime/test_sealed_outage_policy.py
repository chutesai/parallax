"""The run's sealed trunk-outage policy: ``legacy_trunk_home.outage``.

A run that does not seal the map gives every learner the old behaviour; a run that seals it gives every
learner the same outage handling. Nothing here is read from the environment.
"""
from __future__ import annotations

import dataclasses
import json
import threading

import pytest

from mesh.control import trunk_authority as ta
from mesh.runtime import legacy_trunk_binding as binding
from mesh.runtime.trunk_syncer.learner import LearnerConfig
from mesh.wire.status import DynError

LAUNCH = {"replay_earlier_terms": True, "fetch_budget_pct": 300, "fetch_cooldown_s": 300, "stall_alarm_s": 420,
          "unmerged_alarm_s": 1500, "rebuild_stale_offers_s": 330, "max_local_steps": 26}


def _run(**extra) -> dict:
    policy = ta.lambda_profile_policy(run_id="ab" * 16, relays=["127.0.0.1:1"], expert_lane=False)
    policy.update(extra)
    return {"trunk_authority": "legacy_home", "legacy_trunk_home": policy}


def test_a_run_may_seal_the_outage_map_and_every_learner_reads_it():
    policy = ta.validate(_run(outage=dict(LAUNCH)))
    cfg = binding.learner_config_from_policy(policy)
    assert cfg.replay_earlier_terms is True
    assert (cfg.fetch_budget_pct, cfg.fetch_cooldown_s) == (300, 300.0)
    assert (cfg.stall_alarm_s, cfg.unmerged_alarm_s, cfg.rebuild_stale_offers_s) == (420.0, 1500.0, 330.0)
    assert cfg.outage_max_local_steps == 26


def test_without_the_map_the_learner_configuration_is_the_old_one():
    policy = ta.validate(_run())
    assert "outage" not in policy
    cfg = binding.learner_config_from_policy(policy)
    defaults = LearnerConfig()
    for name in ("replay_earlier_terms", "fetch_budget_pct", "fetch_cooldown_s", "stall_alarm_s", "unmerged_alarm_s",
                 "rebuild_stale_offers_s", "outage_max_local_steps"):
        assert getattr(cfg, name) == getattr(defaults, name), name
    assert not defaults.replay_earlier_terms and defaults.fetch_budget_pct == 0 and defaults.stall_alarm_s == 0
    assert defaults.rebuild_stale_offers_s == 0 and defaults.outage_max_local_steps == 0


@pytest.mark.parametrize("bad", [
    {"stall_alarm_s": 420.0},                    # no floats in a canonical run object
    {"stall_alarm_s": 5},
    {"rebuild_stale_offers_s": 300},             # not above the homes' 300 s signature window
    {"max_local_steps": 26},                     # a pause needs the stall detection
    {"fetch_cooldown_s": 300},
    {"replay_earlier_terms": 1},
    {"anything_else": True},
    [],
])
def test_a_malformed_map_is_refused(bad):
    with pytest.raises(DynError):
        ta.validate(_run(outage=bad))


def test_rebuilding_offers_needs_homes_that_check_signature_age():
    with pytest.raises(DynError, match="auth_mode"):
        ta.validate(_run(outage={"rebuild_stale_offers_s": 330}, auth_mode="none"))


def test_the_control_plane_flag_is_the_map():
    from mesh.control import trunk_outage as to
    text = ("replay_earlier_terms=on,fetch_budget_pct=300,fetch_cooldown_s=300,stall_alarm_s=420,"
            "unmerged_alarm_s=1500,rebuild_stale_offers_s=330,max_local_steps=26")
    assert to.parse_flag(text) == LAUNCH
    assert to.parse_flag(None) is None and to.parse_flag("") is None
    with pytest.raises(ValueError):
        to.parse_flag("stall_alarm_s")
    with pytest.raises(ValueError):
        to.parse_flag("unknown=1")


class _Learner:
    """Stands in for the trunk learner's pause signal only: due for ``ticks`` looks, then not."""

    _outage_enabled = True

    def __init__(self, ticks):
        self.ticks = ticks
        self.evaluated = 0

    def pause_due(self):
        return self.ticks > 0

    def evaluate_health(self):
        self.evaluated += 1
        self.ticks -= 1
        return self.health()

    def health(self):
        return {"state": "trunk_stalled" if self.ticks > 0 else "ok", "pause": self.ticks > 0}


def _adapter(learner):
    adapter = object.__new__(binding.LegacyTrunkAdapter)
    adapter.learner = learner
    adapter._stopped = False
    adapter._last_step_t = None
    return adapter


def test_the_trainer_waits_while_a_pause_is_due_and_installs_what_arrives(capsys):
    learner = _Learner(ticks=3)
    adapter = _adapter(learner)
    swaps = []
    waited = adapter._pause_while_trunk_is_gone(41, swap=lambda: swaps.append(1), sleep_s=0.01)
    assert waited > 0.0 and len(swaps) == 3 and learner.evaluated == 3
    out = capsys.readouterr().out
    assert out.count("trunk_PAUSED ") == 1 and out.count("trunk_RESUMED ") == 1
    health_lines = [json.loads(line.split(" ", 1)[1]) for line in out.splitlines() if line.startswith("LEARNER_HEALTH ")]
    assert [h["trunk"]["state"] for h in health_lines] == ["trunk_stalled", "ok"]


def test_no_pause_is_no_wait_and_no_line(capsys):
    adapter = _adapter(_Learner(ticks=0))
    assert adapter._pause_while_trunk_is_gone(41, swap=lambda: None, sleep_s=0.01) == 0.0
    assert capsys.readouterr().out == ""


def test_a_stop_request_ends_the_pause():
    learner = _Learner(ticks=10**9)
    adapter = _adapter(learner)
    threading.Timer(0.2, lambda: setattr(adapter, "_stopped", True)).start()
    assert 0.1 < adapter._pause_while_trunk_is_gone(41, swap=lambda: None, sleep_s=0.01) < 5.0


def test_the_pause_is_taken_after_the_step_is_accounted_not_inside_its_deadline():
    """The training loop checks a step's deadline after the trunk adapter's step hook; a wait of minutes
    inside that hook would fail the step. The wait is taken where a local checkpoint is taken."""
    import inspect

    from mesh.runtime import fleet_provider

    source = inspect.getsource(fleet_provider)
    hook = source.index("self._trunk_adapter.after_optimizer_step(")
    deadline = source.index("budget.check()", hook)
    checkpoint = source.index("self._checkpoint_hook(self._steps()", hook)
    pause = source.index("pause_while_trunk_is_gone", hook)
    assert hook < deadline < checkpoint < pause
    step_hook = inspect.getsource(binding.SparkLegacyTrunkAdapter.after_optimizer_step)
    assert "_pause_while_trunk_is_gone" not in step_hook


def test_the_adapter_pause_entry_installs_through_its_own_swap():
    learner = _Learner(ticks=2)
    learner.reset_step_clock = lambda: setattr(learner, "clock_reset", True)
    adapter = _adapter(learner)
    swaps = []
    adapter.swap_ready_installs = lambda *, step=None: swaps.append(step) or []
    assert adapter.pause_while_trunk_is_gone(7) > 0.0
    assert swaps == [7, 7] and learner.clock_reset is True
