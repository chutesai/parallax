"""While the fleet is unreachable or paused the learner says so in plain words, once a minute:
holding, since when, that nothing is wrong with the machine, when it gives up.

The plain lines come from the real outage states as the rank prints them: the real relay-loss wait
of ``join_provider`` (``LEARNER_HEALTH {"control": {"state": "relays_unreachable"...}}``) and the real
trunk learner's health (``{"trunk": {"state": "trunk_stalled"...}}``), read by the real rank log reader
with the supervisor's hooks."""
from __future__ import annotations

import json
import os
import time

import pytest

from mesh.node_supervisor import phase_says, volunteer_says as says
from mesh.node_supervisor.rank_log import RankLog
from mesh.node_supervisor.supervisor import _State, _note_learner_health
from mesh.runtime import join_provider as JP
from mesh.wire.status import DynError, DynStatus as D


def _wait(cond, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _reader(tmp_path, out):
    state = _State()
    log = RankLog(tmp_path / "rank0.log", lambda: (), on_health=lambda body: _note_learner_health(state, 0, body),
                  **phase_says.rank_log_hooks(state, 0, out.append))
    return state, log


def test_relays_unreachable_is_said_as_holding_and_then_as_resumed(tmp_path):
    out: list[str] = []
    state, log = _reader(tmp_path, out)
    clock = [0.0]
    answers = {"n": 0}

    def observe(_deadline):
        answers["n"] += 1
        if clock[0] < 200.0:
            raise DynError(D.RETRY_UNAVAILABLE, "no usable head")
        return "authorized"

    class _Cancel:
        def is_set(self):
            return False

        def wait(self, seconds):
            clock[0] += 20.0          # the wait between two questions, on the test's clock

    got = JP._read_through_relay_loss(
        observe, 1.0, 3600.0, cancel=_Cancel(), clock=lambda: clock[0],
        emit=lambda text: os.write(log.write_fd, (text + "\n").encode()), alarm_after_s=5.0, alarm_every_s=60.0)
    assert got == "authorized"
    assert _wait(lambda: any("resumed" in line for line in out)), out
    log.close()
    holding = [line for line in out if line.startswith("LEARNER: holding: the fleet cannot be reached")]
    assert holding, out
    assert "Nothing is wrong with your machine" in holding[0] and "resumes by itself" in holding[0]
    assert "still away at" in holding[0]                     # when it gives up (the sealed wait)
    assert any(line.startswith("LEARNER: resumed after holding") for line in out)
    assert state.snapshot()["learner_health"]["0"] == {"control": {"state": "ok", "waited_s": 200.0}}


def test_a_full_trunk_stall_and_an_operator_pause_are_said_and_partial_stalls_are_not(tmp_path):
    out: list[str] = []
    _state, log = _reader(tmp_path, out)

    def health(body):
        os.write(log.write_fd, ("LEARNER_HEALTH " + json.dumps(body) + "\n").encode())

    health({"trunk": {"state": "trunk_stalled_partial", "for_s": 900.0, "pause": False}})
    health({"trunk": {"state": "trunk_stalled", "for_s": 720.0, "pause": True}})
    assert _wait(lambda: any("published no model update" in line for line in out)), out
    assert not any("partial" in line for line in out)
    health({"trunk": {"state": "ok", "pause": False}})
    assert _wait(lambda: any("resumed after holding" in line for line in out)), out
    health({"control": {"state": "operator_pause", "since_unix": time.time() - 600.0}})
    assert _wait(lambda: any("the operators paused the whole run" in line for line in out)), out
    log.close()
    paused = [line for line in out if "operators paused" in line][0]
    assert "(10 min ago)" in paused and "Nothing is wrong with your machine" in paused


def test_holding_is_said_at_most_once_a_minute_and_the_function_for_other_lanes():
    lines: list[str] = []
    t0 = 1_000_000.0
    assert says.holding("operator_pause", t0, now=t0 + 5, out=lines.append)
    assert says.holding("operator_pause", t0, now=t0 + 30, out=lines.append) is None
    assert says.holding("operator_pause", t0, now=t0 + 66, out=lines.append)
    assert len(lines) == 2 and lines[1].startswith("LEARNER: holding: the operators paused the whole run")
    assert says.is_holding("operator_pause")
    assert "resumed after holding" in says.resumed("operator_pause", now=t0 + 120, out=lines.append)
    assert says.resumed("operator_pause", out=lines.append) is None and not says.is_holding("operator_pause")
