"""A learner whose supervisor has no usable head (after a control store stall) says so in one plain line and
asks less often (mesh/runtime/fleet_provider.py). Met on the first production run on hardware: 49,563 lines
``TrainerMounts refused: HEAD_STALE: committed join inputs`` at twenty a second.

Both changes are selected by the sealed ``legacy_trunk_home.outage.relay_loss_wait_s`` only.
"""
from __future__ import annotations

import io
import threading
import time
from types import SimpleNamespace

from mesh.runtime.fleet_provider import RankFleetProvider, SupervisorFleetProvider
from mesh.wire.status import DynError, DynStatus as D

SEALED = {"legacy_trunk_home": {"outage": {"relay_loss_wait_s": 3600}}}


def _supervisor(run_object):
    sup = object.__new__(SupervisorFleetProvider)
    sup.learner = SimpleNamespace(run_object=run_object)
    sup._refusal_lines, sup._refusal_lines_lock = {}, threading.Lock()
    return sup


def test_the_same_refusal_is_one_line_and_then_one_line_every_thirty_seconds():
    sup, out, now = _supervisor(SEALED), io.StringIO(), [1000.0]
    exc = DynError(D.HEAD_STALE, "committed join inputs")
    for _ in range(600):                      # thirty seconds at twenty a second
        sup._say_refusal("TrainerMounts", exc, clock=lambda: now[0], out=out)
        now[0] += 0.05
    lines = out.getvalue().splitlines()
    assert lines == ["[supervisor-fleet] TrainerMounts refused: HEAD_STALE HEAD_STALE: committed join inputs"], lines
    now[0] += 1.0
    sup._say_refusal("TrainerMounts", exc, clock=lambda: now[0], out=out)
    lines = out.getvalue().splitlines()
    assert len(lines) == 2 and "the same answer 599 more times in the last 31 s" in lines[1], lines
    # another question, or another answer, is said at once
    sup._say_refusal("Permission", exc, clock=lambda: now[0], out=out)
    sup._say_refusal("TrainerMounts", DynError(D.REFUSED_AUTH, "current PullView refused"), clock=lambda: now[0], out=out)
    assert len(out.getvalue().splitlines()) == 4


def test_without_the_sealed_key_every_refusal_is_printed_as_before():
    for run_object in ({}, {"legacy_trunk_home": {"outage": {}}}, None):
        sup, out = _supervisor(run_object), io.StringIO()
        for _ in range(50):
            sup._say_refusal("TrainerMounts", DynError(D.HEAD_STALE, "committed join inputs"), out=out)
        assert len(out.getvalue().splitlines()) == 50


def test_a_rank_that_keeps_being_refused_asks_once_a_second_not_five_times(capsys):
    """Real time: 20 s of a supervisor that refuses every read; the questions of the last 8 s are counted.
    Before: every turn of the wait asked for a whole second (every 250 ms) and then paused a second."""
    calls: list[float] = []
    cancel = threading.Event()

    def request(op, body):
        calls.append(time.monotonic())
        raise DynError(D.RETRY_UNAVAILABLE, "no usable accepted head")

    rank = object.__new__(RankFleetProvider)
    rank.run = {"legacy_trunk_home": {"outage": {"relay_loss_wait_s": 3600}}}
    rank.client = SimpleNamespace(request=request, endpoint=SimpleNamespace(cancel=cancel))
    t0 = time.monotonic()
    threading.Timer(20.0, cancel.set).start()
    try:
        rank.require_mounts()
    except DynError:
        pass
    end = time.monotonic()
    assert 19.0 <= end - t0 <= 30.0
    late = [t for t in calls if t >= end - 8.0]
    assert 4 <= len(late) <= 11, (len(late), len(calls))
    assert "relay_loss_ALARM" in capsys.readouterr().out


def test_a_head_that_moved_under_the_read_is_still_asked_again_inside_the_budget():
    """The back-off is for "no usable head" only. A transient answer the wait does NOT wait for
    (HEAD_BELOW_FLOOR: the head moved between two reads) must be asked again at once, also after many
    refusals: with the first form of the back-off (one question per turn) a learner ended at its join
    with ``HEAD_BELOW_FLOOR: committed join inputs`` (real-process runs a4, a4b)."""
    answers = [DynError(D.RETRY_UNAVAILABLE, "mandatory trainer providers unavailable")] * 8 + [
        DynError(D.HEAD_BELOW_FLOOR, "committed join inputs"), dict(ready=True, missing=[])]
    calls = []

    def request(op, body):
        calls.append(op)
        answer = answers[min(len(calls) - 1, len(answers) - 1)]
        if isinstance(answer, DynError):
            raise answer
        return answer

    rank = object.__new__(RankFleetProvider)
    rank.run = {"legacy_trunk_home": {"outage": {"relay_loss_wait_s": 3600}}}
    rank.client = SimpleNamespace(request=request, endpoint=SimpleNamespace(cancel=threading.Event()))
    rank.require_mounts()                   # returns: the moved head was asked about again and answered
    assert len(calls) == 10
