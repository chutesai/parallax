"""The rank bridge's opening on a busy host: the head moves while the run is validated again.

Seen with real processes on the loaded shared host (an unpublished measurement): the second learner of
the production-shape document was admitted, its boot was accepted, and 21 s after its start its supervisor
ended ``class=join status=HEAD_BELOW_FLOOR``: opening the rank bridge validates the run once more and requires
that the head held at the end is the head it started from, and the relays had signed a new head meanwhile.

``SupervisorConfig.rank_bridge_attempts`` (local to the node, default 1: as before) lets the supervisor make
that whole validation again. These tests are of the supervisor's own function only, with an opener that
refuses as the real one does. The real opening was NOT run with the option on.
"""
from __future__ import annotations

import dataclasses
import threading

import pytest

from mesh.node_supervisor import SupervisorConfig
from mesh.node_supervisor import supervisor
from mesh.wire.status import DynError, DynStatus


class Opener:
    def __init__(self, refusals, status=DynStatus.HEAD_BELOW_FLOOR):
        self.calls, self.refusals, self.status = 0, refusals, status

    def __call__(self, ctx, result):
        self.calls += 1
        if self.calls <= self.refusals:
            raise DynError(self.status, "committed join inputs")
        return ("bridge", ctx, result)


def _open(opener, attempts, said):
    return supervisor._open_rank_bridge_while_the_head_holds(
        opener, "ctx", "result", attempts=attempts, stop=threading.Event(), say=said.append)


def test_the_default_is_one_attempt_and_the_refusal_is_raised_as_before():
    fields = {f.name: f.default for f in dataclasses.fields(SupervisorConfig)}
    assert fields["rank_bridge_attempts"] == 1
    opener, said = Opener(refusals=1), []
    with pytest.raises(DynError) as refused:
        _open(opener, 1, said)
    assert refused.value.status is DynStatus.HEAD_BELOW_FLOOR and opener.calls == 1 and said == []


def test_asked_for_the_validation_is_made_again_and_each_time_is_said():
    opener, said = Opener(refusals=2), []
    assert _open(opener, 5, said) == ("bridge", "ctx", "result")
    assert opener.calls == 3
    assert [line.split(":")[0] for line in said] == ["RANK_BRIDGE_HEAD_MOVED attempt=1/5",
                                                     "RANK_BRIDGE_HEAD_MOVED attempt=2/5"]


def test_the_last_refusal_is_raised_and_no_other_refusal_is_ever_tried_again():
    opener, said = Opener(refusals=9), []
    with pytest.raises(DynError) as refused:
        _open(opener, 3, said)
    assert refused.value.status is DynStatus.HEAD_BELOW_FLOOR and opener.calls == 3 and len(said) == 2
    other, said = Opener(refusals=9, status=DynStatus.REFUSED_AUTH), []
    with pytest.raises(DynError) as refused:
        _open(other, 5, said)
    assert refused.value.status is DynStatus.REFUSED_AUTH and other.calls == 1 and said == []


def test_a_stop_ends_the_attempts():
    opener, said, stop = Opener(refusals=9), [], threading.Event()
    stop.set()
    with pytest.raises(DynError):
        supervisor._open_rank_bridge_while_the_head_holds(opener, "ctx", "result", attempts=5, stop=stop,
                                                          say=said.append)
    assert opener.calls == 1
