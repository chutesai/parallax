"""The rule of ``fleet_provider._session_proof_while_the_first_view_is_awaited`` (the interplay with real
relays and a real learner is tests/node_supervisor/test_learner_session_lapsed_before_the_rank.py).

* a run without the learner tier has no session client: nothing is called, nothing is said;
* the session client is asked for its proof at most once a second, however often the view read fails;
* a proof call that opened a new session (the nonce changed) is said once, with its count;
* a proof call that raises does not end the wait.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.runtime import fleet_provider as FP


class _Client:
    def __init__(self, lapsed=False, fail=False):
        self._nonce, self.calls, self.lapsed, self.fail = b"n0", 0, lapsed, fail

    def proof(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("relay unreachable")
        if self.lapsed:                      # what LearnerSessionClient.heartbeat does with a lapsed session
            self._nonce, self.lapsed = b"n%d" % self.calls, False
        return b"proof"


def _session(client):
    sink = SimpleNamespace(learner_session_client=client,
                           current_learner_proof=(lambda: None if client is None else client.proof()))
    return SimpleNamespace(sink=sink)


def _ask(session, state, at, said):
    return FP._session_proof_while_the_first_view_is_awaited(session, state, clock=lambda: at, say=said.append)


def test_without_a_session_client_nothing_happens():
    said, state = [], {}
    assert _ask(_session(None), state, 10.0, said) is False
    assert _ask(SimpleNamespace(), {}, 10.0, said) is False
    assert said == []


def test_a_live_session_is_asked_at_most_once_a_second_and_nothing_is_said():
    client, said, state = _Client(), [], {}
    for at in (10.0, 10.01, 10.5, 10.99):
        assert _ask(_session(client), state, at, said) is False
    assert client.calls == 1
    assert _ask(_session(client), state, 11.0, said) is False
    assert client.calls == 2 and said == []


def test_a_lapsed_session_is_opened_again_and_said_once():
    client, said, state = _Client(lapsed=True), [], {}
    assert _ask(_session(client), state, 10.0, said) is True
    assert client._nonce != b"n0" and len(said) == 1 and "LEARNER_SESSION_OPENED_AGAIN_BEFORE_THE_RANK opens=1" in said[0]
    assert _ask(_session(client), state, 12.0, said) is False and len(said) == 1


def test_a_failing_proof_call_does_not_end_the_wait():
    client, said, state = _Client(fail=True), [], {}
    assert _ask(_session(client), state, 10.0, said) is False
    assert _ask(_session(client), state, 11.5, said) is False
    assert client.calls == 2 and said == []
