"""A learner whose supervisor has no usable head must wait, not end.

What happened on real hardware (run a hardware run, 2026-12-16): all three relays were gone from 04:16:48Z.
The learner's rank asks its supervisor for its authorization between the microbatches of a step
(``PermissionCheck``). The supervisor, holding no usable head, refused with ``HEAD_STALE``. The rank
asked again every 10 ms for one read budget (the run's ``rpc_query_deadline_ms``) and then raised:
``NativeExecution.step failed (DynError: HEAD_STALE: rank request refused)``, rank exit 3, supervisor
exit 37 at 04:25:49Z. No relay returning later could have helped: the process was gone.

With ``legacy_trunk_home.outage.relay_loss_wait_s`` sealed, the same read holds the step, asks once a
second for up to the sealed time, prints an alarm and a health line, and continues with the first
usable reply. A status that is not transient still ends the read at once.

The stand-in for the supervisor is a callable that refuses as the real one does (``DynError`` with the
real status) for a set time and then answers.
"""
from __future__ import annotations

import json
import threading
import time

import pytest

from mesh.control import trunk_outage
from mesh.runtime import join_provider as JP
from mesh.wire.status import DynError, DynStatus as D


class _Supervisor:
    """Refuses with ``status`` until ``back_at`` (monotonic), then answers."""

    def __init__(self, outage_s, status=D.HEAD_STALE):
        self.back_at = time.monotonic() + outage_s
        self.status = status
        self.calls = 0

    def observe(self, deadline):
        self.calls += 1
        if time.monotonic() < self.back_at:
            raise DynError(self.status, 'rank request refused', origin='remote')
        return {'fence_status': int(D.OK), 'clock': 1}


def test_cause_the_old_read_ends_after_one_read_budget():
    """The path of the incident, unchanged for a run that does not seal the wait."""
    sup = _Supervisor(outage_s=1.0)
    deadline = time.monotonic() + 0.3
    with pytest.raises(DynError) as err:
        JP._retry_read(lambda: sup.observe(deadline), 0.3, channel_errors=True, deadline=deadline)
    assert err.value.status == D.HEAD_STALE
    assert sup.calls > 10  # it asked every 10 ms


def test_the_sealed_wait_outlives_the_read_budget_and_resumes_by_itself():
    sup = _Supervisor(outage_s=1.0)
    lines = []
    t0 = time.monotonic()
    out = JP._read_through_relay_loss(sup.observe, 0.3, 30, emit=lines.append,
                                      alarm_after_s=0.2, alarm_every_s=0.4, pause_s=0.05)
    waited = time.monotonic() - t0
    assert out == {'fence_status': int(D.OK), 'clock': 1}
    assert 1.0 <= waited < 2.0
    assert sup.calls < 40, 'one question per pause, not one per 10 ms'
    alarms = [ln for ln in lines if ln.startswith('relay_loss_ALARM')]
    assert len(alarms) >= 2 and 'status=HEAD_STALE' in alarms[0] and 'training held' in alarms[0]
    health = [json.loads(ln.split(' ', 1)[1]) for ln in lines if ln.startswith('LEARNER_HEALTH ')]
    assert health[0]['control']['state'] == 'relays_unreachable' and health[0]['control']['pause'] is True
    assert health[-1]['control']['state'] == 'ok'
    assert any(ln.startswith('relay_loss_CLEARED waited_s=') for ln in lines)


@pytest.mark.parametrize('status', [D.HEAD_STALE, D.HEAD_BELOW_FLOOR, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER])
def test_every_transient_refusal_is_waited_out(status):
    sup = _Supervisor(outage_s=0.3, status=status)
    assert JP._read_through_relay_loss(sup.observe, 0.2, 30, emit=lambda _t: None, pause_s=0.05)['clock'] == 1


def test_a_closed_rank_channel_is_waited_out_too():
    state = {'n': 0}

    def observe(deadline):
        state['n'] += 1
        if state['n'] < 4:
            raise BrokenPipeError('rank channel')
        return {'ok': True}

    assert JP._read_through_relay_loss(observe, 0.2, 30, emit=lambda _t: None, pause_s=0.02) == {'ok': True}


def test_the_wait_is_bounded_and_ends_with_the_last_refusal():
    sup = _Supervisor(outage_s=60)
    lines = []
    t0 = time.monotonic()
    with pytest.raises(DynError) as err:
        JP._read_through_relay_loss(sup.observe, 0.2, 0.6, emit=lines.append, alarm_after_s=0.1, pause_s=0.05)
    assert err.value.status == D.HEAD_STALE
    assert 0.6 <= time.monotonic() - t0 < 1.5
    assert any(ln.startswith('relay_loss_GAVE_UP') for ln in lines)


@pytest.mark.parametrize('status', [D.REFUSED_STATE, D.INCARNATION_STALE, D.REVOKED])
def test_a_refusal_that_is_not_transient_ends_the_read_at_once(status):
    """A fenced or revoked learner must not train on: only "no usable head" is waited out."""
    sup = _Supervisor(outage_s=60, status=status)
    t0 = time.monotonic()
    with pytest.raises(DynError) as err:
        JP._read_through_relay_loss(sup.observe, 0.2, 30, emit=lambda _t: None, pause_s=0.05)
    assert err.value.status == status and sup.calls == 1 and time.monotonic() - t0 < 0.5


def test_a_reply_that_arrives_after_its_deadline_is_not_used():
    state = {'n': 0}

    def observe(deadline):
        state['n'] += 1
        if state['n'] == 1:
            time.sleep(0.25)  # later than the 0.1 s attempt budget
            return {'stale': True}
        return {'fresh': True}

    assert JP._read_through_relay_loss(observe, 0.1, 30, emit=lambda _t: None, pause_s=0.02) == {'fresh': True}


def test_a_cancelled_rank_leaves_the_wait():
    sup = _Supervisor(outage_s=60)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(DynError) as err:
        JP._read_through_relay_loss(sup.observe, 0.2, 30, cancel=cancel, emit=lambda _t: None, pause_s=0.05)
    assert err.value.status == D.RETRY_UNAVAILABLE and time.monotonic() - t0 < 1.0


def test_the_wait_is_a_sealed_field_and_absent_by_default():
    assert trunk_outage.validate({'relay_loss_wait_s': 1800}) == {'relay_loss_wait_s': 1800}
    assert trunk_outage.parse_flag('relay_loss_wait_s=1800') == {'relay_loss_wait_s': 1800}
    for bad in (59, 86401, 1800.0, '1800', True):
        with pytest.raises(ValueError):
            trunk_outage.validate({'relay_loss_wait_s': bad})
    # It configures the rank's read, not the trunk client.
    assert trunk_outage.learner_fields({'outage': {'relay_loss_wait_s': 1800}}) == {}
    assert JP._sealed_relay_loss_wait_s({'legacy_trunk_home': {'outage': {'relay_loss_wait_s': 1800}}}) == 1800
    for absent in ({}, {'legacy_trunk_home': {}}, {'legacy_trunk_home': {'outage': {}}},
                   {'legacy_trunk_home': {'outage': {'max_local_steps': 26, 'stall_alarm_s': 720}}}):
        assert JP._sealed_relay_loss_wait_s(absent) is None


# --- the second path of the same loss, seen on real hardware (run a hardware run, 2026-12-16 06:57:12Z) ---
# 34 s after its relays had gone the rank finished an optimizer step; the check after the step asked the
# supervisor for its mandatory providers (``TrainerMounts``) and got "not ready, missing
# owner-capture-fold-install": ``NativeExecution.step failed (DynError: RETRY_UNAVAILABLE: mandatory
# trainer providers unavailable ...)``, "native backend reported unhealthy", supervisor exit 37.

class _MountsClient:
    """The rank's bridge client, as far as ``require_mounts`` uses it; the real provider class runs."""

    def __init__(self, not_ready_s):
        self.back_at = time.monotonic() + not_ready_s
        self.endpoint = type('E', (), {'cancel': threading.Event()})()
        self.calls = 0

    def request(self, op, body):
        assert op == 'TrainerMounts'
        self.calls += 1
        if time.monotonic() < self.back_at:
            return {'ready': False, 'missing': ['owner-capture-fold-install']}
        return {'ready': True, 'missing': []}


def _fleet(client, outage):
    from mesh.runtime.fleet_provider import RankFleetProvider
    fleet = RankFleetProvider(client)
    fleet.run = {'legacy_trunk_home': {'outage': outage}} if outage is not None else {}
    return fleet


def test_cause_providers_not_ready_ends_the_step_at_once_without_the_sealed_wait():
    client = _MountsClient(not_ready_s=1.0)
    with pytest.raises(DynError) as err:
        _fleet(client, None).require_mounts()
    assert err.value.status == D.RETRY_UNAVAILABLE and 'owner-capture-fold-install' in str(err.value)
    assert client.calls == 1


def test_providers_not_ready_is_waited_out_with_the_sealed_wait(capsys):
    client = _MountsClient(not_ready_s=1.2)
    t0 = time.monotonic()
    _fleet(client, {'relay_loss_wait_s': 60}).require_mounts()
    assert 1.2 <= time.monotonic() - t0 < 4.0 and client.calls >= 2
    assert 'relay_loss' not in capsys.readouterr().out, 'under 5 s: no alarm yet'


def test_providers_wait_ends_when_the_rank_is_cancelled():
    client = _MountsClient(not_ready_s=60)
    threading.Timer(0.3, client.endpoint.cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(DynError):
        _fleet(client, {'relay_loss_wait_s': 60}).require_mounts()
    assert time.monotonic() - t0 < 2.0


# --- the third path, seen on real hardware (run a hardware run, 2026-12-16 08:48:59Z) ---
# Two relays had been killed and were serving again 5 s later (the sealed staging reuse). A grant request
# of the learner had been in flight; its re-ask to the grants leader, 2 s after that relay's return, was
# refused: "GRANT_UNKNOWN_COMMIT_RESOLVED method=Issue ... via=leader_refusal status=REFUSED_AUTH", then
# CANON_PRODUCER_FAULT, the step failed and the supervisor exited 37. The relays had come back INSIDE the
# learner's session lease; a slow restart (minutes) had never shown this (drills A and B on a hardware run).

class _Leader:
    """The grants leader as the rank's transport sees it: replies (status, body) to the re-asked request."""

    def __init__(self, refuse_s, status=D.REFUSED_AUTH):
        self.until = time.monotonic() + refuse_s
        self.status, self.calls, self.bodies = status, 0, []

    def request(self, method, body, deadline=None):
        self.calls += 1
        self.bodies.append(dict(body))
        if time.monotonic() < self.until:
            return {'status': int(self.status), 'body': {}}
        return {'status': int(D.OK), 'body': {'granted': True}}


def _transport(leader, wait_s):
    try:
        return JP.RankGrantTransport(leader.request, submit_budget_s=5, deadline_request=leader.request,
                                     stale_proof_wait_s=wait_s, stale_proof_pause_s=0.1)
    except TypeError:  # the transport before the fix has no such wait: it runs as it was
        return JP.RankGrantTransport(leader.request, submit_budget_s=5, deadline_request=leader.request)


def test_cause_a_grant_refused_for_authorization_ends_at_once_without_the_sealed_wait():
    leader = _Leader(refuse_s=0.5)
    with pytest.raises(DynError) as err:
        _transport(leader, 0.0)._resolve_via_leader('Issue', {'request_seq': 5})
    assert err.value.status == D.REFUSED_AUTH and leader.calls == 1


def test_a_stale_session_proof_is_waited_out_and_the_same_request_is_asked_again():
    leader = _Leader(refuse_s=0.5)
    t0 = time.monotonic()
    reply = _transport(leader, 5.0)._resolve_via_leader('Issue', {'request_seq': 5})
    assert reply.status == D.OK and reply.body == {'granted': True}
    assert 0.5 <= time.monotonic() - t0 < 2.0 and leader.calls >= 3
    assert all(body == {'request_seq': 5} for body in leader.bodies), 'the identity of the request must not change'


def test_a_learner_that_stays_refused_ends_after_the_bound():
    leader = _Leader(refuse_s=60)
    t0 = time.monotonic()
    with pytest.raises(DynError) as err:
        _transport(leader, 0.6)._resolve_via_leader('Issue', {'request_seq': 5})
    assert err.value.status == D.REFUSED_AUTH and 0.6 <= time.monotonic() - t0 < 2.0


def test_another_refusal_is_not_waited_out():
    leader = _Leader(refuse_s=60, status=D.REVOKED)
    with pytest.raises(DynError) as err:
        _transport(leader, 5.0)._resolve_via_leader('Issue', {'request_seq': 5})
    assert err.value.status == D.REVOKED and leader.calls == 1


# --- the fourth path, seen on real hardware (run a hardware run, 2026-12-16 09:14:5xZ) ---
# The learner had held its step for five minutes without relays (alarm, health line, GPU idle). When the
# relays were back, the supervisor's first view request was refused by them ("TrainerMounts refused:
# REFUSED_AUTH: current PullView refused"): started again, they knew no session of this learner yet.
# The wait took that for a final refusal and the rank ended, five seconds after the relays' return.

class _ReturningRelays:
    """HEAD_STALE while the relays are away, REFUSED_AUTH until the session is open again, then an answer."""

    def __init__(self, away_s, stale_session_s):
        t = time.monotonic()
        self.back_at, self.session_at, self.calls = t + away_s, t + away_s + stale_session_s, 0

    def observe(self, deadline):
        self.calls += 1
        now = time.monotonic()
        if now < self.back_at:
            raise DynError(D.HEAD_STALE, 'rank request refused', origin='remote')
        if now < self.session_at:
            raise DynError(D.REFUSED_AUTH, 'rank request refused', origin='remote')
        return {'ready': True}


def test_the_refusal_of_just_returned_relays_is_waited_out():
    sup = _ReturningRelays(away_s=0.4, stale_session_s=0.5)
    lines = []
    out = JP._read_through_relay_loss(sup.observe, 0.3, 30, emit=lines.append, alarm_after_s=0.1,
                                      pause_s=0.05, stale_auth_s=5.0)
    assert out == {'ready': True}
    assert any(ln.startswith('relay_loss_AUTH_REFUSED') for ln in lines)
    assert any(ln.startswith('relay_loss_CLEARED') for ln in lines)


def test_a_learner_that_stays_refused_for_authorization_ends_after_the_bound_and_never_gets_an_answer():
    sup = _ReturningRelays(away_s=0.0, stale_session_s=60)
    lines = []
    t0 = time.monotonic()
    with pytest.raises(DynError) as err:
        JP._read_through_relay_loss(sup.observe, 0.3, 30, emit=lines.append, pause_s=0.05, stale_auth_s=0.5)
    assert err.value.status == D.REFUSED_AUTH and 0.5 <= time.monotonic() - t0 < 1.5
    assert any('giving up' in ln for ln in lines)
