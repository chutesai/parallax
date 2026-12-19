"""A learner whose relays stood still must hold its next grant request and resume, not end (an internal work item item 2a).

The fault, from the real processes (``an unpublished measurement/``): two of three relays were stopped
for 45 s, longer than the learner's session lease. When they were continued the learner's corpus reader
(the producer thread of ``CanonFleetStream``) asked for its next grant with a session proof that had
expired meanwhile; the grants authority refused it (``DynGrant.Issue refused REFUSED_AUTH``, ``learner
session or vouch expired``); ``TrainerDataClient._issue_locked`` raised that refusal;
``_ensure_part_queue`` passed it on; the producer thread ended and kept it as its fault; the next ``pull``
raised it inside the training step; the rank reported itself unhealthy and the supervisor ended with
``RANK_FAILED`` (exit 37). The run seals ``outage.relay_loss_wait_s`` and the rank-to-supervisor transport
waits for exactly this refusal, but only for a request sent through ``RankGrantTransport.__call__``: a
native learner's request goes through the dispatch ticket and never reached that wait.

What is real here: ``CanonFleetStream._ensure_part_queue`` and ``_producer_loop`` and ``pull`` (the code
that ended the learner), the sealed map as ``trunk_outage.validate`` makes it, and the refusal exactly as
``mesh.data.trainer._refused`` makes it from a relay's reply. The grant client is a stand-in that refuses
a number of times and then grants; the real client, relays and grants authority are exercised by the
real-process driver (``ops/launch/fine3/prove_relay_authority_after_store_cut.py``).
"""
from __future__ import annotations

import queue
import threading

import pytest

from mesh.control import trunk_outage
from mesh.data import canon_stream as cs
from mesh.data.trainer import Reply, _refused
from mesh.wire.status import DynError, DynStatus as D


def _refusal(status=D.REFUSED_AUTH):
    """What ``TrainerDataClient._issue_locked`` raises for a refused Issue reply."""
    return _refused(Reply(status, {}))


class _Client:
    def __init__(self, refusals, *, make=_refusal):
        self.left, self.asks, self.make = refusals, 0, make
        self.state = {"ranges": {}}

    def issue(self):
        self.asks += 1
        if self.left > 0:
            self.left -= 1
            raise self.make()
        return {"range_id": "r-1", "parts": []}


def _stream(client, *, sealed_wait_s=600, fence_source=lambda: None, permission_source=lambda: None):
    stream = object.__new__(cs.CanonFleetStream)
    stream.pid, stream.inc, stream.client = "b" * 64, 1, client
    run = {"max_outstanding_ranges": 1}
    if sealed_wait_s is not None:
        run["legacy_trunk_home"] = {"outage": trunk_outage.validate({"relay_loss_wait_s": int(sealed_wait_s)})}
    stream.run_object = run
    stream._part_queue = []
    stream._stop_ev = threading.Event()
    stream._metrics_lock = threading.Lock()
    stream._fault_lock = threading.Lock()
    stream._fault = None
    stream.grant_retries = 0
    stream.persistent_grant_alarms = 0
    stream._grant_retry_initial_backoff_s = 0.01
    stream._grant_retry_max_backoff_s = 0.02
    stream._persistent_grant_alarm_attempts = 5
    stream._persistent_grant_alarm_s = 5.0
    stream._fence_source = fence_source
    stream._permission_source = permission_source
    stream._unfenced_auth_max_stall_s = 0.0
    stream._STALE_PROOF_PAUSE_S = 0.01
    stream._wait_training_permitted = lambda: True
    stream._enqueue_grant_parts = lambda grant, allow_resume_started=False: stream._part_queue.append(grant)
    return stream


def test_a_grant_request_refused_for_an_expired_session_proof_is_asked_again_within_the_sealed_wait(capsys):
    client = _Client(3)
    stream = _stream(client)
    assert stream._ensure_part_queue() is True
    assert client.asks == 4 and len(stream._part_queue) == 1
    out = capsys.readouterr().out
    assert "relay_loss_ALARM the relays refuse this learner" in out and "waiting_for='grant Issue'" in out
    assert "relay_loss_CLEARED" in out and "relay_loss_GAVE_UP" not in out


def test_the_producer_thread_survives_the_refusal_and_the_next_pull_does_not_raise():
    """The whole path that ended the learner: producer thread, its kept fault, ``pull``."""
    client = _Client(2)
    stream = _stream(client)
    stream._bootstrap_resume_and_held_ranges = lambda: None
    stream._ready_q = queue.Queue(maxsize=2)
    stream._abandoned_fatal = False
    stream._outstanding = None
    granted = threading.Event()

    def pack_one_batch():
        if stream._ensure_part_queue():
            granted.set()
            stream._stop_ev.set()
        return None

    stream._pack_one_batch = pack_one_batch
    thread = threading.Thread(target=stream._producer_loop, daemon=True)
    thread.start()
    thread.join(timeout=20)
    assert not thread.is_alive()
    assert stream._fault is None, f"the producer thread ended on {stream._fault!r}"
    assert granted.is_set() and client.asks == 3
    stream._stop_ev.clear()
    stream._stop_ev.set()
    assert stream.pull(timeout_s=0.01) is None  # raised the kept REFUSED_AUTH before


def test_a_refusal_that_outlasts_the_sealed_wait_is_raised_after_the_bound_and_not_before(monkeypatch, capsys):
    client = _Client(10 ** 6)
    stream = _stream(client, sealed_wait_s=60)
    stream._STALE_PROOF_PAUSE_S = 0.0
    now = [1000.0]

    def monotonic():
        now[0] += 5.0
        return now[0]

    monkeypatch.setattr(cs.time, "monotonic", monotonic)
    with pytest.raises(DynError) as caught:
        stream._ensure_part_queue()
    assert caught.value.status == D.REFUSED_AUTH
    assert 5 <= client.asks <= 14, client.asks  # 60 s at 5 to 10 s of the stand-in clock per ask
    assert "relay_loss_GAVE_UP" in capsys.readouterr().out


def test_a_run_that_does_not_seal_the_wait_ends_at_the_first_refusal_as_before():
    client = _Client(3)
    stream = _stream(client, sealed_wait_s=None)
    with pytest.raises(DynError) as caught:
        stream._ensure_part_queue()
    assert caught.value.status == D.REFUSED_AUTH and client.asks == 1


def test_a_fence_or_a_withdrawal_ends_the_wait_at_once_although_it_is_sealed():
    for kwargs in (dict(fence_source=lambda: "ab" * 16), dict(permission_source=lambda: "revoked"),
                   dict(permission_source=lambda: ("withdraw", "departed"))):
        client = _Client(3)
        with pytest.raises(DynError) as caught:
            _stream(client, **kwargs)._ensure_part_queue()
        assert caught.value.status == D.REFUSED_AUTH and client.asks == 1, kwargs

    def revoked():
        raise DynError(D.REVOKED)

    client = _Client(3)
    with pytest.raises(DynError):
        _stream(client, fence_source=revoked)._ensure_part_queue()
    assert client.asks == 1


def test_a_fence_question_refused_by_the_same_relays_does_not_end_the_wait():
    def refused():
        raise DynError(D.REFUSED_AUTH, origin="remote")

    client = _Client(2)
    assert _stream(client, fence_source=refused, permission_source=refused)._ensure_part_queue() is True
    assert client.asks == 3


def test_a_local_refusal_and_any_other_status_are_not_waited_for():
    client = _Client(3, make=lambda: DynError(D.REFUSED_AUTH, "trainer fenced"))  # raised locally, origin 'local'
    with pytest.raises(DynError):
        _stream(client)._ensure_part_queue()
    assert client.asks == 1
    client = _Client(3, make=lambda: _refusal(D.REFUSED_POLICY))
    with pytest.raises(DynError) as caught:
        _stream(client)._ensure_part_queue()
    assert caught.value.status == D.REFUSED_POLICY and client.asks == 1
