"""Failing-first tests for Review A F5:
Grant-side stalls (settlement PENDING, REFUSED_LEAD, relay/transport outage, quarantine halt)
must raise a loud CANON_GRANT_PERSISTENT_ERROR_ALARM (to stdout and ERROR log, matching
CANON_HTTP_PERSISTENT_ERROR_ALARM) and CANON_GRANT_PERSISTENT_ERROR_CLEARED on recovery.
"""
from __future__ import annotations

from collections import deque
import inspect
import logging
import threading

import pytest

from mesh.data import canon_stream
from mesh.data.canon_stream import CanonFleetStream
from mesh.wire.status import DynError, DynStatus as D


def test_af5_canon_stream_init_exposes_grant_alarm_params():
    sig = inspect.signature(CanonFleetStream.__init__)
    assert "persistent_grant_alarm_s" in sig.parameters
    assert "persistent_grant_alarm_attempts" in sig.parameters
    assert float(sig.parameters["persistent_grant_alarm_s"].default) == 30.0
    assert int(sig.parameters["persistent_grant_alarm_attempts"].default) == 5


def test_af5_ensure_part_queue_emits_grant_stall_alarm_and_clears(capsys, caplog):
    class _FlakyClient:
        def __init__(self):
            self.calls = 0

        def issue(self):
            self.calls += 1
            if self.calls <= 3:
                raise DynError(D.PENDING, "prior incarnation settlement pending")
            if self.calls == 4:
                raise ConnectionError("relay down")
            return {"range_id": "R-RECOVERED", "issued_clock": 4096}

    class _StubStream:
        pid = "a" * 32
        inc = 2
        grant_retries = 0
        persistent_grant_alarms = 0
        _metrics_lock = threading.Lock()
        _stop_ev = threading.Event()
        _persistent_grant_alarm_s = 30.0
        _persistent_grant_alarm_attempts = 3
        _grant_retry_initial_backoff_s = 0.01
        _grant_retry_max_backoff_s = 0.02
        client = _FlakyClient()
        # The issue loop reads the sealed run object; an empty one is a run that seals neither open
        # admission nor a learner tier: one grant per issue call, as before the batched issue existed.
        run_object = {}
        # The loop asks these real methods whether a refusal is the retryable missing-auth-lease kind and
        # how long to wait before the next request (no sealed retry rule here: the plain backoff).
        _can_retry_unfenced_auth = CanonFleetStream._can_retry_unfenced_auth
        _grant_issue_wait = CanonFleetStream._grant_issue_wait

        def __init__(self):
            self._part_queue = deque()

        def _wait_training_permitted(self):
            return True

        def _enqueue_grant_parts(self, grant, allow_resume_started=False):
            self._part_queue.append({"range_id": grant["range_id"]})

    stub = _StubStream()
    with caplog.at_level(logging.WARNING, logger=canon_stream.__name__):
        ok = CanonFleetStream._ensure_part_queue(stub)
    assert ok is True
    assert stub.client.calls == 5
    out = capsys.readouterr().out
    assert "CANON_GRANT_PERSISTENT_ERROR_ALARM" in out
    assert "CANON_GRANT_PERSISTENT_ERROR_CLEARED" in out
    assert stub.persistent_grant_alarms >= 1
    assert any("CANON_GRANT_PERSISTENT_ERROR_ALARM" in r.getMessage() for r in caplog.records)
