"""A training process that has stopped making progress must end itself after the sealed time.

Found on the real machines (a hardware run, unpublished engineering notes): the learner's training process asked for
a grant every 5 s and was refused every time, for the rest of the run. The process was alive, its
supervisor saw nothing wrong, its keeper had nothing to restart. With
``legacy_trunk_home.outage.no_progress_exit_s`` sealed the data stream of the training process
watches the time since the last completed training step and ends the process with exit code 86.

What is real here: ``CanonFleetStream._ensure_started`` and ``CanonFleetStream._no_progress_loop`` (the code
that runs in the training process). Stand-ins: the stream object is built WITHOUT its constructor
(which needs a manifest store, a grant client and a block server); the attributes the two methods
read are set by hand, the producer thread is one that only waits, the exit function is replaced by
one that records its argument, and the bound is a fraction of a second (the sealed map takes 60 s
or more). ``tests/ops/test_fx6stall_learner_after_reclaimed_grant.py`` runs the real process with
the key sealed through the launch kit.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from mesh.data import canon_stream as CS


def _stream(bound_s):
    s = CS.CanonFleetStream.__new__(CS.CanonFleetStream)
    s.pid, s.inc = "ab" * 32, 3
    s._start_lock = threading.Lock()
    s._started = False
    s._stop_ev = threading.Event()
    s._producer_th = threading.Thread(target=s._stop_ev.wait, daemon=True)
    s._no_progress_exit_s = bound_s
    s._no_progress_poll_s = 0.02
    s._progress_mono = time.monotonic() - 1000.0      # the constructor ran long ago (a slow restore)
    s._trained_batches, s.grant_retries = 7, 145
    s.client = SimpleNamespace(state={"pending": [{"range_id": "r", "part": 0, "tokens": 1}]})
    s.exits = []
    s._no_progress_exit = s.exits.append
    return s


def _wait(predicate, timeout_s=3.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_a_started_stream_without_a_step_for_the_sealed_time_ends_the_process(capsys):
    s = _stream(0.3)
    t0 = time.monotonic()
    s._ensure_started()
    assert s.exits == [], "the time counts from the start of the stream, not from its construction"
    assert _wait(lambda: s.exits), "no exit: a stalled training process stays alive for good"
    assert s.exits == [CS.NO_PROGRESS_EXIT_CODE] and CS.NO_PROGRESS_EXIT_CODE == 86
    assert 0.3 <= time.monotonic() - t0 < 2.0
    out = capsys.readouterr().out
    assert "LEARNER_NO_PROGRESS_EXIT pid=abababababab inc=3 idle_s=" in out
    assert "bound_s=0 trained_batches=7 grant_retries=145 pending_completions=1 exit_code=86" in out
    s._stop_ev.set()


def test_steps_keep_the_process_alive_and_the_time_counts_from_the_last_one():
    s = _stream(0.4)
    s._ensure_started()
    for _ in range(12):                      # a step every 0.1 s for 1.2 s: three times the bound
        time.sleep(0.1)
        s._progress_mono = time.monotonic()  # what note_trained does
    assert s.exits == []
    last = time.monotonic()
    assert _wait(lambda: s.exits)
    assert time.monotonic() - last >= 0.35
    s._stop_ev.set()


def test_a_stream_that_was_stopped_is_not_judged():
    s = _stream(0.2)
    s._ensure_started()
    s._stop_ev.set()
    time.sleep(0.6)
    assert s.exits == []


def test_the_exit_does_not_wait_for_a_lock_the_stalled_process_may_hold():
    s = _stream(0.2)
    s._metrics_lock = threading.Lock()
    s._metrics_lock.acquire()                # whatever stalls the process holds it for good
    s.client._lock = threading.Lock()
    s.client._lock.acquire()
    s._ensure_started()
    assert _wait(lambda: s.exits), "the watchdog waited for a lock"
    s._stop_ev.set()


def test_without_the_key_no_watchdog_runs():
    s = _stream(None)
    before = {t.name for t in threading.enumerate()}
    s._ensure_started()
    time.sleep(0.3)
    assert s.exits == []
    assert "canon-no-progress" not in {t.name for t in threading.enumerate()} - before
    s._stop_ev.set()


def test_note_trained_is_where_the_time_is_reset():
    """The one line of ``note_trained`` that feeds the watchdog (read from the source: calling the method
    needs a packed batch from a real stream; the process test covers it by training past the bound)."""
    import inspect

    src = inspect.getsource(CS.CanonFleetStream.note_trained)
    assert "self._progress_mono = time.monotonic()" in src
    ctor = inspect.getsource(CS.CanonFleetStream.__init__)
    assert 'sealed_int(run_object, "no_progress_exit_s")' in ctor
    assert 'sealed_int(run_object, "refused_completion_abandon_s")' in ctor
