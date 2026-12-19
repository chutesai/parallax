"""Does the capture gate actually keep background CUDA out of a capture?

The bug: torch.cuda.graph runs in capture_error_mode="global", so a CUDA
action on any thread during capture raises cudaErrorStreamCaptureInvalidated.
With MESH_STATE_PREPARE_WORKERS=3 issuing kernels continuously, a mid-run
re-capture raced them and killed a box roughly every 40 minutes -- and each
death restarts that box from step 0, desynchronising the fleet.

These tests assert the exclusion property, the re-entrancy that keeps the
batched evidence path from deadlocking, and that a capture cannot be starved
by a steady stream of background arrivals.
"""
from __future__ import annotations

import threading
import time

import pytest

from mesh.runtime.capture_gate import CaptureGate, CaptureGateDrainTimeout


def test_background_is_excluded_during_capture() -> None:
    gate = CaptureGate()
    observed: list[str] = []
    released = threading.Event()
    entered = threading.Event()

    def worker():
        entered.set()
        with gate.background():
            observed.append("background")

    with gate.capture():
        thread = threading.Thread(target=worker)
        thread.start()
        entered.wait(timeout=5)
        # Give the worker a real chance to wrongly proceed.
        time.sleep(0.2)
        observed.append("capture-end")
        released.set()
    thread.join(timeout=5)

    assert observed == ["capture-end", "background"], observed


def test_capture_waits_for_inflight_background_to_drain() -> None:
    gate = CaptureGate()
    order: list[str] = []
    holding = threading.Event()

    def worker():
        with gate.background():
            holding.set()
            time.sleep(0.3)
            order.append("background-done")

    thread = threading.Thread(target=worker)
    thread.start()
    holding.wait(timeout=5)
    with gate.capture():
        order.append("capture-start")
    thread.join(timeout=5)

    assert order == ["background-done", "capture-start"], order


def test_background_is_reentrant_within_one_thread() -> None:
    """A batched entry point calling the per-item one must not deadlock."""
    gate = CaptureGate()
    done = threading.Event()

    def worker():
        with gate.background():
            with gate.background():
                pass
        done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    assert done.wait(timeout=5), "nested background() acquire deadlocked"
    thread.join(timeout=5)


def test_nested_background_survives_a_concurrent_capture_attempt() -> None:
    """The exact deadlock shape: capture flips the flag mid-nesting."""
    gate = CaptureGate()
    inner_entered = threading.Event()
    outer_holding = threading.Event()
    finished = threading.Event()

    def worker():
        with gate.background():
            outer_holding.set()
            time.sleep(0.25)          # capture starts waiting in here
            with gate.background():   # must NOT block
                inner_entered.set()
        finished.set()

    thread = threading.Thread(target=worker)
    thread.start()
    outer_holding.wait(timeout=5)

    capturer = threading.Thread(target=lambda: [gate.capture().__enter__()])
    capturer.daemon = True
    capturer.start()

    assert inner_entered.wait(timeout=5), "nested acquire blocked behind capture"
    assert finished.wait(timeout=5)
    thread.join(timeout=5)


def test_capture_is_not_starved_by_a_stream_of_arrivals() -> None:
    """New background work must queue behind a waiting capture."""
    gate = CaptureGate()
    stop = threading.Event()
    captured = threading.Event()

    def churn():
        while not stop.is_set():
            with gate.background():
                time.sleep(0.005)
            time.sleep(0.001)

    workers = [threading.Thread(target=churn) for _ in range(4)]
    for w in workers:
        w.start()
    time.sleep(0.05)
    started = time.perf_counter()
    with gate.capture(drain_timeout_s=5):
        captured.set()
    elapsed = time.perf_counter() - started
    stop.set()
    for w in workers:
        w.join(timeout=5)

    assert captured.is_set()
    assert elapsed < 4.0, f"capture starved for {elapsed:.2f}s"
    assert gate.metrics["capture_gate_drain_timeouts"] == 0.0


def test_drain_timeout_refuses_the_capture_and_releases_the_gate() -> None:
    """On drain timeout the capture must NOT proceed (that would recreate the
    invalidation) and the gate must be fully released for eager fallback."""
    gate = CaptureGate()
    stuck = threading.Event()
    release = threading.Event()

    def worker():
        with gate.background():
            stuck.set()
            release.wait(timeout=10)

    thread = threading.Thread(target=worker)
    thread.start()
    stuck.wait(timeout=5)
    started = time.perf_counter()
    with pytest.raises(CaptureGateDrainTimeout):
        with gate.capture(drain_timeout_s=0.2):
            raise AssertionError("capture body must not run after a timeout")
    elapsed = time.perf_counter() - started

    assert elapsed < 3.0
    assert gate.metrics["capture_gate_drain_timeouts"] == 1.0
    # A refused attempt is a refusal, never a capture (Review round-2 #1).
    assert gate.metrics["capture_gate_refusals"] == 1.0
    assert gate.metrics["capture_gate_captures"] == 0.0
    # Fully released: the refused capture must not wedge background workers...
    assert not gate.capturing
    release.set()
    thread.join(timeout=10)
    # ...and a retried capture succeeds once the worker has drained -- and
    # only then does the success counter move.
    with gate.capture(drain_timeout_s=2.0):
        pass
    assert gate.metrics["capture_gate_captures"] == 1.0
    assert gate.metrics["capture_gate_refusals"] == 1.0


def test_invalid_drain_timeout_cannot_wedge_the_gate() -> None:
    """inf overflowed Condition.wait AFTER `_capturing=True` was set, leaving
    the flag stuck forever; the gate must refuse bad timeouts up front and
    never leak the capturing state on any error path."""
    gate = CaptureGate()
    for bad in (float("inf"), float("nan"), 0.0, -1.0):
        with pytest.raises(ValueError):
            with gate.capture(drain_timeout_s=bad):
                raise AssertionError("must not capture with a bad timeout")
    assert not gate.capturing

    # Background workers and a well-formed capture still proceed.
    done = threading.Event()

    def worker():
        with gate.background():
            done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    assert done.wait(timeout=5), "_capturing leaked True after the error"
    thread.join(timeout=5)
    with gate.capture(drain_timeout_s=2.0):
        pass


def test_captures_do_not_interleave() -> None:
    gate = CaptureGate()
    concurrent = []
    active = {"n": 0}
    lock = threading.Lock()

    def capturer():
        with gate.capture():
            with lock:
                active["n"] += 1
                concurrent.append(active["n"])
            time.sleep(0.05)
            with lock:
                active["n"] -= 1

    threads = [threading.Thread(target=capturer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert max(concurrent) == 1, concurrent
