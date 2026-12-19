"""Regression tests for mesh.runtime.perf_trace.

Review consolidated finding #1: event()/step_mark() held the module write
lock and then called _file(), which re-acquires the same non-reentrant lock
on first use -> the first traced event deadlocked the training thread.
"""

import threading

import mesh.runtime.perf_trace as perf_trace


def _run_with_timeout(fn, timeout=5.0):
    done = threading.Event()
    err = []

    def _target():
        try:
            fn()
        except Exception as exc:  # pragma: no cover - surfaced via assert
            err.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    assert done.wait(timeout), "perf_trace call deadlocked (finding #1)"
    assert not err, f"perf_trace call raised: {err[0]!r}"


def test_first_event_does_not_deadlock(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_PERF_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(perf_trace, "ENABLED", True)
    monkeypatch.setattr(perf_trace, "_SAMPLE_N", 1)
    # Fresh state: force the first-use _file() init path inside the call.
    monkeypatch.setattr(
        perf_trace, "_state", {"fh": None, "sampled": {}, "counter": {}}
    )
    _run_with_timeout(lambda: perf_trace.event("pub_job", 1, "enqueue"))
    # Subsequent write path (fh cached) must also complete.
    _run_with_timeout(lambda: perf_trace.event("pub_job", 1, "start"))


def test_first_step_mark_does_not_deadlock(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_PERF_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(perf_trace, "ENABLED", True)
    monkeypatch.setattr(
        perf_trace, "_state", {"fh": None, "sampled": {}, "counter": {}}
    )
    _run_with_timeout(lambda: perf_trace.step_mark(7, "begin"))
    _run_with_timeout(lambda: perf_trace.step_mark(7, "end"))


def test_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(perf_trace, "ENABLED", False)
    state = {"fh": None, "sampled": {}, "counter": {}}
    monkeypatch.setattr(perf_trace, "_state", state)
    perf_trace.event("pub_job", 2, "enqueue")
    perf_trace.step_mark(1, "begin")
    assert state["fh"] is None
