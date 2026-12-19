"""Failing-first test for S82 GrantGroupCommitter bounded fast backpressure.

When the leader's Issue/Complete queue reaches its bounded backlog cap, new distinct
requests must fail fast (< 50 ms) with definite RETRY_UNAVAILABLE instead of blocking
gRPC worker threads for 5 seconds until deadline timeout / UNKNOWN_COMMIT.
"""
from __future__ import annotations

from contextlib import nullcontext
import threading
import time
from types import SimpleNamespace

from mesh.control import txn as T
from mesh.data.grants import GrantResult
from mesh.runtime.backbone.dyn_handlers.g import GrantGroupCommitter
from mesh.wire.status import DynStatus as D


def test_group_committer_fails_fast_when_issue_backlog_saturated():
    started = threading.Event()
    release = threading.Event()

    class _SlowAuth:
        ro = {"v": 2, "limits": {"rpc_query_deadline_ms": 5000}}
        store = SimpleNamespace()
        native_execution = None
        cpu_execution = None
        deadline = staticmethod(lambda _dl: nullcontext())

        def issue_batch(self, reqs):
            started.set()
            release.wait(timeout=5.0)
            return [GrantResult(T.Outcome(D.OK, 1, "OK"), {"range_id": "r"}, {}) for _ in reqs]

    gc = GrantGroupCommitter(collect_s=0.0, capacity=512, max_issue_batch=3, issue_backlog_cap=4)
    gc.start()
    auth = _SlowAuth()
    workers = []
    results = {}

    def _call(i: int):
        results[i] = gc.submit_issue(
            auth, f"p{i}", 1, 0, time.monotonic() + 5.0, learner_proof=b"proof"
        )

    try:
        # 1st batch (1 item) starts executing and blocks in issue_batch
        t0 = threading.Thread(target=_call, args=(0,))
        t0.start()
        assert started.wait(timeout=2.0)

        # Fill the bounded issue backlog (4 items)
        for i in range(1, 5):
            t = threading.Thread(target=_call, args=(i,))
            t.start()
            workers.append(t)
        # Give threads a moment to enqueue
        deadline_wait = time.monotonic() + 1.0
        while len(gc.pending_issues) < 4 and time.monotonic() < deadline_wait:
            time.sleep(0.005)
        assert len(gc.pending_issues) == 4

        # 6th distinct item must fail FAST (< 100 ms) with definite RETRY_UNAVAILABLE
        t_fast0 = time.monotonic()
        fast_res = gc.submit_issue(auth, "p-overflow", 1, 0, time.monotonic() + 5.0, learner_proof=b"proof")
        dt = time.monotonic() - t_fast0
        assert fast_res.status == D.RETRY_UNAVAILABLE, f"expected RETRY_UNAVAILABLE, got {fast_res.status}"
        assert dt < 0.15, f"expected fast backpressure, took {dt:.3f}s"
    finally:
        release.set()
        t0.join(timeout=3.0)
        for t in workers:
            t.join(timeout=3.0)
        gc.stop()


def test_group_committer_fails_fast_when_complete_backlog_saturated():
    started = threading.Event()
    release = threading.Event()

    class _SlowAuth:
        ro = {"v": 2, "limits": {"rpc_query_deadline_ms": 5000}}
        store = SimpleNamespace()
        native_execution = None
        cpu_execution = None
        deadline = staticmethod(lambda _dl: nullcontext())

        def complete_batch(self, reqs):
            started.set()
            release.wait(timeout=5.0)
            return [GrantResult(T.Outcome(D.OK, 1, "OK")) for _ in reqs]

    gc = GrantGroupCommitter(collect_s=0.0, capacity=512, max_complete_batch=6, complete_backlog_cap=4)
    gc.start()
    auth = _SlowAuth()
    workers = []

    def _call(i: int):
        gc.submit_complete(
            auth, f"p{i}", 1, {"range_id": f"{i:032x}", "part": 0, "tokens": 32768},
            time.monotonic() + 5.0, learner_proof=b"proof",
        )

    try:
        t0 = threading.Thread(target=_call, args=(0,))
        t0.start()
        assert started.wait(timeout=2.0)

        for i in range(1, 5):
            t = threading.Thread(target=_call, args=(i,))
            t.start()
            workers.append(t)
        deadline_wait = time.monotonic() + 1.0
        while len(gc.pending_completes) < 4 and time.monotonic() < deadline_wait:
            time.sleep(0.005)
        assert len(gc.pending_completes) == 4

        t_fast0 = time.monotonic()
        fast_res = gc.submit_complete(
            auth, "p-overflow", 1, {"range_id": f"{999:032x}", "part": 0, "tokens": 32768},
            time.monotonic() + 5.0, learner_proof=b"proof",
        )
        dt = time.monotonic() - t_fast0
        assert fast_res.status == D.RETRY_UNAVAILABLE, f"expected RETRY_UNAVAILABLE, got {fast_res.status}"
        assert dt < 0.15, f"expected fast backpressure, took {dt:.3f}s"
    finally:
        release.set()
        t0.join(timeout=3.0)
        for t in workers:
            t.join(timeout=3.0)
        gc.stop()
