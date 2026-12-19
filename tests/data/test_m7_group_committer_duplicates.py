"""M7 part 1: one identity re-sending a request that is already queued must not fill the grant
group committer's queue.

The real ``GrantGroupCommitter`` (its writer thread, queues and limits). The authority behind
it is a stand-in that blocks, so the queue holds while the hostile identity sends: the same
shape the grant lane's own committer tests use. A duplicate of a queued request used to skip
the per-identity share, the flood limit and the backlog limit, and was appended again and
again up to the hard capacity: honest learners were then told the queue is saturated.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import threading
import time

from mesh.control import learner_tier as LT, txn as T
from mesh.data import grants as G
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire.status import DynStatus as D


class _BlockingAuthority:
    ro = {"v": 2, "learner_tier": LT.default_policy(enabled=True),
          "limits": {"rpc_query_deadline_ms": 8000, "tile_completion_batch": 9}}
    store = None

    def __init__(self):
        self.blocker = threading.Event()
        self.started = threading.Event()
        self.issue_calls: list = []
        self.complete_calls: list = []

    def deadline(self, _dl):
        return nullcontext()

    def issue_batch(self, reqs):
        self.started.set()
        self.blocker.wait(timeout=6.0)
        self.issue_calls.extend((r[0], r[1], r[2]) for r in reqs)
        return [G.GrantResult(T.Outcome(D.OK), {"seq": r[2]}) for r in reqs]

    def complete_batch(self, reqs):
        self.started.set()
        self.blocker.wait(timeout=6.0)
        self.complete_calls.extend((r[0], r[2]["range_id"], r[2]["part"]) for r in reqs)
        return [G.GrantResult(T.Outcome(D.OK)) for _ in reqs]


def _committer():
    gc = g_handler.GrantGroupCommitter(collect_s=0.005)
    gc.start()
    return gc


def test_resent_issue_cannot_fill_the_queue_or_starve_honest_learners():
    auth = _BlockingAuthority()
    gc = _committer()
    try:
        dl = time.monotonic() + 7.0
        hostile = "f" * 64
        with ThreadPoolExecutor(max_workers=160) as pool:
            pin = pool.submit(gc.submit_issue, auth, "0" * 64, 1, 0, dl, learner_proof=b"p")
            assert auth.started.wait(timeout=2.0)
            # The hostile identity sends ONE request (pid, incarnation, seq 0) 120 times at once.
            dup = [pool.submit(gc.submit_issue, auth, hostile, 1, 0, dl, learner_proof=b"p") for _ in range(120)]
            time.sleep(0.4)
            with gc.condition:
                queued = len(gc.pending_issues)
                hostile_queued = sum(1 for it in gc.pending_issues if it[1] == hostile)
            assert hostile_queued <= 1, f"{hostile_queued} copies of one request are queued"
            assert queued < gc.issue_backlog_cap, f"{queued} queued: the backlog limit of {gc.issue_backlog_cap} is reached"
            # Ten honest learners arrive while the hostile one keeps sending.
            honest = [pool.submit(gc.submit_issue, auth, "%064x" % (i + 1), 1, 0, dl, learner_proof=b"p")
                      for i in range(10)]
            time.sleep(0.1)
            auth.blocker.set()
            honest_res = [f.result(timeout=8.0) for f in honest]
            dup_res = [f.result(timeout=8.0) for f in dup]
            pin.result(timeout=8.0)
        assert all(r.status == D.OK for r in honest_res), [r.status.name for r in honest_res]
        # The request was committed once; every other copy either got that same answer or was
        # turned away for the identity's own limit.
        assert sum(1 for c in auth.issue_calls if c[0] == hostile) == 1
        assert {r.status for r in dup_res} <= {D.OK, D.RATE_LIMITED}, {r.status.name for r in dup_res}
        assert sum(1 for r in dup_res if r.status == D.RATE_LIMITED) >= 100
        assert gc._recent_arrivals["issue"].maxlen is not None and gc._recent_arrivals["complete"].maxlen is not None
    finally:
        auth.blocker.set()
        gc.stop()


def test_resent_complete_cannot_fill_the_queue_and_a_changed_body_is_not_merged_into_it():
    auth = _BlockingAuthority()
    gc = _committer()
    try:
        dl = time.monotonic() + 7.0
        hostile = "e" * 64
        body = {"range_id": "a" * 32, "part": 0, "tokens": 100}
        with ThreadPoolExecutor(max_workers=160) as pool:
            pin = pool.submit(gc.submit_complete, auth, "0" * 64, 1, {"range_id": "b" * 32, "part": 0, "tokens": 1}, dl,
                              learner_proof=b"p")
            assert auth.started.wait(timeout=2.0)
            dup = [pool.submit(gc.submit_complete, auth, hostile, 1, dict(body), dl, learner_proof=b"p") for _ in range(120)]
            time.sleep(0.4)
            # The same part with a different body is another claim: it gets its own queue entry
            # (under the identity's limits), never the queued one's answer.
            forked = pool.submit(gc.submit_complete, auth, hostile, 1, dict(body, tokens=999), dl, learner_proof=b"p")
            time.sleep(0.2)
            with gc.condition:
                queued = len(gc.pending_completes)
                assert sum(1 for it in gc.pending_completes if it[1] == hostile) == 2
            assert queued < gc.complete_backlog_cap, f"{queued} queued: the backlog limit is reached"
            honest = [pool.submit(gc.submit_complete, auth, "%064x" % (i + 1), 1,
                                  {"range_id": "%032x" % (i + 1), "part": 0, "tokens": 5}, dl, learner_proof=b"p")
                      for i in range(10)]
            time.sleep(0.1)
            auth.blocker.set()
            honest_res = [f.result(timeout=8.0) for f in honest]
            dup_res = [f.result(timeout=8.0) for f in dup]
            pin.result(timeout=8.0)
            fork_res = forked.result(timeout=8.0)
        assert all(r.status == D.OK for r in honest_res), [r.status.name for r in honest_res]
        # The queued completion reached the authority once; its 120 copies never did. (The fork is
        # answered by the committer itself or passed on as a second, different claim.)
        assert sum(1 for c in auth.complete_calls if c[0] == hostile) in (1, 2)
        assert fork_res.status in (D.OK, D.PAYLOAD_FORK), fork_res.status
        assert {r.status for r in dup_res} <= {D.OK, D.RATE_LIMITED}
    finally:
        auth.blocker.set()
        gc.stop()
