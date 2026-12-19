"""A grant commit queue behind a slow shard leader refuses early what it cannot serve and never times out
what it accepted (sealed relay_tier_policy.grant_shard_balance).

The REAL ``GrantGroupCommitter`` and its writer thread; the authority is a stand-in that takes a fixed time
per commit (a shard leader that also leads a dead relay's shard). Before the fix the first test fails:
requests the queue accepted wait their whole 4.2 s and are refused REFUSED_DEADLINE.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from mesh.control import txn as T
from mesh.data.grants import GrantResult
from mesh.runtime.backbone.dyn_handlers.g import GrantGroupCommitter
from mesh.wire.status import DynStatus as D

try:
    from mesh.control.services import grant_queue_admission as GQA
except ImportError:                 # the tree before the fix
    GQA = None

SEALED = {"relay_tier_policy": {"v": 1, "grant_shard_balance": {"v": 1, "settle_s": 5, "lease_ttl_s": 6}}}
COMMIT_S = 0.25                     # one commit of up to four completions: 16 a second
ARRIVALS = 160                      # completions offered within two seconds: 80 a second


class SlowAuthority:
    def __init__(self):
        self.ro = {"limits": {"rpc_query_deadline_ms": 15000}}
        self.store = SimpleNamespace()
        self.committed = 0

    @contextmanager
    def deadline(self, _when):
        yield

    def complete_batch(self, requests):
        time.sleep(COMMIT_S)
        self.committed += len(requests)
        return [GrantResult(T.Outcome(D.OK)) for _ in requests]


def _offer(committer, authority):
    """Every learner offers one completion with 10 s of its own; returns (status name, seconds waited)."""
    out, lock = [], threading.Lock()

    def one(i):
        body = {"range_id": f"r{i:04d}", "part": 0, "tokens": 1}
        t0 = time.monotonic()
        res = committer.submit_complete(authority, f"learner-{i:04d}", 1, body, time.monotonic() + 10.0,
                                        learner_proof=b"p")
        with lock:
            out.append((res.status.name, time.monotonic() - t0))

    threads = []
    for i in range(ARRIVALS):
        t = threading.Thread(target=one, args=(i,), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(2.0 / ARRIVALS)
    for t in threads:
        t.join(timeout=30)
    return out


def _committer(run_object):
    c = GrantGroupCommitter(capacity=4096, complete_backlog_cap=512, issue_backlog_cap=512, max_complete_batch=4)
    if GQA is not None:
        GQA.attach(run_object, c)
    c.start()
    return c


def test_accepted_completions_are_committed_and_the_rest_refused_at_once():
    authority = SlowAuthority()
    committer = _committer(SEALED)
    try:
        results = _offer(committer, authority)
    finally:
        committer.stop()
    by = {}
    for status, waited in results:
        by.setdefault(status, []).append(waited)
    timed_out = by.get("REFUSED_DEADLINE", [])
    assert not timed_out, (f"{len(timed_out)} accepted completions waited {min(timed_out):.1f} to {max(timed_out):.1f} s "
                           f"and were refused over the queue deadline; all: { {k: len(v) for k, v in by.items()} }")
    assert set(by) <= {"OK", "RETRY_UNAVAILABLE"}, {k: len(v) for k, v in by.items()}
    assert by.get("OK") and by.get("RETRY_UNAVAILABLE"), {k: len(v) for k, v in by.items()}
    assert max(by["RETRY_UNAVAILABLE"]) < 0.5, f"a refusal took {max(by['RETRY_UNAVAILABLE']):.2f} s"
    assert max(by["OK"]) < 4.2, f"an accepted completion waited {max(by['OK']):.2f} s"
    assert authority.committed == len(by["OK"])


def test_without_the_key_the_queue_is_as_before():
    committer = _committer({"relay_tier_policy": {"v": 1}})
    try:
        assert committer.admission is None
    finally:
        committer.stop()


@pytest.mark.skipif(GQA is None, reason="the rule is the fix")
def test_the_rule():
    rule = GQA.QueueAdmission()
    assert rule.admits(10_000, 0.1)                 # nothing measured: as before
    rule.note_served(4, 1.0)                        # 0.25 s a request
    assert rule.admits(9, 4.2) and not rule.admits(10, 4.2)     # (n + 1) * 0.25 <= 0.6 * 4.2 = 2.52
    assert rule.refused == 1
    for _ in range(40):
        rule.note_served(4, 0.04)                   # the leader is fast again: 0.01 s a request
    assert rule.admits(200, 4.2)
    assert GQA.for_run({}) is None and GQA.for_run({"relay_tier_policy": {"v": 1}}) is None
