"""G's E0 mount point. Dependencies are supplied by the elected relay service."""
import os
import time
import logging
import threading
from collections import deque
from concurrent.futures import Future, TimeoutError
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

from mesh.data.grants import GrantResult,_completion_site
from mesh.data import grant_profile as _GP
from mesh.control import txn as T
from mesh.control import schema as S
from mesh.runtime.backbone.dyn_service import HandlerResult
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D, RefusalReason, parse_refusal_reason


class CompletionBatcher:
    """Bounded E0 workers supply single-part RPCs; one data queue commits groups.

    [DECISION] Collect for 2ms to combine a trainer's disjoint Complete calls.
    Queue admission is bounded by E0 and an explicit 256-request ceiling. A
    delayed caller receives UNKNOWN_COMMIT and retains its original part key.
    """
    def __init__(self, *, collect_s=0.002, capacity=256):
        self.collect_s, self.capacity = collect_s, capacity
        self.pending = deque()
        self.condition = threading.Condition()
        self.stopped = True
        self.thread = None
        self.stop_timeout_s = 5.0
        self.cancel = threading.Event()
        self._active = {}

    def start(self):
        with self.condition:
            if self.thread is not None and self.thread.is_alive():
                return
            self.stopped = False
            self.cancel.clear()
            self.thread = threading.Thread(target=self._run, name='grant-completion-batches', daemon=True)
            self.thread.start()

    def stop(self):
        deadline = time.monotonic() + self.stop_timeout_s
        errors = []
        with self.condition:
            self.stopped = True
            self.cancel.set()
            active = tuple(self._active.items())
            while self.pending:
                item = self.pending.popleft()
                future = item[5]
                if not future.done():
                    future.set_result(GrantResult(T.Outcome(D.RETRY_UNAVAILABLE)))
            self.condition.notify_all()
        for ident, store in active:
            cancel = getattr(store, 'cancel_requests', None)
            if callable(cancel):
                try:
                    cancel(ident)
                except Exception as exc:
                    errors.append(exc)
        from mesh.control.services import join_worker
        try:
            join_worker(self.thread, deadline=deadline)
        except Exception as exc:
            errors.append(exc)
        with self.condition:
            while self._active and time.monotonic() < deadline:
                self.condition.wait(max(0, deadline-time.monotonic()))
            if self._active:
                errors.append(DynError(D.RETRY_UNAVAILABLE, 'grant RPC still stopping'))
        if _GP.ENABLED:
            _GP.PROFILER.flush()
        if errors:
            raise errors[0]

    @contextmanager
    def request(self, authority, cancel=None):
        """Cancel the exact active E0 or batch RPC, including Issue on shutdown."""
        ident = threading.get_ident()
        store = authority.store
        with self.condition:
            if self.stopped:
                raise DynError(D.RETRY_UNAVAILABLE)
            self._active[ident] = store
        cancellation = getattr(store, 'request_cancellation', lambda _: nullcontext())
        cancelled = self.cancel if cancel is None else SimpleNamespace(
            is_set=lambda: self.cancel.is_set() or cancel.is_set())
        try:
            with cancellation(cancelled):
                yield
        finally:
            with self.condition:
                self._active.pop(ident, None)
                self.condition.notify_all()

    def submit(self, authority, pid, inc, body, deadline, *, learner_proof=None):
        future = Future()
        with self.condition:
            self.stop_timeout_s = authority.ro['limits']['rpc_query_deadline_ms'] / 1000
            if self.stopped:
                return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE))
            if len(self.pending) >= self.capacity:
                return GrantResult(T.Outcome(D.REFUSED_CAPACITY))
            self.pending.append((authority, pid, inc, body, deadline, future, learner_proof, time.monotonic()))
            self.condition.notify()
        try:
            return future.result(timeout=max(0, deadline-time.monotonic()))
        except TimeoutError:
            return GrantResult(T.Outcome(D.UNKNOWN_COMMIT))

    def _run(self):
        while True:
            with self.condition:
                while not self.pending and not self.stopped:
                    self.condition.wait()
                if self.stopped:
                    return
                now_m = time.monotonic()
                first_peek = self.pending[0]
                is_dyn_cb = isinstance(getattr(first_peek[0], 'ro', None), dict) and bool(
                    first_peek[0].ro.get('open_admission') or first_peek[0].ro.get('learner_tier')
                )
                if is_dyn_cb:
                    kept = deque()
                    for item in self.pending:
                        if item[4] <= now_m + 0.15:
                            if not item[5].done():
                                item[5].set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
                        else:
                            kept.append(item)
                    self.pending = kept
                    if not self.pending:
                        continue
                    if len(self.pending) < 4:
                        until = time.monotonic()+self.collect_s
                        while not self.stopped and len(self.pending) < 4 and time.monotonic() < until:
                            self.condition.wait(max(0.0, until-time.monotonic()))
                        if self.stopped:
                            return
                else:
                    until = time.monotonic()+self.collect_s
                    while not self.stopped and len(self.pending) < self.capacity and time.monotonic() < until:
                        self.condition.wait(max(0.0, until-time.monotonic()))
                    if self.stopped:
                        return
                # Fair FIFO with expired-deadline pruning prevents both starvation and convoy collapse.
                first = self.pending.popleft()
                authority, pid, inc = first[:3]
                first_proof = first[6]
                group, rest = [first], deque()
                for item in self.pending:
                    if (
                        item[0] is authority
                        and item[1:3] == (pid, inc)
                        and item[6] == first_proof
                        and len(group) < authority.ro['limits']['tile_completion_batch']
                    ):
                        group.append(item)
                    else:
                        rest.append(item)
                self.pending = rest
            live, identities = [], {}
            for item in group:
                if item[4] <= time.monotonic():
                    item[5].set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
                    continue
                identity = item[3]['range_id'], item[3]['part']
                if identity in identities:
                    previous = identities[identity]
                    if previous[0] != item[3]:
                        item[5].set_result(GrantResult(T.Outcome(D.PAYLOAD_FORK)))
                    else:
                        previous[1].append(item[5])
                else:
                    identities[identity] = [item[3], [item[5]]]
                    live.append(item)
            if not live:
                continue
            try:
                # The RPC's pure-byte scope belongs to its caller thread.
                # The batch worker owns this SAME original group's bounded
                # calculations; every replay/check and earliest deadline stays.
                _tb0 = time.monotonic()
                if _GP.ENABLED:
                    _GP.PROFILER.observe('complete.batch_size', float(len(live)))
                    for _it in live:
                        _GP.PROFILER.observe('complete.queue_wait_ms', (_tb0 - _it[7]) * 1000.0)
                with cbor.decoding_scope(), self.request(authority), authority.deadline(min(item[4] for item in live)):
                    results = authority.complete_many(
                        pid, inc, [item[3] for item in live], learner_proof=first_proof
                    )
                if _GP.ENABLED:
                    _GP.PROFILER.observe('complete.batch_exec_ms', (time.monotonic() - _tb0) * 1000.0)
                for item, result in zip(live, results):
                    for future in identities[(item[3]['range_id'], item[3]['part'])][1]:
                        future.set_result(result)
            except Exception as exc:
                logging.getLogger(__name__).exception('grant completion batch failed')
                for body, futures in identities.values():
                    for future in futures:
                        if not future.done():
                            future.set_result(GrantResult(T.Outcome(
                                D.UNKNOWN_COMMIT if self.cancel.is_set() else
                                exc.status if isinstance(exc, DynError) else D.RETRY_UNAVAILABLE,
                                detail=str(exc),
                                refusal_reason=(
                                    getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
                                    if isinstance(exc, DynError) and not self.cancel.is_set()
                                    else RefusalReason.UNSPECIFIED
                                ),
                            )))


def _issue_batch_enabled(ro: dict | None) -> bool:
    """Select relay-side Issue batching exclusively from sealed RunObject parameters."""
    from mesh.control import canon_corpus_policy as _CCP
    return bool(_CCP.grant_runtime_config(ro)['issue_batch'])


class IssueBatcher:
    """Coalesce concurrent DynGrant.Issue RPCs across learners into atomic etcd CAS batches.

    Collects incoming Issue requests for up to ``collect_s`` (2 ms) or ``max_batch`` items,
    commits them through ``authority.issue_batch(...)`` on shard 0 (preserving one exact
    fleet-wide ``served`` counter and per-item ``req/`` & ``op/`` receipts), and resolves
    each caller's future with its individual ``GrantResult`` (including ``refusal_reason``).
    """

    def __init__(self, *, collect_s=0.002, capacity=512, max_batch=8):
        self.collect_s = float(collect_s)
        self.capacity = int(capacity)
        self.max_batch = max(1, int(max_batch))
        self.pending = deque()
        self.condition = threading.Condition()
        self.stopped = True
        self.thread = None
        self.stop_timeout_s = 5.0
        self.cancel = threading.Event()
        self._active = {}

    def start(self):
        with self.condition:
            if self.thread is not None and self.thread.is_alive():
                return
            self.stopped = False
            self.cancel.clear()
            self.thread = threading.Thread(target=self._run, name='grant-issue-batches', daemon=True)
            self.thread.start()

    def stop(self):
        deadline = time.monotonic() + self.stop_timeout_s
        errors = []
        with self.condition:
            self.stopped = True
            self.cancel.set()
            active = tuple(self._active.items())
            while self.pending:
                item = self.pending.popleft()
                future = item[5]
                if not future.done():
                    future.set_result(GrantResult(T.Outcome(D.RETRY_UNAVAILABLE)))
            self.condition.notify_all()
        for ident, store in active:
            cancel = getattr(store, 'cancel_requests', None)
            if callable(cancel):
                try:
                    cancel(ident)
                except Exception as exc:
                    errors.append(exc)
        from mesh.control.services import join_worker
        try:
            join_worker(self.thread, deadline=deadline)
        except Exception as exc:
            errors.append(exc)
        with self.condition:
            while self._active and time.monotonic() < deadline:
                self.condition.wait(max(0, deadline - time.monotonic()))
            if self._active:
                errors.append(DynError(D.RETRY_UNAVAILABLE, 'grant issue batcher still stopping'))
        if errors:
            raise errors[0]

    @contextmanager
    def request(self, authority, cancel=None):
        ident = threading.get_ident()
        store = authority.store
        with self.condition:
            if self.stopped:
                raise DynError(D.RETRY_UNAVAILABLE)
            self._active[ident] = store
        cancellation = getattr(store, 'request_cancellation', lambda _: nullcontext())
        cancelled = self.cancel if cancel is None else SimpleNamespace(
            is_set=lambda: self.cancel.is_set() or cancel.is_set())
        try:
            with cancellation(cancelled):
                yield
        finally:
            with self.condition:
                self._active.pop(ident, None)
                self.condition.notify_all()

    def submit(self, authority, pid, inc, request_seq, deadline, *, learner_proof=None):
        future = Future()
        with self.condition:
            self.stop_timeout_s = authority.ro['limits']['rpc_query_deadline_ms'] / 1000
            if self.stopped:
                return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE))
            if len(self.pending) >= self.capacity:
                return GrantResult(T.Outcome(D.REFUSED_CAPACITY))
            self.pending.append((authority, pid, inc, int(request_seq), deadline, future, learner_proof, time.monotonic()))
            self.condition.notify()
        try:
            return future.result(timeout=max(0, deadline - time.monotonic()))
        except TimeoutError:
            return GrantResult(T.Outcome(D.UNKNOWN_COMMIT))

    def _run(self):
        while True:
            with self.condition:
                while not self.pending and not self.stopped:
                    self.condition.wait()
                if self.stopped:
                    return
                # Drop already-expired callers before collecting/spending etcd txns so
                # transient stalls never trigger a FIFO retry-convoy collapse.
                now_m = time.monotonic()
                kept = deque()
                for item in self.pending:
                    if item[4] <= now_m + 0.20:
                        if not item[5].done():
                            item[5].set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
                    else:
                        kept.append(item)
                self.pending = kept
                if not self.pending:
                    continue
                first_auth = self.pending[0][0]
                first_two_tier = self.pending[0][6] is not None
                is_v2_exec = (
                    not first_two_tier
                    and first_auth.ro.get('v') == 2
                    and (
                        getattr(first_auth, 'native_execution', None) is not None
                        or getattr(first_auth, 'cpu_execution', None) is not None
                    )
                )
                if first_two_tier:
                    eff_max_batch = min(self.max_batch, 4)
                elif is_v2_exec:
                    eff_max_batch = min(self.max_batch, 2)
                else:
                    eff_max_batch = self.max_batch
                until = time.monotonic() + self.collect_s
                while not self.stopped and len(self.pending) < eff_max_batch and time.monotonic() < until:
                    self.condition.wait(max(0.0, until - time.monotonic()))
                if self.stopped:
                    return
                now_m = time.monotonic()
                group, rest = [], deque()
                authority = None
                batch_two_tier = None
                identities = {}
                # Fair FIFO with expired-deadline pruning prevents both starvation and convoy collapse.
                for item in self.pending:
                    _auth, pid, inc, seq, dl, fut, lproof, _enq_t = item
                    if dl <= now_m + 0.25:
                        if not fut.done():
                            fut.set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
                        continue
                    ident = (pid, inc, seq)
                    item_tt = lproof is not None
                    if authority is None:
                        authority = _auth
                        batch_two_tier = item_tt
                    if _auth is authority and item_tt == batch_two_tier and ident in identities:
                        # Coalesce duplicate retry of an already-selected request into this batch.
                        identities[ident].append(fut)
                        continue
                    if _auth is authority and item_tt == batch_two_tier and len(group) < eff_max_batch:
                        identities[ident] = [fut]
                        group.append(item)
                    else:
                        rest.append(item)
                self.pending = rest
            if not group:
                continue
            live = group
            try:
                req_tuples = [
                    (item[1], item[2], item[3], item[6]) if item[6] is not None else (item[1], item[2], item[3])
                    for item in live
                ]
                # Use the longest remaining deadline in the batch so one nearly-expired caller
                # cannot poison unrelated learners in the same batch with REFUSED_DEADLINE.
                batch_dl = max(item[4] for item in live)
                _tb0 = time.monotonic()
                if _GP.ENABLED:
                    _GP.PROFILER.observe('issue.batch_size', float(len(live)))
                    for _it in live:
                        _GP.PROFILER.observe('issue.queue_wait_ms', (_tb0 - _it[7]) * 1000.0)
                with cbor.decoding_scope(), self.request(authority), authority.deadline(batch_dl):
                    results = authority.issue_batch(req_tuples)
                if _GP.ENABLED:
                    _GP.PROFILER.observe('issue.batch_exec_ms', (time.monotonic() - _tb0) * 1000.0)
                for item, result in zip(live, results):
                    for fut in identities[(item[1], item[2], item[3])]:
                        if not fut.done():
                            fut.set_result(result)
            except Exception as exc:
                logging.getLogger(__name__).exception('grant issue batch failed')
                for futs in identities.values():
                    for fut in futs:
                        if not fut.done():
                            fut.set_result(GrantResult(T.Outcome(
                                D.UNKNOWN_COMMIT if self.cancel.is_set() else
                                exc.status if isinstance(exc, DynError) else D.RETRY_UNAVAILABLE,
                                detail=str(exc),
                                refusal_reason=(
                                    getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
                                    if isinstance(exc, DynError) and not self.cancel.is_set()
                                    else RefusalReason.UNSPECIFIED
                                ),
                            )))


def _group_commit_enabled(ro: dict | None) -> bool:
    """Select unified single-writer Issue+Complete group commit exclusively from sealed RunObject."""
    from mesh.control import canon_corpus_policy as _CCP
    return bool(_CCP.grant_runtime_config(ro)['group_commit'])


class GrantGroupCommitter:
    """Unified single-writer group committer for Issue and Complete across all learners.

    Eliminates Issue-vs-Complete etcd CAS collisions on ``grants/0/counters`` by committing
    multi-learner Issue batches (``authority.issue_batch``) and multi-learner Complete batches
    (``authority.complete_batch``) sequentially on ONE dedicated writer thread, alternating
    fairly when both queues are populated and draining with zero artificial delay under load.
    """
    admission = None   # sealed relay_tier_policy.grant_shard_balance only: mesh.control.services.grant_queue_admission

    def __init__(
        self,
        *,
        collect_s=0.008,
        capacity=2048,
        max_issue_batch=8,
        max_complete_batch=4,
        issue_backlog_cap=32,
        complete_backlog_cap=48,
        max_per_identity_issues=2,
        max_per_identity_completes=4,
        max_issues_per_identity_window=40,
        issue_flood_window_s=10.0,
        max_two_tier_issue_batch=6,
    ):
        self.collect_s = float(collect_s)
        self.capacity = int(capacity)
        self.max_issue_batch = max(1, int(max_issue_batch))
        self.max_complete_batch = max(1, int(max_complete_batch))
        self.issue_backlog_cap = max(1, min(self.capacity, int(issue_backlog_cap)))
        self.complete_backlog_cap = max(1, min(self.capacity, int(complete_backlog_cap)))
        self.max_per_identity_issues = max(1, int(max_per_identity_issues))
        self.max_per_identity_completes = max(1, int(max_per_identity_completes))
        self.max_issues_per_identity_window = max(0, int(max_issues_per_identity_window))
        self.issue_flood_window_s = max(0.1, float(issue_flood_window_s))
        self.max_two_tier_issue_batch = max(1, int(max_two_tier_issue_batch))
        self._issue_arrival_times: dict[str, deque] = {}
        # Only read as "how many arrived in the last second" (8 or more widens the batch window).
        self._recent_arrivals: dict[str, deque] = {'issue': deque(maxlen=1024), 'complete': deque(maxlen=1024)}
        # Callers waiting on a request that was ALREADY queued: (kind, authority id, pid) -> count.
        self._dup_waiters: dict[tuple, int] = {}
        self.pending_issues = deque()
        self.pending_completes = deque()
        self.condition = threading.Condition()
        self.stopped = True
        self.thread = None
        self.stop_timeout_s = 5.0
        self.cancel = threading.Event()
        self._active = {}
        self._last_kind = 'complete'

    def start(self):
        with self.condition:
            if self.thread is not None and self.thread.is_alive():
                return
            self.stopped = False
            self.cancel.clear()
            self.thread = threading.Thread(target=self._run, name='grant-group-committer', daemon=True)
            self.thread.start()

    def stop(self):
        deadline = time.monotonic() + self.stop_timeout_s
        errors = []
        with self.condition:
            self.stopped = True
            self.cancel.set()
            active = tuple(self._active.items())
            for q in (self.pending_issues, self.pending_completes):
                while q:
                    item = q.popleft()
                    fut = item[5]
                    if not fut.done():
                        fut.set_result(GrantResult(T.Outcome(D.RETRY_UNAVAILABLE)))
            self.condition.notify_all()
        for ident, store in active:
            cancel = getattr(store, 'cancel_requests', None)
            if callable(cancel):
                try:
                    cancel(ident)
                except Exception as exc:
                    errors.append(exc)
        from mesh.control.services import join_worker
        try:
            join_worker(self.thread, deadline=deadline)
        except Exception as exc:
            errors.append(exc)
        with self.condition:
            while self._active and time.monotonic() < deadline:
                self.condition.wait(max(0, deadline - time.monotonic()))
            if self._active:
                errors.append(DynError(D.RETRY_UNAVAILABLE, 'grant group committer still stopping'))
        if _GP.ENABLED:
            _GP.PROFILER.flush()
        if errors:
            raise errors[0]

    @contextmanager
    def request(self, authority, cancel=None):
        ident = threading.get_ident()
        store = authority.store
        with self.condition:
            if self.stopped:
                raise DynError(D.RETRY_UNAVAILABLE)
            self._active[ident] = store
        cancellation = getattr(store, 'request_cancellation', lambda _: nullcontext())
        cancelled = self.cancel if cancel is None else SimpleNamespace(
            is_set=lambda: self.cancel.is_set() or cancel.is_set())
        try:
            with cancellation(cancelled):
                yield
        finally:
            with self.condition:
                self._active.pop(ident, None)
                self.condition.notify_all()

    @staticmethod
    def _effective_deadline(authority, deadline: float, now_m: float) -> float:
        """Clamp internal queue deadline below the forwarder RPC query timeout so queued
        requests fail fast with definite REFUSED_DEADLINE instead of outliving the caller
        and turning into UNKNOWN_COMMIT retry storms.
        """
        query_s = float(authority.ro['limits']['rpc_query_deadline_ms']) / 1000.0
        from mesh.control import wide_area as _wide_area    # sealed relay_tier_policy.wide_area.grant_queue_ms (store lane's one hook)
        cap_s = min((_wide_area.value(authority.ro, 'grant_queue_ms') or 4200) / 1000.0, max(0.5, query_s * 0.85))
        return min(float(deadline), now_m + cap_s)

    def is_saturated(self, kind: str, authority, pid: str, inc: int, key_ident) -> bool:
        """O(1) pre-auth backlog check so saturated queues return RETRY_UNAVAILABLE before pre_verify."""
        now_m = time.monotonic()
        with self.condition:
            if self.stopped:
                return False
            if kind == 'issue':
                if len(self.pending_issues) < self.issue_backlog_cap:
                    return False
                self.pending_issues = self._prune_expired(self.pending_issues, now_m, 0.15)
                if len(self.pending_issues) < self.issue_backlog_cap:
                    return False
                seq_i = int(key_ident)
                if any(
                    it[0] is authority and it[1] == pid and it[2] == inc and it[3] == seq_i
                    for it in self.pending_issues
                ):
                    return False
                if _GP.ENABLED:
                    _GP.PROFILER.inc('issue.fast_backpressure')
                return True
            if len(self.pending_completes) < self.complete_backlog_cap:
                return False
            self.pending_completes = self._prune_expired(self.pending_completes, now_m, 0.10)
            if len(self.pending_completes) < self.complete_backlog_cap:
                return False
            rid, part = key_ident
            if (
                rid is not None
                and part is not None
                and any(
                    it[0] is authority
                    and it[1] == pid
                    and it[2] == inc
                    and it[3].get('range_id') == rid
                    and int(it[3].get('part')) == int(part)
                    for it in self.pending_completes
                )
            ):
                return False
            if _GP.ENABLED:
                _GP.PROFILER.inc('complete.fast_backpressure')
            return True

    def _check_and_record_issue_flood_locked(self, pid: str, now_m: float) -> bool:
        """Return True iff ``pid`` exceeded its Issue flood rate window (caller holds self.condition)."""
        cap = self.max_issues_per_identity_window
        if cap <= 0:
            return False
        cutoff = now_m - self.issue_flood_window_s
        dq = self._issue_arrival_times.get(pid)
        if dq is None:
            if len(self._issue_arrival_times) >= 8192:
                # Evict oldest idle entries to bound memory under churn.
                stale = [k for k, v in self._issue_arrival_times.items() if not v or v[-1] < cutoff]
                for k in stale[:2048]:
                    self._issue_arrival_times.pop(k, None)
                if len(self._issue_arrival_times) >= 8192:
                    self._issue_arrival_times.pop(next(iter(self._issue_arrival_times)), None)
            dq = deque()
            self._issue_arrival_times[pid] = dq
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= cap:
            return True
        dq.append(now_m)
        return False

    def submit_issue(self, authority, pid, inc, request_seq, deadline, *, learner_proof=None):
        future = Future()
        now_m = time.monotonic()
        eff_deadline = self._effective_deadline(authority, deadline, now_m)
        seq_i = int(request_seq)
        entry = (authority, pid, inc, seq_i, eff_deadline, future, learner_proof, now_m)
        with self.condition:
            self.stop_timeout_s = authority.ro['limits']['rpc_query_deadline_ms'] / 1000
            if self.stopped:
                return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE))
            queued_entry = next(
                (it for it in self.pending_issues
                 if it[0] is authority and it[1] == pid and it[2] == inc and it[3] == seq_i),
                None,
            )
            already_queued = queued_entry is not None
            if already_queued:
                # The same request again while it is queued: never a second queue entry. The
                # caller shares the queued request's answer; an identity may have only as many
                # such waiters as it may have queued requests.
                dup_key = ('issue', id(authority), pid)
                if self._dup_waiters.get(dup_key, 0) >= self.max_per_identity_issues:
                    return GrantResult(T.Outcome(D.RATE_LIMITED, detail='request already queued'))
                self._dup_waiters[dup_key] = self._dup_waiters.get(dup_key, 0) + 1
                shared = queued_entry[5]
            if already_queued:
                return self._await_shared(shared, dup_key, min(eff_deadline, queued_entry[4]))
            if not already_queued:
                # Per-identity backlog share (anti-starvation) and flood-rate defense.
                pid_queued = sum(1 for it in self.pending_issues if it[0] is authority and it[1] == pid)
                if pid_queued >= self.max_per_identity_issues:
                    self.pending_issues = self._prune_expired(self.pending_issues, now_m, 0.15)
                    pid_queued = sum(1 for it in self.pending_issues if it[0] is authority and it[1] == pid)
                if pid_queued >= self.max_per_identity_issues:
                    if _GP.ENABLED:
                        _GP.PROFILER.inc('issue.per_identity_cap')
                    return GrantResult(T.Outcome(D.RATE_LIMITED, detail='per-identity issue backlog limit'))
                if self._check_and_record_issue_flood_locked(str(pid), now_m):
                    if _GP.ENABLED:
                        _GP.PROFILER.inc('issue.per_identity_flood')
                    return GrantResult(T.Outcome(D.RATE_LIMITED, detail='per-identity issue flood limit'))
            if len(self.pending_issues) >= self.issue_backlog_cap:
                self.pending_issues = self._prune_expired(self.pending_issues, now_m, 0.15)
            if len(self.pending_issues) >= self.issue_backlog_cap:
                if not already_queued:
                    if _GP.ENABLED:
                        _GP.PROFILER.inc('issue.fast_backpressure')
                    return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail='grant issue queue saturated'))
            if len(self.pending_issues) >= self.capacity:
                return GrantResult(T.Outcome(D.REFUSED_CAPACITY))
            if self.admission is not None and not self.admission.admits(len(self.pending_issues) + len(self.pending_completes), eff_deadline - now_m):
                return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail='grant queue would outlast the request deadline'))
            self.pending_issues.append(entry)
            self._recent_arrivals['issue'].append(now_m)
            self.condition.notify()
        try:
            return future.result(timeout=max(0, eff_deadline - time.monotonic()))
        except TimeoutError:
            with self.condition:
                if future.done():
                    return future.result()
                try:
                    self.pending_issues.remove(entry)
                    # Definitely never dequeued or sent to etcd -> pure REFUSED_DEADLINE, not UNKNOWN_COMMIT!
                    return GrantResult(T.Outcome(D.REFUSED_DEADLINE))
                except ValueError:
                    pass
            return GrantResult(T.Outcome(D.UNKNOWN_COMMIT))

    def submit_complete(self, authority, pid, inc, body, deadline, *, learner_proof=None):
        future = Future()
        now_m = time.monotonic()
        eff_deadline = self._effective_deadline(authority, deadline, now_m)
        entry = (authority, pid, inc, body, eff_deadline, future, learner_proof, now_m)
        rid = body.get('range_id') if isinstance(body, dict) else None
        part = body.get('part') if isinstance(body, dict) else None
        with self.condition:
            self.stop_timeout_s = authority.ro['limits']['rpc_query_deadline_ms'] / 1000
            if self.stopped:
                return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE))
            queued_entry = None
            if rid is not None and part is not None:
                queued_entry = next(
                    (it for it in self.pending_completes
                     if it[0] is authority and it[1] == pid and it[2] == inc
                     and it[3].get('range_id') == rid and int(it[3].get('part')) == int(part)),
                    None,
                )
            if queued_entry is not None and queued_entry[3] != body:
                # A different body for a queued part is another claim (the batch answers it
                # PAYLOAD_FORK): it is queued like any new request, under the identity's limits.
                queued_entry = None
            already_queued = queued_entry is not None
            if already_queued:
                # The same completion again while it is queued: never a second queue entry. The
                # caller shares the queued request's answer; an identity may have only as many
                # such waiters as it may have queued requests.
                dup_key = ('complete', id(authority), pid)
                if self._dup_waiters.get(dup_key, 0) >= self.max_per_identity_completes:
                    return GrantResult(T.Outcome(D.RATE_LIMITED, detail='completion of this part already queued'))
                self._dup_waiters[dup_key] = self._dup_waiters.get(dup_key, 0) + 1
                return self._await_shared(queued_entry[5], dup_key, min(eff_deadline, queued_entry[4]))
            if not already_queued:
                pid_queued = sum(1 for it in self.pending_completes if it[0] is authority and it[1] == pid)
                if pid_queued >= self.max_per_identity_completes:
                    self.pending_completes = self._prune_expired(self.pending_completes, now_m, 0.10)
                    pid_queued = sum(1 for it in self.pending_completes if it[0] is authority and it[1] == pid)
                if pid_queued >= self.max_per_identity_completes:
                    if _GP.ENABLED:
                        _GP.PROFILER.inc('complete.per_identity_cap')
                    return GrantResult(T.Outcome(D.RATE_LIMITED, detail='per-identity complete backlog limit'))
            if len(self.pending_completes) >= self.complete_backlog_cap:
                self.pending_completes = self._prune_expired(self.pending_completes, now_m, 0.10)
            if len(self.pending_completes) >= self.complete_backlog_cap:
                if not already_queued:
                    if _GP.ENABLED:
                        _GP.PROFILER.inc('complete.fast_backpressure')
                    return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail='grant complete queue saturated'))
            if len(self.pending_completes) >= self.capacity:
                return GrantResult(T.Outcome(D.REFUSED_CAPACITY))
            if self.admission is not None and not self.admission.admits(len(self.pending_issues) + len(self.pending_completes), eff_deadline - now_m):
                return GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail='grant queue would outlast the request deadline'))
            self.pending_completes.append(entry)
            self._recent_arrivals['complete'].append(now_m)
            self.condition.notify()
        try:
            return future.result(timeout=max(0, eff_deadline - time.monotonic()))
        except TimeoutError:
            with self.condition:
                if future.done():
                    return future.result()
                try:
                    self.pending_completes.remove(entry)
                    return GrantResult(T.Outcome(D.REFUSED_DEADLINE))
                except ValueError:
                    pass
            return GrantResult(T.Outcome(D.UNKNOWN_COMMIT))

    def _await_shared(self, future, dup_key, deadline):
        """Wait for the answer of a request that is already queued. Called with ``self.condition``
        held (a reentrant lock); it is released while waiting. The queued entry belongs to its
        first caller: a waiter that runs out of time leaves it alone."""
        self.condition.release()
        try:
            try:
                return future.result(timeout=max(0, deadline - time.monotonic()))
            except TimeoutError:
                return GrantResult(T.Outcome(D.UNKNOWN_COMMIT))
        finally:
            self.condition.acquire()
            left = self._dup_waiters.get(dup_key, 1) - 1
            if left > 0:
                self._dup_waiters[dup_key] = left
            else:
                self._dup_waiters.pop(dup_key, None)

    @staticmethod
    def _prune_expired(q: deque, now_m: float, margin_s: float) -> deque:
        kept = deque()
        for item in q:
            if item[4] <= now_m + margin_s:
                if not item[5].done():
                    item[5].set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
            else:
                kept.append(item)
        return kept

    def _run(self):
        while True:
            kind = None
            group = []
            identities = {}
            authority = None
            with self.condition:
                while not self.pending_issues and not self.pending_completes and not self.stopped:
                    self.condition.wait()
                if self.stopped:
                    return
                now_m = time.monotonic()
                self.pending_issues = self._prune_expired(self.pending_issues, now_m, 0.15)
                self.pending_completes = self._prune_expired(self.pending_completes, now_m, 0.10)
                if not self.pending_issues and not self.pending_completes:
                    continue
                # Alternate fairly between Issue and Complete FIRST, then coalesce ONLY the
                # selected queue with a short load-adaptive window (prevents queued Completes
                # from forcing 1-item Issue batches and boosts per-shard batch packing).
                if self.pending_issues and self.pending_completes:
                    if (
                        self._last_kind == 'complete'
                        and len(self.pending_issues) == 1
                        and len(self.pending_completes) >= self.max_complete_batch
                        and (now_m - self.pending_issues[0][7]) < 0.020
                    ):
                        kind = 'complete'
                    else:
                        kind = 'complete' if self._last_kind == 'issue' else 'issue'
                elif self.pending_completes:
                    kind = 'complete'
                else:
                    kind = 'issue'

                chosen_q = self.pending_issues if kind == 'issue' else self.pending_completes
                target_sz = (
                    min(self.max_issue_batch, self.max_two_tier_issue_batch)
                    if kind == 'issue'
                    else self.max_complete_batch
                )
                if len(chosen_q) < target_sz and self.collect_s > 0:
                    arr_dq = self._recent_arrivals[kind]
                    cutoff_1s = now_m - 1.0
                    while arr_dq and arr_dq[0] < cutoff_1s:
                        arr_dq.popleft()
                    recent_rate = len(arr_dq)
                    # Adaptive coalescing window: short (collect_s) under lone-learner load,
                    # up to min(25ms, 2.5*collect_s) when load is arriving so 1 txn packs multiple items.
                    if recent_rate >= 8 or len(chosen_q) >= 2:
                        win_s = min(0.025, max(self.collect_s, self.collect_s * 2.5))
                    else:
                        win_s = self.collect_s
                    oldest_enq = chosen_q[0][7]
                    until = oldest_enq + win_s
                    while (
                        not self.stopped
                        and len(chosen_q) < target_sz
                        and time.monotonic() < until
                    ):
                        self.condition.wait(max(0.0, until - time.monotonic()))
                    if self.stopped:
                        return
                    now_m = time.monotonic()
                    self.pending_issues = self._prune_expired(self.pending_issues, now_m, 0.15)
                    self.pending_completes = self._prune_expired(self.pending_completes, now_m, 0.10)
                    chosen_q = self.pending_issues if kind == 'issue' else self.pending_completes
                    if not chosen_q:
                        continue
                self._last_kind = kind
                now_m = time.monotonic()
                if kind == 'issue':
                    first_auth = self.pending_issues[0][0]
                    first_two_tier = self.pending_issues[0][6] is not None
                    is_v2_exec = (
                        not first_two_tier
                        and first_auth.ro.get('v') == 2
                        and (
                            getattr(first_auth, 'native_execution', None) is not None
                            or getattr(first_auth, 'cpu_execution', None) is not None
                        )
                    )
                    if first_two_tier:
                        # Let _issue_multi_txn's exact max_txn_ops budget pack the sealed number of
                        # two-tier learners (default 6) in ONE txn.
                        eff_max = min(self.max_issue_batch, self.max_two_tier_issue_batch)
                    elif is_v2_exec:
                        eff_max = min(self.max_issue_batch, 2)
                    else:
                        eff_max = self.max_issue_batch
                    rest = deque()
                    batch_tt = None
                    # Preserve FIFO fairness under bounded queues; switch to LIFO only if the oldest
                    # item has already waited >1.5s (convoy collapse protection during store stalls).
                    issue_lifo = (
                        len(self.pending_issues) > 2 * eff_max
                        and (now_m - self.pending_issues[0][7]) > 1.5
                    )
                    issue_iter = reversed(self.pending_issues) if issue_lifo else self.pending_issues
                    for item in issue_iter:
                        _auth, pid, inc, seq, dl, fut, lproof, _enq_t = item
                        if dl <= now_m + 0.15:
                            if not fut.done():
                                fut.set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
                            continue
                        ident = (pid, inc, seq)
                        item_tt = lproof is not None
                        if authority is None:
                            authority = _auth
                            batch_tt = item_tt
                        if _auth is authority and item_tt == batch_tt and ident in identities:
                            identities[ident].append(fut)
                            continue
                        if _auth is authority and item_tt == batch_tt and len(group) < eff_max:
                            identities[ident] = [fut]
                            group.append(item)
                        else:
                            rest.append(item)
                    if issue_lifo:
                        rest.reverse()
                    self.pending_issues = rest
                else:
                    rest = deque()
                    batch_tt = None
                    comp_lifo = (
                        len(self.pending_completes) > 2 * self.max_complete_batch
                        and (now_m - self.pending_completes[0][7]) > 1.5
                    )
                    comp_iter = reversed(self.pending_completes) if comp_lifo else self.pending_completes
                    for item in comp_iter:
                        _auth, pid, inc, body, dl, fut, lproof, _enq_t = item
                        if dl <= now_m + 0.10:
                            if not fut.done():
                                fut.set_result(GrantResult(T.Outcome(D.REFUSED_DEADLINE)))
                            continue
                        ident = (pid, inc, body['range_id'], int(body['part']))
                        item_tt = lproof is not None
                        if authority is None:
                            authority = _auth
                            batch_tt = item_tt
                        if _auth is authority and item_tt == batch_tt and ident in identities:
                            prev_body, prev_futs = identities[ident]
                            if prev_body != body:
                                if not fut.done():
                                    fut.set_result(GrantResult(T.Outcome(D.PAYLOAD_FORK)))
                            else:
                                prev_futs.append(fut)
                            continue
                        if _auth is authority and item_tt == batch_tt and len(group) < self.max_complete_batch:
                            identities[ident] = (body, [fut])
                            group.append(item)
                        else:
                            rest.append(item)
                    if comp_lifo:
                        rest.reverse()
                    if len(group) > 1:
                        group.sort(key=lambda it: (it[3]['range_id'], int(it[3]['part'])))
                    self.pending_completes = rest
            if not group or authority is None:
                continue

            _tb0 = time.monotonic()
            wlock = getattr(authority, '_writer_lock', None) or nullcontext()
            batch_dl = max(item[4] for item in group)
            if kind == 'issue':
                if _GP.ENABLED:
                    _GP.PROFILER.observe('issue.batch_size', float(len(group)))
                    for _it in group:
                        _GP.PROFILER.observe('issue.queue_wait_ms', (_tb0 - _it[7]) * 1000.0)
                try:
                    req_tuples = [
                        (it[1], it[2], it[3], it[6]) if it[6] is not None else (it[1], it[2], it[3])
                        for it in group
                    ]
                    with wlock, cbor.decoding_scope(), self.request(authority), authority.deadline(batch_dl):
                        results = authority.issue_batch(req_tuples)
                    if _GP.ENABLED:
                        _GP.PROFILER.observe('issue.batch_exec_ms', (time.monotonic() - _tb0) * 1000.0)
                    for item, result in zip(group, results):
                        for fut in identities[(item[1], item[2], item[3])]:
                            if not fut.done():
                                fut.set_result(result)
                except Exception as exc:
                    logging.getLogger(__name__).exception('grant group-commit issue batch failed')
                    for futs in identities.values():
                        for fut in futs:
                            if not fut.done():
                                # An unclassified failure may have followed a commit: unknown, not "retry".
                                fut.set_result(GrantResult(T.Outcome(
                                    D.UNKNOWN_COMMIT if self.cancel.is_set() else
                                    exc.status if isinstance(exc, DynError) else D.UNKNOWN_COMMIT,
                                    detail=str(exc),
                                    refusal_reason=(
                                        getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
                                        if isinstance(exc, DynError) and not self.cancel.is_set()
                                        else RefusalReason.UNSPECIFIED
                                    ),
                                )))
            else:
                if _GP.ENABLED:
                    _GP.PROFILER.observe('complete.batch_size', float(len(group)))
                    for _it in group:
                        _GP.PROFILER.observe('complete.queue_wait_ms', (_tb0 - _it[7]) * 1000.0)
                try:
                    req_tuples = [
                        (it[1], it[2], it[3], it[6]) if it[6] is not None else (it[1], it[2], it[3])
                        for it in group
                    ]
                    with wlock, cbor.decoding_scope(), self.request(authority), authority.deadline(batch_dl):
                        results = authority.complete_batch(req_tuples)
                    if _GP.ENABLED:
                        _GP.PROFILER.observe('complete.batch_exec_ms', (time.monotonic() - _tb0) * 1000.0)
                    for item, result in zip(group, results):
                        for fut in identities[(item[1], item[2], item[3]['range_id'], int(item[3]['part']))][1]:
                            if not fut.done():
                                fut.set_result(result)
                except Exception as exc:
                    logging.getLogger(__name__).exception('grant group-commit complete batch failed')
                    for _b, futs in identities.values():
                        for fut in futs:
                            if not fut.done():
                                fut.set_result(GrantResult(T.Outcome(
                                    D.UNKNOWN_COMMIT if self.cancel.is_set() else
                                    exc.status if isinstance(exc, DynError) else D.UNKNOWN_COMMIT,
                                    detail=str(exc),
                                    refusal_reason=(
                                        getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
                                        if isinstance(exc, DynError) and not self.cancel.is_set()
                                        else RefusalReason.UNSPECIFIED
                                    ),
                                )))
            if self.admission is not None: self.admission.note_served(len(group), time.monotonic() - _tb0)


def register(dispatcher, context):
    # Static/discovery-only embeddings retain their unregistered RPC surface.
    # R0 installs data_service on its context before start (see WORK_SUMMARY_G).
    if (getattr(context, 'data_authority', None) is None
            and getattr(context, 'data_service', None) is None
            and not os.environ.get('MESH_DYN_RUN_DIR')):
        return
    from mesh.control import canon_corpus_policy as _CCP, learner_tier as _LT

    def _resolve_ctx_ro(ctx_obj):
        for _attr in ('ro', 'run_object'):
            _cand = getattr(ctx_obj, _attr, None)
            if isinstance(_cand, dict):
                return _cand
        _svcs = getattr(ctx_obj, 'data_services', None)
        if isinstance(_svcs, dict) and _svcs:
            _first_svc = next(iter(_svcs.values()), None)
            _cand = getattr(_first_svc, 'ro', None) if _first_svc is not None else None
            if isinstance(_cand, dict):
                return _cand
        for _attr in ('data_service', 'data_authority', 'relay_runtime'):
            _obj = getattr(ctx_obj, _attr, None)
            _cand = getattr(_obj, 'ro', None) if _obj is not None else None
            if isinstance(_cand, dict):
                return _cand
        return None

    _ctx_ro = _resolve_ctx_ro(context)
    _tier_on = isinstance(_ctx_ro, dict) and _LT.is_enabled(_ctx_ro)
    _comp_cap = 4096 if _tier_on else (1024 if (isinstance(_ctx_ro, dict) and _ctx_ro.get('open_admission')) else 256)
    _gc_cap = 4096 if _tier_on else 2048

    def _make_gc(ro_doc=None) -> GrantGroupCommitter:
        cfg = _CCP.grant_runtime_config(ro_doc if isinstance(ro_doc, dict) else _ctx_ro)
        from mesh.control.services import grant_queue_admission as _gqa
        return _gqa.attach(ro_doc if isinstance(ro_doc, dict) else _ctx_ro, GrantGroupCommitter(
            collect_s=float(cfg['collect_ms']) / 1000.0,
            capacity=_gc_cap,
            max_issue_batch=int(cfg['max_issue_batch']),
            max_complete_batch=int(cfg['max_complete_batch']),
            issue_backlog_cap=int(cfg['issue_backlog_cap']),
            complete_backlog_cap=int(cfg['complete_backlog_cap']),
            max_per_identity_issues=int(cfg['max_per_identity_issues']),
            max_per_identity_completes=int(cfg['max_per_identity_completes']),
            max_issues_per_identity_window=int(cfg['max_issues_per_identity_window']),
            issue_flood_window_s=float(cfg['issue_flood_window_ms']) / 1000.0,
            max_two_tier_issue_batch=int(cfg['max_two_tier_issue_batch']),
        ))

    batcher = CompletionBatcher(capacity=_comp_cap)
    _ib_cfg = _CCP.grant_runtime_config(_ctx_ro)
    issue_batcher = IssueBatcher(
        collect_s=float(_ib_cfg['issue_batch_collect_ms']) / 1000.0,
        capacity=(4096 if _tier_on else 512),
        max_batch=int(_ib_cfg['max_issue_batch']),
    )
    group_committer = _make_gc(_ctx_ro)
    _gc_lock = threading.Lock()
    _gc_started = {'flag': False}
    group_committers: dict[int, GrantGroupCommitter] = {0: group_committer}

    def _start_gcs():
        with _gc_lock:
            _gc_started['flag'] = True
            gcs = list(group_committers.values())
        for _gc in gcs:
            _gc.start()

    def _stop_gcs():
        with _gc_lock:
            _gc_started['flag'] = False
            gcs = list(group_committers.values())
        for _gc in gcs:
            _gc.stop()

    def _gc_for_shard(shard_id: int, ro_doc=None) -> GrantGroupCommitter:
        gc = group_committers.get(shard_id)
        if gc is not None:
            return gc
        with _gc_lock:
            gc = group_committers.get(shard_id)
            if gc is None:
                gc = _make_gc(ro_doc)
                group_committers[shard_id] = gc
                if _gc_started['flag']:
                    gc.start()
            return gc
    dispatcher.register_lifecycle(batcher.start, batcher.stop)
    dispatcher.register_lifecycle(issue_batcher.start, issue_batcher.stop)
    dispatcher.register_lifecycle(_start_gcs, _stop_gcs)

    def _shard_count_for_ctx(ctx) -> int:
        ro = _resolve_ctx_ro(ctx.context)
        return _CCP.grant_shard_count(ro)

    def _shard_for_ctx(ctx) -> int:
        sc = _shard_count_for_ctx(ctx)
        if sc <= 1:
            return 0
        return _CCP.shard_for_participant(ctx.participant_id, sc)

    def _service_for_shard(ctx, shard_id: int):
        svcs = getattr(ctx.context, 'data_services', None)
        if isinstance(svcs, dict) and svcs:
            return svcs.get(shard_id)
        if shard_id == 0:
            return getattr(ctx.context, 'data_service', None)
        return None

    def authority(ctx, method, raw, shard_id: int = 0):
        if time.monotonic() >= ctx.deadline:
            raise DynError(D.REFUSED_DEADLINE)
        service = _service_for_shard(ctx, shard_id)
        result = service.authority if service is not None else (
            getattr(ctx.context, 'data_authority', None) if shard_id == 0 else None
        )
        if result is None:
            runtime = getattr(ctx.context, 'relay_runtime', None)
            if runtime is not None:
                return forward_grant(runtime, ctx, method, raw, shard_id=shard_id)
            raise DynError(D.RETRY_NOT_LEADER)
        if any(getattr(ctx.binding, key) != result.binding[key]
               for key in ('run_genesis_id', 'run_id', 'lineage_id')):
            raise DynError(D.WRONG_RUN)
        return result

    def _grant_drain_scope(ctx, shard_id: int = 0):
        runtime = getattr(ctx.context, 'relay_runtime', None)
        drain = getattr(runtime, '_grant_drain', None)
        if drain is None:
            return nullcontext()
        service = _service_for_shard(ctx, shard_id)
        local_auth = service.authority if service is not None else (
            getattr(ctx.context, 'data_authority', None) if shard_id == 0 else None
        )
        return drain.track(ctx, kind='local' if local_auth is not None else 'forward')

    def issue(ctx, raw):
        from mesh.runtime.backbone.dyn_relay.drain import _GrantDraining
        started=time.monotonic()
        shard_id = _shard_for_ctx(ctx)
        gc = _gc_for_shard(shard_id)
        try:
            with _grant_drain_scope(ctx, shard_id):
                a = authority(ctx, 'Issue', raw, shard_id=shard_id)
                if isinstance(a, HandlerResult):
                    if a.status not in (D.OK,D.IDEMPOTENT_REPLAY):
                        logging.getLogger(__name__).warning('g.issue forward returned %s elapsed_s=%.3f',
                            D(a.status).name,time.monotonic()-started)
                    return a
                body = cbor.decode(raw)
                from mesh.control import learner_tier as _LT
                tier_on = _LT.is_enabled(getattr(a, 'ro', None))
                allowed_keys = (
                    {'participant_id', 'incarnation', 'request_seq', 'learner_proof'}
                    if tier_on
                    else {'participant_id', 'incarnation', 'request_seq'}
                )
                if (
                    not isinstance(body, dict)
                    or not {'participant_id', 'incarnation', 'request_seq'} <= set(body) <= allowed_keys
                    or body['participant_id'] != ctx.participant_id
                    or body['incarnation'] != ctx.incarnation
                ):
                    raise DynError(D.REFUSED_BINDING)
                learner_proof = body.get('learner_proof') if tier_on else None
                if learner_proof is not None and not isinstance(learner_proof, bytes):
                    raise DynError(D.REFUSED_BINDING)
                if _group_commit_enabled(a.ro):
                    if gc.is_saturated('issue', a, ctx.participant_id, ctx.incarnation, body['request_seq']):
                        result = GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail='grant issue queue saturated'))
                    else:
                        if learner_proof is not None and hasattr(a, 'pre_verify_learner_proof'):
                            a.pre_verify_learner_proof(ctx.participant_id, ctx.incarnation, learner_proof)
                        result = gc.submit_issue(
                            a,
                            ctx.participant_id,
                            ctx.incarnation,
                            body['request_seq'],
                            ctx.deadline,
                            learner_proof=learner_proof,
                        )
                elif _issue_batch_enabled(a.ro):
                    result = issue_batcher.submit(
                        a,
                        ctx.participant_id,
                        ctx.incarnation,
                        body['request_seq'],
                        ctx.deadline,
                        learner_proof=learner_proof,
                    )
                else:
                    with batcher.request(a, ctx.cancel), a.deadline(ctx.deadline):
                        result = a.issue(
                            ctx.participant_id,
                            ctx.incarnation,
                            body['request_seq'],
                            learner_proof=learner_proof,
                        )
                if not result.ok:
                    logging.getLogger(__name__).warning('g.issue local returned %s elapsed_s=%.3f',
                        result.status.name,time.monotonic()-started)
                if _GP.ENABLED:
                    _GP.PROFILER.observe('rpc.issue_local_ms', (time.monotonic() - started) * 1000.0)
                    _GP.PROFILER.inc(f'rpc.issue_local.{result.status.name}')
                reply_body = result.body
                from mesh.control import open_admission as _OA
                if (
                    result.ok
                    and (tier_on or _OA.light_heads_enabled(getattr(a, 'ro', None)))
                    and result.range is not None
                    and isinstance(result.body, dict)
                ):
                    reply_body = dict(result.body, range=result.range)
                _dyn_retry = bool(isinstance(getattr(a, 'ro', None), dict) and (a.ro.get('open_admission') or a.ro.get('learner_tier')))
                from mesh.control.services import grant_retry_hint as _GH
                return HandlerResult(
                    result.status,
                    cbor.encode(reply_body) if result.ok else b'',
                    # Under a sealed relay tier policy a lost store race says when to ask again;
                    # without that block issue_hint_ms returns its last argument unchanged.
                    retry_after_ms=_GH.issue_hint_ms(
                        getattr(a, 'ro', None), result.status, getattr(result, 'detail', ''),
                        100 if (_dyn_retry and result.status == D.RETRY_UNAVAILABLE) else 0),
                    refusal_reason=result.refusal_reason,
                )
        except _GrantDraining as exc:
            _ro_dr = _resolve_ctx_ro(ctx.context)
            _dyn_dr = bool(isinstance(_ro_dr, dict) and (_ro_dr.get('open_admission') or _ro_dr.get('learner_tier')))
            return HandlerResult(exc.status, retry_after_ms=100 if _dyn_dr else 0)

    def complete(ctx, raw):
        from mesh.runtime.backbone.dyn_relay.drain import _GrantDraining
        started=time.monotonic()
        shard_id = _shard_for_ctx(ctx)
        gc = _gc_for_shard(shard_id)
        try:
            with _grant_drain_scope(ctx, shard_id):
                a = authority(ctx, 'Complete', raw, shard_id=shard_id)
                if isinstance(a, HandlerResult):
                    if a.status not in (D.OK,D.IDEMPOTENT_REPLAY):
                        logging.getLogger(__name__).warning('g.complete returned %s stage=forward elapsed_s=%.3f',
                            D(a.status).name,time.monotonic()-started)
                    return a
                body = cbor.decode(raw)
                from mesh.control import learner_tier as _LT
                tier_on = _LT.is_enabled(getattr(a, 'ro', None))
                learner_proof = None
                if isinstance(body, dict) and 'learner_proof' in body:
                    if not tier_on:
                        raise DynError(D.REFUSED_BINDING)
                    learner_proof = body.pop('learner_proof')
                    if learner_proof is not None and not isinstance(learner_proof, bytes):
                        raise DynError(D.REFUSED_BINDING)
                a._validate_body(body, two_tier=(tier_on and learner_proof is not None))
                if _group_commit_enabled(a.ro):
                    if gc.is_saturated(
                        'complete', a, ctx.participant_id, ctx.incarnation, (body.get('range_id'), body.get('part'))
                    ):
                        result = GrantResult(T.Outcome(D.RETRY_UNAVAILABLE, detail='grant complete queue saturated'))
                    else:
                        if learner_proof is not None and hasattr(a, 'pre_verify_learner_proof'):
                            a.pre_verify_learner_proof(ctx.participant_id, ctx.incarnation, learner_proof)
                        result = gc.submit_complete(
                            a, ctx.participant_id, ctx.incarnation, body, ctx.deadline, learner_proof=learner_proof
                        )
                else:
                    result = batcher.submit(
                        a, ctx.participant_id, ctx.incarnation, body, ctx.deadline, learner_proof=learner_proof
                    )
                if not result.ok:
                    logging.getLogger(__name__).warning('g.complete returned %s stage=batch elapsed_s=%.3f',
                        result.status.name,time.monotonic()-started)
                if _GP.ENABLED:
                    _GP.PROFILER.observe('rpc.complete_local_ms', (time.monotonic() - started) * 1000.0)
                    _GP.PROFILER.inc(f'rpc.complete_local.{result.status.name}')
                _dyn_retry = bool(isinstance(getattr(a, 'ro', None), dict) and (a.ro.get('open_admission') or a.ro.get('learner_tier')))
                return HandlerResult(
                    result.status,
                    retry_after_ms=100 if (_dyn_retry and result.status == D.RETRY_UNAVAILABLE) else 0,
                    refusal_reason=result.refusal_reason,
                )
        except _GrantDraining as exc:
            _ro_dr = _resolve_ctx_ro(ctx.context)
            _dyn_dr = bool(isinstance(_ro_dr, dict) and (_ro_dr.get('open_admission') or _ro_dr.get('learner_tier')))
            return HandlerResult(exc.status, retry_after_ms=100 if _dyn_dr else 0)
        except (DynError,T.Refuse) as exc:
            _completion_site(exc)
            raise

    def abandon(ctx, raw):
        from mesh.runtime.backbone.dyn_relay.drain import _GrantDraining
        shard_id = _shard_for_ctx(ctx)
        try:
            with _grant_drain_scope(ctx, shard_id):
                a = authority(ctx, 'Abandon', raw, shard_id=shard_id)
                if isinstance(a, HandlerResult):
                    return a
                body = cbor.decode(raw)
                if isinstance(body, dict) and body.get('kind') == 'corrupt_block':
                    if not set(body).issubset({'kind', 'range_id', 'part', 'reason', 'learner_proof'}):
                        raise DynError(D.REFUSED_BINDING)
                    if 'range_id' not in body or 'part' not in body:
                        raise DynError(D.REFUSED_BINDING)
                    # A learner of the learner tier proves its live session for a report as
                    # it does for Issue and Complete.
                    learner_proof = body.get('learner_proof')
                    if learner_proof is not None and not isinstance(learner_proof, bytes):
                        raise DynError(D.REFUSED_BINDING)
                    with batcher.request(a, ctx.cancel), a.deadline(ctx.deadline):
                        result = a.report_corrupt_block(
                            ctx.participant_id,
                            ctx.incarnation,
                            body['range_id'],
                            body['part'],
                            body.get('reason', 'digest_mismatch'),
                            **({} if learner_proof is None else {'learner_proof': learner_proof}),
                        )
                    _dyn_retry = bool(isinstance(getattr(a, 'ro', None), dict) and (a.ro.get('open_admission') or a.ro.get('learner_tier')))
                    return HandlerResult(
                        result.status,
                        retry_after_ms=100 if (_dyn_retry and result.status == D.RETRY_UNAVAILABLE) else 0,
                        refusal_reason=result.refusal_reason,
                    )
                if not isinstance(body, dict) or set(body) != {'fence_id'}:
                    raise DynError(D.REFUSED_BINDING)
                # This RPC only requests settlement. The local FenceRecord is mandatory;
                # a trainer cannot declare its own authority revoked or abandon live work.
                with batcher.request(a, ctx.cancel), a.deadline(ctx.deadline):
                    result = a.settle(ctx.participant_id, ctx.incarnation, body['fence_id'])
                _dyn_retry = bool(isinstance(getattr(a, 'ro', None), dict) and (a.ro.get('open_admission') or a.ro.get('learner_tier')))
                return HandlerResult(
                    result.status,
                    retry_after_ms=100 if (_dyn_retry and result.status == D.RETRY_UNAVAILABLE) else 0,
                    refusal_reason=result.refusal_reason,
                )
        except _GrantDraining as exc:
            _ro_dr = _resolve_ctx_ro(ctx.context)
            _dyn_dr = bool(isinstance(_ro_dr, dict) and (_ro_dr.get('open_admission') or _ro_dr.get('learner_tier')))
            return HandlerResult(exc.status, retry_after_ms=100 if _dyn_dr else 0)

    _max_body = 32 * 1024 if _LT.is_enabled(_ctx_ro) else 4096
    for method, handler in [('Issue', issue), ('Complete', complete), ('Abandon', abandon)]:
        dispatcher.register_handler('DynGrant', method, handler, max_body=_max_body)


def _forward_route_cache_enabled(ro: dict | None) -> bool:
    """Select watch-invalidated forwarding route cache exclusively from sealed RunObject."""
    from mesh.control import canon_corpus_policy as _CCP
    return bool(_CCP.grant_runtime_config(ro)['forward_cache'])


def _should_invalidate_forward_cache_on_grpc_error(exc) -> bool:
    """Return True iff a gRPC error warrants evicting the cached leader route.

    ``DEADLINE_EXCEEDED`` means the leader was transiently slow, NOT that leadership moved;
    evicting the cache on deadline triggers a thundering herd on ``_head_lock`` across all
    forwarding threads. Leadership changes are already invalidated immediately by etcd watch
    and by ``RETRY_NOT_LEADER`` / ``UNAVAILABLE`` transport errors.
    """
    import grpc
    code_fn = getattr(exc, 'code', None)
    code = code_fn() if callable(code_fn) else None
    if code == grpc.StatusCode.DEADLINE_EXCEEDED:
        return False
    return True


class _GrantForwardRouteCache:
    """Watch-invalidated + single-flight route cache for forwarded DynGrant RPCs.

    Eliminates per-RPC leader etcd GETs, ``_head_lock`` / role-cert verification,
    and gRPC readiness probes on forwarding relays while invalidating immediately
    on leader election change (watch event), ``RETRY_NOT_LEADER``, cert/set refusal,
    or non-deadline gRPC transport error.
    """

    def __init__(self, *, ttl_s: float = 30.0):
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[object, float]] = {}
        self._neg_until: dict[str, tuple[float, object]] = {}
        self._resolve_locks: dict[str, threading.Lock] = {}
        self._watched: set[str] = set()
        self._stop = threading.Event()

    def get(self, key: str):
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            val, exp = entry
            if now >= exp:
                self._entries.pop(key, None)
                return None
            return val

    def put(self, key: str, val) -> None:
        exp = time.monotonic() + self.ttl_s
        with self._lock:
            self._entries[key] = (val, exp)

    def get_or_resolve(self, key: str, resolve_fn, *, neg_ttl_s: float = 0.15):
        """Single-flight route resolution with brief negative backoff during leader failover."""
        hit = self.get(key)
        if hit is not None:
            return hit
        now = time.monotonic()
        with self._lock:
            neg = self._neg_until.get(key)
            if neg is not None and now < neg[0]:
                if isinstance(neg[1], Exception):
                    raise neg[1]
                return None
            rlock = self._resolve_locks.get(key)
            if rlock is None:
                rlock = threading.Lock()
                self._resolve_locks[key] = rlock
        with rlock:
            hit = self.get(key)
            if hit is not None:
                return hit
            now2 = time.monotonic()
            with self._lock:
                neg = self._neg_until.get(key)
                if neg is not None and now2 < neg[0]:
                    if isinstance(neg[1], Exception):
                        raise neg[1]
                    return None
            try:
                val = resolve_fn()
            except DynError as exc:
                if exc.status in (D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE) and neg_ttl_s > 0:
                    with self._lock:
                        self._neg_until[key] = (time.monotonic() + neg_ttl_s, exc)
                raise
            if val is not None:
                with self._lock:
                    self._neg_until.pop(key, None)
                self.put(key, val)
            elif neg_ttl_s > 0:
                with self._lock:
                    self._neg_until[key] = (time.monotonic() + neg_ttl_s, None)
            return val

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)
            self._neg_until.pop(key, None)

    def ensure_watch(self, store, full_leader_key: str, cache_key: str) -> None:
        if not hasattr(store, 'watch'):
            return
        with self._lock:
            if cache_key in self._watched:
                return
            self._watched.add(cache_key)

        def _watch_loop():
            while not self._stop.is_set():
                w = None
                try:
                    _row, rev = store.get(full_leader_key)
                    w = store.watch(full_leader_key, int(rev) + 1)
                    for _batch in w:
                        self.invalidate(cache_key)
                        if self._stop.is_set():
                            break
                except Exception:
                    self.invalidate(cache_key)
                    if not self._stop.is_set():
                        time.sleep(0.5)
                finally:
                    if w is not None:
                        try:
                            w.close()
                        except Exception:
                            pass

        t = threading.Thread(target=_watch_loop, name=f'grant-fwd-watch-{cache_key}', daemon=True)
        t.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._entries.clear()


def _get_forward_route_cache(runtime) -> _GrantForwardRouteCache:
    cache = getattr(runtime, '_grant_forward_route_cache', None)
    if cache is None:
        with getattr(runtime, '_lock', nullcontext()):
            cache = getattr(runtime, '_grant_forward_route_cache', None)
            if cache is None:
                cache = _GrantForwardRouteCache(ttl_s=30.0)
                runtime._grant_forward_route_cache = cache
    return cache


def forward_grant(runtime, ctx, method, raw, *, shard_id: int = 0):
    """Bound all pure route preparation before the original mutation send."""
    from mesh.control.client import StoreUnavailable,StoreError,Compacted
    from mesh.runtime.committed_reads import ReadBudget
    began=time.monotonic()
    if began>=ctx.deadline:raise DynError(D.REFUSED_DEADLINE)
    prepare_end=began+(ctx.deadline-began)*.8
    trace=dict(stage='leader',invoked=False)
    try:
        # Unlike the data authority's effect scope, a forwarding relay has
        # no implicit store deadline. Routing reads must not consume a new
        # default HTTP timeout or wait indefinitely for head/cache adoption.
        with runtime.store.request_deadline(prepare_end),runtime.store.request_cancellation(ctx.cancel):
            return _forward_grant(runtime,ctx,method,raw,
                ReadBudget(prepare_end,ctx.cancel),trace,shard_id=shard_id)
    except (StoreUnavailable,StoreError,Compacted,DynError) as exc:
        transient=isinstance(exc,(StoreUnavailable,StoreError,Compacted)) or exc.status==D.REFUSED_DEADLINE
        if not transient:raise
        if trace['invoked']:status=D.UNKNOWN_COMMIT
        elif time.monotonic()<ctx.deadline and not (ctx.cancel and ctx.cancel.is_set()):
            # This exact relay has not invoked any G mutation. Return its
            # authenticated pure refusal while the ORIGINAL caller is live;
            # an already UNKNOWN mutation is never resolved by this status.
            status=D.RETRY_UNAVAILABLE
        else:raise
        logging.getLogger(__name__).warning('g.%s forwarding returned %s stage=%s elapsed_s=%.3f',
            method.lower(),status.name,trace['stage'],time.monotonic()-began)
        return HandlerResult(status)


def _forward_grant(runtime, ctx, method, raw, budget, trace, *, shard_id: int = 0):
    """Route unchanged authenticated bytes to E(data), never E(members).

    One send under the original deadline. A lost response remains ambiguous;
    the caller retries the SAME signed identity and G resolves its receipt.
    Endpoint selection and role verification are the existing R0 transport API.
    """
    import grpc
    from mesh.runtime.backbone import dyn_pb2, dyn_pb2_grpc
    from mesh.runtime.backbone.dyn_relay.forward import (
        PassiveFailures, grpc_target, select_bulk_endpoint, verify_roles,
    )
    from mesh.runtime.backbone.dyn_relay.failover import channel_for

    def result(status,stage,body=b'',retry_after_ms=0,refusal_reason=RefusalReason.UNSPECIFIED):
        if status not in (D.OK,D.IDEMPOTENT_REPLAY):
            logging.getLogger(__name__).warning('g.%s forwarding returned %s stage=%s',
                method.lower(),D(status).name,stage)
        return HandlerResult(status,body,retry_after_ms,refusal_reason=refusal_reason)

    if time.monotonic() >= ctx.deadline:
        raise DynError(D.REFUSED_DEADLINE)
    if S.binding_of(vars(ctx.binding)) != S.binding_of(runtime.binding):
        raise DynError(D.WRONG_RUN)
    if runtime.composition.manifest is None:
        raise DynError(D.RETRY_UNAVAILABLE, 'sealed corpus service unavailable')
    _tf0 = time.monotonic() if _GP.ENABLED else 0.0
    from mesh.data.grants import grant_shard_service_name
    svc_name = grant_shard_service_name(int(shard_id))
    p = S.Partition(runtime.binding['run_id'], 'grants', '0')
    leader_full_key = p.key(S.svc_key(svc_name, p))
    use_fwd_cache = _forward_route_cache_enabled(getattr(runtime, 'ro', None))
    fwd_cache = _get_forward_route_cache(runtime) if use_fwd_cache else None
    cache_key = f'{p.label}:{svc_name}'
    def _resolve_route():
        _tr0 = time.monotonic() if _GP.ENABLED else 0.0
        row, _ = runtime.store.get(leader_full_key)
        if row is None or not row.lease:
            raise DynError(D.RETRY_NOT_LEADER)
        leader = S.LEADER_RECORD.decode(row.value)
        if leader['service'] != svc_name or leader['partition'] != '0':
            raise DynError(D.RETRY_NOT_LEADER)
        peer_r = leader['principal_peer_id']
        if peer_r == runtime.node.peer_id:
            raise DynError(D.RETRY_NOT_LEADER, 'elected data authority is starting or frozen')
        relay_row, _ = runtime.store.get(S.Partition(p.run_id, 'relays').key(S.rest('relay', peer_r)))
        if relay_row is None:
            raise DynError(D.NOT_IN_RELAY_SET)
        relay = S.RELAY_RECORD.decode(relay_row.value)
        if _GP.ENABLED:
            _tf1 = time.monotonic()
            _GP.PROFILER.observe('forward.leader_lookup_ms', (_tf1 - _tr0) * 1000.0)
        trace['stage'] = 'head'
        with budget.locked(getattr(runtime, '_head_lock', nullcontext())):
            accepted = runtime.current_head()
        budget.check()
        if relay['status'] != 'active' or relay not in accepted.relay_set['entries']:
            raise DynError(D.RETRY_UNAVAILABLE, 'data leader endpoint not in committed RelaySet')
        local = next((r for r in accepted.relay_set['entries'] if r['peer_id'] == runtime.node.peer_id), None)
        if local is None:
            raise DynError(D.NOT_IN_RELAY_SET)
        trace['stage'] = 'roles'
        verify_roles(runtime, local, relay)
        budget.check()
        cert = runtime.sink.required_get(relay['role_cert_cid'])
        if cert is None or ids.sha256(cert) != leader['certificate_digest']:
            raise DynError(D.CERT_INVALID, 'data leader certificate differs from RelaySet')
        endpoint_r = select_bulk_endpoint(local, relay, configured_network_ids=runtime.config.backend_network_ids)
        trace['stage'] = 'route-cache'
        with budget.locked(runtime._lock):
            failures_r = runtime._forward_paths.setdefault(peer_r, PassiveFailures())
            if endpoint_r['family'] == 'backend' and failures_r.public_allowed(time.monotonic()):
                choices = [e for e in relay['public_endpoints']
                           if e['service'] == 'bulk' and e['transport'] in ('tcp', 'tls')]
                if not choices:
                    raise DynError(D.RETRY_UNAVAILABLE)
                endpoint_r = choices[0]
        with budget.locked(runtime._lock):
            transport_r = channel_for(runtime, grpc_target(endpoint_r))
        budget.check()
        if _GP.ENABLED:
            _tf2 = time.monotonic()
            _GP.PROFILER.observe('forward.head_role_ms', (_tf2 - _tf1) * 1000.0)
        trace['stage'] = 'readiness'
        # Readiness sends no Issue/Complete/Abandon bytes. Only this preflight can
        # classify a transport refusal as definite. Once invoked, all RpcErrors
        # remain UNKNOWN even if C-core reports UNAVAILABLE or DEADLINE_EXCEEDED.
        ready = getattr(transport_r, 'ready', None)
        if ready is not None:
            try:
                probe = getattr(transport_r, 'probe', None)
                check = probe if callable(probe) else ready
                began = time.monotonic()
                ready_end = min(budget.deadline, began + (ctx.deadline - began) / 2,
                                began + runtime.ro['limits']['rpc_query_deadline_ms'] / 1000)
                with transport_r.borrow() as failed:
                    try:
                        connected = check(began + (ready_end - began) / 4)
                    except (grpc.FutureTimeoutError, grpc.RpcError):
                        refresh = getattr(transport_r, 'refresh', None)
                        if refresh is None:
                            raise
                        connected = refresh(failed, ready_end, **({'probe': True} if callable(probe) else {}))
                if not connected:
                    return ('__RESULT__', result(D.RETRY_UNAVAILABLE, 'readiness'))
            except grpc.FutureTimeoutError:
                return ('__RESULT__', result(D.UNKNOWN_COMMIT, 'readiness-timeout'))
            except grpc.RpcError as exc:
                if callable(probe):
                    code = getattr(exc, 'code', lambda: None)()
                    return ('__RESULT__', result(D.UNKNOWN_COMMIT, 'readiness-probe-' + getattr(code, 'name', 'transport')))
                return ('__RESULT__', result(D.UNKNOWN_COMMIT, 'readiness-transport'))
        if fwd_cache is not None:
            fwd_cache.ensure_watch(runtime.store, leader_full_key, cache_key)
        if _GP.ENABLED:
            _GP.PROFILER.observe('forward.readiness_ms', (time.monotonic() - _tf2) * 1000.0)
        return (peer_r, endpoint_r, transport_r)

    if fwd_cache is not None:
        cached_hit = fwd_cache.get(cache_key)
        if cached_hit is not None:
            resolved = cached_hit
            if _GP.ENABLED:
                _GP.PROFILER.inc('forward.route_cache_hit')
        else:
            res_box: list = []
            def _sf_wrap():
                res_r = _resolve_route()
                if isinstance(res_r, tuple) and len(res_r) == 2 and res_r[0] == '__RESULT__':
                    res_box.append(res_r[1])
                    return None
                return res_r
            resolved = fwd_cache.get_or_resolve(cache_key, _sf_wrap)
            if resolved is None:
                return res_box[0] if res_box else result(D.RETRY_UNAVAILABLE, 'readiness')
    else:
        resolved = _resolve_route()
        if isinstance(resolved, tuple) and len(resolved) == 2 and resolved[0] == '__RESULT__':
            return resolved[1]
    peer, endpoint, transport = resolved
    failures = runtime._forward_paths.setdefault(peer, PassiveFailures())
    request = dyn_pb2.Rpc(signed_rpc_auth=ctx.auth.signed_rpc_auth,
                         protocol_version=ctx.protocol_version, body=raw)
    _tf3 = time.monotonic() if _GP.ENABLED else 0.0
    with transport.borrow() as channel:
        remaining = ctx.deadline - time.monotonic()
        if remaining <= 0:
            raise DynError(D.REFUSED_DEADLINE)
        try:
            invoke = getattr(dyn_pb2_grpc.DynGrantStub(channel), method)
        except grpc.RpcError:
            if fwd_cache is not None:
                fwd_cache.invalidate(cache_key)
            return result(D.RETRY_UNAVAILABLE,'stub')
        runtime.traffic.add('egress', request.ByteSize())
        trace['invoked']=True
        trace['stage']='invoked-transport'
        try:
            reply = invoke(request,
                timeout=min(remaining, runtime.ro['limits']['rpc_submit_deadline_ms'] / 1000))
        except grpc.RpcError as exc:
            if fwd_cache is not None and _should_invalidate_forward_cache_on_grpc_error(exc):
                fwd_cache.invalidate(cache_key)
            if endpoint['family'] == 'backend':
                with runtime._lock:
                    failures.failed(time.monotonic())
            if _GP.ENABLED:
                _GP.PROFILER.observe('forward.rpc_err_ms', (time.monotonic() - _tf3) * 1000.0)
            return result(D.UNKNOWN_COMMIT,'invoked-transport')
    if fwd_cache is not None and reply.status in (
        D.RETRY_NOT_LEADER, D.NOT_IN_RELAY_SET, D.CERT_INVALID, D.WRONG_RUN
    ):
        fwd_cache.invalidate(cache_key)
    if _GP.ENABLED:
        _GP.PROFILER.observe('forward.rpc_ms', (time.monotonic() - _tf3) * 1000.0)
    runtime.traffic.add('ingress', reply.ByteSize())
    if endpoint['family'] == 'backend':
        with runtime._lock:
            failures.succeeded()
    return result(
        reply.status,
        'reply',
        reply.body,
        reply.retry_after_ms,
        refusal_reason=parse_refusal_reason(int(getattr(reply, 'refusal_reason', 0))),
    )
