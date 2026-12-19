"""Keep admitted heartbeats' dependencies alive during runtime shutdown."""
from contextlib import contextmanager
from functools import wraps
import threading
import time

from mesh.wire.status import DynError, DynStatus as D

_DRAIN_REASON = 'heartbeat runtime draining'


class _HeartbeatDraining(DynError):
    """Distinguish a local drain refusal from a handler's other failures."""


class HeartbeatDrain:
    def __init__(self):
        self.condition = threading.Condition()
        self.active = {}
        self.draining = False

    @contextmanager
    def track(self, ctx):
        token = object()
        with self.condition:
            if self.draining:
                raise _HeartbeatDraining(D.RETRY_UNAVAILABLE, _DRAIN_REASON)
            self.active[token] = ctx.deadline
        try:
            yield
        finally:
            with self.condition:
                self.active.pop(token, None)
                self.condition.notify_all()

    def wait(self, *, deadline=None):
        # [DECISION] Preserve the original admitted request deadlines. No new
        # caller enters after drain starts, and no shutdown grace extends an
        # RPC. In particular, do not cancel a forwarding channel while its
        # caller can still receive the receipt-backed result.
        with self.condition:
            self.draining = True
            while self.active:
                target = max(self.active.values())
                if deadline is not None:
                    target = min(target, deadline)
                remaining = target - time.monotonic()
                if remaining <= 0:
                    return
                self.condition.wait(remaining)


class _GrantDraining(DynError):
    """Distinguish a graceful grant drain refusal from handler errors."""


class GrantDrain:
    """Track in-flight local and forwarded DynGrant RPCs during graceful stop.

    When draining starts, new DynGrant RPCs are rejected immediately with
    RETRY_NOT_LEADER (if local leader) or RETRY_UNAVAILABLE (if follower) over
    the still-open gRPC listener so callers fail over cleanly with zero
    UNKNOWN_COMMIT, while already-admitted local and forwarded RPCs finish
    within the shutdown bound.
    """

    def __init__(self):
        self.condition = threading.Condition()
        self.local_active = {}
        self.forward_active = {}
        self.draining = False

    def start_draining(self):
        with self.condition:
            self.draining = True
            self.condition.notify_all()

    @contextmanager
    def track(self, ctx, *, kind='local'):
        token = object()
        bucket = self.local_active if kind == 'local' else self.forward_active
        with self.condition:
            if self.draining:
                status = D.RETRY_NOT_LEADER if kind == 'local' else D.RETRY_UNAVAILABLE
                raise _GrantDraining(status, 'grant runtime draining')
            bucket[token] = ctx.deadline
        try:
            yield
        finally:
            with self.condition:
                bucket.pop(token, None)
                self.condition.notify_all()

    def wait_local(self, deadline):
        with self.condition:
            self.draining = True
            while self.local_active:
                target = min(max(self.local_active.values()), deadline)
                remaining = target - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            return len(self.local_active)

    def wait_all(self, deadline):
        with self.condition:
            self.draining = True
            while self.local_active or self.forward_active:
                active_deadlines = [*self.local_active.values(), *self.forward_active.values()]
                target = min(max(active_deadlines), deadline)
                remaining = target - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            return len(self.local_active) + len(self.forward_active)


def drain_heartbeat(fn):
    @wraps(fn)
    def call(self, ctx, body):
        try:
            with self._rpc_drain.track(ctx):
                return fn(self, ctx, body)
        except _HeartbeatDraining as exc:
            from ..dyn_service import HandlerResult
            counters = getattr(self, 'traffic', None)
            if counters is not None:
                counters.refusal('Heartbeat', exc.status, _DRAIN_REASON,
                                 participant=ctx.participant_id, sequence=ctx.sequence)
            # [DECISION] Match E0's existing 100ms refusal pacing advice;
            # callers retain their original budgets and standby walk.
            return HandlerResult(D.RETRY_UNAVAILABLE, retry_after_ms=100)
    return call
