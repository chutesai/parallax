"""C-RC2-51: bounded heartbeat read projections, never effect authority."""

from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import wraps
import random
import threading
import time

from mesh.control.client import StoreError, StoreUnavailable
from mesh.wire.status import DynError, DynStatus as D


class CommittedProjection:
    def __init__(self, window_s, *, clock=time.monotonic, capacity=4096):
        self.window_s, self.clock, self.capacity = window_s, clock, capacity
        self.lock = threading.Lock()
        self.rows = OrderedDict()

    def peek(self, key):
        """Return cached projection value in memory without triggering any store I/O (Item 6 / N5)."""
        with self.lock:
            row = self.rows.get(key)
            if row is not None and self.clock() - row[0] < self.window_s:
                return row[1]
            return None

    def read(self, key, fetch):
        started = self.clock()
        try:
            value = fetch()
        except StoreUnavailable:
            with self.lock:
                previous = self.rows.get(key)
                if previous is not None and self.clock() - previous[0] < self.window_s:
                    return previous[1]
            raise
        except DynError:
            with self.lock:
                self.rows.pop(key, None)
            raise
        with self.lock:
            previous = self.rows.get(key)
            if previous is None or previous[0] <= started:
                self.rows[key] = (started, value)
                self.rows.move_to_end(key)
            while len(self.rows) > self.capacity:
                self.rows.popitem(last=False)
        return value


class StoreRecovery:
    def __init__(self, window_s, down, *, clock=time.monotonic):
        self.window_s, self.down, self.clock = window_s, down, clock
        self.lock = threading.Lock()
        self.last_success = clock()
        self.last_failure = None
        self.is_down = False

    def succeeded(self):
        with self.lock:
            self.last_success = self.clock()

    def failed(self):
        announce = False
        with self.lock:
            self.last_failure = self.clock()
            if not self.is_down and self.last_failure - self.last_success >= self.window_s:
                self.is_down = announce = True
        if announce:
            self.down()

    def unavailable(self):
        # A caller deadline may expire before it can visit every endpoint.
        # Only monitor_store's complete probe pass can announce DOWN.
        with self.lock:
            self.last_failure = self.clock()

    def require_serving(self):
        with self.lock:
            if self.is_down:
                raise DynError(D.RETRY_UNAVAILABLE, "etcd retry window expired; relay DOWN")

    def recently_failed(self):
        with self.lock:
            return self.last_failure is not None and self.clock() - self.last_failure < self.window_s


class HeartbeatDirectory:
    def __init__(self, directory, projection):
        self.directory, self.projection = directory, projection

    def lookup(self, participant_id, incarnation):
        return self.projection.read(
            (participant_id, incarnation),
            lambda: self.directory.lookup(participant_id, incarnation),
        )

    def lookup_cached(self, participant_id, incarnation):
        """In-memory projection lookup with ZERO linearizable store I/O (Item 6 / N5)."""
        return self.projection.peek((participant_id, incarnation))


def recovering_heartbeat(fn):
    @wraps(fn)
    def call(self, ctx, body):
        recovery = getattr(getattr(self, "store", None), "recovery", None)
        if recovery is None:
            return fn(self, ctx, body)
        end = min(ctx.deadline, time.monotonic() + recovery.window_s)
        delay = self.ro["limits"]["store_retry_min_ms"] / 1000
        while True:
            recovery.require_serving()
            if time.monotonic() >= end:
                raise DynError(D.RETRY_UNAVAILABLE, "heartbeat retry window expired")
            try:
                # Queries/forwarding cannot outlive the original logical call.
                with self.store.request_deadline(end):
                    return fn(self, ctx, body)
            except (StoreUnavailable, DynError) as exc:
                if isinstance(exc, DynError) and exc.status not in (
                    D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.UNKNOWN_COMMIT,
                ):
                    raise
                remaining = end - time.monotonic()
                if not recovery.recently_failed() or remaining <= 0:
                    raise
                # N-30 full jitter; reuse the exact signed request and deadline.
                if self._stop.wait(random.uniform(0, min(delay, remaining))):
                    raise DynError(D.RETRY_UNAVAILABLE, "heartbeat runtime stopped") from None
                delay = min(delay * 2, recovery.window_s)
    return call


def monitor_store(runtime):
    """Probe ALL configured members, including when no trainer is calling."""
    store, recovery = runtime.store, runtime.store.recovery
    floor = runtime.ro["limits"]["store_retry_min_ms"] / 1000
    query = runtime.ro["limits"]["rpc_query_deadline_ms"] / 1000
    cadence = min(runtime.ro["timing"]["T_hb"] / 1000, recovery.window_s / 2)
    delay = floor

    def probe(endpoint, deadline):
        try:
            # NUL is a harmless count-only read; cluster quarantine still applies.
            store._post("/v3/kv/range", {"key": "AA==", "count_only": True},
                        mutating=False, endpoints=[endpoint], deadline=deadline)
            return True
        except StoreUnavailable:
            return False
        except StoreError:
            # Definite refusals prove reachability, never effect authority.
            recovery.succeeded()
            return True

    # [DECISION] Probe members concurrently under the sealed query deadline and
    # remaining N-30 window. Backoff is NOT a query timeout: a slow/dead first
    # voter must not consume the time in which a surviving voter can respond.
    with ThreadPoolExecutor(max_workers=len(store.endpoints), thread_name_prefix="dyn-store-probe") as pool:
        while not runtime._stop.is_set():
            with recovery.lock:
                end = recovery.last_success + recovery.window_s
            deadline = min(time.monotonic() + query, end)
            pending = {pool.submit(probe, ep, deadline) for ep in list(store.endpoints)}
            reached = False
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in done:
                    reached = job.result() or reached
                if reached:
                    break
            # Join the bounded pass before starting another; never accumulate
            # probes or abandon store dependencies during runtime shutdown.
            for job in pending:
                reached = job.result() or reached
            if reached:
                delay = floor
                with recovery.lock:
                    pause = max(0, min(cadence, recovery.last_success + recovery.window_s / 2 - time.monotonic()))
                runtime._stop.wait(pause)
            else:
                recovery.failed()
                if recovery.is_down:
                    return
                with recovery.lock:
                    remaining = max(0, recovery.last_success + recovery.window_s - time.monotonic())
                runtime._stop.wait(min(random.uniform(0, delay), remaining))
                delay = min(delay * 2, recovery.window_s)
