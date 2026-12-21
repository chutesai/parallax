"""Classed request admission, per-learner fair queuing, and adaptive backpressure for relays.

Closes W6 / Limits 6.1, 6.2, 6.9 (Rank 8):
- Isolates control/heartbeat/lease/grant RPCs from slow blob and trunk transfers.
- Bounds each traffic class with its own concurrency slots, execution worker pool,
  short queue-wait smoothing, and separate deadline ceiling (control RPCs are never
  stretched to the 540 s bulk submit deadline).
- Enforces round-robin per-learner fair queuing so a bursty learner cannot starve
  other learners sharing the same relay.
- Emits jittered, load-scaled ``retry_after_ms`` backpressure instead of synchronized
  refusal storms.

Kill switch: ``MESH_RELAY_CLASSED_ADMISSION=0`` reverts ``DynDispatcher`` to the
legacy single-semaphore refuse-not-queue path.
"""
from __future__ import annotations

import concurrent.futures
import os
import random
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from mesh.runtime import said_hooks as _said_hooks

TRAFFIC_CLASSES: tuple[str, ...] = ("control", "join", "trunk", "blob")

_TRUNK_METHODS: frozenset[tuple[str, str]] = frozenset({
    ("DynTrunk", "Contribute"),
    ("DynFAA", "Submit"),
    ("DynPublication", "PublishState"),
    ("DynPublication", "Ack"),
})

_SIGNER_KID_MARKER = b"\x6dsigner_key_id\x58\x22"
_PID_MARKER = b"\x6eparticipant_id"


def classed_admission_enabled(run_object=None, *, env=None) -> bool:
    """Return True when classed admission is active.

    Item 3 (N3): Selection is strictly by the sealed RunObject parameter
    ``run_object["relay_tier_policy"]["classed_admission"]``. Process
    environment variables MUST NOT override the sealed value in either
    direction. Absent ``relay_tier_policy`` defaults to ``False`` (exact
    589306942 behavior).
    """
    _ = env
    if isinstance(run_object, dict):
        pol = run_object.get("relay_tier_policy")
        if isinstance(pol, dict) and "classed_admission" in pol:
            return bool(pol["classed_admission"])
    return False


def unverified_per_address_enabled(run_object=None) -> bool:
    """True only when the run seals ``relay_tier_policy.unverified_per_address``.

    With it, a caller the relay cannot verify is charged to its ADDRESS; without it (the default)
    to its transport connection, as before.
    """
    if isinstance(run_object, dict):
        pol = run_object.get("relay_tier_policy")
        if isinstance(pol, dict):
            return pol.get("unverified_per_address") is True
    return False


def classify_rpc(service: str, method: str) -> str:
    """Map ``(service, method)`` to one of ``TRAFFIC_CLASSES``."""
    svc = service.removeprefix("mesh.dyn.v1.")
    if svc == "DynBlob" and method in ("Get", "Put"):
        return "blob"
    if svc == "DynJoin":
        return "join"
    if (svc, method) in _TRUNK_METHODS:
        return "trunk"
    return "control"


def classify_grpc_method(full_method: str) -> str:
    """Classify a full gRPC method path (e.g. ``/mesh.dyn.v1.DynSession/Heartbeat``) for server thread routing (F9)."""
    path = str(full_method or "").lstrip("/")
    if "/" not in path:
        return "control"
    service, method = path.split("/", 1)
    if service.startswith("mesh.dyn.v1."):
        return classify_rpc(service, method)
    if service.endswith("Backbone"):
        if method in ("Ping", "Health"):
            return "control"
        return "trunk"
    return "control"


class ClassedServerExecutor(concurrent.futures.Executor):
    """Dual-pool gRPC server executor reserving dedicated threads for control/lease RPCs (F9).

    A saturated bulk/blob/trunk/join flood can fill ``_bulk_pool`` and its work queue
    without ever blocking ``_control_pool`` from immediately executing Heartbeat, Grant,
    Read, Ping, and Health RPCs.
    """

    def __init__(
        self,
        *,
        control_workers: int,
        bulk_workers: int,
        pool_factory=concurrent.futures.ThreadPoolExecutor,
    ) -> None:
        self.control_workers = max(4, int(control_workers))
        self.bulk_workers = max(4, int(bulk_workers))
        self._control_pool = pool_factory(
            max_workers=self.control_workers,
            thread_name_prefix="grpc-ctrl",
        )
        self._bulk_pool = pool_factory(
            max_workers=self.bulk_workers,
            thread_name_prefix="grpc-bulk",
        )
        self._tls = threading.local()

    def set_next_class(self, traffic_class: str) -> None:
        self._tls.next_class = traffic_class

    def submit(self, fn, /, *args, **kwargs):
        cls = getattr(self._tls, "next_class", None)
        self._tls.next_class = None
        if cls == "control":
            return self._control_pool.submit(fn, *args, **kwargs)
        return self._bulk_pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        try:
            self._control_pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        finally:
            self._bulk_pool.shutdown(wait=wait, cancel_futures=cancel_futures)


def make_control_routing_interceptor(executor: ClassedServerExecutor):
    """Build a gRPC ServerInterceptor that routes each incoming RPC on the poller thread before pool dispatch (F9)."""
    import grpc

    class _ControlRoutingInterceptor(grpc.ServerInterceptor):
        def intercept_service(self, continuation, handler_call_details):
            executor.set_next_class(classify_grpc_method(handler_call_details.method))
            return continuation(handler_call_details)

    return _ControlRoutingInterceptor()


def _connection_key(grpc_context) -> str:
    if grpc_context is not None:
        peer_fn = getattr(grpc_context, "peer", None)
        if callable(peer_fn):
            try:
                peer = str(peer_fn() or "")
                if peer:
                    return "peer:" + peer
            except Exception:
                pass
    return "conn:anonymous"


def _address_key(grpc_context) -> str:
    """``addr:<ip>`` for an IPv4 or IPv6 transport peer (the source port is dropped: one host is one
    key however many connections it opens); any other peer form keeps its connection key."""
    key = _connection_key(grpc_context)
    peer = key[len("peer:"):] if key.startswith("peer:") else ""
    if peer.startswith("ipv4:"):
        host = peer[len("ipv4:"):].rsplit(":", 1)[0]
        return "addr:" + host if host else key
    if peer.startswith("ipv6:"):
        rest = peer[len("ipv6:"):].replace("%5B", "[").replace("%5D", "]").replace("%5b", "[").replace("%5d", "]")
        host = rest.rsplit(":", 1)[0].strip("[]")
        return "addr:" + host if host else key
    return key


def extract_learner_key(
    raw: object,
    grpc_context=None,
    *,
    authenticator=None,
    service: str = "",
    method: str = "",
    per_address: bool = False,
) -> str:
    """Return the verified learner identity key for fair queuing (F7).

    Never byte-scans or trusts unverified request fields: only an Ed25519
    signature verified against ``authenticator`` yields a ``pid:...`` key.
    Any unverified, malformed, Join, or streaming request is charged to its
    transport connection (``peer:...``).
    """
    svc = service.removeprefix("mesh.dyn.v1.")
    _unverified = _address_key if per_address else _connection_key
    if (
        svc != "DynJoin"
        and authenticator is not None
        and isinstance(raw, (bytes, bytearray, memoryview))
        and 0 < len(raw) <= 1_100_000
    ):
        try:
            from mesh.runtime.backbone import dyn_pb2
            from mesh.wire import envelope, ids
            frame = dyn_pb2.Rpc.FromString(bytes(raw))
            signed = frame.signed_rpc_auth
            if signed and len(signed) <= 4096:
                verify_fn = getattr(authenticator, "verify_fairness_identity", None)
                if callable(verify_fn):
                    try:
                        verified = verify_fn(signed, method=method, payload_bytes=frame.body)
                    except TypeError:
                        verified = verify_fn(signed, method=method)
                    if isinstance(verified, str) and verified:
                        return verified
                else:
                    # Duck-typed key-table authenticators (e.g. unit test fixtures)
                    by_kid = getattr(authenticator, "_by_kid", None)
                    if isinstance(by_kid, dict):
                        import hashlib
                        opened = envelope.open_envelope(signed)
                        pub = by_kid.get(opened.get("signer_key_id"))
                        if isinstance(pub, bytes) and len(pub) == 32:
                            verified_env = envelope.verify("rpc-auth", signed, pub)
                            body = getattr(verified_env, "body", None)
                            if isinstance(body, dict):
                                if method and body.get("method") != method:
                                    return _unverified(grpc_context)
                                if frame.body and body.get("payload_digest") not in (None, hashlib.sha256(frame.body).digest()):
                                    return _unverified(grpc_context)
                                if isinstance(body.get("participant_id"), str) and body["participant_id"]:
                                    return "pid:" + body["participant_id"]
                            return "kid:" + ids.kid(pub).hex()
        except Exception:
            pass
    return _unverified(grpc_context)


@dataclass
class _Waiter:
    learner_key: str
    event: threading.Event
    granted: bool = False
    cancelled: bool = False


class ClassFairLimiter:
    """Bounded concurrency limiter with round-robin per-learner fair queuing and jittered backpressure."""

    def __init__(
        self,
        name: str,
        *,
        slots: int,
        max_queue: int | None = None,
        queue_wait_s: float = 0.5,
        base_retry_after_ms: int = 100,
        max_retry_after_ms: int = 5000,
        max_per_learner: int = 0,
        max_queue_per_learner: int = 0,
    ) -> None:
        if type(slots) is not int or slots < 1:
            raise ValueError(f"{name}: slots must be a positive integer")
        self.name = name
        self.slots = slots
        self.max_queue = max(slots * 4, 32) if max_queue is None else max(0, int(max_queue))
        self.queue_wait_s = max(0.0, float(queue_wait_s))
        self.base_retry_after_ms = max(1, int(base_retry_after_ms))
        self.max_retry_after_ms = max(self.base_retry_after_ms, int(max_retry_after_ms))
        self.max_per_learner = max(0, int(max_per_learner))
        self.max_queue_per_learner = max(0, int(max_queue_per_learner))

        self._lock = threading.Lock()
        self._in_flight = 0
        self._queued = 0
        self._learner_in_flight: dict[str, int] = {}
        self._learner_queues: OrderedDict[str, deque[_Waiter]] = OrderedDict()
        self._rng = random.Random()

        # Counters for observability / telemetry
        self.admitted_total = 0
        self.queued_total = 0
        self.busy_total = 0

    def _retry_after_ms_locked(self) -> int:
        # Scale retry hint smoothly with saturation + jitter to prevent synchronized storms.
        pressure = (self._in_flight + self._queued) / float(max(1, self.slots))
        raw = self.base_retry_after_ms * (1.0 + pressure)
        jittered = int(raw * self._rng.uniform(0.75, 1.25))
        return max(self.base_retry_after_ms, min(self.max_retry_after_ms, jittered))

    def _learner_can_enter_locked(self, learner_key: str) -> bool:
        if self.max_per_learner <= 0:
            return True
        return self._learner_in_flight.get(learner_key, 0) < self.max_per_learner

    def _has_eligible_waiter_locked(self) -> bool:
        """Return True iff at least one queued learner is currently eligible (under its cap)."""
        if self._queued <= 0 or not self._learner_queues:
            return False
        empty_keys: list[str] = []
        eligible = False
        for key, q in self._learner_queues.items():
            while q and q[0].cancelled:
                q.popleft()
                self._queued = max(0, self._queued - 1)
            if not q:
                empty_keys.append(key)
                continue
            if self._learner_can_enter_locked(key):
                eligible = True
                break
        for key in empty_keys:
            self._learner_queues.pop(key, None)
        return eligible

    def acquire(
        self,
        learner_key: str,
        *,
        deadline: float,
    ) -> tuple[bool, int]:
        """Acquire one slot for ``learner_key`` or return ``(False, retry_after_ms)``."""
        now = time.monotonic()
        remaining = max(0.0, deadline - now)

        with self._lock:
            # F3: an eligible arrival may take a free slot whenever its own queue is empty
            # and all existing waiters belong to learners blocked by their own per-learner cap.
            own_q = self._learner_queues.get(learner_key)
            if (
                self._in_flight < self.slots
                and self._learner_can_enter_locked(learner_key)
                and not own_q
                and not self._has_eligible_waiter_locked()
            ):
                self._in_flight += 1
                self._learner_in_flight[learner_key] = self._learner_in_flight.get(learner_key, 0) + 1
                self.admitted_total += 1
                return True, 0

            # Cap wait to a fraction of remaining RPC deadline so short-deadline callers
            # receive RELAY_BUSY with retry_after_ms instead of timing out in queue.
            wait_budget = min(self.queue_wait_s, remaining * 0.25)
            q_for_learner = self._learner_queues.get(learner_key)
            learner_q_len = len(q_for_learner) if q_for_learner is not None else 0
            if (
                wait_budget <= 0.001
                or self.max_queue <= 0
                or self._queued >= self.max_queue
                or (self.max_queue_per_learner > 0 and learner_q_len >= self.max_queue_per_learner)
            ):
                self.busy_total += 1
                return False, self._retry_after_ms_locked()

            waiter = _Waiter(learner_key=learner_key, event=threading.Event())
            if q_for_learner is None:
                q_for_learner = deque()
                self._learner_queues[learner_key] = q_for_learner
            q_for_learner.append(waiter)
            self._queued += 1
            self.queued_total += 1

        # Wait outside lock for slot handoff or wait_budget expiry.
        waiter.event.wait(timeout=wait_budget)

        with self._lock:
            if waiter.granted:
                self.admitted_total += 1
                return True, 0
            waiter.cancelled = True
            q = self._learner_queues.get(learner_key)
            if q is not None:
                try:
                    q.remove(waiter)
                    self._queued = max(0, self._queued - 1)
                except ValueError:
                    pass
                if not q:
                    # F5: OrderedDict is the round-robin order; popping removes the key in O(1).
                    self._learner_queues.pop(learner_key, None)
            self.busy_total += 1
            return False, self._retry_after_ms_locked()

    def release(self, learner_key: str) -> None:
        """Release one slot held by ``learner_key`` and wake as many eligible waiters as there are free slots."""
        woken: list[_Waiter] = []
        with self._lock:
            cur = self._learner_in_flight.get(learner_key, 0)
            if cur <= 1:
                self._learner_in_flight.pop(learner_key, None)
            else:
                self._learner_in_flight[learner_key] = cur - 1
            self._in_flight = max(0, self._in_flight - 1)
            while self._in_flight < self.slots and self._queued > 0:
                w = self._dispatch_next_locked()
                if w is None:
                    break
                woken.append(w)
        for w in woken:
            w.event.set()

    def _dispatch_next_locked(self) -> _Waiter | None:
        if self._in_flight >= self.slots or self._queued <= 0 or not self._learner_queues:
            return None
        # Round-robin across learners with queued waiters, skipping any learner at its cap.
        n = len(self._learner_queues)
        for _ in range(n):
            if not self._learner_queues:
                return None
            key = next(iter(self._learner_queues))
            q = self._learner_queues[key]
            while q and q[0].cancelled:
                q.popleft()
                self._queued = max(0, self._queued - 1)
            if not q:
                del self._learner_queues[key]
                continue
            if not self._learner_can_enter_locked(key):
                self._learner_queues.move_to_end(key)
                continue
            waiter = q.popleft()
            self._queued = max(0, self._queued - 1)
            if q:
                self._learner_queues.move_to_end(key)
            else:
                del self._learner_queues[key]
            waiter.granted = True
            self._in_flight += 1
            self._learner_in_flight[key] = self._learner_in_flight.get(key, 0) + 1
            return waiter
        return None

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "slots": self.slots,
                "in_flight": self._in_flight,
                "queued": self._queued,
                "queued_learners": len(self._learner_queues),
                "active_learners": len(self._learner_in_flight),
                "admitted_total": self.admitted_total,
                "queued_total": self.queued_total,
                "busy_total": self.busy_total,
            }


class ClassedAdmissionController:
    """Four-class isolated admission controller (control, join, trunk, blob)."""

    def __init__(
        self,
        class_limits: dict[str, int],
        *,
        base_retry_after_ms: int = 100,
        env=None,
        unverified_per_address: bool = False,
    ) -> None:
        self.unverified_per_address = bool(unverified_per_address)
        source = os.environ if env is None else env
        default_wait = float(source.get("MESH_RELAY_QUEUE_WAIT_S", "0.5") or "0.5")
        per_learner_raw = source.get("MESH_RELAY_PER_LEARNER_INFLIGHT")
        per_learner_override = int(per_learner_raw) if per_learner_raw is not None and per_learner_raw.strip() != "" else None

        self._limiters: dict[str, ClassFairLimiter] = {}
        for cls in TRAFFIC_CLASSES:
            slots = int(class_limits[cls])
            if slots < 1:
                raise ValueError(f"class {cls} slots must be >= 1")
            wait_s = default_wait if cls == "control" else max(default_wait, 1.5 if default_wait > 0 else 0.0)
            # When per-learner cap is unset, default to bounding noisy neighbors when
            # slots >= 4 (so single-slot unit tests don't confuse per-learner cap with queue wait).
            if per_learner_override is not None:
                per_learner = max(0, per_learner_override)
            elif slots >= 4:
                per_learner = max(4, slots // 2) if cls == "control" else max(2, slots // 4)
            else:
                per_learner = 0
            max_q = max(slots * 4, 32)
            max_q_per_learner = max(8, max_q // 4) if slots >= 4 else max_q
            self._limiters[cls] = ClassFairLimiter(
                cls,
                slots=slots,
                max_queue=max_q,
                queue_wait_s=wait_s,
                base_retry_after_ms=base_retry_after_ms,
                max_per_learner=per_learner,
                max_queue_per_learner=max_q_per_learner,
            )

    def slots_for(self, traffic_class: str) -> int:
        return self._limiters[traffic_class].slots

    def total_slots(self) -> int:
        return sum(lim.slots for lim in self._limiters.values())

    def acquire(
        self,
        service: str,
        method: str,
        raw: object,
        grpc_context,
        deadline: float,
        *,
        authenticator=None,
    ) -> tuple[bool, object, int, str]:
        traffic_class = classify_rpc(service, method)
        limiter = self._limiters[traffic_class]
        learner_key = extract_learner_key(
            raw,
            grpc_context,
            authenticator=authenticator,
            service=service,
            method=method,
            per_address=self.unverified_per_address,
        )
        ok, retry_after_ms = limiter.acquire(learner_key, deadline=deadline)
        if not ok:
            _said_hooks.relay_admission_busy(self, traffic_class, learner_key, service, method, limiter)
            return False, None, retry_after_ms, traffic_class
        return True, (lambda lim=limiter, lk=learner_key: lim.release(lk)), 0, traffic_class

    def stats(self) -> dict[str, dict[str, int]]:
        return {cls: lim.stats() for cls, lim in self._limiters.items()}
