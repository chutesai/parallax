"""Fail-closed dynamic RPC dispatch (CONTRACTS v1-rc2 B6).

[DECISION] Missing handlers return UNSUPPORTED_VERSION without verification/effects,
except missing dependencies or a stopped dispatcher always return RETRY_UNAVAILABLE.
Wire validation precedes decoding/hashing. A complete signed field in an invalid
frame is still signature-checkable; incomplete wrappers return BAD_CANONICAL.
B6.3.1 order: step-1 wrapper errors, version, package, WRONG_RUN, class caps,
handler max_body, WRONG_INCARNATION, other authenticator statuses, handler.
The Authenticator must not consume sequence or perform effects on failed requests.

[DECISION] 16 active calls, 100ms busy retry, 30s maximum RPC duration, configurable.
Workers are daemon threads: a hung dependency/handler cannot park a gRPC worker
indefinitely. Caller exit releases admission; executing workers retain a separate
permit until exit, capped at twice admission with no pending work queue. Handlers
MUST observe ctx.deadline before effects; Python cannot forcibly cancel an effect.
"""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import queue
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol

import grpc

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus, RefusalReason, SUCCESS, parse_refusal_reason, parse_status
from . import backbone_pb2, dyn_pb2

from mesh.runtime import said_hooks as _said_hooks
log = logging.getLogger(__name__)
S = DynStatus


class Authenticator(Protocol):
    def authenticate(self, signed_rpc_auth: bytes, *, service: str, method: str,
                     payload_preimage: bytes, pb_protocol_version: int,
                     join_node_pubkey: bytes | None) -> Any:
        """Perform B1.3.3 steps 1-7, including RpcAuth schema/required/unknown
        fields, expiry, scope, revocation, AuthKey, incarnation and sequence.
        Raise DynError (MISSING_FIELD/UNKNOWN_FIELD/RECORD_REJECTED for schema).
        Return Verified-like .body or an AuthContext exposing RpcAuth attributes.
        IDEMPOTENT_REPLAY may carry .reply bytes. No effects on failed requests.
        """
        ...


_AUTH_TYPES = dict(v=int, run_genesis_id=str, run_id=str, lineage_id=str,
                   participant_id=str, incarnation=int, method=str,
                   protocol_version=int, package_digest=bytes,
                   payload_digest=bytes, sequence=int)


def _auth_body(verified):
    if hasattr(verified, 'body'):
        return verified.body
    return {name: getattr(verified, name) for name in _AUTH_TYPES if hasattr(verified, name)}


def _equal(value, expected):
    return type(value) is type(expected) and value == expected


class PolicyView(Protocol):
    protocol_version_min: int
    protocol_version_max: int
    implemented_versions: set[int]
    packages: set[bytes]
    packages_revoked: set[bytes]
    valid_from_token: dict[bytes, int]
    committed_token_clock: int
    run_genesis_id: str
    run_id: str
    lineage_id: str


class ControlStore(Protocol):
    """Opaque dependency slot; package A supplies the concrete client."""
    ...


@dataclass
class DynContext:
    config: Any = None
    store: Any = None
    servicer: Any = None
    control_store: ControlStore | None = None
    authenticator: Authenticator | None = None
    policy_view: PolicyView | None = None


class RequestCancellation(threading.Event):
    """One RPC's original event and exact active transport worker generation."""
    def __init__(self, store):
        super().__init__()
        self.store = store
        self._worker_lock = threading.Lock()
        self._worker = None

    def set(self):
        # Serialize with worker retirement: a delayed callback cannot cancel a
        # later request whose OS thread identifier happens to be reused.
        with self._worker_lock:
            super().set()
            cancel = getattr(self.store, 'cancel_requests', None)
            if self._worker is not None and callable(cancel):
                try:
                    cancel(self._worker)
                except Exception:
                    log.exception('dyn RPC transport cancellation failed')

    @contextmanager
    def scope(self):
        with self._worker_lock:
            self._worker = threading.get_ident()
        cancellation = getattr(self.store, 'request_cancellation', lambda _: nullcontext())
        try:
            with cancellation(self):
                yield
        finally:
            with self._worker_lock:
                self._worker = None


@dataclass(frozen=True)
class RunBinding:
    run_genesis_id: str
    run_id: str
    lineage_id: str


@dataclass(frozen=True)
class HandlerContext:
    auth: Any
    binding: RunBinding
    deadline: float  # monotonic seconds
    context: DynContext
    cancel: threading.Event | None = None

    @property
    def participant_id(self):
        return _auth_body(self.auth)['participant_id']

    @property
    def incarnation(self):
        return _auth_body(self.auth)['incarnation']

    @property
    def method(self):
        return _auth_body(self.auth)['method']

    @property
    def sequence(self):
        return _auth_body(self.auth)['sequence']

    @property
    def protocol_version(self):
        return _auth_body(self.auth)['protocol_version']

    @property
    def package_digest(self):
        return _auth_body(self.auth)['package_digest']

    @property
    def signer_key(self):
        return self.auth.signer_pubkey

    @property
    def relay_partial(self):
        return getattr(self.auth, 'relay_partial', False) is True


@dataclass
class HandlerResult:
    status: DynStatus | int
    body: bytes = b''
    retry_after_ms: int = 0
    frames: Iterable[backbone_pb2.Frame] = field(default_factory=tuple)
    refusal_reason: RefusalReason | int = RefusalReason.UNSPECIFIED


@dataclass(frozen=True)
class StreamRequest:
    """Put normalizer result. Package E validates/normalizes ALL raw Frames per B6.5.1.

    payload_preimage is the canonical {frame_count, header, payload_digest} map.
    body is the bounded/spooled stream handle passed to the registered handler.
    No stream effect is allowed during normalization. If normalization rejects
    after extracting authentication, raise DynError with .request: StreamRequest
    so wrapper/version/package precedence remains decidable. Without a complete
    authentication preimage only step-1 BAD_CANONICAL is decidable.
    """
    signed_rpc_auth: bytes
    protocol_version: int
    payload_preimage: bytes
    body: Any


@dataclass
class _Registration:
    handler: Callable
    allow_incarnation_zero: bool
    max_body: int
    normalizer: Callable | None = None


def validate_protobuf(raw: bytes, message_type):
    """B6.5.1 strict singular Rpc/JoinReq frame validator, before hashing."""
    fields = {1: 2, 2: 0, 3: 2}
    if message_type is dyn_pb2.JoinReq:
        fields[4] = 2
    elif message_type is not dyn_pb2.Rpc:
        raise ValueError('only Rpc and JoinReq framing is supported')
    pos, seen = 0, set()
    complete = 0

    def varint():
        nonlocal pos
        value, start = 0, pos
        for shift in range(0, 70, 7):
            if pos >= len(raw):
                raise DynError(S.BAD_CANONICAL, 'truncated varint')
            byte = raw[pos]
            pos += 1
            value |= (byte & 127) << shift
            if not byte & 128:
                if value > (1 << 64) - 1 or (pos - start > 1 and byte == 0):
                    raise DynError(S.BAD_CANONICAL, 'nonminimal/overflow varint')
                return value
        raise DynError(S.BAD_CANONICAL, 'overflow varint')

    try:
        while pos < len(raw):
            tag = varint()
            number, wire = tag >> 3, tag & 7
            if number in seen or number not in fields or fields[number] != wire:
                raise DynError(S.BAD_CANONICAL, 'duplicate/unknown field or wrong wire type')
            value = varint()
            if wire == 2:
                pos += value
                if pos > len(raw):
                    raise DynError(S.BAD_CANONICAL, 'truncated bytes')
            elif value > 0xffffffff:
                raise DynError(S.BAD_CANONICAL, 'uint32 overflow')
            seen.add(number)
            complete = pos
    except DynError as exc:
        if 1 in seen:
            exc.frame = message_type.FromString(raw[:complete])
        raise
    return message_type.FromString(raw)


class DynDispatcher:
    def __init__(self, context: DynContext | None = None, *, max_concurrency: int = 16,
                 max_rpc_seconds: float = 30., retry_after_ms: int = 100,
                 class_limits: dict[str, int] | None = None,
                 run_object: dict | None = None):
        if type(max_concurrency) is not int or max_concurrency < 1 or not 0 < max_rpc_seconds < float('inf') or retry_after_ms < 1:
            raise ValueError('positive finite dispatcher limits required')
        from .admission_control import (
            ClassedAdmissionController,
            TRAFFIC_CLASSES,
            classed_admission_enabled,
        )
        self.context = context or DynContext()
        self._run_object = run_object
        self.max_rpc_seconds = max_rpc_seconds
        self.retry_after_ms = retry_after_ms
        ro = run_object if isinstance(run_object, dict) else getattr(getattr(self.context, 'relay_runtime', None), 'ro', None)
        self._classed_enabled = classed_admission_enabled(ro)
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._class_limits: dict[str, int] = (
            {c: int(class_limits[c]) for c in TRAFFIC_CLASSES}
            if class_limits is not None
            else {c: max_concurrency for c in TRAFFIC_CLASSES}
        )
        self._admission: ClassedAdmissionController | None = (
            ClassedAdmissionController(self._class_limits, base_retry_after_ms=retry_after_ms,
                                       unverified_per_address=self._unverified_per_address())
            if self._classed_enabled
            else None
        )
        self._execution_lock = threading.Lock()
        self._active_executions = 0
        self._class_active_executions: dict[str, int] = {c: 0 for c in TRAFFIC_CLASSES}
        self._class_exec_pools: dict[str, object] = {}
        self._retiring_store = None
        self._max_concurrency = max_concurrency
        self._concurrency_frozen = False
        self._handlers: dict[tuple[str, str], _Registration] = {}
        self._pre_auth = {}
        self._lifecycle = []
        self._started_callbacks = []
        self._running = False
        pool = getattr(self, '_exec_pool', None)
        if pool is not None:
            self._exec_pool = None
            pool.shutdown(wait=False, cancel_futures=False)
        self._lifecycle_lock = threading.RLock()

    @property
    def max_concurrency(self) -> int:
        """Bound on admitted RPCs; executing workers are separately capped at twice this."""
        return self._max_concurrency

    @property
    def total_admission_slots(self) -> int:
        """Total concurrency slots across all classes (or legacy max_concurrency)."""
        if self._admission is not None:
            return self._admission.total_slots()
        return self._max_concurrency

    def admission_stats(self) -> dict:
        if self._admission is not None:
            return {'mode': 'classed', 'classes': self._admission.stats()}
        return {'mode': 'legacy', 'max_concurrency': self._max_concurrency,
                'active_executions': self._active_executions}

    def set_class_limits(self, class_limits: dict[str, int], *, enabled: bool | None = None) -> None:
        """Configure per-class admission slot limits before successful start."""
        from .admission_control import ClassedAdmissionController, TRAFFIC_CLASSES, classed_admission_enabled
        with self._lifecycle_lock:
            if self._concurrency_frozen:
                raise RuntimeError('configure concurrency before start')
            validated: dict[str, int] = {}
            for cls in TRAFFIC_CLASSES:
                val = class_limits.get(cls)
                if type(val) is not int or val < 1:
                    raise ValueError(f'positive integer concurrency required for class {cls}')
                validated[cls] = val
            self._class_limits = validated
            if enabled is None:
                ro = self._run_object if isinstance(self._run_object, dict) else getattr(getattr(self.context, 'relay_runtime', None), 'ro', None)
                enabled = classed_admission_enabled(ro)
            self._classed_enabled = bool(enabled)
            if self._classed_enabled:
                self._admission = ClassedAdmissionController(
                    self._class_limits, base_retry_after_ms=self.retry_after_ms,
                    unverified_per_address=self._unverified_per_address(),
                )
            else:
                self._admission = None

    def _unverified_per_address(self) -> bool:
        """Sealed ``relay_tier_policy.unverified_per_address`` (absent: False, callers keyed as before)."""
        from .admission_control import unverified_per_address_enabled
        ro = self._run_object if isinstance(self._run_object, dict) else getattr(
            getattr(self.context, 'relay_runtime', None), 'ro', None)
        return unverified_per_address_enabled(ro)

    def set_max_concurrency(self, n: int) -> None:
        """Set a positive integer admission bound before successful start.

        A registered lifecycle start hook may call this (for example with the
        relay runtime's rpc_capacity_bound). Successful start freezes the bound
        permanently, including after stop: timed-out workers may still be executing.
        Invalid bounds raise ValueError; changes after start raise RuntimeError.

        configure_servicer raises config.workers to at least this bound before
        serve constructs the gRPC executor. For a custom mount, provision that
        executor with at least max_concurrency workers; static RPCs share the
        pool and may require additional headroom. Admission workers are separate
        daemon threads, while their gRPC callers wait for results.
        """
        from .admission_control import ClassedAdmissionController, TRAFFIC_CLASSES
        with self._lifecycle_lock:
            if self._concurrency_frozen:
                raise RuntimeError('configure concurrency before start')
            if type(n) is not int or n < 1:
                raise ValueError('positive integer concurrency required')
            # [DECISION] Only replace an unused semaphore; never resize admission
            # after successful start, even following stop/restart.
            self._slots = threading.BoundedSemaphore(n)
            self._max_concurrency = n
            if self._classed_enabled:
                self._class_limits = {c: n for c in TRAFFIC_CLASSES}
                self._admission = ClassedAdmissionController(
                    self._class_limits, base_retry_after_ms=self.retry_after_ms,
                    unverified_per_address=self._unverified_per_address(),
                )

    def register_handler(self, service: str, method: str, handler, *,
                         allow_incarnation_zero: bool = False, max_body: int):
        service = service.removeprefix('mesh.dyn.v1.')
        descriptor = dyn_pb2.DESCRIPTOR.services_by_name.get(service)
        if descriptor is None or method not in descriptor.methods_by_name:
            raise ValueError('unknown dyn service/method')
        if max_body < 0 or not callable(handler):
            raise ValueError('invalid handler or body limit')
        if allow_incarnation_zero and (service, method) != ('DynJoin', 'Join'):
            raise ValueError('G21: incarnation zero is reserved for Join')
        key = service, method
        if key in self._handlers:
            raise ValueError(f'duplicate dyn registration: {key}')
        if self._running:
            raise RuntimeError('register handlers before start')
        self._handlers[key] = _Registration(handler, allow_incarnation_zero, max_body)

    def register_stream_handler(self, service: str, method: str, handler, *,
                                max_body: int, normalizer: Callable | None = None):
        """Get handler returns HandlerResult.frames; Put requires a raw-frame normalizer.

        normalizer(raw_frame_iterator, deadline) -> StreamRequest. max_body bounds
        the normalized preimage; individual bulk frame caps belong to the normalizer.
        """
        if service.removeprefix('mesh.dyn.v1.') != 'DynBlob' or method not in ('Put', 'Get'):
            raise ValueError('only DynBlob Put/Get stream')
        if method == 'Put' and normalizer is None:
            raise ValueError('Put requires B6.5.1 stream normalization')
        self.register_handler(service, method, handler, max_body=max_body)
        self._handlers[('DynBlob', method)].normalizer = normalizer

    def register_pre_auth(self, service, method, hook):
        key = service.removeprefix('mesh.dyn.v1.'), method
        if key != ('DynJoin', 'Join') or not callable(hook):
            raise ValueError('only the bounded Join pre-auth hook is supported')
        if self._running or key in self._pre_auth:
            raise RuntimeError('register pre-auth once before start')
        self._pre_auth[key] = hook

    @staticmethod
    def _source_ip(grpc_context):
        """gRPC transport peer only. Metadata and Join claims are never sources."""
        try:
            kind, address = grpc_context.peer().split(':', 1)
            host, port = address.rsplit(':', 1)
            if kind not in {'ipv4', 'ipv6'} or not port.isdecimal() or not 0 < int(port) < 65536:
                raise ValueError('peer')
            if kind == 'ipv6':
                # The library writes an IPv6 peer with its brackets percent-encoded (ipv6:%5B::1%5D:port).
                # Decode that; a '%' left afterwards is a zone (fe80::1%eth0): still refused below.
                from urllib.parse import unquote
                host = unquote(host)
            if '%' in host:
                raise ValueError('scoped peer')
            ip = ipaddress.ip_address(host.strip('[]'))
            if ip.version != (4 if kind == 'ipv4' else 6):
                raise ValueError('peer family')
            return str(ip.ipv4_mapped or ip) if ip.version == 6 else str(ip)
        except (AttributeError, TypeError, ValueError):
            raise DynError(S.RETRY_UNAVAILABLE, 'transport peer IP required') from None

    def _empty_join_token(self):
        settings = getattr(self.context, 'admission_settings', None)
        if settings is None:
            settings = getattr(getattr(self.context, 'relay_runtime', None), 'admission_settings', None)
        from mesh.identity.admission_policy import AdmissionSettings
        return (isinstance(settings, AdmissionSettings)
                and settings.policy_name in {'open-ish', 'vouch-only'})

    def register_lifecycle(self, start: Callable, stop: Callable):
        if self._running:
            raise RuntimeError('register lifecycle before start')
        self._lifecycle.append((start, stop))

    def discover(self):
        from .dyn_handlers import discover_handler_modules
        for module in discover_handler_modules():
            module.register(self, self.context)

    def start(self):
        with self._lifecycle_lock:
            self._start()

    def _start(self):
        if self._retiring_store is not None:
            raise RuntimeError('dispatcher store retired')
        if self._running:
            return
        try:
            for start, stop in self._lifecycle:
                start()
                self._started_callbacks.append(stop)
        except Exception:
            try:
                self.stop()
            except Exception:
                log.exception('dyn startup cleanup failed')
            raise
        self._concurrency_frozen = True
        self._running = True

    def stop(self):
        with self._lifecycle_lock:
            self._stop()

    def _stop(self):
        self._running = False
        pool = getattr(self, '_exec_pool', None)
        if pool is not None:
            self._exec_pool = None
            pool.shutdown(wait=False, cancel_futures=False)
        class_pools = getattr(self, '_class_exec_pools', None)
        if class_pools:
            for cpool in list(class_pools.values()):
                cpool.shutdown(wait=False, cancel_futures=False)
            class_pools.clear()
        errors = []
        while self._started_callbacks:
            try:
                self._started_callbacks.pop()()
            except Exception as exc:
                log.exception('dyn lifecycle stop failed')
                errors.append(exc)
        if errors:
            raise errors[0]

    def _deadline(self, grpc_context, *, traffic_class: str | None = None):
        started = time.monotonic()
        remaining = grpc_context.time_remaining() if grpc_context is not None else None
        limit = self.max_rpc_seconds
        ro = getattr(getattr(self.context, 'relay_runtime', None), 'ro', None)
        if isinstance(ro, dict):
            limits = ro.get('limits') or {}
            # F4: never apply a blanket 60 s cap. When classed admission is active,
            # take per-class deadlines from sealed relay_tier_policy.class_deadlines_ms
            # when present, else sealed rpc_query_deadline_ms for control/join and
            # sealed rpc_submit_deadline_ms for trunk/blob. When classed admission is
            # off, preserve exact 589306942 rpc_submit_deadline_ms behavior.
            if self._classed_enabled and traffic_class is not None:
                policy = ro.get('relay_tier_policy')
                class_deadlines = policy.get('class_deadlines_ms') if isinstance(policy, dict) else None
                sealed_ms = class_deadlines.get(traffic_class) if isinstance(class_deadlines, dict) else None
                if isinstance(sealed_ms, (int, float)) and sealed_ms > 0:
                    limit = max(limit, float(sealed_ms) / 1000.0)
                elif traffic_class in ('control', 'join'):
                    query_ms = limits.get('rpc_query_deadline_ms')
                    if isinstance(query_ms, (int, float)) and query_ms > 0:
                        limit = max(limit, float(query_ms) / 1000.0)
                    else:
                        sub_ms = limits.get('rpc_submit_deadline_ms')
                        if isinstance(sub_ms, (int, float)) and sub_ms > 0:
                            limit = max(limit, float(sub_ms) / 1000.0)
                else:
                    sub_ms = limits.get('rpc_submit_deadline_ms')
                    if isinstance(sub_ms, (int, float)) and sub_ms > 0:
                        limit = max(limit, float(sub_ms) / 1000.0)
            else:
                sub_ms = limits.get('rpc_submit_deadline_ms')
                if isinstance(sub_ms, (int, float)) and sub_ms > 0:
                    limit = max(limit, float(sub_ms) / 1000.0)
        return started + min(limit, limit if remaining is None else max(0, remaining))

    @staticmethod
    def _reply(result):
        status = parse_status(result.status)
        reason = (
            RefusalReason.UNSPECIFIED
            if status in SUCCESS
            else parse_refusal_reason(int(getattr(result, 'refusal_reason', 0)))
        )
        return dyn_pb2.StatusReply(
            status=status,
            retry_after_ms=result.retry_after_ms,
            body=result.body if status in SUCCESS else b'',
            refusal_reason=int(reason),
        )

    def _evaluate(self, service, method, raw, deadline, source_ip=None, cancel=None):
        # Authentication and the handler often validate the same immutable
        # closure. Share canonical parsing for this one request, including
        # authentication's committed-clock read. Authority is never cached.
        runtime = getattr(self.context, 'relay_runtime', None)
        priority = getattr(getattr(runtime, '_head_lock', None), 'priority', None)
        # Authentication's priority scope ends before the handler. Keep an
        # authenticated closure/current-source query, streamed Put and Ack urgent
        # through their original trust cuts. Otherwise background projections
        # can consume a signed upload's remaining submit budget after its
        # readiness proof and authentication have already succeeded.
        # FairRLock still gives a queued background reader the fifth turn.
        urgent = priority() if callable(priority) and (method == 'Heartbeat'
            or (service,method) in (('DynBlob','Get'),('DynBlob','Put'),('DynRead','Get'),('DynPublication','Ack'))) else nullcontext()
        with cbor.decoding_scope(), urgent:
            return self._evaluate_request(service, method, raw, deadline, source_ip, cancel)

    def _evaluate_request(self, service, method, raw, deadline, source_ip=None, cancel=None):
        if not self._running or self.context.authenticator is None or self.context.policy_view is None:
            raise DynError(S.RETRY_UNAVAILABLE)
        if cancel is not None and cancel.is_set():
            raise DynError(S.RETRY_UNAVAILABLE)
        runtime = getattr(self.context, 'relay_runtime', None)
        if runtime is not None and runtime._stop.is_set():
            raise DynError(S.RETRY_UNAVAILABLE)
        registration = self._handlers.get((service, method))
        if registration is None:
            raise DynError(S.UNSUPPORTED_VERSION)
        if service == 'DynJoin' and len(raw) > 65536:
            raise DynError(S.RECORD_REJECTED, 'Join frame cap')
        if service == 'DynJoin' and self._empty_join_token() and (service, method) not in self._pre_auth:
            raise DynError(S.RETRY_UNAVAILABLE, 'open admission requires pre-auth source limiting')
        errors = []
        if method == 'Put' and service == 'DynBlob':
            if registration.normalizer is None:
                raise DynError(S.RETRY_UNAVAILABLE, 'Put requires stream registration')
            try:
                normalized = registration.normalizer(raw, deadline)
            except DynError as exc:
                errors.append(exc.status)
                normalized = getattr(exc, 'request', None)
                if not isinstance(normalized, StreamRequest):
                    if exc.status in (S.BAD_SIGNATURE, S.BAD_CANONICAL, S.MISSING_FIELD, S.UNKNOWN_FIELD):
                        raise
                    raise DynError(S.BAD_CANONICAL, 'normalizer lacks complete authenticated request') from exc
            signed, version, preimage, body = (normalized.signed_rpc_auth, normalized.protocol_version,
                                               normalized.payload_preimage, normalized.body)
            try:
                cbor.check(preimage)
            except cbor.CanonicalError as exc:
                errors.append(exc.status)
        else:
            try:
                frame = validate_protobuf(raw, dyn_pb2.JoinReq if service == 'DynJoin' else dyn_pb2.Rpc)
            except DynError as exc:
                errors.append(exc.status)
                frame = getattr(exc, 'frame', None)
                if frame is None:
                    raise
            signed, version = frame.signed_rpc_auth, frame.protocol_version
            if service == 'DynJoin':
                body = preimage = cbor.encode({'join_request': frame.join_request, 'join_token': frame.join_token})
                values = (frame.join_request,) if frame.join_token == b'' and self._empty_join_token() else (frame.join_request, frame.join_token)
                for value in values:
                    try:
                        cbor.check(value)
                    except cbor.CanonicalError as exc:
                        errors.append(exc.status)
                if len(frame.join_request) > 32768 or len(frame.join_token) > 16384:
                    errors.append(S.RECORD_REJECTED)
                frame_limit = 65536
            else:
                body = preimage = frame.body
                frame_limit = 4096 if service == 'DynProbe' else (1048576 + 4096 if service == 'DynBlob' else 98304)
                if service == 'DynProbe':
                    preimage = b''
                    if body:
                        errors.append(S.BAD_CANONICAL)
                else:
                    try:
                        cbor.check(body)
                    except cbor.CanonicalError as exc:
                        errors.append(exc.status)
            if len(raw) > frame_limit:
                errors.append(S.RECORD_REJECTED)
            if service not in ('DynJoin', 'DynProbe') and len(preimage) > (1048576 if service == 'DynBlob' else 65536):
                errors.append(S.RECORD_REJECTED)
        if len(preimage) > registration.max_body:
            errors.append(S.SIZE_LIMIT)
        auth = {}
        join_node_pubkey = None
        try:
            auth = envelope.open_envelope(signed)['_body']
            if _AUTH_TYPES.keys() - auth.keys():
                errors.append(S.MISSING_FIELD)
            if auth.keys() - _AUTH_TYPES.keys():
                errors.append(S.UNKNOWN_FIELD)
            for name, expected_type in _AUTH_TYPES.items():
                if name in auth and type(auth[name]) is not expected_type:
                    errors.append(S.BAD_CANONICAL)
                elif name in auth and expected_type is int:
                    if auth[name] < 0:
                        errors.append(S.RECORD_REJECTED)
                    if name == 'v' and auth[name] != 1:
                        errors.append(S.UNKNOWN_FIELD)
            for name, expected in [('protocol_version', version), ('method', method),
                                   ('payload_digest', hashlib.sha256(preimage).digest())]:
                if name not in auth:
                    errors.append(S.MISSING_FIELD)
                elif not _equal(auth[name], expected):
                    errors.append(S.BAD_CANONICAL)
            if type(auth.get('incarnation')) is int and auth['incarnation'] == 0 and not registration.allow_incarnation_zero:
                errors.append(S.WRONG_INCARNATION)
            if service != 'DynJoin' and method not in ('Probe', 'Put'):
                try:
                    decoded = cbor.decode(body)
                    if isinstance(decoded, dict):
                        for name in ('run_genesis_id', 'run_id', 'lineage_id', 'participant_id', 'incarnation'):
                            if name in decoded and name in auth and not _equal(decoded[name], auth[name]):
                                errors.append(S.BAD_CANONICAL)
                except cbor.CanonicalError as exc:
                    errors.append(exc.status)
        except DynError as exc:
            errors.append(exc.status)
        if service == 'DynJoin':
            try:
                join_body = envelope.open_envelope(frame.join_request)['_body']
                join_node_pubkey = join_body.get('node_pubkey') if type(join_body) is dict else None
            except DynError as exc:
                errors.append(exc.status)
            hook = self._pre_auth.get((service, method))
            if hook is not None:
                if len(frame.join_request) > 32768 or len(frame.join_token) > 16384:
                    raise DynError(S.RECORD_REJECTED, 'Join envelope cap')
                decision = hook(join_node_pubkey, source_ip)
                if decision.status != S.OK:
                    return HandlerResult(decision.status, retry_after_ms=decision.retry_after_ms)
            if type(join_node_pubkey) is not bytes or len(join_node_pubkey) != 32:
                errors.append(S.RECORD_REJECTED)
        verified = None
        auth_error = None
        try:
            verified = self.context.authenticator.authenticate(
                signed, service=service, method=method, payload_preimage=preimage,
                pb_protocol_version=version, join_node_pubkey=join_node_pubkey)
        except DynError as exc:
            auth_error = exc
            errors.append(exc.status)
        if verified is not None:
            verified_body = _auth_body(verified)
            if _AUTH_TYPES.keys() - verified_body.keys():
                errors.append(S.MISSING_FIELD)
        # The codec reports status names; all selection uses DynStatus members.
        errors = [S[status] if isinstance(status, str) else S(status) for status in errors]
        for status in (S.BAD_SIGNATURE, S.BAD_CANONICAL, S.MISSING_FIELD, S.UNKNOWN_FIELD):
            if status in errors:
                raise DynError(status)
        view = self.context.policy_view
        low, high = view.protocol_version_min, view.protocol_version_max
        if not 0 <= low <= high or high - low > 1:
            raise DynError(S.RETRY_UNAVAILABLE, 'invalid committed version interval')
        if version < low:
            raise DynError(S.VERSION_TOO_OLD)
        if version > high:
            raise DynError(S.VERSION_TOO_NEW)
        if version not in view.implemented_versions:
            raise DynError(S.UNSUPPORTED_VERSION)
        digest = auth['package_digest']
        if digest in view.packages_revoked:
            raise DynError(S.PACKAGE_REVOKED)
        if digest in view.packages:
            if view.committed_token_clock < view.valid_from_token[digest]:
                raise DynError(S.PACKAGE_NOT_YET_VALID)
        else:
            raise DynError(S.PACKAGE_DIGEST_UNKNOWN)
        binding = RunBinding(view.run_genesis_id, view.run_id, view.lineage_id)
        if any(not _equal(auth[name], getattr(binding, name)) for name in ('run_genesis_id', 'run_id', 'lineage_id')):
            raise DynError(S.WRONG_RUN)
        for status in (S.WRONG_RUN, S.RECORD_REJECTED, S.SIZE_LIMIT, S.WRONG_INCARNATION):
            if status in errors:
                raise DynError(status)
        if service == 'DynJoin' and (auth_error is None or auth_error.status == S.IDEMPOTENT_REPLAY):
            guard = getattr(self.context, 'admission_replay_guard', None)
            if callable(guard):
                guard(join_node_pubkey)
        if auth_error is not None:
            raise auth_error
        if errors:
            raise DynError(errors[0])
        if time.monotonic() >= deadline or not self._running or (cancel is not None and cancel.is_set()):
            raise DynError(S.RETRY_UNAVAILABLE)
        if service == 'DynBlob' and method == 'Get':
            request = cbor.decode(body)
            composition = getattr(self.context, 'service_composition', None)
            if (composition is not None and isinstance(request, dict)
                    and request.get('kind', 'fetch') == 'fetch'):
                if set(request) - {'cid', 'kind'} or not ids.is_cid(request.get('cid')):
                    raise DynError(S.RECORD_REJECTED)
                if composition.is_corpus_tile(request['cid']):
                    # Auth/version/package/run checks above are unchanged.
                    # Only the verified RpcAuth identity authorizes the live
                    # G range; never accept a participant id from the body.
                    # The NAS fetch and its closing grant check are one leg
                    # of Get. Leave time to verify the tile and deliver its
                    # frame or classified refusal on the original stream.
                    now = time.monotonic()
                    if now >= deadline:
                        raise DynError(S.REFUSED_DEADLINE)
                    source_end = now + .8 * (deadline-now)
                    raw = composition.read_corpus_tile(request['cid'],
                        participant_id=verified_body['participant_id'], incarnation=verified_body['incarnation'],
                        deadline=source_end, cancel=cancel)
                    if time.monotonic() >= source_end or (cancel is not None and cancel.is_set()):
                        raise DynError(S.REFUSED_DEADLINE)
                    if type(raw) is not bytes or len(raw) > 1048576 or ids.cid(raw) != request['cid']:
                        raise DynError(S.REFUSED_DIGEST)
                    return HandlerResult(S.OK, frames=(backbone_pb2.Frame(payload=raw),))
            runtime = getattr(self.context, 'relay_runtime', None)
            if (runtime is not None and isinstance(request, dict)
                    and request.get('kind', 'fetch') == 'fetch'):
                # Publication's disk may contain pre-commit Put bytes. R0's
                # accepted head, not disk existence, authorizes a closure fetch.
                if set(request) - {'cid', 'kind'} or 'cid' not in request:
                    raise DynError(S.RECORD_REJECTED)
                raw = runtime.committed_blob(request['cid'], deadline=deadline, cancel=cancel)
                # Return the authorized bytes. A second disk read after this
                # check could race replacement/corruption or expose staged data.
                return HandlerResult(S.OK, frames=(backbone_pb2.Frame(payload=raw),))
        ctx = HandlerContext(verified, binding, deadline, self.context, cancel)
        trace = getattr(runtime, 'trace', None)
        with (trace.stage('handler', service=service, method=method, sequence=ctx.sequence)
              if trace is not None else nullcontext()):
            return registration.handler(ctx, body)

    def _issue_retry_hint(self, service, method, result, detail=''):
        """Under a sealed relay tier policy a DynGrant.Issue refused because this relay is catching
        up with a newer head or is not the shard leader tells the learner when to ask again
        (mesh.control.services.grant_retry_hint). Otherwise ``result`` is returned as it is."""
        if (service, method) != ('DynGrant', 'Issue'):
            return result
        ro = self._run_object if isinstance(self._run_object, dict) else getattr(
            getattr(self.context, 'relay_runtime', None), 'ro', None)
        if not isinstance(ro, dict) or not isinstance(ro.get('relay_tier_policy'), dict):
            return result
        from mesh.control.services import grant_retry_hint as _GH
        hint = _GH.issue_hint_ms(ro, parse_status(result.status), detail, result.retry_after_ms)
        if hint == result.retry_after_ms:
            return result
        return HandlerResult(result.status, result.body, hint, result.frames, result.refusal_reason)

    def _session_refusal_site_due(self, method, exc, *, every_s=30.0):
        ro = getattr(getattr(self.context, 'relay_runtime', None), 'ro', None)
        if not isinstance(ro, dict) or not isinstance(ro.get('relay_tier_policy'), dict):
            return False
        import traceback
        tb = traceback.extract_tb(exc.__traceback__)
        key = (method, exc.status, tb[-1].name if tb else '', tb[-1].lineno if tb else 0)
        seen = self.__dict__.setdefault('_session_refusal_sites', {})
        now = time.monotonic()
        if now - seen.get(key, float('-inf')) < every_s:
            return False
        if len(seen) > 256:
            seen.clear()
        seen[key] = now
        return True

    @_said_hooks.says_dyn_refusals
    def _safe_evaluate(self, *args):
        try:
            result = self._evaluate(*args)
            self._reply(result)  # validate status and protobuf reply fields
            if time.monotonic() >= args[3]:
                if args[:2]==('DynGrant','Issue'):
                    log.warning('DynGrant.Issue evaluation expired original_status=%s',S(result.status).name)
                _said_hooks.dyn_expired(self, args, result)
                return HandlerResult(S.RETRY_UNAVAILABLE)
            return self._issue_retry_hint(args[0], args[1], result)
        except DynError as exc:
            if args[0] in ('DynRead','DynBlob','DynGrant','DynFAA','DynPublication'):
                import traceback
                log.warning('%s.%s refused %s at %s',args[0],args[1],exc.status.name,
                    [(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)])
            elif args[0] == 'DynSession' and self._session_refusal_site_due(args[1], exc):
                # Sealed relay_tier_policy only: WHERE a session call (a learner's heartbeat) is refused, one
                # line per method, status and place every 30 s. A relay that refused every heartbeat of a
                # learner after a control store stall said only "status=89" (an internal work item, run a2).
                import traceback
                log.warning('%s.%s refused %s %s at %s',args[0],args[1],exc.status.name,str(exc)[:200],
                    [(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-6:])
            reply = getattr(exc, 'reply', b'')
            reason = getattr(exc, 'refusal_reason', RefusalReason.UNSPECIFIED)
            return self._issue_retry_hint(args[0], args[1], HandlerResult(
                exc.status,
                reply if exc.status == S.IDEMPOTENT_REPLAY and type(reply) is bytes else b'',
                refusal_reason=reason,
            ), str(exc))
        except Exception as exc:
            if self._store_unavailable_is_a_refusal(exc):
                # Sealed relay_tier_policy.request_line only: the control store client gave the request up
                # (its deadline passed before it was sent, or the store did not answer). The caller gets
                # the same RETRY_UNAVAILABLE as before; it is a refusal under load, logged as one line, not
                # as a failure of the handler with its traceback.
                log.warning('%s.%s refused RETRY_UNAVAILABLE: control store request not served: %s',
                            args[0], args[1], str(exc)[:160])
                return HandlerResult(S.RETRY_UNAVAILABLE)
            log.exception('dyn handler/wrapper failed: %s.%s', args[0], args[1])
            return HandlerResult(S.RETRY_UNAVAILABLE)

    def _store_unavailable_is_a_refusal(self, exc) -> bool:
        from mesh.control.client import StoreUnavailable
        if type(exc) is not StoreUnavailable:
            return False
        ro = self._run_object if isinstance(self._run_object, dict) else getattr(
            getattr(self.context, 'relay_runtime', None), 'ro', None)
        from mesh.control import request_line as _request_line
        try:
            if _request_line.settings(ro) is None:
                return False
        except Exception:
            return False
        # a run of such failures that lasts over 10 s with no answer of the store in between is an outage:
        # the error with its traceback again (request_line.StoreTrouble)
        trouble = getattr(self, '_store_trouble', None)
        if trouble is None:
            trouble = self._store_trouble = _request_line.StoreTrouble()
        # (the control store client is context.control_store; context.store is the relay's own record store)
        return not trouble.sustained(getattr(getattr(self, 'context', None), 'control_store', None))

    @staticmethod
    def _release_once(release_permit):
        # Capture the acquired semaphore, never another RPC's or a replacement.
        lock = threading.Lock()
        released = False
        def release():
            nonlocal released
            with lock:
                if not released:
                    released = True
                    release_permit()
        return release

    @staticmethod
    def _watch_cancel(grpc_context, abandoned, release):
        def cancel():
            abandoned.set()
            release()
        callback = getattr(grpc_context, 'add_callback', None)
        if callback is not None and callback(cancel) is False:
            cancel()  # RPC already terminated before callback registration.

    @staticmethod
    def _receive(output, deadline, abandoned):
        # Bound cancellation wake-up latency even when no result is queued.
        while not abandoned.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                return output.get(timeout=min(.05, remaining))
            except queue.Empty:
                pass
        raise queue.Empty

    def _acquire_slot(self, service: str, method: str, raw, grpc_context, deadline: float):
        if self._admission is not None:
            return self._admission.acquire(
                service, method, raw, grpc_context, deadline, authenticator=self.context.authenticator
            )
        if not self._slots.acquire(blocking=False):
            return False, None, self.retry_after_ms, None
        return True, self._slots.release, 0, None

    def dispatch(self, service: str, method: str, raw: bytes, grpc_context=None):
        from .admission_control import classify_rpc
        service = service.removeprefix('mesh.dyn.v1.')
        unavailable = self._availability(service, method)
        if unavailable is not None:
            return self._reply(HandlerResult(unavailable))
        traffic_class = classify_rpc(service, method) if self._classed_enabled else None
        deadline = self._deadline(grpc_context, traffic_class=traffic_class)
        admitted, permit_release, busy_retry_ms, admitted_class = self._acquire_slot(
            service, method, raw, grpc_context, deadline
        )
        if not admitted:
            return self._reply(HandlerResult(S.RELAY_BUSY, retry_after_ms=busy_retry_ms))
        release = self._release_once(permit_release)
        abandoned = RequestCancellation(self.context.control_store)
        try:
            output = queue.Queue(maxsize=1)
            self._watch_cancel(grpc_context, abandoned, release)
            if abandoned.is_set():
                return self._reply(HandlerResult(S.RETRY_UNAVAILABLE))
            source_ip = None
            if (service, method) in self._pre_auth:
                try:
                    source_ip = self._source_ip(grpc_context)
                except DynError as exc:
                    return self._reply(HandlerResult(exc.status))
            def work():
                try:
                    output.put_nowait(self._safe_evaluate(service, method, raw, deadline, source_ip, abandoned))
                finally:
                    release()
            failure = self._launch(work, 'dyn-rpc', release, abandoned, traffic_class=admitted_class)
            if failure is not None:
                return self._reply(HandlerResult(failure, retry_after_ms=self.retry_after_ms
                                                if failure == S.RELAY_BUSY else 0))
            try:
                result = self._receive(output, deadline, abandoned)
                if abandoned.is_set():
                    result = HandlerResult(S.RETRY_UNAVAILABLE)
                return self._reply(result)
            except queue.Empty:
                return self._reply(HandlerResult(S.RETRY_UNAVAILABLE))
        finally:
            abandoned.set()
            release()

    def close_store_when_idle(self, store):
        """Retire this mount. Abandoned handlers can outlive their RPC replies."""
        with self._execution_lock:
            if self._retiring_store is not None:
                return
            self._retiring_store = store
            if self._active_executions:
                return
        store.close()

    def _finish_execution(self, traffic_class: str | None = None):
        with self._execution_lock:
            self._active_executions -= 1
            if traffic_class is not None and traffic_class in self._class_active_executions:
                self._class_active_executions[traffic_class] = max(
                    0, self._class_active_executions[traffic_class] - 1
                )
            store = self._retiring_store if self._active_executions == 0 else None
        if store is not None:
            store.close()

    def _launch(self, work, name, release, cancel=None, *, traffic_class: str | None = None):
        # [DECISION] No pending execution queue inside the worker pool. In classed mode,
        # each class has an isolated pool of 2 * class_slots threads so abandoned bulk/trunk
        # handlers can NEVER exhaust control workers. In legacy mode, cap at 2 * max_concurrency.
        with self._execution_lock:
            if self._retiring_store is not None:
                release()
                return S.RETRY_UNAVAILABLE
            if self._admission is not None and traffic_class is not None:
                cls_cap = 2 * self._admission.slots_for(traffic_class)
                if self._class_active_executions.get(traffic_class, 0) >= cls_cap:
                    release()
                    return S.RELAY_BUSY
                self._active_executions += 1
                self._class_active_executions[traffic_class] = (
                    self._class_active_executions.get(traffic_class, 0) + 1
                )
                pool = self._class_exec_pools.get(traffic_class)
                if pool is None:
                    from concurrent.futures import ThreadPoolExecutor
                    pool = self._class_exec_pools[traffic_class] = ThreadPoolExecutor(
                        max_workers=cls_cap,
                        thread_name_prefix=f'dyn-{traffic_class}',
                    )
            else:
                if self._active_executions >= 2 * self.max_concurrency:
                    release()
                    return S.RELAY_BUSY
                self._active_executions += 1
                pool = getattr(self, '_exec_pool', None)
                if pool is None:
                    from concurrent.futures import ThreadPoolExecutor
                    pool = self._exec_pool = ThreadPoolExecutor(
                        max_workers=2 * self.max_concurrency,
                        thread_name_prefix='dyn-exec',
                    )
        finish = self._release_once(lambda tc=traffic_class: self._finish_execution(tc))
        def execute():
            try:
                with cancel.scope() if cancel is not None else nullcontext():
                    work()
            finally:
                finish()
        try:
            pool.submit(execute)
            return None
        except BaseException as exc:
            finish()
            release()
            log.exception('dyn worker startup failed')
            # Preserve caller interrupts while still cleaning up both permits.
            if not isinstance(exc, Exception):
                raise
            return S.RETRY_UNAVAILABLE

    def _availability(self, service, method):
        if not self._running or self.context.authenticator is None or self.context.policy_view is None:
            return S.RETRY_UNAVAILABLE
        if (service, method) not in self._handlers:
            return S.UNSUPPORTED_VERSION
        return None

    def stream_get(self, raw, grpc_context):
        """[DECISION] Get has no StatusReply in dyn.proto: dyn-status trailing metadata.

        Early non-success emits zero Frames; failures after output abort the RPC.
        A bounded queue keeps slow consumers from growing the relay's memory.
        """
        traffic_class = 'blob' if self._classed_enabled else None
        deadline = self._deadline(grpc_context, traffic_class=traffic_class)
        output = queue.Queue(maxsize=1)
        unavailable = self._availability('DynBlob', 'Get')
        if unavailable is not None:
            grpc_context.set_trailing_metadata((('dyn-status', str(int(unavailable))),))
            if unavailable == S.RETRY_UNAVAILABLE:
                grpc_context.abort(grpc.StatusCode.UNAVAILABLE, 'dyn Get unavailable')
            return
        admitted, permit_release, busy_retry_ms, admitted_class = self._acquire_slot(
            'DynBlob', 'Get', raw, grpc_context, deadline
        )
        if not admitted:
            grpc_context.set_trailing_metadata((('dyn-status', str(int(S.RELAY_BUSY))),
                                               ('dyn-retry-after-ms', str(busy_retry_ms))))
            return
        release = self._release_once(permit_release)
        abandoned = RequestCancellation(self.context.control_store)
        try:
            self._watch_cancel(grpc_context, abandoned, release)
            def send(item):
                while not abandoned.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        output.put(item, timeout=min(.05, remaining))
                        return
                    except queue.Full:
                        pass
                raise queue.Full
            def work():
                frames = None
                try:
                    result = self._safe_evaluate('DynBlob', 'Get', raw, deadline, None, abandoned)
                    if parse_status(result.status) in SUCCESS:
                        frames = iter(result.frames)
                        while not abandoned.is_set():
                            try:
                                frame = next(frames)
                            except StopIteration:
                                break
                            if not isinstance(frame, backbone_pb2.Frame):
                                raise TypeError('Get handler must yield backbone Frames')
                            if len(frame.payload) > 1048576 or frame.ByteSize() > 1048576 + 4096:
                                raise DynError(S.RECORD_REJECTED)
                            send(frame)
                    send(self._reply(result))
                except queue.Full:
                    pass  # consumer has left or reached its deadline
                except Exception as exc:
                    log.exception('dyn Get stream failed')
                    try:
                        send(self._reply(HandlerResult(exc.status if isinstance(exc, DynError) else S.RETRY_UNAVAILABLE)))
                    except queue.Full:
                        pass
                finally:
                    try:
                        close = getattr(frames, 'close', None)
                        if close is not None:
                            close()
                    finally:
                        release()
            failure = None if abandoned.is_set() else self._launch(
                work, 'dyn-get', release, abandoned, traffic_class=admitted_class
            )
            if failure is not None:
                grpc_context.set_trailing_metadata((('dyn-status', str(int(failure))),
                                                   ('dyn-retry-after-ms', str(self.retry_after_ms
                                                    if failure == S.RELAY_BUSY else 0))))
                if failure == S.RETRY_UNAVAILABLE:
                    grpc_context.abort(grpc.StatusCode.UNAVAILABLE, 'dyn Get worker unavailable')
                return
            yielded = 0
            while True:
                try:
                    item = self._receive(output, deadline, abandoned)
                except queue.Empty:
                    item = self._reply(HandlerResult(S.RETRY_UNAVAILABLE))
                if abandoned.is_set():
                    item = self._reply(HandlerResult(S.RETRY_UNAVAILABLE))
                if isinstance(item, dyn_pb2.StatusReply):
                    grpc_context.set_trailing_metadata((('dyn-status', str(item.status)),
                                                       ('dyn-retry-after-ms', str(item.retry_after_ms))))
                    if time.monotonic() >= deadline:
                        grpc_context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, 'dyn Get deadline exceeded')
                    if item.status == S.RETRY_UNAVAILABLE:
                        grpc_context.abort(grpc.StatusCode.UNAVAILABLE, 'dyn Get unavailable')
                    if yielded and item.status not in SUCCESS:
                        grpc_context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED if item.status == S.RECORD_REJECTED
                                           else grpc.StatusCode.UNKNOWN, 'dyn Get failed after output')
                    return
                yielded += 1
                yield item
        finally:
            abandoned.set()
            release()


def mount_dyn_service(server, dispatcher: DynDispatcher):
    """Mount every declared method, retaining exact wire bytes (B6.5.1)."""
    for service in dyn_pb2.DESCRIPTOR.services_by_name.values():
        methods = {}
        for method in service.methods:
            def invoke(raw, context, s=service.name, m=method.name):
                return dispatcher.dispatch(s, m, raw, context)
            options = dict(request_deserializer=lambda raw: raw,
                           response_serializer=dyn_pb2.StatusReply.SerializeToString)
            if method.client_streaming:
                handler = grpc.stream_unary_rpc_method_handler(invoke, **options)
            elif method.server_streaming:
                handler = grpc.unary_stream_rpc_method_handler(
                    dispatcher.stream_get, request_deserializer=lambda raw: raw,
                    response_serializer=backbone_pb2.Frame.SerializeToString)
            else:
                handler = grpc.unary_unary_rpc_method_handler(invoke, **options)
            methods[method.name] = handler
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(service.full_name, methods),))


def configure_servicer(servicer, dispatcher=None, *, max_concurrency=16):
    """Discover/start dyn hooks, then size the not-yet-created gRPC executor.

    Admission defaults to 16. Runtime start hooks can call set_max_concurrency;
    config.workers is raised to the final admission bound if needed. Static-only
    relays do not invoke this hook and retain their existing worker configuration.
    """
    dispatcher = dispatcher or DynDispatcher(max_concurrency=max_concurrency)
    dispatcher.context.config = servicer.config
    dispatcher.context.servicer = servicer
    dispatcher.context.store = servicer.store
    dispatcher.discover()
    dispatcher.start()
    servicer.config.workers = max(servicer.config.workers, dispatcher.total_admission_slots)
    shutdown = servicer.shutdown
    def stop():
        try:
            dispatcher.stop()
        except Exception:
            log.exception('dyn dispatcher stop failed')
        finally:
            shutdown()
    servicer.shutdown = stop
    servicer.dyn_dispatcher = dispatcher
    return dispatcher


def mount_servicer(server, servicer):
    mount_dyn_service(server, servicer.dyn_dispatcher)
    from mesh.control import bootstrap_record as _boot_rec
    _boot_rec.mount_if_sealed(server, servicer)   # sealed relay_tier_policy.signed_bootstrap only
    def stopped():
        server.wait_for_termination()
        try:
            servicer.dyn_dispatcher.stop()
        except Exception:
            log.exception('dyn dispatcher termination cleanup failed')
    threading.Thread(target=stopped, name='dyn-lifetime', daemon=True).start()
