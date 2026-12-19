"""SS-10 bounded relay-local additive token buckets; no identity authority.

The existing dispatcher has no pre-auth hook. register exposes a callable on
an explicitly configured context; E0/R0 must mount it. No Join handler is stolen
or silently replaced, and no new wire service/status/AlarmRecord enum is added.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import ipaddress
import threading
from typing import Callable

from mesh.identity.admission_policy import AdmissionSettings
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass(frozen=True)
class RateLimitDecision:
    status: D
    retry_after_ms: int = 0
    limited_by: tuple[str, ...] = ()


@dataclass
class _Aggregate:
    window_ms: int
    first_ms: int
    last_ms: int
    details: dict
    count: int = 0
    saturated: bool = False
    frozen: tuple[dict, bytes] | None = None


class AlertEmitter:
    """Bounded breach counters; only an explicit worker flush calls the sink.

    [DECISION] Reserve one overflow counter within each dimension's sealed
    max_buckets. Delayed drains coalesce windows rather than grow a backlog.
    Fixed queue/budget/source dimensions each use one counter. Sink retries
    retain identical evidence while new attempts accumulate in the same slot.
    """
    def __init__(self, settings, sink, committed_head_digest):
        if not callable(sink) or type(committed_head_digest) is not bytes or len(committed_head_digest) != 32:
            raise DynError(D.REFUSED_POLICY, 'alert sink and bound head digest required')
        self.settings, self.sink, self.head = settings, sink, committed_head_digest
        self._bounds = {name: spec.max_buckets for name, spec in settings.buckets.items()}
        self._bounds.update(queue=1, budget=1, **{'asn-source': 1})
        self._tables = {name: {} for name in self._bounds}
        self._lock, self._flush_lock = threading.RLock(), threading.Lock()

    @property
    def pending_counts(self):
        with self._lock:
            return {name: len(table) for name, table in self._tables.items()}

    def record(self, classification, dimension, label, now_ms, details):
        """Count a refusal without encoding evidence or invoking durable I/O."""
        label_digest = ids.sha256(cbor.encode(label))
        with self._lock:
            table = self._tables[dimension]
            if (dimension in self.settings.buckets and label_digest not in table
                    and len(table) >= self._bounds[dimension]-1):
                # b'' cannot collide with a SHA-256 label. Never evict counts.
                label_digest = b''
            aggregate = table.get(label_digest)
            if aggregate is None:
                aggregate = table[label_digest] = _Aggregate(0, now_ms, now_ms, {})
            if aggregate.count == 0:
                aggregate.window_ms = now_ms - now_ms % self.settings.service_time_ms
                aggregate.first_ms = now_ms
                aggregate.details = dict(classification=classification,
                    first_refusal=dict(details) if label_digest else dict(coalesced=True))
            aggregate.last_ms = now_ms
            if aggregate.count < (1 << 64)-1:
                aggregate.count += 1
            else:
                aggregate.saturated = True

    def _freeze(self, dimension, label_digest, aggregate):
        key = dict(**self.settings.binding, policy_cid=self.settings.record_cid,
                   committed_head_digest=self.head, dimension=dimension,
                   label_digest=label_digest, window_start_ms=aggregate.window_ms)
        try:
            evidence = cbor.encode(dict(v=1, **self.settings.binding,
                policy_cid=self.settings.record_cid,
                classification=aggregate.details['classification'],
                dimension=dimension, label_digest=label_digest, overflow=not bool(label_digest),
                window_start_ms=aggregate.window_ms, window_duration_ms=self.settings.service_time_ms,
                first_refused_ms=aggregate.first_ms, last_refused_ms=aggregate.last_ms,
                refused_attempts=aggregate.count, counter_saturated=aggregate.saturated,
                details=aggregate.details['first_refusal']))
        except cbor.CanonicalError as exc:
            raise DynError(D[exc.status], 'invalid admission evidence') from exc
        if len(evidence) > self.settings.max_value_bytes:
            raise DynError(D.SIZE_LIMIT, 'admission evidence exceeds sealed value bound')
        incident = ids.sha256(cbor.encode(key)).hex()
        notification = dict(reason='degraded', incident_id=incident, first_evidence=ids.sha256(evidence),
            committed_head_digest=self.head,
            decision_binding=ids.sha256(cbor.encode(dict(incident_id=incident,
                reason='degraded', committed_head_digest=self.head))))
        aggregate.frozen = notification, evidence
        aggregate.count, aggregate.saturated = 0, False

    def flush(self, now_ms):
        """Worker-only: drain completed windows, with no ingress lock in I/O.

        Caller schedules at the sealed service_time_ms cadence. A slow worker
        retains bounded counters spanning windows; no per-attempt sink fallback.
        Failures propagate here and keep the immutable notification for retry.
        """
        emitted = 0
        with self._flush_lock:
            current_window = now_ms - now_ms % self.settings.service_time_ms
            for dimension, table in self._tables.items():
                with self._lock:
                    labels = tuple(table)
                for label in labels:
                    with self._lock:
                        aggregate = table[label]
                        if aggregate.frozen is None:
                            if aggregate.count == 0 or aggregate.window_ms >= current_window:
                                continue
                            self._freeze(dimension, label, aggregate)
                        notification, evidence = aggregate.frozen
                    try:
                        # The sink assigns AlarmRecord term/scope/state itself.
                        self.sink(dict(notification), evidence)
                    except DynError:
                        raise
                    except Exception:
                        raise DynError(D.RETRY_UNAVAILABLE, 'admission alarm persistence failed') from None
                    with self._lock:
                        aggregate.frozen = None
                        if aggregate.count == 0:
                            del table[label]
                    emitted += 1
        return emitted


@dataclass(frozen=True)
class _Bucket:
    tokens: Fraction
    updated_ms: int


class RateLimiter:
    def __init__(self, settings: AdmissionSettings, *, clock: Callable[[], int],
                 asn_lookup: Callable, alert: Callable, committed_head_digest: bytes):
        if not callable(clock) or not callable(asn_lookup):
            raise DynError(D.REFUSED_POLICY, 'clock and configured ASN source required')
        self.settings, self.clock, self.asn_lookup = settings, clock, asn_lookup
        self.alerts = AlertEmitter(settings, alert, committed_head_digest)
        self._tables = {name: {} for name in settings.buckets}
        self._last_ms = None
        self._budget_until_ms = 0
        self._alarm_failed = False
        self._lock = threading.RLock()

    @property
    def bucket_counts(self):
        with self._lock:
            return {name: len(table) for name, table in self._tables.items()}

    @staticmethod
    def _ceil(value):
        return -(-value.numerator // value.denominator)

    def _tokens(self, bucket, spec, now):
        return min(Fraction(spec.burst), bucket.tokens + Fraction((now-bucket.updated_ms)*spec.rate_per_s, 1000))

    def _retry(self, names, ms, details, *, now, labels):
        classification = 'admission-budget' if names == ('budget',) else 'admission-rate'
        for name in names:
            dimension = name.removesuffix('-table')
            self.alerts.record(classification, dimension, labels[dimension], now,
                               dict(details, limited_by=list(names), retry_after_ms=ms))
        return RateLimitDecision(D.RATE_LIMITED, ms, tuple(names))

    def flush_alerts(self):
        """R4-ALERT worker seam; never called by check or breach."""
        with self._lock:
            now = self._now()
        try:
            result = self.alerts.flush(now)
        except Exception:
            with self._lock:
                self._alarm_failed = True
            raise
        with self._lock:
            self._alarm_failed = False
        return result

    def _now(self):
        now = self.clock()
        if type(now) is not int or now < 0 or (self._last_ms is not None and now < self._last_ms):
            raise DynError(D.RETRY_UNAVAILABLE, 'rate limiter clock regressed')
        self._last_ms = now
        return now

    def check(self, node_pubkey: bytes, source_ip: str) -> RateLimitDecision:
        """Attempt one Join. Unverified key is an abuse label, never identity.

        Caller must use the transport peer address, never a forwarded claim.
        One mutex covers check/debit in all dimensions, including fresh keys.
        """
        valid_key = type(node_pubkey) is bytes and len(node_pubkey) == 32
        try:
            address = ipaddress.ip_address(source_ip)
        except (ValueError, TypeError):
            raise DynError(D.RECORD_REJECTED, 'transport source IP required') from None
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        bits = self.settings.ipv4_prefix if address.version == 4 else self.settings.ipv6_prefix
        prefix = str(ipaddress.ip_network((address, bits), strict=False))
        with self._lock:
            now = self._now()
            if self._alarm_failed:
                return self._retry(('budget',), self.settings.service_time_ms,
                    dict(alarm_persistence='unavailable'), now=now,
                    labels=dict(budget='capacity/grant-budget'))
            if now < self._budget_until_ms:
                return self._retry(('budget',), self._budget_until_ms-now, dict(time_ms=now),
                                   now=now, labels=dict(budget='capacity/grant-budget'))
            try:
                asn = self.asn_lookup(address)
            except DynError as exc:
                if exc.status not in {D.RETRY_UNAVAILABLE, D.HEAD_STALE, D.REFUSED_PREDECESSOR}:
                    raise
                return self._retry(('asn-source',), self.settings.service_time_ms,
                                   dict(source=self.settings.asn_source), now=now,
                                   labels={'asn-source': self.settings.asn_source})
            except Exception:
                # [DECISION] Source failure cannot bypass the ASN dimension.
                return self._retry(('asn-source',), self.settings.service_time_ms,
                                   dict(source=self.settings.asn_source), now=now,
                                   labels={'asn-source': self.settings.asn_source})
            if asn is None:
                asn = 'unknown'
            elif not (type(asn) is str and asn.isascii() and asn.isdecimal()
                      and len(asn) <= 10 and int(asn) < 1 << 32):
                return self._retry(('asn-source',), self.settings.service_time_ms,
                                   dict(source=self.settings.asn_source), now=now,
                                   labels={'asn-source': self.settings.asn_source})
            else:
                asn = str(int(asn))
            # Malformed identities still consume transport-prefix/ASN capacity,
            # without allocating a key bucket or invoking token/PoP logic.
            labels = dict(ip_prefix=prefix, asn=asn)
            if valid_key:
                labels = dict(key=node_pubkey, **labels)
            candidates, evict, limited, delay = {}, {}, [], 0
            for name, label in labels.items():
                spec, table = self.settings.buckets[name], self._tables[name]
                old = table.get(label)
                if old is None and len(table) >= spec.max_buckets:
                    # Never evict a depleted bucket: that would refill by key churn.
                    victim = next((k for k, v in table.items()
                                   if self._tokens(v, spec, now) == spec.burst), None)
                    if victim is None:
                        limited.append(name + '-table')
                        delay = max(delay, min(self._ceil(Fraction(spec.burst-self._tokens(v, spec, now))*1000/spec.rate_per_s)
                                               for v in table.values()))
                        continue
                    evict[name] = victim
                tokens = Fraction(spec.burst) if old is None else self._tokens(old, spec, now)
                candidates[name] = tokens
                if tokens < 1:
                    limited.append(name)
                    delay = max(delay, self._ceil((1-tokens)*1000/spec.rate_per_s))
            if limited:
                return self._retry(limited, max(1, delay), dict(time_ms=now,
                    key_digest=ids.sha256(cbor.encode(dict(kind='valid' if valid_key else 'malformed',
                        key=node_pubkey if type(node_pubkey) is bytes else type(node_pubkey).__name__))),
                    ip_prefix=prefix, asn=asn),
                    now=now, labels=labels)
            for name, tokens in candidates.items():
                if name in evict:
                    del self._tables[name][evict[name]]
                self._tables[name][labels[name]] = _Bucket(tokens-1, now)
            return RateLimitDecision(D.OK if valid_key else D.RECORD_REJECTED)

    def breach(self, classification: str, details: dict) -> RateLimitDecision:
        """Translate a verified capacity/grant-budget breach to retry + alert."""
        if classification != 'admission-budget':
            raise DynError(D.RECORD_REJECTED, 'unknown admission breach classification')
        with self._lock:
            now = self._now()
            self._budget_until_ms = max(self._budget_until_ms, now+self.settings.service_time_ms)
            self.alerts.record(classification, 'budget', 'capacity/grant-budget', now,
                               dict(details, time_ms=now, retry_after_ms=self._budget_until_ms-now))
            return RateLimitDecision(D.RATE_LIMITED, self._budget_until_ms-now, ('budget',))


def register(dispatcher, context):
    """E0 discovery pattern, exposing the explicit, currently unmounted hook.

    Proposed hook signature: context.admission_pre_auth(node_pubkey, source_ip)
    -> RateLimitDecision. E0 must call it before authenticating DynJoin.Join.
    """
    runtime = getattr(context, 'relay_runtime', None)
    limiter = getattr(context, 'admission_rate_limiter', None)
    if limiter is None:
        if runtime is not None and runtime.ro.get('v') != 2 and runtime.ro.get('admission_policy') in {'open-ish', 'vouch-only'}:
            raise DynError(D.REFUSED_POLICY, 'open admission requires a configured limiter')
        limiter = getattr(runtime, 'admission_rate_limiter', None)
    if limiter is None:
        if runtime is not None and (runtime.ro.get('v') == 2
                or runtime.ro.get('admission_policy') in {'open-ish', 'vouch-only'}):
            # Services may populate the inputs after registration while its
            # lifecycle starts. Missing/recovering inputs stay unavailable.
            def check(node_pubkey, source_ip):
                current = getattr(runtime, 'admission_rate_limiter', None)
                if not isinstance(current, RateLimiter):
                    raise DynError(D.RETRY_UNAVAILABLE, 'R4 limiter/source not mounted')
                return current.check(node_pubkey, source_ip)
            context.admission_pre_auth = check
            dispatcher.register_pre_auth('DynJoin', 'Join', check)
        return
    if not isinstance(limiter, RateLimiter):
        raise DynError(D.REFUSED_POLICY, 'invalid admission rate limiter')
    context.admission_pre_auth = limiter.check
    # Granted R4-E0-PREAUTH seam (C-RC2-41); E0 owns the dispatcher mount.
    install = getattr(dispatcher, 'register_pre_auth', None)
    if callable(install):
        install('DynJoin', 'Join', context.admission_pre_auth)


class AdmissionAlarmWorker:
    """Ticked by services under its existing election; never starts a thread.

    The sink still compares its election/head/policy and persists evidence and
    AlarmRecord atomically. A pre-read never replaces that transaction guard.
    """
    def __init__(self, store, partition, leader, flushers):
        from mesh.control import txn as T
        service = cbor.decode(leader.value)['service']
        if service not in {'planner', 'supervisor'}:
            raise DynError(D.REFUSED_POLICY, 'existing services/planner authority required')
        T.require_service(leader, partition, service)
        self.store, self.p, self.leader = store, partition, leader
        self.flushers = tuple(flushers)

    def tick(self):
        row, _ = self.store.get(self.p.key(self.leader.suffix))
        g = self.leader
        if row is None or (row.value, row.mod_revision, row.lease) != (g.value, g.leader_revision, g.lease_id):
            raise DynError(D.RETRY_NOT_LEADER, 'admission alarm authority lost')
        return sum(flusher.flush_alerts() for flusher in self.flushers)


def admission_alarm_record(notification, evidence, *, settings, head_cid, head_env, policy_copy, scope,
                           observed_unix_ms, source_generation, source_revision, dependencies):
    """Convert producer evidence to the ratified services-local alarm descriptor.

    Services supplies current accepted head/source floors and persists this
    together with exact evidence under its existing E/L/Q transaction. This
    pure conversion never grants alarm-writing authority from a pre-read.
    """
    from mesh.control import schema as S
    from mesh.wire import envelope
    if type(evidence) is not bytes or len(evidence) > settings.max_value_bytes:
        raise DynError(D.RECORD_REJECTED, 'bounded admission alarm evidence required')
    body = cbor.decode(evidence)
    if type(head_env) is not bytes or ids.cid(head_env) != head_cid:
        raise DynError(D.REFUSED_BINDING, 'admission alarm head bytes/CID differs')
    head_raw = envelope.open_envelope(head_env)['body']
    head = S.CONTROL_HEAD.decode(head_raw)
    S.POLICY_COPIES.validate(policy_copy)
    if (type(body) is not dict or not ids.is_cid(head_cid)
            or not ids.is_hex64(notification.get('incident_id'))
            or notification['first_evidence'] != ids.sha256(evidence)
            or notification['committed_head_digest'] != ids.sha256(head_raw)
            or notification['decision_binding'] != ids.sha256(cbor.encode(dict(
                incident_id=notification['incident_id'], reason=notification['reason'],
                committed_head_digest=notification['committed_head_digest'])))
            or body.get('policy_cid') != settings.record_cid
            or ids.cid(cbor.encode(policy_copy)) != head['policy_cid']
            or policy_copy['rate_limits'] != settings.record_cid
            or policy_copy['admission_policy'] != settings.policy_name
            or any(head.get(k) != v for k, v in settings.binding.items())
            or any(body.get(k) != v for k, v in settings.binding.items())):
        raise DynError(D.REFUSED_BINDING, 'admission alarm policy/head/evidence differs')
    return S.ADMISSION_ALARM.encode(dict(v=1, **settings.binding,
        # B3.10's ID is 128 bits. Hash the complete incident identity into that
        # namespace; do not alias arbitrary incidents sharing a text prefix.
        alarm_id=ids.sha256(cbor.encode(['admission-alarm', notification['incident_id']])).hex()[:32],
        policy_cid=settings.record_cid,
        head_cid=head_cid, evidence_cid=ids.cid(evidence), scope=scope,
        reason=notification['reason'], observed_unix_ms=observed_unix_ms,
        source_generation=source_generation, source_revision=source_revision, dependencies=dependencies))
