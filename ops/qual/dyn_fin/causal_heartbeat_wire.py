"""Passive IO capture inside the ORIGINAL heartbeat sink's process owner.

No serialized refusal status or originating deadline can create one of these
observations. The original pool still selects/retries endpoints under its
original budget; the exact original client performs each actual wire call.
The independent reader subsequently checks both original signed wrappers.
A completed refusal remains transport history, not proof of expired rank
progress, relay health, lease withdrawal, or a complete stopped control.
"""
from collections import deque
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
import time
from types import MappingProxyType

from mesh.control import members as M, schema as S
from mesh.identity.signing import _rpc_schema
from mesh.participant.rpc import DynRpcClient, RpcReply
from mesh.participant.session import DynHeartbeatSink
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle


@dataclass(frozen=True, init=False)
class CapturedHeartbeatWire:
    heartbeat: bytes
    rpc_auth: bytes
    endpoint: str
    status: D
    outcome_kind: str
    reply: object
    started_ns: int
    deadline_ns: int
    finished_ns: int
    started_unix_ms: int
    finished_unix_ms: int
    submission: object

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use the original bound heartbeat client')


@dataclass(frozen=True, init=False)
class AuthenticatedHeartbeatWire:
    wire: CapturedHeartbeatWire
    body: object
    auth: object
    run_env: bytes

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use HeartbeatWireObserver.verify')


@dataclass(frozen=True, init=False)
class ObservedLiveHeartbeatRefusal:
    attempt: AuthenticatedHeartbeatWire
    health: object
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use HeartbeatWireObserver.live_refusal')


def verify_heartbeat_bytes(run, subject, rpc_auth, heartbeat):
    pid = subject['participant_id']
    body = M.HEARTBEAT.decode(envelope.verify('heartbeat', heartbeat,
        subject['node_pubkey']).body_bytes)
    auth = envelope.verify('rpc-auth', rpc_auth, subject['node_pubkey']).body
    _rpc_schema(auth)
    require(S.binding_of(body) == S.binding_of(auth) == S.binding_of(run)
        and (body['participant_id'], body['incarnation']) == (pid, 1)
        and (auth['participant_id'], auth['incarnation'], auth['method'], auth['protocol_version']) ==
            (pid, 1, 'Heartbeat', 1)
        and auth['sequence'] == body['sequence'] and auth['payload_digest'] == ids.sha256(heartbeat)
        and auth['package_digest'] in [row['digest'] for row in run['packages']], D.REFUSED_BINDING)
    return body, auth


class HeartbeatWireObserver:
    def __init__(self, *, run_dir):
        self.run_dir = Path(run_dir)
        self.oracle = external_oracle(self.run_dir)
        run = self.oracle.run
        require(run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
            and run['rank_count'] == 1 and run.get('cpu_lifecycle', {}).get('v') == 2,
            D.REFUSED_POLICY)
        self.pid = run['cpu_ownership']['initial_holder']
        self.subject = next(row for row in run['cpu_execution']['subjects'] if row['participant_id'] == self.pid)
        self.owner_pid = os.getpid()
        self.sink = self.pool = self.wrapper = None
        self.closed = False
        self.expiry_delay = None
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._inflight = {}
        self._closing = False
        self._attempts, self.errors = deque(maxlen=64), deque(maxlen=64)

    @property
    def attempts(self):
        with self._lock: return tuple(self._attempts)

    def bind_sink(self, sink):
        run = self.oracle.run
        require(not self.closed and self.sink is None and os.getpid() == self.owner_pid
            and type(sink) is DynHeartbeatSink and S.binding_of(sink.binding) == S.binding_of(run)
            and (sink.participant_id, sink.incarnation, sink.rank_count) == (self.pid, 1, 1)
            and sink.budget_s == run['timing']['T_hb_max']/1000
            and sink.attempt_s == (run['timing']['T_hb']+run['timing']['max_skew'])/1000,
            D.REFUSED_AUTH)
        self.sink, self.pool = sink, sink.pool
        self.wrapper = _WirePool(self, self.pool)
        sink.pool = self.wrapper

    def _capture(self, client, auth, raw, *, submission, started_ns, deadline_ns, started_unix_ms, reply=None, error=None):
        try:
            require(os.getpid() == self.owner_pid and not self.closed
                and type(client) is DynRpcClient and type(auth) is type(raw) is bytes
                and 0 < len(auth) <= 4096 and 0 < len(raw) <= 64 << 10
                and ((type(reply) is RpcReply and type(reply.status) is D and error is None)
                    or (reply is None and isinstance(error, DynError))), D.REFUSED_AUTH)
            captured = object.__new__(CapturedHeartbeatWire)
            for key, value in dict(heartbeat=raw, rpc_auth=auth, endpoint=client.endpoint,
                    status=reply.status if error is None else error.status,
                    outcome_kind='reply' if error is None else 'transport-error', reply=reply,
                    started_ns=started_ns, deadline_ns=deadline_ns, started_unix_ms=started_unix_ms,
                    finished_ns=time.monotonic_ns(), finished_unix_ms=time.time_ns()//1_000_000,
                    submission=submission).items():
                object.__setattr__(captured, key, value)
            with self._lock: self._attempts.append(captured)
        except Exception as exc:
            # Passive capture cannot replace an original RPC result/error or
            # give a late/failed call another deadline. The control owner
            # later refuses incomplete capture instead of granting success.
            with self._lock: self.errors.append(exc)
            logging.getLogger(__name__).exception('original heartbeat wire capture failed')

    def verify(self, wire):
        require(os.getpid() == self.owner_pid and type(wire) is CapturedHeartbeatWire
            and any(row is wire for row in self.attempts), D.REFUSED_AUTH)
        require(wire.started_ns <= wire.finished_ns <= wire.deadline_ns, D.REFUSED_DEADLINE)
        if wire.reply is not None:
            require(wire.reply.discarded_body_size == 0, D.REFUSED_RECEIPT,
                'original heartbeat refusal carried a reply body')
        body, auth = self._verify_signed(wire.rpc_auth, wire.heartbeat)
        authenticated = object.__new__(AuthenticatedHeartbeatWire)
        # These are local projections only. Preserve the exact signed wire
        # bytes and prevent later callers changing an authenticated counter,
        # nested rank vector or request hash through the typed observation.
        frozen_body = MappingProxyType(dict(body, rank_progress=tuple(body['rank_progress'])))
        for key, value in dict(wire=wire, body=frozen_body, auth=MappingProxyType(dict(auth)),
                run_env=self.oracle.run_env).items():
            object.__setattr__(authenticated, key, value)
        return authenticated

    def _verify_signed(self, rpc_auth, heartbeat):
        return verify_heartbeat_bytes(self.oracle.run, self.subject, rpc_auth, heartbeat)

    def live_refusal(self, wire, source=None, *, journal=None, peer_id, observer_id, deadline=None,
            head_after_unix_ms=None):
        """Actual completed IO refusal, then fresh SAME-endpoint native health.

        No heartbeat is sent/retried here. The unsigned reply is only this
        process's observed transport result; the new native response requires
        every original current signature/source/lease/fence/floor validator.
        Numerical expiry and no-renewal remain independent control premises.
        An explicit live journal can supply NEW original native requests
        after a real head refusal, within this SAME original query budget.
        Fixed source bytes retain their original one-shot behavior.
        """
        from ops.qual.dyn_fin.causal_relay_health import RelayHealthProbe
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require((source is None) != (journal is None), D.RECORD_REJECTED)
        with cbor.decoding_scope():
            attempt = self.verify(wire)
            require(self.attempts[-1] is wire and wire.outcome_kind == 'reply'
                and wire.status in (D.REFUSED_AUTH, D.WRONG_INCARNATION, D.INCARNATION_STALE,
                    D.REFUSED_DEADLINE), D.REFUSED_STATE,
                'only a completed original refusal can supply this transport premise')
            timing = self.oracle.run['timing']
            require(-timing['max_skew'] <= wire.finished_unix_ms-attempt.body['time_unix_ms'] <=
                timing['T_hb_max']+timing['max_skew'], D.REFUSED_DEADLINE,
                'a stale original report cannot prove fresh renewal refusal')
            probe = RelayHealthProbe(run_dir=self.run_dir)
            require(probe.oracle.run_env == self.oracle.run_env
                and probe.oracle.anchors == self.oracle.anchors, D.WRONG_RUN)
            kwargs = dict(peer_id=peer_id, observer_id=observer_id, deadline=end,
                head_after_unix_ms=head_after_unix_ms)
            health = (probe.observe(source, **kwargs) if journal is None
                else probe.retained_current(journal, **kwargs))
            require(health.started_ns >= wire.finished_ns and health.endpoint == wire.endpoint,
                D.REFUSED_BINDING, 'refusal and new health must use the same certified endpoint')
            require(self.attempts[-1] is wire, D.REFUSED_PREDECESSOR,
                'original heartbeat IO changed during the health observation')
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            observed = object.__new__(ObservedLiveHeartbeatRefusal)
            for key, value in dict(attempt=attempt, health=health, observed_ns=time.monotonic_ns()).items():
                object.__setattr__(observed, key, value)
            return observed

    def live_submission_refusal(self, wire, source=None, *, journal=None, peer_id, observer_id, deadline=None,
            head_after_unix_ms=None):
        """Selected wire plus ALL refusals in its completed original pool call.

        RelayPool retries REFUSED_DEADLINE with the same signed request. The
        delayed wire can therefore precede the final wire in that ONE submit.
        Keep live_refusal's strict one-wire contract unchanged. This separate
        consumer requires closed capture, actual call identity, an unchanged
        complete suffix of identical refused requests, and NEW health after
        the final wire at the selected physical recipient. A later submit,
        even with identical bytes, is not part of this original observation.
        """
        from ops.qual.dyn_fin.causal_relay_health import RelayHealthProbe
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require(self.closed and not self.errors and not self._inflight, D.REFUSED_STATE,
            'the original submission capture is not complete')
        require((source is None) != (journal is None), D.RECORD_REJECTED)
        with cbor.decoding_scope():
            attempt = self.verify(wire)
            original = self.attempts
            require(original[-1].submission is wire.submission, D.REFUSED_PREDECESSOR,
                'a different original pool submission followed the selected wire')
            series = tuple(row for row in original if row.submission is wire.submission)
            require(series and original[-len(series):] == series, D.REFUSED_PREDECESSOR,
                'another original submission intervened')
            previous = None
            for row in series:
                authenticated = self.verify(row)
                require((row.rpc_auth, row.heartbeat) == (wire.rpc_auth, wire.heartbeat)
                    and row.outcome_kind == 'reply' and row.status in
                    (D.REFUSED_AUTH, D.WRONG_INCARNATION, D.INCARNATION_STALE, D.REFUSED_DEADLINE),
                    D.REFUSED_STATE, 'every original wire must have definitely refused the SAME request')
                timing = self.oracle.run['timing']
                require(-timing['max_skew'] <= row.finished_unix_ms-authenticated.body['time_unix_ms']
                    <= timing['T_hb_max']+timing['max_skew'], D.REFUSED_DEADLINE)
                if previous is not None:
                    require(previous.finished_ns <= row.started_ns, D.REFUSED_PREDECESSOR)
                previous = row
            probe = RelayHealthProbe(run_dir=self.run_dir)
            require(probe.oracle.run_env == self.oracle.run_env
                and probe.oracle.anchors == self.oracle.anchors, D.WRONG_RUN)
            kwargs = dict(peer_id=peer_id, observer_id=observer_id, deadline=end,
                head_after_unix_ms=head_after_unix_ms)
            health = (probe.observe(source, **kwargs) if journal is None
                else probe.retained_current(journal, **kwargs))
            require(health.started_ns >= series[-1].finished_ns and health.endpoint == wire.endpoint,
                D.REFUSED_BINDING, 'selected refusal and new health must use the SAME certified endpoint')
            require(self.closed and not self.errors and self.attempts == original,
                D.REFUSED_PREDECESSOR, 'original heartbeat IO changed during health observation')
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            observed = object.__new__(ObservedLiveHeartbeatRefusal)
            for key, value in dict(attempt=attempt, health=health,
                    observed_ns=time.monotonic_ns()).items():
                object.__setattr__(observed, key, value)
            return observed

    def close(self):
        with self._condition:
            if self.closed: return
            if self.sink is not None and not self._closing:
                require(self.sink.pool is self.wrapper, D.REFUSED_STATE)
                self.sink.pool = self.pool
            self._closing = True
            # The original supervisor can return while a delegated heartbeat
            # still owns its bounded pool call. Keep its passive receiver
            # alive through that SAME original budget, without retrying,
            # cancelling or changing the actual RPC outcome.
            end = max(self._inflight.values(), default=time.monotonic_ns())
            while self._inflight:
                remaining = (end-time.monotonic_ns())/1e9
                require(remaining > 0, D.REFUSED_STATE,
                    'original heartbeat IO did not finish within its delegated budget')
                self._condition.wait(remaining)
            self.closed = True


class _WirePool:
    def __init__(self, observer, original):
        self.observer, self.original = observer, original

    def call(self, invoke, **kwargs):
        owner, token = self.observer, object()
        with owner._condition:
            tracked = not owner._closing and not owner.closed
            if tracked:
                owner._inflight[token] = time.monotonic_ns()+owner.oracle.run['timing']['T_hb_max']*1_000_000
            else:
                # A previously captured pool method can race restoration.
                # Its real RPC still runs unchanged; missing observation is
                # explicit and cannot become complete control evidence.
                owner.errors.append(DynError(D.REFUSED_STATE, 'heartbeat started after observer teardown'))
        def observed(client, timeout, cancel):
            return invoke(_WireClient(self.observer, client, token), timeout, cancel)
        try:
            return self.original.call(observed if tracked else invoke, **kwargs)
        finally:
            if tracked:
                with owner._condition:
                    del owner._inflight[token]
                    owner._condition.notify_all()


class _WireClient:
    def __init__(self, observer, original, submission):
        self.observer, self.original, self.submission = observer, original, submission

    def heartbeat(self, auth, raw, *, timeout_s, cancel=None):
        start, unix = time.monotonic_ns(), time.time_ns()//1_000_000
        fields = dict(submission=self.submission, started_ns=start, started_unix_ms=unix,
            deadline_ns=start+int(timeout_s*1e9))
        try:
            if self.observer.expiry_delay is not None:
                from ops.qual.dyn_fin.control_heartbeat_delay import HeartbeatExpiryDelay
                require(type(self.observer.expiry_delay) is HeartbeatExpiryDelay, D.REFUSED_AUTH)
                timeout_s = self.observer.expiry_delay.before_wire(auth, raw,
                    deadline_ns=fields['deadline_ns'], cancel=cancel)
            reply = self.original.heartbeat(auth, raw, timeout_s=timeout_s, cancel=cancel)
        except DynError as exc:
            self.observer._capture(self.original, auth, raw, error=exc, **fields)
            raise
        self.observer._capture(self.original, auth, raw, reply=reply, **fields)
        return reply
