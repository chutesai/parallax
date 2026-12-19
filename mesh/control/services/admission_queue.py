"""R4 bounded admission FIFO and read-only probation/proven-record feeds.

No control-store writer lives here. T-01 and T-06.E retain their existing
election, policy, incarnation, session, fence, and operation compares.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import threading
import time
import math
from typing import Callable

from mesh.identity.admission_policy import AdmissionSettings
from mesh.identity.bootstrap_contributors import GenesisEvidence
from mesh.identity.join import JoinAdmission
from mesh.runtime.backbone.dyn_handlers.ratelimit import AlertEmitter
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass(frozen=True)
class QueueDecision:
    status: D
    ticket: bytes | None = None
    retry_after_ms: int = 0


@dataclass(frozen=True)
class QueueEntry:
    ticket: bytes
    admission: JoinAdmission
    enqueued_ms: int


def validate_admission(admission, settings):
    if not isinstance(admission, JoinAdmission):
        raise DynError(D.RECORD_REJECTED, 'verified JoinAdmission required')
    # B's verifier normally supplies these bounds. Defend the local API too.
    if not (ids.is_hex64(admission.participant_id)
            and type(admission.node_pubkey) is bytes and len(admission.node_pubkey) == 32
            and admission.participant_id == ids.participant_id(admission.node_pubkey)
            and ids.is_hex32(admission.token_id)
            and type(admission.launch_nonce_digest) is bytes and len(admission.launch_nonce_digest) == 32
            and type(admission.package_digest) is bytes and len(admission.package_digest) == 32
            and admission.capacity_class in settings.allowed_capacity_classes
            and type(admission.expected_participant_floor) is int
            and 0 <= admission.expected_participant_floor < 1 << 64
            and type(admission.protocol_version) is int and 0 < admission.protocol_version < 1 << 64
            and type(admission.launch_generation) is int and 0 < admission.launch_generation < 1 << 64):
        raise DynError(D.RECORD_REJECTED, 'invalid or unsealed JoinAdmission')


class AdmissionQueue:
    """Local simulator. Production uses DurableAdmissionQueue below."""
    def __init__(self, settings: AdmissionSettings, *, clock: Callable[[], int],
                 alert: Callable, committed_head_digest: bytes):
        self.settings, self.clock = settings, clock
        self.alerts = AlertEmitter(settings, alert, committed_head_digest)
        self._waiting = OrderedDict()
        self._active = {}
        self._admitted = {}
        self._launches = {}
        self._last_ms = None
        self._lock = threading.RLock()

    @property
    def queue_bound(self):
        return self.settings.queue_bound

    @property
    def waiting(self):
        with self._lock:
            return len(self._waiting)

    @property
    def in_service(self):
        with self._lock:
            return len(self._active)

    @property
    def admitted(self):
        with self._lock:
            return len(self._admitted)

    def _now(self):
        now = self.clock()
        if type(now) is not int or now < 0 or (self._last_ms is not None and now < self._last_ms):
            raise DynError(D.RETRY_UNAVAILABLE, 'queue clock regressed')
        self._last_ms = now
        return now

    def flush_alerts(self):
        """R4-ALERT worker seam; durable sink I/O never holds the queue lock."""
        with self._lock:
            now = self._now()
        return self.alerts.flush(now)

    def submit(self, admission: JoinAdmission) -> QueueDecision:
        """Call only after AdmissionPolicy.verify. No overflow payload retained."""
        validate_admission(admission, self.settings)
        raw = cbor.encode(asdict(admission))
        ticket = ids.sha256(raw)
        launch = (admission.participant_id, admission.launch_generation)
        with self._lock:
            now = self._now()
            retained = self._launches.get(launch)
            if retained is not None:
                if retained != ticket:
                    raise DynError(D.PAYLOAD_FORK, 'different admission for queued launch')
                return QueueDecision(D.PENDING, ticket)
            if len(self._waiting) >= self.settings.queue_bound:
                self.alerts.record('admission-queue', 'queue', 'capacity-queue', now,
                    dict(time_ms=now, queue_length=len(self._waiting),
                    queue_bound=self.settings.queue_bound, participant_id=admission.participant_id))
                return QueueDecision(D.RATE_LIMITED, retry_after_ms=self.settings.service_time_ms)
            self._waiting[ticket] = QueueEntry(ticket, admission, now)
            self._launches[launch] = ticket
            return QueueDecision(D.PENDING, ticket)

    def take(self) -> tuple[QueueEntry, ...]:
        """Reserve available service slots in FIFO order; caller completes them."""
        with self._lock:
            self._now()
            result = []
            while self._waiting and len(self._active)+len(self._admitted) < self.settings.capacity:
                ticket, entry = self._waiting.popitem(last=False)
                self._active[ticket] = entry
                result.append(entry)
            return tuple(result)

    def complete(self, ticket: bytes):
        """Mark admission committed; retain its capacity until verified departure."""
        with self._lock:
            if ticket not in self._active:
                raise DynError(D.REFUSED_STATE, 'admission is not in service')
            entry = self._active.pop(ticket)
            self._admitted[ticket] = entry

    def release(self, ticket: bytes, *, verify_departure: Callable[[JoinAdmission], bool]):
        """Release only after the caller verifies the admitted launch departed.

        [DECISION] Reservations include completed admissions, so finishing a
        Join RPC cannot create unbounded live members. A crashed service slot
        can also be released only by this authoritative reconciliation callback.
        No lease timeout or missing heartbeat alone releases capacity here.
        """
        with self._lock:
            entry = self._admitted.get(ticket) or self._active.get(ticket)
            if entry is None:
                raise DynError(D.REFUSED_STATE, 'no capacity reservation')
            if not verify_departure(entry.admission):
                raise DynError(D.REFUSED_RECEIPT, 'committed departure required')
            self._admitted.pop(ticket, None)
            self._active.pop(ticket, None)
            del self._launches[(entry.admission.participant_id, entry.admission.launch_generation)]


class DurableAdmissionQueue:
    """Bounded members/0 FIFO under the EXISTING members election.

    State is never lease-attached. Recovery fences the previous leader before
    reconciling reservations against committed membership. UNKNOWN_COMMIT keeps
    the same operation identity; it never releases a reservation.
    """
    state_key = 'admission-queue/state'
    terminal_refusals = frozenset({D.SUPERSEDED, D.REFUSED_PACKAGE, D.REFUSED_FLOOR,
        D.TOKEN_REJECTED, D.PAYLOAD_FORK, D.REFUSED_POLICY, D.REVOKED, D.REFUSED_DEADLINE})

    def __init__(self, members, settings, *, alerts=None):
        self.members, self.settings = members, settings
        self.store, self.p = members.store, members.p
        self._lock = threading.RLock()
        self._ready = False
        self._pending = OrderedDict()
        self.alerts = alerts

    @contextmanager
    def _locked(self, deadline=None):
        if deadline is not None:
            if type(deadline) not in (int, float) or not math.isfinite(deadline):
                raise DynError(D.RECORD_REJECTED, 'finite original RPC deadline required')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DynError(D.REFUSED_DEADLINE)
        else:
            remaining = -1
        acquired = self._lock.acquire(timeout=remaining)
        if not acquired:
            raise DynError(D.REFUSED_DEADLINE)
        try:
            if deadline is not None and time.monotonic() >= deadline:
                raise DynError(D.REFUSED_DEADLINE)
            yield
        finally:
            self._lock.release()

    def _read(self, extra=()):
        from mesh.control import txn as T
        r = T.read(self.store, self.p, ['policy', 'genesis', 'route', 'lineage', self.members.leader.suffix,
                                      self.state_key, *extra])
        lead = r.get(self.members.leader.suffix)
        g = self.members.leader
        if (lead is None or (lead.mod_revision, lead.value, lead.lease)
                != (g.leader_revision, g.value, g.lease_id)):
            self._ready = False
            raise DynError(D.RETRY_UNAVAILABLE, 'FIFO authority lost')
        tx, policy = self.members.base(r)
        if (policy['rate_limits'] != self.settings.record_cid
                or policy['admission_policy'] != self.settings.policy_name):
            raise DynError(D.REFUSED_POLICY, 'FIFO policy changed')
        if self._pending:
            # One bounded receipt query per read; replay's early returns must
            # not strand confirmed operations in the local memory bound.
            q = next(iter(self._pending))
            payload, _, _ = self._pending[q]
            out = self._query(q, T.payload_hash(payload))
            if out.status != D.UNKNOWN_COMMIT:
                del self._pending[q]
            else:
                self._pending.move_to_end(q)
        return r

    def _query(self, q, phash):
        """One live/archive receipt lookup, with no pacing under the FIFO lock.

        Only a receipt is a definite outcome of an earlier uncertain operation.
        A subsequent builder/server refusal says nothing about that operation.
        """
        from mesh.control import txn as T
        from mesh.control.client import StoreUnavailable, StoreError
        try:
            row, revision = T.get_receipt(self.store, self.p, q, attempts=1)
            if row is not None:
                return T._receipt_outcome(row, phash, revision)
        except (StoreUnavailable, StoreError, DynError):
            pass
        return T.Outcome(D.UNKNOWN_COMMIT)

    def _commit_once(self, *, q, phash, read_suffixes, build):
        """Original A0 receipt/CAS protocol, one attempt and no locked sleeps.

        The next RPC/tick retries the identical q. Failed comparisons cannot
        classify an earlier in-flight submission, even after its deadline.
        """
        from mesh.control import schema as S, txn as T
        from mesh.control.client import AmbiguousCommit, StoreUnavailable, StoreError, Compacted
        op = S.rest('op', q)
        try:
            reads = T.read(self.store, self.p, [op, 'route', *read_suffixes])
            receipt = reads.get(op) or T.archived_receipt(self.store, self.p, q, reads.revision)
            if receipt is not None:
                return T._receipt_outcome(receipt, phash, reads.revision)
            tx = T.apply_enablement(build(reads), reads)
            if not any(c.key == self.p.key(op) for c in tx.compares):
                raise ValueError('FIFO transaction requires the original operation receipt')
            tx.check_budget()
            result = self.store.txn(tx.compares, tx.success)
            if result.succeeded:
                return T.Outcome(D.OK, result.revision)
            resolved = self._query(q, phash)
            return (resolved if resolved.status != D.UNKNOWN_COMMIT else
                    T.Outcome(D.RETRY_UNAVAILABLE, result.revision, detail='FIFO compare changed'))
        except AmbiguousCommit:
            return self._query(q, phash)
        except (StoreUnavailable, Compacted) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        except StoreError as exc:
            return T.Outcome({3: D.REFUSED_LIMIT, 5: D.REFUSED_STATE}.get(exc.code, D.RETRY_UNAVAILABLE),
                             detail=str(exc))

    def _state(self, r):
        row = r.get(self.state_key)
        if row is None:
            return dict(v=2 if self.settings.proven_required else 1, **self.settings.binding, policy_cid=self.settings.record_cid,
                        term=0, entries=[])
        state = cbor.decode(row.value)
        if (type(state) is not dict or state.keys() != {'v', *self.settings.binding, 'policy_cid', 'term', 'entries'}
                or type(state['v']) is not int or state['v'] != (2 if self.settings.proven_required else 1)
                or any(state[k] != v for k, v in self.settings.binding.items())
                or state['policy_cid'] != self.settings.record_cid
                or type(state['term']) is not int or not 0 < state['term'] < 1 << 64
                or type(state['entries']) is not list):
            raise DynError(D.REFUSED_STATE, 'invalid durable FIFO')
        if self.settings.proven_required:
            from mesh.control import schema as S
            S.ADMISSION_QUEUE_STATE.validate(state)
        entries = state['entries']
        if (len(entries) > self.settings.queue_bound + self.settings.capacity
                or sum(e.get('state') == 'waiting' for e in entries) > self.settings.queue_bound
                or sum(e.get('state') in {'active', 'admitted'} for e in entries) > self.settings.capacity):
            raise DynError(D.REFUSED_LIMIT, 'FIFO bounds')
        tickets, launches = set(), set()
        for e in entries:
            if (type(e) is not dict or not {'ticket', 'admission', 'enqueued_ms', 'state'} <= e.keys()
                    or e.keys() - {'ticket', 'admission', 'enqueued_ms', 'state', 'expires_unix_ms', 'deadline_unix_ms', 'original_deadline_unix_ms', 'previous'}
                    or e['state'] not in {'waiting', 'active', 'admitted'}
                    or type(e['enqueued_ms']) is not int or e['enqueued_ms'] < 0):
                raise DynError(D.RECORD_REJECTED, 'FIFO entry')
            if 'expires_unix_ms' in e and (type(e['expires_unix_ms']) is not int or not 0 < e['expires_unix_ms'] < 1 << 64):
                raise DynError(D.RECORD_REJECTED, 'FIFO credential expiry')
            if 'deadline_unix_ms' in e and (type(e['deadline_unix_ms']) is not int or not 0 <= e['deadline_unix_ms'] < 1 << 64):
                raise DynError(D.RECORD_REJECTED, 'FIFO original deadline')
            a = JoinAdmission(**e['admission'])
            validate_admission(a, self.settings)
            previous = e.get('previous')
            if previous is not None:
                if (type(previous) is not dict or previous.get('state') != 'admitted'
                        or not {'ticket', 'admission', 'enqueued_ms', 'state'} <= previous.keys()
                        or previous.keys() - {'ticket', 'admission', 'enqueued_ms', 'state', 'expires_unix_ms', 'deadline_unix_ms', 'original_deadline_unix_ms'}):
                    raise DynError(D.RECORD_REJECTED, 'invalid previous reservation')
                old = JoinAdmission(**previous['admission'])
                validate_admission(old, self.settings)
                if (old.participant_id != a.participant_id or old.launch_generation >= a.launch_generation
                        or previous['ticket'] != ids.sha256(cbor.encode(asdict(old)))):
                    raise DynError(D.REFUSED_BINDING, 'previous reservation identity')
            ticket = ids.sha256(cbor.encode(asdict(a)))
            launch = a.participant_id, a.launch_generation
            if ticket != e['ticket'] or ticket in tickets or launch in launches:
                raise DynError(D.PAYLOAD_FORK, 'FIFO identity')
            tickets.add(ticket)
            launches.add(launch)
        return state

    def _change(self, q, payload, extras, change, *, deadline=None):
        from mesh.control import schema as S, txn as T
        pending = self._pending.get(q)
        uncertain = pending is not None
        if pending is not None:
            original, original_deadline, original_change = pending
            if original != payload:
                raise DynError(D.PAYLOAD_FORK, 'different pending FIFO payload')
            deadline = original_deadline if deadline is None else (
                deadline if original_deadline is None else min(deadline, original_deadline))
            change = original_change
            resolved = self._query(q, T.payload_hash(payload))
            if resolved.status != D.UNKNOWN_COMMIT:
                del self._pending[q]
                if resolved.ok:
                    return resolved
                raise DynError(resolved.status, resolved.detail)
            if deadline is not None and time.monotonic() >= deadline:
                # A missing receipt after expiry cannot reject the original
                # in-flight submission. Never extend its original deadline.
                raise DynError(D.UNKNOWN_COMMIT, 'original FIFO operation remains unresolved')
        elif len(self._pending) >= self.settings.queue_bound + self.settings.capacity:
            # Local memory is bounded. Ambiguity is never converted to refusal;
            # independent operations may progress through the ordinary FIFO CAS.
            raise DynError(D.RETRY_UNAVAILABLE, 'pending FIFO operation bound')
        self._pending[q] = payload, deadline, change
        index = S.rest('replay', 'index', 'admission-queue')
        def build(r):
            if deadline is not None and time.monotonic() >= deadline:
                raise DynError(D.REFUSED_DEADLINE)
            tx, policy = self.members.base(r)
            if (policy['rate_limits'] != self.settings.record_cid
                    or policy['admission_policy'] != self.settings.policy_name):
                raise DynError(D.REFUSED_POLICY, 'FIFO policy changed')
            state = self._state(r)
            previous = cbor.decode(cbor.encode(state))
            change(state, tx, r)
            state['term'] += 1
            if self.settings.proven_required:
                S.ADMISSION_QUEUE_STATE.validate(state)
                if r.get(self.state_key) is not None:
                    S.validate_admission_queue_successor(previous, state)
            raw = cbor.encode(state)
            if len(raw) > min(self.settings.max_value_bytes, T.value_cap(self.p.run_id)):
                raise DynError(D.REFUSED_LIMIT, 'FIFO value bound')
            tx.row(self.state_key, r.get(self.state_key)).put(self.state_key, raw)
            slots = 1 + sum(k.startswith(('admission-queue/launch/', 'admission-queue/terminal/')) for k in tx.written)
            tx.charge_replay('admission-queue', r.get(index), slots=slots, live_window=self.members.replay_window,
                            source_lineage=self.members.binding['lineage_id'])
            tx.receipt(q, T.payload_hash(payload), 'OK', self.members.binding)
            return tx
        try:
            out = self._commit_once(q=q, phash=T.payload_hash(payload),
                           read_suffixes=['policy', 'genesis', self.state_key, index, *extras], build=build)
        except (DynError, T.Refuse) as exc:
            if uncertain:
                resolved = self._query(q, T.payload_hash(payload))
                if resolved.status != D.UNKNOWN_COMMIT:
                    self._pending.pop(q, None)
                    if resolved.ok:
                        return resolved
                    raise DynError(resolved.status, resolved.detail) from exc
                raise DynError(D.UNKNOWN_COMMIT, 'original FIFO operation remains unresolved') from exc
            if exc.status not in {D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE}:
                self._pending.pop(q, None)
            raise
        if uncertain and not out.ok and out.status != D.PAYLOAD_FORK:
            raise DynError(D.UNKNOWN_COMMIT, 'original FIFO operation remains unresolved')
        if out.status not in {D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE}:
            self._pending.pop(q, None)
        if not out.ok:
            raise DynError(out.status, out.detail)
        self._pending.pop(q, None)
        return out

    def recover(self):
        """Call before serving a new election; no guessed free capacity."""
        from mesh.control import members as M, open_admission as OA, schema as S, txn as T
        from mesh.control.client import prefix_end
        with self._lock:
            self._ready = False
            plan = getattr(self.members, 'plan', None) or getattr(self.members, 'admission_plan', None)
            ro = getattr(plan, 'run_object', None)
            if ro is None:
                ro = getattr(getattr(self.members, 'admission_selection', None), 'ro', None)
            if OA.direct_open_join_enabled(ro):
                # Open-admitted learners join directly without R4 FIFO queue reservations
                # (members.py:925, admission_queue.py:1040); skip R4 reservation reconciliation
                # so E(members) leader failover never wedges on live open-admitted learners.
                self._ready = True
                return
            self._prune_terminal()
            r = self._read()
            state = self._state(r)
            live = {}
            # Bounded pages, retaining at most capacity live rows. Retired
            # history is not copied into the queue or its reservation table.
            start = self.p.key('part/')
            end = prefix_end(start.encode())
            while True:
                rows, _, more, _ = self.store.range(start, end, revision=r.revision,
                    limit=max(1, self.settings.capacity))
                for row in rows:
                    part = M.PARTICIPANT_RECORD.decode(row.value)
                    if part['status'] == 'live':
                        live[part['participant_id']] = part
                        if len(live) > self.settings.capacity:
                            raise DynError(D.REFUSED_LIMIT, 'live fleet exceeds admission capacity')
                if not more:
                    break
                start = rows[-1].key + '\x00'
            reserved = {e['admission']['participant_id'] for e in state['entries']
                        if e['state'] in {'active', 'admitted'}}
            if live.keys() - reserved:
                raise DynError(D.RETRY_UNAVAILABLE, 'membership has unaccounted reservations')
            extras = [S.rest('part', pid) for pid in live]
            extras += [S.rest('part', e['admission']['participant_id']) for e in state['entries']]
            extras += [S.rest('admission-queue', 'terminal', e['previous']['ticket'].hex())
                       for e in state['entries'] if 'previous' in e]
            def reconcile(current, tx, reads):
                if current != state:
                    raise DynError(D.RETRY_UNAVAILABLE, 'FIFO moved during recovery')
                for pid, part in live.items():
                    key = S.rest('part', pid)
                    if reads.decoded(key, M.PARTICIPANT_RECORD) != part:
                        raise DynError(D.RETRY_UNAVAILABLE, 'membership moved during recovery')
                    tx.row(key, reads.get(key))
                for e in current['entries']:
                    a = e['admission']
                    pk = S.rest('part', a['participant_id'])
                    part = reads.decoded(pk, M.PARTICIPANT_RECORD)
                    tx.row(pk, reads.get(pk))
                    if part is not None and part['status'] == 'live':
                        if (part['launch_generation'], part['token_id'], part['launch_nonce_digest']) != (
                                a['launch_generation'], a['token_id'], a['launch_nonce_digest']):
                            if (e['state'] not in {'active', 'waiting'}
                                    or part['launch_generation'] >= a['launch_generation']
                                    or a['expected_participant_floor'] != part['launch_generation']):
                                raise DynError(D.REFUSED_BINDING, 'reservation differs from live launch')
                        else:
                            e['state'] = 'admitted'
                            previous = e.pop('previous', None)
                            if previous is not None:
                                self._retain_terminal(tx, reads, previous['ticket'], D.SUPERSEDED)
                    elif part is None and e['state'] == 'active':
                        # Prior E(members) is fenced. No old T-01 can now commit.
                        e['state'] = 'waiting'
                if sum(e['state'] == 'waiting' for e in current['entries']) > self.settings.queue_bound:
                    # Keep reservations if reinserting them would overflow.
                    for e in current['entries']:
                        old = next(x for x in state['entries'] if x['ticket'] == e['ticket'])
                        if old['state'] == 'active' and e['state'] == 'waiting':
                            e['state'] = 'active'
            self._change(T.q_key('r4-queue-recover', self.members.leader.leader_revision, state['term']),
                         dict(recover_term=state['term']), extras, reconcile)
            self._ready = True

    def reconcile(self, *, deadline=None):
        """Services tick: reclaim completed retirements and terminal nonmembers."""
        with self._locked(deadline):
            return self._prune_terminal(deadline=deadline)

    def _terminal_status(self, entry, reads):
        from mesh.control import members as M, schema as S, txn as T
        from mesh.identity.admission_policy import validate_revocation
        a = entry['admission']
        pk = S.rest('part', a['participant_id'])
        jk = S.rest('join', a['participant_id'], a['launch_generation'])
        part = reads.decoded(pk, M.PARTICIPANT_RECORD)
        # Completed departure releases even a historical successful Join.
        # A pending destination fence always retains capacity.
        departed = (part is not None and part['status'] == 'retired'
                    and not part.get('pending_revoke_id')
                    and part['launch_generation'] >= a['launch_generation'])
        if departed:
            ledger = reads.get(self.members.revocation_key(a['node_pubkey']))
            if ledger is not None:
                validate_revocation(ledger.value, self.settings, a['node_pubkey'])
                return D.REVOKED
            return D.SUPERSEDED if reads.get(jk) is not None else D.REFUSED_POLICY
        if part is not None and part['launch_generation'] > a['launch_generation']:
            return D.SUPERSEDED
        # A committed Join or this generation's pending fence owns the slot.
        if reads.get(jk) is not None or (part is not None
                and part['launch_generation'] == a['launch_generation']
                and (part['status'] == 'live' or part.get('pending_revoke_id'))):
            return None
        if ('deadline_unix_ms' in entry
                and self.members.clock() > entry['deadline_unix_ms'] + self.members.timing['max_skew']):
            # This is an explicit cancellation transaction, not an inference
            # from a missing receipt. Its queue CAS fences all old T-01/T-02
            # attempts, and part/Join compares prove no admitted launch is lost.
            return D.REFUSED_DEADLINE
        ledger = reads.get(self.members.revocation_key(a['node_pubkey']))
        if ledger is not None:
            validate_revocation(ledger.value, self.settings, a['node_pubkey'])
            return D.REVOKED
        try:
            tx, policy = self.members.base(reads)
            if policy['run_status'] in ('DRAINING', 'CLOSED'):
                return D.REFUSED_POLICY
            floor = 0 if part is None else part['launch_generation']
            if a['launch_generation'] <= floor or a['expected_participant_floor'] != floor:
                return D.SUPERSEDED
            if entry.get('expires_unix_ms', (1 << 64)-1) < self.members.clock():
                return D.TOKEN_REJECTED
            self.members._descriptor(tx, reads, a, policy)
        except (DynError, T.Refuse) as exc:
            if exc.status in self.terminal_refusals:
                return exc.status
            raise
        return None

    @staticmethod
    def _matches(part, admission):
        return (part is not None and part['participant_id'] == admission['participant_id']
            and (part['launch_generation'], part['token_id'], part['launch_nonce_digest']) ==
                (admission['launch_generation'], admission['token_id'], admission['launch_nonce_digest']))

    def _remove_terminal(self, state, ticket, part, *, tx, reads, status):
        entry = next(e for e in state['entries'] if e['ticket'] == ticket)
        previous = entry.get('previous')
        restore = (previous is not None and self._matches(part, previous['admission'])
                   and (part['status'] == 'live' or part.get('pending_revoke_id')))
        others = [e for e in state['entries'] if e['ticket'] != ticket]
        if (part is not None and (part['status'] == 'live' or part.get('pending_revoke_id'))
                and not restore and not any(self._matches(part, e['admission'])
                    and e['state'] in {'active', 'admitted'} for e in others)):
            raise DynError(D.REFUSED_RECEIPT, 'cannot lose the other generation capacity')
        if previous is not None and not restore:
            self._retain_terminal(tx, reads, previous['ticket'],
                D.REVOKED if status == D.REVOKED else D.SUPERSEDED)
        state['entries'] = others + ([previous] if restore else [])

    @staticmethod
    def _retain_terminal(tx, reads, ticket, status):
        from mesh.control import schema as S
        key = S.rest('admission-queue', 'terminal', ticket.hex())
        if reads.partition.key(key) not in reads.rows:
            raise DynError(D.RETRY_UNAVAILABLE, 'terminal row missing from cut')
        raw = S.ADMISSION_TERMINAL.encode(dict(v=1, ticket=ticket, status=int(status)))
        prior = reads.get(key)
        if prior is None:
            tx.absent(key).put(key, raw)
        elif prior.value != raw:
            raise DynError(D.PAYLOAD_FORK, 'immutable terminal outcome differs')
        else:
            tx.row(key, prior)

    def _prune_terminal(self, *, deadline=None):
        """Reconcile terminal nonmembers; compare proof and queue in one CAS.

        Current ledger/floor/package/policy and verified credential expiry can
        prove terminal refusal. Live/pending-fence members retain their slots.
        """
        from mesh.control import members as M, schema as S, txn as T
        state = self._state(self._read())
        keys = [k for e in state['entries'] for k in (
            self.members.revocation_key(e['admission']['node_pubkey']),
            S.rest('part', e['admission']['participant_id']),
            S.rest('join', e['admission']['participant_id'], e['admission']['launch_generation']),
            S.rest('admission-queue', 'terminal', e['ticket'].hex()))]
        keys += [S.rest('admission-queue', 'terminal', e['previous']['ticket'].hex())
                 for e in state['entries'] if 'previous' in e]
        if not keys:
            return False
        reads = self._read(['descriptor-floor', *keys])
        if self._state(reads) != state:
            raise DynError(D.RETRY_UNAVAILABLE, 'FIFO moved during reconciliation')
        dropped = {e['ticket']: self._terminal_status(e, reads) for e in state['entries']}
        dropped = {k: v for k, v in dropped.items() if v is not None}
        if not dropped:
            return False
        def prune(current, tx, cut):
            if current != state:
                raise DynError(D.RETRY_UNAVAILABLE, 'FIFO moved during reconciliation')
            tx.row('descriptor-floor', cut.get('descriptor-floor'))
            for entry in state['entries']:
                if entry['ticket'] not in dropped:
                    continue
                if self._terminal_status(entry, cut) != dropped[entry['ticket']]:
                    raise DynError(D.RETRY_UNAVAILABLE, 'terminal refusal changed')
                a = entry['admission']
                jk = S.rest('join', a['participant_id'], a['launch_generation'])
                terminal = S.rest('admission-queue', 'terminal', entry['ticket'].hex())
                if cut.get(terminal) is not None:
                    raise DynError(D.REFUSED_RECEIPT, 'retained terminal requires recovery')
                pk = S.rest('part', a['participant_id'])
                tx.row(pk, cut.get(pk)).row(jk, cut.get(jk)).absent(terminal)
                ledger = self.members.revocation_key(a['node_pubkey'])
                tx.row(ledger, cut.get(ledger))
                tx.put(terminal, cbor.encode(dict(v=1, ticket=entry['ticket'], status=int(dropped[entry['ticket']]))))
                self._remove_terminal(current, entry['ticket'], cut.decoded(pk, M.PARTICIPANT_RECORD),
                    tx=tx, reads=cut, status=dropped[entry['ticket']])
        self._change(T.q_key('r4-queue-prune', self.members.leader.leader_revision, state['term']),
            dict(refusals=[dict(ticket=k, status=int(v)) for k, v in dropped.items()]),
            ['descriptor-floor', *keys], prune, deadline=deadline)
        return True

    def submit(self, admission, *, deadline=None, expires_unix_ms=None):
        from mesh.control import schema as S, txn as T
        validate_admission(admission, self.settings)
        if expires_unix_ms is not None and (type(expires_unix_ms) is not int or not 0 < expires_unix_ms < 1 << 64):
            raise DynError(D.RECORD_REJECTED, 'verified credential expiry required')
        if self.settings.proven_required and expires_unix_ms is None:
            raise DynError(D.REFUSED_POLICY, 'production FIFO requires credential expiry')
        if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
            raise DynError(D.RECORD_REJECTED, 'finite original RPC deadline required')
        if self.settings.proven_required and deadline is None:
            raise DynError(D.REFUSED_POLICY, 'production FIFO requires original RPC deadline')
        ticket = ids.sha256(cbor.encode(asdict(admission)))
        launch_key = S.rest('admission-queue', 'launch', admission.participant_id, admission.launch_generation)
        terminal_key = S.rest('admission-queue', 'terminal', ticket.hex())
        enqueued_ms = self.members.clock()
        deadline_unix_ms = (None if deadline is None else enqueued_ms
            + max(0, math.ceil((deadline-time.monotonic())*1000)))
        with self._locked(deadline):
            r = self._read([launch_key, terminal_key])
            if not self._ready:
                raise DynError(D.RETRY_UNAVAILABLE, 'FIFO recovery required')
            if self._prune_terminal(deadline=deadline):
                r = self._read([launch_key, terminal_key])
            prior = r.get(launch_key)
            if prior is not None:
                # A v2 launch source is an immutable, single-entry initial
                # ADMISSION_QUEUE_STATE, using the already allocated schema.
                # v1 retains its historical raw ticket and strict state arm.
                if self.settings.proven_required:
                    launch = S.ADMISSION_QUEUE_STATE.decode(prior.value)
                    if (S.binding_of(launch) != self.settings.binding
                            or launch['policy_cid'] != self.settings.record_cid
                            or launch['term'] != 1 or len(launch['entries']) != 1
                            or launch['entries'][0]['state'] != 'waiting'
                            or 'previous' in launch['entries'][0]):
                        raise DynError(D.REFUSED_STATE, 'invalid immutable launch source')
                    retained_ticket = launch['entries'][0]['ticket']
                else:
                    retained_ticket = prior.value
                if retained_ticket != ticket:
                    raise DynError(D.PAYLOAD_FORK, 'different admission for retained launch')
                terminal = r.get(terminal_key)
                if terminal is not None:
                    value = S.ADMISSION_TERMINAL.decode(terminal.value)
                    if value.get('ticket') != ticket or value.get('status') not in self.terminal_refusals:
                        raise DynError(D.REFUSED_STATE, 'invalid retained FIFO refusal')
                    return QueueDecision(D(value['status']), ticket)
                if not any(e['ticket'] == ticket for e in self._state(r)['entries']):
                    raise DynError(D.RETRY_UNAVAILABLE, 'retained launch lacks queue/terminal row')
                return QueueDecision(D.PENDING, ticket)
            if sum(e['state'] == 'waiting' for e in self._state(r)['entries']) >= self.settings.queue_bound:
                self._overflow(admission)
                return QueueDecision(D.RATE_LIMITED, retry_after_ms=self.settings.service_time_ms)
            def enqueue(state, tx, reads):
                if sum(e['state'] == 'waiting' for e in state['entries']) >= self.settings.queue_bound:
                    self._overflow(admission)
                    raise DynError(D.RATE_LIMITED, 'FIFO full')
                entry = dict(ticket=ticket, admission=asdict(admission),
                    enqueued_ms=enqueued_ms, state='waiting',
                    **({} if deadline is None else dict(deadline_unix_ms=deadline_unix_ms,
                        **({} if not self.settings.proven_required else
                           dict(original_deadline_unix_ms=deadline_unix_ms)))),
                    **({} if expires_unix_ms is None else dict(expires_unix_ms=expires_unix_ms)))
                launch_raw = (S.ADMISSION_QUEUE_STATE.encode(dict(v=2, **self.settings.binding,
                    policy_cid=self.settings.record_cid, term=1, entries=[entry]))
                    if self.settings.proven_required else ticket)
                tx.absent(launch_key).put(launch_key, launch_raw)
                state['entries'].append(entry)
            try:
                self._change(T.q_key('r4-queue-submit', ticket), dict(ticket=ticket), [launch_key], enqueue, deadline=deadline)
            except DynError as exc:
                if exc.status != D.RATE_LIMITED:
                    raise
                return QueueDecision(D.RATE_LIMITED, retry_after_ms=self.settings.service_time_ms)
            return QueueDecision(D.PENDING, ticket)

    def _overflow(self, admission):
        if self.alerts is not None:
            self.alerts.record('admission-queue', 'queue', 'capacity-queue', self.members.clock(),
                dict(queue_bound=self.settings.queue_bound, participant_id=admission.participant_id))

    def take(self, *, deadline=None, ticket=None):
        from mesh.control import txn as T
        with self._locked(deadline):
            r = self._read()
            if not self._ready:
                raise DynError(D.RETRY_UNAVAILABLE, 'FIFO recovery required')
            if self._prune_terminal(deadline=deadline):
                r = self._read()
            state = self._state(r)
            if ticket is not None:
                active = [e for e in state['entries'] if e['ticket'] == ticket and e['state'] == 'active']
                if active:
                    return tuple(QueueEntry(e['ticket'], JoinAdmission(**e['admission']), e['enqueued_ms']) for e in active)
                first = next((e for e in state['entries'] if e['state'] == 'waiting'), None)
                if first is None or first['ticket'] != ticket:
                    return ()
            n = self.settings.capacity - sum(e['state'] != 'waiting' for e in state['entries'])
            holders = {e['admission']['participant_id']: e for e in state['entries'] if e['state'] == 'admitted'}
            selected = []
            replaced = []
            active_pids = {e['admission']['participant_id'] for e in state['entries'] if e['state'] == 'active'}
            for e in state['entries']:
                if e['state'] != 'waiting':
                    continue
                if ticket is not None and e['ticket'] != ticket:
                    continue
                if e['admission']['participant_id'] in active_pids:
                    continue
                holder = holders.get(e['admission']['participant_id'])
                if holder is not None and e['admission']['launch_generation'] > holder['admission']['launch_generation']:
                    selected.append(e)
                    replaced.append(holder['ticket'])
                    del holders[e['admission']['participant_id']]
                    active_pids.add(e['admission']['participant_id'])
                elif holder is None and n > 0:
                    selected.append(e)
                    n -= 1
                    active_pids.add(e['admission']['participant_id'])
            if not selected:
                # Recovered active reservations are also retryable work.
                selected = [e for e in state['entries'] if e['state'] == 'active']
                return tuple(QueueEntry(e['ticket'], JoinAdmission(**e['admission']), e['enqueued_ms']) for e in selected)
            tickets = [e['ticket'] for e in selected]
            def reserve(current, tx, reads):
                if current != state:
                    raise DynError(D.RETRY_UNAVAILABLE, 'FIFO changed; retry selection')
                for e in current['entries']:
                    if e['ticket'] in tickets:
                        e['state'] = 'active'
                        holder = next((old for old in state['entries'] if old['ticket'] in replaced
                            and old['admission']['participant_id'] == e['admission']['participant_id']), None)
                        if holder is not None:
                            e['previous'] = holder
                current['entries'] = [e for e in current['entries'] if e['ticket'] not in replaced]
            self._change(T.q_key('r4-queue-take', state['term']), dict(tickets=tickets), [], reserve, deadline=deadline)
            return tuple(QueueEntry(e['ticket'], JoinAdmission(**e['admission']), e['enqueued_ms']) for e in selected)

    def refuse(self, ticket, status, *, deadline=None):
        """Retain a terminal outcome and cancel ONLY a never-admitted launch.

        Absence of part/join plus the SAME queue CAS fences any in-flight T-01.
        Unknown/retryable outcomes never enter this path. Launch identity stays
        immutable, so a corrected payload cannot reuse an accepted queue ticket.
        """
        from mesh.control import members as M, schema as S, txn as T
        status = D(status)
        if status not in self.terminal_refusals:
            raise DynError(D.REFUSED_STATE, 'nonterminal admission outcome')
        with self._locked(deadline):
            state = self._state(self._read())
            entry = next((e for e in state['entries'] if e['ticket'] == ticket), None)
            if entry is None:
                return
            a = entry['admission']
            pk = S.rest('part', a['participant_id'])
            jk = S.rest('join', a['participant_id'], a['launch_generation'])
            terminal = S.rest('admission-queue', 'terminal', ticket.hex())
            previous_keys = ([] if 'previous' not in entry else
                [S.rest('admission-queue', 'terminal', entry['previous']['ticket'].hex())])
            def cancel(current, tx, reads):
                part = reads.decoded(pk, M.PARTICIPANT_RECORD)
                if reads.get(jk) is not None or (part is not None and part['launch_generation'] == a['launch_generation']
                        and (part['status'] == 'live' or part.get('pending_revoke_id'))):
                    raise DynError(D.REFUSED_RECEIPT, 'membership still owns this capacity')
                if not any(e['ticket'] == ticket for e in current['entries']):
                    raise DynError(D.REFUSED_STATE, 'reservation changed')
                tx.row(pk, reads.get(pk)).absent(jk).absent(terminal).put(terminal,
                    cbor.encode(dict(v=1, ticket=ticket, status=int(status))))
                self._remove_terminal(current, ticket, part, tx=tx, reads=reads, status=status)
            self._change(T.q_key('r4-queue-refuse', ticket), dict(ticket=ticket, status=int(status)),
                         [pk, jk, terminal, *previous_keys], cancel, deadline=deadline)

    def guard_join(self, tx, reads, admission):
        """Compared by T-01 itself; a preflight reservation is insufficient."""
        from mesh.control import members as M
        req = admission.request
        pid = ids.participant_id(req['node_pubkey'])
        expected = asdict(JoinAdmission(pid, req['node_pubkey'], admission.token_id, admission.capacity_class,
            req['launch_generation'], M.digest(req['launch_nonce']), req['expected_participant_floor'],
            req['protocol_version'], req['package_digest']))
        matching = [e for e in self._state(reads)['entries'] if e['state'] == 'active'
                    and e['admission'] == expected]
        if not matching:
            raise DynError(D.RETRY_UNAVAILABLE, 'T-01 has no FIFO reservation')
        entry = matching[0]
        if self.members.clock() > entry.get('deadline_unix_ms', (1 << 64)-1):
            raise DynError(D.REFUSED_DEADLINE, 'original FIFO deadline expired')
        if self.members.clock() > entry.get('expires_unix_ms', (1 << 64)-1):
            raise DynError(D.TOKEN_REJECTED, 'original FIFO credential expired')
        tx.row(self.state_key, reads.get(self.state_key))

    def complete(self, ticket, *, deadline=None):
        self._transition(ticket, release=False, deadline=deadline)

    def reserved(self, ticket, *, deadline=None):
        with self._locked(deadline):
            return any(e['ticket'] == ticket and e['state'] in {'active', 'admitted'}
                       for e in self._state(self._read())['entries'])

    def release(self, ticket, *, deadline=None):
        self._transition(ticket, release=True, deadline=deadline)

    def _transition(self, ticket, *, release, deadline=None):
        from mesh.control import members as M, schema as S, txn as T
        with self._locked(deadline):
            r = self._read()
            if not self._ready:
                raise DynError(D.RETRY_UNAVAILABLE, 'FIFO recovery required')
            entry = next((e for e in self._state(r)['entries'] if e['ticket'] == ticket), None)
            if entry is None:
                raise DynError(D.REFUSED_STATE, 'unknown reservation')
            a = entry['admission']
            pk = S.rest('part', a['participant_id'])
            jk = S.rest('join', a['participant_id'], a['launch_generation'])
            terminal = S.rest('admission-queue', 'terminal', ticket.hex())
            ledger = self.members.revocation_key(a['node_pubkey'])
            previous_keys = ([] if 'previous' not in entry else
                [S.rest('admission-queue', 'terminal', entry['previous']['ticket'].hex())])
            def transition(state, tx, reads):
                if next((e for e in state['entries'] if e['ticket'] == ticket), None) != entry:
                    raise DynError(D.RETRY_UNAVAILABLE, 'reservation changed during transition')
                part = reads.decoded(pk, M.PARTICIPANT_RECORD)
                if release:
                    if part is None or part['status'] == 'live' or part.get('pending_revoke_id'):
                        raise DynError(D.REFUSED_RECEIPT, 'completed departure required')
                    status = self._terminal_status(entry, reads)
                    if status is None:
                        raise DynError(D.REFUSED_RECEIPT, 'departure does not own this generation')
                    tx.row(ledger, reads.get(ledger)).absent(terminal).put(terminal,
                        S.ADMISSION_TERMINAL.encode(dict(v=1, ticket=ticket, status=int(status))))
                    self._remove_terminal(state, ticket, part, tx=tx, reads=reads, status=status)
                else:
                    outcome = reads.decoded(jk, M.JOIN_OUTCOME)
                    if (part is None or part['status'] != 'live' or outcome is None
                            or part['launch_generation'] != a['launch_generation']
                            or part['token_id'] != a['token_id']
                            or outcome['launch_nonce_digest'] != a['launch_nonce_digest']):
                        raise DynError(D.REFUSED_RECEIPT, 'committed Join required')
                    for e in state['entries']:
                        if e['ticket'] == ticket:
                            e['state'] = 'admitted'
                            previous = e.pop('previous', None)
                            if previous is not None:
                                self._retain_terminal(tx, reads, previous['ticket'], D.SUPERSEDED)
                tx.row(pk, reads.get(pk)).row(jk, reads.get(jk))
            self._change(T.q_key('r4-queue-release' if release else 'r4-queue-complete', ticket),
                         dict(ticket=ticket, release=release), [pk, jk, terminal, ledger, *previous_keys], transition, deadline=deadline)


def _member_valid(member):
    return (type(member) is dict and ids.is_hex64(member.get('participant_id'))
            and type(member.get('incarnation')) is int and member['incarnation'] > 0
            and type(member.get('admitted_unix_ms')) is int and member['admitted_unix_ms'] >= 0
            and member.get('status') == 'live')


def contribution_weight(member: dict, settings: AdmissionSettings, *, now_ms: int,
                        base_weight: int, evidence=None, verify_completion=None) -> int:
    """Weight feed from a trusted committed member snapshot; no mutable timer.

    [DECISION] Time before admission also contributes zero, rather than aging
    from a negative interval. Zero input weight remains zero after probation.
    """
    if not _member_valid(member) or type(now_ms) is not int or now_ms < 0:
        raise DynError(D.REFUSED_BINDING, 'live committed member and clock required')
    if type(base_weight) is not int or base_weight < 0:
        raise DynError(D.REFUSED_POLICY, 'nonnegative base weight required')
    if settings.proven_required and not proven_record(member, evidence, settings,
            now_ms=now_ms, verify_completion=verify_completion):
        return 0
    from mesh.identity.bootstrap_contributors import GenesisEvidence
    if type(evidence) is GenesisEvidence and proven_record(member, evidence, settings,
            now_ms=now_ms, verify_completion=verify_completion):
        return base_weight
    return base_weight if now_ms-member['admitted_unix_ms'] >= settings.probation_ms else 0


@dataclass(frozen=True)
class RecordEvidence:
    participant_id: str
    incarnation: int
    admitted_unix_ms: int
    windows: tuple[tuple[int, bytes], ...]


def authenticated_g_completion(cut, receipt_cid, *, participant_id, incarnation, range_id, parts):
    """Verify actual G bytes/issue/corpus/receipt from the current accepted cut.

    The local proven-source must separately authenticate the receipt's window
    assignment and pin that projection in the consumer CAS. G v1 has no window
    timestamp; neither a head timestamp nor trainer telemetry can supply it.
    """
    from mesh.data.work_proof import CompletionEvidence
    evidence = CompletionEvidence.from_cut(cut, range_id, parts)
    if ((evidence.participant_id, evidence.incarnation) != (participant_id, incarnation)
            or evidence.completed_input_tokens <= 0 or not ids.is_cid(receipt_cid)
            or not any(key.startswith(('op/', 'completion-index/')) and ids.cid(raw) == receipt_cid
                       for key, raw in evidence.rows)):
        raise DynError(D.REFUSED_RECEIPT, 'G completion receipt/subject differs')
    return evidence


def proven_record(member: dict, evidence: RecordEvidence, settings: AdmissionSettings, *,
                  now_ms: int, verify_completion: Callable[[bytes, str, int, int], bool]) -> bool:
    """R4-RECORD proposal: contiguous post-probation windows with verified work.

    [RULING-PENDING R-5] Window count and the completion-record definition must
    be ruled before mounting. The verifier reads immutable committed G receipts,
    never trainer reports, hw_report, benchmark, IP address or ASN.
    """
    from mesh.identity.bootstrap_contributors import GenesisEvidence
    if type(evidence) is GenesisEvidence:
        from mesh.control import schema as S
        run = S.RUN_OBJECTS.decode(evidence.run_raw)
        return (_member_valid(member) and run['rate_limits'] == settings.record_cid
            and evidence.matches(member, now_ms=now_ms))
    if not _member_valid(member) or not isinstance(evidence, RecordEvidence) or not callable(verify_completion):
        return False
    if not (type(evidence.incarnation) is int and type(evidence.admitted_unix_ms) is int):
        return False
    if ((evidence.participant_id, evidence.incarnation, evidence.admitted_unix_ms)
            != (member['participant_id'], member['incarnation'], member['admitted_unix_ms'])):
        return False
    if (type(now_ms) is not int or type(evidence.windows) is not tuple
            or len(evidence.windows) != settings.proven_windows):
        return False
    if now_ms < member['admitted_unix_ms'] + settings.probation_ms + settings.proven_windows*settings.probation_window_s*1000:
        return False
    seen = set()
    for expected, item in enumerate(evidence.windows):
        if not (type(item) is tuple and len(item) == 2 and type(item[0]) is int
                and item[0] == expected and type(item[1]) is bytes
                and ids.is_cid(item[1]) and item[1] not in seen):
            return False
        seen.add(item[1])
        if verify_completion(item[1], evidence.participant_id, evidence.incarnation, item[0]) is not True:
            return False
    return True


def eligibility_verifier(settings: AdmissionSettings, *, clock: Callable[[], int],
                         read_record: Callable[[dict], RecordEvidence],
                         verify_capability: Callable[[dict, dict, bytes], bool],
                         verify_completion: Callable[[bytes, str, int, int], bool]):
    """Compose the existing Members.seal_owner verify_capability callback.

    Caller remains the members leader. Its existing transaction compares the
    live participant, exact incarnation/session, fence absence and PolicyCopy.
    This callback creates no alternate write path or capability authorization.
    """
    def verify(part, policy, capability_policy_digest):
        if (policy.get('admission_policy') != settings.policy_name
                or policy.get('rate_limits') != settings.record_cid):
            return False
        return (verify_capability(part, policy, capability_policy_digest)
                and proven_record(part, read_record(part), settings, now_ms=clock(),
                                  verify_completion=verify_completion))
    return verify


@dataclass(frozen=True)
class AdmissionSnapshot:
    """Immutable decision made from one local read cut; never a renewal grant."""
    participant_id: str
    incarnation: int
    admitted_unix_ms: int
    policy_cid: bytes
    ticket: bytes
    probation_ends_ms: int
    proven: bool
    record: RecordEvidence | GenesisEvidence | None

    @property
    def trust_basis(self):
        from mesh.identity.bootstrap_contributors import GenesisEvidence
        return 'genesis' if type(self.record) is GenesisEvidence else 'measured-history' if self.proven else None

    def eligible(self, now_ms, *, run_object):
        """Factor for the source's already authenticated same-cut member.

        This is not a membership refresh or authorization capability. Source
        member/revocation/lease/fence checks and their effect CAS still apply;
        genesis credit never changes the real probation timer.
        """
        from mesh.identity.bootstrap_contributors import GenesisEvidence
        from mesh.control import schema as S
        if type(self.record) is GenesisEvidence:
            return (self.proven and self.record.run_raw == S.RUN_OBJECTS.encode(run_object)
                and self.record.matches(dict(participant_id=self.participant_id, incarnation=self.incarnation,
                    admitted_unix_ms=self.admitted_unix_ms, status='live'), now_ms=now_ms))
        return self.proven and now_ms >= self.probation_ends_ms


class CurrentAdmissionReader:
    """LIVE-LEDGER reader for members-local renewal/T10/owner transactions.

    A proven_source, when mounted, implements keys(pid,inc),
    record(reads,member)->RecordEvidence|None and
    conjoin(tx,reads,pid,inc,*,now_ms)->None, plus
    verify_completion(reads,cid,pid,inc,window)->bool. It authenticates current
    G source/dependencies and window membership, and pins its local T58 copy.
    Missing proven input yields zero weight; it never invents completed work.
    No method issues KeepAlive, writes rows, or changes admission timestamps.
    """
    def __init__(self, members, *, proven_source=None, bootstrap_policy=None, fetch_blob=None):
        if members.admission_settings is None or members.admission_queue is None:
            raise DynError(D.RETRY_UNAVAILABLE, 'current admission policy/FIFO required')
        self.members, self.settings, self.proven_source = members, members.admission_settings, proven_source
        self.bootstrap_policy, self.fetch_blob = bootstrap_policy, fetch_blob

    def _run_object(self):
        plan = getattr(self.members, 'plan', None) or getattr(self.members, 'admission_plan', None)
        ro = getattr(plan, 'run_object', None)
        if ro is not None:
            return ro
        return getattr(getattr(self.members, 'admission_selection', None), 'ro', None)

    def _keys(self, part, inc):
        from mesh.control import open_admission as OA, schema as S
        pid = part['participant_id']
        base = ('policy', S.rest('part', pid), S.rest('pterm', pid), S.rest('sess', pid),
                S.rest('fence', pid, inc), self.members.revocation_key(part['node_pubkey']))
        ro = self._run_object()
        if not OA.direct_open_join_enabled(ro):
            base = base + (self.members.admission_queue.state_key,)
        if ro is not None and OA.is_enabled(ro):
            base = base + (S.rest(OA.PREFIX_ADMIT, pid), S.rest(OA.PREFIX_REVOKE, pid))
        return base

    def _source_keys(self, pid, inc):
        extra = tuple(self.proven_source.keys(pid, inc))
        if (not extra or any(type(k) is not str or not k for k in extra)
                or len(set(extra)) != len(extra)):
            raise DynError(D.REFUSED_AUTH, 'proven source must name exact local guards')
        return extra

    def keys(self, pid, inc):
        if not ids.is_hex64(pid) or type(inc) is not int or inc < 1:
            raise DynError(D.REFUSED_BINDING, 'exact participant/incarnation required')
        part = self.members.participant(pid)
        if part is None:
            raise DynError(D.REFUSED_AUTH, 'unknown admission identity')
        keys = self._keys(part, inc)
        if self.proven_source is not None:
            keys += self._source_keys(pid, inc)
        return tuple(dict.fromkeys(keys))

    def snapshot(self, tx, reads, pid, inc, *, now_ms):
        from mesh.control import members as M, schema as S
        if not ids.is_hex64(pid) or type(inc) is not int or inc < 1:
            raise DynError(D.REFUSED_BINDING, 'exact participant/incarnation required')
        if reads.partition != self.members.p or tx.p != self.members.p:
            raise DynError(D.REFUSED_BINDING, 'admission reader requires members-local cut')
        part = reads.decoded(S.rest('part', pid), M.PARTICIPANT_RECORD)
        if part is None or part['participant_id'] != pid or part['incarnation'] != inc:
            raise DynError(D.INCARNATION_STALE, 'current admission incarnation required')
        keys = self._keys(part, inc)
        if any(reads.partition.key(k) not in reads.rows for k in keys):
            raise DynError(D.RETRY_UNAVAILABLE, 'admission guard missing from cut')
        if reads.get(self.members.revocation_key(part['node_pubkey'])) is not None:
            raise DynError(D.REVOKED, 'immutable admission revocation')
        ro = self._run_object()
        if ro is not None:
            from mesh.control import open_admission as OA
            if OA.is_enabled(ro):
                _get_oa = getattr(self.members, '_get_oa_reader', None)
                if callable(_get_oa):
                    oa_reader = _get_oa(self.members.store, ro)
                else:
                    oa_reader = OA.OpenAdmissionStoreReader(
                        self.members.store,
                        ro,
                        partition=self.members.p,
                        hwm_path=getattr(self.members, 'open_admission_hwm_path', None),
                        head_log_head_provider=getattr(self.members, 'head_log_head_provider', None),
                    )
                try:
                    oa_reader.verify_participant(
                        pid,
                        inc,
                        node_pubkey=part['node_pubkey'],
                        capacity_class=part['capacity_class'],
                        now_ms=now_ms,
                        revision=reads.revision,
                    )
                except DynError as exc:
                    if exc.status in (D.REVOKED, D.REFUSED_DIGEST, D.RETRY_UNAVAILABLE):
                        raise
                    raise DynError(D.REVOKED, f'open admission record invalid or expired: {exc}') from None
        policy = reads.decoded('policy', S.POLICY_COPIES)
        if (policy is None or policy['rate_limits'] != self.settings.record_cid
                or policy['admission_policy'] != self.settings.policy_name
                or policy['run_status'] in {'DRAINING', 'CLOSED'}):
            raise DynError(D.REFUSED_POLICY, 'current running admission policy required')
        sess = reads.decoded(S.rest('sess', pid), M.SESSION_RECORD)
        term = reads.decoded(S.rest('pterm', pid), M.PARTICIPANT_TERM)
        if (type(now_ms) is not int or now_ms < part['admitted_unix_ms']
                or part['status'] != 'live' or part.get('pending_revoke_id')
                or reads.get(S.rest('fence', pid, inc)) is not None
                or sess is None or sess['incarnation'] != inc
                or reads.get(S.rest('sess', pid)).lease != int(sess['lease_id'])
                or now_ms >= sess['fresh_until']
                or term is None or term['status'] != 'live' or term['incarnation'] != inc
                or term['participant_term'] != part['term']):
            raise DynError(D.REFUSED_AUTH, 'stopped or fenced admission identity')
        from mesh.control import open_admission as OA
        if OA.direct_open_join_enabled(policy):
            import hashlib as _hl
            ticket_bytes = _hl.sha256(f"open-admit:{pid}:{inc}".encode()).digest()
        else:
            entries = self.members.admission_queue._state(reads)['entries']
            reservations = [saved for e in entries for saved in (e, e.get('previous')) if saved is not None]
            holders = [e for e in reservations if e['state'] in {'active', 'admitted'}
                       and self.members.admission_queue._matches(part, e['admission'])]
            if len(holders) != 1:
                raise DynError(D.REFUSED_RECEIPT, 'exact current FIFO reservation required')
            ticket_bytes = holders[0]['ticket']
        for key in keys:
            tx.row(key, reads.get(key))
        record, proven = None, False
        if self.bootstrap_policy is not None:
            from mesh.identity.bootstrap_contributors import GenesisEvidence
            run = S.RUN_OBJECTS.decode(self.bootstrap_policy.raw)
            self.bootstrap_policy.check(run, reads.get('policy'), self.fetch_blob)
            record = GenesisEvidence.from_policy(self.bootstrap_policy, run, self.fetch_blob, part, now_ms=now_ms)
            proven = proven_record(part, record, self.settings, now_ms=now_ms, verify_completion=None)
        source = self.proven_source
        from mesh.control.native_member_history import NativeMemberHistory
        if type(source) is NativeMemberHistory:
            record = source.evidence(tx, reads, part, now_ms=now_ms)
            proven = record is not None
        elif source is not None and record is None:
            extra = self._source_keys(pid, inc)
            if not extra or any(reads.partition.key(k) not in reads.rows for k in extra):
                raise DynError(D.RETRY_UNAVAILABLE, 'proven source missing from cut')
            from mesh.control import txn as T
            source_tx = T.Txn(self.members.p)
            if source.conjoin(source_tx, reads, pid, inc, now_ms=now_ms) is not None or source_tx.success:
                raise DynError(D.REFUSED_AUTH, 'proven source must be read-only')
            tx.compares.extend(source_tx.compares)
            tx.guarded.extend(source_tx.guarded)
            # Exact value/revision/lease pins; presence alone is insufficient.
            for key in extra:
                tx.row(key, reads.get(key))
            record = source.record(reads, part)
            if record is not None and not isinstance(record, RecordEvidence):
                raise DynError(D.REFUSED_RECEIPT, 'immutable proven record required')
            proven = proven_record(part, record, self.settings, now_ms=now_ms,
                verify_completion=lambda cid, p, i, w: source.verify_completion(reads, cid, p, i, w))
        return AdmissionSnapshot(pid, inc, part['admitted_unix_ms'], self.settings.record_cid,
            ticket_bytes, part['admitted_unix_ms'] + self.settings.probation_ms, proven, record)

    def conjoin(self, tx, reads, pid, inc, *, now_ms):
        self.snapshot(tx, reads, pid, inc, now_ms=now_ms)


class AdmissionDecisionSource:
    """Accepted services decision plus its exact members-local T58 cursor.

    SERVICEEND owns the elected producer and CommittedCopies.evidence import.
    This consumer authenticates bytes; it never fabricates an ejection verdict,
    elects a source writer or bypasses the copy importer's safe refusals.
    """
    def __init__(self, cut, *, trust, suffix, partition='0'):
        if type(suffix) is not str or not suffix.startswith('admission-decision/'):
            raise DynError(D.REFUSED_BINDING, 'exact decision source key required')
        self.cut, self.trust, self.suffix, self.partition = cut, trust, suffix, partition

    def keys(self):
        return (self.suffix, 'source/'+self.suffix)

    def _read(self, raw, *, node_pubkey, binding, evidence_cid):
        from mesh.control import schema as S
        from mesh.identity.owner_capability import capability_cut
        with capability_cut(self.cut, self.trust):
            source = self.cut.record('services', self.suffix, S.ADMISSION_DECISION, partition=self.partition)
            value = source.value
            if (raw != source.raw or S.binding_of(value) != binding or binding != self.cut.binding
                    or value['node_pubkey'] != node_pubkey or value['evidence_cid'] != evidence_cid
                    or value['policy_cid'] != self.cut._head['policy_cid']
                    or value['source_revision'] > source.proof.revision):
                raise DynError(D.REFUSED_BINDING, 'accepted decision source differs')
            declared = {(e['cid'], e['record']) for e in
                        cbor.decode(self.cut.blob(source.proof.dependency_vector_cid))}
            deps = cbor.decode(self.cut.blob(value['dependencies']))
            S.dependency_vector_bytes(deps)
            if (value['dependencies'], 'source-dependency-vector') not in declared or not {
                    (e['cid'], e['record']) for e in deps} <= declared or evidence_cid not in {
                    e['cid'] for e in deps}:
                raise DynError(D.REFUSED_RECEIPT, 'decision dependency closure missing')
            for entry in deps:
                self.cut.blob(entry['cid'])
            return source

    def __call__(self, raw, **expected):
        self._read(raw, **expected)
        return True

    def conjoin(self, tx, reads, **expected):
        from mesh.control import members as M
        row = reads.get(self.suffix)
        if row is None:
            raise DynError(D.REFUSED_RECEIPT, 'local decision missing')
        source = self._read(row.value, **expected)
        key = 'source/'+self.suffix
        cursor = reads.decoded(key, M.PROJECTION_CURSOR)
        value = source.value
        if (cursor is None or cursor['source_partition'] != self.partition
                or cursor['source_lineage'] != self.cut.binding['lineage_id']
                or not cursor['source_generation'] == cursor['floor_generation'] == value['source_generation']
                or cursor['source_revision'] != value['source_revision']
                or cursor['source_digest'] != source.proof.digest
                or cursor['dependencies'] != value['dependencies']):
            raise DynError(D.REFUSED_PREDECESSOR, 'local T58 decision cursor differs')
        tx.row(self.suffix, row).row(key, reads.get(key))


class ProvenWindowSource:
    """Read the complete original probation history, never a sliding suffix.

    Signed window bodies must also be members-local T58 copies. G terminal and
    original issue/receipt evidence comes from the same live accepted cut.
    SERVICEEND owns those producers/imports; missing mounts refuse here.
    """
    def __init__(self, cut, *, trust, settings, window_cids, join_certificate,
                 elected_signer_kid, partition='0'):
        self.cut, self.trust, self.settings = cut, trust, settings
        self.window_cids = tuple(window_cids)
        self.join_certificate, self.signer = join_certificate, elected_signer_kid
        self.partition = partition
        if len(self.window_cids) != settings.proven_windows or len(set(self.window_cids)) != len(self.window_cids):
            raise DynError(D.REFUSED_RECEIPT, 'complete original proven-window history required')

    def keys(self, pid, inc):
        if (pid, inc) != (self.cut.participant_id, self.cut.incarnation):
            raise DynError(D.WRONG_INCARNATION)
        return tuple(k for seq in range(1, self.settings.proven_windows+1) for k in
            (f'proven-window/{pid}/{inc}/{seq}', f'source/proven-window/{pid}/{inc}/{seq}'))

    def _read(self, member):
        from mesh.control import schema as S
        from mesh.identity.owner_capability import capability_cut
        from mesh.wire import envelope
        with capability_cut(self.cut, self.trust):
            part = self.cut.current_participant(member['participant_id'])
            if part.value != member:
                raise DynError(D.REFUSED_PREDECESSOR, 'proven member differs from accepted cut')
            previous, seen_work, seen_ids, seen_captures, seen_receipts, rows = None, set(), set(), set(), set(), []
            for seq, cid in enumerate(self.window_cids, 1):
                raw = self.cut.blob(cid)
                value = S.PROVEN_G_WINDOW.decode(envelope.open_envelope(raw)['body'])
                self.trust.verify_control_metadata('proven-g-window', raw,
                    elected_signer_kid=self.signer, expected=value)
                S.validate_g_window_successor(previous, value)
                end = member['admitted_unix_ms'] + self.settings.probation_ms
                if (S.binding_of(value) != self.cut.binding or value['window_sequence'] != seq
                        or (value['participant_id'], value['incarnation'], value['participant_term']) !=
                           (member['participant_id'], member['incarnation'], member['term'])
                        or value['policy_cid'] != self.cut._head['policy_cid']
                        or value['probation_end_unix_ms'] != end
                        or value['window_start_unix_ms'] != end+(seq-1)*self.settings.probation_window_s*1000
                        or value['window_end_unix_ms'] != end+seq*self.settings.probation_window_s*1000
                        or value['window_end_unix_ms'] > self.trust.clock()):
                    raise DynError(D.REFUSED_BINDING, 'proven window identity/time/policy differs')
                key = f'proven-window/{member["participant_id"]}/{member["incarnation"]}/{seq}'
                source = self.cut.record('grants', key, S.PROVEN_G_WINDOW, partition=self.partition)
                if source.raw != S.PROVEN_G_WINDOW.encode(value) or value['source_revision'] > source.proof.revision:
                    raise DynError(D.REFUSED_PREDECESSOR, 'window not in current G source')
                declared = {(e['cid'], e['record']) for e in
                            cbor.decode(self.cut.blob(source.proof.dependency_vector_cid))}
                deps = cbor.decode(self.cut.blob(value['dependencies']))
                S.dependency_vector_bytes(deps)
                if ((cid, 'proven-g-window') not in declared
                        or (value['dependencies'], 'source-dependency-vector') not in declared
                        or not {(e['cid'], e['record']) for e in deps} <= declared):
                    raise DynError(D.REFUSED_RECEIPT, 'window closure missing')
                total = 0
                for work_cid in value['productive_work_cids']:
                    work_raw = self.cut.blob(work_cid)
                    work = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(work_raw)['body'])
                    self.trust.verify_productive_work(work_raw, node_pubkey=member['node_pubkey'],
                        join_certificate=self.join_certificate, expected=work)
                    terminal = self.cut.retained_terminal(work['work_id']).value
                    capture = (work['producer_pubkey'], work['capture_seq'])
                    receipts = set(terminal['receipt_cids'])
                    if (work_cid in seen_work or work['work_id'] in seen_ids or capture in seen_captures
                            or receipts & seen_receipts or not receipts
                            or (work_cid, 'productive-work-evidence') not in {(e['cid'], e['record']) for e in deps}
                            or S.binding_of(work) != self.cut.binding
                            or (work['participant_id'], work['incarnation']) !=
                               (member['participant_id'], member['incarnation'])
                            or work['policy_cid'] != value['policy_cid'] or work['work_class'] != 'training'
                            or terminal['terminal_kind'] != 'completed' or terminal['work_class'] != 'training'
                            or work_cid not in terminal['productive_work_cids']
                            or work['productive_unmasked_tokens'] <= 0
                            or work['productive_unmasked_tokens'] != terminal['productive_unmasked_tokens']):
                        raise DynError(D.REFUSED_RECEIPT, 'unmeasured, reused or verification work cannot prove admission')
                    from mesh.data.grants import RANGE
                    grant = self.cut.issued_range(terminal['range_id'])
                    if ids.cid(RANGE.encode(grant)) != work['grant_cid']:
                        raise DynError(D.REFUSED_RECEIPT, 'productive work original grant differs')
                    seen_work.add(work_cid)
                    seen_ids.add(work['work_id'])
                    seen_captures.add(capture)
                    seen_receipts.update(receipts)
                    total += work['productive_unmasked_tokens']
                if total != value['productive_unmasked_tokens']:
                    raise DynError(D.REFUSED_RECEIPT, 'window measured sum differs')
                rows.append((key, source))
                previous = value
            validate_proven_window_history([source.value for _, source in rows])
            return tuple(rows)

    def conjoin(self, tx, reads, pid, inc, *, now_ms):
        from mesh.control import members as M
        member = reads.decoded('part/'+pid, M.PARTICIPANT_RECORD)
        if member is None or member['incarnation'] != inc:
            raise DynError(D.WRONG_INCARNATION)
        for key, source in self._read(member):
            cursor_key = 'source/'+key
            cursor = reads.decoded(cursor_key, M.PROJECTION_CURSOR)
            value = source.value
            row = reads.get(key)
            if (row is None or row.value != source.raw or cursor is None
                    or cursor['source_partition'] != self.partition
                    or cursor['source_lineage'] != self.cut.binding['lineage_id']
                    or not cursor['source_generation'] == cursor['floor_generation'] == value['source_generation']
                    or cursor['source_revision'] != value['source_revision']
                    or cursor['source_digest'] != source.proof.digest
                    or cursor['dependencies'] != value['dependencies']):
                raise DynError(D.REFUSED_PREDECESSOR, 'proven T58 source cursor differs')
            tx.row(key, row).row(cursor_key, reads.get(cursor_key))

    def record(self, reads, member):
        self._read(member)
        return RecordEvidence(member['participant_id'], member['incarnation'], member['admitted_unix_ms'],
                              tuple(enumerate(self.window_cids)))

    def verify_completion(self, reads, cid, pid, inc, window):
        from mesh.control import members as M
        member = reads.decoded('part/'+pid, M.PARTICIPANT_RECORD)
        self._read(member)
        return (inc == member['incarnation'] and type(window) is int
                and 0 <= window < len(self.window_cids) and self.window_cids[window] == cid)


def validate_proven_window_history(windows):
    """Pure descriptor invariant; authentication/source CAS remain mandatory.

    The schema's adjacent successor rule is necessary but insufficient: work
    from window 1 must not reappear in window 3 or a later suffix.
    """
    from mesh.control import schema as S
    previous, seen = None, set()
    for value in windows:
        S.validate_g_window_successor(previous, value)
        used = set(value['productive_work_cids'])
        if seen & used:
            raise DynError(D.REFUSED_RECEIPT, 'productive work reused across proven history')
        seen.update(used)
        previous = value
    return previous
