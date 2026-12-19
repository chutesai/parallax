"""PID-owner native drain, using the original I/T03/T06 and target proof.

The immutable request stops new heartbeats before its first send. After T03
the donor uses only the independent target's read-only cut; it cannot renew
its session or sign a replacement request. Unknown sends keep their original
owner journal identity, bytes and deadline until receipt/proof resolution.
"""
import threading
import time

from mesh.control import schema as S
from mesh.control.native_departure_policy import BOUNDED_POLICY, validate
from mesh.runtime import native_departure as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_departure import _closing, _cut, request as prepare
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope
from mesh.wire.status import DynError, DynStatus as D, SUCCESS


class NativeDrainLifecycle:
    def __init__(self, fleet):
        require(validate(fleet.learner.run_object) == BOUNDED_POLICY and
            fleet.native_drain_sources is not None and fleet.journal.same_boot, D.RETRY_UNAVAILABLE)
        self.fleet, self.run = fleet, fleet.learner.run_object
        self.pid, self.inc = fleet.learner.pid, fleet.learner.inc
        self.node_managed = False
        self.heartbeat_lock = threading.RLock()
        self.heartbeat_idle = False
        self.verified = None
        fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_native_departure '
            '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
        old = fleet.journal.db.execute('SELECT raw FROM trainer_native_departure WHERE id=1').fetchone()
        self.value = None if old is None else cbor.decode(old[0])
        if self.value is not None:
            require(self.value['run'] == S.RUN_OBJECTS.encode(self.run), D.PAYLOAD_FORK)
            body = P.RETIRE.decode(envelope.open_envelope(self.value['request'])['body'])
            require((body['participant_id'], body['incarnation']) == (self.pid, self.inc), D.WRONG_INCARNATION)

    def save(self):
        self.fleet.journal.db.execute('INSERT OR REPLACE INTO trainer_native_departure VALUES (1,?)',
            (cbor.encode(self.value),))

    def _forget(self):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        v, f = self.value, self.fleet
        if v['pending']:
            pending = self._original_pending()
            f.journal.db.execute('DELETE FROM owner_rpc WHERE identity=?', (OwnerRpcJournal.identity(pending),))
            f._pending.pop(v['pending'])
            v['pending'] = b''
            self.save()

    def _original_pending(self):
        v, f = self.value, self.fleet
        pending = f._pending.get(v['pending'])
        require(pending is not None and f.journal.contains(pending), D.UNKNOWN_COMMIT)
        require((pending.service, pending.method, pending.raw, pending.deadline, pending.mutation) ==
            ('DynPublication', 'Ack', cbor.encode(dict(v=2, kind='native-drain-retire', request=v['request'])),
                cbor.from_f64be(v['submit_end']), True), D.PAYLOAD_FORK)
        return pending

    def _send(self, budget):
        from mesh.runtime.fleet_provider import _AttemptCancel
        v, f = self.value, self.fleet
        budget.check()
        if not v['submit_end']:
            v['submit_end'] = cbor.f64be(min(cbor.from_f64be(v['end']), budget.deadline,
                time.monotonic() + self.run['limits']['rpc_submit_deadline_ms']/1000))
            self.save()
        end = cbor.from_f64be(v['submit_end'])
        ReadBudget(end, budget.cancel).check()
        if not v['pending']:
            raw = cbor.encode(dict(v=2, kind='native-drain-retire', request=v['request']))
            # OwnerTransport fsyncs before returning. A process can die
            # between that write and this lifecycle's handle write, before
            # ANY send. Recover its exact original envelope rather than
            # signing another RPC wrapper on same-boot reconstruction.
            retained = [p for p in f._pending.values() if
                (p.service, p.method, p.raw, p.deadline) == ('DynPublication', 'Ack', raw, end)]
            require(len(retained) <= 1, D.UNKNOWN_COMMIT)
            pending = retained[0] if retained else f.owner.transport.prepare('DynPublication', 'Ack',
                dict(v=2, kind='native-drain-retire', request=v['request']), deadline=end)
            handle = f._handle(pending)
            f._pending[handle] = pending
            v['pending'] = handle
            self.save()
        pending = self._original_pending()
        result = f.owner.transport.send(pending, cancel=_AttemptCancel(budget.deadline, budget.cancel))
        require(result.status in SUCCESS, result.status, 'original native retirement RPC refused')
        v['sent'] = True
        self.save()
        self._forget()

    def _observe(self, budget):
        original = P.RETIRE.decode(envelope.open_envelope(self.value['request'])['body'])
        cut = _cut(self.fleet, budget, observer=(original['observer_pid'], original['observer_inc']))
        require(('members', '0', P.proof_key(original)) in cut._rows, D.RETRY_UNAVAILABLE,
            'independent native target proof is not yet committed')
        row = cut.record('members', P.proof_key(original), P.PROOF_ENVELOPE)
        proof = P.verify_proof(row.raw, cut)
        require(proof['request'] == self.value['request'] and
            (proof['participant_id'], proof['incarnation']) == (self.pid, self.inc), D.PAYLOAD_FORK)
        _closing(self.fleet, cut, budget, live=False)
        return row.raw, proof

    def request(self, body, *, deadline, cancel):
        require(body == {} and type(body) is dict, D.REFUSED_BINDING)
        require(self.node_managed and self.fleet.journal.same_boot, D.RETRY_UNAVAILABLE)
        supervisor_cancel = self.fleet.reads.cancel
        class Cancel:
            def is_set(self):
                return bool((cancel and cancel.is_set()) or (supervisor_cancel and supervisor_cancel.is_set()))
        budget = ReadBudget(deadline, Cancel())
        with budget.locked(self.fleet._lock), budget.locked(self.fleet.journal.lock):
            budget.check()
            if self.value is None:
                # This is the actual PID owner's submit mutex. A timed-out
                # heartbeat worker is still in flight and keeps idle false.
                with budget.locked(self.heartbeat_lock):
                    require(self.heartbeat_idle, D.RETRY_UNAVAILABLE)
                    first = prepare(self.fleet, 'NativeDeparturePrepare', {},
                        deadline=deadline, cancel=budget.cancel)
                    self.value = dict(v=1, run=S.RUN_OBJECTS.encode(self.run),
                        request=first['request'], end=first['original_deadline'],
                        submit_end=b'', pending=b'', sent=False, complete=False, proof=b'')
                    self.save()
            require(time.monotonic() < cbor.from_f64be(self.value['end']), D.REFUSED_DEADLINE)
            # Resolve independently committed success before retrying any
            # send, including after an ambiguous T03 removed our live key.
            try:
                signed, checked = self._observe(budget)
            except DynError as exc:
                budget.check()
                if exc.status not in (D.RETRY_UNAVAILABLE, D.HEAD_STALE, D.HEAD_BELOW_FLOOR):
                    raise
            else:
                self._forget()
                self.value.update(complete=True, proof=signed)
                self.save()
                self.verified = checked
                return dict(complete=True, revoke_id=checked['revoke_id'])
            if not self.value['sent']:
                try:
                    self._send(budget)
                except DynError as exc:
                    budget.check()
                    if exc.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
                            D.REFUSED_AUTH, D.INCARNATION_STALE):
                        raise
            return dict(complete=False, revoke_id='')

    def awaiting_departure(self):
        return self.value is not None and bool(self.value['request'])

    def authorized_reap(self):
        return (self.node_managed and self.heartbeat_idle and self.verified is not None and
            (self.verified['participant_id'], self.verified['incarnation']) == (self.pid, self.inc) and
            self.value is not None and self.value['complete'] and bool(self.value['proof']))


def lifecycle(bridge):
    """Select the one actual PID-owner lifecycle, without a CPU policy alias."""
    fleet = getattr(getattr(bridge, 'service', None), 'fleet', None)
    cpu = getattr(fleet, 'cpu_departure', None)
    native = getattr(fleet, 'native_departure', None)
    require(cpu is None or native is None, D.REFUSED_POLICY)
    return native if native is not None else cpu
