"""Installed live target publishes its original independent departure proof.

Every send uses the host's existing retained OwnerPrepare/Send/Retire path.
This observer neither retires the donor nor authorizes either rank to exit.
"""
from pathlib import Path
import time

from mesh.control import schema as S
from mesh.control.native_departure_policy import validate
from mesh.runtime import native_departure as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D, SUCCESS


class NativeDeparturePublisher:
    def __init__(self, fleet, path):
        from mesh.node_supervisor.rank_bridge import RankClient
        require(type(fleet.client) is RankClient, D.REFUSED_BINDING)
        validate(fleet.run)
        self.fleet, self.run = fleet, fleet.run
        self.journal = OwnerRpcJournal(Path(path))
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS native_proof_publication '
                '(identity BLOB PRIMARY KEY, value BLOB NOT NULL)')
            for raw, in self.journal.db.execute('SELECT value FROM native_proof_publication'):
                value = cbor.decode(raw)
                require(value['run'] == S.RUN_OBJECTS.encode(self.run), D.PAYLOAD_FORK)
        except BaseException:
            self.journal.close()
            raise

    def save(self, identity, value):
        self.journal.db.execute('INSERT OR REPLACE INTO native_proof_publication VALUES (?,?)',
            (identity, cbor.encode(value)))

    def _send(self, identity, value):
        end = cbor.from_f64be(value['end'])
        ReadBudget(end, self.fleet.client.endpoint.cancel).check()
        if not value['deadline']:
            value['deadline'] = cbor.f64be(min(end, time.monotonic() +
                self.run['limits']['rpc_submit_deadline_ms']/1000))
            self.save(identity, value)
        deadline = cbor.from_f64be(value['deadline'])
        ReadBudget(deadline, self.fleet.client.endpoint.cancel).check()
        if not value['pending']:
            value['pending'] = self.fleet.prepare('DynPublication', 'Ack',
                dict(v=1, kind='native-drain-proof', proof=value['proof']), deadline=deadline)
            self.save(identity, value)
        if not value['reply']:
            reply = self.fleet.send(value['pending'])
            require(D(reply['status']) in SUCCESS, D(reply['status']))
            value['reply'] = reply
            self.save(identity, value)
        self.fleet.retire(value['pending'])
        value.update(pending=b'', done=True)
        self.save(identity, value)

    def poll(self):
        require(self.journal.same_boot, D.UNKNOWN_COMMIT)
        budget = ReadBudget(time.monotonic() + self.run['limits']['rpc_query_deadline_ms']/1000,
            self.fleet.client.endpoint.cancel)
        with budget.locked(self.journal.lock):
            # Resolve retained original mutations BEFORE any new source read.
            # Unknown outcomes and reconstruction never fund a second deadline.
            for identity, raw in self.journal.db.execute('SELECT identity,value FROM native_proof_publication ORDER BY identity'):
                value = cbor.decode(raw)
                require(value['run'] == S.RUN_OBJECTS.encode(self.run), D.PAYLOAD_FORK)
                if not value['done']:
                    self._send(identity, value)
                    return True
            incoming = None
            for attempt in range(10):
                try:
                    incoming = self.fleet.client.request('NativeDepartureInbox', {}, deadline=budget.deadline)
                    break
                except DynError as exc:
                    if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 9:
                        raise
                    budget.check()
                    if self.fleet.client.endpoint.cancel.wait(min(0.2, max(0.0, budget.deadline - time.monotonic()))):
                        raise DynError(D.REVOKED) from None
            require(type(incoming) is dict and set(incoming) == {'requests', 'source_head_cid'} and
                type(incoming['requests']) is list and len(incoming['requests']) <= 4 and
                ids.is_cid(incoming['source_head_cid']), D.REFUSED_BINDING)
            for signed in incoming['requests']:
                require(type(signed) is bytes and 0 < len(signed) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
                identity = ids.sha256(signed)
                previous = self.journal.db.execute('SELECT value FROM native_proof_publication WHERE identity=?',
                    (identity,)).fetchone()
                if previous is not None:
                    value = cbor.decode(previous[0])
                    require(value['request'] == signed and value['done'], D.PAYLOAD_FORK)
                    continue
                body = P.RETIRE.decode(envelope.open_envelope(signed)['body'])
                require((body['observer_pid'], body['observer_inc']) ==
                    (self.fleet.client.context['participant_id'], self.fleet.client.context['incarnation']), D.REFUSED_ROLE)
                end = time.monotonic() + (body['original_deadline_unix_ms'] - time.time_ns()//1_000_000)/1000
                ReadBudget(end, self.fleet.client.endpoint.cancel).check()
                proof = self.fleet.client.request('NativeDepartureProof', dict(request=signed),
                    deadline=min(end, budget.deadline))['proof']
                value = dict(v=1, run=S.RUN_OBJECTS.encode(self.run), request=signed, proof=proof,
                    end=cbor.f64be(end), deadline=b'', pending=b'', reply={}, done=False)
                self.save(identity, value)
                self._send(identity, value)
                return True
            return False

    def close(self):
        self.journal.close()
