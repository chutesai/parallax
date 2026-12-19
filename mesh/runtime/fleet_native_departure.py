"""Supervisor-owned native retirement preparation and independent observation.

Signatures are retained under the original same-boot deadline. A returned
request or proof is not a committed members effect or permission to reap.
The node lifecycle must still submit the original T03, wait for T06 and the
independent target's committed proof, then reap its exact owned processes.
"""
import time

from mesh.control import schema as S
from mesh.control.native_departure_policy import validate
from mesh.runtime import native_departure as P
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.runtime.fleet_drain import verify_departure
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATIONS = frozenset(('NativeDeparturePrepare', 'NativeDepartureProof', 'NativeDepartureObserve', 'NativeDepartureInbox'))


def _closing(fleet, cut, budget, *, live=True):
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    require(not fleet._closed and not fleet._closing, D.REFUSED_STATE)
    if live:
        fleet.learner._check()
    cut._participant_fences(); cut._check_current(); budget.check()


def _cut(fleet, budget, *, observer=None):
    if observer is None:
        fleet.learner._check()
        cut = fleet.reads.cut(deadline=budget.deadline, cancel=budget.cancel)
    else:
        # This is the original CPU post-retirement observation technique. No
        # RPC is signed as the target and no retired-donor cut is fabricated.
        # The target's actual signature is required by P.verify_proof below.
        keeper = fleet.reads.keeper
        adopt = getattr(keeper, 'adopt_current', None)
        if adopt is not None:
            adopt(deadline=budget.deadline, cancel=budget.cancel)
        cut = CommittedReadCut(keeper, binding=S.binding_of(fleet.learner.run_object),
            participant_id=observer[0], incarnation=observer[1], budget=budget, cache=fleet.reads.cache)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(fleet.learner.run_object), D.WRONG_RUN)
    validate(cut._run)
    return cut


def request(fleet, op, body, *, deadline, cancel):
    require(op in OPERATIONS and type(body) is dict and set(body) ==
        (set() if op in ('NativeDeparturePrepare', 'NativeDepartureInbox') else {'request'} if op == 'NativeDepartureProof'
         else {'proof'}), D.REFUSED_BINDING)
    if body:
        require(all(type(v) is bytes and 0 < len(v) <= S.CONTROL_BYTES for v in body.values()), D.REFUSED_LIMIT)
    supervisor_cancel = fleet.reads.cancel
    class Cancel:
        def is_set(self):
            return bool((cancel and cancel.is_set()) or (supervisor_cancel and supervisor_cancel.is_set()))
    budget = ReadBudget(deadline, Cancel())
    budget.check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    validate(fleet.learner.run_object)
    if op == 'NativeDepartureObserve':
        signed = body['proof']
        value = P.PROOF.decode(envelope.open_envelope(signed)['body'])
        require((value['participant_id'], value['incarnation']) ==
            (fleet.learner.pid, fleet.learner.inc), D.WRONG_INCARNATION)
        cut = _cut(fleet, budget, observer=(value['observer_pid'], value['observer_inc']))
        verified = P.verify_proof(signed, cut)
        # Requiring the independently COMMITTED exact proof prevents a lost
        # or refused proof submission from becoming a local clean departure.
        original = P.verify_request(verified['request'], cut)
        row = cut.record('members', P.proof_key(original), P.PROOF_ENVELOPE)
        require(row.raw == signed, D.REFUSED_RECEIPT)
        _closing(fleet, cut, budget, live=False)
        return dict(proof=signed, revoke_id=verified['revoke_id'], source_head_cid=cut.head_cid)

    cut = _cut(fleet, budget)
    if op == 'NativeDepartureInbox':
        requests = []
        rows = [dict(domain=d, partition=p, k=k, row=raw) for (d,p,k),raw in cut._rows.items()]
        for (domain, partition, key), raw in sorted(cut._rows.items()):
            budget.check()
            if (domain, partition) != ('members', '0') or not key.startswith('native-retire-request/'):
                continue
            original = P.verify_request(raw, cut)
            require(key == P.request_key(original), D.REFUSED_BINDING)
            if (original['observer_pid'], original['observer_inc']) != (fleet.learner.pid, fleet.learner.inc):
                continue
            committed = cut._rows.get(('members', '0', P.proof_key(original)))
            if committed is not None:
                # An already committed historical proof needs no new signing,
                # renewal or send after its original wall deadline. Authenticate
                # its exact source/receipt bytes without claiming a current reap.
                P.validate_source(dict(domain='members', partition='0', k=P.proof_key(original), row=committed),
                    cut._run, rows)
                require(P.PROOF_ENVELOPE.decode(committed)['request'] == raw, D.PAYLOAD_FORK)
                continue
            from mesh.runtime.cpu_departure import retirement_pending
            if retirement_pending(cut, original, signed_request=raw):
                continue
            observation, _ = P.completion(cut, original['order'])
            verify_departure(cut, observation)
            require(time.time_ns()//1_000_000 < original['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
            requests.append(raw)
            require(len(requests) <= 4, D.REFUSED_LIMIT)
        result = dict(requests=requests, source_head_cid=cut.head_cid)
        require(len(cbor.encode(result)) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        _closing(fleet, cut, budget)
        return result
    signer = cut.current_participant(fleet.learner.pid).value
    require(envelope.pubkey_of_seed(fleet.learner.identity.seed) == signer['node_pubkey'], D.REFUSED_SIGNATURE)
    if op == 'NativeDeparturePrepare':
        require(fleet.native_drain_sources is not None, D.RETRY_UNAVAILABLE)
        observed = fleet.native_drain_sources.observe(deadline=deadline, cancel=budget.cancel)
        require(observed is not None and observed.complete and observed.head_cid == cut.head_cid,
            D.RETRY_UNAVAILABLE, 'original native drain is not complete at this cut')
        observation, x = P.completion(cut, observed.order_bytes)
        require(observation.states == observed.states, D.REFUSED_DIGEST)
        P.settled(cut, fleet.learner.pid, fleet.learner.inc)
        # This request is a self-retirement intent. All live target and
        # reservation checks are repeated in the actual members CAS.
        P._member(cut, x['to_pid'], x['to_inc'], live=True)
        key = ids.sha256(observed.order_bytes)
        with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
            fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_native_retirement '
                '(identity BLOB PRIMARY KEY, deadline BLOB NOT NULL, signed BLOB NOT NULL)')
            old = fleet.journal.db.execute('SELECT deadline,signed FROM trainer_native_retirement '
                'WHERE identity=?', (key,)).fetchone()
            if old is None:
                now = time.time_ns() // 1_000_000
                expiry = min(P.controls.ORDER.decode(observed.order_bytes)['expiry_unix_ms'],
                    now + cut._run['limits']['active_workflow_budget_ms'])
                end = min(time.monotonic() + (expiry-now)/1000,
                    time.monotonic() + cut._run['limits']['active_workflow_budget_ms']/1000)
                value = dict(v=1, **cut.binding, participant_id=fleet.learner.pid,
                    incarnation=fleet.learner.inc, order=observed.order_bytes, block=x['block'],
                    attempt_id=x['attempt_id'], state_digest=x['state_digest'], observer_pid=x['to_pid'],
                    observer_inc=x['to_inc'], source_head_cid=cut.head_cid, original_deadline_unix_ms=expiry)
                _closing(fleet, cut, budget)
                signed = envelope.sign(P.REQUEST, P.RETIRE.encode(value), fleet.learner.identity.seed)
                fleet.journal.db.execute('INSERT INTO trainer_native_retirement VALUES (?,?,?)',
                    (key, cbor.f64be(end), signed))
            else:
                end, signed = cbor.from_f64be(old[0]), old[1]
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            value = P.verify_request(signed, cut)
            require((value['block'], value['attempt_id'], value['state_digest'],
                value['observer_pid'], value['observer_inc']) ==
                (x['block'], x['attempt_id'], x['state_digest'], x['to_pid'], x['to_inc']), D.PAYLOAD_FORK)
        result = dict(request=signed, original_deadline=cbor.f64be(end), source_head_cid=cut.head_cid)
    else:
        signed_request = body['request']
        original = P.verify_request(signed_request, cut)
        require((original['observer_pid'], original['observer_inc']) ==
            (fleet.learner.pid, fleet.learner.inc), D.REFUSED_ROLE)
        observation, x = P.completion(cut, original['order'])
        revoke = verify_departure(cut, observation)
        key = ids.sha256(signed_request)
        with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
            fleet.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_native_departure_proof '
                '(identity BLOB PRIMARY KEY, signed BLOB NOT NULL)')
            old = fleet.journal.db.execute('SELECT signed FROM trainer_native_departure_proof WHERE identity=?', (key,)).fetchone()
            if old is None:
                value = dict(v=1, **cut.binding, participant_id=original['participant_id'],
                    incarnation=original['incarnation'], observer_pid=fleet.learner.pid,
                    observer_inc=fleet.learner.inc, request=signed_request, revoke_id=revoke,
                    source_head_cid=cut.head_cid, observed_unix_ms=time.time_ns()//1_000_000,
                    original_deadline_unix_ms=original['original_deadline_unix_ms'])
                signed = envelope.sign(P.CERTIFICATE, P.PROOF.encode(value), fleet.learner.identity.seed)
                P.verify_proof(signed, cut)
                _closing(fleet, cut, budget)
                fleet.journal.db.execute('INSERT INTO trainer_native_departure_proof VALUES (?,?)', (key, signed))
            else:
                signed = old[0]
                P.verify_proof(signed, cut)
        result = dict(proof=signed, source_head_cid=cut.head_cid)
    _closing(fleet, cut, budget)
    return result
