"""Sign the independently replayed successor through the assigned participant's rank channel."""
import time

from mesh.control import schema as S
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.control.services.native_initial_verifier import faa_selection
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_faa_verifier import ServiceRows
from mesh.runtime.fleet_native_job_transport import _store
from mesh.runtime.fleet_native_window import qualified_owner, reader_for
from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_assignment import role_members
from mesh.runtime.native_faa_round_assignment import issued, next_version
from mesh.runtime.native_faa_round_replay import candidate, replay
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeFaaRoundSign'


def sign(fleet, body, *, deadline, cancel):
    require(type(body) is dict and set(body) == {'name', 'head_cid', 'state_cid'} and body['name'] in S.FAA_NAMES
            and ids.is_cid(body['head_cid']) and ids.is_cid(body['state_cid']), D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    learner = fleet.learner
    learner._check()
    require(fleet.journal.same_boot and cancel is not None, D.UNKNOWN_COMMIT)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(cut.head_cid == body['head_cid'], D.HEAD_BELOW_FLOOR)
    reply, _ = _sign(fleet, cut, body['name'], budget, expected=body['state_cid'])
    return reply


def _sign(fleet, cut, name, budget, *, expected=None):
    learner = fleet.learner
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    initial = NativeInitialization.from_cut(fleet, cut)
    parent = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
    version = next_version(initial.run, name, parent.raw)
    verifier, _, _ = faa_selection(initial, name, sequence=version)
    require((learner.pid, learner.inc) == (verifier['participant_id'], verifier['incarnation']), D.REFUSED_ROLE)
    services = ServiceRows(cut)
    assignment, context = issued(services, initial, name, parent.raw)
    members, _ = role_members(initial, services, S.ASSIGNMENT_EVIDENCE.decode(assignment),
                              S.ASSIGNMENT_CUT.decode(context))
    pub = learner.identity.node_pubkey
    require(cut.current_participant(learner.pid).value == members['verifier'] and
            pub == members['verifier']['node_pubkey'] and qualified_owner(reader_for(fleet, cut)), D.REFUSED_AUTH)
    measured = replay(cut, name)
    if expected is not None:
        require(ids.cid(measured.state) == expected, D.REFUSED_DIGEST)
    inputs = candidate(initial, services, measured, name=name, verifier_key=pub)
    raw = candidate_preimage(inputs)
    def current():
        learner._check()
        cut._participant_fences()
        cut._check_current()
        budget.check()
        require(time.time_ns()//1_000_000 < measured.expiry_ms, D.REFUSED_DEADLINE)
    def produce():
        current()
        return dict(signed=envelope.sign('candidate-preimage', raw, learner.identity.seed))
    current()
    key = cbor.encode([initial.run_cid, name, version, version + 1])
    reply = _store(fleet, 'native_faa_round_signature', key, raw, produce, budget=budget)
    verify_candidate_signature(raw, reply['signed'], inputs=inputs)
    current()
    return reply, measured.expiry_ms


def work(fleet, body, *, deadline, cancel):
    from mesh.control import txn as T
    from mesh.control.native_faa_paging import accepted_work, round_history
    from mesh.runtime import native_faa_round_proof as proof
    from mesh.runtime.native_faa_round_assignment import keys
    require(type(body) is dict and (not body or (set(body) == {'name','signed'} and body['name'] in S.FAA_NAMES
            and type(body['signed']) is bytes and len(body['signed']) <= S.CONTROL_BYTES)), D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    learner = fleet.learner
    learner._check()
    require(cancel is not None and fleet.journal.same_boot and accepted_work(learner.run_object), D.REFUSED_POLICY)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    cut._participant_fences()
    services = ServiceRows(cut)
    for name in ([body['name']] if body else sorted(S.FAA_NAMES)):
        if body:
            version = proof.signed_version(cut._run, name, body['signed'])
        else:
            parent = services.get('faa/'+name)
            if parent is None:
                continue
            if S.FAA_RECORD_V2.decode(parent.value)['version'] and not round_history(cut._run):
                continue
            version = next_version(cut._run, name, parent.value)
        assignment = services.decoded(keys(name, version)[0], S.ASSIGNMENT_EVIDENCE)
        if assignment is None or (assignment['verifier_pid'], assignment['verifier_inc']) != (learner.pid, learner.inc):
            continue
        q = T.q_key(proof.KIND, name, version)
        stored = services.decoded('op/'+q, S.OPERATION_RECEIPT)
        if stored is not None:
            if body:
                accepted = proof.receipt(cut._run, name, body['signed'], stored)
                cut._participant_fences()
                cut._check_current()
                return dict(work=dict(receipt=accepted))
            continue
        if body:
            parent = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
            require(next_version(cut._run, name, parent.raw) == version, D.REFUSED_PREDECESSOR)
        signed, expires = _sign(fleet, cut, name, budget)
        if body:
            require(body['signed'] == signed['signed'], D.PAYLOAD_FORK)
        return dict(work=dict(name=name, signed=signed['signed'], expiry_unix_ms=expires))
    require(not body, D.UNKNOWN_COMMIT)
    cut._check_current()
    return dict(work={})


def poll(fleet):
    from mesh.runtime import native_faa_round_proof as proof
    from mesh.runtime.fleet_native_job_transport import send_original
    originals = []
    for handle in fleet.pending():
        if (handle['service'], handle['method']) == ('DynPublication','Ack'):
            value = cbor.decode(handle['raw'])
            if value.get('kind') == proof.KIND:
                originals.append((handle, value))
    require(len(originals) <= 1, D.UNKNOWN_COMMIT)
    handle, original = originals[0] if originals else (None, None)
    body = {} if original is None else {k:original[k] for k in ('name','signed')}
    result = fleet.client.request('NativeFaaRoundWork', body)['work']
    if not result:
        require(handle is None, D.UNKNOWN_COMMIT)
        return False
    if 'receipt' in result:
        require(handle is not None, D.UNKNOWN_COMMIT)
        proof.receipt(fleet.run, body['name'], body['signed'], result['receipt'])
        fleet.retire(handle)
        return True
    require(set(result) == {'name','signed','expiry_unix_ms'}, D.REFUSED_BINDING)
    request = dict(kind=proof.KIND, name=result['name'], signed=result['signed'])
    remaining = (result['expiry_unix_ms']-time.time_ns()//1_000_000)/1000
    end = time.monotonic() + min(remaining, fleet.run['limits']['rpc_submit_deadline_ms']/1000)
    budget = ReadBudget(end, fleet.client.endpoint.cancel)
    budget.check()
    if handle is None:
        handle = fleet.prepare('DynPublication', 'Ack', request, deadline=end)
    else:
        require(original == request, D.PAYLOAD_FORK)
    reply = send_original(fleet, handle, peer=None)
    require(reply['status'] == int(D.OK), D(reply['status']))
    ack = cbor.decode(reply['body'])
    require(type(ack) is dict and set(ack) == {'revision','receipt'} and type(ack['revision']) is int
            and ack['revision'] > 0, D.REFUSED_RECEIPT)
    proof.receipt(fleet.run, request['name'], request['signed'], ack['receipt'])
    budget.check()
    return True
