"""Installed step-zero verifier work on the original rank MAC and E Ack path."""
import time

from mesh.control import schema as S, txn as T
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.control.services.native_initial_verifier import selection
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_initial_publish import CutRecords
from mesh.runtime.fleet_native_window import qualified_owner, reader_for
from mesh.runtime.fleet_proofs import candidate_preimage
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_first_proof import inputs
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def request(fleet, op, body, *, deadline, cancel):
    signing = op == 'NativeFirstProofSign'
    require((signing or op == 'NativeFirstProofWork') and type(body) is dict and
        set(body) == ({'block'} if signing else set()), D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    learner = fleet.learner
    require(learner.run_object.get('native_initialization', {}).get('v') == 3, D.REFUSED_POLICY)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    initial = NativeInitialization.from_cut(fleet, cut)
    require(cut.policy().value['run_status'] in ('OPENING', 'GENESIS'), D.REFUSED_STATE)
    subject = learner.pid, learner.inc
    member = cut.current_participant(learner.pid).value
    require(member['node_pubkey'] == learner.identity.node_pubkey and
        ids.participant_id(member['node_pubkey']) == learner.pid and
        member['incarnation'] == learner.inc and not member.get('pending_revoke_id'), D.REFUSED_AUTH)
    if not signing:
        ready = True
        work = None
        for block, owner in initial.owners.items():
            budget.check()
            mine = subject == (owner['participant_id'], owner['incarnation'])
            verifier, _, _ = selection(initial, block)
            assigned = subject == (verifier['participant_id'], verifier['incarnation'])
            if not mine and not assigned:continue
            original = CutRecords(cut, block)
            if original.get(f'verifier/{block}') is None:
                ready = False
                if assigned and work is None and original.get(f'proof-assignment/{block}') is not None:
                    work = block
        result = dict(ready=ready, block=work, head=cut.head_cid, run_cid=initial.run_cid, pubkey=member['node_pubkey'])
    else:
        block = body['block']
        verifier, _, _ = selection(initial, block)
        require(subject == (verifier['participant_id'], verifier['incarnation']), D.REFUSED_ROLE)
        original = CutRecords(cut, block)
        require(qualified_owner(reader_for(fleet, cut)), D.REFUSED_CAPACITY)
        i = inputs(initial, original, block, member['node_pubkey'])
        preimage = candidate_preimage(i)
        start = S.NATIVE_INITIAL_PARENT.decode(i.parent_bytes)['assigned_unix_ms']
        end = start + initial.run['timing']['T_ready']
        def current():
            learner._check()
            cut._participant_fences()
            cut._check_current()
            require(start <= time.time_ns()//1_000_000 < end, D.REFUSED_DEADLINE)
            budget.check()
        with budget.locked(fleet.journal.lock):
            current()
            db = fleet.journal.db
            db.execute('CREATE TABLE IF NOT EXISTS native_first_verifier '
                '(block INTEGER PRIMARY KEY, run BLOB NOT NULL, signed BLOB NOT NULL)')
            saved = db.execute('SELECT run,signed FROM native_first_verifier WHERE block=?', (block,)).fetchone()
            if saved is None:
                signed = envelope.sign('candidate-preimage', preimage, learner.identity.seed)
                current()
                db.execute('INSERT INTO native_first_verifier VALUES (?,?,?)', (block, initial.run_cid, signed))
            else:
                require(saved[0] == initial.run_cid, D.WRONG_RUN)
                signed = saved[1]
            require(envelope.verify('candidate-preimage', signed, member['node_pubkey']).body_bytes ==
                preimage, D.PAYLOAD_FORK)
            current()
        result = dict(kind='native-first-proof', block=block, signed=signed)
    cut._participant_fences()
    cut._check_current()
    learner._check()
    budget.check()
    return result


def serve(bootstrap):
    """Resume any original verifier Ack before allocating work for another block."""
    from mesh.runtime.fleet_native_job_transport import send_original
    fleet = bootstrap.fleet
    run = bootstrap.inputs.run_object
    end = bootstrap._end
    budget = ReadBudget(end, fleet.client.endpoint.cancel)
    last = None
    while True:
        budget.check()
        work = bootstrap.request('NativeFirstProofWork', {})
        require(type(work) is dict and set(work) == {'ready', 'block', 'head', 'run_cid', 'pubkey'} and
            type(work['pubkey']) is bytes and len(work['pubkey']) == 32 and
            ids.participant_id(work['pubkey']) == fleet.client.context['participant_id'] and
            type(work['ready']) is bool and ids.is_cid(work['head']) and ids.is_cid(work['run_cid']) and
            (work['block'] is None or type(work['block']) is int and 0 <= work['block'] < 128),
            D.REFUSED_BINDING)
        retained = []
        for item in fleet.pending():
            if (item['service'], item['method']) == ('DynPublication', 'Ack'):
                body = cbor.decode(item['raw'])
                if body.get('kind') == 'native-first-proof':
                    retained.append((item, body))
        require(len(retained) <= 1, D.UNKNOWN_COMMIT)
        if retained:
            pending, body = retained[0]
            require(cbor.from_f64be(pending['deadline']) <= end, D.REFUSED_DEADLINE)
        else:
            if work['ready']:
                require(work['block'] is None, D.REFUSED_BINDING)
                return
            if work['block'] is None or (work['head'], work['block']) == last:
                budget.cancel.wait(min(.05, max(0, end-time.monotonic())))
                continue
            body = bootstrap.request('NativeFirstProofSign', dict(block=work['block']))
            require(type(body) is dict and set(body) == {'kind', 'block', 'signed'} and
                body['kind'] == 'native-first-proof' and body['block'] == work['block'], D.REFUSED_BINDING)
            last = work['head'], work['block']
            pending = fleet.prepare('DynPublication', 'Ack', body, deadline=min(end,
                time.monotonic()+run['limits']['rpc_submit_deadline_ms']/1000))
        require(type(body) is dict and set(body) == {'kind', 'block', 'signed'} and
            body['kind'] == 'native-first-proof' and type(body['block']) is int and 0 <= body['block'] < 128,
            D.REFUSED_BINDING)
        signed = S.CANDIDATE_PREIMAGE.decode(envelope.verify('candidate-preimage', body['signed'],
            work['pubkey'], max_size=S.CONTROL_BYTES).body_bytes)
        require(S.binding_of(signed) == S.binding_of(fleet.client.context) and
            (signed['kind'], signed['object_id'], signed['term']) == ('fold', str(body['block']), 1),
            D.REFUSED_BINDING)
        reply = send_original(fleet, pending, peer=None)
        require(reply['status'] == int(D.OK), D(reply['status']))
        answer = cbor.decode(reply['body'])
        require(type(answer) is dict and set(answer) == {'receipt', 'revision'} and
            type(answer['revision']) is int and answer['revision'] > 0, D.REFUSED_RECEIPT)
        r = S.OPERATION_RECEIPT.validate(answer['receipt'])
        # Opening's authenticated run CID is in the original first parent and
        # thus bound by the independently reconstructed signed result. Compare
        # the actual receipt with that original operation before retirement.
        from mesh.runtime.native_first_proof import rows
        keys = rows(body['block'])
        require(S.binding_of(r) == S.binding_of(signed) == S.binding_of(fleet.client.context)
            and r['result'] == 'OK' and r['term'] > 0
            and r['q'] == T.q_key('native-first-proof', work['run_cid'].hex(), body['block'])
            and r['payload_hash'] == T.payload_hash(dict(block=body['block'], signed=body['signed']))
            and {keys.proof, keys.evidence, keys.filtered_set, keys.consumed_vector, keys.cut}
                <= set(r['affected_keys'])
            and r['decision_digest'] == T.payload_hash({k:r[k] for k in ('q','payload_hash','result','affected_keys')}),
            D.REFUSED_RECEIPT)
        budget.check()
        fleet.retire(pending)
