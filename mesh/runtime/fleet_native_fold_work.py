"""Installed owner and verifier turns for the first scheduled native fold."""
from pathlib import Path
import os
import time

from mesh.control import native_replay_job as J, native_training_source as N, schema as S
from mesh.control.native_checkpoint_source import source as checkpoint_source
from mesh.control.native_fold_round import is_scheduled_update
from mesh.control.services import native_trained_verifier as trained
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.control.services.native_initial_verifier import selection
from mesh.runtime import native_fold_observation_store as O, native_fold_packet as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_initial_publish import CutRecords
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

OPERATION = 'NativeFoldPacketWork'


def selected_checkpoint(cut, initial, block):
    """Select the actual completed G step with its T58 import at the owner home."""
    owner = initial.owners[block]
    pid, inc = owner['participant_id'], owner['incarnation']
    grants = {k:v for (d,p,k),v in cut._rows.items() if (d,p) == ('grants','0')}
    domain = cut._home(block)
    matches = []
    for (d,p,k), raw in cut._rows.items():
        if (d,p) != ('ownership',domain) or not k.startswith(N.PREFIX):
            continue
        value = N.SOURCE.decode(raw)
        if (value['participant_id'],value['incarnation']) != (pid,inc):
            continue
        seq = value['sequence']
        require(k == N.key_for(pid,inc,seq), D.REFUSED_BINDING)
        checkpoint, measured = checkpoint_source(grants, initial.run, participant_id=pid, incarnation=inc, sequence=seq)
        if is_scheduled_update(initial.run, measured):
            matches.append((P.original(checkpoint),seq))
    require(len(matches) <= 1, D.PAYLOAD_FORK)
    return matches[0] if matches else None


def request(fleet, body, *, deadline, cancel):
    require(type(body) is dict and set(body) in (set(), {'block'}), D.REFUSED_BINDING)
    if 'block' in body:
        require(type(body['block']) is int and 0 <= body['block'] < 128, D.REFUSED_BINDING)
    learner = fleet.learner
    run = learner.run_object
    require(run.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run
            and fleet.journal.same_boot, D.REFUSED_POLICY)
    budget = ReadBudget(deadline, cancel)
    learner._check()
    cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(cut._run == run, D.WRONG_RUN)
    cut._participant_fences()
    subject = learner.pid, learner.inc
    member = cut.current_participant(learner.pid).value
    require(member['incarnation'] == learner.inc and member['node_pubkey'] == learner.identity.node_pubkey,
            D.REFUSED_AUTH)
    initial = None
    work = {}
    for (domain,home,key), raw in sorted(cut._rows.items()):
        if (domain,home) != ('ownership','0') or not key.startswith('proof-trained-assignment/'):
            continue
        a = S.ASSIGNMENT_EVIDENCE.decode(raw)
        mine = subject == (a['owner_pid'],a['owner_inc'])
        if not mine and subject != (a['verifier_pid'],a['verifier_inc']):
            continue
        if initial is None:
            initial = NativeInitialization.from_cut(fleet, cut)
        block = int(a['object_id'])
        if 'block' in body and body['block'] != block:
            continue
        require(key == trained.keys(initial.run_cid,block)[0], D.REFUSED_BINDING)
        rows = CutRecords(cut,block)
        packet, _ = P.keys(initial.run_cid,block)
        observed, ik, parent, receipt_key = O.keys(initial.run_cid,block)
        # A lost sender reply can be reconciled against the original accepted
        # receipt even if a later head has already consumed this round.
        if (mine and rows.get(packet) is not None) or (not mine and rows.get(observed) is not None):
            if 'block' not in body:
                continue
            if mine:
                value = cbor.decode(rows.get(packet).value)
                signed_receipt = P.receipt(run,initial.run_cid,rows,value)
                work = dict(kind='delivered',value=value,receipt=signed_receipt)
            else:
                require(rows.get(ik) is not None and rows.get(parent) is not None, D.REFUSED_RECEIPT)
                query, _ = O.original(rows.get(ik).value)
                signed = rows.get(observed).value
                O.receipt(run,initial.run_cid,rows,block,query,signed,rows.get(parent).value)
                work = dict(kind='observed',request=query,signed=signed,receipt=rows.decoded(receipt_key, S.OPERATION_RECEIPT))
            break
        if not mine and rows.get(packet) is None:
            continue
        head = cut.head(block)
        require(cut.policy().value['run_status'] == 'TRAINING' and
                (head.value['term'],head.value['fold_seq']) == (1,1), D.REFUSED_PREDECESSOR)
        verifier, assignment, context = selection(initial,block,sequence=2)
        trained.receipt(rows,initial,block,head.raw,assignment,context)
        if mine:
            checkpoint = selected_checkpoint(cut,initial,block)
            if checkpoint is None:
                continue
            original, sequence = checkpoint
            work = dict(kind='capture',block=block,original=original,sequence=sequence,parent=head.raw)
        else:
            combined = [dict(domain=d,partition=p,k=k,row=v) for (d,p,k),v in cut._rows.items()]
            query = P.validate_source(dict(domain='ownership',partition='0',k=packet,row=rows.get(packet).value),
                                      run,combined)
            require(cbor.decode(rows.get(packet).value)['parent_cid'] == ids.cid(head.raw), D.REFUSED_PREDECESSOR)
            peers = cut.relay_set()['entries']
            require(peers, D.NOT_IN_RELAY_SET)
            original = query['original']
            work = dict(kind='verify',request=query,peer=peers[0]['peer_id'],
                        relay_candidates=[row['peer_id'] for row in peers])
        job = J.job(envelope.open_envelope(original['job'])['_body'], run)
        require((job['worker_pid'],job['worker_inc']) == (verifier['participant_id'],verifier['incarnation']),
                D.REFUSED_ROLE)
        work['expiry_unix_ms'] = job['expiry_unix_ms']
        require(time.time_ns()//1_000_000 < work['expiry_unix_ms'], D.REFUSED_DEADLINE)
        break
    cut._participant_fences()
    cut._check_current()
    learner._check()
    budget.check()
    return dict(work=work)


def capture(fleet, execution, work, budget):
    from mesh.runtime import fleet_state_pages as pages
    from mesh.runtime.fleet_native_checkpoint_source import RankCheckpointSource
    from mesh.runtime.native_trained_fold import _contribution
    from mesh.runtime.fleet_provider import NativeExecution, RankFleetProvider
    # Capture and preparation share the installed training/owner exclusion.
    require(type(fleet) is RankFleetProvider and type(execution) is NativeExecution
            and execution.inputs.run_object == fleet.run and
            (execution.inputs.participant_id,execution.inputs.incarnation) ==
            (fleet.client.context['participant_id'],fleet.client.context['incarnation']), D.REFUSED_BINDING)
    block, sequence = work['block'], work['sequence']
    with budget.locked(execution._operations), budget.locked(execution._lock):
        execution._check()
        before = execution.capture_block(block,head_bytes=work['parent'])
        checkpoint = RankCheckpointSource(fleet.client,fleet.run,sequence,deadline=budget.deadline)
        require(P.original(checkpoint.value) == work['original'], D.REFUSED_PREDECESSOR)
        model, objects = pages.prepare(before.to_bytes(),run_object=fleet.run,block=block,term=1,fold_seq=1)
        from mesh.runtime.fleet_native_pages import stage_fold_pages
        stage_fold_pages(fleet, model, objects, budget)
        saved = _contribution(fleet,dict(block=block,sequence=sequence),model,before,checkpoint,budget)
        require(saved['checkpoint_cid'] == checkpoint.cid and saved['state_digest'] == before.state_digest
                and saved['original_expiry_unix_ms'] == work['expiry_unix_ms'], D.REFUSED_DIGEST)
        from mesh.runtime.native_productive_observation import observe
        observe(execution._numerical, checkpoint, packet=saved['signed'], parent=ids.cid(work['parent']),
                owner_digest=before.state_digest, deadline=budget.deadline)
        checkpoint.recheck()
        execution._check()
        return dict(v=3,kind='native-trained-set',block=block,packet=saved['signed'],original=work['original'])


def poll(fleet, execution):
    from mesh.runtime.fleet_native_fold_observation import RECORD, publish
    from mesh.runtime.fleet_native_fold_source import RankNativeFoldSource
    pending = []
    for handle in fleet.pending():
        if (handle['service'],handle['method']) == ('DynPublication','Ack'):
            body = cbor.decode(handle['raw'])
            if body.get('kind') in (P.KIND,RECORD):
                pending.append((handle,body))
    require(len(pending) <= 1, D.UNKNOWN_COMMIT)
    handle, operation = pending[0] if pending else (None,None)
    selection = {} if operation is None else dict(block=operation['request']['block'])
    work = fleet.client.request(OPERATION,selection)['work']
    if not work:
        require(not pending,D.UNKNOWN_COMMIT)
        return False
    if work['kind'] == 'delivered':
        require(operation is not None and operation['kind'] == P.KIND, D.UNKNOWN_COMMIT)
        value, query = work['value'], operation['request']
        require((value['block'],value['job_cid'],value['packet']) ==
                (query['block'],ids.cid(query['original']['job']),query['packet']), D.PAYLOAD_FORK)
        fleet.retire(handle)
        return True
    if work['kind'] == 'observed':
        require(operation == dict(kind=RECORD,request=work['request'],signed=work['signed']), D.PAYLOAD_FORK)
        query = operation['request']
        job = J.job(envelope.open_envelope(query['original']['job'])['_body'], fleet.run)
        O.verify_receipt(fleet.run, job['run_object_cid'], query['block'], query, operation['signed'], work['receipt'])
        fleet.retire(handle)
        return True
    end = time.monotonic() + (work['expiry_unix_ms']-time.time_ns()//1_000_000)/1000
    budget = ReadBudget(end,fleet.client.endpoint.cancel)
    budget.check()
    if work['kind'] == 'verify':
        query = work['request']
        require(not pending or operation['kind'] == RECORD and operation['request'] == query, D.UNKNOWN_COMMIT)
        source = RankNativeFoldSource(fleet,query['original'],block=query['block'],packet=query['packet'],
            deadline=end,peer=work['peer'],relay_candidates=tuple(work.get('relay_candidates', [work['peer']])))
        scratch = os.environ.get('FIN_TMP')
        require(bool(scratch), D.REFUSED_POLICY)
        publish(source,scratch=Path(scratch)/fleet.client.context['participant_id']/str(fleet.client.context['incarnation']))
        return True
    require(work['kind'] == 'capture', D.REFUSED_BINDING)
    if not pending:
        query = capture(fleet,execution,work,budget)
    else:
        query = operation['request']
        require(operation['kind'] == P.KIND, D.UNKNOWN_COMMIT)
    return deliver(fleet, query, work, budget, handle=handle)


def deliver(fleet, query, work, budget, *, handle=None):
    """Submit the captured packet on its original allocation and verify the elected receipt."""
    from mesh.control import txn as T
    from mesh.runtime.fleet_native_job_transport import send_original
    budget.check()
    require(work['kind'] == 'capture' and (query['block'], query['original']) ==
            (work['block'], work['original']), D.UNKNOWN_COMMIT)
    if handle is None:
        operation = dict(kind=P.KIND, request=query)
        handle = fleet.prepare('DynPublication', 'Ack', operation, deadline=min(budget.deadline,
            time.monotonic()+fleet.run['limits']['rpc_submit_deadline_ms']/1000))
    else:
        require((handle['service'], handle['method'], handle['raw']) ==
                ('DynPublication', 'Ack', cbor.encode(dict(kind=P.KIND, request=query))), D.PAYLOAD_FORK)
    reply = send_original(fleet,handle,peer=None)
    require(reply['status'] == int(D.OK), D(reply['status']))
    answer = cbor.decode(reply['body'])
    require(type(answer) is dict and set(answer) == {'revision','receipt'} and type(answer['revision']) is int
            and answer['revision'] > 0, D.REFUSED_RECEIPT)
    receipt = S.OPERATION_RECEIPT.validate(answer['receipt'])
    job = J.job(envelope.open_envelope(query['original']['job'])['_body'],fleet.run)
    pk, rk = P.keys(job['run_object_cid'],query['block'])
    require(S.binding_of(receipt) == S.binding_of(fleet.run) and receipt['q'] == rk[3:] and receipt['result'] == 'OK'
            and pk in receipt['affected_keys'] and receipt['payload_hash'] == T.payload_hash(P.delivery(query,work['parent']))
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q','result','payload_hash','affected_keys')}), D.REFUSED_RECEIPT)
    # Keep the original handle until its receipt is in the accepted control head.
    budget.check()
    return True
