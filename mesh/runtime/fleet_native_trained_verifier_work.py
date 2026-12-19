"""Advance the elected verifier's retained observation to W6 on an ordinary rank turn."""
import time

from mesh.control import native_replay_job as J, schema as S, txn as T
from mesh.runtime import native_fold_observation_store as O, native_trained_w6 as W
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_initial_publish import CutRecords
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeTrainedProofWork'


def work(fleet, body, *, deadline, cancel):
    from mesh.control.services.native_initial_ownership import NativeInitialization
    from mesh.control.services.native_initial_verifier import selection
    require(type(body) is dict and set(body) in (set(), {'block'}), D.REFUSED_BINDING)
    if 'block' in body:
        require(type(body['block']) is int and 0 <= body['block'] < 128, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    learner = fleet.learner
    learner._check()
    run = learner.run_object
    require(run.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run
            and fleet.journal.same_boot, D.REFUSED_POLICY)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(cut._run == run, D.WRONG_RUN)
    cut._participant_fences()
    candidates = []
    for (domain, partition, key), raw in cut._rows.items():
        if (domain, partition) == ('ownership', '0') and key.startswith('proof-trained-observation/'):
            from mesh.runtime.fleet_native_fold_observation import RECORD, MAX_RECORD
            require(len(raw) <= MAX_RECORD, D.REFUSED_LIMIT)
            value = envelope.open_envelope(raw)['_body']
            if (value['verifier_pid'], value['verifier_inc']) == (learner.pid, learner.inc):
                candidates.append((value['block'], key, raw))
    initial = NativeInitialization.from_cut(fleet, cut) if candidates else None
    for block, key, raw in sorted(candidates):
        if 'block' in body and body['block'] != block:
            continue
        ak, ik, _, _ = O.keys(initial.run_cid, block)
        require(ak == key, D.REFUSED_BINDING)
        selected, _, _ = selection(initial, block, sequence=2)
        require((selected['participant_id'], selected['incarnation']) == (learner.pid, learner.inc), D.REFUSED_ROLE)
        observed = envelope.verify(RECORD, raw, learner.identity.node_pubkey, max_size=MAX_RECORD).body
        records = CutRecords(cut, block)
        r = W.rows(initial, block)
        model_key, receipt_key = W.keys(initial, block)[-2:]
        if records.get(receipt_key) is not None:
            if 'block' not in body:
                continue
            signed, model = records.get(r.proof), records.get(model_key)
            require(signed is not None and model is not None, D.REFUSED_RECEIPT)
            receipt = W.receipt(initial, records, block, model.value, signed.value)
            cut._participant_fences()
            cut._check_current()
            return dict(work=dict(block=block, signed=signed.value, model=model.value, receipt=receipt))
        require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
        require(records.get(ik) is not None, D.REFUSED_RECEIPT)
        query, _ = O.original(records.get(ik).value)
        job = J.job(envelope.open_envelope(query['original']['job'])['_body'], run)
        require(job['expiry_unix_ms'] == observed['expiry_unix_ms'] and
                time.time_ns()//1_000_000 < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
        if 'block' not in body:
            from mesh.runtime.fleet_native_fold_observation import retained_model
            from mesh.runtime.fleet_native_fold_query import fetch
            model = retained_model(fleet, ids.cid(cbor.encode([initial.run_cid, block, 1, 2])), budget)
            require(model is not None, D.REFUSED_RECEIPT)
            def availability(value):
                require(type(value) is dict and set(value) == {'ready', 'model_cid'}
                        and type(value['ready']) is bool and value['model_cid'] == ids.cid(model), D.REFUSED_DIGEST)
                return value['ready']
            # An owner can still be uploading when the observation becomes
            # visible. A pure read spends no mutation handle or submit deadline.
            ready = fetch(fleet.owner.transport, dict(kind=W.PAGE_QUERY, block=block, model=model),
                          peer=None, budget=budget, parse=availability)
            cut._participant_fences()
            cut._check_current()
            if not ready:
                continue
        cut._participant_fences()
        cut._check_current()
        return dict(work=dict(block=block, expiry_unix_ms=job['expiry_unix_ms']))
    require('block' not in body, D.UNKNOWN_COMMIT)
    cut._check_current()
    budget.check()
    return dict(work={})


def poll(fleet):
    """Recover the original send, retiring only its matching accepted W6 receipt."""
    handles = []
    for row in fleet.pending():
        if (row['service'], row['method']) == ('DynPublication', 'Ack'):
            parsed = cbor.decode(row['raw'])
            if parsed.get('kind') == W.KIND:
                handles.append((row, parsed))
    require(len(handles) <= 1, D.UNKNOWN_COMMIT)
    handle, original = handles[0] if handles else (None, None)
    work = fleet.client.request(OPERATION, {} if original is None else dict(block=original['block']))['work']
    require(type(work) is dict, D.REFUSED_BINDING)
    if not work:
        require(original is None, D.UNKNOWN_COMMIT)
        return False
    block = work['block']
    if 'receipt' in work:
        require(original is not None and original == dict(kind=W.KIND, block=block, model=work['model'],
                signed=work['signed']) and work['receipt']['payload_hash'] ==
                T.payload_hash({k:original[k] for k in ('block','model','signed')}), D.PAYLOAD_FORK)
        fleet.retire(handle)
        return True
    require(set(work) == {'block','expiry_unix_ms'}, D.REFUSED_BINDING)
    end = time.monotonic() + (work['expiry_unix_ms']-time.time_ns()//1_000_000)/1000
    budget = ReadBudget(end, fleet.client.endpoint.cancel)
    budget.check()
    if handle is None:
        from mesh.runtime.fleet_native_trained_proof import OPERATION as SIGN
        result = fleet.client.request(SIGN, dict(block=block), deadline=min(end,
            time.monotonic()+fleet.run['limits']['rpc_query_deadline_ms']/1000))
        require(type(result) is dict and set(result) == {'signed','model'}, D.REFUSED_RECEIPT)
        original = dict(kind=W.KIND, block=block, **result)
        handle = fleet.prepare('DynPublication', 'Ack', original, deadline=min(end,
            time.monotonic()+fleet.run['limits']['rpc_submit_deadline_ms']/1000))
    from mesh.runtime.fleet_native_job_transport import send_original
    reply = send_original(fleet, handle, peer=None)
    require(reply['status'] == int(D.OK), D(reply['status']))
    answer = cbor.decode(reply['body'])
    require(type(answer) is dict and set(answer) == {'receipt','revision'} and
            type(answer['revision']) is int and answer['revision'] > 0, D.REFUSED_RECEIPT)
    receipt = S.OPERATION_RECEIPT.validate(answer['receipt'])
    require(S.binding_of(receipt) == S.binding_of(fleet.run) and receipt['result'] == 'OK' and
            receipt['payload_hash'] == T.payload_hash({k:original[k] for k in ('block','model','signed')}) and
            receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q','result','payload_hash','affected_keys')}), D.REFUSED_RECEIPT)
    budget.check()
    return True
