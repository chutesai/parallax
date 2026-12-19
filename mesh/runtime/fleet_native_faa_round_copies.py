"""Drive one original two-peer successor copy and its elected receipt import across rank restarts."""
import time

from mesh.control import schema as S, txn as T
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.control.services.native_initial_verifier import faa_selection
from mesh.runtime import native_faa_round_staging as staging
from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET, faa_receipt_set
from mesh.runtime.fleet_native_faa_verifier import ServiceRows
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_round_assignment import issued
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

COPY = 'native-faa-round-copy'
IMPORT = 'native-faa-round-import'


def work(fleet, body, *, deadline, cancel):
    from mesh.control.native_faa_paging import productive_version, round_history
    from mesh.runtime.native_faa_round_import import decision
    from mesh.runtime.fleet_faa_read import verify_commitments
    from mesh.runtime.fleet_native_window import reader_for, qualified_owner
    from mesh.runtime.native_faa_assignment import role_members
    require(type(body) is dict and (not body or set(body) in ({'name'}, {'name', 'metadata'})
            and body['name'] in S.FAA_NAMES),
            D.REFUSED_BINDING)
    learner = fleet.learner
    learner._check()
    require(fleet.journal.same_boot and cancel is not None, D.UNKNOWN_COMMIT)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    cut._participant_fences()
    services = ServiceRows(cut)
    for name in ([body['name']] if body else sorted(S.FAA_NAMES)):
        if 'metadata' in body:
            raw = body['metadata']
            require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
            metadata = S.FAA_STATE_METADATA.validate(envelope.open_envelope(raw)['_body'])
            require(S.binding_of(metadata) == cut.binding and metadata['name'] == name, D.REFUSED_BINDING)
            version = productive_version(cut._run, metadata['version'])
        elif body:
            # A recovered legacy name-only request always addressed version one.
            version = 1
        else:
            current = services.decoded('faa/'+name, S.FAA_RECORD_V2)
            if current is None or current['version'] > 0 and not round_history(cut._run):
                continue
            version = current['version'] + 1
        stage = services.decoded(staging.key(name, version), staging.STAGED)
        if stage is None:
            continue
        require('metadata' not in body or body['metadata'] == stage['metadata'], D.PAYLOAD_FORK)
        sq = T.q_key('native-faa-round-stage', name, version)
        operation = services.decoded('op/'+sq, S.OPERATION_RECEIPT)
        require(operation is not None, D.REFUSED_RECEIPT)
        record = staging.accepted(cut._run, stage, operation)
        require(record['version'] == version, D.REFUSED_PREDECESSOR)
        expected = {f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields}
        require(envelope.verify('faa-state', stage['metadata'], learner.session.anchors.control_pubkey).body == expected,
                D.REFUSED_DIGEST)
        initial = NativeInitialization.from_cut(fleet, cut)
        _, assigned, _ = faa_selection(initial, name, sequence=version)
        selected = S.ASSIGNMENT_EVIDENCE.decode(assigned)
        subject = learner.pid, learner.inc
        if subject != (selected['owner_pid'],selected['owner_inc']):
            continue
        copy_key = f'receipt/faa/{name}/{version}'
        copies = services.get(copy_key)
        if copies is not None:
            verify_commitments(cut, record)
            pair = RECEIPT_SET.decode(copies.value)
            q, digest = decision(name, stage['metadata'], copies.value, subject)
            op = services.decoded('op/'+q, S.OPERATION_RECEIPT)
            require(op is not None and op['payload_hash'] == digest and op['q'] == q and op['result'] == 'OK'
                    and S.binding_of(op) == cut.binding and copy_key in op['affected_keys']
                    and op['decision_digest'] == T.payload_hash({k:op[k] for k in
                        ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
            if body:
                cut._check_current()
                return dict(work=dict(metadata=stage['metadata'], receipts=pair['receipt_bytes']))
            continue
        parent = cut.record('services','faa/'+name,S.FAA_RECORD_V2)
        assignment, context = issued(services, initial, name, parent.raw)
        roles, _ = role_members(initial, services, selected, S.ASSIGNMENT_CUT.decode(context))
        require(assignment == assigned and parent.cid == record['source_cid'] and
                roles['owner'] == cut.current_participant(learner.pid).value and qualified_owner(reader_for(fleet,cut)),
                D.REFUSED_AUTH)
        require(cut.policy().value['run_status'] == 'TRAINING' and time.time_ns()//1_000_000 < stage['expiry_unix_ms'],
                D.REFUSED_STATE)
        cut._participant_fences()
        cut._check_current()
        return dict(work=dict(name=name, metadata=stage['metadata'], expiry_unix_ms=stage['expiry_unix_ms']))
    require(not body, D.UNKNOWN_COMMIT)
    cut._check_current()
    return dict(work={})


def poll(fleet):
    from mesh.runtime.fleet_native_initial_publish import publication_peers
    from mesh.runtime.fleet_native_job_transport import _fragment_replies, send_original
    handles = {}
    for row in fleet.pending():
        if (row['service'],row['method']) == ('DynPublication','Ack'):
            request = cbor.decode(row['raw'])
            kind = request.get('kind')
            if kind in (COPY,IMPORT):
                require(kind not in handles, D.UNKNOWN_COMMIT)
                handles[kind] = row, request
    originals = {(req['name'], req['metadata']) for _, req in handles.values()}
    require(len(originals) <= 1, D.UNKNOWN_COMMIT)
    body = {}
    if originals:
        name, metadata = originals.pop()
        body = dict(name=name, metadata=metadata)
    work = fleet.client.request('NativeFaaCopyWork', body)['work']
    if not work:
        require(not handles, D.UNKNOWN_COMMIT)
        return False
    if 'receipts' in work:
        require(IMPORT in handles, D.UNKNOWN_COMMIT)
        importing = handles[IMPORT][1]
        require(work == {k:importing[k] for k in ('metadata','receipts')}, D.PAYLOAD_FORK)
        if COPY in handles:
            handle, original = handles[COPY]
            pair = faa_receipt_set(fleet.run, work['metadata'], work['receipts'])
            require(original['metadata'] == work['metadata'] and set(original['replicas']) == set(pair['replica_ids']),
                    D.PAYLOAD_FORK)
            fleet.retire(handle)
        fleet.retire(handles[IMPORT][0])
        return True
    require(set(work) == {'name','metadata','expiry_unix_ms'}, D.REFUSED_BINDING)
    name, metadata = work['name'], work['metadata']
    def deadline():
        left = (work['expiry_unix_ms'] - time.time_ns()//1_000_000)/1000
        require(left > 0, D.REFUSED_DEADLINE)
        return time.monotonic()+min(left, fleet.run['limits']['rpc_submit_deadline_ms']/1000)
    if IMPORT not in handles:
        if COPY in handles:
            copy, request = handles[COPY]
            require(request['name'] == name and request['metadata'] == metadata, D.PAYLOAD_FORK)
        else:
            relays = fleet.client.request('OwnerRelays', {})['relays']
            request = dict(kind=COPY, name=name, metadata=metadata, replicas=publication_peers(relays)[:2])
            copy = fleet.prepare('DynPublication','Ack', request, deadline=deadline())
        peers = request['replicas']
        replies = _fragment_replies(fleet, copy, peers)
        for result in replies:
            require(result['status'] == int(D.OK), D(result['status']))
        pair = faa_receipt_set(fleet.run, metadata, [result['body'] for result in replies])
        require(set(pair['replica_ids']) == set(peers), D.REFUSED_RECEIPT)
        original = dict(kind=IMPORT, name=name, metadata=metadata, receipts=pair['receipt_bytes'])
        fleet.prepare('DynPublication','Ack', original, deadline=deadline())
        return True
    importing, original = handles[IMPORT]
    require(original['name'] == name and original['metadata'] == metadata, D.PAYLOAD_FORK)
    result = send_original(fleet, importing, peer=None)
    require(result['status'] in (int(D.OK),int(D.IDEMPOTENT_REPLAY)), D(result['status']))
    ack = cbor.decode(result['body'])
    require(type(ack) is dict and set(ack) == {'revision'} and type(ack['revision']) is int and ack['revision'] > 0,
            D.REFUSED_RECEIPT)
    return True
