"""Deliver the active owner's signed input to the independently assigned fold verifier."""
from mesh.control import native_replay_job as J, schema as S, txn as T
from mesh.control.native_fold_round import is_scheduled_update
from mesh.control.services import native_trained_verifier as trained
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

KIND = 'native-fold-packet'


def keys(run_cid, block):
    return S.rest(KIND, block, 1, 2), 'op/'+T.q_key(KIND, run_cid.hex(), block, 1, 2)


def original(checkpoint):
    """The original G request also carries its verification assignment inputs."""
    request = cbor.decode(checkpoint['request'])
    return {k:request[k] for k in ('job', 'join_certificate', 'worker_join_certificate')}


def delivery(query, parent):
    return dict(v=1, block=query['block'], packet=query['packet'], parent_cid=ids.cid(parent),
                job_cid=ids.cid(query['original']['job']))


def receipt(run, run_cid, rows, value):
    packet, operation = keys(run_cid, value['block'])
    r = rows.decoded(operation, S.OPERATION_RECEIPT)
    require(r is not None and S.binding_of(r) == S.binding_of(run) and r['q'] == operation[3:]
            and r['result'] == 'OK' and r['term'] > 0 and r['payload_hash'] == T.payload_hash(value)
            and packet in r['affected_keys'] and r['decision_digest'] == T.payload_hash(
                {k:r[k] for k in ('q','result','payload_hash','affected_keys')})
            and rows.get(packet) is not None and rows.get(packet).value == cbor.encode(value), D.REFUSED_RECEIPT)
    if isinstance(rows, T.Reads):
        revision = rows.get(operation).create_revision
        require(all(row.version == 1 and row.create_revision == row.mod_revision == revision and row.lease == 0
                    for row in (rows.get(packet), rows.get(operation))), D.REFUSED_RECEIPT)
    return r


def ingress(ctx, body):
    from mesh.runtime.native_initial_composition import local_verifier
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.native_fold_source import _source, scope, validate
    require(type(body) is dict and set(body) == {'kind','request'} and body['kind'] == KIND, D.REFUSED_BINDING)
    query = body['request']
    validate(query)
    require(query['v'] == 3, D.REFUSED_POLICY)
    service = _service(ctx)
    runtime = ctx.context.relay_runtime
    actor = local_verifier(runtime, service)

    def commit(source, native, plan, compares, boundary):
        def current():
            source.check()
            boundary()
        return deposit(actor, query, source.inputs.parent, compares, ctx.signer_key, ctx.package_digest, current)

    with scope(ctx, service):
        return _source(ctx, query, owner_publication=commit)


def deposit(actor, query, parent, compares, pubkey, package, current):
    from mesh.control.services.native_initial_verifier import selection
    from mesh.runtime.native_ready_publication import keys as member_keys
    initial, service, block = actor.initial, actor.service, query['block']
    owner = initial.owners[block]
    verifier, assignment, context = selection(initial, block, sequence=2)
    require(compares and ids.participant_id(pubkey) == owner['participant_id'], D.REFUSED_AUTH)
    value = delivery(query, parent)
    packet, operation = keys(initial.run_cid, block)
    ak = trained.keys(initial.run_cid, block)
    head = S.rest('head', block)
    replay_scope = T.q_key(KIND, block)
    replay = S.rest('replay','index',replay_scope)
    auth = tuple(k for party in (owner, verifier) for k in
                 (*service.auth_keys(party['participant_id'],party['incarnation']), *member_keys(party['participant_id'])))
    phash = T.payload_hash(value)

    def build(rows):
        tx = initial.home_transaction(service, rows, actor.guard, role='replicas', trained_verifier=True)
        trained.receipt(rows, initial, block, parent, assignment, context)
        require(rows.get(head) is not None and rows.get(head).value == parent, D.REFUSED_PREDECESSOR)
        member = initial.authorize(service, tx, rows, block)
        require((member['node_pubkey'],member['package_digest']) == (pubkey,package), D.REFUSED_AUTH)
        initial.authorize(service, tx, rows, verifier['block'])
        service._package(rows, package)
        for key in (*ak, head):
            tx.mod(key, rows.get(key).mod_revision)
        tx.compares.extend(compares)
        tx.absent(packet).put(packet, cbor.encode(value))
        tx.charge_replay(replay_scope, rows.get(replay), live_window=initial.run['replay_window_keys'],
                         source_lineage=initial.run['lineage_id'])
        tx.receipt(operation[3:], phash, 'OK', S.binding_of(initial.run))
        from mesh.runtime.native_training_reads import pin_local_versions
        pin_local_versions(tx, rows)
        current()
        return tx

    current()
    result = T.commit(actor.store, actor.p, q=operation[3:], phash=phash,
                      read_suffixes=('lineage','policy','route','genesis',*auth,*ak,head,packet,replay),
                      build=build, attempts=1)
    if result.ok:
        receipt(initial.run, initial.run_cid, T.read(actor.store, actor.p, (packet,operation)), value)
        current()
    return result


def validate_source(element, run, combined):
    from mesh.control import members as M
    from mesh.control.native_checkpoint_source import source
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
    from mesh.runtime.native_fold_observation_store import SourceRecords
    require(run.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run
            and combined is not None and (element['domain'],element['partition']) == ('ownership','0'), D.REFUSED_POLICY)
    value = cbor.decode(element['row'])
    require(type(value) is dict and set(value) == {'v','block','packet','job_cid','parent_cid'}
            and type(value['v']) is int and value['v'] == 1 and type(value['block']) is int
            and 0 <= value['block'] < 128 and all(ids.is_cid(value[k]) for k in ('parent_cid','job_cid'))
            and type(value['packet']) is bytes and 0 < len(value['packet']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    block = value['block']
    ownership = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('ownership','0')}
    require(time_key(block) in ownership, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(ownership[time_key(block)])
    run_cid = stamp['run_object_cid']
    require(S.binding_of(stamp) == S.binding_of(run) and stamp['block'] == block
            and ids.CID_PREFIX+stamp['head_digest'] == value['parent_cid']
            and keys(run_cid,block)[0] == element['k'], D.REFUSED_PREDECESSOR)
    receipt(run, run_cid, SourceRecords(ownership), value)
    ak = trained.keys(run_cid, block)[0]
    require(ak in ownership, D.REFUSED_RECEIPT)
    trained.validate_source(dict(domain='ownership',partition='0',k=ak,row=ownership[ak]),run,combined)
    a = S.ASSIGNMENT_EVIDENCE.decode(ownership[ak])
    pid, inc = a['owner_pid'], a['owner_inc']
    members = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('members','0')}
    require('part/'+pid in members, D.REFUSED_RECEIPT)
    member = M.PARTICIPANT_RECORD.decode(members['part/'+pid])
    key = member['node_pubkey']
    require(member['participant_id'] == ids.participant_id(key) == pid and member['incarnation'] == inc, D.REFUSED_AUTH)
    packet = CONTRIBUTION.decode(envelope.verify('trunk-contribution',value['packet'],key).body_bytes)
    require(S.binding_of(packet) == S.binding_of(run) and (packet['participant_id'],packet['incarnation'],packet['frag'])
            == (pid,inc,block), D.REFUSED_BINDING)
    grants = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('grants','0')}
    checkpoint, measured = source(grants,run,participant_id=pid,incarnation=inc,sequence=packet['sequence'])
    require(is_scheduled_update(run, measured), D.REFUSED_PREDECESSOR)
    inputs = original(checkpoint)
    job = J.job(envelope.verify(J.JOB,inputs['job'],key).body, run)
    require(value['job_cid'] == ids.cid(inputs['job']) and job['run_object_cid'] == run_cid
            and (job['participant_id'],job['incarnation'],job['sequence']) == (pid,inc,packet['sequence'])
            and (job['worker_pid'],job['worker_inc']) == (a['verifier_pid'],a['verifier_inc'])
            and measured['after']['digest'] == packet['rng_context'] and measured['actual_tokens'] == packet['actual_tokens'],
            D.REFUSED_DIGEST)
    return dict(v=3,kind='native-trained-set',original=inputs,packet=value['packet'],block=block)
