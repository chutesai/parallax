"""Retain a verifier's trained readback with the original replicas and T2/T5 comparisons."""
from types import SimpleNamespace

from mesh.control import native_replay_job as J, schema as S, txn as T
from mesh.control.native_checkpoint_source import source as checkpoint_source
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_fold_observation import MAX_RECORD, RECORD, record
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def keys(run_cid, block):
    q = T.q_key('native-fold-observation', run_cid.hex(), block, 1, 2)
    return (S.rest('proof-trained-observation', block, 1, 2), S.rest('proof-trained-input', block, 1, 2),
            S.rest('proof-trained-parent', block, 1, 2), 'op/'+q)


def original(raw):
    """Earlier retained inputs store the original request directly."""
    value = cbor.decode(raw)
    if type(value) is dict and 'aggregation' in value:
        require(set(value) == {'v','request','aggregation'} and type(value['v']) is int and value['v'] == 1,
                D.REFUSED_BINDING)
        S.AGGREGATION_SET.decode(value['aggregation'])
        return value['request'], value['aggregation']
    return value, None


def verify_receipt(run, run_cid, block, query, signed, r):
    observation, input_key, pk, rk = keys(run_cid, block)
    payload = T.payload_hash(dict(request=query, signed=signed))
    require(r is not None, D.REFUSED_RECEIPT)
    S.OPERATION_RECEIPT.validate(r)
    require(r['term'] > 0 and S.binding_of(r) == S.binding_of(run) and r['q'] == rk[3:]
            and r['result'] == 'OK' and r['payload_hash'] == payload and
            {observation, input_key, pk} <= set(r['affected_keys']) and
            r['decision_digest'] == T.payload_hash({k:r[k] for k in ('q','result','payload_hash','affected_keys')}),
            D.REFUSED_RECEIPT)
    return payload


def receipt(run, run_cid, reads, block, query, signed, parent):
    observation, input_key, pk, rk = keys(run_cid, block)
    payload = verify_receipt(run, run_cid, block, query, signed, reads.decoded(rk, S.OPERATION_RECEIPT))
    a, b, c = (reads.get(k) for k in (observation, input_key, pk))
    require(a is not None and a.value == signed and b is not None and cbor.encode(original(b.value)[0]) == cbor.encode(query)
            and c is not None and c.value == parent,
            D.REFUSED_RECEIPT)
    if type(reads) is T.Reads:
        revision = reads.get(rk).create_revision
        require(all(row.lease == 0 and row.version == 1 and row.mod_revision == row.create_revision == revision
                    for row in (a,b,c,reads.get(rk))), D.REFUSED_RECEIPT)
    return payload


def ingress(ctx, body):
    from mesh.runtime.native_initial_composition import local_verifier
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.native_fold_source import _source, scope, validate
    require(type(body) is dict and set(body) == {'kind', 'request', 'signed'}
            and body['kind'] == RECORD and type(body['signed']) is bytes and 0 < len(body['signed']) <= MAX_RECORD,
            D.REFUSED_BINDING)
    query, signed = body['request'], body['signed']
    validate(query)
    require(query['v'] == 3, D.REFUSED_POLICY)
    service = _service(ctx)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None and runtime.store is service.store and runtime.ro == service.ro
            and service.ro.get('native_initialization', {}).get('v') == 3, D.REFUSED_POLICY)
    actor = local_verifier(runtime, service)
    initial = actor.initial
    pubkey = ctx.signer_key
    attestation = envelope.verify(RECORD, signed, pubkey, max_size=MAX_RECORD)
    block = query['block']
    require(isinstance(attestation.body, dict) and attestation.body.get('verifier_pid') ==
            ids.participant_id(pubkey) == ctx.participant_id and attestation.body.get('verifier_inc') ==
            ctx.incarnation and attestation.body.get('block') == block, D.REFUSED_AUTH)
    ak, ik, pk, rk = keys(initial.run_cid, block)
    budget = ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None))
    run = initial.run
    def commit(source, cut, compares, assignment, boundary):
        job = envelope.open_envelope(query['original']['job'])['_body']
        records = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
        checkpoint, expected = checkpoint_source(records, run, participant_id=job['participant_id'],
                                                incarnation=job['incarnation'], sequence=job['sequence'])
        value = attestation.body
        measurement = dict(input_root=ids.cid(source.manifest), state_cid=value.get('state_cid'),
                           rank_digests=value.get('rank_digests'), training=J.numerical_result(expected))
        rebuilt = record(run, query, cut.head_cid, source.inputs.parent, assignment, checkpoint, expected, measurement)
        require(attestation.body_bytes == cbor.encode(rebuilt), D.REFUSED_DIGEST)
        def current():
            source.check()
            boundary()
            budget.check()
        return _commit(actor, query, signed, source.inputs.parent, compares, pubkey, ctx.package_digest, current,
                       aggregation=source.inputs.aggregation)
    with scope(ctx, service):
        budget.check()
        result = _source(ctx, query, commit_trained=commit)
        if result.ok:
            current = T.read(actor.store, actor.p, (ak,ik,pk,rk))
            parent = current.get(pk)
            require(parent is not None and ids.cid(parent.value) == attestation.body['parent_cid'], D.REFUSED_RECEIPT)
            receipt(run, initial.run_cid, current, block, query, signed, parent.value)
        budget.check()
        return result


def _commit(actor, query, signed, parent, compares, pubkey, package, current, *, aggregation):
    from mesh.control.services import native_trained_verifier as trained
    from mesh.control.services.native_initial_verifier import selection
    from mesh.runtime.native_ready_publication import keys as member_keys
    block = query['block']
    initial, service = actor.initial, actor.service
    run = initial.run
    owner = initial.owners[block]
    verifier, assignment, context = selection(initial, block, sequence=2)
    pid, inc = verifier['participant_id'], verifier['incarnation']
    ak, ik, pk, rk = keys(initial.run_cid, block)
    source_keys = trained.keys(initial.run_cid, block)
    phash = T.payload_hash(dict(request=query, signed=signed))
    replay_scope = T.q_key('native-fold-observation', block)
    replay = S.rest('replay','index',replay_scope)
    member_rows = (*service.auth_keys(pid, inc), *member_keys(pid),
                   *service.auth_keys(owner['participant_id'], owner['incarnation']), *member_keys(owner['participant_id']))
    head = S.rest('head', block)
    require(compares and ids.participant_id(pubkey) == pid, D.REFUSED_AUTH)
    from mesh.control.native_fold_round import first_trained_generation
    accepted = S.AGGREGATION_SET.decode(aggregation)
    require(S.binding_of(accepted) == S.binding_of(run) and (accepted['object_id'], accepted['term'], accepted['round_id'])
            == (str(block),first_trained_generation(run),2), D.REFUSED_BINDING)
    source_raw = cbor.encode(dict(v=1,request=query,aggregation=aggregation))
    require(len(source_raw) <= min(S.CONTROL_BYTES, run['limits']['max_value_bytes']), D.REFUSED_LIMIT)
    def build(reads):
        tx = initial.home_transaction(service, reads, actor.guard, role='replicas', trained_verifier=True)
        trained.receipt(reads, initial, block, parent, assignment, context)
        require(reads.get(head) is not None and reads.get(head).value == parent, D.REFUSED_PREDECESSOR)
        for key in (*source_keys, head):
            tx.mod(key, reads.get(key).mod_revision)
        authorized = initial.authorize(service, tx, reads, verifier['block'])
        require(authorized['node_pubkey'] == pubkey and authorized['package_digest'] == package, D.REFUSED_AUTH)
        initial.authorize(service, tx, reads, block)
        service._package(reads, package)
        tx.compares.extend(compares)
        tx.absent(ak).absent(ik).absent(pk).put(ak, signed).put(ik, source_raw).put(pk, parent)
        tx.charge_replay(replay_scope, reads.get(replay), live_window=run['replay_window_keys'],
                         source_lineage=run['lineage_id'])
        tx.receipt(rk[3:], phash, 'OK', S.binding_of(run))
        from mesh.runtime.native_training_reads import pin_local_versions
        pin_local_versions(tx, reads)
        current()
        return tx
    current()
    return T.commit(actor.store, actor.p, q=rk[3:], phash=phash,
                    read_suffixes=('lineage','policy','route','genesis',*member_rows,*source_keys,head,ak,ik,pk,replay),
                    build=build, attempts=1)


def validate_source(element, run, combined):
    """Check the election, G receipts, original signatures and sibling observation records."""
    from mesh.control import members as M
    from mesh.control.services import native_trained_verifier as trained
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
    from mesh.runtime.native_fold_source import validate
    require(run.get('native_initialization', {}).get('v') == 3 and combined is not None and
            (element['domain'], element['partition']) == ('ownership','0'), D.REFUSED_POLICY)
    path = element['k'].split('/')
    require(len(path) == 4 and path[2:] == ['1','2'] and path[1].isascii() and path[1].isdigit()
            and len(path[1]) <= 3 and str(int(path[1])) == path[1] and int(path[1]) < 128, D.REFUSED_BINDING)
    block = int(path[1])
    rows = {r['k']:r['row'] for r in combined if (r['domain'], r['partition']) == ('ownership','0')}
    require(time_key(block) in rows, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(rows[time_key(block)])
    run_cid = stamp['run_object_cid']
    ak, ik, pk, rk = keys(run_cid, block)
    tk, _, _ = trained.keys(run_cid, block)
    require(element['k'] in (ak,ik,pk) and rows.get(element['k']) == element['row']
            and all(k in rows for k in (ak,ik,pk,rk,tk)), D.REFUSED_RECEIPT)
    trained.validate_source(dict(domain='ownership', partition='0', k=tk, row=rows[tk]), run, combined)
    query, _ = original(rows[ik])
    validate(query)
    require(query['block'] == block and ids.sha256(rows[pk]) == stamp['head_digest'], D.REFUSED_PREDECESSOR)
    assignment = S.ASSIGNMENT_EVIDENCE.decode(rows[tk])
    members = {r['k']:r['row'] for r in combined if (r['domain'], r['partition']) == ('members','0')}
    public = {}
    for role in ('owner','verifier'):
        pid = assignment[role+'_pid']
        require('part/'+pid in members, D.REFUSED_AUTH)
        member = M.PARTICIPANT_RECORD.decode(members['part/'+pid])
        require((member['participant_id'], member['incarnation']) == (pid, assignment[role+'_inc'])
                and ids.participant_id(member['node_pubkey']) == pid, D.REFUSED_AUTH)
        public[role] = member['node_pubkey']
    job = envelope.verify(J.JOB, query['original']['job'], public['owner']).body
    require(job['run_object_cid'] == run_cid, D.REFUSED_POLICY)
    envelope.verify('trunk-contribution', query['packet'], public['owner'])
    grants = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('grants','0')}
    checkpoint, expected = checkpoint_source(grants, run, participant_id=job['participant_id'],
                                            incarnation=job['incarnation'], sequence=job['sequence'])
    require(envelope.verify(J.OBSERVATION, checkpoint['observation'], public['verifier']).body == expected,
            D.REFUSED_DIGEST)
    signed = envelope.verify(RECORD, rows[ak], public['verifier'], max_size=MAX_RECORD)
    value = signed.body
    require(type(value) is dict and 'source_head_cid' in value, D.REFUSED_BINDING)
    measurement = {k:value.get(k) for k in ('input_root','state_cid','rank_digests')}
    measurement['training'] = J.numerical_result(expected)
    expected_record = record(run, query, value['source_head_cid'], rows[pk], rows[tk], checkpoint, expected, measurement)
    require(signed.body_bytes == cbor.encode(expected_record), D.REFUSED_DIGEST)
    receipt(run, run_cid, SourceRecords(rows), block, query, rows[ak], rows[pk])


class SourceRecords:
    def __init__(self, rows):
        self.rows = rows

    def get(self, key):
        return SimpleNamespace(value=self.rows[key]) if key in self.rows else None

    def decoded(self, key, schema):
        return schema.decode(self.rows[key]) if key in self.rows else None
