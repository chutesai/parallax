"""Replicas retain the trained W6 proof ahead of the owner's second publication."""
from mesh.control import schema as S, txn as T
from mesh.control.services import native_trained_verifier as trained
from mesh.runtime import fleet_state_pages as P, native_fold_observation_store as O
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_proofs import candidate_preimage, verify_candidate_signature
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


KIND = 'native-trained-proof'
PAGE_QUERY = 'native-trained-proof-pages'


def rows(initial, block):
    return rows_for_run(initial.run_cid, block)


def rows_for_run(run_cid, block):
    a,s,_ = trained.keys(run_cid,block)
    def key(name):
        return S.rest('proof-trained-w6-'+name, block, 1, 2)
    return T.CandidateRows(S.rest('head',block),a,s,key('evidence'),key('vector'),key('filtered'),
                           key('cut'),key('signature'))


def grant_rows(block):
    return tuple(S.rest('proof-trained-w6-'+name,block,1,2) for name in
                 ('checkpoint','issue-receipt','complete-receipt','checkpoint-receipt'))


def keys(initial, block):
    r = rows(initial, block)
    q = T.q_key(KIND, initial.run_cid.hex(), block, 1, 2)
    return (r.evidence,r.consumed_vector,r.filtered_set,r.cut,r.proof,*grant_rows(block),S.rest('proof-trained-w6-model',block,1,2),'op/'+q)


def _create_outputs(tx, reads, outputs):
    """Create all W6 rows against the same physical snapshot within the sealed CAS budget."""
    from mesh.control.client import Cmp, prefix_end
    prefix = 'proof-trained-w6-'
    require(type(reads) is T.Reads and tx.p == reads.partition and outputs and
            0 < reads.revision < (1 << 63)-1, D.REFUSED_BINDING)
    for key, raw in outputs:
        require(key.startswith(prefix) and tx.p.key(key) in reads.rows, D.REFUSED_BINDING)
        require(reads.get(key) is None, D.REFUSED_PREDECESSOR)
        tx._guard(key)
        tx.put(key, raw)
    # Any output absent at reads.revision but present at commit MUST have
    # CREATE > reads.revision. A concurrent creation for a different block
    # can conservatively lose this CAS; a later read accepts existing siblings.
    start = tx.p.key(prefix)
    tx.compares.append(Cmp(start, 'CREATE', 'LESS', reads.revision + 1,
                           range_end=prefix_end(start.encode()).decode()))


def receipt(initial, reads, block, model, signed):
    paths = keys(initial, block)
    *outputs, mk, rk = paths
    r = reads.decoded(rk, S.OPERATION_RECEIPT)
    require(r is not None and S.binding_of(r) == S.binding_of(initial.run) and r['q'] == rk[3:]
            and r['result'] == 'OK' and r['payload_hash'] == T.payload_hash(dict(block=block,model=model,signed=signed))
            and set(paths[:-1]) <= set(r['affected_keys'])
            and r['decision_digest'] == T.payload_hash({k:r[k] for k in ('q','result','payload_hash','affected_keys')}),
            D.REFUSED_RECEIPT)
    require(all(reads.get(k) is not None for k in outputs) and reads.get(mk) is not None and
            reads.get(mk).value == model and reads.get(rows(initial, block).proof).value == signed, D.REFUSED_RECEIPT)
    if type(reads) is T.Reads:
        rev = reads.get(rk).create_revision
        require(all(row.lease == 0 and row.version == 1 and row.create_revision == row.mod_revision == rev
                    for row in (reads.get(k) for k in paths)), D.REFUSED_RECEIPT)
    return r


def proposal(run, block, model, fetch, budget):
    from mesh.runtime.fleet_native_pages import read_verified_state
    doc = P.describe(model,run_object=run,block=block,term=1,fold_seq=2)
    require(doc is not None and (doc['v'],doc['block'],doc['term'],doc['fold_seq']) == (5,block,1,2),
            D.REFUSED_BINDING)
    return read_verified_state(doc,fetch,run_object=run,deadline=budget.deadline,cancel=budget.cancel)


def available_pages(run, block, model, observed, fetch, budget):
    """Only an absent physical page is pending. A malformed or corrupt page refuses."""
    doc = P.describe(model, run_object=run, block=block, term=1, fold_seq=2)
    require(doc is not None and (doc['v'], doc['block'], doc['term'], doc['fold_seq']) == (5, block, 1, 2)
            and doc['state_cid'] == observed['state_cid'] and doc['rank_digests'] == observed['rank_digests'],
            D.REFUSED_DIGEST)
    class MissingPage(Exception):
        pass
    def read(cid):
        budget.check()
        try:
            return fetch(cid)
        except DynError as exc:
            if exc.status == D.REFUSED_PREDECESSOR:
                raise MissingPage from exc
            raise
    try:
        checked = proposal(run, block, model, read, budget)
    except MissingPage:
        budget.check()
        return False
    require(ids.cid(checked.to_bytes()) == observed['state_cid'] and
            list(checked.rank_digests()) == observed['rank_digests'], D.REFUSED_DIGEST)
    budget.check()
    return True


def ingress(ctx, body, *, page_query=False):
    from mesh.control.services.native_initial_verifier import selection
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.fleet_native_fold_transport import original_root
    from mesh.runtime.fleet_native_fold_observation import RECORD, MAX_RECORD
    from mesh.runtime.native_fold_source import _source, scope, validate
    from mesh.runtime.native_ready_publication import keys as member_keys
    from mesh.runtime.native_trained_proof import inputs
    data = ('model',) if page_query else ('model', 'signed')
    require(type(body) is dict and set(body) == {'kind', 'block', *data}
            and body['kind'] == (PAGE_QUERY if page_query else KIND) and type(body['block']) is int
            and 0 <= body['block'] < 128 and all(type(body[k]) is bytes and
            0 < len(body[k]) <= S.CONTROL_BYTES for k in data), D.REFUSED_BINDING)
    service = _service(ctx)
    runtime = getattr(ctx.context,'relay_runtime',None)
    require(runtime is not None and runtime.store is service.store and runtime.ro == service.ro
            and service.ro.get('native_initialization',{}).get('v') == 3, D.REFUSED_POLICY)
    from mesh.runtime.native_initial_composition import local_verifier
    actor = local_verifier(runtime, service)
    initial = actor.initial
    block, model, signed = body['block'], body['model'], body.get('signed')
    selected,_,_ = selection(initial,block,sequence=2)
    pid,inc = selected['participant_id'],selected['incarnation']
    require((ctx.participant_id,ctx.incarnation) == (pid,inc) and ids.participant_id(ctx.signer_key) == pid,
            D.REFUSED_ROLE)
    proof_rows = rows(initial,block)
    paths = keys(initial,block)
    mk,rk = paths[-2:]
    obs = O.keys(initial.run_cid,block)
    ak,ik,_,_ = obs
    inputs_keys = (*obs,*trained.keys(initial.run_cid,block),proof_rows.parent)
    owner = initial.owners[block]
    auth = (*service.auth_keys(pid,inc),*member_keys(pid),*service.auth_keys(owner['participant_id'],owner['incarnation']),
            *member_keys(owner['participant_id']))
    scope_id = T.q_key(KIND,block)
    replay = S.rest('replay','index',scope_id)
    phash = None if page_query else T.payload_hash(dict(block=block,model=model,signed=signed))
    budget = ReadBudget(ctx.deadline,getattr(ctx,'cancel',None))
    with scope(ctx, service):
        before = T.read(actor.store,actor.p,inputs_keys)
        require(before.get(ik) is not None, D.REFUSED_RECEIPT)
        query, original_aggregation = O.original(before.get(ik).value)
        validate(query)
        require(query['block'] == block, D.REFUSED_BINDING)
        def commit(source, cut, compares, assignment, boundary):
            require(before.get(ak) is not None, D.REFUSED_RECEIPT)
            independent = envelope.verify(RECORD,before.get(ak).value,ctx.signer_key,max_size=MAX_RECORD).body
            require(original_root(source.manifest,original_aggregation) == independent['input_root'], D.REFUSED_DIGEST)
            # A new accepted head can include the observation itself. Each
            # source row still has to be the exact original physical version.
            for k in obs:
                row = before.get(k)
                require(row is not None and row.value == cut._rows.get(('ownership','0',k))
                        and row.mod_revision <= cut._source('ownership','0')['revision'], D.HEAD_BELOW_FLOOR)
            fetch = lambda cid:service.disk.dyn_read_blob(service.binding, cid, budget=budget)
            if page_query:
                O.receipt(initial.run, initial.run_cid, before, block, query, before.get(ak).value, source.inputs.parent)
                require((independent['run_object_cid'], independent['block'], independent['term'],
                         independent['fold_seq'], independent['verifier_pid'], independent['verifier_inc'],
                         independent['parent_cid'], independent['assignment_cid']) ==
                        (initial.run_cid, block, 1, 2, pid, inc, ids.cid(source.inputs.parent), ids.cid(assignment)),
                        D.REFUSED_BINDING)
                guard = T.Txn(actor.p).leader(actor.guard, service='replicas')
                for k in obs:
                    guard.mod(k, before.get(k).mod_revision)
                guard.compares.extend(compares)
                guard.compares[:] = list(dict.fromkeys(guard.compares))
                guard.check_budget()
                def current():
                    source.check()
                    boundary()
                    require(actor.store.txn(guard.compares, []).succeeded, D.REFUSED_PREDECESSOR)
                    budget.check()
                current()
                ready = available_pages(initial.run, block, model, independent, fetch, budget)
                current()
                return dict(model_cid=ids.cid(model), ready=ready)
            state = proposal(initial.run,block,model,fetch,budget)
            grants = {k:v for (d,p,k),v in cut._rows.items() if (d,p) == ('grants','0')}
            def build(reads):
                tx = initial.home_transaction(service,reads,actor.guard,role='replicas',trained_verifier=True)
                for key in inputs_keys:
                    require(before.get(key) is not None and before.get(key) == reads.get(key), D.REFUSED_PREDECESSOR)
                    tx.mod(key,reads.get(key).mod_revision)
                owner_member = initial.authorize(service,tx,reads,block)
                member = initial.authorize(service,tx,reads,selected['block'])
                require(member['node_pubkey'] == ctx.signer_key and member['package_digest'] == ctx.package_digest,
                        D.REFUSED_AUTH)
                service._package(reads,ctx.package_digest)
                candidate = inputs(initial,reads,block,grants=grants,parent=source.inputs.parent,state=state,
                                   owner_key=owner_member['node_pubkey'],verifier_key=member['node_pubkey'])
                require(candidate.assignment_bytes == assignment, D.REFUSED_BINDING)
                verify_candidate_signature(candidate_preimage(candidate),signed,inputs=candidate)
                guard = T.CandidateGuard(candidate,proof_rows,signed,tuple((k,reads.get(k)) for k in obs),
                                         initial.policy,initial.fetch)
                outputs = [(proof_rows.evidence,candidate.evidence_bytes),(proof_rows.filtered_set,candidate.filtered_set_bytes),
                           (proof_rows.consumed_vector,candidate.consumed_vector_bytes),(proof_rows.cut,guard.cut_bytes()),
                           (proof_rows.proof,signed),(mk,model)]
                from mesh.control.native_predecessor import names
                key_names = names(owner['participant_id'],owner['incarnation'],envelope.open_envelope(
                    query['original']['job'])['_body']['sequence'])
                for target, key in zip(grant_rows(block),key_names,strict=True):
                    outputs.append((target, grants[key]))
                _create_outputs(tx, reads, outputs)
                tx.compares.extend(compares)
                tx.charge_replay(scope_id,reads.get(replay),live_window=initial.run['replay_window_keys'],
                                 source_lineage=initial.run['lineage_id'])
                tx.receipt(rk[3:],phash,'OK',S.binding_of(initial.run))
                from mesh.runtime.native_training_reads import pin_local_versions
                pin_local_versions(tx, reads)
                source.check()
                boundary()
                return tx
            return T.commit(actor.store,actor.p,q=rk[3:],phash=phash,attempts=1,
                            read_suffixes=('lineage','policy','route','genesis',actor.guard.suffix,*auth,*inputs_keys,*paths,replay),build=build)
        result = _source(ctx,query,commit_trained=commit)
        if page_query:
            return result
        if result.ok:
            receipt(initial,T.read(actor.store,actor.p,paths),block,model,signed)
        budget.check()
        return result


def guard_keys(initial, block):
    from mesh.runtime.native_first_proof import time_key
    from mesh.control.services.native_initial_verifier import selection
    from mesh.runtime.native_ready_publication import keys as member_keys
    owner = initial.owners[block]
    verifier,_,_ = selection(initial,block,sequence=2)
    r = rows(initial,block)
    return tuple(dict.fromkeys((time_key(block), *O.keys(initial.run_cid,block), *trained.keys(initial.run_cid,block),
        *keys(initial,block), *member_keys(owner['participant_id']), *member_keys(verifier['participant_id']),
        *r.keys())))


def guard(service, initial, head, reads, *, checked_ms=None, committed=None, budget=None):
    from mesh.control.native_predecessor import names
    from mesh.control.services.native_initial_verifier import selection
    from mesh.runtime.native_trained_proof import inputs
    block = head['block']
    require((head['term'],head['fold_seq']) == (1,2), D.REFUSED_PREDECESSOR)
    r = rows(initial,block)
    paths = keys(initial,block)
    mk = paths[-2]
    require(reads.get(mk) is not None and reads.get(r.proof) is not None and reads.get(r.parent) is not None,
            D.REFUSED_RECEIPT)
    model, signed = reads.get(mk).value, reads.get(r.proof).value
    require(head['verifier_digest'] == ids.sha256(signed), D.REFUSED_DIGEST)
    receipt(initial,reads,block,model,signed)
    selected,_,_ = selection(initial,block,sequence=2)
    checks = T.Txn(service.p)
    owner = initial.authorize(service,checks,reads,block,checked_ms=checked_ms,committed=committed)
    verifier = initial.authorize(service,checks,reads,selected['block'],checked_ms=checked_ms,committed=committed)
    _,ik,_,_ = O.keys(initial.run_cid,block)
    query,_ = O.original(reads.get(ik).value)
    job = envelope.open_envelope(query['original']['job'])['_body']
    grant_keys = names(job['participant_id'],job['incarnation'],job['sequence'])
    grants = {key:reads.get(k).value for key,k in zip(grant_keys,grant_rows(block),strict=True)}
    if budget is None:
        deadline, cancel = service.store.request_context
        require(deadline is not None, D.RETRY_UNAVAILABLE)
        budget = ReadBudget(deadline, cancel)
    state = proposal(initial.run, block, model, service._cpu_source_blob, budget)
    candidate = inputs(initial,reads,block,grants=grants,parent=reads.get(r.parent).value,state=state,
                       owner_key=owner['node_pubkey'],verifier_key=verifier['node_pubkey'])
    verify_candidate_signature(candidate_preimage(candidate),signed,inputs=candidate)
    originals = tuple((k,reads.get(k)) for k in guard_keys(initial,block) if k not in r.keys())
    result = T.CandidateGuard(candidate,r,signed,originals,initial.policy,service._cpu_source_blob)
    require(result.cut_bytes() == reads.get(r.cut).value and candidate.evidence_bytes == reads.get(r.evidence).value
            and candidate.filtered_set_bytes == reads.get(r.filtered_set).value
            and candidate.consumed_vector_bytes == reads.get(r.consumed_vector).value, D.REFUSED_DIGEST)
    return result


def validate_source(element, run, combined):
    from types import SimpleNamespace
    from mesh.control import members as M
    from mesh.control.native_predecessor import names
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
    from mesh.runtime.fleet_native_fold_observation import RECORD, MAX_RECORD
    require(run.get('native_initialization',{}).get('v') == 3 and combined is not None
            and (element['domain'],element['partition']) == ('ownership','0'), D.REFUSED_POLICY)
    suffix = element['k'].split('/')
    require(len(suffix) == 4 and suffix[2:] == ['1','2'] and suffix[1].isascii() and suffix[1].isdigit()
            and len(suffix[1]) <= 3 and str(int(suffix[1])) == suffix[1] and int(suffix[1]) < 128, D.REFUSED_BINDING)
    block = int(suffix[1])
    records = {r['k']:r['row'] for r in combined if (r['domain'],r['partition']) == ('ownership','0')}
    require(time_key(block) in records, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(records[time_key(block)])
    initial = SimpleNamespace(run=run,run_cid=stamp['run_object_cid'])
    paths = keys(initial,block)
    r = rows(initial,block)
    ak,ik,pk,_ = O.keys(initial.run_cid,block)
    require(element['k'] in paths[:-1] and records.get(element['k']) == element['row']
            and all(k in records for k in (*paths,ak,ik,pk,r.assignment,r.assignment_source)), D.REFUSED_RECEIPT)
    O.validate_source(dict(domain='ownership',partition='0',k=ak,row=records[ak]),run,combined)
    query,_ = O.original(records[ik])
    job = envelope.open_envelope(query['original']['job'])['_body']
    grants = {e['k']:e['row'] for e in combined if (e['domain'],e['partition']) == ('grants','0')}
    require(all(grants.get(g) == records[k] for g,k in zip(names(job['participant_id'],job['incarnation'],
            job['sequence']),grant_rows(block),strict=True)), D.REFUSED_RECEIPT)
    member_key = 'part/'+job['worker_pid']
    member = next((M.PARTICIPANT_RECORD.decode(e['row']) for e in combined if
                  (e['domain'],e['partition'],e['k']) == ('members','0',member_key)),None)
    require(member is not None, D.REFUSED_AUTH)
    public = member['node_pubkey']
    obs = envelope.verify(RECORD,records[ak],public,max_size=MAX_RECORD).body
    signed = records[r.proof]
    proof = S.CANDIDATE_PREIMAGE.decode(envelope.verify('candidate-preimage',signed,public).body_bytes)
    cut = S.CANDIDATE_CUT.decode(records[r.cut])
    from mesh.runtime.fleet_native_handoff import geometry
    layout = geometry(run)
    geometry_digest = ids.sha256(cbor.encode(dict(slots=[list(s) for s in layout.slots],
                                                rank_count=layout.rank_count, block=block)))
    doc = P.describe(records[paths[-2]],run_object=run,block=block,term=1,fold_seq=2)
    require(doc is not None and (doc['v'],doc['block'],doc['term'],doc['fold_seq']) == (5,block,1,2)
            and cut['geometry_digest'] == geometry_digest
            and S.binding_of(proof) == S.binding_of(cut) == S.binding_of(run)
            and (cut['kind'],cut['object_id'],cut['block'],cut['term'],cut['sequence'],cut['generation']) ==
            ('fold',str(block),block,1,2,run['standby_policy']['standby_generation']) and
            (proof['kind'],proof['object_id'],proof['term'],proof['cut_cid']) == ('fold',str(block),1,ids.cid(records[r.cut]))
            and proof['capacity_class'] == job['capacity_class'] == run['recompute_policy']['canonical_class']
            and proof['recompute_policy_cid'] == ids.cid(cbor.encode(run['recompute_policy']))
            and proof['policy_cid'] == ids.cid(S.RUN_OBJECTS.encode(run)) and proof['state_cid'] == obs['state_cid'] ==
            doc['state_cid'] and proof['state_digest'] == doc['state_digest'] == doc['state_cid'][len(ids.CID_PREFIX):]
            and proof['rank_digests'] == obs['rank_digests'] == doc['rank_digests']
            and proof['assignment_cid'] == cut['assignment_cid'] and proof['parent_cid'] == cut['parent_cid'],
            D.REFUSED_DIGEST)
    for field,key in (('parent',pk),('assignment',r.assignment),('evidence',r.evidence),('filtered_set',r.filtered_set),
                      ('consumed_vector',r.consumed_vector)):
        require((cut[field+'_cid'],cut[field+'_digest']) == (ids.cid(records[key]),ids.sha256(records[key])),
                D.REFUSED_DIGEST)
    require(records[r.evidence] == records[r.filtered_set] == cbor.encode([ids.cid(query['packet'])])
            and records[r.consumed_vector] == cbor.encode([dict(stream_id=job['participant_id'],seq=job['sequence'])]),
            D.REFUSED_DIGEST)
    receipt(initial,O.SourceRecords(records),block,records[paths[-2]],signed)
