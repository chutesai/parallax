"""Independent verifier readback for the first trained native fold."""
from dataclasses import asdict
import time

from mesh.control import native_replay_job as J, schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


RECORD = 'native-fold-observation'
OPERATION = 'NativeFoldObservationSign'
READ = 'NativeFoldObservationRead'
MAX_RECORD = 4096


def measured(source, result):
    from mesh.runtime.fleet_native_fold_worker import NativeFoldObservation
    from mesh.runtime.promotion_adoption import BlockInstallState
    require(type(result) is NativeFoldObservation and type(result.state) is BlockInstallState
            and result.state.block == source.body['block']
            and result.input_digest == ids.sha256(source.manifest), D.REFUSED_DIGEST)
    return dict(input_root=ids.cid(source.manifest), state_cid=ids.cid(result.state.to_bytes()),
                rank_digests=list(result.state.rank_digests()), training=asdict(result.training.validate()))


def record(run, query, head, parent, assignment, checkpoint, expected, measurement):
    """Reconstruct all coordinates and the entire training result from original sources."""
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from mesh.control.native_fold_round import validate as schedule
    schedule(run)
    require(query['v'] == 3, D.REFUSED_POLICY)
    require(type(measurement) is dict and set(measurement) == {'input_root', 'state_cid', 'rank_digests', 'training'}
            and type(measurement['training']) is dict and set(measurement['training']) ==
            {'before', 'after', 'actual_tokens', 'optimizer_committed', 'batch_digest'} |
                ({'backward_cid'} if 'native_faa_backward' in run else set()) |
                ({'samples_cid'} if run.get('native_faa_backward', {}).get('v') == 3 else set())
            and ids.is_cid(measurement['input_root']) and ids.is_cid(measurement['state_cid'])
            and type(measurement['rank_digests']) is list and len(measurement['rank_digests']) == run['rank_count']
            and all(type(d) is bytes and len(d) == 32 for d in measurement['rank_digests']), D.REFUSED_BINDING)
    signed_job = query['original']['job']
    job = J.job(envelope.open_envelope(signed_job)['_body'], run)
    original = cbor.decode(checkpoint['request'])
    require(type(original) is dict and all(original.get(k) == raw for k, raw in query['original'].items()),
            D.REFUSED_RECEIPT)
    observed = J.measured(measurement['training'], signed_job)
    packet = CONTRIBUTION.decode(envelope.open_envelope(query['packet'])['body'])
    selected = S.ASSIGNMENT_EVIDENCE.decode(assignment)
    p = HEAD.decode(parent)
    require(S.binding_of(selected) == S.binding_of(packet) == S.binding_of(run)
            and selected['policy_cid'] == ids.cid(S.RUN_OBJECTS.encode(run))
            and ids.is_cid(head) and (p['block'], p['term'], p['fold_seq']) == (query['block'], 1, 1)
            and (selected['object_id'], selected['term']) == (str(p['block']), p['term'])
            and (selected['owner_pid'], selected['owner_inc']) == (job['participant_id'], job['incarnation'])
            and (selected['verifier_pid'], selected['verifier_inc']) == (job['worker_pid'], job['worker_inc'])
            and (packet['participant_id'], packet['incarnation'], packet['frag'], packet['sequence']) ==
                (job['participant_id'], job['incarnation'], p['block'], job['sequence']), D.REFUSED_BINDING)
    # J validates the typed numerical grammar. Compare canonical bytes too:
    # booleans, integers and their full before/after observations are distinct.
    require(cbor.encode(observed) == cbor.encode(expected) and observed['optimizer_committed']
            and observed['after']['digest'] == packet['rng_context']
            and observed['actual_tokens'] == packet['actual_tokens'], D.REFUSED_DIGEST)
    return dict(v=1, **S.binding_of(run), run_object_cid=job['run_object_cid'], block=p['block'], term=1,
                fold_seq=2, source_head_cid=head, parent_cid=ids.cid(parent), packet_cid=ids.cid(query['packet']),
                assignment_cid=ids.cid(assignment), verifier_pid=selected['verifier_pid'],
                verifier_inc=selected['verifier_inc'], job_cid=ids.cid(signed_job),
                checkpoint_cid=ids.cid(cbor.encode(checkpoint)), training_cid=ids.cid(cbor.encode(observed)),
                certification_cid=run['native_fold_replay']['certification_cid'],
                expiry_unix_ms=job['expiry_unix_ms'], input_root=measurement['input_root'],
                state_cid=measurement['state_cid'], rank_digests=measurement['rank_digests'])


def verify(signed, pubkey, *, run, query, head, parent, assignment, checkpoint, expected, input_root, state):
    """Compare the independent signature to the owner's complete measured state at E."""
    from mesh.runtime.promotion_adoption import BlockInstallState
    require(type(state) is BlockInstallState and state.block == query['block'], D.REFUSED_BINDING)
    signed_result = envelope.verify(RECORD, signed, pubkey, max_size=MAX_RECORD)
    original = record(run, query, head, parent, assignment, checkpoint, expected,
                      dict(input_root=input_root, state_cid=ids.cid(state.to_bytes()),
                           rank_digests=list(state.rank_digests()), training=J.numerical_result(expected)))
    require(ids.participant_id(pubkey) == original['verifier_pid'] and
            signed_result.body_bytes == cbor.encode(original), D.REFUSED_DIGEST)
    return original


def retained_model(fleet, key, budget):
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    with budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_fold_observation_model'").fetchone()
        if table is None:
            return None
        row = db.execute('SELECT reply FROM native_fold_observation_model WHERE id=?', (key,)).fetchone()
    if row is None:
        return None
    value = cbor.decode(row[0])
    require(type(value) is dict and set(value) == {'model'} and type(value['model']) is bytes, D.UNKNOWN_COMMIT)
    return value['model']


def verified_model(fleet, model, value, budget, *, current):
    from mesh.runtime import fleet_state_pages as pages
    from mesh.runtime.fleet_native_pages import read_verified_state
    run, block = fleet.learner.run_object, value['block']
    require(type(model) is bytes and 0 < len(model) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    doc = pages.describe(model, run_object=run, block=block, term=1, fold_seq=2)
    require(doc is not None and (doc['v'], doc['block'], doc['term'], doc['fold_seq']) == (5, block, 1, 2) and
            doc['state_cid'] == value['state_cid'] and
            doc['rank_digests'] == value['rank_digests'], D.REFUSED_DIGEST)
    local = fleet.state_pages_for(deadline=budget.deadline, cancel=budget.cancel)
    def read(cid):
        current()
        return local.read(cid, deadline=budget.deadline, cancel=budget.cancel)
    # The v5 descriptor binds state_cid to state_digest. The reader recomputes
    # that digest and the complete component and rank vectors from local pages.
    read_verified_state(doc, read, run_object=run, deadline=budget.deadline, cancel=budget.cancel)
    current()


def request(fleet, op, body, *, deadline, cancel):
    from mesh.control.native_checkpoint_source import source
    from mesh.control.services.native_initial_ownership import NativeInitialization
    from mesh.control.services.native_initial_verifier import selection
    from mesh.runtime.fleet_native_fold_query import fetch, received
    from mesh.runtime.fleet_native_job_transport import _store
    from mesh.runtime.native_fold_source import validate
    require(op in (OPERATION, READ) and type(body) is dict and
            set(body) == ({'request','peer_id','measurement','model'} if op == OPERATION else {'request','peer_id'})
            and type(body['peer_id']) is bytes, D.REFUSED_BINDING)
    query, peer = body['request'], body['peer_id']
    validate(query)
    require(query['v'] == 3 and fleet.learner.run_object.get('native_initialization', {}).get('v') == 3,
            D.REFUSED_POLICY)
    budget = ReadBudget(deadline, cancel)
    learner = fleet.learner
    learner._check()
    job, origin, sender = received(fleet, query, budget)
    origin.current_relays([peer], exact=True)
    header = fetch(fleet.owner.transport, query, peer=peer, budget=budget)
    require(header['source_head_cid'] == origin.head_cid == sender.head_cid, D.HEAD_BELOW_FLOOR)
    initial = NativeInitialization.from_cut(fleet, origin)
    require(job['run_object_cid'] == initial.run_cid, D.REFUSED_POLICY)
    _, assignment, _ = selection(initial, query['block'], sequence=2)
    rows = {k:raw for (d,p,k),raw in sender._rows.items() if (d,p) == ('grants','0')}
    checkpoint, expected = source(rows, sender._run, participant_id=job['participant_id'],
                                  incarnation=job['incarnation'], sequence=job['sequence'])
    key = ids.cid(cbor.encode([initial.run_cid, query['block'], 1, 2]))
    if op == READ:
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        with budget.locked(fleet.journal.lock):
            db = fleet.journal.db
            table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_fold_observation_sign'").fetchone()
            saved = None if not table else db.execute(
                'SELECT reply FROM native_fold_observation_sign WHERE id=?', (key,)).fetchone()
        model = retained_model(fleet, key, budget)
        if saved is None or model is None:
            origin._participant_fences()
            origin._check_current()
            sender._participant_fences()
            sender._check_current()
            budget.check()
            return dict(signed=b'', pubkey=learner.identity.node_pubkey)
        result = cbor.decode(saved[0])
        held = envelope.verify(RECORD, result['signed'], learner.identity.node_pubkey, max_size=MAX_RECORD).body
        measurement = dict(input_root=header['root'], state_cid=held['state_cid'], rank_digests=held['rank_digests'],
                           training=J.numerical_result(expected))
    else:
        measurement = body['measurement']
        model = body['model']
    value = record(initial.run, query, origin.head_cid, origin.head(query['block']).raw, assignment,
                   checkpoint, expected, measurement)
    require(value['input_root'] == header['root'] and value['verifier_pid'] == learner.pid ==
            ids.participant_id(learner.identity.node_pubkey) and value['verifier_inc'] == learner.inc, D.REFUSED_AUTH)
    def current():
        for cut in (origin, sender):
            cut._participant_fences()
            cut._check_current()
        learner._check()
        require(time.time_ns()//1_000_000 < value['expiry_unix_ms'], D.REFUSED_DEADLINE)
        budget.check()
    def sign():
        current()
        return dict(signed=envelope.sign(RECORD, value, learner.identity.seed, max_size=MAX_RECORD))
    # Changing job, input or output cannot acquire a second signature for
    # this original block/term/sequence, even after a lost reply.
    current()
    verified_model(fleet, model, value, budget, current=current)
    if op == OPERATION:
        retained = _store(fleet, 'native_fold_observation_model', key, cbor.encode(value),
                          lambda:dict(model=model), budget=budget)
        require(retained == dict(model=model), D.PAYLOAD_FORK)
        result = _store(fleet, 'native_fold_observation_sign', key, cbor.encode(value), sign, budget=budget)
    require(envelope.verify(RECORD, result['signed'], learner.identity.node_pubkey,
                            max_size=MAX_RECORD).body_bytes == cbor.encode(value), D.UNKNOWN_COMMIT)
    require(received(fleet, query, budget)[1].head_cid == origin.head_cid, D.HEAD_BELOW_FLOOR)
    current()
    return dict(signed=result['signed'], pubkey=learner.identity.node_pubkey)


def publish(source, *, scratch):
    """Deliver the elected worker's readback under one original durable Ack."""
    from mesh.runtime.fleet_native_job_transport import send_original
    from mesh.runtime.native_fold_observation_store import verify_receipt
    from mesh.runtime.fleet_native_fold_source import RankNativeFoldSource
    require(type(source) is RankNativeFoldSource and source.body['v'] == 3
            and source.fleet.run.get('native_initialization', {}).get('v') == 3, D.REFUSED_POLICY)
    fleet, budget = source.fleet, source.budget
    pending = []
    for entry in fleet.pending():
        if (entry['service'], entry['method']) == ('DynPublication','Ack'):
            body = cbor.decode(entry['raw'])
            if body.get('kind') == RECORD and body.get('request', {}).get('block') == source.body['block']:
                require(body['request'] == source.body and cbor.from_f64be(entry['deadline']) <= budget.deadline,
                        D.UNKNOWN_COMMIT)
                pending.append((entry, body))
    require(len(pending) <= 1, D.UNKNOWN_COMMIT)
    if pending:
        handle, body = pending[0]
    else:
        signed = source.attest(scratch=scratch)
        body = dict(kind=RECORD, request=source.body, signed=signed)
        handle = fleet.prepare('DynPublication', 'Ack', body, deadline=min(budget.deadline,
                              time.monotonic()+fleet.run['limits']['rpc_submit_deadline_ms']/1000))
    job = J.job(envelope.open_envelope(source.body['original']['job'])['_body'], fleet.run)
    reply = send_original(fleet, handle, peer=source.peer)
    require(reply['status'] == int(D.OK), D(reply['status']))
    answer = cbor.decode(reply['body'])
    require(type(answer) is dict and set(answer) == {'revision','receipt'}
            and type(answer['revision']) is int and answer['revision'] > 0, D.REFUSED_RECEIPT)
    verify_receipt(fleet.run, job['run_object_cid'], source.body['block'], source.body,
                   body['signed'], answer['receipt'])
    budget.check()
    # The elected Ack can precede adoption of its control head. Preserve this
    # exact signed operation until poll observes the committed receipt there.
    return answer
