"""Public sealed run and signed donor inputs consumed by the M1 gate."""
from pathlib import Path
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.data.tiles import CorpusManifest
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D
from ops.fleet.artifacts.ceremony import validate_run_dir
from ops.fleet.artifacts.layout import RUN_DIR_FILES, TILE_DIR
from ops.fleet.artifacts.v2 import V2_FILES
from ops.qual.dyn_fin.causal_check import read_bytes
from ops.qual.dyn_fin.causal_upload import UploadObservation


def copy_public_run(run_dir, out, oracle):
    """Copy only the public verifier inputs and validate against the observer's original anchors."""
    run_dir, out = Path(run_dir).absolute(), Path(out).absolute()
    require(oracle.run['v'] == 2 and oracle.run['execution_profile'] in ('cpu', 'sim'), D.REFUSED_POLICY)
    require(not any(p.is_symlink() for p in (run_dir, *run_dir.parents, run_dir/TILE_DIR, *out.parents)),
        D.REFUSED_AUTH)
    out.mkdir(mode=0o700)
    optional = ('admission-asn.cbor', 'bootstrap-contributors.cbor', 'cluster-geneses.cbor')
    for name in RUN_DIR_FILES + V2_FILES + tuple(name for name in optional if (run_dir/name).exists()):
        (out/name).write_bytes(read_bytes(run_dir/name, 1 << 20))
    for name, original in (('root.pub', oracle.anchors.root_pubkey),
            ('cluster-genesis.cbor', oracle.anchors.cluster_genesis_env),
            ('control-service-cert.cbor', oracle.anchors.control_service_cert_env),
            ('run-object.cbor', oracle.run_env)):
        require(read_bytes(out/name, 1 << 20) == original, D.WRONG_RUN)
    manifest = CorpusManifest(read_bytes(out/'corpus-manifest.cbor', 1 << 20), oracle.anchors.control_pubkey)
    tiles = out/TILE_DIR
    tiles.mkdir()
    for tile in manifest.body['tiles']:
        name = tile['cid'].hex()+'.bin'
        (tiles/name).write_bytes(read_bytes(run_dir/TILE_DIR/name, 1 << 20))
    verified = validate_run_dir(out, now_ms=time.time_ns()//1_000_000)
    require(verified['ok'] is True and verified['v2_acceptance'] == 'verified'
        and verified['run_object_cid'] == ids.cid(oracle.run_env), D.REFUSED_AUTH)
    return ids.sha256(oracle.run_env).hex()


def snapshot_evidence(cut, put):
    """Keep the signed head and the exact snapshot it commits."""
    head = S.CONTROL_HEAD.decode(envelope.open_envelope(cut.head_env)['body'])
    bundle = cut.blob(head['head_bundle_cid'])
    snapshot = cut.blob(S.HEAD_BUNDLE.decode(bundle)['snapshot_cid'])
    return dict(control_head=put(cut.head_env), head_bundle=put(bundle), snapshot=put(snapshot),
        crl=put(cut.blob(head['crl_cid'])))


def authorization(upload, put):
    """Reference the original signed bytes from a live, linked donor observation."""
    require(type(upload) is UploadObservation, D.REFUSED_AUTH)
    progress = upload.progress
    cut = progress.checked
    pid = progress.participant_id
    require(pid == cut.run['cpu_ownership']['initial_holder'], D.REFUSED_BINDING)
    session = M.SESSION_RECORD.decode(cut.row('members', '0', 'sess/'+pid, M.SESSION_RECORD))
    member = M.PARTICIPANT_RECORD.decode(cut.row('members', '0', 'part/'+pid, M.PARTICIPANT_RECORD))
    reply = envelope.verify('join-reply', progress.reply, cut.control_pubkey).body
    require(ids.cid(reply['join_cert']) == progress.certificate_cid and len(session['rank_baseline']) == 1,
        D.REFUSED_RECEIPT)
    return dict(**snapshot_evidence(cut, put), join_reply=put(progress.reply),
        node_pubkey=put(member['node_pubkey']), join_certificate=put(reply['join_cert']),
        incarnation=reply['incarnation'], join_request=put(progress.request),
        signed_upload=put(upload.contribution.signed),
        upload_source_sha256=upload.contribution.checked.native_source_digest.hex(),
        progress_heartbeat=put(progress.heartbeat),
        rank_progress_before=session['rank_baseline'][0])


def _snapshot_rows(head, bundle_raw, raw):
    from mesh.control.heads import V2_SNAPSHOT_BYTES

    require(type(bundle_raw) is bytes and ids.cid(bundle_raw) == head['head_bundle_cid'], D.REFUSED_DIGEST)
    bundle = S.HEAD_BUNDLE.decode(bundle_raw)
    require(type(raw) is bytes and ids.cid(raw) == bundle['snapshot_cid'] and bundle['seq'] == head['seq']
        and bundle['snapshot_commitments'] == {name: head[name] for name in S.SNAPSHOT_FIELDS},
        D.REFUSED_DIGEST)
    elements = cbor.decode(raw, max_size=V2_SNAPSHOT_BYTES)
    require(S.snapshot_bytes(elements) == raw and len(elements) == bundle['snapshot_count'], D.REFUSED_RECEIPT)
    return {(e['domain'], e['partition'], e['k']): e['row'] for e in elements}


def _public_snapshot(out, auth, oracle):
    from mesh.control.heads import V2_SNAPSHOT_BYTES
    from ops.qual.dyn_fin.m1 import evidence_bytes

    require(type(auth) is dict and {'control_head', 'crl', 'head_bundle', 'snapshot'} <= auth.keys(),
        D.REFUSED_RECEIPT, 'missing signed snapshot')
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head',
        evidence_bytes(out, auth['control_head']), oracle.anchors.control_pubkey).body_bytes)
    crl = evidence_bytes(out, auth['crl'])
    require(S.binding_of(head) == oracle.anchors.binding and head['run_object_cid'] == ids.cid(oracle.run_env)
        and head['crl_cid'] == ids.cid(crl), D.WRONG_RUN)
    bundle_raw = evidence_bytes(out, auth['head_bundle'], limit=V2_SNAPSHOT_BYTES)
    raw = evidence_bytes(out, auth['snapshot'], limit=V2_SNAPSHOT_BYTES)
    return head, crl, _snapshot_rows(head, bundle_raw, raw)


def verify_public_progress(out, auth, *, run_sha256, root_sha256, causal_steps=None):
    """Authenticate the donor Join, signed packet and R1 under the original public run."""
    from mesh.participant.session import crl_trust
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from ops.qual.dyn_fin.causal_check import external_oracle
    from ops.qual.dyn_fin.causal_heartbeat import verify_snapshot_ack
    from ops.qual.dyn_fin.causal_join import verify_snapshot_join
    from ops.qual.dyn_fin.m1 import evidence_bytes

    required = {'control_head', 'head_bundle', 'snapshot', 'crl', 'join_certificate', 'incarnation', 'node_pubkey',
        'join_request', 'join_reply', 'signed_upload', 'progress_heartbeat', 'rank_progress_before'}
    require(type(auth) is dict and required <= auth.keys(), D.REFUSED_RECEIPT)
    directory = out/'artifacts'
    oracle = external_oracle(directory)
    require(ids.sha256(oracle.anchors.root_pubkey).hex() == root_sha256
        and ids.sha256(oracle.run_env).hex() == run_sha256, D.WRONG_RUN)
    head, crl, rows = _public_snapshot(out, auth, oracle)
    trust = crl_trust(oracle.anchors, None, crl, head['time_unix_ms'],
        clock=lambda: time.time_ns()//1_000_000, max_skew_ms=oracle.run['timing']['max_skew'])
    donor = oracle.run['cpu_ownership']['initial_holder']
    key = evidence_bytes(out, auth['node_pubkey'])
    require(len(key) == 32 and ids.participant_id(key) == donor and type(auth['incarnation']) is int
        and auth['incarnation'] == 1, D.REFUSED_BINDING)
    request, joined = verify_snapshot_join(oracle.run, rows, oracle.anchors.control_pubkey, trust,
        participant_id=donor, request=evidence_bytes(out, auth['join_request']),
        reply=evidence_bytes(out, auth['join_reply']))
    require(joined.reply['join_cert'] == evidence_bytes(out, auth['join_certificate']), D.REFUSED_RECEIPT)
    signed = evidence_bytes(out, auth['signed_upload'])
    upload = CONTRIBUTION.decode(envelope.verify('trunk-contribution', signed, key).body_bytes)
    heartbeat = M.HEARTBEAT.decode(envelope.verify('heartbeat',
        evidence_bytes(out, auth['progress_heartbeat']), key).body_bytes)
    require(all(S.binding_of(body) == oracle.anchors.binding for body in (request, upload, heartbeat))
        and request['node_pubkey'] == key
        and [p['digest'] for p in oracle.run['packages']] == [request['package_digest']]
        and all((body['participant_id'], body['incarnation']) == (donor, 1) for body in (upload, heartbeat)),
        D.REFUSED_BINDING)
    steps = S.cpu_qualification_steps(oracle.run)
    require(type(auth['rank_progress_before']) is int and auth['rank_progress_before'] == 0
        and heartbeat['rank_progress'] == [steps]
        and (upload['sequence'], upload['actual_tokens']) == (1, 7*steps), D.REFUSED_RECEIPT)
    session_raw = rows.get(('members', '0', 'sess/'+donor))
    require(session_raw is not None, D.REFUSED_RECEIPT)
    session = M.SESSION_RECORD.decode(session_raw)
    require(session['incarnation'] == 1 and session['rank_baseline'] == [auth['rank_progress_before']]
        and session['rank_progress'] == heartbeat['rank_progress'], D.REFUSED_RECEIPT)
    verify_snapshot_ack(rows, oracle.anchors.binding, heartbeat, session)
    if causal_steps is not None:
        join = _step(causal_steps, 'signed_join')
        require(join.get('participant_id') == donor
            and join.get('request') == auth['join_request'] and join.get('reply') == auth['join_reply']
            and join.get('certificate_cid') == ids.cid(joined.reply['join_cert']).hex(),
            D.REFUSED_RECEIPT, 'exported Join differs from the committed donor admission')
        progress = _step(causal_steps, 'progress_heartbeat')
        require(progress.get('signed') == auth['progress_heartbeat']
            and type(progress.get('sequence')) is int and progress['sequence'] == heartbeat['sequence'],
            D.REFUSED_RECEIPT, 'exported heartbeat differs from its committed R1 acknowledgment')
    verified = validate_run_dir(directory, now_ms=time.time_ns()//1_000_000)
    require(verified['ok'] is True and verified['v2_acceptance'] == 'verified'
        and verified['run_object_cid'] == ids.cid(oracle.run_env), D.REFUSED_AUTH)

    return oracle, head, crl, rows, signed


def verify_public_authorization(out, auth, *, run_sha256, root_sha256, causal_steps):
    from ops.qual.dyn_fin.causal_fold import folded_capture

    oracle, head, crl, rows, signed = verify_public_progress(out, auth,
        run_sha256=run_sha256, root_sha256=root_sha256, causal_steps=causal_steps)
    home, block, fold_fetch = _verify_public_fold(out, auth.get('fold'), oracle, head, crl, rows, signed, causal_steps)
    payload = _verify_public_work(out, oracle.run, rows, signed, causal_steps)
    capture = _verify_public_parameters(out, oracle, auth, payload, causal_steps)
    folded = folded_capture(oracle.run, capture, rows['ownership', home, 'head/0'], block, fold_fetch)
    _verify_public_install(out, oracle, home, block, causal_steps, auth.get('install'), folded)
    return oracle


def verify_requested_recipe(directory, oracle, steps, *, hidden=None):
    """Return the CPU configuration committed by the original RunObject."""
    raw = read_bytes(directory/'training-recipe.cbor', S.CONTROL_BYTES)
    recipe = S.validate_cpu_recipe(S.CPU_RECIPES.decode(raw), run_object=oracle.run)
    require(type(steps) is int and steps in (3, 4) and recipe['steps'] == steps
        and oracle.run['execution_profile'] == 'cpu' and S.cpu_lifetime_tokens(oracle.run) == 8*steps,
        D.REFUSED_POLICY, 'requested CPU profile differs from the signed recipe or lifetime budget')
    model = oracle.run['model']
    raw_shape = read_bytes(directory/'model-shape.cbor', S.CONTROL_BYTES)
    require(ids.cid(raw_shape) == model['shape_cid'], D.REFUSED_DIGEST,
        'model shape differs from the signed CPU run')
    shape = S.CPU_MODEL_SHAPE.decode(raw_shape)
    require(hidden is None or shape['hidden'] == hidden, D.REFUSED_POLICY,
        'requested CPU embedding width differs from the signed shape')
    require((shape['shape_id'], shape['sequence_length']) == (model['shape_id'], model['sequence_length']),
        D.REFUSED_BINDING, 'model shape differs from the signed CPU dimensions')
    return dict(execution_profile=recipe['execution_profile'], steps=recipe['steps'], adapter_rank=model['adapter_rank'],
        shape_id=shape['shape_id'], sequence_length=shape['sequence_length'], hidden=shape['hidden'], vocab=shape['vocab'])


def verify_public_transcript(out, transcript, *, requested_steps=None, requested_hidden=None):
    oracle = verify_public_authorization(out, transcript.get('authorization'),
        causal_steps=transcript.get('causal_steps_observed'), run_sha256=transcript['baseline']['run_object_sha256'],
        root_sha256=transcript.get('root_pubkey_sha256'))
    config = None if requested_steps is None else verify_requested_recipe(out/'artifacts', oracle, requested_steps, hidden=requested_hidden)
    subjects = {s['participant_id'] for s in oracle.run['cpu_execution']['subjects']}
    exported = transcript.get('participant_progress')
    original = transcript['baseline'].get('progress_sha256')
    require(len(subjects) == 2 and isinstance(exported, dict) and isinstance(original, dict)
        and exported.keys() == original.keys() == subjects, D.REFUSED_RECEIPT,
        'both original participant progress observations are required')
    histories = {pid: verify_progress_export(out, oracle, pid, exported[pid], original[pid])
        for pid in subjects}
    verify_public_faa_installs(out, oracle, transcript.get('faa_installs'),
        transcript['baseline'].get('faa_install_sha256'), histories)
    donor = oracle.run['cpu_ownership']['initial_holder']
    terminal = verify_public_drain_wire(out, oracle, _step(transcript['causal_steps_observed'], 'drain_handoff_leave'),
        progress_sequence=exported[donor]['heartbeat_sequence'])
    history = {key: work for rows in histories.values() for key, work in rows.items()}
    require(terminal == history, D.REFUSED_RECEIPT, 'terminal completed work differs from participant progress')
    return config


def verify_progress_export(out, oracle, pid, row, original):
    """Replay a participant's exported numerical steps on its own signed head."""
    from mesh.data.cpu_corpus import payloads
    from mesh.participant.session import crl_trust
    from mesh.runtime.cpu_handoff import subject
    from ops.qual.dyn_fin.causal_work import replay_work
    from ops.qual.dyn_fin.causal_heartbeat import verify_snapshot_ack
    from ops.qual.dyn_fin.causal_join import verify_snapshot_join
    from ops.qual.dyn_fin.m1 import evidence_bytes

    fields = {'native_source', 'request', 'reply', 'heartbeat', 'before', 'after'}
    require(isinstance(row, dict) and isinstance(original, dict) and original.keys() == fields
        and all(isinstance(row.get(k), dict) and row[k].get('sha256') == original[k] for k in fields),
        D.REFUSED_RECEIPT, 'progress bytes differ from the live participant observation')
    _, head, rows, fetch, _ = _native_snapshot(out, oracle, row['native_source'])
    trust = crl_trust(oracle.anchors, None, fetch(head['crl_cid']), head['time_unix_ms'],
        clock=lambda: time.time_ns()//1_000_000, max_skew_ms=oracle.run['timing']['max_skew'])
    _, joined = verify_snapshot_join(oracle.run, rows, oracle.anchors.control_pubkey, trust,
        participant_id=pid, request=evidence_bytes(out, row['request']), reply=evidence_bytes(out, row['reply']))
    participant = subject(oracle.run, pid)
    steps = S.cpu_qualification_steps(oracle.run)
    key = participant['node_pubkey']
    heartbeat = M.HEARTBEAT.decode(envelope.verify('heartbeat', evidence_bytes(out, row['heartbeat']), key).body_bytes)
    require(row.get('certificate_cid') == ids.cid(joined.reply['join_cert']).hex()
        and (heartbeat['participant_id'], heartbeat['incarnation'], heartbeat['rank_progress']) == (pid, 1, [steps])
        and type(row.get('heartbeat_sequence')) is int and row['heartbeat_sequence'] == heartbeat['sequence'],
        D.REFUSED_RECEIPT, 'progress Join or R1 differs from the authenticated participant')
    session = rows.get(('members', '0', 'sess/'+pid))
    require(session is not None, D.REFUSED_RECEIPT)
    verify_snapshot_ack(rows, oracle.anchors.binding, heartbeat, M.SESSION_RECORD.decode(session))
    # The native export carries the eight tokens inside the signed manifest's
    # declared dependency. Resolve them with the live cut's corpus validator.
    bundle = S.HEAD_BUNDLE.decode(fetch(head['head_bundle_cid']))
    dependencies = cbor.decode(fetch(bundle['dependency_vector_cid']))
    tiles = payloads(oracle.run, dependencies, fetch, oracle.anchors.control_pubkey)

    def work_blob(cid):
        return tiles[cid] if cid in tiles else fetch(cid)

    replay = replay_work(oracle.run, rows, work_blob, oracle.anchors.control_pubkey, pid)
    for field in ('before', 'after'):
        require(evidence_bytes(out, row[field]) == replay[field+'_parameters'], D.REFUSED_DIGEST,
            'exported '+field+' tensor differs from the replayed parameters')
    require(row.get('numerical_digest') == replay['numerical_digest'].hex(), D.REFUSED_DIGEST)

    vectors = [row.get(k) for k in ('grant_ids', 'grants', 'results', 'receipts')]
    require(all(isinstance(v, list) and len(v) == steps for v in vectors), D.REFUSED_RECEIPT,
        'participant progress requires all original grants, results and completions')
    history = {}
    for seq, (rid, grant, result, receipt) in enumerate(zip(*vectors, strict=True), 1):
        partition, _, raw, completed = _committed_work_item(out, rows, pid, 1, seq, rid, grant, result, receipt)
        history['grants', partition, 'cpu-work/'+rid] = raw, completed
    require(type(row.get('productive_tokens')) is int
        and row['productive_tokens'] == replay['productive_unmasked_tokens'] == 7*steps, D.REFUSED_RECEIPT)
    return history


def verify_public_faa_installs(out, oracle, installs, commitments, histories):
    subjects = [subject['participant_id'] for subject in oracle.run['cpu_execution']['subjects']]
    required = {'faa/'+pid+'/'+name for pid in subjects for name in ('router', 'indexer')}
    require(len(subjects) == len(set(subjects)) == 2 and isinstance(installs, dict)
        and isinstance(commitments, dict) and installs.keys() == commitments.keys() == required,
        D.REFUSED_RECEIPT, 'the four original FAA installation records are required')
    for name in ('router', 'indexer'):
        records = []
        for pid in subjects:
            key = 'faa/'+pid+'/'+name
            records.append(verify_public_faa_install(out, oracle, installs[key], pid, name, commitments[key],
                work_history=histories[pid]))
        require(records[0] == records[1], D.REFUSED_RECEIPT, 'participants installed different FAA records')


def _step(steps, name):
    require(isinstance(steps, list), D.REFUSED_RECEIPT)
    matches = [row for row in steps if isinstance(row, dict) and row.get('step_id') == name]
    require(len(matches) == 1, D.REFUSED_RECEIPT, 'one exported ' + name + ' required')
    return matches[0]


def _committed_work_item(out, rows, pid, incarnation, seq, rid, grant, result, receipt):
    from ops.qual.dyn_fin.m1 import evidence_bytes

    require(isinstance(rid, str), D.REFUSED_RECEIPT)
    matches = [(partition, raw) for (domain, partition, key), raw in rows.items()
        if domain == 'grants' and key == 'cpu-work/'+rid]
    require(len(matches) == 1, D.REFUSED_RECEIPT, 'missing or ambiguous committed work result')
    partition, raw = matches[0]
    work = S.CPU_WORK_RESULT.decode(raw)
    require((work['participant_id'], work['incarnation'], work['capture_seq'], work['range_id'])
        == (pid, incarnation, seq, rid) and evidence_bytes(out, result) == raw
        and evidence_bytes(out, grant) == work['grant_bytes'], D.REFUSED_RECEIPT,
        'exported work differs from the committed grant or result')
    from ops.qual.dyn_fin.causal_work import original_completion
    completed = original_completion(rows, partition, work)
    require(evidence_bytes(out, receipt) == completed,
        D.REFUSED_RECEIPT, 'exported completion differs from the original receipt')
    return partition, work, raw, completed


def _verify_public_work(out, run, rows, signed, steps):
    """Join the exported grants and completions to the packet actually accepted at E2."""
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from ops.qual.dyn_fin.m1 import evidence_bytes

    upload = _step(steps, 'signed_upload')
    issued = _step(steps, 'issued_grant')
    complete = _step(steps, 'actual_token_complete')
    packet = CONTRIBUTION.decode(envelope.open_envelope(signed)['body'])
    raw = evidence_bytes(out, upload.get('payload'), limit=S.CPU_TRAINED_CONTRIBUTION.max_size)
    require(evidence_bytes(out, upload.get('signed')) == signed and ids.cid(raw) == packet['payload_cid']
        and ids.sha256(raw) == packet['payload_digest'], D.REFUSED_RECEIPT,
        'exported upload differs from the accepted signed packet')
    payload = S.CPU_TRAINED_CONTRIBUTION.decode(raw)
    ranges = payload['range_ids']
    require(len(ranges) == len(set(ranges)) == S.cpu_qualification_steps(run) and all(
        row.get('grant_ids') == ranges and row.get('grant_id') == ranges[0] for row in (issued, complete)),
        D.REFUSED_RECEIPT, 'exported grants differ from the accepted ranges')
    vectors = (issued.get('grants'), complete.get('results'), complete.get('receipts'),
        payload['work_cids'], payload['completion_cids'])
    require(all(isinstance(vector, list) and len(vector) == len(ranges) for vector in vectors),
        D.REFUSED_RECEIPT, 'each range needs its original grant, result and completion')
    tokens = 0
    for seq, (rid, grant, result, receipt, work_cid, completion_cid) in enumerate(zip(ranges, *vectors), 1):
        _, work, raw_result, completed = _committed_work_item(out, rows, packet['participant_id'],
            packet['incarnation'], seq, rid, grant, result, receipt)
        require(ids.cid(raw_result) == work_cid and ids.cid(completed) == completion_cid,
            D.REFUSED_RECEIPT, 'work differs from the result or completion named by the signed packet')
        tokens += work['productive_unmasked_tokens']
    require(tokens == packet['actual_tokens'] and all(type(complete.get(field)) is int
        and complete[field] == tokens for field in ('actual_tokens', 'productive_tokens_observed')),
        D.REFUSED_RECEIPT, 'exported productive token count differs from the committed work')
    return raw


def _verify_public_parameters(out, oracle, auth, payload, steps):
    """Compare both reported tensors to the donor capture in the accepted packet."""
    from mesh.participant.backends.cpu import _bytes
    from mesh.runtime.fleet_cpu_contribution import decode_payload, decoded_scope
    from ops.qual.dyn_fin.m1 import evidence_bytes

    change = _step(steps, 'trained_parameter_change')
    upload = _step(steps, 'signed_upload')
    source = upload.get('source')
    head, _, _, fetch, _ = _native_snapshot(out, oracle, source)
    require(head == evidence_bytes(out, auth['control_head']), D.REFUSED_PREDECESSOR,
        'donor capture must use the signed progress head')

    run = oracle.run
    # A caller may have decoded this packet against a different blob inventory.
    with decoded_scope():
        _, capture, candidate, _, _ = decode_payload(payload, run=run, fetch=fetch, include_vector=False)
    for name, tensor in (('before', candidate.initial), ('after', candidate.model.weight)):
        raw = evidence_bytes(out, change.get(name), limit=run['state_paging']['max_state_bytes'])
        require(raw == _bytes(tensor) and change.get(name+'_sha256') == ids.sha256(raw).hex(),
            D.REFUSED_DIGEST, 'reported '+name+' parameters differ from the accepted donor capture')
    require(source['sha256'] == auth.get('upload_source_sha256'), D.REFUSED_RECEIPT,
        'contribution source differs from the original donor export')
    return capture


def _verify_public_fold(out, fold, oracle, progress_head, progress_crl, progress_rows, signed, causal_steps):
    """Resolve the donor packet in the committed E2 block and aggregation."""
    from mesh.control.genesis import verify_route_spec
    from mesh.participant.session import crl_trust
    from mesh.runtime.accepted_cut_oracle import verify_fold_replicas
    from mesh.runtime.backbone.dyn_handlers import publication
    from ops.qual.dyn_fin.causal_fold import frame_served, verify_aggregation_input
    from ops.qual.dyn_fin.m1 import evidence_bytes

    head, crl, rows = _public_snapshot(out, fold, oracle)
    require(head['seq'] > progress_head['seq'], D.REFUSED_PREDECESSOR,
        'the E2 fold must follow the signed input')
    if head['seq'] == progress_head['seq'] + 1:
        require(head['predecessor_digest'] == ids.sha256(S.CONTROL_HEAD.encode(progress_head)),
            D.REFUSED_PREDECESSOR)
    crl_trust(oracle.anchors, (progress_crl, progress_head['time_unix_ms']), crl, head['time_unix_ms'],
        clock=lambda: time.time_ns()//1_000_000, max_skew_ms=oracle.run['timing']['max_skew'])
    routes = evidence_bytes(out, fold.get('routes'), limit=1 << 20)
    require(ids.cid(routes) == oracle.run['route_map_cid'], D.REFUSED_DIGEST)
    routes = cbor.decode(routes)
    verify_route_spec(oracle.run, routes)
    home = S.ownership_home(oracle.run, routes, 0)
    aggregate = rows.get(('ownership', home, 'aggregation/0/2'))
    block_raw = rows.get(('ownership', home, 'head/0'))
    prior = progress_rows.get(('ownership', home, 'head/0'))
    require(prior is not None and aggregate is not None and block_raw is not None, D.REFUSED_RECEIPT)
    donor = oracle.run['cpu_ownership']['initial_holder']
    block = publication.HEAD.decode(block_raw)
    require((block['block'], block['term'], block['fold_seq']) == (0, 1, 2)
        and block['previous_head_digest'] == ids.sha256(prior)
        and block['consumed_vector'] == [dict(stream_id=donor, seq=1)], D.REFUSED_RECEIPT)

    # Reopen the physical signer authorizations at the original fold cut.
    q = publication.fold_q(donor, 1, S.cpu_qualification_steps(oracle.run), 0, partition=home)
    step = _step(causal_steps, 'two_copy_receipt_fold_head')
    source = step.get('native_source')
    require(isinstance(source, dict) and isinstance(source.get('sha256'), str)
        and source['sha256'] == fold.get('native_source_sha256'), D.REFUSED_RECEIPT,
        'fold source differs from the original live E2 observation')
    native_head, _, _, fetch, _ = _native_snapshot(out, oracle, source)
    require(native_head == evidence_bytes(out, fold['control_head']), D.REFUSED_RECEIPT,
        'fold source must carry the signed E2 head')
    verify_aggregation_input(oracle.run, S.AGGREGATION_SET.decode(aggregate), donor, signed, prior, fetch)
    imported = verify_fold_replicas(oracle.run, head, oracle.anchors.control_pubkey, rows, fetch, home, block,
        expected_fold_q=q)
    receipt = publication.RECEIPT_SET.decode(imported)
    refs = step.get('receipts')
    require(receipt.get('q') == q and receipt['count'] == step.get('copies') == 2
        and isinstance(refs, list) and len(refs) == 2
        and step.get('receipt_relay_ids') == [peer.hex() for peer in receipt['replica_ids']]
        and evidence_bytes(out, step.get('head')) == block_raw
        and [evidence_bytes(out, ref) for ref in refs] == receipt['receipt_bytes'],
        D.REFUSED_RECEIPT, 'exported E2 head and replicas must match the original fold receipts')
    signer = next(subject['node_pubkey'] for subject in oracle.run['cpu_execution']['subjects']
        if subject['participant_id'] == donor)
    for frame_field, count_field, source in (
            ('base_frame', 'committed_G_before', publication.HEAD.decode(prior)),
            ('fold_frame', 'committed_G_after', block)):
        frame = evidence_bytes(out, step.get(frame_field), limit=publication.BULK_LIMIT)
        served = frame_served(source, frame, binding=oracle.anchors.binding, signer=signer)
        require(type(step.get(count_field)) is int and step[count_field] == served,
            D.REFUSED_RECEIPT, 'exported G sample differs from the committed frame')
    require(step['committed_G_before'] < step['committed_G_after'], D.REFUSED_RECEIPT,
        'committed G did not advance at E2')
    return home, block_raw, fetch


def _native_snapshot(out, oracle, reference):
    from mesh.runtime.accepted_cut_export import MAX_BYTES
    from ops.qual.dyn_fin.m1 import evidence_bytes

    source = evidence_bytes(out, reference, limit=MAX_BYTES)
    return decode_native_snapshot(oracle, source)


def decode_native_snapshot(oracle, source):
    from mesh.runtime.accepted_cut_export import unpack_with_reads

    head_env, blobs, reads = unpack_with_reads(source)
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head', head_env, oracle.anchors.control_pubkey).body_bytes)
    require(reads and S.binding_of(head) == oracle.anchors.binding
        and head['run_object_cid'] == ids.cid(oracle.run_env), D.REFUSED_BINDING)

    def fetch(cid):
        raw = blobs.get(cid)
        require(raw is not None, D.REFUSED_RECEIPT, 'native source is missing a committed object')
        return raw  # unpack_with_reads verified every CID.

    bundle = fetch(head['head_bundle_cid'])
    committed = S.HEAD_BUNDLE.decode(bundle)
    rows = _snapshot_rows(head, bundle, fetch(committed['snapshot_cid']))
    # unpack_with_reads checked every supplied object's size and CID. Check
    # the reverse direction too, including objects unused by this fact.
    for field in S.SNAPSHOT_FIELDS:
        fetch(head[field])
    S.source_vector_bytes(cbor.decode(fetch(committed['source_vector_cid'])))
    dependencies = cbor.decode(fetch(committed['dependency_vector_cid']))
    S.dependency_vector_bytes(dependencies)
    for entry in dependencies:
        fetch(entry['cid'])
    fetch(S.POLICY_COPIES.decode(fetch(head['policy_cid']))['orders_cid'])
    return head_env, head, rows, fetch, reads


def verify_public_faa_install(out, oracle, row, participant, name, commitment, *, work_history=None):
    """Match the exported physical readback to the participant's signed source."""
    from ops.qual.dyn_fin.causal_faa import check_install_time, check_installed_bytes, signed_readback, verify_settlement
    from ops.qual.dyn_fin.m1 import evidence_bytes

    require(type(row) is dict, D.REFUSED_RECEIPT, 'missing FAA installation evidence')
    signed = evidence_bytes(out, row.get('signed'), limit=64 << 10)
    source = row.get('native_source')
    require(isinstance(commitment, dict) and isinstance(source, dict)
        and source.get('sha256') == commitment.get('native_source'), D.REFUSED_RECEIPT,
        'FAA native source differs from the original live installer observation')
    head_env, head, rows, fetch, _ = _native_snapshot(out, oracle, source)
    subject, body = signed_readback(oracle, signed, participant, ids.cid(head_env))
    require(body['name'] == name, D.REFUSED_BINDING, 'signed FAA readback names another kernel')
    check_install_time(oracle.run, subject, body['observed_unix_ms'], head['time_unix_ms'])
    raw = evidence_bytes(out, row.get('record'), limit=S.FAA_RECORD_V2.max_size)
    require(rows.get(('services', '0', 'faa/'+name)) == raw and ids.sha256(raw) == body['record_digest'],
        D.REFUSED_RECEIPT, 'FAA readback must use its original committed record')
    record = S.FAA_RECORD_V2.decode(raw)
    require((record['name'], record['term'], record['version'], record['settlement']) == (name, 2, 1, 'canonical'),
        D.REFUSED_PREDECESSOR)
    state = evidence_bytes(out, row.get('state'), limit=S.BULK_BYTES)
    check_installed_bytes(oracle.run, body, record, evidence_bytes(out, row.get('metadata'), limit=64 << 10),
        state, oracle.anchors.control_pubkey)

    def service_row(key, schema):
        data = rows.get(('services', '0', key))
        require(data is not None, D.REFUSED_RECEIPT, 'FAA settlement lacks committed '+key)
        return data

    verify_settlement(oracle.run, name, record, state, service_row, fetch)
    require(ids.sha256(signed).hex() == commitment.get('signed_readback'), D.REFUSED_RECEIPT,
        'export differs from the original signed FAA readback')
    if work_history is not None:
        from ops.qual.dyn_fin.causal_work import completed_work_history
        require(completed_work_history(rows, participant_id=participant) == work_history, D.REFUSED_RECEIPT,
            'FAA installation cut differs from the original completed work')
    return raw


def _verify_public_install(out, oracle, home, block, steps, original, folded):
    """Rebuild E2 from its signed frame and pages and match the receiver's physical readback."""
    from mesh.runtime.cpu_handoff import state_from_head
    from ops.qual.dyn_fin.causal_install import check_physical_state, signed_readback
    from ops.qual.dyn_fin.m1 import evidence_bytes

    step = _step(steps, 'second_participant_sync_install')
    head_env, head, rows, fetch, _ = _native_snapshot(out, oracle, step.get('native_source'))
    require(rows.get(('ownership', home, 'head/0')) == block
        and step.get('installed_head_sha256') == ids.sha256(block).hex(), D.REFUSED_RECEIPT,
        'installer source must commit the original E2 block')
    run = oracle.run
    receivers = [s['participant_id'] for s in run['cpu_execution']['subjects']
        if s['participant_id'] != run['cpu_ownership']['initial_holder']]
    require(len(receivers) == 1, D.REFUSED_AUTH)
    subject, body = signed_readback(oracle, evidence_bytes(out, step.get('signed_readback'), limit=64 << 10),
        participant_id=receivers[0], source_cid=ids.cid(head_env))
    require(body['head_digest'] == ids.sha256(block), D.REFUSED_PREDECESSOR)
    require(body['observed_unix_ms'] >= head['time_unix_ms'] - run['timing']['max_skew'], D.HEAD_SKEW)
    state = state_from_head(run, block, fetch)
    limit = run['state_paging']['max_state_bytes']
    physical = evidence_bytes(out, step.get('installed_state'), limit=limit)
    require(physical == state.to_bytes() == folded.to_bytes()
        and physical == evidence_bytes(out, step.get('committed_state'), limit=limit),
        D.REFUSED_DIGEST, 'installed bytes differ from the state in the committed E2 frame')
    check_physical_state(run, subject, body, physical, state)
    require(original == dict(native_source_sha256=step['native_source']['sha256'],
        signed_readback_sha256=step['signed_readback']['sha256']), D.REFUSED_RECEIPT,
        'installation evidence differs from the original receiver observation')


def native_health_reads(reads):
    for raw in reads:
        item = cbor.decode(raw)
        require(isinstance(item, dict) and set(item) == {'request', 'auth', 'result', 'serving_peer'}
            and all(isinstance(value, bytes) for value in item.values()), D.RECORD_REJECTED)
        yield item


def _verify_health_relay(oracle, head, rows, fetch, source):
    """Reopen the serving relay's certified membership and lease on the Get cut."""
    from mesh.control import heads
    from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
    from mesh.participant.session import crl_trust

    peer = source['peer_id']
    trust = crl_trust(oracle.anchors, None, fetch(head['crl_cid']), head['time_unix_ms'],
        clock=lambda: time.time_ns()//1_000_000, max_skew_ms=oracle.run['timing']['max_skew'])
    relays = S.RELAY_SET.decode(envelope.verify('relay-set', fetch(head['relay_set_cid']),
        lambda kid: trust.control_service_key(head['lineage_id'], kid)).body_bytes)
    require(S.binding_of(relays) == oracle.anchors.binding, D.WRONG_RUN)
    record = next((r for r in relays['entries'] if r['peer_id'] == peer), None)
    require(record is not None and record['term'] == source['term']
        and record['role_cert_cid'] == source['role_cert_cid']
        and source['operator_cert_cid'] in record['certificates'], D.REFUSED_AUTH,
        'serving relay differs from the signed RelaySet')
    trust.add_operator(fetch(source['operator_cert_cid']))
    role = trust.verify_role(fetch(record['role_cert_cid']), node_pubkey=source['pubkey'],
        handshake_peer_id=peer, role='relay')
    dependencies = cbor.decode(fetch(source['dependencies']))
    S.dependency_vector_bytes(dependencies)
    policy = heads.validate_relay_operator_dependencies(source, dependencies, fetch)
    require(role.body['operator_id'] == record['operator_id'] and record['operator_id'] in policy['operator_ids'],
        D.ROLE_DENIED, 'serving relay operator is ineligible')
    auth = rows.get(('relays', '0', S.rest('relay-auth', peer)))
    session = rows.get(('relays', '0', S.rest('relay-sess', peer)))
    require(auth is not None and session is not None and ('relays', '0', 'fence/relay/'+peer.hex()) not in rows,
        D.REFUSED_AUTH, 'serving relay lacks an unfenced authorization and session')
    auth, session = RELAY_AUTH.decode(auth), RELAY_SESSION.decode(session)
    require(auth['pubkey'] == source['pubkey'] and all(auth[key] == session[key] == source[key]
        for key in ('peer_id', 'term', 'lease_id')), D.REFUSED_AUTH, 'serving relay lease differs from eligibility')


def verify_health_response(oracle, snapshot, original, response):
    """Authenticate the distinct reply to the peer's original signed Get."""
    from mesh.control.heads import validate_dependency_availability, validate_source_dependencies
    from mesh.identity.signing import _rpc_schema
    from mesh.runtime.cpu_handoff import subject

    head_env, head, rows, fetch, _ = snapshot
    peer, request, auth = original['serving_peer'], original['request'], original['auth']
    body = S.READ_REQUEST_V2.decode(request)
    require(S.binding_of(body) == oracle.anchors.binding and body['head_cid'] == ids.cid(head_env)
        and body['kind'] == 'relay-eligibility' and body['selector']['peer_id'] == peer
        and body['incarnation'] == 1 and body['participant_id'] != oracle.run['cpu_ownership']['initial_holder'],
        D.REFUSED_BINDING)
    observer = subject(oracle.run, body['participant_id'])
    wrapper = envelope.verify('rpc-auth', auth, observer['node_pubkey'])
    _rpc_schema(wrapper.body)
    require(S.binding_of(wrapper.body) == oracle.anchors.binding and wrapper.body['method'] == 'Get'
        and (wrapper.body['participant_id'], wrapper.body['incarnation']) == (body['participant_id'], 1)
        and wrapper.body['payload_digest'] == ids.sha256(request) and wrapper.body['protocol_version'] == 1
        and wrapper.body['package_digest'] in [p['digest'] for p in oracle.run['packages']],
        D.REFUSED_BINDING, 'Get authorization differs from the signed CPU run or health request')
    source_key = S.rest('relay-eligibility', peer)
    raw_source = rows.get(('relays', '0', source_key))
    require(raw_source is not None, D.REFUSED_RECEIPT, 'missing committed relay eligibility')
    source = S.RELAY_ELIGIBILITY_SOURCE.decode(raw_source)
    require(source['binding'] == oracle.anchors.binding and source['peer_id'] == peer
        and source['status'] == 'live' and source['fence'] == bytes(32), D.REFUSED_AUTH)
    _verify_health_relay(oracle, head, rows, fetch, source)
    bundle = S.HEAD_BUNDLE.decode(fetch(head['head_bundle_cid']))
    # The Get cites the accepted bundle's dependency vector. The relay's
    # signature alone cannot establish that its exported cut retained it.
    dependencies = cbor.decode(fetch(bundle['dependency_vector_cid']))
    validate_dependency_availability(dependencies, fetch)
    validate_source_dependencies([dict(domain='relays', partition='0', k=source_key, row=raw_source)],
        dependencies, fetch, policy_cid=head['policy_cid'], run_object=oracle.run)
    vectors = cbor.decode(fetch(bundle['source_vector_cid']))
    relay_vectors = [v for v in vectors if (v['domain'], v['partition'], v['lineage_id']) ==
        ('relays', '0', body['lineage_id'])]
    require(len(relay_vectors) == 1 and source['source_revision'] <= relay_vectors[0]['revision'],
        D.REFUSED_RECEIPT, 'missing committed relay eligibility revision')
    proof = dict(relay_vectors[0], v=1, mode='row', bundle_cid=head['head_bundle_cid'],
        source_vector_cid=bundle['source_vector_cid'], dependency_vector_cid=bundle['dependency_vector_cid'])

    def observed_at(raw):
        result = S.READ_RESULT_V2.decode(raw)
        signed = result.pop('relay_read', None)
        require(isinstance(signed, bytes), D.REFUSED_RECEIPT, 'missing relay health signature')
        att = S.RELAY_READ_ATTESTATION.decode(envelope.verify('relay-read-attestation', signed,
            ids.pubkey_from_peer_id(peer)).body_bytes)
        require(S.binding_of(att) == oracle.anchors.binding and att['serving_peer'] == att['peer_id'] == peer
            and att['head_cid'] == body['head_cid'] and att['request_cid'] == ids.cid(request)
            and att['request_auth_digest'] == ids.sha256(wrapper.body_bytes)
            and att['result_digest'] == ids.sha256(S.READ_RESULT_V2.encode(result)),
            D.REFUSED_RECEIPT, 'relay health signature differs from the retained wire bytes')
        require(all(result[k] == value for k, value in body.items()) and result['proof'] == proof
            and result.get('record_cid') == ids.cid(raw_source) and result.get('record_bytes', raw_source) == raw_source
            and all(att[k] == source[k] for k in ('role_cert_cid', 'term', 'lease_id'))
            and att['source_revision'] == proof['revision'], D.REFUSED_RECEIPT,
            'health reply differs from the committed relay eligibility')
        return att['observed_unix_ms']

    original_ms, response_ms = observed_at(original['result']), observed_at(response)
    require(original_ms < response_ms, D.REFUSED_RECEIPT,
        'relay health requires a later signed reply to the new Get')
    _verify_health_adopter(oracle, snapshot, observer, wrapper.body, response_ms)
    # On this loopback fleet both signed observations use the head publisher's
    # clock. Reopen the same B4.6 freshness interval as the live HeadKeeper.
    timing = oracle.run['timing']
    require(original_ms >= head['time_unix_ms'] - timing['max_skew'], D.HEAD_SKEW,
        'relay health observation predates the signed head')
    require(response_ms <= head['time_unix_ms'] + timing['T_stale'] + timing['max_skew'], D.HEAD_STALE,
        'signed head expired before the relay health reply')
    return body, observer


def _verify_health_adopter(oracle, snapshot, observer, auth, response_ms):
    """Reopen the Get signer's authority at the time the relay signed its reply."""
    _, head, rows, fetch, _ = snapshot
    pid, inc = auth['participant_id'], auth['incarnation']
    member_raw, term_raw, session_raw = (rows.get(('members', '0', name+'/'+pid))
        for name in ('part', 'pterm', 'sess'))
    require(all(raw is not None for raw in (member_raw, term_raw, session_raw)), D.REFUSED_AUTH,
        'health cut lacks the adopter membership, term or session')
    member = M.PARTICIPANT_RECORD.decode(member_raw)
    term = M.PARTICIPANT_TERM.decode(term_raw)
    session = M.SESSION_RECORD.decode(session_raw)
    fence = S.rest('fence', pid, inc)
    require(all((row['participant_id'], row['incarnation']) == (pid, inc) for row in (member, term, session))
        and member['status'] == term['status'] == 'live' and not member.get('pending_revoke_id')
        and term['participant_term'] == member['term'] and member['node_pubkey'] == observer['node_pubkey']
        and not any(key == fence for _, _, key in rows),
        D.REFUSED_AUTH, 'health cut requires the unfenced live adopter')
    require(response_ms < session['fresh_until'], D.REFUSED_AUTH,
        'relay health reply falls outside the original adopter session')
    policy = S.POLICY_COPIES.decode(fetch(head['policy_cid']))
    S.validate_policy_binding(policy, oracle.run, oracle.run_env)
    package = auth['package_digest']
    require(policy['run_status'] != 'CLOSED' and member['package_digest'] == package
        and package not in policy['packages_revoked']
        and any(p['digest'] == package and p['valid_from_token'] == 0 for p in policy['packages']),
        D.REFUSED_PACKAGE, 'health cut does not authorize the adopter package')


def verify_public_drain_wire(out, oracle, step, *, progress_sequence=0):
    """Match the retired Issue and fresh relay reply to the donor's signed exit."""
    from mesh.data.grants import RANGE
    from mesh.discovery.source_schemas import validate_source_row
    from mesh.runtime import cpu_departure
    from mesh.control.controls import ORDER, PARTICIPANT_TERM
    from mesh.runtime.cpu_departure_evidence import verify_exit_record
    from mesh.runtime.fleet_drain import verify_retired_member
    from ops.qual.dyn_fin.causal_grant_probe import verified_issue, verify_issue_denial
    from ops.qual.dyn_fin.causal_departure import verify_operator_order, verify_retirement_projections
    from ops.qual.dyn_fin.causal_work import issued_tile, original_issue, work_manifest
    from ops.qual.dyn_fin.causal_process_exit import verify_declared_descendants
    from ops.qual.dyn_fin.m1 import evidence_bytes

    verify_issue_denial(evidence_bytes(out, step.get('issue_response'), limit=4096), step.get('denial_status'))
    issue_raw = evidence_bytes(out, step.get('original_issue'), limit=4096)
    issue = verified_issue(oracle.run, issue_raw, evidence_bytes(out, step.get('original_rpc_auth'), limit=4096))
    snapshot = _native_snapshot(out, oracle, step.get('denial_native_source'))
    _, head, rows, fetch, reads = snapshot
    rid = T.payload_hash(dict(issue, **oracle.anchors.binding)).hex()[:32]
    key = 'cpu-work/'+rid
    source_rows = [dict(domain=d, partition=p, k=k, row=raw) for (d, p, k), raw in rows.items()]
    matches = [row for row in source_rows if row['domain'] == 'grants' and row['k'] == key]
    require(len(matches) == 1, D.REFUSED_RECEIPT, 'drain Issue must identify one completed donor grant')
    # The production row validator checks the donor's signed work and its
    # exact Complete receipt, including the payload hash and affected keys.
    routes = cbor.decode(fetch(oracle.run['route_map_cid'])) if 'cluster_geneses_cid' in oracle.run else None
    validate_source_row(matches[0], run_object=oracle.run, source_rows=source_rows, route_spec=routes)
    work = S.CPU_WORK_RESULT.decode(matches[0]['row'])
    grant = RANGE.decode(work['grant_bytes'])
    original_issue(oracle.run, rows, fetch, matches[0]['partition'], grant)
    issued_tile(work_manifest(oracle.run, fetch, oracle.anchors.control_pubkey), grant)
    require(work['range_id'] == rid and 1 <= work['capture_seq'] <= S.cpu_qualification_steps(oracle.run)
        and issue_raw == cbor.encode({k: grant[k] for k in issue}),
        D.REFUSED_RECEIPT, 'drain Issue differs from the completed donor grant')
    request = evidence_bytes(out, step.get('relay_health_request'), limit=64 << 10)
    auth = evidence_bytes(out, step.get('relay_health_auth'), limit=4096)
    original = []
    for item in native_health_reads(reads):
        if (item['request'], item['auth'], item['serving_peer'].hex()) == (request, auth, step.get('relay_peer')):
            original.append(item)
    require(len(original) == 1, D.REFUSED_RECEIPT, 'drain health requires the original relay and Get')
    body, observer = verify_health_response(oracle, snapshot, original[0],
        evidence_bytes(out, step.get('relay_health_result'), limit=S.READ_RESULT_V2.max_size))

    # Losing a lease can deny this identical Issue at a healthy relay. The
    # same signed cut must also contain the adopter's ordered retirement.
    proof_ref = step.get('proof')
    require(isinstance(proof_ref, dict), D.REFUSED_RECEIPT, 'missing committed departure proof')
    proof_raw = evidence_bytes(out, proof_ref, limit=S.CONTROL_BYTES)
    proof = cpu_departure.PROOF.decode(envelope.verify('cpu-departure-proof', proof_raw,
        observer['node_pubkey']).body_bytes)
    retirement = cpu_departure.verify_request(proof['request'], oracle.run)
    require(proof['observer_pid'] == body['participant_id'] and proof['observer_inc'] == body['incarnation'],
        D.REFUSED_BINDING, 'drain health reader differs from the departure observer')
    for key, signed in ((cpu_departure.request_key(retirement), proof['request']),
            (cpu_departure.proof_key(retirement), proof_raw)):
        element = dict(domain='members', partition='0', k=key, row=signed)
        require(rows.get(('members', '0', key)) == signed, D.REFUSED_RECEIPT,
            'denial cut lacks the committed departure proof or retirement request')
        validate_source_row(element, run_object=oracle.run, source_rows=source_rows, route_spec=routes)

    bundle = S.HEAD_BUNDLE.decode(fetch(head['head_bundle_cid']))
    fence = verify_retirement_projections(oracle.run, proof, rows,
        cbor.decode(fetch(bundle['source_vector_cid'])))
    pid = issue['participant_id']
    term = rows.get(('members', '0', S.rest('pterm', pid)))
    participant = rows.get(('members', '0', S.rest('part', pid)))
    require(term is not None and participant is not None, D.REFUSED_RECEIPT,
        'denial cut lacks the retired participant or revoked term')
    verify_retired_member(rows, ORDER.decode(retirement['order']), fence, PARTICIPANT_TERM.decode(term),
        M.PARTICIPANT_RECORD.decode(participant), participant_id=pid, incarnation=issue['incarnation'])
    require(isinstance(step.get('final'), dict), D.REFUSED_RECEIPT, 'missing signed donor exit record')
    final, target = verify_exit_record(oracle.run, evidence_bytes(out, step['final'], limit=64 << 10),
        participant_id=issue['participant_id'], incarnation=issue['incarnation'])
    require(target == proof['observer_pid'] and final['proof'] == proof_raw
        and final['revoke_id'] == proof['revoke_id'], D.REFUSED_RECEIPT,
        'donor exit record differs from the committed retirement')
    root, descendants = step.get('registered_root_pid'), step.get('registered_descendants')
    require(type(root) is int and root > 1 and isinstance(descendants, list)
        and all(type(pid) is int and pid > 1 for pid in descendants), D.REFUSED_RECEIPT,
        'missing observed donor process tree')
    verify_declared_descendants(oracle.run, final['pids'], root, descendants)
    require(isinstance(step.get('operator_intent'), dict), D.REFUSED_RECEIPT, 'missing operator drain intent')
    signed_intent = evidence_bytes(out, step['operator_intent'], limit=S.CONTROL_BYTES)
    verify_operator_order(oracle, signed_intent, retirement['order'], rows)
    _verify_retirement_catalog(oracle, head, fetch, retirement)
    from ops.qual.dyn_fin.causal_work import completed_work_history
    history = _verify_public_handoff(out, oracle, step, retirement, proof_raw, snapshot,
        progress_sequence=progress_sequence)
    require(completed_work_history(rows) == history, D.REFUSED_RECEIPT,
        'denial cut differs from the completed work at retirement')
    return history


def _verify_retirement_catalog(oracle, head, fetch, retirement):
    from mesh.control.controls import ORDER

    policy = S.POLICY_COPIES.decode(fetch(head['policy_cid']))
    S.validate_policy_binding(policy, oracle.run, oracle.run_env)
    catalog = cbor.decode(fetch(policy['orders_cid']))
    require(isinstance(catalog, list) and all(isinstance(order, dict) for order in catalog),
        D.RECORD_REJECTED, 'invalid retirement order catalog')
    selected = [ORDER.encode(order) for order in catalog
        if order.get('participant_id') == retirement['participant_id']]
    require(selected == [retirement['order']], D.REFUSED_RECEIPT,
        'signed policy catalog differs from the donor retirement order')


def _verify_public_handoff(out, oracle, step, retirement, proof, denial_snapshot, *, progress_sequence=0):
    """Link the public state, manifest and READY to the handoff retained at retirement."""
    from mesh.runtime import cpu_departure, cpu_handoff
    from ops.qual.dyn_fin.causal_collect import check_head_order, committed_handoff_records
    from ops.qual.dyn_fin.causal_departure import verify_fence_history
    from ops.qual.dyn_fin.causal_handoff import activated_transfer, verify_handoff_receipts, verify_handoff_state
    from ops.qual.dyn_fin.m1 import evidence_bytes

    run = oracle.run
    handoff_head, _, handoff_rows, fetch, _ = _native_snapshot(out, oracle, step.get('handoff_native_source'))
    departure_head, departure_body, departure_rows, departure_fetch, _ = _native_snapshot(
        out, oracle, step.get('native_source'))
    denial_head, _, denial_rows, _, _ = denial_snapshot
    check_head_order(handoff_head, departure_head)
    check_head_order(departure_head, denial_head)
    require(departure_rows.get(('members', '0', cpu_departure.proof_key(retirement))) == proof,
        D.REFUSED_RECEIPT, 'original departure source lacks the committed proof')
    verify_fence_history(retirement['participant_id'], handoff_rows, departure_rows, denial_rows,
        progress_sequence=progress_sequence)
    _verify_retirement_catalog(oracle, departure_body, departure_fetch, retirement)
    home = S.ownership_home(run, cbor.decode(fetch(run['route_map_cid'])), 0)
    require(home is not None, D.REFUSED_BINDING)
    attempt = retirement['attempt_id']
    signed_point, signed_ready = committed_handoff_records(handoff_rows, departure_rows, home, attempt)
    committed_handoff_records(departure_rows, denial_rows, home, attempt)
    own, handoff = activated_transfer(run, handoff_rows, home)
    point, transferred = verify_handoff_state(run, own, handoff, signed_point,
        handoff_rows.get(('ownership', home, 'head/0')), fetch)
    require(evidence_bytes(out, step.get('manifest'), limit=S.CONTROL_BYTES) == point['manifest']
        and evidence_bytes(out, step.get('ready'), limit=S.CONTROL_BYTES) == signed_ready,
        D.REFUSED_RECEIPT, 'exported handoff manifest or READY differs from the committed attempt')
    target = cpu_handoff.subject(run, point['target_pid'])
    ready = S.ownership_schema('ready', run).decode(envelope.verify('ready', signed_ready,
        target['node_pubkey']).body_bytes)
    require(S.binding_of(point) == S.binding_of(ready) == oracle.anchors.binding
        and point['optimizer_steps'] == S.cpu_qualification_steps(run)
        and (point['participant_id'], point['incarnation']) == (retirement['participant_id'], 1)
        and (ready['target_pid'], ready['target_inc']) == (point['target_pid'], point['target_inc'])
        and (ready['attempt_id'], ready['cut_fold_seq'], ready['manifest_cid']) ==
            (attempt, 2, ids.cid(point['manifest']))
        and ready['state_digest'] == point['state_digest'] == retirement['state_digest']
        and ready['rank_digests'] == list(transferred.rank_digests()),
        D.REFUSED_RECEIPT, 'handoff READY differs from the signed retirement')
    for transfer in (handoff, activated_transfer(run, departure_rows, home)[1],
            activated_transfer(run, denial_rows, home)[1]):
        require(transfer['source_term'] == point['own_term']
            and (transfer['to_pid'], transfer['to_inc']) == (ready['target_pid'], ready['target_inc'])
            and all(transfer.get(k) == ready[k] for k in
                ('block', 'attempt_id', 'manifest_cid', 'expected_own_term', 'cut_fold_seq', 'rank_count', 'state_digest'))
            and transfer.get('ready_digest') == ids.sha256(cbor.encode(ready['rank_digests'])),
            D.REFUSED_RECEIPT, 'handoff activation differs from the signed donor point or receiver READY')
    verify_handoff_receipts(run, handoff_rows, home, attempt, point['manifest'], signed_ready, ready, fetch)
    limit = run['state_paging']['max_state_bytes']
    drained = evidence_bytes(out, step.get('drained_state'), limit=limit)
    require(ids.cid(drained) == point['state_cid'] and drained == transferred.to_bytes()
        and drained == evidence_bytes(out, step.get('adopted_state'), limit=limit),
        D.REFUSED_DIGEST, 'exported handoff state differs from the signed donor safe point')
    from ops.qual.dyn_fin.causal_work import completed_work_history
    history = completed_work_history(handoff_rows)
    require(completed_work_history(departure_rows) == history, D.REFUSED_RECEIPT,
        'retirement cut differs from the completed work at handoff')
    return history
