"""Prove an unchanged native roster from its original issued G work.

Checkpoint consumers require the canonical checkpoint and its receipts. A
learner reconciling its own submitted job can instead present the exact signed
job in the G issue receipt. Both paths verify the issued head's complete
snapshot and all current owners under the existing deadlines and fences.
"""
import time

from mesh.control import heads as H, schema as S, txn as T
from mesh.control.native_checkpoint_source import source
from mesh.control.native_training_policy import CONTRIBUTION_POLICIES, validate
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.runtime.join_control_pack import require
from mesh.runtime.owner_assignment import BlockAssignment
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def issued_work(rows, run, pid, inc, sequence, *, signed_original=None):
    """Bind the exact G assignment and its successful operation receipt to one job."""
    from mesh.data.native_verification import NativeVerificationWork, receipt_body, request_bytes
    key = S.rest('native-verification-assignment', pid, inc, sequence)
    q = T.q_key('native-verification-issue', pid, inc, sequence)
    require(key in rows and 'op/'+q in rows, D.REFUSED_RECEIPT)
    row = cbor.decode(rows[key])
    require(type(row) is dict and set(row) == {'request', 'assignment'}, D.REFUSED_RECEIPT)
    if signed_original is not None:
        require(row['request'] == request_bytes(run, signed_original), D.REFUSED_RECEIPT)
    receipt = rows['op/'+q]
    require(receipt_body(receipt, q, run, key)['payload_hash'] ==
            T.payload_hash(dict(request=row['request'])), D.REFUSED_RECEIPT)
    work = NativeVerificationWork(row['request'], row['assignment'], receipt)
    assigned = work.validate(run)
    require((assigned['participant_id'], assigned['incarnation'], assigned['sequence']) ==
            (pid, inc, sequence), D.REFUSED_BINDING)
    return work, assigned


def export_dependencies(combined, *, run, add):
    """Deliver the issued-head closure from G issue through checkpoint publication.

    Existing control-head/snapshot/dependency codecs and original per-object,
    aggregate and retention limits apply. Missing or oversized original proof
    bytes refuse publication; a supervisor's incidental cache is insufficient.
    """
    if run.get('native_training') not in CONTRIBUTION_POLICIES:return
    validate(run)
    rows = {e['k']:e['row'] for e in combined if (e['domain'],e['partition']) == ('grants','0')}
    seen = set()
    for key,raw in rows.items():
        if not key.startswith(('native-verification-assignment/', 'native-canonical-checkpoint/')):
            continue
        parts = key.split('/')
        require(len(parts) == 4 and parts[2].isdecimal() and parts[3].isdecimal(), D.REFUSED_BINDING)
        pid, inc, seq = parts[1], int(parts[2]), int(parts[3])
        if key.startswith('native-canonical-checkpoint/'):
            source(rows, run, participant_id=pid, incarnation=inc, sequence=seq)
        _, issued = issued_work(rows, run, pid, inc, seq)
        cid = issued['source_head_cid']
        if cid in seen:continue
        seen.add(cid)
        head = S.CONTROL_HEAD.decode(envelope.open_envelope(add(cid,'control-head'))['body'])
        require(S.binding_of(head) == S.binding_of(run),D.WRONG_RUN)
        bundle = S.HEAD_BUNDLE.decode(add(head['head_bundle_cid'],'head-bundle'))
        require(bundle['seq'] == head['seq'] and all(bundle['snapshot_commitments'][k] == head[k]
            for k in S.SNAPSHOT_FIELDS),D.REFUSED_BINDING)
        for field,label in (('run_object_cid','run-object'),('policy_cid','policy-copy'),
                ('relay_set_cid','relay-set'),('voter_list_cid','voter-list'),('crl_cid','crl')):
            add(head[field],label)
        for field in H.SNAPSHOT_SOURCES:
            # An original empty source snapshot and E's initial empty intake
            # vector are precisely the SAME canonical [] object. Use E's
            # existing owning label so the unchanged one-label CID exporter
            # can retain both references. The signed head/source-cover reader
            # still validates every snapshot in its original context; a
            # nonempty snapshot never receives this label.
            label = 'consumed-vector' if head[field] == ids.cid(cbor.encode([])) else 'snapshot'
            add(head[field],label)
        add(bundle['snapshot_cid'],'snapshot')
        add(bundle['source_vector_cid'],'source-vector')
        dependencies = cbor.decode(add(bundle['dependency_vector_cid'],'source-dependency-vector'))
        S.dependency_vector_bytes(dependencies)
        for entry in dependencies:add(entry['cid'],entry['record'])


def retained(cut, original, current, *, sequence, signed_original=None):
    require(type(cut) is CommittedReadCut and validate(cut._run) in CONTRIBUTION_POLICIES and
        type(original) is bytes and 0 < len(original) <= S.CONTROL_BYTES and
        type(current) is BlockAssignment and type(sequence) is int and
        0 < sequence <= cut._run['replay_window_keys'],D.REFUSED_POLICY)
    cut._check_current();cut.budget.check()
    run,pid,inc = cut._run,cut.participant_id,cut.incarnation
    rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
    if signed_original is None:
        checkpoint, _ = source(rows, run, participant_id=pid, incarnation=inc, sequence=sequence)
        from mesh.data.native_verification import NativeVerificationWork
        issued = NativeVerificationWork(checkpoint['request'], checkpoint['assignment'],
                                       checkpoint['authorization']).validate(run)
        proof = dict(original_checkpoint_cid=ids.cid(rows[S.rest('native-canonical-checkpoint',pid,inc,sequence)]))
    else:
        from mesh.control import native_replay_job as J
        require(type(signed_original) is dict and set(signed_original) ==
                {'job','join_certificate','worker_join_certificate'} and
                all(type(v) is bytes and v for v in signed_original.values()) and
                len(cbor.encode(signed_original)) <= J.MAX_CONTEXT_BYTES, D.REFUSED_BINDING)
        member = cut.current_participant(pid).value
        job = J.job(envelope.verify(J.JOB, signed_original['job'], member['node_pubkey']).body, run)
        require(job['run_object_cid'] == cut._head['run_object_cid'] and job['v'] == 3,
                D.REFUSED_BINDING)
        work, issued = issued_work(rows, run, pid, inc, sequence, signed_original=signed_original)
        proof = dict(original_issue_cid=ids.cid(work.authorization))
    require(time.time_ns()//1_000_000 < issued['original_expiry_unix_ms'],D.REFUSED_DEADLINE)
    # The independent original G receipt authenticates this EXACT accepted
    # source, rather than any historical head the learner chooses to supply.
    raw = cut.blob(issued['source_head_cid'])
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head',raw,
        lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid)).body_bytes)
    require(S.binding_of(head) == cut.binding and head['run_object_cid'] == cut._head['run_object_cid'] and
        head['policy_cid'] == cut._head['policy_cid'] and head['seq'] <= cut._head['seq'] and
        head['time_unix_ms'] <= cut._head['time_unix_ms'],D.REFUSED_PREDECESSOR)
    bundle = S.HEAD_BUNDLE.decode(cut.blob(head['head_bundle_cid']))
    policy = cut.policy().value
    require(bundle['seq'] == head['seq'] and bundle['coherent_policy_generation'] == policy['policy_seq'] and
        all(bundle['snapshot_commitments'][f] == head[f] for f in S.SNAPSHOT_FIELDS),D.REFUSED_BINDING)
    combined = cbor.decode(cut.blob(bundle['snapshot_cid']))
    S.snapshot_bytes(combined)
    require(len(combined) == bundle['snapshot_count'],D.REFUSED_DIGEST)
    sources = cbor.decode(cut.blob(bundle['source_vector_cid']))
    dependencies = cbor.decode(cut.blob(bundle['dependency_vector_cid']))
    S.source_vector_bytes(sources);S.dependency_vector_bytes(dependencies)
    snapshots = {field:cbor.decode(cut.blob(head[field])) for field in H.SNAPSHOT_SOURCES}
    H.validate_v2_snapshot_cover(run,sources,snapshots,combined,fetch=cut.blob,
        run_object_env=cut.blob(head['run_object_cid']))
    H.validate_source_dependencies(combined,dependencies,cut.blob,policy_cid=head['policy_cid'],run_object=run)
    previous = BlockAssignment.from_bytes(original)
    require(previous.binding == current.binding == cut.binding and previous.geometry == current.geometry and
        previous.composer_map == current.composer_map and 0 < previous.revision <= current.revision and
        all(previous.own(block) == current.own(block) for block in current.geometry.blocks),
        D.REFUSED_PREDECESSOR,'original issued roster differs from the current complete owner assignment')
    named = {(e['domain'],e['partition'],e['k']):e['row'] for e in combined}
    require(len(named) == len(combined),D.REFUSED_DUPLICATE)
    from mesh.control.members import PARTICIPANT_RECORD
    from mesh.runtime.fleet_native_recompute_source import owner_composer
    composers = previous.composer_map
    for block, home in cut.ownership_homes(current.geometry.blocks):
        original_row = named.get(('ownership',home,'own/'+str(block)))
        require(original_row == previous.own_bytes[block],D.REFUSED_PREDECESSOR)
        owner = previous.own(block)
        subject = owner['holder_pid'], owner['holder_inc']
        member = named.get(('members', '0', 'part/'+subject[0]))
        require(member is not None and owner_composer(PARTICIPANT_RECORD.decode(member), owner)
                == composers[subject], D.REFUSED_PREDECESSOR,
                'issued work requires the member allocation on its original signed head')
        owned = [s for s in sources if (s['domain'],s['partition']) == ('ownership',home)]
        require(len(owned) == 1 and owned[0]['revision'] == previous.revision,D.REFUSED_PREDECESSOR,
            'roster revision does not identify the original G accepted source')
    cut._participant_fences();cut._check_current();cut.budget.check()
    return dict(assignment=original, original_source_head_cid=issued['source_head_cid'], **proof)
