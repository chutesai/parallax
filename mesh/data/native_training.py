"""G records productive training only from completed input AND exact numerics.

Verification assignments keep their original classification and accounting.
This separate effect binds a trainer-signed physical observation to original
training grants, reconstructed masks and the independently accepted complete
canonical checkpoint. E/T2/T5/F/FAA authorization remains downstream.
"""
from mesh.control import schema as S, txn as T
from mesh.control.native_training_policy import PREFIX, PROGRESS, REPORT, report, validate
from mesh.control.native_checkpoint_source import source as checkpoint_source
from mesh.control.native_predecessor import names as checkpoint_names
from mesh.control import native_replay_job as J
from mesh.data.native_verification import NativeVerification, NativeVerificationWork, receipt, receipt_body
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def key_for(pid, inc, sequence):return S.rest('native-training', pid, inc, sequence)
def progress_key(pid, inc):return S.rest('native-training-progress', pid, inc)


def identity(signed, run):
    require(type(signed) is bytes and 0 < len(signed) <= 4096,D.REFUSED_LIMIT)
    value = report(envelope.open_envelope(signed)['_body'], run)
    pid, inc, seq = (value[k] for k in ('participant_id', 'incarnation', 'sequence'))
    return value, key_for(pid, inc, seq), T.q_key('native-training', pid, inc, seq), dict(report=signed)


def verify_report(signed, cut):
    """Same accepted cut, exact original G checkpoint and trainer identity."""
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    run = cut._run
    validate(run)
    value, _, _, _ = identity(signed, run)
    pid, inc, seq = (value[k] for k in ('participant_id', 'incarnation', 'sequence'))
    require((pid,inc) == (cut.participant_id,cut.incarnation), D.WRONG_INCARNATION)
    member = cut.current_participant(pid).value
    require(member['incarnation'] == inc and member['status'] == 'live' and
        not member.get('pending_revoke_id'), D.REFUSED_AUTH)
    require(envelope.verify(REPORT, signed, member['node_pubkey']).body == value, D.REFUSED_SIGNATURE)
    rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
    original, observed = checkpoint_source(rows, run, participant_id=pid, incarnation=inc, sequence=seq)
    names = checkpoint_names(pid, inc, seq)
    require(value['checkpoint_cid'] == ids.cid(rows[names[0]]), D.REFUSED_DIGEST)
    work = NativeVerificationWork(original['request'], original['assignment'], original['authorization'])
    assignment = work.validate(run)
    job = J.job(envelope.open_envelope(cbor.decode(work.request)['job'])['_body'], run)
    require(assignment['capacity_class'] == member['capacity_class'] and
        all(value[k] == observed[k] for k in
            ('before','after','batch_digest','actual_tokens','optimizer_committed')) and
        value['original_expiry_unix_ms'] == assignment['original_expiry_unix_ms'] == job['expiry_unix_ms'],
        D.REFUSED_DIGEST)
    from mesh.control.native_capability_policy import subject_row
    from mesh.runtime.fleet_native_numerical import check_accumulation
    limits = S.validate_capability_limits(cut.blob(run['capability_limits']), run)
    check_accumulation(value['before'], value, subject_row(limits, assignment['capacity_class'], pid, inc))
    from mesh.data.native_verification import CONTEXT
    committed=original_commitment(rows,run,{k:cbor.decode(work.request)[k] for k in CONTEXT},member)
    require(assignment['training_commitment_cid']==ids.cid(committed['signed']) and
        all(value[k]==committed['value'][k] for k in
            ('before','after','batch_digest','actual_tokens','optimizer_committed')),D.REFUSED_DIGEST)
    return value, work, original, observed, job, {**{k:rows[k] for k in names},**committed['rows']}


def progress(value, run):
    require(type(value) is dict and set(value) == {'v', *S.binding_of(run), 'participant_id',
        'incarnation', 'sequence', 'record_cid', 'after', 'input_tokens', 'productive_unmasked_tokens'} and
        type(value['v']) is int and value['v'] == 1 and S.binding_of(value) == S.binding_of(run),
        D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_numerical import validate as numerical
    numerical(value['after'])
    require(ids.is_hex64(value['participant_id']) and ids.is_cid(value['record_cid']) and
        all(type(value[k]) is int and 0 < value[k] <= cbor.UINT64_MAX
            for k in ('incarnation','sequence','input_tokens')) and
        value['sequence'] <= run['replay_window_keys'] and
        type(value['productive_unmasked_tokens']) is int and
        0 <= value['productive_unmasked_tokens'] <= value['input_tokens'], D.REFUSED_BINDING)
    return value


class NativeTraining:
    def __init__(self, authority):
        validate(authority.ro)
        self.verifier = NativeVerification(authority)
        self.a, self.run = authority, authority.ro

    def record(self, signed, *, deadline):
        value, key, q, payload = identity(signed, self.run)
        pid, inc, seq = (value[k] for k in ('participant_id','incarnation','sequence'))
        # Original receipt first: loss/restart/expiry never allocates or signs
        # replacement work. A changed signature/body forks the original Q.
        saved, _ = self.a.store.get(self.a.p.key('op/'+q))
        if saved is not None:return receipt(saved, q, payload, self.a.binding, key)
        v = self.verifier
        cut = v.execution.reads._cut(binding=S.binding_of(self.run), participant_id=pid,
            incarnation=inc, deadline=deadline)
        checked, work, checkpoint, observed, job, certified = verify_report(signed, cut)
        require(checked == value, D.REFUSED_BINDING)
        # Reuse ALL original current qualification/Join/head/lease/fence,
        # original G input/corpus/mask and canonical-worker source guards.
        body = v._request(work.request)
        source = v._source(body, deadline, original_work=work)
        require(source.cuts[0].head_cid == cut.head_cid and self.a.clock() < job['expiry_unix_ms'],
            D.REFUSED_DEADLINE)
        require(source.inputs['batch_digest'] == value['batch_digest'] and
            sum(source.inputs['mask']) == value['actual_tokens'] == observed['actual_tokens'] and
            source.baseline == value['before'], D.REFUSED_DIGEST)
        pk = progress_key(pid,inc)
        previous_key = key_for(pid,inc,seq-1) if seq > 1 else None
        # Keep G's ORIGINAL checkpoint completion time. A later attestation
        # cannot reassign old work to a new admission/probation window.
        completed_ms = checkpoint['completed_unix_ms']
        encoded = cbor.encode(dict(v=1, **S.binding_of(self.run), work_class='training',
            report=signed, checkpoint_cid=value['checkpoint_cid'], sequence=seq,
            participant_id=pid, incarnation=inc, participant_term=source.members[0]['term'],
            admitted_unix_ms=source.members[0]['admitted_unix_ms'], completed_unix_ms=completed_ms,
            input_tokens=source.inputs['input_tokens'], productive_unmasked_tokens=value['actual_tokens'],
            measurement_cid=ids.cid(source.inputs['mask']),
            source_head_cid=cut.head_cid))
        require(len(encoded) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        versions = None
        def build(reads):
            nonlocal versions
            tx = self.a._base(reads)
            v.execution.owner_policy.check(self.run, reads.get('policy'), cut.blob)
            require(reads.get('policy').value == cut.policy().raw == source.cuts[0].policy().raw,
                D.REFUSED_POLICY)
            v._pin(tx, reads, source)
            external = v._external(tx, reads, source, body, completing=True)
            require(external is not None and external.value == checkpoint['observation'], D.REFUSED_RECEIPT)
            current_versions = {}
            for name, raw in certified.items():
                actual = reads.get(name)
                require(actual is not None and actual.value == raw and actual.mod_revision > 0,
                    D.REFUSED_RECEIPT)
                current_versions[name] = actual.mod_revision
                tx.mod(name, actual.mod_revision)
            require(versions is None or versions == current_versions, D.REFUSED_PREDECESSOR)
            if versions is None:versions = current_versions
            old = reads.get(pk)
            if seq == 1:
                require(old is None and value['before']['steps'] ==
                    value['before']['productive_tokens'] == value['before']['microsteps'] == 0,
                    D.REFUSED_PREDECESSOR)
                input_before = productive_before = 0
            else:
                require(old is not None and reads.get(previous_key) is not None, D.REFUSED_PREDECESSOR)
                previous = progress(cbor.decode(old.value), self.run)
                # The previous productive row must end at the original G
                # checkpoint. A signed FAA install may change its numerical
                # root before this step; _source derives that exact baseline
                # from the physical checkpoint, and _pin fences both FAA rows.
                previous_after = value['before']
                if source.faa_anchors:
                    prior_record = cbor.decode(reads.get(previous_key).value)
                    require(type(prior_record) is dict and
                            prior_record.get('checkpoint_cid') == ids.cid(source.predecessor['raw']),
                            D.REFUSED_PREDECESSOR)
                    previous_after = source.predecessor['observed']['after']
                require((previous['participant_id'],previous['incarnation'],previous['sequence']) ==
                    (pid,inc,seq-1) and previous['record_cid'] == ids.cid(reads.get(previous_key).value) and
                    previous['after'] == previous_after, D.REFUSED_PREDECESSOR)
                input_before, productive_before = previous['input_tokens'], previous['productive_unmasked_tokens']
                tx.row(previous_key, reads.get(previous_key))
            next_progress = progress(dict(v=1, **S.binding_of(self.run), participant_id=pid,
                incarnation=inc, sequence=seq, record_cid=ids.cid(encoded), after=value['after'],
                input_tokens=input_before+source.inputs['input_tokens'],
                productive_unmasked_tokens=productive_before+value['actual_tokens']), self.run)
            tx.row(pk,old).absent(key).put(key,encoded).put(pk,cbor.encode(next_progress))
            tx.receipt(q,T.payload_hash(payload),'OK',self.a.binding)
            v._close(source); cut._participant_fences(); cut._check_current()
            require(self.a.clock() < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
            tx.compares[:] = list(dict.fromkeys(tx.compares))
            return tx
        keys = [key, pk, *certified, *self.a._auth_keys(pid,inc),
            *self.a._auth_keys(job['worker_pid'],job['worker_inc'])]
        if previous_key is not None:keys.append(previous_key)
        with self.a.deadline(deadline):return self.a._commit(q,payload,keys,build)


def validate_source(element, run, source_rows, *, read_checkpoint=None, boundary=lambda: None):
    """Closed cold reader for exported training records and cumulative progress.

    This verifies original G effects and signed identities. It does not grant
    present admission, fresh qualification, E/F/FAA or installation authority.
    """
    from types import SimpleNamespace
    from mesh.control import members as M
    from mesh.control.native_training_policy import exports
    validate(run)
    require(type(source_rows) is list and element['partition']=='0' and
        exports(run,element['domain'],element['k']),D.REFUSED_BINDING)
    rows={(e['domain'],e['partition'],e['k']):e['row'] for e in source_rows}
    require(len(rows)==len(source_rows),D.REFUSED_DUPLICATE)
    g={k:v for (d,p,k),v in rows.items() if (d,p)==('grants','0')}
    def training(raw):
        r=cbor.decode(raw)
        require(type(r) is dict and set(r)=={'v',*S.binding_of(run),'work_class','report','checkpoint_cid',
            'sequence','participant_id','incarnation','participant_term','admitted_unix_ms',
            'completed_unix_ms','input_tokens','productive_unmasked_tokens','measurement_cid',
            'source_head_cid'} and type(r['v']) is int and r['v']==1 and
            S.binding_of(r)==S.binding_of(run) and r['work_class']=='training',D.REFUSED_BINDING)
        v,key,q,payload=identity(r['report'],run)
        pid,inc,seq=(v[k] for k in ('participant_id','incarnation','sequence'))
        require(all(r[k]==v[k] for k in ('participant_id','incarnation','sequence','checkpoint_cid')) and
            all(type(r[k]) is int and 0 < r[k] <= cbor.UINT64_MAX for k in
                ('participant_term','admitted_unix_ms','completed_unix_ms','input_tokens')) and
            type(r['productive_unmasked_tokens']) is int and
            0 <= r['productive_unmasked_tokens'] <= r['input_tokens'] and
            ids.is_cid(r['measurement_cid']) and ids.is_cid(r['source_head_cid']),D.REFUSED_BINDING)
        member_raw=rows.get(('members','0','part/'+pid))
        require(member_raw is not None,D.REFUSED_RECEIPT)
        member=M.PARTICIPANT_RECORD.decode(member_raw)
        require(ids.participant_id(member['node_pubkey'])==pid and
            envelope.verify(REPORT,r['report'],member['node_pubkey']).body==v,D.REFUSED_SIGNATURE)
        if 'native_member_history' in run and member['term'] != r['participant_term']:
            from mesh.control.native_owner_seal import predecessor
            member = predecessor(run, member, rows)
        require((member['incarnation'],member['term'],member['admitted_unix_ms'])==
            (inc,r['participant_term'],r['admitted_unix_ms']),D.REFUSED_PREDECESSOR)
        original,observed=checkpoint_source(g,run,participant_id=pid,incarnation=inc,sequence=seq)
        work=NativeVerificationWork(original['request'],original['assignment'],original['authorization'])
        a=work.validate(run)
        from mesh.data.native_verification import CONTEXT
        context=cbor.decode(work.request)
        committed=original_commitment(g,run,{k:context[k] for k in CONTEXT},member)
        require(a['training_commitment_cid']==ids.cid(committed['signed']) and
            all(v[k]==committed['value'][k] for k in
                ('before','after','batch_digest','actual_tokens','optimizer_committed')),D.REFUSED_DIGEST)
        job=J.job(envelope.verify(J.JOB,context['job'],member['node_pubkey']).body,run)
        worker_raw=rows.get(('members','0','part/'+job['worker_pid']))
        require(worker_raw is not None and job['worker_pid']!=pid,D.REFUSED_ROLE)
        worker=M.PARTICIPANT_RECORD.decode(worker_raw)
        require(worker['participant_id']==ids.participant_id(worker['node_pubkey'])==job['worker_pid'],
            D.REFUSED_SIGNATURE)
        require(J.observation(envelope.verify(J.OBSERVATION,original['observation'],
            worker['node_pubkey']).body,context['job'])==observed,D.REFUSED_DIGEST)
        require(v['checkpoint_cid']==ids.cid(g[checkpoint_names(pid,inc,seq)[0]]) and
            all(v[k]==observed[k] for k in ('before','after','batch_digest','actual_tokens','optimizer_committed')) and
            v['original_expiry_unix_ms']==a['original_expiry_unix_ms'] and
            r['completed_unix_ms']==original['completed_unix_ms'] and
            r['input_tokens']==a['input_tokens'] and
            r['productive_unmasked_tokens']==v['actual_tokens']==sum(a['mask']) and
            r['measurement_cid']==ids.cid(a['mask']),D.REFUSED_DIGEST)
        require(g.get(key)==raw and 'op/'+q in g,D.REFUSED_RECEIPT)
        effect=receipt_body(g['op/'+q],q,run,key)
        require(effect['payload_hash']==T.payload_hash(payload),D.REFUSED_RECEIPT)
        return SimpleNamespace(record=r, report=v, job=job, checkpoint=original, observed=observed)

    def continuity(previous, current):
        prior = previous.report
        from mesh.control.native_faa_paging import checkpoint_anchors
        if not checkpoint_anchors(run):
            require(current.report['before'] == prior['after'], D.REFUSED_PREDECESSOR)
            return
        from mesh.runtime.native_faa_anchor_manifest import archived_baseline
        services = {k:raw for (d,p,k),raw in rows.items() if (d,p) == ('services','0')}
        pid, inc, seq = (prior[k] for k in ('participant_id','incarnation','sequence'))
        raw = g[checkpoint_names(pid, inc, seq)[0]]
        require(previous.record['checkpoint_cid'] == ids.cid(raw), D.REFUSED_PREDECESSOR)
        predecessor = dict(value=previous.checkpoint, observed=previous.observed, raw=raw)
        expected = archived_baseline(run, services, predecessor, current.job, read_checkpoint, boundary=boundary)
        require(current.report['before'] == expected, D.REFUSED_PREDECESSOR)
    key=element['k']
    from mesh.control.native_training_policy import COMMIT_PREFIX,COMMITMENT,commitment
    if key.startswith(COMMIT_PREFIX):
        value=commitment(envelope.open_envelope(element['row'])['_body'],run)
        pid,inc,seq=(value[k] for k in ('participant_id','incarnation','sequence'))
        context_raw=rows.get(('services','0',S.rest('native-replay-job',pid,inc,seq)))
        member_raw=rows.get(('members','0','part/'+pid))
        require(context_raw is not None and member_raw is not None,D.REFUSED_RECEIPT)
        original_commitment(g,run,cbor.decode(context_raw),M.PARTICIPANT_RECORD.decode(member_raw))
        require(key==commitment_names(pid,inc,seq)[0],D.REFUSED_BINDING)
        return
    if key.startswith(PREFIX):
        current = training(element['row'])
        r = current.record
        require(key==key_for(r['participant_id'],r['incarnation'],r['sequence']),D.REFUSED_BINDING)
        from mesh.control.native_faa_paging import checkpoint_anchors
        if checkpoint_anchors(run) and r['sequence'] > 1:
            prior_raw = g.get(key_for(r['participant_id'], r['incarnation'], r['sequence']-1))
            require(prior_raw is not None, D.REFUSED_PREDECESSOR)
            continuity(training(prior_raw), current)
        return
    value=progress(cbor.decode(element['row']),run)
    pid,inc=value['participant_id'],value['incarnation']
    require(key==progress_key(pid,inc),D.REFUSED_BINDING)
    previous = None
    inputs=productive=0
    raw=None
    for seq in range(1,value['sequence']+1):
        raw=g.get(key_for(pid,inc,seq))
        require(raw is not None,D.REFUSED_RECEIPT)
        current = training(raw)
        r, v = current.record, current.report
        require((v['participant_id'],v['incarnation'],v['sequence']) == (pid,inc,seq), D.REFUSED_PREDECESSOR)
        if previous is not None:
            continuity(previous, current)
        else:
            require(v['before']['steps']==v['before']['productive_tokens']==v['before']['microsteps']==0,
                D.REFUSED_PREDECESSOR)
        previous = current
        inputs+=r['input_tokens'];productive+=r['productive_unmasked_tokens']
    require(value['record_cid']==ids.cid(raw) and value['after']==previous.report['after'] and
        (value['input_tokens'],value['productive_unmasked_tokens'])==(inputs,productive),D.REFUSED_DIGEST)


def commitment_names(pid, inc, seq):
    return S.rest('native-training-commitment',pid,inc,seq),T.q_key('native-training-commit',pid,inc,seq)


def original_commitment(rows, run, original, member):
    """Exact G commitment BEFORE its verification assignment/result exists."""
    from mesh.control.native_training_policy import COMMITMENT,commitment
    job=J.job(envelope.open_envelope(original['job'])['_body'],run)
    pid,inc,seq=(job[k] for k in ('participant_id','incarnation','sequence'))
    key,q=commitment_names(pid,inc,seq)
    require((member['participant_id'],member['incarnation'])==(pid,inc) and
        ids.participant_id(member['node_pubkey'])==pid and
        envelope.verify(J.JOB,original['job'],member['node_pubkey']).body==job,D.REFUSED_SIGNATURE)
    require(key in rows and 'op/'+q in rows,D.REFUSED_RECEIPT,
        'native training requires the original pre-result learner commitment')
    signed=rows[key]
    value=commitment(envelope.verify(COMMITMENT,signed,member['node_pubkey']).body,run)
    require((value['participant_id'],value['incarnation'],value['sequence'],value['job_cid'],
        value['batch_digest'],value['original_expiry_unix_ms'])==
        (pid,inc,seq,ids.cid(original['job']),job['batch']['batch_digest'],job['expiry_unix_ms']),D.REFUSED_BINDING)
    effect=receipt_body(rows['op/'+q],q,run,key)
    require(effect['payload_hash']==T.payload_hash(dict(original=original,commitment=signed)),D.REFUSED_RECEIPT)
    return dict(value=value,signed=signed,rows={key:signed,'op/'+q:rows['op/'+q]})


def commit_training(authority, original, signed, *, deadline):
    """Commit actual learner observations before permitting canonical replay."""
    from mesh.control.native_training_policy import COMMITMENT,commitment
    from mesh.data.native_verification import request_bytes,CONTEXT
    validate(authority.ro)
    require(type(original) is dict and set(original)==CONTEXT and type(signed) is bytes and
        0 < len(signed) <= 4096,D.REFUSED_BINDING)
    value=commitment(envelope.open_envelope(signed)['_body'],authority.ro)
    pid,inc,seq=(value[k] for k in ('participant_id','incarnation','sequence'))
    key,q=commitment_names(pid,inc,seq)
    payload=dict(original=original,commitment=signed)
    saved,_=authority.store.get(authority.p.key('op/'+q))
    if saved is not None:return receipt(saved,q,payload,authority.binding,key)
    v=NativeVerification(authority)
    body=v._request(request_bytes(authority.ro,original))
    source=v._source(body,deadline)
    job=source.job
    require(envelope.verify(COMMITMENT,signed,source.members[0]['node_pubkey']).body==value and
        (value['participant_id'],value['incarnation'],value['sequence'],value['job_cid'])==
        (job['participant_id'],job['incarnation'],job['sequence'],ids.cid(original['job'])) and
        value['before']==source.baseline and value['batch_digest']==source.inputs['batch_digest'] and
        value['actual_tokens']==sum(source.inputs['mask']) and
        value['original_expiry_unix_ms']==job['expiry_unix_ms'],D.REFUSED_DIGEST)
    from mesh.runtime.fleet_native_numerical import check_accumulation
    check_accumulation(source.baseline, value, source.assessed[0][0])
    assigned,_,_=v._keys(job)
    result_key=S.rest('native-verification-result',pid,inc,seq)
    def build(reads):
        tx=authority._base(reads)
        v.execution.owner_policy.check(authority.ro,reads.get('policy'),source.cuts[0].blob)
        require(reads.get('policy').value==source.cuts[0].policy().raw,D.REFUSED_POLICY)
        v._pin(tx,reads,source)
        v._external(tx,reads,source,body,completing=False)  # ORIGINAL services result absence
        require(all(reads.get(k) is None for k in (key,assigned,result_key)),D.REFUSED_PREDECESSOR,
            'learner observation cannot be committed after canonical work was assigned')
        tx.absent(key).absent(assigned).absent(result_key).put(key,signed)
        tx.receipt(q,T.payload_hash(payload),'OK',authority.binding)
        v._close(source)
        tx.compares[:]=list(dict.fromkeys(tx.compares))
        return tx
    with authority.deadline(deadline):return authority._commit(q,payload,[key,assigned,result_key,
        *authority._auth_keys(pid,inc),*authority._auth_keys(job['worker_pid'],job['worker_inc'])],build)
