"""Installed native physical observation signing and original G transport.

The rank has no credential. Supervisor signing repeats the current original
input/numerical sources and retains one signature per sequence/boot. The G
recipient repeats all its own qualification, source and CAS guards.
"""
from mesh.control import schema as S
from mesh.control.native_training_policy import REPORT, report, validate
from mesh.data.native_training import verify_report
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.runtime.fleet_native_decode import scoped
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@scoped
def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.control.native_checkpoint_source import source
    require(type(body) is dict and set(body) == {'sequence','checkpoint_cid','observation'} and
        type(body['observation']) is dict and set(body['observation']) ==
            {'before','after','batch_digest','actual_tokens','optimizer_committed'}, D.REFUSED_BINDING)
    run = fleet.learner.run_object
    validate(run)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline,cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    pid,inc = fleet.learner.pid,fleet.learner.inc
    require(type(body['sequence']) is int and 0 < body['sequence'] <= run['replay_window_keys'], D.REFUSED_BINDING)
    rows = {k:v for (d,p,k),v in cut._rows.items() if (d,p)==('grants','0')}
    original, observed = source(rows,run,participant_id=pid,incarnation=inc,sequence=body['sequence'])
    from mesh.data.native_verification import NativeVerificationWork
    a = NativeVerificationWork(original['request'],original['assignment'],original['authorization']).validate(run)
    from mesh.control.native_predecessor import names
    require(body['checkpoint_cid'] == ids.cid(rows[names(pid,inc,body['sequence'])[0]]) and
        all(body['observation'][k] == observed[k] for k in body['observation']), D.REFUSED_DIGEST)
    value = report(dict(v=1, **S.binding_of(run), participant_id=pid,incarnation=inc,
        sequence=body['sequence'],checkpoint_cid=body['checkpoint_cid'],**body['observation'],
        original_expiry_unix_ms=a['original_expiry_unix_ms']),run)
    raw = cbor.encode(body)
    def close():
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
        import time
        require(time.time_ns()//1_000_000 < value['original_expiry_unix_ms'], D.REFUSED_DEADLINE)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        close()
        db = fleet.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS native_training_sign '
            '(seq INTEGER PRIMARY KEY, request BLOB NOT NULL, signed BLOB NOT NULL)')
        saved = db.execute('SELECT request,signed FROM native_training_sign WHERE seq=?',
            (value['sequence'],)).fetchone()
        require(saved is None or saved[0] == raw,D.PAYLOAD_FORK)
        signed = saved[1] if saved else envelope.sign(REPORT,value,fleet.learner.identity.seed)
        verify_report(signed,cut)
        close()
        if saved is None:
            require(db.execute('SELECT COUNT(*) FROM native_training_sign').fetchone()[0] <
                run['replay_window_keys'],D.REFUSED_LIMIT)
            db.execute('INSERT INTO native_training_sign VALUES (?,?,?)',(value['sequence'],raw,signed))
    close()
    return dict(signed=signed)


def publish(fleet, original, signed, *, deadline, peer):
    from mesh.runtime.fleet_native_job_transport import exchange
    from mesh.data.native_training import identity
    from mesh.data.native_verification import receipt_body
    from mesh.control import txn as T
    value,key,q,payload = identity(signed,fleet.run)
    require((value['participant_id'],value['incarnation']) ==
        (fleet.client.context['participant_id'],fleet.client.context['incarnation']),D.WRONG_INCARNATION)
    answer = exchange(fleet,dict(original,kind='native-training-record',report=signed),deadline=deadline,peer=peer)
    require(type(answer) is dict and set(answer)=={'v','receipt','revision'} and
        type(answer['v']) is int and answer['v']==1 and type(answer['revision']) is int and
        answer['revision']>0,D.REFUSED_RECEIPT)
    receipt = receipt_body(S.OPERATION_RECEIPT.encode(answer['receipt']),q,fleet.run,key)
    require(receipt['payload_hash']==T.payload_hash(payload),D.REFUSED_RECEIPT)
    return answer


def sign_numerical(fleet, numerical, sequence, *, deadline):
    """Use ONLY the actual installed learner's retained physical safe points.

    No callback, supplied observation or caller-selected result digest enters
    this interface. Accepted-head publication may still be unavailable; that
    refusal cannot extend the original numerical operation or repeat math.
    """
    from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
    from mesh.runtime.fleet_native_checkpoint_source import RankCheckpointSource
    require(type(numerical) is NativeNumericalJournal and numerical.client is fleet.client and
        numerical.inputs.run==S.RUN_OBJECTS.encode(fleet.run),D.REFUSED_BINDING)
    numerical._check()
    budget=ReadBudget(deadline,fleet.client.endpoint.cancel)
    with budget.locked(numerical.journal.lock):
        rows=numerical._rows()
        require(type(sequence) is int and 0 < sequence <= len(rows),D.REFUSED_BINDING)
        seq,raw,phase,result=rows[sequence-1]
        require(seq==sequence and phase=='INPUT_VERIFIED',D.UNKNOWN_COMMIT)
        original,actual=cbor.decode(raw),cbor.decode(result)
    end=min(deadline,cbor.from_f64be(original['deadline']))
    budget=ReadBudget(end,fleet.client.endpoint.cancel)
    budget.check()
    checked=numerical.resolve(sequence,deadline=end)
    require(checked['original']==original and checked['result']==actual,D.PAYLOAD_FORK)
    source=RankCheckpointSource(fleet.client,fleet.run,sequence,deadline=end)
    observation=dict(before=original['before'],after=actual['after'],
        batch_digest=actual['batch']['batch_digest'],actual_tokens=actual['actual_tokens'],
        optimizer_committed=actual['optimizer_committed'])
    require(all(source.observed[k]==v for k,v in observation.items()),D.REFUSED_DIGEST)
    body=dict(sequence=sequence,checkpoint_cid=source.cid,observation=observation)
    answer=fleet.client.request('NativeTrainingSign',body,deadline=end)
    require(type(answer) is dict and set(answer)=={'signed'} and type(answer['signed']) is bytes and
        0 < len(answer['signed']) <= 4096,D.REFUSED_BINDING)
    value=report(envelope.open_envelope(answer['signed'])['_body'],fleet.run)
    require((value['participant_id'],value['incarnation'],value['sequence'],value['checkpoint_cid'])==
        (fleet.client.context['participant_id'],fleet.client.context['incarnation'],sequence,source.cid) and
        all(value[k]==v for k,v in observation.items()),D.REFUSED_DIGEST)
    source.recheck();numerical._check();budget.check()
    return answer['signed']


@scoped
def commitment_request(fleet, body, *, deadline, cancel):
    """Sign the actual learner claim before G may assign canonical work."""
    from mesh.control.native_training_policy import COMMITMENT,commitment
    from mesh.control import native_replay_job as J
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_input import reconstruct
    from mesh.control.native_numerical_policy import certification
    from mesh.control.native_predecessor import accepted
    from mesh.data.native_verification import CONTEXT
    require(type(body) is dict and set(body)=={'original','observation'} and
        type(body['original']) is dict and set(body['original'])==CONTEXT and
        all(type(v) is bytes and 0 < len(v) <= S.CONTROL_BYTES for v in body['original'].values()) and
        type(body['observation']) is dict and set(body['observation'])==
            {'before','after','batch_digest','actual_tokens','optimizer_committed'},D.REFUSED_BINDING)
    run=fleet.learner.run_object
    validate(run)
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    budget=ReadBudget(deadline,cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    pid,inc=fleet.learner.pid,fleet.learner.inc
    job=J.job(envelope.verify(J.JOB,body['original']['job'],fleet.learner.identity.node_pubkey).body,run)
    require((job['participant_id'],job['incarnation'],job['run_object_cid'])==
        (pid,inc,cut._head['run_object_cid']),D.WRONG_INCARNATION)
    inputs=reconstruct(fleet,job['batch'],deadline=deadline,cancel=cancel).receipt
    prior=accepted(cut,job)
    if prior is not None:
        from mesh.control.native_faa_paging import checkpoint_anchors
        if checkpoint_anchors(run):
            from mesh.runtime.native_faa_anchor_manifest import supervisor_baseline
            baseline = supervisor_baseline(fleet, cut, prior, job)
        else:
            baseline = prior['observed']['after']
    else:
        from mesh.runtime import fleet_native_opening_numerical as opening
        rows = certification(run, cut.blob(run['recompute_policy']['certification_cid']))['initial_states']
        matches = [r for r in rows if (r['participant_id'], r['incarnation'], r['source']) == (pid, inc, job['source'])]
        require(len(matches) == 1, D.REFUSED_DIGEST)
        baseline = (opening.baseline(cut, job, matches[0], opening.head(cut, pid, inc)) if opening.enabled(run)
                    else matches[0]['observation'])
    observation=body['observation']
    require(observation['before']==baseline and observation['batch_digest']==inputs['batch_digest'] and
        observation['actual_tokens']==inputs['unmasked_input_positions'],D.REFUSED_DIGEST)
    value=commitment(dict(v=1,**S.binding_of(run),participant_id=pid,incarnation=inc,
        sequence=job['sequence'],job_cid=ids.cid(body['original']['job']),**observation,
        original_expiry_unix_ms=job['expiry_unix_ms']),run)
    raw=cbor.encode(body)
    def close():
        import time
        require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
        cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
        require(time.time_ns()//1_000_000 < job['expiry_unix_ms'],D.REFUSED_DEADLINE)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        close()
        db=fleet.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS native_training_commit_sign '
            '(seq INTEGER PRIMARY KEY, request BLOB NOT NULL, signed BLOB NOT NULL)')
        saved=db.execute('SELECT request,signed FROM native_training_commit_sign WHERE seq=?',
            (job['sequence'],)).fetchone()
        require(saved is None or saved[0]==raw,D.PAYLOAD_FORK)
        signed=saved[1] if saved else envelope.sign(COMMITMENT,value,fleet.learner.identity.seed)
        close()
        if saved is None:
            require(db.execute('SELECT COUNT(*) FROM native_training_commit_sign').fetchone()[0] <
                run['replay_window_keys'],D.REFUSED_LIMIT)
            db.execute('INSERT INTO native_training_commit_sign VALUES (?,?,?)',(job['sequence'],raw,signed))
    close()
    return dict(signed=signed)


def precommit(fleet, original, numerical, sequence, *, deadline, peer):
    """Original actual learner journal -> signed commitment -> original G CAS."""
    from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
    from mesh.runtime.fleet_native_job_transport import exchange
    from mesh.data.native_training import commitment_names
    from mesh.data.native_verification import receipt_body
    from mesh.control import txn as T
    require(type(numerical) is NativeNumericalJournal and numerical.client is fleet.client and
        numerical.inputs.run==S.RUN_OBJECTS.encode(fleet.run),D.REFUSED_BINDING)
    checked=numerical.resolve(sequence,deadline=deadline)
    end=min(deadline,cbor.from_f64be(checked['original']['deadline']))
    ReadBudget(end,fleet.client.endpoint.cancel).check()
    actual=checked['result']
    observation=dict(before=checked['original']['before'],after=actual['after'],
        batch_digest=actual['batch']['batch_digest'],actual_tokens=actual['actual_tokens'],
        optimizer_committed=actual['optimizer_committed'])
    signed=fleet.client.request('NativeTrainingCommitSign',dict(original=original,observation=observation),
        deadline=end)['signed']
    answer=exchange(fleet,dict(original,kind='native-training-commit',commitment=signed),deadline=end,peer=peer)
    key,q=commitment_names(fleet.client.context['participant_id'],fleet.client.context['incarnation'],sequence)
    value=receipt_body(S.OPERATION_RECEIPT.encode(answer['receipt']),q,fleet.run,key)
    require(value['payload_hash']==T.payload_hash(dict(original=original,commitment=signed)),D.REFUSED_RECEIPT)
    return answer
