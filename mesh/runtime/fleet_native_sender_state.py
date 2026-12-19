"""Locate a sender's next replay operation in its accepted G and ownership cuts."""
from mesh.control import native_replay_job as J, native_training_source as N, schema as S, txn as T
from mesh.control.native_checkpoint_source import source as checkpoint_source
from mesh.control.native_learner_roster import admit
from mesh.data import native_training as training
from mesh.data.native_verification import receipt_body
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.fleet_native_grant_reads import read_grant_cut
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeLearnerReplayState'


def stage(cut, original):
    run = cut._run
    pid, inc = cut.participant_id, cut.incarnation
    require('native_learner_roster' in run and cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_POLICY)
    admit(run, pid, inc)
    require(type(original) is dict and set(original) == {'job', 'join_certificate', 'worker_join_certificate'} and
            all(type(v) is bytes and 0 < len(v) <= S.CONTROL_BYTES for v in original.values()) and
            len(cbor.encode(original)) <= J.MAX_CONTEXT_BYTES, D.REFUSED_BINDING)
    member = cut.current_participant(pid).value
    job = J.job(envelope.verify(J.JOB, original['job'], member['node_pubkey']).body, run)
    require((job['participant_id'], job['incarnation']) == (pid, inc) and
            job['run_object_cid'] == cut._head['run_object_cid'] and job['v'] == 3, D.REFUSED_BINDING)
    sequence = job['sequence']
    coord = pid, inc, sequence
    cut._source('grants', '0')
    cut._source('ownership', '0')
    rows = {k:raw for (domain, part, k), raw in cut._rows.items() if (domain, part) == ('grants', '0')}
    assignment_key = S.rest('native-verification-assignment', *coord)
    result_key = S.rest('native-verification-result', *coord)
    checkpoint_key = S.rest('native-canonical-checkpoint', *coord)
    productive_key = training.key_for(*coord)
    imported = ('ownership', '0', N.key_for(*coord)) in cut._rows

    def receipt(operation, key, payload):
        q = T.q_key(operation, *coord)
        effect = cut.record('grants', 'op/'+q, S.OPERATION_RECEIPT)
        require(receipt_body(effect.raw, q, run, key)['payload_hash'] == T.payload_hash(payload), D.REFUSED_RECEIPT)
        return effect.raw

    if assignment_key not in rows:
        require(not imported and not any(k in rows for k in (result_key, checkpoint_key, productive_key)),
                D.REFUSED_PREDECESSOR)
        return 'submit'
    from mesh.runtime.fleet_native_original_assignment import issued_work
    work, assigned = issued_work(rows, run, *coord, signed_original=original)
    req, issued = work.request, work.authorization
    if result_key not in rows:
        require(not imported and checkpoint_key not in rows and productive_key not in rows, D.REFUSED_PREDECESSOR)
        return 'verifying'
    completed = cbor.decode(rows[result_key])
    require(type(completed) is dict and set(completed) == {'v', *S.binding_of(run), 'assignment', 'authorization',
            'observation'} and type(completed['v']) is int and completed['v'] == 1 and
            S.binding_of(completed) == S.binding_of(run) and completed['assignment'] == work.assignment and
            completed['authorization'] == issued, D.REFUSED_RECEIPT)
    receipt('native-verification-complete', result_key,
                           dict(work=work.encode(), result=completed['observation']))
    worker = cut.current_participant(job['worker_pid']).value
    require(worker['incarnation'] == job['worker_inc'] and worker['status'] == 'live' and
            not worker.get('pending_revoke_id'), D.REFUSED_AUTH)
    observation = J.observation(envelope.verify(J.OBSERVATION, completed['observation'],
                                                worker['node_pubkey']).body, original['job'])
    require(observation['before'] == assigned['before'] and observation['batch_digest'] == assigned['batch_digest'],
            D.REFUSED_DIGEST)
    if checkpoint_key not in rows:
        require(not imported and productive_key not in rows, D.REFUSED_PREDECESSOR)
        return 'checkpoint'
    checkpoint, _ = checkpoint_source(rows, run, participant_id=pid, incarnation=inc, sequence=sequence)
    require(checkpoint['request'] == req and checkpoint['observation'] == completed['observation'],
            D.REFUSED_RECEIPT)
    if productive_key not in rows:
        require(not imported, D.REFUSED_PREDECESSOR)
        return 'training'
    record = cbor.decode(rows[productive_key])
    require(type(record) is dict and type(record.get('report')) is bytes, D.REFUSED_RECEIPT)
    report = record['report']
    _, original_work, _, _, _, _ = training.verify_report(report, cut)
    require(original_work == work, D.REFUSED_RECEIPT)
    receipt('native-training', productive_key, dict(report=report))
    # Only NativeTrainingReceipt can confirm the T58 source against the
    # retained operation. This read grants no numerical or install authority.
    return 'confirm' if imported else 'projecting'


@scoped
def request(fleet, body, *, deadline, cancel):
    require(type(body) is dict and set(body) == {'original'}, D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline, cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    phase = stage(cut, body['original'])
    cut._participant_fences()
    cut._check_current()
    fleet.learner._check()
    budget.check()
    return dict(stage=phase, job_cid=ids.cid(body['original']['job']))
