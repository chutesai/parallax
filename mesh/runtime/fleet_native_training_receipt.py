"""Read the original productive G outcome in its consumer's accepted projection."""
from dataclasses import dataclass

from mesh.control import members as M, native_training_source as N, schema as S, txn as T
from mesh.control.native_learner_roster import admit
from mesh.data import native_training as training
from mesh.data.native_verification import receipt_body
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.fleet_native_grant_reads import read_grant_cut
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeTrainingReceipt'


@dataclass(frozen=True)
class TrainingPredecessor:
    sequence: int
    job: bytes
    after: dict | None
    source_head_cid: bytes


@scoped
def request(fleet, body, *, deadline, cancel):
    require(type(body) is dict and set(body) in ({'sequence'}, {'v', 'sequence'},
            {'sequence', 'services_head'}, {'v', 'sequence', 'services_head'})
            and type(body['sequence']) is int
            and ('services_head' not in body or ids.is_cid(body['services_head'])),
            D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    cut = read_grant_cut(fleet, budget, qualify=True)
    run, sequence = cut._run, body['sequence']
    predecessor = set(body) == {'v', 'sequence'}
    detailed = 'v' in body and not predecessor
    if predecessor:
        from mesh.control.native_training_policy import BLOCK_POLICY
        require(type(body['v']) is int and (body['v'] in (3, 5) or (body['v'] == 4 and sequence == 0))
                and run.get('native_training') == BLOCK_POLICY
                and 'native_fold_round' in run, D.REFUSED_POLICY)
    if detailed:
        from mesh.runtime.fleet_native_faa_samples import selected
        require(type(body['v']) is int and body['v'] == 2 and selected(run), D.REFUSED_POLICY)
    pid, inc = cut.participant_id, cut.incarnation
    require(N.enabled(run) and 'native_learner_roster' in run, D.REFUSED_POLICY)
    admit(run, pid, inc)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    require((0 if predecessor else 1) <= sequence <= run['replay_window_keys'], D.REFUSED_BINDING)
    domain = 'ownership'
    if 'services_head' in body:
        require(cut.head_cid == body['services_head'], D.HEAD_BELOW_FLOOR)
        domain = 'services'
    evidence = accepted(cut, sequence, domain) if sequence else None
    if predecessor:
        reply = _predecessor(cut, sequence, evidence, window=body['v'] == 5)
        if body['v'] == 4:
            from mesh.runtime.fleet_native_artifacts import accepted_source
            from mesh.runtime.fleet_native_opening_numerical import head, released_checkpoint
            cid, _, source = accepted_source(cut, run_object=run, participant_id=pid, incarnation=inc)
            reply.update(source=cid, observation=released_checkpoint(cut, cid, source, head(cut, pid, inc)))
    elif evidence is None:
        reply = dict(accepted=False)
    else:
        reply = evidence['receipt']
        if detailed:
            from mesh.runtime.fleet_native_faa_origin import measure
            origin = measure(cut, evidence['source'], evidence['assignment'], evidence['job'],
                             evidence['observed'], evidence['effect'])
            reply = dict(receipt=reply, origin=origin)
    cut._participant_fences()
    cut._check_current()
    fleet.learner._check()
    budget.check()
    return reply


def _predecessor(cut, sequence, evidence, *, window=False):
    from mesh.data.native_verification import CONTEXT
    pid, inc = cut.participant_id, cut.incarnation
    next_op = pid, inc, sequence + 1
    cut._source('services', '0')
    # An effect can outlive its live row (and its receipt can move to an
    # archive). Any surviving evidence rules out a fresh numerical operation.
    archive_receipts = {}
    for domain, row_name, effect in (
        ('services', 'native-replay-job', 'native-replay-submit'),
        ('services', 'native-replay-observation', 'native-replay-result'),
        ('grants', 'native-training-commitment', 'native-training-commit'),
        ('grants', 'native-verification-assignment', 'native-verification-issue'),
        ('grants', 'native-verification-result', 'native-verification-complete'),
        ('grants', 'native-canonical-checkpoint', 'native-checkpoint'),
        ('grants', 'native-training', 'native-training'),
    ):
        q = T.q_key(effect, *next_op)
        require((domain, '0', S.rest(row_name, *next_op)) not in cut._rows and
                (domain, '0', 'op/'+q) not in cut._rows, D.UNKNOWN_COMMIT,
                'the next local microstep already has remote numerical work')
        archive_receipts.setdefault((domain, T.archive_bucket(q)), set()).add(q)
    for index, ((domain, partition, key), raw) in enumerate(cut._rows.items()):
        if index % 256 == 0:
            cut.budget.check()
        if partition == '0' and key.startswith('replay/archive/'):
            queries = archive_receipts.get((domain, key.split('/')[2]))
            if queries:
                cut.budget.check()
                require(all(entry['q'] not in queries for entry in T.decode_archive_page(raw)),
                        D.UNKNOWN_COMMIT, 'the next native operation already has an archived receipt')
    progress_key = training.progress_key(pid, inc)
    if sequence == 0:
        require(('grants', '0', progress_key) not in cut._rows and
                ('grants', '0', S.rest('native-verification-subject', pid, inc)) not in cut._rows,
                D.REFUSED_PREDECESSOR)
        return dict(initial=True, source_head_cid=cut.head_cid)
    require(evidence is not None, D.REFUSED_RECEIPT)
    prefix = None
    if window:
        prefix = _window(cut, sequence, evidence)
    elif evidence['observed']['before']['microsteps'] > 0:
        _previous_partial(cut, sequence - 1, evidence)
    progress = training.progress(cut.record('grants', progress_key, cbor).value, cut._run)
    after = evidence['observed']['after']
    require((progress['participant_id'], progress['incarnation'], progress['sequence']) == (pid, inc, sequence)
            and progress['record_cid'] == evidence['receipt']['training_cid'] and progress['after'] == after
            and progress['productive_unmasked_tokens'] == after['productive_tokens'], D.REFUSED_PREDECESSOR)
    signed = cbor.decode(evidence['checkpoint']['request'])
    reply = dict(receipt=evidence['receipt'], original={name:signed[name] for name in CONTEXT})
    if window:
        reply['window'] = prefix
    return reply


def check_predecessor(journal, run, *, steps, tokens, deadline):
    """Before another productive pull, bind this rank's last step to G and the owner's T58."""
    budget = ReadBudget(deadline, journal.client.endpoint.cancel)
    with budget.locked(journal.journal.lock):
        journal._check()
        db = journal.journal.db
        previous = db.execute('SELECT seq,original,phase,result FROM native_numerical_observation '
                              'ORDER BY seq DESC LIMIT 1').fetchone()
    if previous is None:
        require(steps == tokens == 0, D.REFUSED_PREDECESSOR,
                'nonzero resident progress lacks its original native numerical journal')
        from mesh.runtime.fleet_native_numerical import validate
        fresh = journal.client.request(OPERATION, dict(v=4, sequence=0), deadline=deadline)
        require(type(fresh) is dict and set(fresh) == {'initial', 'source_head_cid', 'source', 'observation'}
                and fresh['initial'] is True and ids.is_cid(fresh['source_head_cid'])
                and fresh['source'] == journal.inputs.source, D.REFUSED_RECEIPT)
        expected = validate(fresh['observation'])
        require(expected['steps'] == expected['productive_tokens'] == expected['microsteps'] == 0,
                D.REFUSED_PREDECESSOR)
        budget.check()
        return TrainingPredecessor(0, b'', expected, fresh['source_head_cid'])
    seq, raw, phase, result = previous
    require(phase == 'INPUT_VERIFIED', D.REFUSED_PREDECESSOR)
    measured = cbor.decode(result)
    require((steps, tokens) == (measured['after']['steps'], measured['after']['productive_tokens']),
            D.REFUSED_PREDECESSOR)
    accepted = journal.client.request(OPERATION, dict(v=5, sequence=seq), deadline=deadline)
    require(type(accepted) is dict and set(accepted) == {'original', 'receipt', 'window'}, D.REFUSED_RECEIPT,
            'previous native training requires its G and ownership receipts')
    identity = journal.client.context
    verify_local(accepted['receipt'], run, identity['participant_id'], identity['incarnation'], seq,
                 accepted['original'], cbor.decode(raw)['before'], measured)
    with budget.locked(journal.journal.lock):
        journal._check()
        from mesh.runtime.native_productive_observation import check_resident_window
        check_resident_window(journal, seq, measured['after'], accepted['window'], budget)
        require(db.execute('SELECT seq,original,phase,result FROM native_numerical_observation '
                           'ORDER BY seq DESC LIMIT 1').fetchone() == previous, D.PAYLOAD_FORK)
    return TrainingPredecessor(seq, accepted['original']['job'], measured['after'],
                               accepted['receipt']['source_head_cid'])


def accepted(cut, sequence, domain):
    """Authenticate the G report, independent checkpoint and destination's exact T58 import."""
    run = cut._run
    projection = projected(cut, sequence, domain)
    if projection is None:
        return None
    value, record = projection
    _, work, checkpoint, observed, job, _ = training.verify_report(record['report'], cut)
    _, name, q, payload = training.identity(record['report'], run)
    require(cut.record('grants', name, cbor).raw == cbor.encode(record), D.REFUSED_RECEIPT)
    effect = cut.record('grants', 'op/'+q, S.OPERATION_RECEIPT)
    require(receipt_body(effect.raw, q, run, name)['payload_hash'] == T.payload_hash(payload),
            D.REFUSED_RECEIPT)
    assignment = work.validate(run)
    reply = dict(accepted=True, report=record['report'], receipt=effect.raw,
                 job_cid=assignment['job_cid'], training_cid=value['training_cid'], source_head_cid=cut.head_cid)
    return dict(receipt=reply, source=value, assignment=assignment, checkpoint=checkpoint, job=job,
                observed=observed, effect=effect)


def _previous_partial(cut, sequence, current, *, include_masked=False):
    cut.budget.check()
    require(sequence > 0, D.REFUSED_PREDECESSOR)
    prior = accepted(cut, sequence, 'ownership')
    require(prior is not None, D.REFUSED_RECEIPT, 'partial microstep lacks its ownership T58')
    require(current['job']['v'] == 3 and current['job']['predecessor'] == {
        'sequence': sequence, 'record_cid': ids.cid(cbor.encode(prior['checkpoint']))},
        D.REFUSED_PREDECESSOR)
    previous = prior['observed']
    neutral = include_masked and previous['actual_tokens'] == 0 and previous['before'] == previous['after']
    require(not previous['optimizer_committed'] and (previous['actual_tokens'] > 0 or neutral) and
            previous['after'] == current['observed']['before'], D.REFUSED_PREDECESSOR,
            'resident numerical state changed within the optimizer window')
    return prior


def accepted_optimizer_window(cut, sequence):
    """Read the complete window behind the owner's productive optimizer checkpoint."""
    final = accepted(cut, sequence, 'ownership')
    require(final is not None, D.REFUSED_RECEIPT)
    result = final['observed']
    require(result['optimizer_committed'] and result['after']['microsteps'] == 0, D.REFUSED_PREDECESSOR)
    return dict(final, window=_window(cut, sequence, final))


def _window(cut, sequence, final):
    result = final['observed']
    # verify_report has already checked this count against the original
    # learner's signed class. Never infer it from a grant's input token count.
    count = result['before']['microsteps'] + 1
    require(0 < count <= sequence, D.REFUSED_PREDECESSOR)
    current = final
    receipts = [window_entry(sequence, final['receipt'], result)]
    seq = sequence
    remaining = count - 1
    while remaining:
        seq -= 1
        current = _previous_partial(cut, seq, current, include_masked=True)
        remaining -= int(current['observed']['actual_tokens'] > 0)
        require(current['observed']['before']['microsteps'] == remaining, D.REFUSED_PREDECESSOR)
        receipts.append(window_entry(seq, current['receipt'], current['observed']))
    require(current['observed']['before']['microsteps'] == 0, D.REFUSED_PREDECESSOR)
    return window_record(list(reversed(receipts)))


def window_entry(sequence, receipt, observed):
    # Only the outer delivery head can advance when reading a confirmed
    # receipt again. The productive effect and its signed report are immutable.
    return dict(measurement=window_measurement(sequence, observed['before'], observed['after'],
                    observed['batch_digest'], observed['actual_tokens'], observed['optimizer_committed']),
                sequence=sequence, job=receipt['job_cid'], record=receipt['training_cid'],
                effect=ids.cid(receipt['receipt']), report=ids.cid(receipt['report']),
                before=observed['before']['productive_tokens'], after=observed['after']['productive_tokens'],
                actual_tokens=observed['actual_tokens'])


def window_measurement(sequence, before, after, batch, tokens, committed):
    return ids.cid(cbor.encode(dict(sequence=sequence, before=before, after=after, batch_digest=batch,
                                    actual_tokens=tokens, optimizer_committed=committed)))


def window_record(entries):
    before, after = entries[0]['before'], entries[-1]['after']
    require(after - before == sum(entry['actual_tokens'] for entry in entries), D.REFUSED_DIGEST)
    return dict(v=1, first=entries[0]['sequence'], last=entries[-1]['sequence'],
                before=before, after=after, receipts_cid=ids.cid(cbor.encode(entries)),
                measurements_cid=ids.cid(cbor.encode([entry['measurement'] for entry in entries])))


def projected(cut, sequence, domain):
    """Verify this consumer's original immutable G export and T58 cursor."""
    run, pid, inc = cut._run, cut.participant_id, cut.incarnation
    key = N.key_for(pid, inc, sequence)
    cut._source(domain, '0')
    if (domain, '0', key) not in cut._rows:
        return None
    row = cut.record(domain, key, N.SOURCE)
    def control_key(kid):
        return cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid)
    value, _, _, _, record = N.verify(row.raw, run=run, fetch=cut.blob, control_key=control_key)
    require((value['participant_id'], value['incarnation'], value['sequence']) == (pid, inc, sequence),
            D.REFUSED_BINDING)
    cursor = cut.record(domain, 'source/'+key, M.PROJECTION_CURSOR)
    N.cursor_matches(cursor.value, value, run)
    return value, record


def confirm(replay):
    """Bind the accepted outcome to the original retained rank operation and job."""
    from mesh.runtime.fleet_native_job_transport import NativeRelayReplay
    require(type(replay) is NativeRelayReplay, D.REFUSED_AUTH)
    producer, fleet = replay.producer, replay.fleet
    producer.recheck()
    seq = producer.operation.sequence
    result = fleet.client.request(OPERATION, dict(sequence=seq), deadline=replay.deadline)
    if type(result) is dict and set(result) == {'accepted'} and result['accepted'] is False:
        return None
    require(producer.operation.documents.batch_digest == producer.result['batch']['batch_digest'], D.REFUSED_DIGEST)
    verify_local(result, fleet.run, fleet.client.context['participant_id'], fleet.client.context['incarnation'],
                 seq, replay.original, producer.original['before'], producer.result)
    producer.recheck()
    return result


def verify_local(result, run, pid, inc, seq, original, before, measured):
    """Check a retained productive receipt against the exact local numerical row and signing key."""
    from mesh.data.native_verification import CONTEXT
    require(type(original) is dict and set(original) == set(CONTEXT) and all(
            type(value) is bytes and 0 < len(value) <= S.CONTROL_BYTES for value in original.values()),
            D.REFUSED_BINDING)
    require(type(result) is dict and set(result) == {'accepted','report','receipt','job_cid',
            'training_cid','source_head_cid'} and result['accepted'] is True and
            result['job_cid'] == ids.cid(original['job']) and
            all(ids.is_cid(result[k]) for k in ('source_head_cid', 'training_cid')), D.REFUSED_RECEIPT)
    from mesh.control.native_training_policy import REPORT
    join = envelope.open_envelope(original['join_certificate'])['_body']
    require(ids.participant_id(join['node_pubkey']) == pid and
            (join['participant_id'], join['incarnation']) == (pid, inc), D.REFUSED_BINDING)
    from mesh.control import native_replay_job as J
    job = J.job(envelope.verify(J.JOB, original['job'], join['node_pubkey']).body, run)
    require((job['participant_id'], job['incarnation'], job['sequence']) == (pid, inc, seq), D.REFUSED_BINDING)
    envelope.verify(REPORT, result['report'], join['node_pubkey'])
    value, key, q, payload = training.identity(result['report'], run)
    require((value['participant_id'], value['incarnation'], value['sequence']) ==
            (pid, inc, seq) and
            value['before'] == before and value['after'] == measured['after'] and
            value['batch_digest'] == measured['batch']['batch_digest'] == job['batch']['batch_digest'] and
            value['original_expiry_unix_ms'] == job['expiry_unix_ms'] and
            value['actual_tokens'] == measured['actual_tokens'] and
            value['optimizer_committed'] == measured['optimizer_committed'], D.REFUSED_DIGEST)
    require(receipt_body(result['receipt'], q, run, key)['payload_hash'] == T.payload_hash(payload),
            D.REFUSED_RECEIPT)
    return job, value
