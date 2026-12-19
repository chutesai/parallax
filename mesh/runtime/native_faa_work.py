"""Derive native FAA work from the services T58 and the independently certified G samples."""
import time

from mesh.control import native_replay_job as J, schema as S
from mesh.control.native_checkpoint_source import read_manifest
from mesh.control.native_faa_paging import accepted_work, checkpoint_samples, validate
from mesh.control.native_faa_seed import NAMES
from mesh.control.native_learner_roster import admit
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.fleet_native_checkpoint import CheckpointPublication, sample_source
from mesh.runtime.fleet_native_faa_origin import measure
from mesh.runtime.fleet_native_faa_packet import encode, packet_identities
from mesh.runtime.fleet_native_faa_samples import sample_frame
from mesh.runtime.fleet_native_training_receipt import accepted, projected
from mesh.runtime.fleet_proofs import FaaSnapshot
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def window(cut, sequence, *, retain_terminal=None):
    run, pid, inc = cut._run, cut.participant_id, cut.incarnation
    validate(run)
    require(checkpoint_samples(run) and 'native_learner_roster' in run, D.REFUSED_POLICY)
    admit(run, pid, inc)
    require(type(sequence) is int and 0 < sequence <= run['replay_window_keys'], D.REFUSED_BINDING)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    member = cut.current_participant(pid).value
    history = []
    while sequence > 0:
        cut.budget.check()
        evidence = accepted(cut, sequence, 'services')
        require(evidence is not None, D.RETRY_UNAVAILABLE, 'productive G source absent from services')
        checkpoint, job, observed = (evidence[key] for key in ('checkpoint', 'job', 'observed'))
        original = cbor.decode(checkpoint['request'])
        require(envelope.verify(J.JOB, original['job'], member['node_pubkey']).body == job
                and job['run_object_cid'] == cut._head['run_object_cid'], D.REFUSED_SIGNATURE)
        worker = cut.current_participant(job['worker_pid']).value
        require(worker['incarnation'] == job['worker_inc'] and
                J.observation(envelope.verify(J.OBSERVATION, checkpoint['observation'], worker['node_pubkey']).body,
                              original['job']) == observed, D.REFUSED_SIGNATURE)
        require(time.time_ns() // 1_000_000 < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
        if history:
            following = history[-1]['observed']
            require(not observed['optimizer_committed'] and observed['after'] == following['before']
                    and observed['after']['microsteps'] == observed['before']['microsteps'] + int(observed['actual_tokens'] > 0),
                    D.REFUSED_PREDECESSOR)
        else:
            require(observed['optimizer_committed'] and observed['after']['microsteps'] == 0, D.REFUSED_PREDECESSOR)
        owner = projected(cut, sequence, 'ownership')
        require(owner is not None and owner[0]['training_cid'] == evidence['source']['training_cid']
                and owner[1]['report'] == evidence['receipt']['report'], D.REFUSED_RECEIPT)
        evidence['origin'] = measure(cut, evidence['source'], evidence['assignment'], job, observed, evidence['effect'],
                                     retain=retain_terminal)
        history.append(evidence)
        if observed['before']['microsteps'] == 0:
            return list(reversed(history))
        sequence -= 1
    require(False, D.REFUSED_PREDECESSOR, 'incomplete native optimizer history')


def derive(cut, sequence, *, readers, read_state):
    return _derive(cut, sequence, window(cut, sequence), readers=readers,
        read_states=lambda rows: {name: read_state(row) for name, row in rows.items()})


def _derive(cut, sequence, history, *, readers, read_states):
    from mesh.runtime.cpu_faa_work import measure_norm
    run, pid, inc = cut._run, cut.participant_id, cut.incarnation
    final = history[-1]
    rows = {}
    for name in NAMES:
        row = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
        require(all(row.cid == item['job']['faa_bases'][name] for item in history), D.REFUSED_PREDECESSOR)
        rows[name] = row
    states = read_states(rows)
    bases = {name: (row.value, FaaSnapshot.from_record(name, states[name], row.value, run=run))
             for name, row in rows.items()}
    jobs = [item['origin']['job'] for item in history]
    identities = packet_identities(cut._head['run_object_cid'], pid, inc, jobs, bases)
    sources = []
    for item in history:
        job, observed = item['job'], item['observed']
        read_many = readers(item)
        def read_part(cid, many=read_many):
            return many([cid])[0]
        raw = read_manifest(item['checkpoint']['manifest_locator'], read_part, cut.budget.check)
        pub = CheckpointPublication(raw, run, read_part, boundary=cut.budget.check)
        require(pub.value['samples'] == sample_source(job['batch']['batch_id'], observed['actual_tokens'],
                                                      observed['samples_cid']), D.REFUSED_DIGEST)
        require(bool(pub.value['coordinates']) == observed['optimizer_committed'], D.REFUSED_DIGEST)
        sources.append((pub, read_many))
    coordinates = sources[-1][0].value['coordinates']
    require(coordinates['step'] == final['observed']['after']['steps'], D.REFUSED_PREDECESSOR)

    def frames():
        for pub, read_many in sources:
            sample = pub.value['samples']
            if sample['actual_tokens']:
                yield sample_frame(pub, read_many)

    packets = encode(bases, frames(), identities=identities, boundary=cut.budget.check, **coordinates)
    origins = [item['origin'] for item in history]
    mask = b''.join(item['assignment']['mask'] for item in history)
    terms = [part for origin in origins for part in origin['terminals']]
    signed_inputs = cbor.encode(dict(v=1, origins=origins))
    rng = ids.sha256(cbor.encode([item['observed']['before']['digest'] for item in history]))
    expires = min(origin['expires'] for origin in origins)
    pubkey = cut.current_participant(pid).value['node_pubkey']
    result = {}
    for name, packet in packets.items():
        from mesh.runtime.native_faa_packet_pages import from_packet
        record = bases[name][0]
        index = from_packet(run, name, jobs[-1], bytes.fromhex(identities[name]), packet)
        labels = {ids.cid(packet): 'faa-packet-data', ids.cid(signed_inputs): 'native-faa-update-inputs',
                  ids.cid(mask): 'productive-mask', ids.cid(index): 'native-faa-packet-pages'}
        for part in terms:
            labels[part['grant']] = 'native-faa-grant' if accepted_work(run) else 'grant'
            labels[part['complete']] = 'native-faa-terminal' if accepted_work(run) else 'operation-receipt'
        deps = S.dependency_vector_bytes(cbor.sorted_iarray([dict(cid=k, record=v) for k,v in labels.items()], ('cid',)))
        digest = ids.sha256(packet)
        work = S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(dict(v=2, **cut.binding, name=name, participant_id=pid,
            incarnation=inc, seq=coordinates['step'], base_version=record['version'], rng_context=rng,
            payload_cid=ids.CID_PREFIX+digest, payload_digest=digest, grant_cid=terms[-1]['grant'],
            completion_cid=terms[-1]['complete'], assignment_cid=ids.cid(signed_inputs),
            policy_cid=ids.cid(cut.policy().raw), work_class='training', input_tokens=len(mask),
            productive_unmasked_tokens=sum(mask), norm=cbor.f64be(measure_norm(name, packet)),
            source_generation=final['source']['source_generation'], source_revision=final['source']['source_revision'],
            dependencies=ids.cid(deps), work_id=bytes.fromhex(identities[name]), producer_pubkey=pubkey,
            capture_seq=sequence, measurement_cid=ids.cid(mask), source_head_cid=final['source']['source_head_cid'],
            source_vector_cid=final['source']['source_vector_cid'], dependency_vector_cid=ids.cid(deps),
            original_deadline_unix_ms=expires))
        meta = S.FAA_PACKET_METADATA.encode(dict(v=2, **cut.binding,
            **{k:record[k] for k in ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')},
            participant_id=pid, incarnation=inc, seq=coordinates['step'], base_version=record['version'],
            packet_cid=ids.CID_PREFIX+digest, packet_digest=digest, actual_tokens=sum(mask),
            grant_context=ids.sha256(cbor.encode([p['grant'] for p in terms])), rng_context=rng,
            work_cid=ids.cid(work), work_digest=ids.sha256(work)))
        result[name] = dict(work=work, metadata=meta, packet=packet, dependencies=deps,
                            index=index, mask=mask, inputs=signed_inputs)
    cut._participant_fences()
    cut._check_current()
    require(time.time_ns() // 1_000_000 < expires, D.REFUSED_DEADLINE)
    return result


@scoped
def sign(fleet, body, *, deadline, cancel):
    """Sign both canonical measurements from one qualified cut and one journal transaction."""
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.fleet_native_checkpoint_source import part_reader, read_scope
    from mesh.runtime.fleet_native_faa import opening_states
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_state_transfer import _bounded_statements

    require(type(body) is dict and set(body) == {'sequence', 'job', 'packets'}
            and type(body['sequence']) is int and ids.is_cid(body['job'])
            and type(body['packets']) is dict and set(body['packets']) == set(NAMES)
            and all(ids.is_cid(cid) for cid in body['packets'].values()), D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_window import reader_for
    from mesh.identity.owner_capability import verify_data_capability
    budget = ReadBudget(deadline, cancel)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    cut = read_grant_cut(fleet, budget, qualify=False)
    reader = reader_for(fleet, cut)
    assessment, _ = verify_data_capability(cut, trust=reader.trust, subject=reader.subject,
                                           join_certificate=reader.join_certificate)
    evidence = envelope.open_envelope(assessment.sources.evidence_raw)['_body']
    pid, inc = cut.participant_id, cut.incarnation
    require((reader.subject.participant_id, reader.subject.incarnation) == (pid, inc), D.WRONG_INCARNATION)
    pub = cut.current_participant(pid).value['node_pubkey']
    session = cut.session(pid, inc).value
    original = cbor.encode(body)

    def readers(item):
        sequence = item['source']['sequence']
        if sequence == body['sequence']:
            require(item['assignment']['job_cid'] == body['job'], D.PAYLOAD_FORK)
        return part_reader(fleet, cut, sequence, ids.cid(cbor.encode(item['checkpoint'])))

    with read_scope():
        history = window(cut, body['sequence'])
        measured = _derive(cut, body['sequence'], history, readers=readers,
                           read_states=lambda rows: opening_states(fleet, cut, rows))
    require({name: ids.cid(result['packet']) for name, result in measured.items()} == body['packets'],
            D.REFUSED_DIGEST, 'retained rank packet differs from independent G measurement')
    expires = min(S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(value['work'])['original_deadline_unix_ms']
                  for value in measured.values())

    def current():
        budget.check()
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        require(not fleet._closed, D.REFUSED_STATE)
        fleet.learner._check()
        require((fleet.learner.pid, fleet.learner.inc, fleet.learner.identity.node_pubkey) ==
                (pid, inc, pub), D.WRONG_INCARNATION)
        now = time.time_ns() // 1_000_000
        require(max(assessment.inputs.not_before_unix_ms, evidence['not_before_unix_ms']) <= now <
                min(session['fresh_until'], assessment.inputs.expiry_unix_ms, evidence['expiry_unix_ms']), D.REFUSED_AUTH)
        require(now < expires, D.REFUSED_DEADLINE)
        cut._participant_fences()
        cut._check_current()

    db = fleet.journal.db
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock), _bounded_statements(
            db, deadline, cancel) as execute:
        current()
        execute('CREATE TABLE IF NOT EXISTS native_faa_work_certificates '
                '(sequence INTEGER PRIMARY KEY, request BLOB NOT NULL, reply BLOB NOT NULL)')
        execute('BEGIN IMMEDIATE')
        try:
            old = execute('SELECT request,reply FROM native_faa_work_certificates WHERE sequence=?',
                          (body['sequence'],)).fetchone()
            if old is None:
                seed = fleet.learner.identity.seed
                reply = {name: dict(index=value['index'], dependencies=value['dependencies'],
                                    work=envelope.sign('productive-work-evidence', value['work'], seed),
                                    metadata=envelope.sign('faa-packet', value['metadata'], seed))
                         for name, value in measured.items()}
                execute('INSERT INTO native_faa_work_certificates VALUES (?,?,?)',
                        (body['sequence'], original, cbor.encode(reply)))
            else:
                require(old[0] == original, D.PAYLOAD_FORK)
                reply = cbor.decode(old[1])
            verify(reply, measured, pub)
            current()
            execute('COMMIT')
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
        current()
        return reply


def verify(reply, measured, pub):
    require(type(reply) is dict and set(reply) == set(NAMES), D.REFUSED_BINDING)
    for name, signed in reply.items():
        require(type(signed) is dict and set(signed) == {'work', 'metadata', 'index', 'dependencies'} and
                signed['index'] == measured[name]['index'] and signed['dependencies'] == measured[name]['dependencies'], D.REFUSED_BINDING)
        require(envelope.verify('productive-work-evidence', signed['work'], pub).body_bytes == measured[name]['work']
                and envelope.verify('faa-packet', signed['metadata'], pub).body_bytes == measured[name]['metadata'],
                D.PAYLOAD_FORK)
