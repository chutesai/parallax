"""Read the native T5 training stamp at the installed learner's owner safe point."""
from dataclasses import fields
import time

from mesh.control import schema as S
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_async import AsyncSnapshot, productive_stamp
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.fleet_native_grant_reads import read_grant_cut
from mesh.runtime.fleet_native_training_receipt import accepted_optimizer_window
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATION = 'NativeProductiveObservation'
KIND = 'native-productive-observation'


def expected(cut, packet, *, parent, owner_digest):
    stamp, _ = _expected_window(cut, packet, parent=parent, owner_digest=owner_digest)
    return stamp


def _expected_window(cut, packet, *, parent, owner_digest, committed=False):
    """Rebuild E's stamp from the signed packet, physical owner and original G/T58."""
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    member = cut.current_participant(cut.participant_id).value
    row = CONTRIBUTION.decode(envelope.verify('trunk-contribution', packet, member['node_pubkey']).body_bytes)
    pid, inc = cut.participant_id, cut.incarnation
    require(S.binding_of(row) == cut.binding and (row['participant_id'], row['incarnation']) == (pid, inc),
            D.REFUSED_BINDING)
    run, block = cut._run, row['frag']
    ownership = cut.ownership(block).value
    require((ownership['holder_pid'], ownership['holder_inc'], ownership['term'], ownership['state']) ==
            (pid, inc, 1, 'ACTIVE'), D.REFUSED_TERM)
    head = cut.record('ownership', f'head/{block}', HEAD, partition=cut._home(block))
    if committed:
        from mesh.runtime.native_accepted_result import read
        from mesh.runtime.native_fold_observation_store import keys
        from mesh.runtime.fleet_native_owner_capture import checkpoint_owner
        current = read(cut, block=block, expected_head=ids.cid(head.raw))
        require(head.value['fold_seq'] == 2 and current['packet'] == packet, D.REFUSED_RECEIPT)
        child = head
        parent_key = keys(cut._head['run_object_cid'], block)[2]
        head = cut.record('ownership', parent_key, HEAD, partition=cut._home(block))
        require(child.value['previous_head_digest'] == ids.sha256(head.raw), D.REFUSED_PREDECESSOR)
        actual, *_ = checkpoint_owner(cut, block=block, sequence=row['sequence'])
        require(actual.state_digest == owner_digest, D.REFUSED_DIGEST)
    require(ids.cid(head.raw) == parent and (head.value['term'], head.value['fold_seq']) == (1, 1)
            and (row['base_version'], row['version']) == (0, 1), D.REFUSED_PREDECESSOR)
    evidence = accepted_optimizer_window(cut, row['sequence'])
    source, observed = evidence['source'], evidence['observed']
    expiry = evidence['assignment']['original_expiry_unix_ms']
    if not committed:
        require(time.time_ns()//1_000_000 < expiry, D.REFUSED_DEADLINE)
    require(observed['actual_tokens'] == row['actual_tokens'] ==
            observed['after']['productive_tokens'] - observed['before']['productive_tokens'], D.REFUSED_DIGEST)
    snap = AsyncSnapshot(binding_bytes=cbor.encode(cut.binding), packet_digest=ids.sha256(packet),
        head_cid=source['source_head_cid'], source_vector_cid=source['source_vector_cid'],
        dependency_vector_cid=source['dependencies'], policy_cid=ids.cid(cut.policy().raw),
        participant_pubkey=member['node_pubkey'], participant_id=pid, incarnation=inc, frag=block,
        version=row['version'], base_version=row['base_version'], base_digest=ids.sha256(head.raw), head_version=0,
        grant_id=row['grant_id'], actual_tokens=row['actual_tokens'], capacity_class=member['capacity_class'],
        capability_limits_cid=run['capability_limits'], deadline_unix_ms=expiry, state_digest=owner_digest,
        consumed_vector=cbor.encode(head.value['consumed_vector']), stream_id=pid)
    return productive_stamp(run, packet, row, snap, cut.blob), evidence['window']


@scoped
def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_fold_query import fetch
    if type(body) is dict and set(body) == {'v', 'sequence'}:
        return capture_source(fleet, body, ReadBudget(deadline, cancel))
    require(type(body) is dict and set(body) in ({'packet', 'parent', 'owner_digest'},
            {'v', 'packet', 'parent', 'owner_digest'}) and
            ('v' not in body or (type(body['v']) is int and body['v'] in (2, 3))) and
            type(body['packet']) is bytes and 0 < len(body['packet']) <= S.CONTROL_BYTES and
            ids.is_cid(body['parent']) and type(body['owner_digest']) is bytes and len(body['owner_digest']) == 32,
            D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline, cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    committed = False
    if body.get('v') == 3:
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        block = CONTRIBUTION.decode(envelope.open_envelope(body['packet'])['body'])['frag']
        committed = cut.record('ownership', f'head/{block}', HEAD, partition=cut._home(block)).value['fold_seq'] == 2
    local, window = _expected_window(cut, body['packet'], parent=body['parent'],
                                     owner_digest=body['owner_digest'], committed=committed)
    if committed:
        cut._participant_fences()
        cut._check_current()
        fleet.learner._check()
        budget.check()
        return dict(v=3, source_head_cid=cut.head_cid, stamp=local.stamp_bytes(), window=window)
    snap = local.stamp.snapshot
    query = dict(kind=KIND, block=snap.frag, packet=local.raw)
    expected_reply = dict(v=1, source_head_cid=cut.head_cid, stamp=local.stamp_bytes())
    if 'v' in body:
        query['v'] = 2
        expected_reply.update(v=2, window=window)
    def verify_response(response):
        require(cbor.encode(response) == cbor.encode(expected_reply), D.REFUSED_DIGEST)
        return expected_reply

    for relay in cut.relay_set()['entries']:
        budget.check()
        try:
            fetch(fleet.owner.transport, query, peer=relay['peer_id'], budget=budget, parse=verify_response)
        except DynError as exc:
            budget.check()
            if exc.status not in (D.RETRY_NOT_LEADER, D.RETRY_UNAVAILABLE):
                raise
        else:
            cut._participant_fences()
            cut._check_current()
            fleet.learner._check()
            require(time.time_ns()//1_000_000 < snap.deadline_unix_ms, D.REFUSED_DEADLINE)
            budget.check()
            return dict(expected_reply, v=body.get('v', 1))
    raise DynError(D.RETRY_UNAVAILABLE, 'no current publication source for this productive observation')


def capture_source(fleet, body, budget):
    """Locate the original receipted optimizer checkpoint before its owner signs a T5 packet."""
    from mesh.control.native_learner_roster import admit
    from mesh.runtime.native_accepted_result import owned_block, read
    from mesh.runtime.native_fold_packet import original
    require(type(body['v']) is int and body['v'] == 4 and type(body['sequence']) is int and
            0 < body['sequence'] <= fleet.learner.run_object['replay_window_keys'], D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    cut = read_grant_cut(fleet, budget, qualify=True)
    admit(cut._run, cut.participant_id, cut.incarnation)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    block = owned_block(cut)
    head = cut.head(block)
    accepted = read(cut, block=block, expected_head=ids.cid(head.raw))
    require(head.value['fold_seq'] == 1 and accepted['packet'] == b'', D.REFUSED_PREDECESSOR)
    evidence = accepted_optimizer_window(cut, body['sequence'])
    expiry = evidence['assignment']['original_expiry_unix_ms']
    cut._participant_fences()
    cut._check_current()
    fleet.learner._check()
    budget.check()
    require(time.time_ns()//1_000_000 < expiry, D.REFUSED_DEADLINE)
    return dict(block=block, sequence=body['sequence'], parent=head.raw,
                original=original(evidence['checkpoint']), expiry_unix_ms=expiry)


def check_resident_window(journal, last, after, window, budget):
    """Compare the confirmed G prefix to local readbacks under the journal lock."""
    from mesh.runtime.fleet_native_training_receipt import window_measurement

    require(type(window) is dict and set(window) == {'v', 'first', 'last', 'before', 'after',
            'measurements_cid', 'receipts_cid'} and type(window['v']) is int and window['v'] == 1
            and type(window['first']) is int and type(window['last']) is int
            and 0 < window['first'] <= last == window['last'] <= journal.inputs.limit
            and ids.is_cid(window['receipts_cid']), D.REFUSED_RECEIPT)
    first = window['first']
    db = journal.journal.db
    query = ("SELECT seq,original,result FROM native_numerical_observation "
             "WHERE seq BETWEEN ? AND ? AND phase='INPUT_VERIFIED' ORDER BY seq")
    rows = db.execute(query, (first, last)).fetchall()
    require(len(rows) == last - first + 1, D.REFUSED_RECEIPT, 'optimizer window is missing a local measurement')
    measurements = []
    productive = 0
    previous = None
    baseline = None
    for seq, raw, measured in rows:
        budget.check()
        original, result = cbor.decode(raw), cbor.decode(measured)
        before = original['before']
        if baseline is None:
            baseline = before['productive_tokens']
        require((before['microsteps'] == 0 if previous is None else before == previous)
                and (seq == last or not result['optimizer_committed']), D.REFUSED_PREDECESSOR)
        productive += int(result['actual_tokens'] > 0)
        if result['optimizer_committed']:
            require(productive == original['class_source']['accumulation'], D.REFUSED_PREDECESSOR)
        measurements.append(window_measurement(seq, before, result['after'], result['batch']['batch_digest'],
                                              result['actual_tokens'], result['optimizer_committed']))
        previous = result['after']
    require(previous == after, D.REFUSED_DIGEST)
    expected = dict(v=1, first=first, last=last, before=baseline,
                    after=previous['productive_tokens'], measurements_cid=ids.cid(cbor.encode(measurements)),
                    receipts_cid=window['receipts_cid'])
    require(cbor.encode(window) == cbor.encode(expected), D.REFUSED_DIGEST,
            'elected productive receipts differ from the local optimizer window')
    budget.check()


def observe(journal, checkpoint, *, packet, parent, owner_digest, deadline):
    """Match the original learner's durable microstep before and after reading E."""
    from mesh.runtime.fleet_native_checkpoint_source import RankCheckpointSource
    from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
    require(type(journal) is NativeNumericalJournal and type(checkpoint) is RankCheckpointSource and
            journal.client is checkpoint.client and journal.inputs.run == S.RUN_OBJECTS.encode(checkpoint.run),
            D.REFUSED_BINDING)
    budget = ReadBudget(deadline, journal.client.endpoint.cancel)
    query = 'SELECT original,phase,result FROM native_numerical_observation WHERE seq=?'
    def retained():
        with budget.locked(journal.journal.lock):
            journal._check()
            row = journal.journal.db.execute(query, (checkpoint.sequence,)).fetchone()
            require(row is not None and row[1] == 'INPUT_VERIFIED', D.REFUSED_RECEIPT)
            return row

    row = retained()
    original, measured = cbor.decode(row[0]), cbor.decode(row[2])
    journal._original(original, checkpoint.sequence)
    budget = ReadBudget(min(deadline, cbor.from_f64be(original['deadline'])), journal.client.endpoint.cancel)
    budget.check()
    journal._result(measured, original)
    observed = checkpoint.observed
    require(observed['before'] == original['before'] and observed['after'] == measured['after'] and
            observed['optimizer_committed'] is measured['optimizer_committed'] and
            observed['actual_tokens'] == measured['actual_tokens'] and
            observed['batch_digest'] == measured['batch']['batch_digest'], D.REFUSED_DIGEST)
    # E authenticates a packet against its own sequence. Bind that sequence
    # and its signed numerical state to the particular local microstep too.
    binding = original['class_source']['binding']
    contribution = CONTRIBUTION.decode(envelope.verify(
        'trunk-contribution', packet, binding['node_pubkey']).body_bytes)
    require(S.binding_of(contribution) == S.binding_of(checkpoint.run) and
            (contribution['participant_id'], contribution['incarnation'], contribution['sequence']) ==
            (binding['participant_id'], binding['incarnation'], checkpoint.sequence), D.REFUSED_BINDING)
    require(contribution['rng_context'] == measured['after']['digest'] and
            contribution['actual_tokens'] == measured['actual_tokens'], D.REFUSED_DIGEST)
    budget.check()
    reply = journal.client.request(OPERATION, dict(v=2, packet=packet, parent=parent, owner_digest=owner_digest),
                                   deadline=budget.deadline)
    require(type(reply) is dict and set(reply) == {'v', 'source_head_cid', 'stamp', 'window'} and
            type(reply['v']) is int and reply['v'] == 2 and type(reply['stamp']) is bytes and
            0 < len(reply['stamp']) <= S.CONTROL_BYTES, D.REFUSED_RECEIPT)
    require(reply['source_head_cid'] == checkpoint.original['source_head_cid'], D.HEAD_BELOW_FLOOR)
    stamp = cbor.decode(reply['stamp'])
    require(type(stamp) is dict and set(stamp) == {'snapshot', 'age', 'factor', 'cadence_tokens', 'cadence_seconds'}
            and type(stamp['snapshot']) is dict and set(stamp['snapshot']) == {f.name for f in fields(AsyncSnapshot)},
            D.REFUSED_RECEIPT)
    snapshot = stamp['snapshot']
    require(snapshot['actual_tokens'] == measured['actual_tokens'] and snapshot['state_digest'] == owner_digest
            and snapshot['packet_digest'] == ids.sha256(packet), D.REFUSED_DIGEST)
    require(snapshot['capacity_class'] == binding['capacity_class'] and
            snapshot['participant_pubkey'] == binding['node_pubkey'] and
            all(snapshot[k] == contribution[k] for k in ('participant_id', 'incarnation',
                'frag', 'version', 'base_version', 'grant_id')) and
            stamp['cadence_tokens'] == original['class_source']['accumulation'] *
                original['class_source']['microbatch_tokens'], D.REFUSED_BINDING)
    # Keep the exact authenticated packet and stamp alongside the numerical
    # journal. A repeated E observation must verify again at the live head.
    # The outer head can advance while the immutable T5 source stays put.
    with budget.locked(journal.journal.lock):
        require(retained() == row, D.PAYLOAD_FORK)
        window = reply['window']
        check_resident_window(journal, checkpoint.sequence, measured['after'], window, budget)
        db = journal.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS native_productive_stamp '
                   '(seq INTEGER PRIMARY KEY, checkpoint BLOB NOT NULL, parent BLOB NOT NULL, '
                   'packet BLOB NOT NULL, stamp BLOB NOT NULL)')
        record = (checkpoint.cid, parent, packet, reply['stamp'])
        budget.check()
        require(time.time_ns()//1_000_000 < snapshot['deadline_unix_ms'], D.REFUSED_DEADLINE)
        db.execute('INSERT OR IGNORE INTO native_productive_stamp '
                   'SELECT seq,?,?,?,? FROM native_numerical_observation '
                   'WHERE seq=? AND original=? AND phase=? AND result=?',
                   (*record, checkpoint.sequence, *row))
        saved = db.execute('SELECT checkpoint,parent,packet,stamp FROM native_productive_stamp '
                           'WHERE seq=?', (checkpoint.sequence,)).fetchone()
        require(saved == record, D.PAYLOAD_FORK, 'productive stamp changed for the original microstep')
        db.execute('CREATE TABLE IF NOT EXISTS native_productive_window '
                   '(seq INTEGER PRIMARY KEY, stamp_cid BLOB NOT NULL, evidence BLOB NOT NULL)')
        credit = (ids.cid(reply['stamp']), cbor.encode(window))
        db.execute('INSERT OR IGNORE INTO native_productive_window VALUES (?,?,?)', (checkpoint.sequence, *credit))
        require(db.execute('SELECT stamp_cid,evidence FROM native_productive_window WHERE seq=?',
                           (checkpoint.sequence,)).fetchone() == credit, D.PAYLOAD_FORK)
        require(retained() == row, D.PAYLOAD_FORK)
    budget.check()
    return reply
