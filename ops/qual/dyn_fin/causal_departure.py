"""Verify operator authorization for the committed CPU retirement."""
from mesh.control import controls, members as M, schema as S, txn as T
from mesh.data.grants import ABANDON_COMPLETE, COUNTERS, DataAuthority, INDEX, RANGE
from mesh.runtime import cpu_departure, cpu_drain_order
from mesh.runtime.committed_reads import require
from mesh.runtime.cpu_departure_evidence import FINAL, verify
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_receipt import committed_receipt_bytes, verify_receipt_effects


def verify_fence_history(pid, handoff_rows, departure_rows, denial_rows, *, progress_sequence):
    """T03 freezes the donor's last accepted heartbeat in one immutable fence."""
    key = ('members', '0', S.rest('fence', pid, 1))
    raw = departure_rows.get(key)
    require(isinstance(raw, bytes) and denial_rows.get(key) == raw
        and handoff_rows.get(key, raw) == raw, D.REFUSED_RECEIPT,
        'denial must retain the original retirement fence')
    fence = M.FENCE_RECORD.decode(raw)
    require((fence['participant_id'], fence['incarnation'], fence['reason']) == (pid, 1, 'retire'),
        D.REFUSED_BINDING)
    floor = progress_sequence
    session_raw = handoff_rows.get(('members', '0', S.rest('sess', pid)))
    if session_raw is not None:
        session = M.SESSION_RECORD.decode(session_raw)
        require((session['participant_id'], session['incarnation']) == (pid, 1)
            and key not in handoff_rows, D.REFUSED_BINDING)
        floor = max(floor, session['heartbeat_seq'])
    require(fence['final_heartbeat_seq'] >= floor, D.REFUSED_RECEIPT,
        'retirement fence precedes an acknowledged donor heartbeat')


def verify_operator_order(oracle, signed, order_raw, rows):
    """Match the operator's command to the retirement order and its T45 receipt."""
    intent = cpu_drain_order.verify(signed, run=oracle.run, run_env=oracle.run_env,
        root_pubkey=oracle.anchors.root_pubkey)
    fields = ('participant_id', 'incarnation', 'participant_term', 'action', 'reason',
        'expiry_unix_ms', 'order_seq', 'order_id')
    expected = {k: intent[k] for k in fields}
    order = controls.ORDER.encode(dict(v=2, **oracle.anchors.binding, **expected, term=intent['order_seq']))
    require(order == order_raw, D.REFUSED_BINDING, 'operator drain intent differs from the retirement order')
    q, digest = controls.order_ids(oracle.anchors.binding, **expected, effective_token=intent['effective_token'])
    _verify_receipt(rows, oracle.anchors.binding, 'services', q, digest,
        {S.rest('order', intent['participant_id'])}, 'T45')


def _verify_receipt(rows, binding, source_domain, q, digest, affected, transaction, *, revision=None):
    raw = committed_receipt_bytes(rows, source_domain, '0', q, transaction, revision=revision)
    return verify_receipt_effects(raw, binding, q, digest, affected, transaction)


def _completed_destinations(rows, proof, fence):
    pid, inc, rid = proof['participant_id'], proof['incarnation'], proof['revoke_id']
    destinations = ['grants/0', 'ownership/0', 'placement/0', 'services/0']
    terminal_raw = rows.get(('members', '0', S.rest('revoke', rid)))
    require(terminal_raw is not None, D.REFUSED_RECEIPT, 'retirement lacks committed T06')
    terminal = M.SUPERSESSION_RECORD.decode(terminal_raw)
    request_hash = M.digest(dict(participant_id=pid, incarnation=inc, signed_request=proof['request']))
    require((terminal['participant_id'], terminal['old_inc'], terminal['revoke_id'], terminal['stage']) ==
        (pid, inc, rid, 'COMPLETE') and terminal['request_hash'] == request_hash
        and terminal['ack_count'] == terminal['destination_count'] == fence['destination_count'] == len(destinations)
        and terminal['destination_set_cid'] == fence['destination_set_cid'] == ids.cid(cbor.encode(destinations))
        and terminal['ack_set_digest'] == M.digest(destinations), D.REFUSED_RECEIPT,
        'committed T06 differs from the signed retirement request or destination set')
    return destinations


def _released_capacity(binding, rows, ownership_revision, attempt, role, pid):
    """Follow the block's terminal slot through T58 into the members release."""
    reservation = role + '-' + attempt
    terminal_key = S.rest('terminal-slot', reservation)
    cursor_key = 'source/' + terminal_key
    reserve_key = S.rest('capacity-reservation', pid, reservation)
    counter_key = S.rest('capacity-counter', pid)

    def read(domain, key, schema):
        raw = rows.get((domain, '0', key))
        require(type(raw) is bytes, D.REFUSED_RECEIPT, 'missing capacity evidence at ' + key)
        return schema.decode(raw)

    terminal = read('ownership', terminal_key, M.TERMINAL_SLOT)
    raw = M.TERMINAL_SLOT.encode(terminal)
    require(rows.get(('members', '0', terminal_key)) == raw
        and (terminal['participant_id'], terminal['incarnation'], terminal['reservation_id'],
             terminal['workflow_id'], terminal['attempt_id'], terminal['state']) ==
            (pid, 1, reservation, attempt, attempt, 'RELEASED')
        and terminal['decision_digest'] == M.digest({k: v for k, v in terminal.items() if k != 'decision_digest'}),
        D.REFUSED_RECEIPT, 'capacity terminal slot differs from the original handoff')
    cursor = read('members', cursor_key, M.PROJECTION_CURSOR)
    require(cursor['source_partition'] == '0' and cursor['source_lineage'] == binding['lineage_id']
        and cursor['source_generation'] == cursor['floor_generation'] == 1
        and 0 < cursor['source_revision'] <= ownership_revision, D.REFUSED_RECEIPT,
        'capacity terminal slot import differs from the ownership source')
    source = dict(domain='ownership', partition='0', lineage_id=binding['lineage_id'], generation=1,
        revision=cursor['source_revision'], decision_digest=cursor['source_digest'], dependencies=cursor['dependencies'])
    digest = T.payload_hash(dict(key=terminal_key, value=raw, source=source, **binding))
    _verify_receipt(rows, binding, 'members', T.q_key('copy', digest.hex()), digest,
        {terminal_key, cursor_key, 'replay/index/source-copy'}, 'capacity terminal slot T58')

    original = read('ownership', S.rest('reservation-copy', reservation), M.CAPACITY_RESERVATION)
    require((original['participant_id'], original['incarnation'], original['block'], original['slot_kind'],
             original['reservation_id'], original['workflow_id'], original['destination_partition'],
             original['term'], original['state']) == (pid, 1, 0, role, reservation, attempt, 'ownership/0', 1, 'RESERVED')
        and 'terminal_ack_digest' not in original and original['capacity_proof'] == M.digest({k: original[k]
            for k in ('participant_id', 'incarnation', 'reservation_id', 'slot_kind', 'block')}),
        D.REFUSED_RECEIPT, 'original capacity reservation differs from the handoff')
    released = dict(original, state='RELEASED', term=original['term'] + 1, terminal_ack_digest=terminal['decision_digest'])
    require(read('members', reserve_key, M.CAPACITY_RESERVATION) == released,
        D.REFUSED_RECEIPT, 'capacity release differs from the original reservation and terminal decision')
    counter = read('members', counter_key, M.CAPACITY_COUNTER)
    require(counter['participant_id'] == pid and counter['active_' + role + '_count'] == 0,
        D.REFUSED_RECEIPT, 'handoff capacity is still charged')
    for action, value in (('reserve', original), ('release', released)):
        _verify_receipt(rows, binding, 'members', T.q_key('capacity', pid, reservation, action), M.digest(value),
            {reserve_key, counter_key, S.rest('replay', 'index', 'member.' + pid)}, 'capacity ' + action)


def _verify_terminal_visits(run, rows, cursor):
    """Reconcile both participants' completed grants with the one CPU corpus cursor."""
    steps = S.cpu_qualification_steps(run)
    captures = {(subject['participant_id'], step) for subject in run['cpu_execution']['subjects']
        for step in range(1, steps + 1)}
    require(cursor == len(captures), D.REFUSED_RECEIPT,
        'terminal corpus visits differ from the allocation cursor')
    remaining = set(range(cursor))
    for (domain, partition, key), raw in rows.items():
        if domain != 'grants' or not key.startswith('cpu-work/'):
            continue
        work = S.CPU_WORK_RESULT.decode(raw)
        grant = RANGE.decode(work['grant_bytes'])
        capture = (work['participant_id'], work['capture_seq'])
        interval = grant['visit_interval']
        start = interval.get('tile_start')
        require(partition == '0' and key == 'cpu-work/' + grant['range_id']
            and (grant['range_id'], grant['participant_id'], grant['incarnation']) ==
                (work['range_id'], work['participant_id'], work['incarnation'])
            and capture in captures and type(start) is int and start in remaining
            and type(interval.get('tile_end')) is int and interval == dict(tile_start=start, tile_end=start + 1)
            and grant['token_count'] == work['input_tokens'] == 8
            and grant['issued_clock'] == (start + 1) * grant['token_count'],
            D.REFUSED_RECEIPT, 'terminal corpus visits differ from the completed grants')
        captures.remove(capture)
        remaining.remove(start)
    require(not captures and not remaining, D.REFUSED_RECEIPT,
        'terminal corpus visits lack a completed grant')


def _verify_settled_ranges(run, rows, counters):
    """Reconcile the terminal counters with the committed range and index rows."""
    indexes = {}
    for (domain, partition, key), raw in rows.items():
        if (domain, partition) != ('grants', '0'):
            continue
        require(not key.startswith('range/'), D.REFUSED_RECEIPT,
            'grants settlement retains an outstanding range')
        if not key.startswith('grant-index/'):
            continue
        index = INDEX.decode(raw)
        pid, inc = index['participant_id'], index.get('incarnation')
        expected = S.rest('grant-index', pid) if inc is None else S.rest('grant-index', pid, inc)
        require(key == expected and (inc is None or inc > 0)
            and index['active_count'] == index['young_count'] == 0, D.REFUSED_RECEIPT,
            'grants settlement retains a charged or misassigned participant index')
        indexes[pid, inc or 0] = raw
    # G commits the aggregate participant row at incarnation zero in its index digest.
    require(all((subject['participant_id'], inc) in indexes
        for subject in run['cpu_execution']['subjects'] for inc in (0, 1))
        and DataAuthority._index_digest(indexes) == counters['index_cid'], D.REFUSED_RECEIPT,
        'grants settlement differs from the complete participant index')


def _verify_grants_settlement(run, rows, ack, pid, inc, rid):
    """Both finite grants budgets were spent before the donor retired."""
    done_key = S.rest('abandon-complete', rid)
    raw = rows.get(('grants', '0', done_key))
    require(raw is not None, D.REFUSED_RECEIPT, 'missing committed grants settlement')
    settlement = ABANDON_COMPLETE.decode(raw)
    require(ack.get('abandon_complete') is True and ack.get('outstanding') == 0
        and (settlement['participant_id'], settlement['incarnation'], settlement['revoke_id']) == (pid, inc, rid)
        and settlement['abandon_receipt_digest'] == ack.get('abandon_receipt_digest'),
        D.REFUSED_RECEIPT, 'grants settlement differs from the imported retirement acknowledgement')
    # Each participant completed every grant in the signed budget. T31's
    # first sweep must have found no ranges and charged no abandoned tokens.
    payload = dict(participant_id=pid, incarnation=inc, fence_id=rid, chunk=0)
    sweep = dict(payload, v=1, range_ids=[], tokens_settled=0, cursor=1, outstanding_after=0, term=1)
    require(settlement['cursor'] == settlement['term'] == 1
        and settlement['settled_ranges_cid'] == ids.cid(cbor.encode([]))
        and settlement['abandon_receipt_digest'] == T.payload_hash([sweep]),
        D.REFUSED_RECEIPT, 'grants settlement differs from the original empty terminal sweep')
    raw = rows.get(('grants', '0', 'counters'))
    require(raw is not None, D.REFUSED_RECEIPT, 'missing terminal grant counters')
    counters = COUNTERS.decode(raw)
    total = len(run['cpu_execution']['subjects']) * S.cpu_lifetime_tokens(run)
    require(counters['served'] == counters['completed'] == total and
        all(counters[key] == 0 for key in ('abandoned', 'outstanding', 'young_outstanding', 'active_range_counts')),
        D.REFUSED_RECEIPT, 'terminal grant counters differ from the completed CPU budgets')
    _verify_terminal_visits(run, rows, counters['allocation_cursor'])
    _verify_settled_ranges(run, rows, counters)
    effects = {done_key, S.rest('abandon', pid, inc), S.rest('abandon', pid, inc, rid, 0),
        'counters', S.rest('replay', 'index', DataAuthority.scope(pid, inc)),
        S.rest('grant-index', pid), S.rest('grant-index', pid, inc)}
    _verify_receipt(rows, S.binding_of(run), 'grants', T.q_key('abandon', pid, inc, rid, 0),
        T.payload_hash(payload), effects, 'T31')


def verify_retirement_projections(run, proof, rows, sources):
    """Join the original T08 decisions to the four imports consumed by T06."""
    binding = S.binding_of(run)
    pid, inc, rid = proof['participant_id'], proof['incarnation'], proof['revoke_id']
    fence_key = S.rest('fence', pid, inc)
    fence_raw = rows.get(('members', '0', fence_key))
    require(fence_raw is not None, D.REFUSED_RECEIPT, 'missing retirement fence')
    fence = M.FENCE_RECORD.decode(fence_raw)
    require((fence['participant_id'], fence['incarnation'], fence['revoke_id'], fence['reason']) ==
        (pid, inc, rid, 'retire'), D.REFUSED_AUTH, 'retirement fence differs from proof')
    request = cpu_departure.RETIRE.decode(envelope.open_envelope(proof['request'])['body'])
    ownership = [s for s in sources if (s['domain'], s['partition'], s['lineage_id']) ==
        ('ownership', '0', binding['lineage_id'])]
    require(len(ownership) == 1, D.REFUSED_RECEIPT, 'capacity release requires the original ownership cut')
    for role, holder in (('donor', pid), ('target', proof['observer_pid'])):
        _released_capacity(binding, rows, ownership[0]['revision'], request['attempt_id'], role, holder)
    local_key = S.rest('revoke-ack', rid)
    for destination in _completed_destinations(rows, proof, fence):
        domain, partition = destination.split('/')
        imported_key = S.rest('revoke-ack', rid, destination.replace('/', '_'))
        original = rows.get((domain, partition, local_key))
        imported = rows.get(('members', '0', imported_key))
        require(original is not None and imported is not None, D.REFUSED_RECEIPT,
            'missing retirement acknowledgement for ' + destination)
        ack = M.PROJECTION_ACK.decode(original)
        copy = M.PROJECTION_ACK.decode(imported)
        revisions = [src['revision'] for src in sources if (src['domain'], src['partition'], src['lineage_id']) ==
            (domain, partition, binding['lineage_id'])]
        require(len(revisions) == 1 and 0 < copy.get('destination_revision', 0) <= revisions[0]
            and 'destination_revision' not in ack, D.REFUSED_RECEIPT,
            'retirement acknowledgement destination revision is outside the committed cut')
        revision = copy.pop('destination_revision')
        if domain == 'grants':
            _verify_grants_settlement(run, rows, copy, pid, inc, rid)
            for field in ('abandon_complete', 'outstanding', 'abandon_receipt_digest'):
                if field not in ack:
                    del copy[field]
        require(copy == ack and S.binding_of(ack) == binding and (ack['revoke_id'], ack['destination']) ==
            (rid, destination) and ack['auth_deleted'] and ack['fence_digest'] == M.digest(fence_raw)
            and ack['floor_generation'] >= fence['source_generation'] and ack['source_revision'] >= fence['source_revision']
            and ack['decision_digest'] == T.payload_hash({k: ack[k] for k in
                ('revoke_id', 'affected_keys', 'fence_digest')}), D.REFUSED_RECEIPT,
            'retirement acknowledgement differs from the original destination decision')
        require(rows.get((domain, partition, fence_key)) == fence_raw
            and (domain, partition, S.rest('auth', pid, inc)) not in rows, D.REFUSED_AUTH,
            'retirement acknowledgement lacks the projected donor fence')
        term_raw = rows.get((domain, partition, S.rest('pterm', pid)))
        require(term_raw is not None, D.REFUSED_RECEIPT, 'missing projected donor term at ' + destination)
        term = M.PARTICIPANT_TERM.decode(term_raw)
        # T08 writes this destination's revoked term from the fenced member
        # source. T06 subsequently advances the members partition's own term.
        require((term['participant_id'], term['incarnation'], term['status'], term['participant_term']) ==
            (pid, inc, 'revoked', fence['participant_term'])
            and (term['source_generation'], term['source_revision'], term['source_digest']) ==
            (ack['floor_generation'], ack['source_revision'], ack['fence_digest']),
            D.REFUSED_RECEIPT, 'projected donor term differs from the T08 fence at ' + destination)
        # T08 records its writes in the ack, then writes that ack and charges
        # the participant's replay scope before committing its operation receipt.
        affected = {S.rest('auth', pid, inc), S.rest('pterm', pid), fence_key, local_key}
        revoke = _verify_receipt(rows, binding, domain, T.q_key('revoke', rid, domain),
            T.payload_hash(dict(fence=fence, destination=destination)), affected, 'T08', revision=revision)
        require(revoke['affected_keys'] == [*ack['affected_keys'], local_key, S.rest('replay', 'index', 'projection.'+pid)],
            D.REFUSED_RECEIPT, 'T08 receipt differs from the acknowledged destination writes')
        q = T.q_key('ack', rid, destination.replace('/', '_'))
        _verify_receipt(rows, binding, 'members', q, ids.sha256(imported),
            {imported_key, S.rest('revoke', rid)}, 'T05')
    _verify_receipt(rows, binding, 'members', T.q_key('finish', rid), T.payload_hash(dict(revoke_id=rid)),
        {S.rest('revoke', rid), S.rest('part', pid), S.rest('pterm', pid)}, 'T06')
    return fence
