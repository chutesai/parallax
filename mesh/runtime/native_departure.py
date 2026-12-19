"""Native self-retirement inputs and independent departure verification.

The original full 128-row I reader, twelve-component manifest, both r=2
receipt sets and all-domain T03/T06 authorization-loss checks remain active.
These functions do not issue retirement, release capacity or reap a process.
"""
import time

from mesh.control import controls, members as M, schema as S, txn as T
from mesh.control.native_departure_policy import validate
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.runtime.fleet_drain import DrainObservation, verify_departure, verify_handoff_completion
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


REQUEST = 'native-retirement-request'
CERTIFICATE = 'native-departure-proof'
RETIRE = S.Schema(REQUEST, (
    S.F('v', S.UINT), *S.context_fields(), S.F('participant_id', S.HEX64), S.POS_UINT('incarnation'),
    S.F('order', S.BSTR, max_len=S.CONTROL_BYTES), S.F('block', S.UINT),
    S.F('attempt_id', S.HEX32), S.F('state_digest', S.DIGEST),
    S.F('observer_pid', S.HEX64), S.POS_UINT('observer_inc'), S.F('source_head_cid', S.CID),
    S.F('original_deadline_unix_ms', S.UNIX_MS)), version=1)
PROOF = S.Schema(CERTIFICATE, (
    S.F('v', S.UINT), *S.context_fields(), S.F('participant_id', S.HEX64), S.POS_UINT('incarnation'),
    S.F('observer_pid', S.HEX64), S.POS_UINT('observer_inc'),
    S.F('request', S.BSTR, max_len=S.CONTROL_BYTES), S.F('revoke_id', S.HEX32),
    S.F('source_head_cid', S.CID), S.F('observed_unix_ms', S.UNIX_MS),
    S.F('original_deadline_unix_ms', S.UNIX_MS)), version=1)


def request_key(request):
    return S.rest('native-retire-request', request['participant_id'], request['incarnation'],
        controls.ORDER.decode(request['order'])['order_id'])


def proof_key(request):
    return request_key(request).replace('native-retire-request/', 'native-departure-proof/', 1)


def _member(cut, pid, inc, *, live):
    member = cut.current_participant(pid).value
    require(member['participant_id'] == pid and member['incarnation'] == inc and
        ids.participant_id(member['node_pubkey']) == pid and
        (not live or member['status'] == 'live'), D.REFUSED_AUTH)
    if live:
        session = cut.record('members', S.rest('sess', pid), M.SESSION_RECORD).value
        term = cut.record('members', S.rest('pterm', pid), M.PARTICIPANT_TERM).value
        require((session['participant_id'],session['incarnation']) == (pid,inc) and
            session['lease_id'].isdecimal() and int(session['lease_id']) > 0 and
            session['fresh_until'] > time.time_ns()//1_000_000 and
            (term['participant_id'],term['incarnation'],term['status'],term['participant_term']) ==
            (pid,inc,'live',member['term']), D.REFUSED_AUTH)
    return member


def verify_request(signed, cut):
    validate(cut._run)
    body = RETIRE.decode(envelope.open_envelope(signed)['body'])
    require(S.binding_of(body) == cut.binding and type(body['block']) is int and
        body['block'] in geometry(cut._run).blocks and
        (body['participant_id'], body['incarnation']) != (body['observer_pid'], body['observer_inc']),
        D.REFUSED_BINDING)
    member = _member(cut, body['participant_id'], body['incarnation'], live=False)
    RETIRE.decode(envelope.verify(REQUEST, signed, member['node_pubkey']).body_bytes)
    order = controls.ORDER.decode(body['order'])
    require((order['participant_id'], order['incarnation'], order['action']) ==
        (body['participant_id'], body['incarnation'], 'drain') and
        # V1 orders have no run context: their exact bytes must instead be in
        # this accepted policy. V2 retains its own original context check too.
        (order['v'] == 1 or S.binding_of(order) == cut.binding) and
        body['original_deadline_unix_ms'] <= order['expiry_unix_ms'], D.REFUSED_AUTH)
    orders = cbor.decode(cut.blob(cut.policy().value['orders_cid']))
    require([controls.ORDER.encode(o) for o in orders if o['participant_id'] == body['participant_id']]
        == [body['order']], D.PAYLOAD_FORK)
    cut._check_current()
    return body


def completion(cut, raw):
    """Independent observer repeats EVERY owner row, including unheld blocks.

    A first-run real machine must transfer its one R-OWNERSIM share. An empty
    roster or a second formerly held block cannot be described as that share.
    This does not infer the donor's historical inventory from local counters.
    """
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    validate(cut._run)
    g = geometry(cut._run)
    order = controls.ORDER.decode(raw)
    pid, inc = order['participant_id'], order['incarnation']
    require(order['action'] == 'drain' and ids.is_hex64(pid) and
        (order['v'] == 1 or S.binding_of(order) == cut.binding), D.REFUSED_BINDING)
    orders = cbor.decode(cut.blob(cut.policy().value['orders_cid']))
    require([controls.ORDER.encode(o) for o in orders if o['participant_id'] == pid] == [raw], D.PAYLOAD_FORK)
    require(time.time_ns() // 1_000_000 < order['expiry_unix_ms'], D.REFUSED_DEADLINE)
    completed = []
    for block in g.blocks:
        cut.budget.check()
        own = cut.ownership(block).value
        require((own['holder_pid'], own['holder_inc']) != (pid, inc), D.RETRY_UNAVAILABLE,
            'native donor still holds an original owner block')
        home = cut._home(block)
        xraw = cut._rows.get(('ownership', home, S.rest('xfer', block)))
        if xraw is None:
            continue
        x = S.ownership_schema('xfer', cut._run).decode(xraw)
        if (x['from_pid'], x['from_inc'], x['source_term']) != (pid, inc, order['participant_term']):
            continue
        require(x['kind'] == 'handoff' and x['status'] == 'DONE' and not x['attempt_active'] and
            own['state'] == 'ACTIVE' and (own['holder_pid'], own['holder_inc'], own['term']) ==
            (x['to_pid'], x['to_inc'], x['expected_own_term'] + 1), D.REFUSED_ATTEMPT)
        verify_handoff_completion(cut, block, x, home, participant_id=pid,
            binding=cut.binding, geometry=g, run=cut._run)
        completed.append((block, own['term'], x))
    require(len(completed) == 1, D.RETRY_UNAVAILABLE,
        'native departure needs the original completed one-of-128 owner transfer')
    block, term, x = completed[0]
    require(time.time_ns() // 1_000_000 < order['expiry_unix_ms'], D.REFUSED_DEADLINE)
    cut._participant_fences(); cut._check_current(); cut.budget.check()
    return DrainObservation(S.LINEAGE_BINDING.encode(dict(v=1, **cut.binding)), pid, inc,
        raw, cut.head_cid, (), ((block, 'DONE', term, x['attempt_id']),), (block,)), x


def settled(cut, pid, inc):
    """Original grant indexes and actual ranges; never a rank's pending count."""
    from mesh.data.grants import INDEX, RANGE
    cut._source('grants','0'); cut._source('services','0')
    for key in (S.rest('grant-index', pid), S.rest('grant-index', pid, inc)):
        index = cut.record('grants', key, INDEX).value
        require(index['active_count'] == index['young_count'] == 0, D.RETRY_UNAVAILABLE)
    for (domain, _, key), raw in cut._rows.items():
        cut.budget.check()
        if domain == 'grants' and key.startswith('range/'):
            grant = RANGE.decode(raw)
            require((grant['participant_id'], grant['incarnation']) != (pid, inc), D.RETRY_UNAVAILABLE,
                'native G Complete/Abandon is still pending')
        if domain == 'grants' and key.startswith('native-verification-slot/'):
            require(key != S.rest('native-verification-slot', pid, inc), D.RETRY_UNAVAILABLE,
                'native independent verification work is still assigned')
        if domain == 'grants' and key.startswith(S.rest('native-verification-assignment', pid, inc) + '/'):
            sequence = key.rsplit('/', 1)[1]
            require(sequence.isdecimal(), D.REFUSED_BINDING)
            from mesh.control.native_checkpoint_source import source
            # All original issue/result/checkpoint receipts, not just a
            # result-looking row, close the learner's numerical obligation.
            rows = {k:v for (d,p,k),v in cut._rows.items() if (d,p) == ('grants','0')}
            source(rows, cut._run, participant_id=pid, incarnation=inc, sequence=int(sequence))
        if domain == 'services' and key == S.rest('native-replay-slot',pid,inc):
            require(False, D.RETRY_UNAVAILABLE, 'native replay worker still owns an original recipient slot')
        if domain == 'services' and key.startswith('native-replay-job/'):
            from mesh.control import native_replay_job as J
            from mesh.data.native_verification import receipt_body
            context = cbor.decode(raw)
            require(type(context) is dict and set(context) ==
                {'job','join_certificate','worker_join_certificate'}, D.REFUSED_BINDING)
            job = J.job(envelope.open_envelope(context['job'])['_body'],cut._run)
            if (pid,inc) not in ((job['participant_id'],job['incarnation']), (job['worker_pid'],job['worker_inc'])):
                continue
            require(key == S.rest('native-replay-job',job['participant_id'],job['incarnation'],job['sequence']),
                D.REFUSED_BINDING)
            sender = _member(cut,job['participant_id'],job['incarnation'],live=False)
            worker = _member(cut,job['worker_pid'],job['worker_inc'],live=False)
            envelope.verify(J.JOB,context['job'],sender['node_pubkey'])
            result_key = S.rest('native-replay-observation',job['participant_id'],job['incarnation'],job['sequence'])
            result = cut._rows.get(('services','0',result_key))
            require(result is not None, D.RETRY_UNAVAILABLE, 'native original replay result is still pending')
            J.observation(envelope.verify(J.OBSERVATION,result,worker['node_pubkey']).body,context['job'])
            for kind, affected, payload in (('native-replay-submit',key,dict(kind='native-replay-submit',**context)),
                    ('native-replay-result',result_key,dict(kind='native-replay-result',observation=result,**context))):
                q = T.q_key(kind,job['participant_id'],job['incarnation'],job['sequence'])
                receipt_raw = cut._rows.get(('services','0','op/'+q))
                require(receipt_raw is not None, D.REFUSED_RECEIPT)
                receipt = receipt_body(receipt_raw,q,cut._run,affected)
                require(receipt['payload_hash'] == T.payload_hash(payload), D.REFUSED_RECEIPT)
    cut._check_current(); cut.budget.check()


def verify_proof(signed, cut):
    """The independent live target, never the retired donor, owns this cut."""
    validate(cut._run)
    body = PROOF.decode(envelope.open_envelope(signed)['body'])
    require(S.binding_of(body) == cut.binding and (body['observer_pid'], body['observer_inc']) ==
        (cut.participant_id, cut.incarnation), D.REFUSED_AUTH)
    member = _member(cut, body['observer_pid'], body['observer_inc'], live=True)
    PROOF.decode(envelope.verify(CERTIFICATE, signed, member['node_pubkey']).body_bytes)
    request = verify_request(body['request'], cut)
    require(all(body[k] == request[k] for k in ('participant_id', 'incarnation', 'observer_pid',
        'observer_inc', 'original_deadline_unix_ms')) and
        body['observed_unix_ms'] < body['original_deadline_unix_ms'] and
        time.time_ns() // 1_000_000 < body['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
    observation, x = completion(cut, request['order'])
    require((x['block'], x['attempt_id'], x['state_digest'], x['to_pid'], x['to_inc']) ==
        (request['block'], request['attempt_id'], request['state_digest'], body['observer_pid'], body['observer_inc']),
        D.REFUSED_ATTEMPT)
    require(verify_departure(cut, observation) == body['revoke_id'], D.REFUSED_AUTH)
    payload = dict(participant_id=request['participant_id'], incarnation=request['incarnation'],
        signed_request=body['request'])
    revoke = cut.record('members', S.rest('revoke', body['revoke_id']), M.SUPERSESSION_RECORD).value
    receipt = cut.record('members', 'op/' + T.q_key('fence', body['revoke_id']), S.OPERATION_RECEIPT).value
    require(revoke['request_hash'] == M.digest(payload) and
        receipt['q'] == T.q_key('fence', body['revoke_id']) and
        receipt['payload_hash'] == M.digest(payload) and receipt['result'] == 'OK' and
        S.binding_of(receipt) == cut.binding and request_key(request) in receipt['affected_keys'] and
        receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
            ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
    require(cut.record('members', request_key(request), _SignedRequest(cut)).raw == body['request'],
        D.PAYLOAD_FORK)
    settled(cut, request['participant_id'], request['incarnation'])
    cut._participant_fences(); cut._check_current(); cut.budget.check()
    return body


class _SignedRequest:
    def __init__(self, cut):
        self.cut = cut

    def decode(self, raw):
        return verify_request(raw, self.cut)


class PROOF_ENVELOPE:
    @staticmethod
    def decode(raw):
        # Structural extraction only. verify_proof authenticates this same
        # original envelope before any caller uses the returned observation.
        return PROOF.decode(envelope.open_envelope(raw)['body'])


def validate_source(element, run, rows):
    """Owning-schema binding for retained signed members effect rows.

    This is a pure historical decoder. Current qualification, expiry and full
    I/T03/T06 checks remain the effect and independent observer's work.
    """
    validate(run)
    require(type(rows) is list, D.REFUSED_RECEIPT)
    def signed(raw, record, schema, pid):
        matches = [M.PARTICIPANT_RECORD.decode(e['row']) for e in rows
            if (e['domain'],e['partition'],e['k']) == ('members','0',S.rest('part',pid))]
        require(len(matches) == 1 and matches[0]['participant_id'] ==
            ids.participant_id(matches[0]['node_pubkey']) == pid, D.REFUSED_SIGNATURE)
        value = schema.decode(envelope.verify(record, raw, matches[0]['node_pubkey']).body_bytes)
        require(S.binding_of(value) == S.binding_of(run), D.WRONG_RUN)
        return value
    raw, key = element['row'], element['k']
    if key.startswith('native-retire-request/'):
        value = RETIRE.decode(envelope.open_envelope(raw)['body'])
        request = signed(raw, REQUEST, RETIRE, value['participant_id'])
        require(key == request_key(request) and request['block'] in geometry(run).blocks and
            (request['participant_id'],request['incarnation']) != (request['observer_pid'],request['observer_inc']),
            D.REFUSED_BINDING)
        order = controls.ORDER.decode(request['order'])
        require((order['participant_id'],order['incarnation'],order['action']) ==
            (request['participant_id'],request['incarnation'],'drain') and
            (order['v'] == 1 or S.binding_of(order) == S.binding_of(run)) and
            request['original_deadline_unix_ms'] <= order['expiry_unix_ms'], D.REFUSED_AUTH)
        rid = M.digest(dict(pid=request['participant_id'], reason='retire',
            seq=order['order_seq'], incarnation=request['incarnation']))[:16].hex()
        q = T.q_key('fence',rid)
        semantic = dict(participant_id=request['participant_id'],incarnation=request['incarnation'],signed_request=raw)
    else:
        value = PROOF.decode(envelope.open_envelope(raw)['body'])
        value = signed(raw, CERTIFICATE, PROOF, value['observer_pid'])
        request = RETIRE.decode(envelope.open_envelope(value['request'])['body'])
        request = signed(value['request'], REQUEST, RETIRE, request['participant_id'])
        require(key == proof_key(request) and all(value[k] == request[k] for k in
            ('participant_id','incarnation','observer_pid','observer_inc','original_deadline_unix_ms')) and
            (value['observer_pid'],value['observer_inc']) != (value['participant_id'],value['incarnation']) and
            value['observed_unix_ms'] < value['original_deadline_unix_ms'], D.REFUSED_BINDING)
        originals = [e['row'] for e in rows if (e['domain'],e['partition'],e['k']) ==
            ('members','0',request_key(request))]
        require(originals == [value['request']], D.REFUSED_RECEIPT)
        q = T.q_key('native-departure-proof',request['participant_id'],request['incarnation'],
            controls.ORDER.decode(request['order'])['order_id'])
        semantic = dict(signed=raw)
    receipts = [e['row'] for e in rows if (e['domain'],e['partition'],e['k']) == ('members','0','op/'+q)]
    require(len(receipts) == 1, D.REFUSED_RECEIPT, 'native departure needs the original members receipt')
    receipt = S.OPERATION_RECEIPT.decode(receipts[0])
    require(S.binding_of(receipt) == S.binding_of(run) and receipt['q'] == q and receipt['result'] == 'OK' and
        key in receipt['affected_keys'] and receipt['payload_hash'] == T.payload_hash(semantic) and
        receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
            ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
