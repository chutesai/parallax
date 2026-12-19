"""Signed v3 locator grammar for G's complete immutable numerical checkpoint.

This source is numerical evidence. It grants no next-WORK, productive credit,
E/F/FAA, probation, READY, owner transition or installation permission.
"""
from mesh.control import schema as S, txn as T
from mesh.control.native_checkpoint_policy import SOURCE_POLICY, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


PREFIX = 'native-canonical-checkpoint/'
PART_BYTES = 512 << 10
MAX_MANIFEST = 16 << 20


def enabled(run):
    return run.get('native_checkpoints') == SOURCE_POLICY


def locator(value):
    require(type(value) is dict and set(value) == {'v', 'cid', 'size', 'parts'} and
        type(value['v']) is int and value['v'] == 1 and ids.is_cid(value['cid']) and
        type(value['size']) is int and 0 < value['size'] <= MAX_MANIFEST and
        type(value['parts']) is list and len(value['parts']) ==
            (value['size']+PART_BYTES-1)//PART_BYTES and
        all(ids.is_cid(cid) for cid in value['parts']), D.REFUSED_BINDING)
    return value


def from_parts(cid, parts):
    require(type(parts) is list and 0 < len(parts) <= MAX_MANIFEST//PART_BYTES and
        all(type(row) is dict and set(row) == {'cid', 'size'} and ids.is_cid(row['cid']) and
            type(row['size']) is int and 0 < row['size'] <= PART_BYTES for row in parts) and
        all(row['size'] == PART_BYTES for row in parts[:-1]), D.REFUSED_BINDING)
    return locator(dict(v=1, cid=cid, size=sum(row['size'] for row in parts),
        parts=[row['cid'] for row in parts]))


def verify_manifest(value, raw):
    locator(value)
    require(type(raw) is bytes and len(raw) == value['size'] and ids.cid(raw) == value['cid'] and
        [ids.cid(raw[i:i+PART_BYTES]) for i in range(0, len(raw), PART_BYTES)] == value['parts'],
        D.REFUSED_DIGEST)
    return raw


def read_manifest(value, read, boundary):
    locator(value)
    pieces = []
    for i, cid in enumerate(value['parts']):
        boundary()
        raw = read(cid)
        require(type(raw) is bytes and len(raw) == min(PART_BYTES, value['size']-i*PART_BYTES) and
            ids.cid(raw) == cid, D.REFUSED_DIGEST)
        pieces.append(raw)
    boundary()
    return verify_manifest(value, b''.join(pieces))


def record(raw, run, *, participant_id, incarnation, sequence):
    """Closed typed row; accepted-source proof and receipt remain mandatory."""
    from mesh.data.native_verification import NativeVerificationWork
    from mesh.control import native_replay_job as J
    require(validate(run) == SOURCE_POLICY and type(raw) is bytes and len(raw) <= S.CONTROL_BYTES,
        D.REFUSED_POLICY)
    value = cbor.decode(raw)
    training = 'native_training' in run
    if training:
        from mesh.control.native_training_policy import validate as training_policy
        training_policy(run)
    require(type(value) is dict and set(value) == {'v', *S.binding_of(run), 'assignment',
        'authorization', 'observation', 'manifest_cid', 'checkpoint', 'request', 'manifest_locator'} |
            ({'completed_unix_ms'} if training else set()) and
        type(value['v']) is int and value['v'] == (3 if training else 2) and S.binding_of(value) == S.binding_of(run),
        D.REFUSED_BINDING)
    require(all(type(value[k]) is bytes and 0 < len(value[k]) <= S.CONTROL_BYTES
        for k in ('request', 'assignment', 'authorization', 'observation')), D.REFUSED_BINDING)
    work = NativeVerificationWork(value['request'], value['assignment'], value['authorization'])
    assignment = work.validate(run)
    require((assignment['participant_id'], assignment['incarnation'], assignment['sequence']) ==
        (participant_id, incarnation, sequence) and
        value['manifest_cid'] == locator(value['manifest_locator'])['cid'], D.REFUSED_BINDING)
    signed_job = cbor.decode(value['request'])['job']
    observed = J.observation(envelope.open_envelope(value['observation'])['_body'], signed_job)
    require(observed['before'] == assignment['before'] and
        observed['batch_digest'] == assignment['batch_digest'] and
        observed['actual_tokens'] == sum(assignment['mask']) and
        type(value['checkpoint']) is dict and set(value['checkpoint']) == {'v', 'format', 'root'} and
        type(value['checkpoint']['v']) is int and value['checkpoint']['v'] == 1 and
        value['checkpoint']['format'] == observed['after']['format'] and
        ids.is_cid(value['checkpoint']['root']), D.REFUSED_DIGEST)
    if training:
        require(type(value['completed_unix_ms']) is int and
            0 < value['completed_unix_ms'] < assignment['original_expiry_unix_ms'], D.REFUSED_DEADLINE)
    return value, work, observed


def source(rows, run, *, participant_id, incarnation, sequence):
    """Verify the exact G checkpoint AND all three original G receipts."""
    from mesh.data.native_checkpoint import identity
    from mesh.data.native_verification import receipt_body
    require(ids.is_hex64(participant_id) and type(incarnation) is int and incarnation > 0 and
        type(sequence) is int and 0 < sequence <= run['replay_window_keys'], D.REFUSED_BINDING)
    key = S.rest('native-canonical-checkpoint', participant_id, incarnation, sequence)
    require(key in rows, D.RETRY_UNAVAILABLE, 'G checkpoint absent from the accepted source')
    value, work, observed = record(rows[key], run, participant_id=participant_id,
        incarnation=incarnation, sequence=sequence)
    _, q, payload = identity(work, value['observation'], value['manifest_cid'], run,
        manifest_locator=value['manifest_locator'])
    issue = T.q_key('native-verification-issue', participant_id, incarnation, sequence)
    completed = T.q_key('native-verification-complete', participant_id, incarnation, sequence)
    assigned = S.rest('native-verification-assignment', participant_id, incarnation, sequence)
    result_key = S.rest('native-verification-result', participant_id, incarnation, sequence)
    for name, original, affected in ((issue, dict(request=work.request), assigned),
            (completed, dict(work=work.encode(), result=value['observation']), result_key),
            (q, payload, key)):
        require('op/'+name in rows, D.REFUSED_RECEIPT)
        receipt = receipt_body(rows['op/'+name], name, run, affected)
        require(receipt['payload_hash'] == T.payload_hash(original), D.REFUSED_RECEIPT)
    require(rows['op/'+issue] == work.authorization, D.REFUSED_RECEIPT)
    return value, observed
