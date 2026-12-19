"""Installed native replay composes the original signed G WORK classification.

All exchanges use the existing generation-MAC owner journal, authenticated
relay transport, original job identity and original monotonic deadline. No
new device worker is started to retry an unknown assignment or completion.
"""
from mesh.control import schema as S
from mesh.control.native_numerical_policy import validate
from mesh.data.native_verification import NativeVerificationWork, request_bytes
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def selected(fleet, original, *, deadline, peer, issuing):
    from mesh.runtime.fleet_native_job_transport import exchange
    validate(fleet.run)
    kind = 'native-verification-issue' if issuing else 'native-verification-read'
    answer = exchange(fleet, dict(original, kind=kind), deadline=deadline, peer=peer)
    require(type(answer) is dict and set(answer) == {'v', 'work'} and
        type(answer['v']) is int and answer['v'] == 1, D.REFUSED_BINDING)
    work = NativeVerificationWork.decode(answer['work'])
    require(work.request == request_bytes(fleet.run, original),
        D.REFUSED_BINDING)
    # The qualified relay/G source checks the numerical certification. Repeat
    # the public receipt's exact identity/effect in this installed consumer.
    from mesh.data.native_verification import receipt_body
    from mesh.control import txn as T
    from mesh.wire import envelope
    job = envelope.open_envelope(original['job'])['_body']
    q = T.q_key('native-verification-issue', job['participant_id'], job['incarnation'], job['sequence'])
    key = S.rest('native-verification-assignment', job['participant_id'], job['incarnation'], job['sequence'])
    issued = receipt_body(work.authorization, q, fleet.run, key)
    require(issued['payload_hash'] == T.payload_hash(dict(request=work.request)), D.REFUSED_RECEIPT)
    assignment = work.validate(fleet.run)
    require(assignment['job_cid'] == ids.cid(original['job']) and
        assignment['request_digest'] == ids.sha256(work.request), D.REFUSED_DIGEST)
    return work


def complete(fleet, original, work, result, *, deadline, peer):
    from mesh.runtime.fleet_native_job_transport import exchange
    require(type(work) is NativeVerificationWork, D.REFUSED_BINDING)
    answer = exchange(fleet, dict(original, kind='native-verification-complete',
        work=work.encode(), result=result), deadline=deadline, peer=peer)
    require(type(answer) is dict and set(answer) == {'v', 'receipt', 'revision'} and
        type(answer['v']) is int and answer['v'] == 1 and type(answer['revision']) is int and
        answer['revision'] > 0 and type(answer['receipt']) is dict, D.REFUSED_RECEIPT)
    from mesh.control import txn as T
    from mesh.data.native_verification import receipt_body
    from mesh.wire import envelope
    job = envelope.open_envelope(original['job'])['_body']
    q = T.q_key('native-verification-complete', job['participant_id'], job['incarnation'], job['sequence'])
    key = S.rest('native-verification-result', job['participant_id'], job['incarnation'], job['sequence'])
    stored = receipt_body(S.OPERATION_RECEIPT.encode(answer['receipt']), q, fleet.run, key)
    require(stored['payload_hash'] == T.payload_hash(dict(work=work.encode(), result=result)), D.REFUSED_RECEIPT)
    return answer
