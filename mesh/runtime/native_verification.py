"""Original publication Ack dispatch to elected G's native WORK interfaces."""
from mesh.control import schema as S
from mesh.control.native_numerical_policy import validate
from mesh.data.native_verification import CONTEXT, NativeVerification, NativeVerificationWork, request_bytes
from mesh.data.service import DataService
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope
from mesh.wire.status import DynStatus as D


KINDS = frozenset(('native-verification-issue', 'native-verification-read', 'native-verification-complete'))


def ingress(ctx, body):
    from mesh.runtime.native_replay_jobs import _sources, _close
    require(type(body) is dict and body.get('kind') in KINDS and
        set(body) == {'kind', *CONTEXT} |
            ({'work', 'result'} if body['kind'] == 'native-verification-complete' else set()), D.REFUSED_BINDING)
    require(all(type(body[k]) is bytes and 0 < len(body[k]) <= S.CONTROL_BYTES for k in CONTEXT),
        D.REFUSED_BINDING)
    job = envelope.open_envelope(body['job'])['_body']
    _, runtime, budget, cuts, _, assessed = _sources(ctx, body, job)
    validate(runtime.ro)
    sender = body['kind'] == 'native-verification-issue'
    require((ctx.participant_id, ctx.incarnation) ==
        ((job['participant_id'], job['incarnation']) if sender else (job['worker_pid'], job['worker_inc'])),
        D.REFUSED_ROLE)
    service = getattr(getattr(runtime, 'composition', None), 'data_service', None)
    require(type(service) is DataService, D.RETRY_UNAVAILABLE,
        'native verification requires the original elected G service')
    request = request_bytes(runtime.ro, body)
    _close(budget, cuts, assessed)
    # The original service methods use an RLock. Bound the first acquisition
    # by THIS original RPC budget; their same-thread reentry cannot wait.
    with budget.locked(service._lock):
        require(service.authority is not None and not service._stop.is_set(), D.RETRY_NOT_LEADER)
        if sender:
            work = service.issue_verification(request, deadline=budget.deadline)
        elif body['kind'] == 'native-verification-read':
            work = NativeVerification(service.authority).lookup(request)
        else:
            work = NativeVerificationWork.decode(body['work'])
            require(work.request == request, D.REFUSED_BINDING)
            out = service.complete_verification(work, body['result'], deadline=budget.deadline)
            require(out.ok, out.status, out.detail)
            return cbor.encode(dict(v=1, receipt=out.receipt, revision=out.revision))
    require(type(work) is NativeVerificationWork and len(work.encode()) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    return cbor.encode(dict(v=1, work=work.encode()))
