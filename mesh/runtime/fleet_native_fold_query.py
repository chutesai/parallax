"""Read an elected native input header without a mutation journal reservation.

This Ack route is a pure input read. Original G/T58/T2/T5 and both
subjects' qualification still run on the elected source and installed host.
Neither a header nor a definite/unknown refusal is a publication effect.
Existing OwnerPrepare/Send/Retire and all pending mutation identities stay
unchanged; old ambiguous handles are never erased or converted here.
"""
from types import SimpleNamespace
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATION='NativeFoldSourceContext'


def header(value):
    from mesh.runtime.fleet_native_recompute_worker import MAX_OBJECT
    require(type(value) is dict and set(value)=={'v','root','size','source_head_cid'} and
        type(value['v']) is int and value['v']==1 and
        all(ids.is_cid(value[k]) for k in ('root','source_head_cid')) and
        type(value['size']) is int and 0<value['size']<=MAX_OBJECT,D.REFUSED_BINDING)
    return value


def received(fleet, query, budget):
    from mesh.runtime.fleet_native_job_transport import _received
    job, source, origin, remote, _ = _received(fleet, query['original'],
        deadline=budget.deadline, cancel=budget.cancel)
    require((query['v'] == 3) == ('native_fold_round' in origin._run), D.REFUSED_POLICY)
    if 'native_fold_replay' in origin._run:
        from mesh.control import members as M
        from mesh.control.native_fold_policy import recipient
        member = M.PARTICIPANT_RECORD.decode(source['worker_member'])
        recipient(origin._run, origin.blob, participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
            package_digest=member['package_digest'], capacity_class=member['capacity_class'])
    if query['v'] == 3 and origin._run.get('native_initialization', {}).get('v') == 3:
        from mesh.control.services.native_initial_ownership import NativeInitialization
        from mesh.control.services.native_initial_verifier import selection
        from mesh.control.services.native_trained_verifier import receipt
        from mesh.runtime.fleet_native_initial_publish import CutRecords
        block = query['block']
        initial = NativeInitialization.from_cut(fleet, origin)
        verifier, assignment, context = selection(initial, block, sequence=2)
        require((verifier['participant_id'], verifier['incarnation']) == (fleet.learner.pid, fleet.learner.inc),
                D.REFUSED_ROLE)
        receipt(CutRecords(origin, block), initial, block, origin.head(block).raw, assignment, context)
        origin._participant_fences()
        origin._check_current()
    budget.check()
    return job, origin, remote


@scoped
def request(fleet,body,*,deadline,cancel):
    from mesh.runtime.native_fold_source import validate
    require(type(body) is dict and set(body)=={'request','peer_id'} and
        type(body['peer_id']) is bytes,D.REFUSED_BINDING)
    query,peer=body['request'],body['peer_id']
    validate(query)
    budget=ReadBudget(deadline,cancel)
    job,origin,remote=received(fleet,query,budget)
    origin.current_relays([peer],exact=True)
    value=header(fetch(fleet.owner.transport,query,peer=peer,budget=budget))
    require(value['source_head_cid']==origin.head_cid==remote.head_cid,D.HEAD_BELOW_FLOOR)
    received(fleet,query,budget)
    for cut in (origin,remote):cut._participant_fences();cut._check_current()
    require(time.time_ns()//1_000_000<job['expiry_unix_ms'],D.REFUSED_DEADLINE)
    budget.check()
    return value


def fetch(transport,body,*,peer,budget,parse=header):
    """One original RpcAuth on the existing exact-peer pool and unary Ack."""
    import grpc
    from mesh.participant.rpc import reply_from_pb
    from mesh.runtime.backbone import dyn_pb2 as P,dyn_pb2_grpc as R
    budget.check()
    wire,signer=transport.wire,transport.signer
    raw=cbor.encode(body)
    signed=signer.sign('Ack',raw)
    sequence=envelope.open_envelope(signed)['_body']['sequence']
    frame=P.Rpc(signed_rpc_auth=signed,protocol_version=1,body=raw)
    def invoke(client,timeout,cancel):
        attempt=ReadBudget(min(budget.deadline,time.monotonic()+timeout),
            SimpleNamespace(is_set=lambda:bool(cancel and cancel.is_set()) or
                bool(budget.cancel and budget.cancel.is_set())))
        attempt.check()
        # RelayPool already owns this original client's channel, as in the
        # existing immutable blob reader. No new pool/channel/signer exists.
        future=R.DynPublicationStub(client._channel).Ack.future(frame,
            timeout=attempt.deadline-time.monotonic())
        try:
            while True:
                attempt.check()
                try:reply=reply_from_pb(future.result(timeout=min(.01,max(0,attempt.deadline-time.monotonic()))))
                except grpc.FutureTimeoutError:continue
                attempt.check()
                return reply
        except (grpc.RpcError,grpc.FutureCancelledError):
            raise DynError(D.RETRY_UNAVAILABLE,'native fold input header unavailable') from None
        finally:future.cancel()
    try:
        with wire.scope(deadline=budget.deadline,cancel=budget.cancel,peer_id=peer):
            _,reply=wire._dispatch(invoke,budget_s=max(0,budget.deadline-time.monotonic()),
                attempt_s=min(wire.timeout,max(0,budget.deadline-time.monotonic())),cancel=budget.cancel)
        require(reply.ok,reply.status,refusal_reason=getattr(reply,'refusal_reason',0))
        require(type(reply.body) is bytes and 0<len(reply.body)<=S.CONTROL_BYTES,D.REFUSED_LIMIT)
        value=parse(cbor.decode(reply.body))
        budget.check()
        return value
    finally:
        # A failed PURE read has no ambiguous E/G mutation to retain. This
        # releases only this newly created Ack signing slot, never an owner
        # journal, old pending frame, numerical observation or capability.
        signer.forget_reply('Ack',sequence)


def context(fleet,body,*,deadline,peer):
    from mesh.runtime.fleet_provider import RankFleetProvider
    from mesh.runtime.native_fold_source import validate
    require(type(fleet) is RankFleetProvider,D.REFUSED_BINDING)
    validate(body)
    budget=ReadBudget(deadline,fleet.client.endpoint.cancel)
    budget.check()
    value=header(fleet.client.request(OPERATION,dict(request=body,peer_id=peer),deadline=deadline))
    budget.check()
    return value


def elected_context(fleet, query, peers, budget):
    """Pin the first elected physical responder before accepting any header or pages."""
    require(type(peers) is tuple and peers and all(type(peer) is bytes for peer in peers)
            and len(set(peers)) == len(peers), D.REFUSED_BINDING)
    for peer in peers:
        budget.check()
        try:
            value = context(fleet, query, deadline=budget.deadline, peer=peer)
        except DynError as exc:
            if exc.status != D.RETRY_NOT_LEADER:
                raise
        else:
            budget.check()
            return peer, value
    raise DynError(D.RETRY_NOT_LEADER, 'no current relay serves the elected fold source')
