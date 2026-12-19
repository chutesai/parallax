"""Authenticated forwarding of native Seal/Activate to the original I actor.

No planner, readiness or source decision is created by this forwarding path.
HandoffParticipant repeats the donor/target, term, attempt, qualified owner,
manifest, receipt, candidate-proof and original deadline checks in its CAS.
"""
import time

from mesh.control import schema as S, txn as T
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


class NativeHandoffParticipant(T.HandoffParticipant):
    """The original I CAS plus the native qualified-owner source conjunct."""
    def __init__(self, service, *, participant_pubkey, incarnation, clock, deadline, cancel=None):
        self.service = service
        self.budget = ReadBudget(deadline, cancel)
        self.budget.check()
        super().__init__(service.store, service.p, service.binding, service.ro,
            participant_pubkey=participant_pubkey, incarnation=incarnation,
            geometry=geometry(service.ro), read_blob=service._cpu_source_blob,
            clock=clock, owner_policy=service.owner_policy)

    def _additional_auth_keys(self):
        from mesh.runtime.native_ready_publication import keys
        return keys(self.pid)

    def _authorize(self, tx, reads, expected_term):
        from mesh.runtime.native_ready_publication import authorize
        super()._authorize(tx, reads, expected_term)
        member = authorize(self.service, reads, tx, self.pid, self.inc)
        require(member['node_pubkey'] == self.pubkey, D.REFUSED_SIGNATURE)
        self._before_handoff_commit(reads)

    def _before_handoff_commit(self, reads):
        self.budget.check()
        x = reads.decoded(f'xfer/{self._block}', S.ownership_schema('xfer', self.ro))
        require(x is not None and self.clock() < x['deadline_unix_ms'], D.REFUSED_DEADLINE)

    def _execute(self, block, *args, **kwargs):
        self.budget.check()
        self._block = block
        return super()._execute(block, *args, **kwargs)


def participant_effect(ctx, request):
    from mesh.runtime.backbone.dyn_handlers import publication as E
    service = E._service(ctx)
    geometry(service.ro)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None and service.owner_policy is not None, D.RETRY_UNAVAILABLE)
    require(type(request) is dict and request.get('kind') in ('seal', 'activate'), D.REFUSED_BINDING)
    S.handoff_preimage(request, method=request['kind'].capitalize(), binding=service.binding,
        participant_id=ctx.participant_id, incarnation=ctx.incarnation)
    S.handoff_transaction_identity(request)
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
    reads = service._read(service.p, ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation)])
    service.authorize(service._base(reads, service.p), reads, ctx.participant_id, ctx.incarnation)
    service._package(reads, ctx.package_digest)
    require(runtime.store is service.store, D.REFUSED_BINDING)
    actor = NativeHandoffParticipant(service, participant_pubkey=ctx.signer_key,
        incarnation=ctx.incarnation, clock=runtime.clock, deadline=ctx.deadline,
        cancel=getattr(ctx, 'cancel', None))
    p = request['payload']
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)
    return getattr(actor, request['kind'])(p['block'], request['attempt_id'], p['envelope'],
        receipt_set=p['receipt_set'], expected_own_term=request['expected_own_term'])
