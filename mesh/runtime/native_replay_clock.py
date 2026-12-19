"""Original publication RPC supplies a signed, relay-derived G clock sample.

This is a pure query. A sample cannot reserve work, renew an operation, credit
tokens, authorize a predecessor or open a mount. Root signing is not involved.
"""
from mesh.control import schema as S
from mesh.control import native_replay_clock as C
from mesh.control.native_replay_policy import validate as policy
from mesh.runtime.committed_reads import CommittedReads, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope
from mesh.wire.status import DynStatus as D


def sample(ctx, body):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.native_replay_jobs import _qualify
    from mesh.runtime.fleet_native_artifacts import accepted_source
    require(type(body) is dict and set(body) == {'kind', 'operation', 'sample',
        'lifetime_ms', 'join_certificate'} and body['kind'] == C.DOMAIN and
        type(body['sample']) is bytes and len(body['sample']) == 32 and
        type(body['operation']) is int and type(body['lifetime_ms']) is int and
        type(body['join_certificate']) is bytes and 0 < len(body['join_certificate']) <= S.CONTROL_BYTES,
        D.REFUSED_BINDING)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    reads = getattr(ctx.context, 'committed_reads', None)
    service = _service(ctx)
    require(runtime is not None and type(reads) is CommittedReads and
        runtime.store is service.store and service.owner_policy is not None and
        service.owner_policy.raw == S.RUN_OBJECTS.encode(runtime.ro) and
        policy(runtime.ro)['v'] == 2, D.REFUSED_POLICY)
    from mesh.control.services.native_execution import for_runtime
    reads = for_runtime(runtime, service.owner_policy).reads
    budget = ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None))
    budget.check()
    cut = reads._cut(binding=S.binding_of(runtime.ro), participant_id=ctx.participant_id,
        incarnation=ctx.incarnation, deadline=budget.deadline, cancel=budget.cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(runtime.ro) and
        cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    member, _, qualification = _qualify(cut, body['join_certificate'])
    require((member['incarnation'], member['node_pubkey'], member['package_digest'], member['status']) ==
        (ctx.incarnation, ctx.signer_key, ctx.package_digest, 'live'), D.REFUSED_AUTH)
    # Derive this subject's exact accepted initializer, including membership in
    # the signed dependency inventory. No source/clock value is caller supplied.
    source, _, _ = accepted_source(cut, run_object=runtime.ro,
        participant_id=ctx.participant_id, incarnation=ctx.incarnation)
    now = runtime.clock()
    require(0 < body['lifetime_ms'] <= runtime.ro['limits']['active_workflow_budget_ms'],
        D.REFUSED_DEADLINE)
    expiry = now + body['lifetime_ms']
    value = C.validate(dict(v=1, **S.binding_of(runtime.ro), run_object_cid=cut._head['run_object_cid'],
        participant_id=ctx.participant_id, incarnation=ctx.incarnation, source=source,
        source_head_cid=cut.head_cid, operation=body['operation'], sample=body['sample'],
        clock=cut.clock_source(), issued_unix_ms=now, expiry_unix_ms=expiry), runtime.ro)
    seed = getattr(runtime, 'control_seed', None)
    require(type(seed) is bytes and len(seed) == 32, D.RETRY_UNAVAILABLE)
    raw = envelope.sign(C.DOMAIN, value, seed)
    # Verify the configured online signer against the original trust chain.
    # A local seed or a root key cannot substitute for the control-service key.
    require(envelope.verify(C.DOMAIN, raw, lambda kid:
        cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid)).body == value,
        D.REFUSED_SIGNATURE)
    require(qualification.data_throughput(ctx.participant_id, ctx.incarnation) > 0, D.REFUSED_CAPACITY)
    cut._participant_fences(); cut._check_current(); budget.check()
    require(runtime.clock() < expiry, D.REFUSED_DEADLINE)
    return cbor.encode(dict(certificate=raw))


def query(fleet, body, *, budget):
    """Pure signed Ack query: no durable mutation or unknown effect to erase."""
    transport = fleet.owner.transport
    raw = cbor.encode(body)
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    signed = transport.signer.sign('Ack', raw)
    seq = envelope.open_envelope(signed)['_body']['sequence']
    try:
        with transport.wire.scope(deadline=budget.deadline, cancel=budget.cancel):
            reply = transport.wire.call('DynPublication', 'Ack', signed, raw)
        require(reply.ok, reply.status)
        budget.check()
        value = cbor.decode(reply.body)
        require(type(value) is dict and set(value) == {'certificate'} and
            type(value['certificate']) is bytes and 0 < len(value['certificate']) <= 4096, D.REFUSED_BINDING)
        return value['certificate']
    finally:
        transport.signer.forget_reply('Ack', seq)
