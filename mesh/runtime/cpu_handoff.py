"""Authenticated CPU safe points for the original I handoff protocol.

The descriptor carries the complete existing block bytes through the sealed
page grammar. It does not change the twelve-component manifest or grant an
ownership transition. Every receiver repeats the exact committed E comparison.
"""
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

from mesh.control import schema as S
from mesh.participant.backends.cpu_owner import CpuOwnerState
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState, HEAD_RECORD, _fetch_exact, verify_committed_frames
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='CPU handoff safe point differs'):
    if not ok:
        raise DynError(status, detail)


def subject(run, pid):
    found = [s for s in run['cpu_execution']['subjects'] if s['participant_id'] == pid]
    require(len(found) == 1, D.REFUSED_AUTH)
    return found[0]


def state_from_head(run, head_raw, fetch):
    """Original E signatures, frame chain, pages and complete lineage pin."""
    from mesh.runtime.backbone.dyn_handlers import publication as E
    head = HEAD_RECORD.decode(head_raw)
    first_cid = head['frame_cids'][0]
    frame = _fetch_exact(fetch, first_cid)
    require(type(frame) is bytes and len(frame) > 4, D.REFUSED_DIGEST)
    size = struct.unpack('>I', frame[:4])[0]
    require(0 < size <= len(frame)-4, D.REFUSED_DIGEST)
    kid = envelope.open_envelope(frame[4:4+size])['signer_key_id']
    keys = [s['node_pubkey'] for s in run['cpu_execution']['subjects'] if envelope.kid(s['node_pubkey']) == kid]
    require(len(keys) == 1, D.REFUSED_SIGNATURE)
    # The header and payload must belong to the same physical response.
    def frame_bytes(cid):
        return frame if cid == first_cid else fetch(cid)

    payloads = verify_committed_frames(head_raw, binding=S.binding_of(run), pubkey=keys[0],
        block=0, fetch_blob=frame_bytes)
    require(len(payloads) == 1)
    raw = E._payload(payloads[0])['model']
    descriptor = P.describe(raw, run_object=run, block=0, term=head['term'], fold_seq=head['fold_seq'])
    if descriptor is not None:
        raw, _ = P.read(descriptor, fetch, run_object=run, collect=True, retain_pages=False)
        expected_digest = descriptor['state_digest']
    else:
        expected_digest = ids.sha256(raw)
    state = load_block(raw, geometry=C.geometry(run), block=0,
        expected_digest=expected_digest, state_type=BlockInstallState)
    C.validate(state, run)
    return CpuOwnerState._pin(state, run, head_raw)


def require_recipe_boundary(run, steps):
    require(steps in (0, S.cpu_qualification_steps(run)), D.REFUSED_POLICY,
        'donor optimizer boundary differs from the signed CPU recipe')


def verify_donor_ownership(point, own):
    """The same donor retains the point across reservation and seal."""
    require((own['block'], own['holder_pid']) == (0, point['participant_id'])
        and own['holder_inc'] == point['incarnation'] == 1
        and own['state'] in ('ACTIVE', 'HANDOFF', 'SEALED')
        and own['term'] == point['own_term']+{'ACTIVE':0, 'HANDOFF':1, 'SEALED':2}[own['state']], D.REFUSED_TERM)


@contextmanager
def _predecessor_reader(run, head_raw, fetch, *, parallel):
    if not parallel:
        yield lambda: state_from_head(run, head_raw, fetch)
        return
    stopped = Event()

    def read(cid):
        require(not stopped.is_set(), D.RETRY_UNAVAILABLE)
        return fetch(cid)

    def predecessor():
        with cbor.decoding_scope(), ids.component_digest_scope():
            return state_from_head(run, head_raw, read)

    with ThreadPoolExecutor(1, thread_name_prefix='handoff-predecessor') as worker:
        pending = worker.submit(predecessor)
        try:
            yield pending.result
        finally:
            stopped.set()


def verify(signed, *, run, own, head_raw, fetch, now_ms=None, bound_page_reads=None, retain_pages=True,
           parallel_predecessor=False):
    """Verify all donor pages and the predecessor. Physical copy callers also retain the page envelopes."""
    C.seal(run)
    opened = envelope.open_envelope(signed)
    body = S.CPU_HANDOFF_SAFE_POINT.decode(opened['body'])
    donor = subject(run, body['participant_id'])
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point', signed,
        donor['node_pubkey']).body_bytes)
    require(S.binding_of(point) == S.binding_of(run), D.WRONG_RUN)
    require_recipe_boundary(run, point['optimizer_steps'])
    require(point['participant_id'] != point['target_pid'] and point['incarnation'] == point['target_inc'] == 1,
        D.REFUSED_AUTH)
    subject(run, point['target_pid'])
    verify_donor_ownership(point, own)
    require(0 < point['original_deadline_unix_ms']-point['captured_unix_ms'] <=
        run['limits']['active_workflow_budget_ms'], D.REFUSED_DEADLINE)
    require(point['head_digest'] == ids.sha256(head_raw), D.REFUSED_PREDECESSOR)
    head = HEAD_RECORD.decode(head_raw)
    descriptor = P.describe(point['model'], run_object=run, block=0, term=head['term'], fold_seq=head['fold_seq'])
    require(descriptor is not None and descriptor['state_cid'] == point['state_cid']
        and descriptor['state_digest'] == point['state_digest'], D.REFUSED_DIGEST)
    if bound_page_reads is not None:
        bound_page_reads(point['original_deadline_unix_ms'])
    # The replica can read the signed E predecessor while it reconstructs the
    # donor's independent physical model. Each path fetches every original
    # byte with the caller's bound budget, including overlapping page CIDs.
    with ids.component_digest_scope(), _predecessor_reader(
            run, head_raw, fetch, parallel=parallel_predecessor) as predecessor:
        raw, pages = P.read(descriptor, fetch, run_object=run, collect=True, retain_pages=retain_pages)
        state = load_block(raw, geometry=C.geometry(run), block=0,
            expected_digest=point['state_digest'], state_type=BlockInstallState)
        steps_match = all(slot['optimizer_steps']['steps'] == point['optimizer_steps']
                          for slot in C.validate(state, run)[0].values())
        require(state == predecessor() and len(raw) == point['byte_length']
            and steps_match, D.REFUSED_DIGEST,
            'safe point must be the exact complete committed numerical and intake state')
    blobs = {ids.cid(raw):raw for raw in state.components}
    manifest, loaded = S.load_ownership_manifest(point['manifest'], donor['node_pubkey'], run_object=run,
        binding=S.binding_of(run), geometry=C.geometry(run), block=0, term=head['term'],
        cut_fold_seq=head['fold_seq'], consumed_vector_cid=head['consumed_vector_cid'],
        read_blob=blobs.get)
    # The authenticated manifest loader computed every physical rank digest
    # from these loaded components. Bind the signed point to that same result.
    require(loaded == state and point['rank_digests'] == manifest['expected_by_n'][0]['digests'],
        D.REFUSED_DIGEST)
    if now_ms is not None:
        require(point['captured_unix_ms'] <= now_ms+run['timing']['max_skew']
            and now_ms < point['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
    return point, state, pages


def prepare(state, cut, *, target_pid, seed, original_deadline_unix_ms, before_sign=None):
    """Supervisor preparation after the rank's complete physical readback.

    The signer stays outside the trainer. The MAC generation and source cut
    are verified by its caller; this routine repeats the E byte comparison.
    """
    require(type(state) is BlockInstallState, D.REFUSED_STATE)
    run = cut._run
    own, head = cut.ownership(0).value, cut.head(0)
    require(own['state'] == 'ACTIVE' and (own['holder_pid'], own['holder_inc']) ==
        (cut.participant_id, cut.incarnation), D.REFUSED_TERM)
    require(ids.participant_id(envelope.pubkey_of_seed(seed)) == cut.participant_id, D.REFUSED_SIGNATURE)
    subject(run, target_pid)
    require(target_pid != cut.participant_id, D.REFUSED_AUTH)
    committed, _ = CpuOwnerState.committed_source(cut, run)
    require(state == committed, D.REFUSED_DIGEST,
        'donor has unpublished numerical or intake changes')
    raw = state.to_bytes()
    model, pages = P.prepare(raw, run_object=run, block=0,
        term=head.value['term'], fold_seq=head.value['fold_seq'])
    # Finish full-state arithmetic before reserving the supervisor and SQLite
    # writer for the two signatures. The descriptor covers these exact bytes.
    descriptor = P.descriptor_schema(run).decode(model)
    optimizer_steps = C.validate(state, run)[0][0,0]['optimizer_steps']['steps']
    require_recipe_boundary(run, optimizer_steps)
    def check_signing():
        # Full page/component preparation and canonical encoding spend this
        # same caller allocation. Close the source BEFORE either signature.
        cut._participant_fences()
        cut._check_current()
        now = time.time_ns()//1_000_000
        require(now < original_deadline_unix_ms <= now+run['limits']['active_workflow_budget_ms'],
            D.REFUSED_DEADLINE)
        if before_sign is not None:
            require(callable(before_sign), D.REFUSED_BINDING)
            before_sign()
    from mesh.runtime.promotion_adoption import build_block_manifest
    manifest, blobs = build_block_manifest(state, binding=S.binding_of(run), term=head.value['term'],
        cut_fold_seq=head.value['fold_seq'], consumed_vector_cid=head.value['consumed_vector_cid'],
        seed=seed, run_object=run, before_sign=check_signing)
    manifest_body = S.ownership_schema('handoff-manifest', run).validate(envelope.verify(
        'handoff-manifest', manifest, subject(run, cut.participant_id)['node_pubkey']).body)
    now = time.time_ns()//1_000_000
    body = dict(v=3 if optimizer_steps == 4 else 2, **S.binding_of(run), block=0, participant_id=cut.participant_id,
        incarnation=cut.incarnation, target_pid=target_pid, target_inc=1, own_term=own['term'],
        head_digest=ids.sha256(head.raw), state_cid=descriptor['state_cid'], state_digest=descriptor['state_digest'],
        rank_digests=manifest_body['expected_by_n'][0]['digests'], byte_length=len(raw),
        optimizer_steps=optimizer_steps, model=model, manifest=manifest,
        captured_unix_ms=now, original_deadline_unix_ms=original_deadline_unix_ms)
    require(now < original_deadline_unix_ms <= now+run['limits']['active_workflow_budget_ms'], D.REFUSED_DEADLINE)
    encoded = S.CPU_HANDOFF_SAFE_POINT.encode(body)
    check_signing()
    return envelope.sign('cpu-handoff-safe-point', encoded, seed), pages, blobs


@ids.component_digest_scope()
def ingress(ctx, request):
    """Prepare real manifest closure from uploaded pages; no control writes."""
    from mesh.control.services.cpu_ownership import CpuOwnership
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.backbone.dyn_relay.runtime import _sync_directory, atomic_write
    from mesh.runtime.committed_reads import ReadBudget
    ReadBudget(ctx.deadline, ctx.cancel).check()
    S.CPU_HANDOFF_REQUEST.validate(request)
    require(request['kind'] == 'cpu-handoff')
    service = E._service(ctx)
    caller = service._preparation_budget(ctx.deadline, ctx.cancel)
    caller.check()
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None, D.RETRY_UNAVAILABLE)
    ownership = CpuOwnership(service.ro, owner_policy=service.owner_policy, read_blob=runtime._cpu_source_blob)
    keys = ['lineage', 'policy', 'own/0', 'head/0', *ownership.keys(ctx.participant_id, ctx.incarnation)]
    reads = service._read(service.p, keys)
    tx = service._base(reads, service.p)
    service.authorize(tx, reads, ctx.participant_id, ctx.incarnation)
    service._package(reads, ctx.package_digest)
    ownership.authorize(tx, reads, service.ro, ctx.participant_id, ctx.incarnation, now_ms=runtime.clock())
    own = reads.decoded('own/0', E.OWN)
    require(own is not None and own['state'] == 'ACTIVE', D.REFUSED_STATE)
    head = reads.get('head/0')
    require(head is not None, D.REFUSED_PREDECESSOR)
    started = time.monotonic()
    now = runtime.clock()

    def bind_point(expiry_unix_ms):
        nonlocal point_budget, expiry
        # verify() calls this after authenticating the donor and descriptor,
        # before it reads either the donor's pages or the predecessor state.
        expiry = expiry_unix_ms
        point_budget = ReadBudget(min(caller.deadline, started + (expiry - now) / 1000), caller.cancel)
        check_lifetime()

    def check_lifetime():
        point_budget.check()
        require(runtime.clock() < expiry, D.REFUSED_DEADLINE)

    def fetch(cid):
        check_lifetime()
        with runtime.store.request_deadline(point_budget.deadline), runtime.store.request_cancellation(point_budget.cancel):
            raw = service._cpu_source_blob(cid, budget=point_budget)
        check_lifetime()
        return raw

    expiry = None
    point_budget = caller
    point, state, pages = verify(request['point'], run=service.ro, own=own, head_raw=head.value,
        fetch=fetch, now_ms=now, bound_page_reads=bind_point, parallel_predecessor=True)
    require((point['participant_id'], point['incarnation']) == (ctx.participant_id, ctx.incarnation)
        and point['own_term'] == own['term'], D.REFUSED_AUTH)
    check_lifetime()
    values = [('manifest-component', state.component(name)) for name in BLOCK_COMPONENTS]
    values += [('consumed-vector', cbor.encode(HEAD_RECORD.decode(head.value)['consumed_vector'])),
        ('handoff-manifest', point['manifest']), ('cpu-handoff-safe-point', request['point'])]
    with point_budget.locked(service.disk._dyn_prepare_lock), point_budget.locked(service.disk._lock):
        check_lifetime()
        service.disk.dyn_stage_preparations(service.binding, values, participant=ctx.participant_id,
            quota=service.staging_quota, refs=[], before_pin=check_lifetime)
    for _, raw in values:
        check_lifetime()
        cid = ids.cid(raw)
        require(service.disk.dyn_read_blob(service.binding, cid, budget=point_budget) == raw, D.REFUSED_DIGEST)
        check_lifetime()
        runtime.sink.put(cid, raw)
    for cid, raw in pages.items():
        check_lifetime()
        runtime.sink.put(cid, raw)
    check_lifetime()
    point_cid = ids.cid(request['point'])
    path = runtime.sink.directory / ('cpu-handoff.'+point_cid.hex()+'.cbor')
    if path.exists():
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == request['point'], D.PAYLOAD_FORK)
        # A prior rename may have succeeded before the directory sync failed.
        # Re-establish its durability before acknowledging the same point.
        _sync_directory(path.parent)
    else:
        atomic_write(path, request['point'])
    runtime._service_wakes['ownership', 'source-proj'].set()
    # Durable staging can finish after the donor's deadline. The original
    # bytes remain recoverable, but a live acknowledgement needs a live point.
    check_lifetime()
    return dict(point_cid=point_cid)


def reserve_ingress(ctx, request):
    """Run the original members capacity effects on their elected authority."""
    from mesh.control.services.cpu_handoff_capacity import CpuHandoffCapacityGuard
    from mesh.runtime.backbone.dyn_handlers import publication as E
    S.CPU_HANDOFF_REQUEST.validate(request)
    require(request['kind'] == 'cpu-handoff-reserve')
    service = E._service(ctx)
    runtime = getattr(ctx.context,'relay_runtime',None)
    require(runtime is not None and runtime.members_service is not None,D.RETRY_NOT_LEADER)
    require(service.cpu_ownership is not None,D.REFUSED_POLICY)
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(request['point'])['body'])
    require((point['participant_id'],point['incarnation']) == (ctx.participant_id,ctx.incarnation),D.REFUSED_AUTH)
    with runtime.store.request_deadline(ctx.deadline):
        reads = service._read(service.p,['lineage','policy',*service.cpu_ownership.keys(ctx.participant_id,ctx.incarnation)])
        tx = service._base(reads,service.p)
        service.authorize(tx,reads,ctx.participant_id,ctx.incarnation)
        service._package(reads,ctx.package_digest)
        service.cpu_ownership.authorize(tx,reads,service.ro,ctx.participant_id,ctx.incarnation,now_ms=runtime.clock())
        guard = CpuHandoffCapacityGuard(runtime,request['point'],deadline=ctx.deadline)
        return guard.reserve(runtime.members_service.members)


def participant_effect(ctx, request):
    """Public authenticated forwarding to the ORIGINAL I CAS and receipts."""
    from types import SimpleNamespace
    from mesh.runtime.committed_reads import ReadBudget
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None, D.RETRY_UNAVAILABLE)
    local = getattr(runtime.store, '_local', None)
    inherited = getattr(local, 'deadline', None)
    deadline = ctx.deadline if inherited is None else min(ctx.deadline, inherited)
    cancelled = getattr(local, 'cancelled', None)
    cancel = SimpleNamespace(is_set=lambda: runtime._stop.is_set()
        or ctx.cancel is not None and ctx.cancel.is_set()
        or cancelled is not None and cancelled.is_set())
    budget = ReadBudget(deadline, cancel)
    # The original owning transaction performs further reads and full state
    # validation before sending its CAS. Carry the SAME caller through all
    # of that IO, retaining any shorter inherited allocation/cancellation.
    # Return its original receipt/UNKNOWN outcome without reclassification.
    with runtime.store.request_deadline(deadline), runtime.store.request_cancellation(cancel):
        budget.check()
        return _participant_effect(ctx, request)


def _participant_effect(ctx, request):
    from mesh.control import txn as T
    from mesh.runtime.backbone.dyn_handlers import publication as E
    service = E._service(ctx)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None, D.RETRY_UNAVAILABLE)
    require(service.cpu_ownership is not None,D.REFUSED_POLICY)
    S.handoff_preimage(request, method=request['kind'].capitalize(), binding=service.binding,
        participant_id=ctx.participant_id, incarnation=ctx.incarnation)
    S.handoff_transaction_identity(request)
    reads = service._read(service.p, ['lineage','policy',*service.auth_keys(ctx.participant_id,ctx.incarnation)])
    service.authorize(service._base(reads, service.p), reads, ctx.participant_id, ctx.incarnation)
    service._package(reads, ctx.package_digest)
    fetch = service._cpu_source_blob
    actor = T.HandoffParticipant(runtime.store, service.p, service.binding, service.ro,
        participant_pubkey=ctx.signer_key, incarnation=ctx.incarnation, geometry=C.geometry(service.ro),
        read_blob=fetch, clock=runtime.clock, owner_policy=service.owner_policy)
    p = request['payload']
    sk,xk = f"safe-point/{p['block']}",f"xfer/{p['block']}"
    limits = service._read(service.p,[sk,xk])
    saved = limits.get(sk)
    require(saved is not None,D.REFUSED_RECEIPT)
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(saved.value)['body'])
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point',saved.value,
        subject(service.ro,point['participant_id'])['node_pubkey']).body_bytes)
    xfer = limits.decoded(xk,S.ownership_schema('xfer',service.ro))
    require(xfer is not None and S.binding_of(point) == S.binding_of(service.ro)
        and point['block'] == p['block'] and request['attempt_id'] == xfer['attempt_id']
        == ids.sha256(saved.value)[:16].hex()
        and (xfer['from_pid'],xfer['from_inc'],xfer['to_pid'],xfer['to_inc'],xfer['source_term']) ==
            (point['participant_id'],point['incarnation'],point['target_pid'],point['target_inc'],point['own_term']),
        D.REFUSED_ATTEMPT)
    actor_subject = subject(service.ro,ctx.participant_id)
    measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        actor_subject['measurement'],actor_subject['node_pubkey']).body_bytes)
    require(S.binding_of(measurement) == S.binding_of(service.ro)
        and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
            (ctx.participant_id,ctx.incarnation,service.ro['execution_profile']),D.REFUSED_BINDING)
    require(measurement['not_before_unix_ms'] <= runtime.clock() < measurement['expiry_unix_ms'],D.REFUSED_DEADLINE)
    expiry = min(point['original_deadline_unix_ms'],xfer['deadline_unix_ms'],measurement['expiry_unix_ms'])
    deadline = min(ctx.deadline,time.monotonic()+max(0,expiry-runtime.clock())/1000)
    # This authenticated preflight only narrows IO. ORIGINAL I still owns
    # every full current own/xfer/head/manifest/READY/receipt/auth/fence CAS
    # check. Keep the same point and transfer lifetime through final dispatch,
    # including after its builder. The actor's original node-signed CPU
    # measurement is an independent upper bound; a live lease or point
    # cannot carry either Seal or Activate beyond it. Preserve UNKNOWN.
    with runtime.store.request_deadline(deadline):
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
        return getattr(actor, request['kind'])(p['block'], request['attempt_id'], p['envelope'],
            receipt_set=p['receipt_set'], expected_own_term=request['expected_own_term'])


def retained_state(cut, *, manifest_cid):
    """Independently reconstruct a retained CPU manifest via approved pages.

    The current ACTIVE target may differ from the historical donor. Integrity
    of that historical cut grants neither activation nor a departure itself.
    """
    from mesh.control.services.planner import OWN
    signed = cut._rows.get(('ownership',cut._home(0),'safe-point/0'))
    require(type(signed) is bytes,D.REFUSED_RECEIPT,'retained CPU manifest lacks its signed page source')
    point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(signed)['body'])
    require(ids.cid(point['manifest']) == manifest_cid and cut.blob(manifest_cid) == point['manifest'],D.REFUSED_DIGEST)
    own=OWN.decode(cut.ownership(0).raw)
    original=dict(own,state='ACTIVE',holder_pid=point['participant_id'],holder_inc=point['incarnation'],term=point['own_term'])
    point,state,_=verify(signed,run=cut._run,own=original,head_raw=cut.head(0).raw,
        fetch=cut.blob,retain_pages=False)
    from mesh.runtime.promotion_adoption import verify_block_manifest
    body=S.ownership_schema('handoff-manifest',cut._run).decode(envelope.open_envelope(point['manifest'])['body'])
    checked=verify_block_manifest(point['manifest'],subject(cut._run,point['participant_id'])['node_pubkey'],
        binding=cut.binding,geometry=C.geometry(cut._run),block=0,term=body['term'],
        cut_fold_seq=body['cut_fold_seq'],consumed_vector_cid=body['consumed_vector_cid'],run_object=cut._run)
    components={ids.cid(raw):raw for raw in state.components}
    loaded=checked.load(components.get)
    require(loaded == state,D.REFUSED_DIGEST)
    cut._participant_fences();cut._check_current()
    return state
