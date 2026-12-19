"""Real Pub bulk/ACK preparation for the separately signed CPU FAA source."""
import time
from contextlib import nullcontext

from mesh.control import members as M,schema as S,txn as T
from mesh.control.services.cpu_work_batch import key_for
from mesh.runtime import cpu_lifecycle as L,cpu_faa_packets as F
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.cpu_faa_import import cursor_matches,retain_hint
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


def ingress(ctx,body,*,kind):
    runtime=getattr(ctx.context,'relay_runtime',None)
    trace=getattr(runtime,'trace',None)
    def stage(name):
        return trace.stage('cpu-faa.'+name,method=kind,sequence=ctx.sequence) if trace is not None else nullcontext()
    with stage('ingress'):
        if kind=='copy':return _copy(ctx,S.CPU_FAA_WORK_COPY.validate(body),stage=stage)
        return _ingress(ctx,body,kind=kind,stage=stage)


def _copy(ctx,body,*,stage):
    from mesh.runtime.cpu_faa_replay import replay_scope
    runtime=getattr(ctx.context,'relay_runtime',None)
    require(runtime is not None,D.RETRY_UNAVAILABLE)
    service=E._service(ctx)
    peer=ids.peer_id(runtime.node.node_pubkey)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(body['work'])['body'])
    def current():
        require(time.monotonic()<ctx.deadline and runtime.clock()<work['original_deadline_unix_ms'],
            D.REFUSED_DEADLINE)
        require(not (ctx.cancel and ctx.cancel.is_set()),D.RETRY_UNAVAILABLE)
        require(not runtime._stop.is_set(),D.RETRY_NOT_LEADER)
        rows=service._read(service.p,['lineage','policy',*service.auth_keys(
            ctx.participant_id,ctx.incarnation),S.rest('relay-copy',peer)])
        tx=service._base(rows,service.p)
        service.authorize(tx,rows,ctx.participant_id,ctx.incarnation)
        service._package(rows,ctx.package_digest)
        return service._replica(rows,peer,tx)
    # These are the TWO original complete ingress operations, in their
    # original order. Both consume the SAME signed allocation. The new
    # closed request authenticates every original work/metadata/payload byte.
    # Only private arithmetic buffers share this one original effect.
    with replay_scope():
        _ingress(ctx,dict(kind='cpu-faa-work',work=body['work'],metadata=body['metadata'],
            payload=body['payload']),kind='put',stage=stage)
        replica=current()
        def closing():require(current()==replica,D.REFUSED_PREDECESSOR)
        return _ingress(ctx,dict(kind='cpu-faa-packet',work=body['work'],metadata=body['metadata']),
            kind='ack',stage=stage,before_sign=closing)


def _ingress(ctx,body,*,kind,stage,before_sign=None):
    require(kind in ('put','ack','import'),D.REFUSED_BINDING)
    fields={'kind','work','metadata','payload'} if kind == 'put' else (
        {'kind','work','metadata','receipts'} if kind == 'import' else {'kind','work','metadata'})
    require(type(body) is dict and set(body) == fields and all(type(body[k]) is bytes
        and len(body[k]) <= S.CONTROL_BYTES for k in ('work','metadata')),D.REFUSED_BINDING)
    require(body['kind'] == {'put':'cpu-faa-work','ack':'cpu-faa-packet','import':'cpu-faa-work-import'}[kind],D.REFUSED_BINDING)
    runtime=getattr(ctx.context,'relay_runtime',None)
    require(runtime is not None,D.RETRY_UNAVAILABLE)
    run=runtime.ro
    L.work_policy(run)
    inputs=runtime.composition.inputs.faa
    source=None if inputs is None else inputs.canonical_source
    from mesh.runtime.cpu_faa_seeds import CpuFaaSeeds
    require(type(source) is CpuFaaSeeds,D.REFUSED_POLICY)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(body['work'])['body'])
    require(S.binding_of(work) == S.binding_of(run) and
        (work['participant_id'],work['incarnation'],work['producer_pubkey']) ==
            (ctx.participant_id,ctx.incarnation,ctx.signer_key),D.REFUSED_AUTH)
    with stage('publication-auth'):
        service=E._service(ctx)
        auth=service._read(service.p,['lineage','policy',*service.auth_keys(ctx.participant_id,ctx.incarnation)])
        service.authorize(service._base(auth,service.p),auth,ctx.participant_id,ctx.incarnation)
        service._package(auth,ctx.package_digest)
    bk=key_for(ctx.participant_id,ctx.incarnation)
    keys=['lineage','policy','genesis','route',bk,'source/'+bk,'faa/'+work['name'],
        *source.ownership.keys(ctx.participant_id,ctx.incarnation)]
    rs_raw=None
    if kind == 'import':
        rs_raw=F.receipt_set(runtime.binding,body['work'],body['metadata'],body['receipts'])
        keys.extend(S.rest('relay-copy',peer) for peer in E.RECEIPT_SET.decode(rs_raw)['replica_ids'])
    with stage('ownership-auth'):
        reads=T.read(runtime.store,runtime.services_partition,keys)
        tx=T.Txn(reads.partition)
        source.ownership.authorize(tx,reads,run,ctx.participant_id,ctx.incarnation,now_ms=runtime.clock())
    require(reads.decoded('policy',S.POLICY_COPIES)['run_status'] == 'TRAINING',D.REFUSED_STATE)
    genesis=reads.decoded('genesis',S.GENESIS_INSTALL)
    route=reads.decoded('route',S.ROUTE_RECORD)
    require(genesis is not None and route is not None and genesis['state'] == 'COMPLETE'
        and S.binding_of(genesis) == S.binding_of(run) and route['enabled']
        and genesis['run_object_cid'] == route['run_object_cid'] == ids.cid(source.ownership.policy.signed)
        and route['route_generation'] == run['route_generation'],D.REFUSED_POLICY)
    batch_row=reads.get(bk)
    require(batch_row is not None,D.RETRY_UNAVAILABLE)
    batch=S.CPU_WORK_BATCH.decode(batch_row.value)
    cursor_matches(reads.decoded('source/'+bk,M.PROJECTION_CURSOR),batch,run)
    def fetch(cid):return batch_row.value if cid == ids.cid(batch_row.value) else runtime._cpu_source_blob(cid)
    packet=body['payload'] if kind == 'put' else service.disk.dyn_read_blob(runtime.binding,work['payload_cid'])
    with stage('replay'):
        produced,metadata=F.validate_packet(body['work'],body['metadata'],packet,run=run,batch_raw=batch_row.value,
            policy_raw=reads.get('policy').value,fetch=fetch,control_key=runtime.plan.control_service_pubkey,
            now_ms=runtime.clock())
    current=reads.decoded('faa/'+work['name'],S.FAA_RECORD_V2)
    require(current is not None and current['settlement'] == 'canonical' and (current['term'],current['version']) == (1,0)
        and all(current[k] == metadata[k] for k in
            ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')),D.REFUSED_PREDECESSOR)
    require(time.monotonic() < ctx.deadline and runtime.clock() < work['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    if kind == 'put':
        with stage('prepare-copy'):
            F.prepare_copy(service.disk,runtime.binding,body['work'],body['metadata'],packet,
                participant=ctx.participant_id,quota=service.staging_quota)
        with stage('store-replay'):
            for cid,raw in produced.objects.items():runtime.sink.put(cid,raw)
            for raw in (produced.work,body['work'],body['metadata']):runtime.sink.put(ids.cid(raw),raw)
        result=dict(packet_cid=work['payload_cid'],work_cid=ids.cid(produced.work))
    elif kind == 'ack':
        peer=ids.peer_id(runtime.node.node_pubkey)
        copies=service._read(service.p,['lineage','policy',S.rest('relay-copy',peer)])
        replica=service._replica(copies,peer,service._base(copies,service.p))
        result=F.receipt(service.disk,runtime.binding,body['work'],body['metadata'],
            seed=runtime.node.seed,failure_domain=replica['failure_domain'],
            **({} if before_sign is None else dict(before_sign=before_sign)))
    else:
        F.verify_receipts(reads,rs_raw,body['work'],body['metadata'],binding=runtime.binding,fetch=fetch)
        result=dict(hint_cid=retain_hint(runtime,signed_work=body['work'],signed_metadata=body['metadata'],receipts=body['receipts']))
    require(time.monotonic() < ctx.deadline and runtime.clock() < work['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    return result if type(result) is bytes else cbor.encode(result)
