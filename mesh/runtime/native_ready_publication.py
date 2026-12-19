"""Native step-zero E Ack/import under the signed policy-4 owner layout.

No ownership is assigned here and no CPU contributor trust is consumed. A
current qualified owner projection, its original leased member/auth/fence,
signed initializer, all twelve state components and r=2 copies are required.
"""
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def enabled(run):
    return run.get('state_paging',{}).get('v') == 4 and S.is_native_owner_layout(run)


def keys(pid):
    return ['owner-eligibility/'+pid,'src/member/'+pid,'source/member/'+pid]


def authorize(service, reads, tx, pid, inc, *, checked_ms=None, committed=None):
    """Pin the original hardware owner result and current member source."""
    geometry(service.ro)
    pt = service.authorize(tx,reads,pid,inc)
    ek,sk,ck = keys(pid)
    qualified = reads.decoded(ek,M.OWNER_ELIGIBILITY)
    source, cursor = reads.decoded(sk,M.SOURCE_MEMBER), reads.decoded(ck,M.PROJECTION_CURSOR)
    require(qualified is not None and source is not None and cursor is not None, D.REFUSED_AUTH)
    require((qualified['participant_id'],qualified['incarnation'],qualified['participant_term'],
             qualified['owner_eligibility']) == (pid,inc,pt['participant_term'],True) and
        ids.CID_PREFIX+qualified['capability_policy_digest'] == service.ro['capability_limits'],
        D.REFUSED_CAPACITY,'current sealed hardware owner qualification required')
    now_ms = time.time_ns()//1_000_000 if checked_ms is None else checked_ms
    require((source['participant_id'],source['incarnation'],source['participant_term'],source['status'],
             source['role'],source['effect_scope']) == (pid,inc,pt['participant_term'],'live','trainer','participant')
        and cursor['source_lineage'] == service.ro['lineage_id'] and cursor['source_partition'] == '0'
        and source['source_generation'] == pt['source_generation'] == cursor['source_generation']
            == qualified['source_generation'] >= cursor['floor_generation']
        and source['source_revision'] == pt['source_revision'] == cursor['source_revision']
        and source['source_digest'] == pt['source_digest'] == cursor['source_digest'] == qualified['source_digest']
        and now_ms < min(source['fresh_until'],cursor['fresh_until']), D.REFUSED_AUTH)
    raw = service._cpu_source_blob(ids.CID_PREFIX+source['source_digest'])
    require(type(raw) is bytes and ids.sha256(raw) == source['source_digest'], D.REFUSED_DIGEST)
    member = M.PARTICIPANT_RECORD.decode(raw)
    require((member['participant_id'],member['incarnation'],member['term'],member['status'],member['owner_eligibility'])
        == (pid,inc,pt['participant_term'],'live',True) and
        member['capacity_class'] == qualified['capacity_class'] in S.PRODUCTION_CLASSES and
        ids.participant_id(member['node_pubkey']) == pid, D.REFUSED_BINDING)
    service._package(reads,member['package_digest'], committed=committed)
    for key in (ek,sk,ck):
        tx.row(key,reads.get(key))
    return member


def validate(service, reads, tx, body, pid, inc, signer_pubkey, *, preverified=None):
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_native_initial import installed
    member = authorize(service,reads,tx,pid,inc)
    require(signer_pubkey == member['node_pubkey'], D.REFUSED_SIGNATURE)
    block = body['block']
    service._block_home(block)
    own, head = reads.decoded(f'own/{block}',E.OWN), reads.decoded(f'head/{block}',E.HEAD)
    assignment_key = S.rest('assignment',block,1)
    q = T.q_key('genesis-assignment',block,1)
    assignment, receipt = reads.decoded(assignment_key,S.OPENING_ASSIGNMENT), reads.decoded('op/'+q,S.OPERATION_RECEIPT)
    require(reads.decoded('policy',S.POLICY_COPIES)['run_status'] == 'GENESIS', D.REFUSED_STATE)
    require(own is not None and head is not None and assignment is not None and receipt is not None
        and (own['holder_pid'],own['holder_inc'],own['term'],own['state']) == (pid,inc,1,'ACTIVE')
        and reads.get(f'xfer/{block}') is None and
        (head['block'],head['term'],head['fold_seq']) == (block,1,1), D.REFUSED_ATTEMPT)
    attempt = ids.sha256(cbor.encode(dict(**S.binding_of(service.ro),block=block,
        holder_pid=pid,holder_inc=inc,own_term=1))).hex()[:32]
    require(S.binding_of(body) == S.binding_of(service.ro) and
        (body['participant_id'],body['target_pid'],body['target_inc'],body['expected_own_term'],
         body['cut_fold_seq'],body['rank_count'],body['attempt_id']) == (pid,pid,inc,1,1,1,attempt)
        and 'manifest_cid' not in body and body.get('head_digest') == ids.sha256(reads.get(f'head/{block}').value),
        D.REFUSED_ATTEMPT)
    require(S.binding_of(assignment) == S.binding_of(receipt) == S.binding_of(service.ro) and
        assignment['run_object_cid'] == ids.cid(service.owner_policy.signed) and
        (assignment['block'],assignment['holder_pid'],assignment['holder_inc'],assignment['own_term']) == (block,pid,inc,1)
        and assignment['head_digest'] == body['head_digest'] and assignment['q'] == receipt['q'] == q
        and receipt['result'] == 'OK' and receipt['payload_hash'] == T.payload_hash({k:v for k,v in assignment.items()
            if k not in ('v','q')}) and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
            for k in ('q','payload_hash','result','affected_keys')}) and
        {assignment_key,f'own/{block}',f'head/{block}'} <= set(receipt['affected_keys']), D.REFUSED_RECEIPT)
    now = time.time_ns()//1_000_000
    require(assignment['assigned_unix_ms'] <= now < assignment['assigned_unix_ms']+service.ro['timing']['T_ready'],
            D.REFUSED_DEADLINE)
    raw_head = reads.get(f'head/{block}').value
    if (preverified is not None
            and preverified[:3] == (raw_head, member['node_pubkey'], member['capacity_class'])):
        physical = preverified[3]
    else:
        physical = installed(service,head,reads)
    actual_digest = ids.sha256(physical.raw) if getattr(physical, 'raw', None) is not None else physical.state_digest
    require(tuple(physical.rank_digests) == tuple(body['rank_digests']) and
            actual_digest == body['state_digest'], D.REFUSED_DIGEST)
    for key in (f'own/{block}',f'head/{block}',f'xfer/{block}',assignment_key,'op/'+q):
        tx.row(key,reads.get(key))
    return physical


def _preverify_installed_state(
    service,
    *,
    block,
    pid,
    inc,
    raw_head,
    head,
    member,
    deadline,
    cancel=None,
    fallback_reads=None,
):
    """Pre-verify immutable step-0 physical state off-GIL and cache across Ack and ImportReady."""
    from types import SimpleNamespace
    from mesh.runtime import fleet_native_pages as native_pages, fleet_state_pages as pages
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_native_initial import installed as _installed
    from mesh.runtime.promotion_adoption import verify_committed_frames

    cache_key = (raw_head, member['node_pubkey'], member['capacity_class'])
    cache = getattr(service, '_verified_ready_installed', None)
    if cache is None:
        cache = {}
        service._verified_ready_installed = cache
    pre_physical = cache.get(cache_key)
    if pre_physical is None:
        sink = getattr(service.immutable_source, '__self__', None)
        export_dirs = []
        if sink is not None:
            for attr in ('_immutable_dir', 'directory'):
                d = getattr(sink, attr, None)
                if d is not None:
                    export_dirs.append(d)
        if export_dirs and hasattr(service.disk, 'dyn_resolve_blob_paths'):
            payloads = verify_committed_frames(
                raw_head,
                binding=S.binding_of(service.ro),
                pubkey=member['node_pubkey'],
                block=block,
                fetch_blob=service._cpu_source_blob,
            )
            if len(payloads) == 1:
                doc = pages.describe(
                    E._payload(payloads[0])['model'],
                    run_object=service.ro,
                    block=block,
                    term=1,
                    fold_seq=1,
                )
                if (
                    doc is not None
                    and doc['v'] == 5
                    and doc['byte_length'] >= native_pages.OFF_GIL_STATE_THRESHOLD_BYTES
                ):
                    page_cids = list(doc['page_cids'])
                    for index_cid in doc['page_cids']:
                        group_raw = service.disk.dyn_read_blob(service.binding, index_cid)
                        group = S.BLOCK_STATE_PAGE_V5.decode(group_raw)
                        page_cids.extend(group['data_cids'])
                    blob_paths = service.disk.dyn_resolve_blob_paths(
                        service.binding,
                        page_cids,
                    )
                    off = native_pages.verify_ready_installed_off_gil(
                        service.ro,
                        export_dirs,
                        blob_paths,
                        raw_head,
                        block,
                        pid,
                        inc,
                        member['node_pubkey'],
                        member['capacity_class'],
                        doc,
                        head['consumed_vector_cid'],
                        deadline=deadline,
                        cancel=cancel,
                    )
                    pre_physical = SimpleNamespace(
                        rank_digests=tuple(off['rank_digests']),
                        state_digest=off['state_digest'],
                        raw=None,
                        exact_state_verified=bool(off.get('exact_state_verified', True)),
                    )
        if pre_physical is None:
            if fallback_reads is None:
                return None
            pre_physical = _installed(service, head, fallback_reads)
        if len(cache) >= 256:
            cache.clear()
        cache[cache_key] = pre_physical
    return (
        raw_head,
        member['node_pubkey'],
        member['capacity_class'],
        pre_physical,
    )


def preverify_from_reads(service, reads, body, pid, inc, signer_pubkey, *, deadline, cancel=None):
    """Run off-GIL physical verification for _ack_step0_ready without stalling the relay GIL."""
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.wire.status import DynError

    block = body['block']
    pol = reads.decoded('policy', S.POLICY_COPIES)
    head_row = reads.get(f'head/{block}')
    own = reads.decoded(f'own/{block}', E.OWN)
    source = reads.decoded('src/member/' + pid, M.SOURCE_MEMBER)
    if pol is None or pol.get('run_status') != 'GENESIS' or head_row is None or own is None or source is None:
        return None
    head = reads.decoded(f'head/{block}', E.HEAD)
    if (
        head is None
        or (head['block'], head['term'], head['fold_seq']) != (block, 1, 1)
        or (own['holder_pid'], own['holder_inc'], own['term'], own['state']) != (pid, inc, 1, 'ACTIVE')
    ):
        return None
    raw_member = service._cpu_source_blob(ids.CID_PREFIX + source['source_digest'])
    if type(raw_member) is not bytes or ids.sha256(raw_member) != source['source_digest']:
        return None
    member = M.PARTICIPANT_RECORD.decode(raw_member)
    if member['node_pubkey'] != signer_pubkey:
        return None
    try:
        return _preverify_installed_state(
            service,
            block=block,
            pid=pid,
            inc=inc,
            raw_head=head_row.value,
            head=head,
            member=member,
            deadline=deadline,
            cancel=cancel,
            fallback_reads=None,
        )
    except DynError:
        raise


def import_ready(service, pid, inc, attempt_id, ready, signed, *, signer_pubkey, package_digest, deadline, leader):
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.dyn_ownership.receipts import verify_set, replica_keys
    geometry(service.ro)
    require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
    require(leader is not None, D.RETRY_NOT_LEADER)
    body = S.ownership_schema('ready',service.ro).decode(envelope.verify('ready',ready,signer_pubkey).body_bytes)
    require(body['attempt_id'] == attempt_id, D.REFUSED_ATTEMPT)
    block = body['block']
    rs = E.RECEIPT_SET.encode(E.ready_receipt_set(service.binding,attempt_id,signed))
    key, rk = S.rest('ready',block,attempt_id), S.rest('receipt','ready',block,attempt_id)
    q, scope = T.q_key('opening-ready',block,attempt_id), T.q_key('opening-ready',pid,inc)
    replay = S.rest('replay','index',scope)
    semantic = dict(ready=ready,receipt_set=rs)
    suffixes = ['lineage','policy',f'own/{block}',f'head/{block}',f'xfer/{block}',
        S.rest('assignment',block,1),'op/'+T.q_key('genesis-assignment',block,1),key,rk,replay,
        *service.auth_keys(pid,inc),*keys(pid),*replica_keys(rs)]
    grouped = 'native_ready_groups' in service.ro
    group_key = S.rest('native-ready-group', block//16)
    if grouped:
        suffixes.append(group_key)

    # Pre-verify the immutable step-0 physical state once outside the etcd CAS
    # read window (and off-GIL for multi-GiB states) so verification cannot
    # outlive the heartbeat/projection interval or stall relay head adoption.
    preverified = None
    try:
        from mesh.wire.status import DynError
        pre_reads = T.read(service.store, service.p, [
            'op/' + q, 'policy', f'own/{block}', f'head/{block}', *keys(pid),
        ])
        if pre_reads.get('op/' + q) is None:
            pre_pol = pre_reads.decoded('policy', S.POLICY_COPIES)
            pre_head_row = pre_reads.get(f'head/{block}')
            pre_own = pre_reads.decoded(f'own/{block}', E.OWN)
            pre_source = pre_reads.decoded('src/member/' + pid, M.SOURCE_MEMBER)
            if (pre_pol is not None and pre_pol.get('run_status') == 'GENESIS'
                    and pre_head_row is not None and pre_own is not None and pre_source is not None):
                pre_head = pre_reads.decoded(f'head/{block}', E.HEAD)
                if (pre_head is not None
                        and (pre_head['block'], pre_head['term'], pre_head['fold_seq']) == (block, 1, 1)
                        and (pre_own['holder_pid'], pre_own['holder_inc'], pre_own['term'], pre_own['state']) == (pid, inc, 1, 'ACTIVE')):
                    pre_raw_member = service._cpu_source_blob(ids.CID_PREFIX + pre_source['source_digest'])
                    if type(pre_raw_member) is bytes and ids.sha256(pre_raw_member) == pre_source['source_digest']:
                        pre_member = M.PARTICIPANT_RECORD.decode(pre_raw_member)
                        if pre_member['node_pubkey'] == signer_pubkey:
                            local = getattr(service.store, '_local', None)
                            preverified = _preverify_installed_state(
                                service,
                                block=block,
                                pid=pid,
                                inc=inc,
                                raw_head=pre_head_row.value,
                                head=pre_head,
                                member=pre_member,
                                deadline=deadline,
                                cancel=getattr(local, 'cancelled', None),
                                fallback_reads=pre_reads,
                            )
    except DynError as exc:
        if exc.status in (D.REFUSED_DEADLINE, D.REVOKED):
            raise
        preverified = None
    except Exception:
        preverified = None
    require(time.monotonic() < deadline, D.REFUSED_DEADLINE)

    def build(reads):
        tx = service._base(reads,service.p).leader(leader,service='publication')
        service._package(reads,package_digest)
        validate(service,reads,tx,body,pid,inc,signer_pubkey,preverified=preverified)
        verify_set(reads,tx,key=rk,receipt_set=rs,binding=S.binding_of(service.binding),kind='ready',
            block=block,attempt_id=attempt_id,raw=ready,body=body,read_blob=service._cpu_source_blob)
        tx.absent(key).put(key,ready)
        if grouped:
            previous = reads.get(group_key)
            run_cid = ids.cid(service.owner_policy.signed)
            entries = []
            if previous is not None:
                prior = S.NATIVE_READY_GROUP.decode(previous.value)
                require(prior['run_object_cid'] == run_cid and S.binding_of(prior) == S.binding_of(service.ro)
                        and prior['group'] == block//16 and previous.lease == 0
                        and previous.version == prior['term'], D.REFUSED_RECEIPT)
                entries = prior['entries']
            require(all(e['block'] != block for e in entries), D.REFUSED_PREDECESSOR)
            entries = cbor.sorted_iarray([*entries, dict(block=block, ready_cid=ids.cid(ready),
                                             replicas_cid=ids.cid(rs))], ('block',))
            group = dict(v=1, **S.binding_of(service.ro), run_object_cid=run_cid, group=block//16,
                         term=len(entries), entries=entries)
            tx.row(group_key, previous).put(group_key, S.NATIVE_READY_GROUP.encode(group))
        tx.charge_replay(scope,reads.get(replay),live_window=service.ro['replay_window_keys'],
                        source_lineage=service.binding['lineage_id'])
        tx.receipt(q,T.payload_hash(semantic),'OK',service.binding)
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        return tx

    return T.commit(service.store,service.p,q=q,phash=T.payload_hash(semantic),
                    read_suffixes=suffixes,build=build,attempts=4,deadline=deadline)
