"""T-58 import of a complete canonical CPU G chain.

The source is the real relay HeadAcceptor and quorum G rows. No rank report,
integer callback or unaccepted snapshot can create a batch. This is productive
work evidence only; E/T2/T5 and FAA must still authorize their own effects.
"""
import time
import os

from mesh.control import heads as H, members as M, schema as S, txn as T
from mesh.data.cpu_work import CpuWorkEvidence
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_RECEIPT, detail='original CPU G batch differs'):
    if not ok:
        raise DynError(status, detail)


def key_for(pid, inc):
    return S.rest('cpu-work-batch', pid, inc)


def dependency_vector(value, *, schema=S.CPU_WORK_BATCH):
    """Exact canonical metadata already committed by a CPU source's CID fields.

    A publisher on another relay need not have the projector's local vector
    file. Reconstructing these bytes grants no authority: its CID must still
    equal the committed vector, and every cited original is verified below.
    """
    require(schema in (S.CPU_WORK_BATCH, S.CPU_SCREEN_CUT, S.CPU_HANDOFF_INPUT),D.REFUSED_BINDING)
    schema.validate(value)
    labels = {}
    def add(cid, label):
        require(cid not in labels or labels[cid] == label,D.REFUSED_BINDING)
        labels[cid] = label
    for field,label in (('source_head_cid','control-head'),('bundle_cid','head-bundle'),
            ('snapshot_cid','snapshot'),('source_vector_cid','source-vector')):
        add(value[field],label)
    if schema is S.CPU_WORK_BATCH:
        add(value['progress_cid'],'cpu-work-progress')
        for field,label in (('work_cids','cpu-work-result'),('completion_cids','operation-receipt'),
                ('grant_cids','cpu-issued-range')):
            for cid in value[field]:add(cid,label)
    return S.dependency_vector_bytes(cbor.sorted_iarray([
        dict(cid=cid,record=label) for cid,label in labels.items()],('cid',)))


def verify_batch(raw, *, run, fetch, control_key):
    """Verify the retained signed source and every ordered original receipt.

    This validates immutable evidence, never its current authorization. The
    caller must compare the imported batch/cursor and live member/fences in
    its effect CAS. Original G completion deadlines are not refreshed here.
    """
    from mesh.discovery.source_schemas import validate_source_row
    value = S.CPU_WORK_BATCH.decode(raw)
    require(S.binding_of(value) == S.binding_of(run) and 'cpu_ownership' in run, D.REFUSED_POLICY)
    require(value['source_generation'] <= S.cpu_qualification_steps(run), D.REFUSED_POLICY)
    def blob(cid):
        data = fetch(cid)
        require(type(data) is bytes and ids.cid(data) == cid, D.REFUSED_DIGEST)
        require(len(data) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        return data
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head', blob(value['source_head_cid']), control_key).body_bytes)
    bundle = S.HEAD_BUNDLE.decode(blob(value['bundle_cid']))
    require(S.binding_of(head) == S.binding_of(run) and head['head_bundle_cid'] == value['bundle_cid']
        and bundle['seq'] == head['seq'] and bundle['snapshot_cid'] == value['snapshot_cid']
        and bundle['source_vector_cid'] == value['source_vector_cid'])
    snapshot = cbor.decode(blob(value['snapshot_cid']))
    S.snapshot_bytes(snapshot)
    require(len(snapshot) == bundle['snapshot_count'])
    vector = cbor.decode(blob(value['source_vector_cid']))
    S.source_vector_bytes(vector)
    source = [s for s in vector if (s['domain'],s['partition'],s['lineage_id']) ==
        ('grants','0',run['lineage_id'])]
    rows = [e for e in snapshot if (e['domain'],e['partition']) == ('grants','0')]
    require(len(source) == 1 and source[0]['revision'] == value['source_revision']
        and source[0]['digest'] == value['source_digest'] == ids.sha256(S.snapshot_bytes(rows)))
    by_key = {e['k']:e for e in rows}
    require(len(by_key) == len(rows))
    pid,inc = value['participant_id'],value['incarnation']
    pk = S.rest('cpu-progress',pid,inc)
    require(pk in by_key and ids.cid(by_key[pk]['row']) == value['progress_cid'])
    progress = S.CPU_WORK_PROGRESS.decode(blob(value['progress_cid']))
    require((progress['participant_id'],progress['incarnation'],progress['capture_seq'],progress['range_id']) ==
        (pid,inc,value['source_generation'],value['range_ids'][-1]))
    before, input_tokens, productive = None, 0, 0
    for i,rid in enumerate(value['range_ids']):
        wk = 'cpu-work/'+rid
        require(wk in by_key and ids.cid(by_key[wk]['row']) == value['work_cids'][i])
        # snapshot_bytes above checked every element and the order of this
        # private decoded array. The row verifier still proves membership,
        # validates the current RunObject, and checks the report and receipt.
        validate_source_row(by_key[wk], run_object=S.RUN_OBJECTS.validate(run),
                            source_rows=snapshot, _validated=True)
        result = S.CPU_WORK_RESULT.decode(blob(value['work_cids'][i]))
        require((result['participant_id'],result['incarnation'],result['capture_seq'],result['range_id']) ==
            (pid,inc,i+1,rid) and ids.cid(result['grant_bytes']) == value['grant_cids'][i]
            and blob(value['grant_cids'][i]) == result['grant_bytes'])
        q = T.q_key('complete',rid,0)
        require('op/'+q in by_key and ids.cid(by_key['op/'+q]['row']) == value['completion_cids'][i]
            and blob(value['completion_cids'][i]) == by_key['op/'+q]['row'])
        require(before is None or result['before_digest'] == before, D.REFUSED_DIGEST)
        before = result['after_digest']
        input_tokens += result['input_tokens']
        productive += result['productive_unmasked_tokens']
    require((progress['state_digest'],progress['input_tokens'],progress['productive_unmasked_tokens']) ==
        (before,input_tokens,productive) and (input_tokens,productive) ==
        (value['input_tokens'],value['productive_unmasked_tokens']), D.REFUSED_DIGEST)
    vector = blob(value['dependencies'])
    require(vector == dependency_vector(value),D.REFUSED_DIGEST)
    deps = cbor.decode(vector)
    S.dependency_vector_bytes(deps)
    needed = {value[k] for k in ('source_head_cid','bundle_cid','snapshot_cid','source_vector_cid','progress_cid')}
    needed.update(cid for k in ('work_cids','completion_cids','grant_cids') for cid in value[k])
    require(needed == {e['cid'] for e in deps})
    for dep in deps:
        blob(dep['cid'])
    return value


class CpuWorkBatchProjection:
    """One real accepted cut and a current quorum recheck for each T-58 CAS."""
    def __init__(self, runtime, partition, guard):
        require(partition.domain in ('ownership','services') and partition.partition == '0',D.REFUSED_BINDING)
        T.require_service(guard,partition,'source-proj')
        self.r,self.p,self.guard = runtime,partition,guard

    def pending_path(self, pid):
        return self.r.sink.directory / ('cpu-work-batch.'+self.p.domain+'.'+pid+'.cbor')

    def completed_path(self,pid):
        return self.pending_path(pid).with_suffix('.complete.cbor')

    def _retire_completed(self,pid,pending,out):
        """Archive ONLY the proved original effect, never an absent/unknown one."""
        from mesh.runtime.cpu_faa_import import cursor_matches
        from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
        require(out.ok and type(out.receipt) is dict,D.REFUSED_RECEIPT)
        raw=pending['raw']
        value=S.CPU_WORK_BATCH.decode(raw)
        key=key_for(pid,value['incarnation'])
        require(value['participant_id']==pid and S.binding_of(value)==S.binding_of(self.r.ro),D.REFUSED_BINDING)
        payload=dict(key=key,value=raw,source=pending['source'],**S.binding_of(self.r.binding))
        phash=T.payload_hash(payload)
        receipt=S.OPERATION_RECEIPT.validate(out.receipt)
        require(S.binding_of(receipt)==S.binding_of(self.r.ro)
            and receipt['q']==T.q_key('copy',phash.hex()) and receipt['payload_hash']==phash
            and receipt['result']=='OK' and {key,'source/'+key}<=set(receipt['affected_keys'])
            and receipt['decision_digest']==T.payload_hash({k:receipt[k]
                for k in ('q','payload_hash','result','affected_keys')}),D.REFUSED_RECEIPT)
        # This is a new bounded PURE outcome read, also valid after a lost
        # reply. It cannot renew the completed mutation's original deadline.
        end=time.monotonic()+self.r.ro['limits']['rpc_query_deadline_ms']/1000
        with self.r.store.request_deadline(end):
            rows,_=self.r.store.get_many([self.p.key(key),self.p.key('source/'+key)])
        row,cursor=rows[self.p.key(key)],rows[self.p.key('source/'+key)]
        require(row is not None and row.value==raw and cursor is not None,D.REFUSED_RECEIPT)
        cursor_matches(M.PROJECTION_CURSOR.decode(cursor.value),value,self.r.ro,domain=self.p.domain)
        path,completed=self.pending_path(pid),self.completed_path(pid)
        original=cbor.encode(pending)
        require(path.is_file() and not path.is_symlink() and path.read_bytes()==original,D.PAYLOAD_FORK)
        if completed.exists():
            require(completed.is_file() and not completed.is_symlink()
                and completed.stat().st_size<=2*S.BULK_BYTES and completed.read_bytes()==original,D.PAYLOAD_FORK)
        else:atomic_write(completed,original)
        # The exact original request/deadline/boot remains durable for audit.
        # Subsequent sweeps use the existing no-new-work row check; real
        # consumers still validate the entire source before any new effect.
        path.unlink()
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)

    def project(self, pid):
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.committed_reads import CommittedReads
        r = self.r
        require('cpu_ownership' in r.ro,D.REFUSED_POLICY)
        require(ids.is_hex64(pid) and any(s['participant_id'] == pid for s in r.ro['cpu_execution']['subjects']),
            D.REFUSED_ROLE)
        steps = S.cpu_batch_steps(r.ro, self.p.domain)
        key = key_for(pid,1)
        path = self.pending_path(pid)
        pending = None
        if path.exists():
            require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2*S.BULK_BYTES,D.REFUSED_LIMIT)
            pending = cbor.decode(path.read_bytes(),max_size=2*S.BULK_BYTES)
            require(type(pending) is dict and (set(pending) == {'raw','source','selected','deadline','boot'}
                or (set(pending) == {'v','raw','source','selected','session','deadline','boot'}
                    and type(pending['v']) is int and pending['v']==2)),D.REFUSED_BINDING)
            value = verify_batch(pending['raw'],run=r.ro,fetch=r.sink.required_get,
                control_key=r.plan.control_service_pubkey)
            require(key == key_for(value['participant_id'],value['incarnation']),D.REFUSED_BINDING)
            payload = dict(key=key,value=pending['raw'],source=pending['source'],**S.binding_of(r.binding))
            phash = T.payload_hash(payload)
            # Outcome lookup is read-only and may resolve an expired original
            # request. It never renews a budget or prepares another mutation.
            out = T.resolve_unknown(r.store,self.p,T.q_key('copy',phash.hex()),phash,attempts=1)
            if out.ok:
                existing = r.store.get(self.p.key(key))[0]
                require(existing is not None and existing.value == pending['raw'])
                self._retire_completed(pid,pending,out)
                return out
            require(out.status == D.UNKNOWN_COMMIT,out.status)
            from mesh.runtime.fleet_owner import OwnerRpcJournal
            require(pending['boot'] == OwnerRpcJournal._boot_identity()
                and time.monotonic() < cbor.from_f64be(pending['deadline']),D.UNKNOWN_COMMIT,
                'CPU batch retains its original request identity, host boot and deadline')
        existing = r.store.get(self.p.key(key))[0]
        # Immutable imports are replayed by their original receipt, not a new
        # identity derived from the ever-changing head sequence.
        if existing is not None and pending is None:
            return None
        # Scheduling hint only: don't rebuild a complete signed closure on
        # every cold-boot sweep when this participant has done no work yet.
        # The actual import re-reads and authenticates progress at its cut.
        hint = r.store.get(S.Partition(r.binding['run_id'],'grants').key(S.rest('cpu-progress',pid,1)))[0]
        if hint is None or S.CPU_WORK_PROGRESS.decode(hint.value)['capture_seq'] != steps:
            return None
        member_reader=r._member_projection_reader()
        # A complete G chain needs one coherent original R1/head cut through
        # preparation and CAS. Schedule that finite producer before queued
        # background reads; the existing queue still gives them a fifth turn.
        # Keep BOTH adoption scopes: releasing either lets publication make
        # every bounded preparation obsolete before it can import the chain.
        with r._head_lock.priority(),r._head_lock,member_reader.projection_scope():
            cut = CommittedReads(RelayReadKeeper(r),fetch=r.sink.required_get)._cut(binding=r.binding,
                participant_id=pid,incarnation=1,deadline=(cbor.from_f64be(pending['deadline']) if pending else
                    time.monotonic()+r.ro['limits']['rpc_query_deadline_ms']/1000))
            require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(r.ro),D.REFUSED_POLICY)
            pk = S.rest('cpu-progress',pid,1)
            progress_raw = cut._rows.get(('grants','0',pk))
            if progress_raw is None or S.CPU_WORK_PROGRESS.decode(progress_raw)['capture_seq'] != steps:
                return None
            results = [S.CPU_WORK_RESULT.decode(raw) for (d,p,k),raw in cut._rows.items()
                if (d,p) == ('grants','0') and k.startswith('cpu-work/')
                and S.CPU_WORK_RESULT.decode(raw)['participant_id'] == pid]
            results.sort(key=lambda v:v['capture_seq'])
            require([v['capture_seq'] for v in results] == list(range(1, steps+1)))
            work = [CpuWorkEvidence.from_cut(cut,v['range_id']) for v in results]
            proof = work[0].source_proof
            require(all(w.source_proof == proof for w in work))
            objects,labels = {},{}
            def add(data,label):
                cid = ids.cid(data)
                require(cid not in labels or labels[cid] == label,D.REFUSED_BINDING)
                objects[cid],labels[cid] = data,label
                return cid
            add(cut.keeper.current().head_env,'control-head')
            add(cut.blob(proof.bundle_cid),'head-bundle')
            add(cut.blob(cut._bundle['snapshot_cid']),'snapshot')
            add(cut.blob(proof.source_vector_cid),'source-vector')
            add(progress_raw,'cpu-work-progress')
            for w in work:
                add(w.result_raw,'cpu-work-result')
                add(w.receipt_raw,'operation-receipt')
                add(w.grant_raw,'cpu-issued-range')
            deps = S.dependency_vector_bytes(cbor.sorted_iarray([
                dict(cid=cid,record=label) for cid,label in labels.items()],('cid',)))
            objects[ids.cid(deps)] = deps
            value = dict(v=3 if steps == 4 else 2,**S.binding_of(r.binding),participant_id=pid,incarnation=1,source_generation=steps,
                source_revision=proof.revision,source_digest=proof.digest,dependencies=ids.cid(deps),
                source_head_cid=cut.head_cid,bundle_cid=proof.bundle_cid,snapshot_cid=cut._bundle['snapshot_cid'],
                source_vector_cid=proof.source_vector_cid,progress_cid=ids.cid(progress_raw),
                range_ids=[w.range_id for w in work],work_cids=[ids.cid(w.result_raw) for w in work],
                completion_cids=[ids.cid(w.receipt_raw) for w in work],grant_cids=[ids.cid(w.grant_raw) for w in work],
                input_tokens=sum(w.completed_input_tokens for w in work),
                productive_unmasked_tokens=sum(w.productive_unmasked_tokens for w in work))
            raw = S.CPU_WORK_BATCH.encode(value)
            verify_batch(raw,run=r.ro,fetch=objects.get,control_key=r.plan.control_service_pubkey)
            for cid,data in objects.items():
                r.sink.put(cid,data)
            source = dict(domain='grants',partition='0',lineage_id=r.binding['lineage_id'],generation=steps,
                revision=proof.revision,decision_digest=proof.digest,dependencies=ids.cid(deps))
            # Revalidate the original selected rows at ONE current quorum cut.
            # Source-proj is a local transaction; imported floors plus local
            # live AuthKeys remain mandatory at every eventual consumer CAS.
            selected = {(d,p,k):data for (d,p,k),data in cut._rows.items() if
                (d,p) == ('grants','0') and (k in ('lineage','policy',pk)
                    or any(k in ('cpu-work/'+w.range_id,'issue/'+w.range_id,
                        'op/'+T.q_key('complete',w.range_id,0),'op/'+T.q_key('issue',pid,1,i+1),
                        S.rest('part',w.range_id,0),S.rest('grant',pid,1,i+1),
                        S.rest('request-index',pid,1)) for i,w in enumerate(work)))}
            # G work remains bound to its ORIGINAL signed accepted closure.
            # Liveness comes from R1's ORIGINAL current source authority: a
            # heartbeat legitimately renews sess after that head was signed.
            # Quorum bytes alone cannot substitute for the signed R1 delta.
            with r.store.request_deadline(cut.budget.deadline):
                member_source,=member_reader.read_sources([pid])
            require(member_source.member == M.PARTICIPANT_RECORD.decode(cut._rows['members','0','part/'+pid])
                and member_source.session is not None and member_source.fence is None
                and (member_source.session['participant_id'],member_source.session['incarnation']) == (pid,1),
                D.REFUSED_AUTH)
            selected['members','0','part/'+pid]=M.PARTICIPANT_RECORD.encode(member_source.member)
            selected['members','0','sess/'+pid]=M.SESSION_RECORD.encode(member_source.session)
            for k in ('lineage','policy'):
                if ('members','0',k) in cut._rows:
                    selected['members','0',k] = cut._rows['members','0',k]
            for s in cut._sources:
                selected[s['domain'],s['partition'],S.rest('fence',pid,1)] = None
            session_key=('members','0','sess/'+pid)
            # The immutable G request is distinct from current liveness.
            # A genuine heartbeat may renew this SAME incarnation/lease
            # between CAS attempts. Keep the complete original G/member/
            # policy/fence identity in the journal; independently obtain and
            # compare the FULL authenticated live R1 session at EVERY CAS.
            # Legacy pending files retain their original exact guard contract.
            live_session=pending is None or pending.get('v')==2
            session_origin=member_source.session if pending is None or not live_session else M.SESSION_RECORD.decode(pending['session'])
            session_identity=('participant_id','incarnation','lease_id','liveness_owner','liveness_owner_term')
            require(not live_session or (all(member_source.session[k]==session_origin[k] for k in session_identity)
                and member_source.session['heartbeat_seq']>=session_origin['heartbeat_seq']
                and member_source.session['fresh_until']>=session_origin['fresh_until']),D.REFUSED_AUTH)
            retained_selection={k:v for k,v in selected.items() if not (live_session and k==session_key)}
            prepared_bytes=None
            if pending is None:
                from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
                from mesh.runtime.fleet_owner import OwnerRpcJournal
                pending = dict(v=2,raw=raw,source=source,session=M.SESSION_RECORD.encode(session_origin),selected=[[*k,[] if v is None else [v]]
                    for k,v in sorted(retained_selection.items())],
                    deadline=cbor.f64be(cut.budget.deadline),boot=OwnerRpcJournal._boot_identity())
                encoded = cbor.encode(pending)
                require(len(encoded) <= 2*S.BULK_BYTES,D.REFUSED_LIMIT)
                prepared_bytes=encoded
            else:
                original = S.CPU_WORK_BATCH.decode(pending['raw'])
                require(all(value[k] == original[k] for k in ('participant_id','incarnation','range_ids',
                    'work_cids','completion_cids','grant_cids','progress_cid'))
                    and proof.revision >= original['source_revision'],D.PAYLOAD_FORK)
                raw,source = pending['raw'],pending['source']
                require(all(type(row) is list and len(row) == 4 and type(row[3]) is list and len(row[3]) <= 1
                    and all(type(v) is bytes for v in row[3]) for row in pending['selected']),D.REFUSED_BINDING)
                retained = {tuple(row[:3]):row[3][0] if row[3] else None for row in pending['selected']}
                require(len(retained) == len(pending['selected']) and retained == retained_selection,D.REFUSED_PREDECESSOR,
                    'retained CPU source request differs from the current complete authenticated guard set')
            closing_guards=[]
            def verify(payload):
                require(payload == dict(key=key,value=raw,source=source,**S.binding_of(r.binding)))
                cut._check_current()
                current_source=member_source
                if live_session:
                    current_source,=member_reader.read_sources([pid])
                    require(current_source.member==member_source.member and current_source.fence is None
                        and current_source.session is not None
                        and all(current_source.session[k]==session_origin[k] for k in session_identity)
                        and current_source.session['heartbeat_seq']>=session_origin['heartbeat_seq']
                        and current_source.session['fresh_until']>=session_origin['fresh_until'],D.REFUSED_AUTH)
                    selected[session_key]=M.SESSION_RECORD.encode(current_source.session)
                require(member_reader.validate_source(current_source) is True,D.REFUSED_RECEIPT)
                keys = {S.Partition(r.binding['run_id'],d,p).key(k):data for (d,p,k),data in selected.items()}
                actual,_ = r.store.get_many(list(keys))
                changed=sorted('/'.join(k) for k,data in selected.items()
                    if (None if actual[S.Partition(r.binding['run_id'],k[0],k[1]).key(k[2])] is None else
                        actual[S.Partition(r.binding['run_id'],k[0],k[1]).key(k[2])].value) != data)
                require(not changed,D.REFUSED_PREDECESSOR,'CPU G/member source changed before import: '
                    + ', '.join(changed[:3]) + (f' (+{len(changed)-3} more)' if len(changed)>3 else ''))
                session = M.SESSION_RECORD.decode(selected['members','0','sess/'+pid])
                sess = actual[S.Partition(r.binding['run_id'],'members').key('sess/'+pid)]
                require(sess is not None and sess.lease == int(session['lease_id']) > 0
                    and r.clock() < session['fresh_until'],D.REFUSED_AUTH)
                cut._participant_fences()
                cut._check_current()
                closing_guards.clear()
                for d,p,k in selected:
                    partition=S.Partition(r.binding['run_id'],d,p)
                    row=actual[partition.key(k)]
                    guard=T.Txn(partition).row(k,row)
                    if row is not None and row.lease:guard.lease(k,row.lease)
                    closing_guards.extend(guard.compares)
                if prepared_bytes is not None:
                    # A stale accepted member/source is a rejected preparation,
                    # before ANY effect dispatch. Do not pin that unvalidated
                    # input in the mutation journal. Once full original source
                    # checks pass, fsync the exact bytes/budget BEFORE T58 can
                    # send its first CAS; unknown/crashed sends keep this file.
                    atomic_write(path,prepared_bytes)
                return True
            copies = H.CommittedCopies(r.store,self.p,dict(v=1,**S.binding_of(r.binding)),r.ro,leader=self.guard,
                verify_source=verify,read_blob=r.sink.required_get,supported_run_versions=(2,))
            def source_authority():
                cut._check_current()
                require(bool(closing_guards),D.REFUSED_RECEIPT)
                return tuple(closing_guards)
            with cut.budget.locked(r._head_lock),member_reader.projection_scope(),r.store.request_deadline(cut.budget.deadline):
                cut._check_current()
                out = copies.cpu_work_batch(raw,source=source,control_key=r.plan.control_service_pubkey,
                    source_authority=source_authority)
            if time.monotonic() >= cut.budget.deadline:
                return T.Outcome(D.UNKNOWN_COMMIT,detail='original CPU batch import budget expired')
            if out.ok:self._retire_completed(pid,pending,out)
            return out
