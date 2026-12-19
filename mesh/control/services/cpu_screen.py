"""Current T2 inputs imported from the real accepted head through T58.

There is no admission timer, ejection default, reputation default or writer in
the consumer. Missing proven history remains unproven. This source does not
upgrade CPU ownership to hardware qualification or open training.
"""
import time

from mesh.control import heads as H, members as M, schema as S, txn as T
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D
from mesh.runtime.join_control_pack import require

KEY = 'cpu-screen-cut'


def verify_cut(raw, *, run, fetch, control_key, schema, source_domain):
    run = S.RUN_OBJECTS.validate(run)
    value = schema.decode(raw)
    require('cpu_ownership' in run and S.binding_of(value) == S.binding_of(run), D.REFUSED_POLICY)
    def blob(cid):
        data = fetch(cid)
        require(type(data) is bytes and ids.cid(data) == cid, D.REFUSED_DIGEST)
        require(len(data) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        return data
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head',blob(value['source_head_cid']),control_key).body_bytes)
    bundle = S.HEAD_BUNDLE.decode(blob(value['bundle_cid']))
    require(S.binding_of(head) == S.binding_of(run) and head['seq'] == value['source_generation']
        and head['head_bundle_cid'] == value['bundle_cid'] and bundle['seq'] == head['seq']
        and bundle['snapshot_cid'] == value['snapshot_cid']
        and bundle['source_vector_cid'] == value['source_vector_cid'],D.REFUSED_BINDING)
    rows = cbor.decode(blob(value['snapshot_cid']))
    S.snapshot_bytes(rows)
    require(len(rows) == bundle['snapshot_count'],D.REFUSED_BINDING)
    sources = cbor.decode(blob(value['source_vector_cid']))
    S.source_vector_bytes(sources)
    partitions = {}
    for row in rows:
        partitions.setdefault((row['domain'], row['partition']), []).append(row)
    require(partitions.keys() <= {(s['domain'], s['partition']) for s in sources}, D.REFUSED_BINDING)
    # snapshot_bytes above verified every row and the global canonical order.
    # Each partition is an ordered subsequence of those same row objects.
    # Check even empty partitions against their actual signed source digest.
    for source in sources:
        selected = partitions.get((source['domain'], source['partition']), [])
        require(ids.sha256(cbor.encode(selected)) == source['digest'], D.REFUSED_DIGEST)
    source = [s for s in sources if (s['domain'],s['partition']) == (source_domain,'0')]
    require(len(source) == 1 and (source[0]['revision'],source[0]['digest']) ==
        (value['source_revision'],value['source_digest']),D.REFUSED_PREDECESSOR)
    require({s['domain'] for s in sources} >= {'members','services','grants','ownership'},D.REFUSED_RECEIPT)
    from mesh.discovery.source_schemas import _validate_snapshot_rows
    route = cbor.decode(blob(run['route_map_cid']))
    from mesh.control.genesis import verify_route_spec
    verify_route_spec(run,route)
    _validate_snapshot_rows(rows,run_object=run,route_spec=route,
        keys={ids.kid(control_key):control_key},control_key=control_key)
    deps = cbor.decode(blob(value['dependencies']))
    S.dependency_vector_bytes(deps)
    require({e['cid'] for e in deps} == {value[k] for k in
        ('source_head_cid','bundle_cid','snapshot_cid','source_vector_cid')},D.REFUSED_RECEIPT)
    for e in deps: blob(e['cid'])
    return value,head,{(r['domain'],r['partition'],r['k']):r['row'] for r in rows}


def verify(raw, *, run, fetch, control_key):
    return verify_cut(raw,run=run,fetch=fetch,control_key=control_key,
        schema=S.CPU_SCREEN_CUT,source_domain='services')


def same_decision_inputs(previous,current):
    """Pure scheduling comparison; every consumer still checks live authority."""
    def selected(rows):
        return {key:raw for key,raw in rows.items()
            if key[2].startswith('fence/') or key[0] in ('members','services','grants') and (
                key[2] in ('lineage','policy','admission-queue/state') or key[2].startswith((
                    'part/','sess/','proven-window/','cpu-work-observation/','cpu-work/',
                    'op/complete.','verification/ejection/','reputation/')))}
    previous,current=selected(previous),selected(current)
    if previous.keys()!=current.keys():return False
    renewed={'heartbeat_seq','fresh_until','progress_observed_at'}
    for key,raw in previous.items():
        if raw==current[key]:continue
        if key[0]!='members' or not key[2].startswith('sess/'):return False
        old,new=M.SESSION_RECORD.decode(raw),M.SESSION_RECORD.decode(current[key])
        if any(new[field]<old[field] for field in renewed):return False
        if {k:v for k,v in old.items() if k not in renewed}!={k:v for k,v in new.items() if k not in renewed}:
            return False
    return True


def unchanged_decisions(runtime,partition):
    """Avoid a NEW T58 job for the same still-fresh authenticated inputs.

    This returns no source/permission. Explicit projection and all pending
    recovery retain their original producer, current R1/lease/fence and CAS
    checks; every later FAA consumer still validates its full current cut.
    """
    from mesh.runtime.committed_reads import ReadBudget
    r=runtime
    end=time.monotonic()+r.ro['limits']['rpc_query_deadline_ms']/1000
    inherited=getattr(getattr(r.store,'_local',None),'deadline',None)
    if inherited is not None:end=min(end,inherited)
    budget=ReadBudget(end,r._stop)
    with r.store.request_deadline(end),cbor.decoding_scope():
        source_keys=[partition.key(KEY),partition.key('source/'+KEY)]
        actual,_=r.store.get_many(source_keys)
        if any(actual[key] is None for key in source_keys):return False
        with budget.locked(r._head_lock):
            accepted=r.current_head()
        bundle=S.HEAD_BUNDLE.decode(r.sink.required_get(accepted.head['head_bundle_cid']))
        current={(row['domain'],row['partition'],row['k']):row['row']
            for row in cbor.decode(r.sink.required_get(bundle['snapshot_cid']))}
        if any(current.get((partition.domain,partition.partition,suffix))!=actual[key].value
                for suffix,key in zip((KEY,'source/'+KEY),source_keys)):return False
        raw=actual[source_keys[0]].value
        source=S.CPU_SCREEN_CUT.decode(raw)
        if source['v']!=2:return False
        if any(r.sink.required_get(source[field]) is None for field in
                ('source_head_cid','bundle_cid','snapshot_cid','source_vector_cid')):return False
        _,head,previous=verify(raw,run=r.ro,fetch=r.sink.required_get,control_key=r.plan.control_service_pubkey)
        if not same_decision_inputs(previous,current):return False
        # Historical source verification needs neither the head lock nor an
        # election. Suppress a new job only for the original, still-current
        # head, source row and cursor, within the same freshness window.
        latest,_=r.store.get_many(source_keys)
        if latest!=actual:return False
        with budget.locked(r._head_lock):
            current_head=r.current_head()
            budget.check()
            return (current_head.head_cid==accepted.head_cid and
                0<=r.clock()-head['time_unix_ms']<r.ro['timing']['T_stale']//2)


class CpuScreenProjection:
    """One bounded source-proj import with original request recovery.

    Preparation is durably retained before mutation. An unresolved operation
    is replayed under its original host clock and deadline. The signed
    screening input stays immutable; v2 preparations independently verify
    and compare the original R1 authority's current session at every CAS.
    Legacy preparations retain their exact original row comparisons.
    """
    def __init__(self,runtime,partition,guard):
        require(partition.domain in ('ownership','services') and partition.partition == '0',D.REFUSED_BINDING)
        if partition.domain == 'services':
            from mesh.runtime.cpu_lifecycle import work_policy
            work_policy(runtime.ro)
        T.require_service(guard,partition,'source-proj')
        self.r,self.p,self.guard = runtime,partition,guard

    def _pending_head(self):
        r = self.r
        # No training evidence exists during cold first-head setup. These
        # hints avoid unnecessary reads. The original T58 guards authorize.
        if not any(r.store.get(self.p.key('cpu-work-batch/'+s['participant_id']+'/1'))[0] is not None
                   for s in r.ro['cpu_execution']['subjects']):
            return None
        accepted = r.current_head()
        old = r.store.get(self.p.key(KEY))[0]
        if old is not None and S.CPU_SCREEN_CUT.decode(old.value)['source_generation'] == accepted.head['seq']:
            return None
        return accepted

    def project(self):
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.committed_reads import CommittedReads
        r = self.r
        member_reader = r._member_projection_reader()
        path = r.sink.directory/('cpu-screen-cut.'+self.p.domain+'.cbor')
        with r._head_lock.priority(), cbor.decoding_scope():
            with r._head_lock:
                if path.exists():
                    return self._project(member_reader, path, None, None)
                accepted = self._pending_head()
                if accepted is None:
                    return None
                deadline = time.monotonic()+r.ro['limits']['rpc_submit_deadline_ms']/1000
            # This constructor rechecks the accepted floor on source reads.
            # Its immutable work must not pin adoption or unrelated rank RPCs.
            cut = CommittedReads(RelayReadKeeper(r),fetch=r.sink.required_get)._cut(
                binding=r.binding, participant_id=r.ro['cpu_ownership']['initial_holder'],
                incarnation=1, deadline=deadline, cancel=r._stop, expected_head=accepted.head_cid)
            prepared = self._prepare_source(cut)
            with cut.budget.locked(r._head_lock):
                # A concurrent projector may have retained an original WAL.
                # Resolve it first. Its deadline and identity take precedence.
                return self._project(member_reader, path, cut, prepared)

    def _prepare_source(self, cut):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        r = self.r
        accepted = cut._check_current()
        cut._participant_fences()
        source = [s for s in cut._sources if (s['domain'],s['partition']) == ('services','0')]
        require(len(source) == 1,D.REFUSED_RECEIPT)
        source = source[0]
        objects = {cut.head_cid:accepted.head_env,
            accepted.head['head_bundle_cid']:cut.blob(accepted.head['head_bundle_cid']),
            cut._bundle['snapshot_cid']:cut.blob(cut._bundle['snapshot_cid']),
            cut._bundle['source_vector_cid']:cut.blob(cut._bundle['source_vector_cid'])}
        labels = ('control-head','head-bundle','snapshot','source-vector')
        deps = S.dependency_vector_bytes(cbor.sorted_iarray([
            dict(cid=cid,record=label) for cid,label in zip(objects,labels)],('cid',)))
        objects[ids.cid(deps)] = deps
        raw = S.CPU_SCREEN_CUT.encode(dict(v=2,**S.binding_of(r.binding),source_generation=accepted.head['seq'],
            source_revision=source['revision'],source_digest=source['digest'],dependencies=ids.cid(deps),
            source_head_cid=cut.head_cid,bundle_cid=accepted.head['head_bundle_cid'],
            snapshot_cid=cut._bundle['snapshot_cid'],source_vector_cid=cut._bundle['source_vector_cid']))
        verify(raw,run=r.ro,fetch=lambda cid:objects.get(cid) or r.sink.required_get(cid),control_key=r.plan.control_service_pubkey)
        # Compare original whole-source rows and explicit absences for
        # each subject. This is source revalidation, not remote CAS.
        selected = {(d,p,k):v for (d,p,k),v in cut._rows.items() if d in ('members','services','grants')
            and (k in ('lineage','policy','admission-queue/state') or k.startswith((
                'part/','sess/','proven-window/','cpu-work-observation/','cpu-work/','op/complete.',
                'verification/ejection/','reputation/')))}
        for subject in r.ro['cpu_execution']['subjects']:
            pid = subject['participant_id']
            for key in ('part/'+pid,'sess/'+pid): selected.setdefault(('members','0',key),None)
            for domain,key in (('services',f'verification/ejection/{pid}/1'),
                ('services',f'reputation/{pid}/1')):
                selected.setdefault((domain,'0',key),None)
            for d in ('members','services','grants','ownership'):
                selected[d,'0',f'fence/{pid}/1'] = None
        src = dict(domain='services',partition='0',lineage_id=r.binding['lineage_id'],
            generation=accepted.head['seq'],revision=source['revision'],decision_digest=source['digest'],dependencies=ids.cid(deps))
        saved = dict(v=2,raw=raw,source=src,selected=[[*k,[] if v is None else [v]] for k,v in sorted(selected.items())],
            deadline=cbor.f64be(cut.budget.deadline),boot=OwnerRpcJournal._boot_identity())
        return saved, objects

    def _project(self, member_reader, path, cut, prepared):
        from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        r = self.r
        saved = None
        prepared_bytes = None
        if path.exists():
            require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2*S.BULK_BYTES,D.REFUSED_LIMIT)
            saved = cbor.decode(path.read_bytes(),max_size=2*S.BULK_BYTES)
            fields = {'raw','source','selected','deadline','boot'}
            require(type(saved) is dict and (set(saved) == fields or
                (set(saved) == fields | {'v'} and type(saved['v']) is int and saved['v'] == 2)),D.REFUSED_BINDING)
            payload = dict(key=KEY,value=saved['raw'],source=saved['source'],**S.binding_of(r.binding))
            out = T.resolve_unknown(r.store,self.p,T.q_key('copy',T.payload_hash(payload).hex()),T.payload_hash(payload),attempts=1)
            if out.ok:
                # A committed outcome can be retired even after its budget.
                path.unlink()
                return out
            require(out.status == D.UNKNOWN_COMMIT,out.status)
            require(saved['boot'] == OwnerRpcJournal._boot_identity()
                and time.monotonic() < cbor.from_f64be(saved['deadline']),D.UNKNOWN_COMMIT)
        if saved is None:
            require(cut is not None and prepared is not None, D.RETRY_UNAVAILABLE, 'screen journal changed before replay')
            cut._check_current()
            if self._pending_head() is None:
                return None
            cut._participant_fences()
            saved, objects = prepared
            for cid, data in objects.items():
                r.sink.put(cid, data)
            # A rejected source preparation has never dispatched an
            # effect. Persist only after ALL current source checks pass,
            # immediately before the first original T58 CAS can run.
            prepared_bytes = cbor.encode(saved)
        value,head,rows = verify(saved['raw'],run=r.ro,fetch=r.sink.required_get,control_key=r.plan.control_service_pubkey)
        # Reconstruct the original guard inventory independently, so removing
        # a retained fence/absence cannot reduce a resumed source check.
        selected = {(d,p,k):v for (d,p,k),v in rows.items() if d in ('members','services','grants')
            and (k in ('lineage','policy','admission-queue/state') or k.startswith((
                'part/','sess/','proven-window/','cpu-work-observation/','cpu-work/','op/complete.',
                'verification/ejection/','reputation/')))}
        for subject in r.ro['cpu_execution']['subjects']:
            pid = subject['participant_id']
            for key in ('part/'+pid,'sess/'+pid): selected.setdefault(('members','0',key),None)
            for key in (f'verification/ejection/{pid}/1',f'reputation/{pid}/1'):
                selected.setdefault(('services','0',key),None)
            for d in ('members','services','grants','ownership'): selected[d,'0',f'fence/{pid}/1'] = None
        require(saved['selected'] == [[*k,[] if v is None else [v]] for k,v in sorted(selected.items())],D.REFUSED_PREDECESSOR)
        closing_guards = []
        def current(payload):
            require(payload == dict(key=KEY,value=saved['raw'],source=saved['source'],**S.binding_of(r.binding)),D.PAYLOAD_FORK)
            current_selected = dict(selected)
            if saved.get('v') == 2:
                # The original signed head still binds every screening and
                # numerical input. Current liveness comes from the original
                # authenticated R1 reader, as it does for a CPU G batch. A
                # heartbeat may renew this SAME numerical/session identity;
                # quorum bytes alone never authenticate that renewal.
                pids = [s['participant_id'] for s in r.ro['cpu_execution']['subjects']
                    if selected['members','0','part/'+s['participant_id']] is not None]
                with member_reader.projection_scope():
                    sources = member_reader.read_sources(pids)
                    require(len(sources) == len(pids),D.REFUSED_RECEIPT)
                    for pid,source in zip(pids,sources,strict=True):
                        original = M.SESSION_RECORD.decode(selected['members','0','sess/'+pid])
                        session = source.session
                        changing = {'heartbeat_seq','fresh_until','progress_observed_at'}
                        require(M.PARTICIPANT_RECORD.encode(source.member) == selected['members','0','part/'+pid]
                            and source.fence is None and session is not None
                            and all(session[k] == v for k,v in original.items() if k not in changing)
                            and all(session[k] >= original[k] for k in changing),D.REFUSED_AUTH)
                        current_selected['members','0','sess/'+pid] = M.SESSION_RECORD.encode(session)
                    require(member_reader.validate_sources(sources) is True,D.REFUSED_RECEIPT)
            keys = {S.Partition(r.binding['run_id'],d,p).key(k):v for (d,p,k),v in current_selected.items()}
            actual,_ = r.store.get_many(list(keys))
            require(all((None if actual[k] is None else actual[k].value) == v for k,v in keys.items()),D.REFUSED_PREDECESSOR)
            for subject in r.ro['cpu_execution']['subjects']:
                pid = subject['participant_id']
                raw = current_selected.get(('members','0','sess/'+pid))
                if selected['members','0','part/'+pid] is None:
                    require(raw is None,D.REFUSED_AUTH)
                    continue
                require(raw is not None,D.REFUSED_AUTH)
                session = M.SESSION_RECORD.decode(raw)
                row = actual[r.members_partition.key('sess/'+pid)]
                require(row is not None and row.lease == int(session['lease_id']) > 0 and r.clock() < session['fresh_until'],D.REFUSED_AUTH)
            closing_guards.clear()
            for d,p,k in current_selected:
                partition = S.Partition(r.binding['run_id'],d,p)
                row = actual[partition.key(k)]
                guard = T.Txn(partition)
                if d == 'grants' and row is not None and k.startswith(('cpu-work/', 'cpu-work-observation/')):
                    # Only these two create-only records are permanent. Retention
                    # can archive and delete the live Complete receipt, so it
                    # takes the ordinary full row guard below.
                    # The quorum read above compared the entire original value.
                    # Etcd cannot change or recreate this immutable G record
                    # without changing its nonzero modification revision.
                    require(row.key == partition.key(k) and row.mod_revision > 0, D.REFUSED_BINDING)
                    guard.mod(k, row.mod_revision)
                else:
                    guard.row(k, row)
                if row is not None and row.lease:guard.lease(k,row.lease)
                closing_guards.extend(guard.compares)
            if prepared_bytes is not None:
                atomic_write(path,prepared_bytes)
            return True
        copies = H.CommittedCopies(r.store,self.p,dict(v=1,**S.binding_of(r.binding)),r.ro,
            leader=self.guard,verify_source=current,read_blob=r.sink.required_get,supported_run_versions=(2,))
        deadline = cbor.from_f64be(saved['deadline'])
        def source_authority():
            require(bool(closing_guards),D.REFUSED_RECEIPT)
            return tuple(closing_guards)
        with r.store.request_deadline(deadline):
            out = copies.cpu_screen_cut(saved['raw'],source=saved['source'],control_key=r.plan.control_service_pubkey,
                source_authority=source_authority)
        if time.monotonic() >= deadline:
            return T.Outcome(D.UNKNOWN_COMMIT)
        if out.ok: path.unlink()
        return out
