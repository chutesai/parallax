"""Durable native training T58 producer on the ordinary relay source sweep."""
from dataclasses import dataclass
import time

from mesh.control import heads as H, members as M, schema as S, txn as T
from mesh.control import native_training_source as N
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass
class _PinnedSource:
    """Original signed rows verified by N.verify, never a fabricated cut."""
    _rows: dict
    _sources: list
    binding: dict
    budget: ReadBudget

    def _source(self, domain, partition):
        sources = [s for s in self._sources if (s['domain'],s['partition'],s['lineage_id']) ==
            (domain,partition,self.binding['lineage_id'])]
        require(len(sources) == 1 and sources[0]['revision'] > 0,D.REFUSED_RECEIPT)
        return sources[0]


class NativeTrainingProjection:
    def __init__(self, runtime, partition, guard):
        require(N.destination(runtime.ro, partition.domain) and
            partition.partition == '0', D.REFUSED_POLICY)
        T.require_service(guard,partition,'source-proj')
        self.r,self.p,self.guard = runtime,partition,guard

    def path(self, pid, inc, sequence):
        require(ids.is_hex64(pid) and type(inc) is int and inc > 0 and
            type(sequence) is int and 0 < sequence <= self.r.ro['replay_window_keys'], D.REFUSED_BINDING)
        return self.r.sink.directory/('native-training-source.'+self.p.domain+'.'+pid+'.'+str(inc)+'.'+str(sequence)+'.cbor')

    def _complete(self, path, saved, out):
        value = N.SOURCE.decode(saved['raw'])
        key = N.key_for(value['participant_id'],value['incarnation'],value['sequence'])
        payload = dict(key=key,value=saved['raw'],source=saved['source'],**S.binding_of(self.r.ro))
        phash = T.payload_hash(payload)
        receipt = S.OPERATION_RECEIPT.validate(out.receipt)
        require(out.ok and receipt['q'] == T.q_key('copy',phash.hex()) and receipt['payload_hash'] == phash and
            S.binding_of(receipt) == S.binding_of(self.r.ro) and receipt['result'] == 'OK' and
            {key,'source/'+key} <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
            T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
        with self.r.store.request_deadline(time.monotonic()+self.r.ro['limits']['rpc_query_deadline_ms']/1000):
            rows,_ = self.r.store.get_many([self.p.key(key),self.p.key('source/'+key)])
        require(rows[self.p.key(key)] is not None and rows[self.p.key(key)].value == saved['raw'] and
            rows[self.p.key('source/'+key)] is not None, D.REFUSED_RECEIPT)
        N.cursor_matches(M.PROJECTION_CURSOR.decode(rows[self.p.key('source/'+key)].value),value,self.r.ro)
        from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
        raw = cbor.encode(saved)
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == raw, D.PAYLOAD_FORK)
        completed = path.with_suffix('.complete.cbor')
        if completed.exists():
            require(completed.is_file() and not completed.is_symlink() and
                completed.stat().st_size <= S.BULK_BYTES,D.REFUSED_LIMIT)
            require(completed.read_bytes() == raw,D.PAYLOAD_FORK)
        else:atomic_write(completed,raw)
        path.unlink()
        import os
        fd = os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)

    def project(self, pid, inc, sequence):
        from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        from mesh.data.native_training import key_for
        r,path = self.r,self.path(pid,inc,sequence)
        key = N.key_for(pid,inc,sequence)
        # Only checkpoint fragments named by the authenticated source may
        # come from the publication disk. Control documents stay in the sink.
        def checkpoint_part(cid):
            return r._publication_blob(cid)
        saved = None
        if path.exists():
            require(not path.is_symlink() and path.is_file() and path.stat().st_size <= S.BULK_BYTES,D.REFUSED_LIMIT)
            saved = cbor.decode(path.read_bytes())
            require(type(saved) is dict and set(saved) == {'v','raw','source','boot','deadline'} and
                type(saved['v']) is int and saved['v'] == 1, D.REFUSED_BINDING)
            value,_,_,_,_ = N.verify(saved['raw'],run=r.ro,fetch=r.sink.required_get,
                control_key=r.plan.control_service_pubkey, read_checkpoint=checkpoint_part)
            require(key == N.key_for(value['participant_id'],value['incarnation'],value['sequence']),D.REFUSED_BINDING)
            payload = dict(key=key,value=saved['raw'],source=saved['source'],**S.binding_of(r.ro))
            phash = T.payload_hash(payload)
            out = T.resolve_unknown(r.store,self.p,T.q_key('copy',phash.hex()),phash,attempts=1)
            if out.ok:
                self._complete(path,saved,out)
                return out
            require(out.status == D.UNKNOWN_COMMIT,out.status)
            require(saved['boot'] == OwnerRpcJournal._boot_identity() and
                time.monotonic() < cbor.from_f64be(saved['deadline']),D.UNKNOWN_COMMIT)
        elif r.store.get(self.p.key(key))[0] is not None:
            return None
        elif r.store.get(S.Partition(r.ro['run_id'],'grants').key(key_for(pid,inc,sequence)))[0] is None:
            return None  # A scheduling hint only; the actual read stays signed.
        end = cbor.from_f64be(saved['deadline']) if saved else (
            time.monotonic()+r.ro['limits']['rpc_query_deadline_ms']/1000)
        budget = ReadBudget(end,getattr(r,'_stop',None))
        with budget.locked(r._head_lock),r.store.request_deadline(end):
            from mesh.control.services.native_execution import for_runtime
            execution = for_runtime(r,r.composition.owner_policy)
            if saved is None:
                cut = execution.reads._cut(
                    binding=r.binding,participant_id=pid,incarnation=inc,deadline=end,cancel=budget.cancel)
                require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(r.ro),D.REFUSED_POLICY)
                original = cut._rows.get(('grants','0',key_for(pid,inc,sequence)))
                if original is None:return None
                proof = cut._source('grants','0')
                objects = {cut.head_cid:cut.keeper.current().head_env,
                    cut._head['head_bundle_cid']:cut.blob(cut._head['head_bundle_cid']),
                    cut._bundle['snapshot_cid']:cut.blob(cut._bundle['snapshot_cid']),
                    cut._bundle['source_vector_cid']:cut.blob(cut._bundle['source_vector_cid']),
                    ids.cid(original):original}
                value = dict(v=1,**S.binding_of(r.ro),participant_id=pid,incarnation=inc,sequence=sequence,
                    source_generation=sequence,source_revision=proof['revision'],source_digest=proof['digest'],
                    source_head_cid=cut.head_cid,bundle_cid=cut._head['head_bundle_cid'],
                    snapshot_cid=cut._bundle['snapshot_cid'],source_vector_cid=cut._bundle['source_vector_cid'],
                    training_cid=ids.cid(original),dependencies=ids.cid(cbor.encode([])))
                deps = N.dependencies(value)
                value['dependencies'] = ids.cid(deps)
                objects[ids.cid(deps)] = deps
                for cid,raw in objects.items():r.sink.put(cid,raw)
                raw = N.SOURCE.encode(value)
                saved = dict(v=1,raw=raw,source=dict(domain='grants',partition='0',lineage_id=r.ro['lineage_id'],
                    generation=sequence,revision=proof['revision'],decision_digest=proof['digest'],dependencies=ids.cid(deps)),
                    boot=OwnerRpcJournal._boot_identity(),deadline=cbor.f64be(end))
                cut._participant_fences();cut._check_current()
            value,head,snapshot,sources,_ = N.verify(saved['raw'],run=r.ro,fetch=r.sink.required_get,
                control_key=r.plan.control_service_pubkey, read_checkpoint=checkpoint_part, boundary=budget.check)
            require(value['participant_id'] == pid and value['incarnation'] == inc and
                value['sequence'] == sequence,D.REFUSED_BINDING)
            rows = {(e['domain'],e['partition'],e['k']):e['row'] for e in snapshot}
            from mesh.control import native_replay_job as J
            from mesh.control.native_checkpoint_source import source
            original,_ = source({k:v for (d,p,k),v in rows.items() if (d,p) == ('grants','0')},r.ro,
                participant_id=pid,incarnation=inc,sequence=sequence)
            job = J.job(envelope.open_envelope(cbor.decode(original['request'])['job'])['_body'],r.ro)
            guards = []
            original_guards = None
            pinned = _PinnedSource(rows,sources,S.binding_of(r.ro),budget)
            def current(payload):
                nonlocal original_guards
                require(payload == dict(key=key,value=saved['raw'],source=saved['source'],**S.binding_of(r.ro)),D.PAYLOAD_FORK)
                require(r.clock() >= head['time_unix_ms'] and r.clock()-head['time_unix_ms'] <= r.ro['timing']['T_stale'],D.HEAD_STALE)
                # Reuse the bounded signed source clocks: every protected
                # original row is checked at one quorum revision, and ANY
                # intervening mutation (including same-byte ABA) fails CAS.
                from mesh.control.native_source_clock import conjoin
                tx = T.Txn(self.p)
                conjoin(tx,r,pinned)
                # Use precisely native G's current certified capability/Join
                # reader and physical head/lease/fence predicates. A newer
                # heartbeat needs its own accepted cut; quorum bytes cannot
                # authenticate a renewal on their own.
                from mesh.runtime.native_replay_jobs import _qualify
                from mesh.runtime.native_training_reads import read_rows
                first = execution.reads._cut(binding=r.binding,participant_id=pid,incarnation=inc,
                    deadline=end,cancel=budget.cancel)
                revision = r.store.revision()
                execution._head(tx,first,revision)
                context = cbor.decode(original['request'])
                for subject,incarnation,certificate in ((pid,inc,context['join_certificate']),
                        (job['worker_pid'],job['worker_inc'],context['worker_join_certificate'])):
                    live = first if subject == pid else CommittedReadCut(first.keeper,binding=first.binding,
                        participant_id=subject,incarnation=incarnation,budget=budget,cache=first.cache,fetch=first._fetch)
                    require(live.head_cid == first.head_cid and S.RUN_OBJECTS.encode(live._run) ==
                        S.RUN_OBJECTS.encode(r.ro),D.HEAD_BELOW_FLOOR)
                    member,_,assessment = _qualify(live,certificate)
                    require(M.PARTICIPANT_RECORD.encode(member) == rows.get(('members','0','part/'+subject)),
                        D.REFUSED_PREDECESSOR)
                    certificate_now,home,joins = execution._join(live,revision)
                    require(certificate_now == certificate,D.REFUSED_RECEIPT)
                    execution._pin(tx,joins,home)
                    records = [(S.Partition(r.ro['run_id'], d, p), name, expected)
                               for d, p, name, expected in assessment.sources.records]
                    fences = [(S.Partition(r.ro['run_id'], f.domain, f.partition),
                               S.rest('fence', subject, incarnation)) for f in assessment.sources.fence_absences]
                    physical = read_rows(r.store, [home.key(name) for home, name, _ in records] +
                                         [home.key(name) for home, name in fences],
                                         revision=revision, budget=budget)
                    for home,name,expected in records:
                        actual = physical[home.key(name)]
                        require(actual is not None and actual.value == expected.raw,D.REFUSED_PREDECESSOR,
                            'native training capability source changed: '+home.label+'/'+name)
                        execution._pin(tx,{name:actual},home)
                        if home.domain == 'members' and name == 'sess/'+subject:
                            session = M.SESSION_RECORD.decode(actual.value)
                            require(actual.lease > 0 and str(actual.lease) == session['lease_id'] and
                                session['fresh_until'] > r.clock() and session['training_entitled'],D.REFUSED_AUTH)
                            tx.compares.extend(T.Txn(home).lease(name,actual.lease).compares)
                    for home,name in fences:
                        actual = physical[home.key(name)]
                        require(actual is None,D.REFUSED_AUTH)
                        execution._pin(tx,{name:None},home)
                    live._participant_fences();live._check_current()
                budget.check()
                guards[:] = list(dict.fromkeys(tx.compares))
                require(original_guards is None or original_guards == tuple(guards),D.REFUSED_PREDECESSOR,
                    'original native training source changed during copy CAS')
                if original_guards is None:original_guards = tuple(guards)
                if not path.exists():atomic_write(path,cbor.encode(saved))
                require(not path.is_symlink() and path.read_bytes() == cbor.encode(saved),D.PAYLOAD_FORK)
                return True
            copies = H.CommittedCopies(r.store,self.p,dict(v=1,**S.binding_of(r.ro)),r.ro,leader=self.guard,
                verify_source=current,read_blob=r.sink.required_get,supported_run_versions=(2,))
            out = N.import_source(copies,saved['raw'],source=saved['source'],control_key=r.plan.control_service_pubkey,
                read_checkpoint=checkpoint_part, boundary=budget.check,
                source_authority=lambda:tuple(guards))
            if out.ok:self._complete(path,saved,out)
            return out


def project(runtime, partition, guard):
    """Only accepted productive records schedule work; pure hints authorize none."""
    require(N.enabled(runtime.ro),D.REFUSED_POLICY)
    producer = NativeTrainingProjection(runtime,partition,guard)
    pending = sorted(runtime.sink.directory.glob('native-training-source.'+partition.domain+'.*.cbor'))
    pending = [p for p in pending if not p.name.endswith('.complete.cbor')]
    require(len(pending) <= runtime.ro['replay_window_keys'],D.REFUSED_LIMIT)
    blocked,attempted = set(),set()
    # Resolve retained original requests before inspecting any new head. An
    # expired request or a new host boot can still have a committed receipt.
    for path in pending:
        require(not path.is_symlink() and path.is_file() and path.stat().st_size <= S.BULK_BYTES,D.REFUSED_LIMIT)
        saved = cbor.decode(path.read_bytes())
        value = N.SOURCE.decode(saved['raw'])
        subject = value['participant_id'],value['incarnation']
        identity = (*subject,value['sequence'])
        require(path == producer.path(*identity),D.REFUSED_BINDING)
        attempted.add(identity)
        try:
            out = producer.project(*identity)
            require(out is not None and out.ok,D.UNKNOWN_COMMIT if out is None else out.status)
        except (DynError,T.Refuse) as exc:
            blocked.add(subject)
            runtime.composition.projection_refusals[partition.label,path.name] = (exc.status.name,str(exc))
    accepted = runtime.current_head()
    bundle = S.HEAD_BUNDLE.decode(runtime.sink.required_get(accepted.head['head_bundle_cid']))
    snapshot = cbor.decode(runtime.sink.required_get(bundle['snapshot_cid']))
    for row in snapshot:
        if (row['domain'],row['partition']) != ('grants','0') or not row['k'].startswith('native-training/'):
            continue
        record = cbor.decode(row['row'])
        identity = record['participant_id'],record['incarnation'],record['sequence']
        if identity in attempted or identity[:2] in blocked:continue
        try:
            out = producer.project(*identity)
            if out is not None:require(out.ok,out.status,out.detail)
        except (DynError,T.Refuse) as exc:
            runtime.composition.projection_refusals[partition.label,row['k']] = (exc.status.name,str(exc))
