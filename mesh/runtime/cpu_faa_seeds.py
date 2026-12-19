"""Signed CPU FAA source for N's original elected T-25 authority.

No packets, productive credit or hardware qualifications are synthesized.
The seed and productive round independently replay the original signed recipe.
Two real durability receipts must precede their respective canonical commits.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import time
import threading

from mesh.control import schema as S, txn as T
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

EMPTY = cbor.encode([])


def export_dependencies(combined, *, run_object, add):
    """Carry actual full initial FAA state to independent accepted-cut readers."""
    L.check(run_object)
    work_sources = None
    if run_object.get('cpu_lifecycle',{}).get('v')==2:
        from mesh.runtime.cpu_faa_closure import WorkSources
        work_sources = WorkSources(combined, run_object)
        from mesh.runtime.cpu_faa_pending import export_dependencies as pending_dependencies
        pending_dependencies(combined,run=run_object,add=add)
    by_cid = {ids.cid(row['row']): row['row'] for row in combined}
    for row in combined:
        if row['domain'] != 'services' or row['k'] not in ('faa/indexer', 'faa/router','faa/indexer/0','faa/router/0'):
            continue
        record = S.FAA_RECORD_V2.decode(row['row'])
        if record['version'] != 0:
            from mesh.runtime.cpu_faa_round import _export_dependencies as trained_dependencies
            require(work_sources is not None, D.REFUSED_POLICY)
            trained_dependencies(combined, record, run=run_object, add=add, work_sources=work_sources)
            continue
        require(S.binding_of(record) == S.binding_of(run_object) and record['version'] == 0,
            D.RETRY_UNAVAILABLE, 'CPU full trained FAA closure requires its canonical producer')
        raw = add(record['state_cid'], 'faa-full-state')
        from mesh.runtime.fleet_proofs import FaaSnapshot
        snapshot = FaaSnapshot(record['name'], raw)
        require((snapshot.run_id, snapshot.lineage_id, snapshot.version) ==
            (run_object['run_id'], run_object['lineage_id'], 0)
            and ids.sha256(raw) == record['state_digest'], D.REFUSED_DIGEST)
        parent_raw = add(record['source_cid'], 'faa-initial-parent', by_cid.get(record['source_cid']))
        parent = S.FAA_INITIAL_PARENT.decode(parent_raw)
        require(S.binding_of(parent) == S.binding_of(run_object) and parent['name'] == record['name']
            and parent['seed_cid'] == record['state_cid'] and parent['seed_digest'] == record['state_digest'],
            D.REFUSED_DIGEST)
        proposal = add(record['proposal_cid'], 'cpu-faa-initial-proposal')
        value = S.CPU_FAA_INITIAL_PROPOSAL.decode(proposal)
        require(S.binding_of(value) == S.binding_of(run_object) and value['name'] == record['name']
            and value['parent_cid'] == record['source_cid'] and value['state_cid'] == record['state_cid']
            and ids.sha256(proposal) == record['proposal_digest']
            and record['accepted_count'] == 0 and record['accepted_set_cid'] == ids.cid(EMPTY)
            and record['accepted_set_digest'] == ids.sha256(EMPTY), D.REFUSED_DIGEST)
        add(ids.cid(EMPTY), 'consumed-vector', EMPTY)
        vector = add(record['dependencies'], 'source-dependency-vector')
        deps = cbor.decode(vector)
        S.dependency_vector_bytes(deps)
        for dep in deps:
            add(dep['cid'], dep['record'])
    if work_sources is not None:
        work_sources.export(add)


class SeedBlobs:
    def __init__(self, runtime): self.runtime = runtime
    def replicate_packet(self,cid,raw):
        source=self.runtime.composition.inputs.faa.canonical_source
        require(source.trained is not None,D.RETRY_UNAVAILABLE)
        return source.trained.replicate_packet(cid,raw)
    def put(self, raw):
        self.runtime.sink.put(ids.cid(raw),raw)
        return ids.cid(raw)
    def read(self, cid):
        raw = self.runtime._publication_blob(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid,D.RETRY_UNAVAILABLE,'original FAA seed blob unavailable')
        return raw


@dataclass(frozen=True)
class CpuSeedGuard:
    source: object
    name: str
    parent: bytes
    source_rows: tuple

    @property
    def inputs(self):
        return SimpleNamespace(parent_bytes=self.parent,evidence_bytes=EMPTY,filtered_set_bytes=EMPTY)
    def read_keys(self): return tuple(k for k,_ in self.source_rows)
    def identity(self):
        return dict(v=1,kind='cpu-faa-seed',name=self.name,parent=self.parent,
            sources=[dict(key=k,absent=True) if row is None else dict(key=k,value=row.value,
                revision=row.mod_revision,lease=row.lease,version=row.version) for k,row in self.source_rows])
    def conjoin(self, tx, reads, *, run_object, name, record, raw, verifier_digest):
        require(type(self.source) is CpuFaaSeeds and name == self.name
            and S.RUN_OBJECTS.encode(run_object) == self.source.ownership.raw,D.REFUSED_POLICY)
        require(record['version'] == 0 and record['term'] == 1 and verifier_digest is None,D.REFUSED_POLICY)
        for key,row in self.source_rows:
            require(reads.get(key) == row,D.REFUSED_PREDECESSOR,'original CPU FAA seed source changed')
            tx.row(key,row)
        self.source.authorize(tx,reads)
        bundle = self.source.bundle(name,reads=reads)
        require(raw == L.faa_seed(run_object,name,self.source.blobs.read),D.REFUSED_DIGEST,
            'CPU FAA full numerical state differs from independent original recipe replay')
        require(bundle['parent'] == self.parent == reads.get('faa-seed/'+name).value
            and bundle['raw'] == raw and bundle['record'] == record,D.REFUSED_DIGEST,
            'full CPU FAA seed differs from signed original recipe')
        # Preserve the existing disabled-policy conjunct: verifier absence is
        # explicitly read and pinned, never a fabricated hardware certificate.
        return T.candidate_effect(tx,reads,run_object=run_object,
            candidate=dict(state_digest=ids.sha256(raw),rank_digests=[ids.sha256(raw)]),
            kind='faa',object_id=name,term=1,sequence=0,parent_key='faa-seed/'+name,
            verifier_key='verifier/faa/'+name)


class CpuFaaSeeds:
    def __init__(self,runtime,ownership):
        from mesh.control.services.cpu_ownership import CpuOwnership
        L.check(runtime.ro)
        require(type(ownership) is CpuOwnership and ownership.raw == S.RUN_OBJECTS.encode(runtime.ro),D.REFUSED_POLICY)
        self.runtime,self.ownership = runtime,ownership
        self.blobs = SeedBlobs(runtime)
        self.seeds = {name:L.faa_seed(runtime.ro,name,runtime.sink.required_get) for name in ('indexer','router')}
        self.rounds = None
        self.trained = None
        if runtime.ro['cpu_lifecycle'] == L.POLICY:
            from mesh.runtime.cpu_faa_admission import CpuFaaAdmission
            self.trained = CpuFaaAdmission(self)
            from mesh.runtime.cpu_faa_round import CpuFaaRounds
            self.rounds = CpuFaaRounds(self)
        self._proposals = {}
        # Each independent kernel owns its proposal and retirement. Keep
        # same-name operations atomic without charging one kernel for the
        # other's complete source/numerical preparation.
        self._preparation_locks = {name:threading.RLock() for name in self.seeds}

    def keys(self,name):
        return ('lineage','policy','genesis','route','faa-seed/'+name,'verifier/faa/'+name,
            *self.ownership.keys(self.runtime.ro['cpu_ownership']['initial_holder'],1))

    def authorize(self,tx,reads):
        run = self.runtime.ro
        genesis = reads.decoded('genesis',S.GENESIS_INSTALL)
        route = reads.decoded('route',S.ROUTE_RECORD)
        require(genesis is not None and route is not None and genesis['state'] == 'COMPLETE'
            and S.binding_of(genesis) == S.binding_of(run)
            and genesis['run_object_cid'] == route['run_object_cid'] == ids.cid(self.ownership.policy.signed)
            and route['enabled'] and route['route_generation'] == run['route_generation'],D.REFUSED_POLICY)
        tx.row('genesis',reads.get('genesis')).enabled(reads.get('route'))
        self.ownership.authorize(tx,reads,run,run['cpu_ownership']['initial_holder'],1,now_ms=self.runtime.clock())

    def bundle(self,name,*,reads=None):
        require(name in self.seeds,D.REFUSED_BINDING)
        r,run = self.runtime,self.runtime.ro
        if reads is None:reads = T.read(r.store,r.services_partition,self.keys(name))
        self.authorize(T.Txn(reads.partition),reads)
        genesis = reads.decoded('genesis',S.GENESIS_INSTALL)
        dependencies = S.dependency_vector_bytes(cbor.sorted_iarray([
            dict(cid=ids.cid(self.ownership.policy.signed),record='run-object'),
            dict(cid=run['model']['recipe_cid'],record='training-recipe')],('cid',)))
        raw = self.seeds[name]
        parent = S.FAA_INITIAL_PARENT.encode(dict(v=2,**S.binding_of(run),name=name,term=1,version=0,
            seed_cid=ids.cid(raw),seed_digest=ids.sha256(raw),run_object_cid=ids.cid(self.ownership.policy.signed),
            source_generation=genesis['term'],source_revision=reads.get('genesis').mod_revision,
            dependencies=self.blobs.put(dependencies)))
        proposal = cbor.encode(dict(v=1,**S.binding_of(run),name=name,version=0,
            parent_cid=ids.cid(parent),state_cid=ids.cid(raw),accepted_set_cid=ids.cid(EMPTY)))
        record = dict(v=2,**S.binding_of(run),name=name,term=1,version=0,round=0,
            cohort_digest=ids.sha256(cbor.encode(dict(accepted=[],excluded=[]))),
            proposal_cid=self.blobs.put(proposal),proposal_digest=ids.sha256(proposal),
            source_cid=self.blobs.put(parent),dependencies=self.blobs.put(dependencies),
            state_cid=self.blobs.put(raw),state_digest=ids.sha256(raw),
            accepted_set_cid=self.blobs.put(EMPTY),accepted_set_digest=ids.sha256(EMPTY),accepted_count=0,
            settlement='canonical')
        S.FAA_RECORD_V2.validate(record)
        metadata = S.FAA_STATE_METADATA.encode({f.name:record[f.name] if f.name != 'v' else 2
            for f in S.FAA_STATE_METADATA.fields})
        require(r.control_seed is not None,D.RETRY_UNAVAILABLE,'certified FAA service signer unavailable')
        signed = envelope.sign('faa-state',metadata,r.control_seed)
        self.blobs.put(signed)
        return dict(raw=raw,parent=parent,record=record,metadata=signed)

    def preparation(self,name,*,deadline=None):
        """A read-only preparation needs a live original T-07 lease horizon.

        The signed seed bytes outlive their authorization. In particular, a
        metadata query cannot authorize uploads after its AuthKey disappears.
        Never renew here: the elected member projector owns that effect.
        Actual uploads/imports still independently run authorize/bundle.
        """
        r,run=self.runtime,self.runtime.ro
        while True:
            if deadline is not None:require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
            reads=T.read(r.store,r.services_partition,self.keys(name))
            result=self.bundle(name,reads=reads)
            pid=run['cpu_ownership']['initial_holder']
            auth=reads.get(S.rest('auth',pid,1))
            horizon=(run['limits']['rpc_submit_deadline_ms']+run['timing']['max_skew'])/1000+1
            require(r.store.lease_ttl(auth.lease)>horizon,D.RETRY_UNAVAILABLE,
                'original CPU FAA preparation authorization is closing')
            current=T.read(r.store,r.services_partition,self.keys(name))
            if current.rows!=reads.rows:
                # This pure query has prepared no receipt or effect. Repeat
                # the complete source/authorization proof in its ORIGINAL
                # RPC budget; never carry permission across the changed cut.
                require(deadline is not None,D.REFUSED_PREDECESSOR,
                    'original CPU FAA preparation source changed')
                continue
            self.authorize(T.Txn(r.services_partition),current)
            if deadline is not None:require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
            return result

    def verify_state(self,signed,*,deadline=None,source_revision=None):
        require(deadline is not None and time.monotonic() < deadline,D.REFUSED_DEADLINE)
        # An admitted sender is not the certified FAA producer. Refuse a
        # corrupt producer signature before building/replaying its candidate;
        # the original current source and certified-CRL verifier still follow.
        body = S.FAA_STATE_METADATA.decode(envelope.verify('faa-state',signed,
            self.runtime.plan.control_service_pubkey).body_bytes)
        if source_revision is not None:
            require(type(source_revision) is int and source_revision>0 and body['version']==1,D.REFUSED_BINDING)
            L.work_policy(self.runtime.ro)
        if body['version'] == 1:
            require(self.rounds is not None,D.REFUSED_POLICY)
            current=self.runtime.store.get(self.runtime.services_partition.key('faa/'+body['name']))[0]
            require(current is not None,D.REFUSED_PREDECESSOR)
            record=S.FAA_RECORD_V2.decode(current.value)
            if record['version'] == 0:
                if source_revision is not None:
                    from mesh.runtime.cpu_faa_candidate import verify_original
                    return verify_original(self,signed,source_revision=source_revision,deadline=deadline)
                expected=self.rounds.bundle(body['name'],deadline=deadline)
            else:
                require(record['version'] == 1 and all(body[k] == record[k] for k in body if k != 'v'),D.REFUSED_BINDING)
                expected=dict(raw=self.blobs.read(record['state_cid']),metadata=signed)
            require(signed == expected['metadata'],D.REFUSED_BINDING)
            return self.runtime.trust.verify_faa_state(signed,elected_signer_kid=ids.kid(self.runtime.plan.control_service_pubkey),
                expected=body,state=expected['raw'],bulk_cap=S.BULK_BYTES)
        expected = self.bundle(body['name'])
        require(signed == expected['metadata'],D.REFUSED_BINDING,'FAA metadata differs from original CPU seed')
        return self.runtime.trust.verify_faa_state(signed,elected_signer_kid=ids.kid(self.runtime.plan.control_service_pubkey),
            expected=body,state=expected['raw'],bulk_cap=S.BULK_BYTES)

    def state_metadata(self,current,*,deadline=None):
        record = current.record
        if record['version'] == 1:
            require(self.rounds is not None and ids.cid(current.blob) == record['state_cid']
                and ids.sha256(current.blob) == record['state_digest'],D.REFUSED_DIGEST)
            metadata=S.FAA_STATE_METADATA.encode({f.name:record[f.name] if f.name != 'v' else 2
                for f in S.FAA_STATE_METADATA.fields})
            return envelope.sign('faa-state',metadata,self.runtime.control_seed)
        expected = self.bundle(record['name'])
        require(record == expected['record'] and current.blob == expected['raw'],D.REFUSED_PREDECESSOR)
        return expected['metadata']

    def admission_keys(self,request):
        require(self.trained is not None,D.RETRY_UNAVAILABLE)
        return self.trained.admission_keys(request)
    def base_key(self,request):
        require(self.trained is not None,D.RETRY_UNAVAILABLE)
        return self.trained.base_key(request)
    def admission_conjoin(self,tx,reads,request):
        require(self.trained is not None,D.RETRY_UNAVAILABLE)
        self.trained.conjoin_admission(tx,reads,request)
    def pending(self,reads,successor):
        require(self.trained is not None,D.RETRY_UNAVAILABLE)
        return self.trained.pending(reads,successor)

    def _pending(self,name,reads,successor):
        require(not successor,D.REFUSED_STATE)
        old = reads.decoded('faa-pending/'+name,S.FAA_PENDING_V2)
        return S.FAA_PENDING_V2.encode(dict(v=2,**S.binding_of(self.runtime.ro),name=name,
            term=1 if old is None else old['term']+1,entries_cid=self.blobs.put(EMPTY),
            entries_digest=ids.sha256(EMPTY),count=0,
            source_cid=self.blobs.put(EMPTY),dependencies=self.blobs.put(EMPTY)))

    def prepare(self,authority):
        from mesh.runtime.committed_reads import ReadBudget
        r=self.runtime
        require(authority.name in self._preparation_locks,D.REFUSED_BINDING)
        end=time.monotonic()+min(r.ro['limits']['rpc_query_deadline_ms'],
            r.ro['limits']['rpc_submit_deadline_ms'])/1000
        inherited=getattr(getattr(r.store,'_local',None),'deadline',None)
        if inherited is not None:end=min(end,inherited)
        caller=getattr(getattr(r.store,'_local',None),'cancelled',None)
        budget=ReadBudget(end,SimpleNamespace(is_set=lambda:r._stop.is_set()
            or caller is not None and caller.is_set()))
        with r.store.request_deadline(end),budget.locked(self._preparation_locks[authority.name]):
            current=self.runtime.store.get(authority.p.key(authority.fk))[0]
            if current is not None:
                require(self.rounds is not None,D.RETRY_UNAVAILABLE)
                result=self.rounds.prepare(authority)
            else:result=self._prepare(authority)
            budget.check()
            return result

    def discard_unsubmitted_round(self, authority, proposal):
        """Release a stale first T25 preparation inside its original builder."""
        from mesh.runtime.cpu_faa_round import CpuFaaRoundGuard

        # The original T25 builder holds the effect lock. Never delay its
        # refusal behind another preparer. The old object remains pinned
        # and the next original reconciliation checks its lifetime again.
        lock = self._preparation_locks[authority.name]
        if not lock.acquire(blocking=False):
            return
        try:
            require(authority.canonical_source is self and type(proposal.proof) is CpuFaaRoundGuard
                and proposal.proof.source is self and proposal.proof.name == authority.name,
                D.REFUSED_BINDING)
            if (authority._pending_effect is None and time.monotonic() < proposal.deadline
                    and self.rounds.proposals.get(authority.name) is proposal):
                del self.rounds.proposals[authority.name]
        finally:
            lock.release()

    def rejected_preparation(self,authority,proposal,outcome):
        """Finish a definitely uncommitted preparation; never retry its budget.

        T.commit's compare-failed result includes a linearizable receipt
        absence after the failed CAS. Only that original N result permits a
        new preparation. Unavailable/unknown results retain the exact object;
        their original effect must be resolved by N before another decision.
        """
        from mesh.runtime.cpu_faa_round import CpuFaaRoundGuard
        with authority._effect_lock,self._preparation_locks[authority.name]:
            require(authority.canonical_source is self and type(proposal.proof) in (CpuSeedGuard,CpuFaaRoundGuard)
                and proposal.proof.source is self and proposal.proof.name == authority.name,
                D.REFUSED_BINDING)
            if type(proposal.proof) is CpuFaaRoundGuard:
                require(self.rounds is not None,D.REFUSED_BINDING)
                proposals=self.rounds.proposals
            else:proposals=self._proposals
            if (type(outcome) is T.Outcome and outcome.status == D.REFUSED_PREDECESSOR
                    and outcome.detail == 'compare failed' and authority._pending_effect is None):
                require(proposals.get(authority.name) is proposal,D.PAYLOAD_FORK)
                del proposals[authority.name]

    def _prepare(self,authority):
        from mesh.runtime.fleet_faa import PreparedFaaCommit
        name = authority.name
        if name in self._proposals:return self._proposals[name]
        reads = T.read(authority.store,authority.p,[*self.keys(name),authority.fk,authority.ik])
        require(reads.get(authority.fk) is None,D.REFUSED_PREDECESSOR)
        bundle = self.bundle(name,reads=reads)
        require(reads.get('faa-seed/'+name) is not None
            and reads.get('faa-seed/'+name).value == bundle['parent'],D.RETRY_UNAVAILABLE,
            'original two-copy FAA seed import unavailable')
        record = bundle['record']
        outcome = {f.name:record[f.name] for f in S.FAA_OUTCOME_V2.fields if f.name in record}
        outcome.update(excluded_set_cid=self.blobs.put(EMPTY),excluded_set_digest=ids.sha256(EMPTY),excluded_count=0)
        pending = self._pending(name,reads,())
        source_rows = tuple((key,reads.get(key)) for key in (*self.keys(name),authority.ik))
        proof = CpuSeedGuard(self,name,bundle['parent'],source_rows)
        proposal = PreparedFaaCommit(bundle['raw'],S.FAA_RECORD_V2.encode(record),S.FAA_OUTCOME_V2.encode(outcome),
            pending,bundle['metadata'],(),(),source_rows,proof,
            time.monotonic()+self.runtime.ro['limits']['rpc_submit_deadline_ms']/1000)
        self._proposals[name] = proposal
        return proposal

    def import_receipts(self,authority,metadata,signed,*,deadline):
        from mesh.runtime.indexer_faa_authority import _verify_receipts
        name = authority.name
        self.verify_state(metadata,deadline=deadline)
        bundle = self.bundle(name)
        require(metadata == bundle['metadata'],D.REFUSED_DIGEST)
        rs = E.RECEIPT_SET.encode(E.faa_receipt_set(authority.binding,metadata,signed))
        receipt_key,parent_key = f'receipt/faa/{name}/0','faa-seed/'+name
        copies = [S.rest('relay-copy',peer) for peer in E.RECEIPT_SET.decode(rs)['replica_ids']]
        q = T.q_key('faa-seed-import',name,ids.sha256(metadata))
        phash = T.payload_hash(dict(metadata=metadata,receipt_set=rs,parent=bundle['parent']))
        replay = S.rest('replay','index','faa-seed-import.'+name)
        keys = [*self.keys(name),receipt_key,replay,*copies]
        def build(reads):
            require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            tx = authority._base_tx(reads)
            self.authorize(tx,reads)
            require(reads.get(parent_key) is None and reads.get(receipt_key) is None,D.REFUSED_PREDECESSOR)
            class WithReceipt:
                def get(self,key):return SimpleNamespace(value=rs) if key == receipt_key else reads.get(key)
            _verify_receipts(WithReceipt(),name=name,version=0,record=bundle['record'],binding=authority.binding,
                read_blob=self.blobs.read,raw=bundle['raw'])
            for key in copies:tx.row(key,reads.get(key))
            tx.absent(parent_key).absent(receipt_key).put(parent_key,bundle['parent']).put(receipt_key,rs)
            tx.charge_replay('faa-seed-import.'+name,reads.get(replay),
                live_window=self.runtime.ro['replay_window_keys'],source_lineage=authority.binding['lineage_id'])
            tx.receipt(q,phash,'OK',dict(v=1,**authority.binding))
            return tx
        return authority._commit(q,phash,keys,build)
