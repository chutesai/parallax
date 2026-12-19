"""The elected N producer for the signed first productive CPU FAA round.

N keeps the original T24 admissions, T2/T5 terminal weights, full original
Muon/Adam replay, physical r=2 candidate receipts and its original T25 CAS.
No local availability check creates proven history or a canonical version.
"""
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace
import time
import threading

from mesh.control import schema as S,txn as T
from mesh.runtime import cpu_faa_work as W,cpu_faa_packets as F,cpu_lifecycle as L
from mesh.runtime.cpu_faa_apply import apply,vector
from mesh.runtime.cpu_faa_screen import CpuFaaScreenSource
from mesh.runtime.async_canonical_faa import FaaAsyncAdmission,canonical_async_set
from mesh.runtime.fleet_screen import AuthenticatedContribution,FleetScreen
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D

EMPTY=cbor.encode([])


@dataclass(frozen=True)
class CpuFaaRoundGuard:
    source: object
    name: str
    parent: bytes
    evidence: bytes
    filtered: bytes
    aggregation: bytes
    source_rows: tuple
    acceptances: tuple
    canonical: object

    @property
    def inputs(self):return SimpleNamespace(parent_bytes=self.parent,evidence_bytes=self.evidence,
        filtered_set_bytes=self.filtered)
    @property
    def source_keys(self):return tuple(k for k,_ in self.source_rows)
    def read_keys(self):return self.source_keys
    def identity(self):
        return dict(v=1,kind='cpu-faa-round',name=self.name,parent=self.parent,
            evidence=self.evidence,filtered=self.filtered,aggregation=self.aggregation,
            sources=[dict(key=k,absent=True) if row is None else dict(key=k,value=row.value,
                revision=row.mod_revision,lease=row.lease,version=row.version) for k,row in self.source_rows])

    def conjoin(self,tx,reads,*,run_object,name,record,raw,verifier_digest):
        from mesh.runtime.cpu_faa_seeds import CpuFaaSeeds
        require(type(self.source) is CpuFaaSeeds and self.source.rounds is not None
            and name == self.name and S.RUN_OBJECTS.encode(run_object) == self.source.ownership.raw
            and verifier_digest is None,D.REFUSED_POLICY)
        L.work_policy(run_object)
        require(record['version'] == 1 and record['base'] == 0 and record['term'] == 2,D.REFUSED_PREDECESSOR)
        for key,row in self.source_rows:
            require(reads.partition.key(key) in reads.rows and reads.get(key) == row,D.REFUSED_PREDECESSOR)
            tx.row(key,row)
        actual=self.source.rounds.compute(name,reads,tx=tx,acceptances=self.acceptances)
        value=self.source.rounds.bundles[name]
        require(value['record'] == record and actual['raw'] == raw
            and actual['canonical'] == self.canonical,D.REFUSED_DIGEST,
            'CPU FAA candidate differs from independent original N replay')
        key='aggregation/'+name+'/1'
        root='root/aggregation/'+name
        require(reads.get(key) is None and reads.get(root) is None,D.REFUSED_REPLAY)
        aggregate=S.FAA_AGGREGATION_SET.decode(self.aggregation)
        tx.absent(key).absent(root).put(key,self.aggregation)
        tx.put(root,S.RETENTION_ROOT.encode(dict(v=1,term=1,object=name,root_kind='aggregation',
            cid=ids.cid(self.aggregation),source_decision=ids.sha256(self.aggregation),pin_generation=1)))
        # Pin the exact consumed queue proof in this SAME original T25 CAS.
        # Both Python and native successor attribution see its real source row.
        from mesh.runtime.cpu_faa_pending import retention,retention_key
        retained=retention(record,self.source.blobs.read(record['proposal_cid']),
            self.source.blobs.read(aggregate['dependencies']),run=run_object)
        retained_root=retention_key(name)
        require(reads.get(retained_root) is None,D.REFUSED_REPLAY)
        self.source.blobs.put(retained)
        tx.absent(retained_root).put(retained_root,S.RETENTION_ROOT.encode(dict(v=1,term=1,
            object='cpu-faa-pending-'+name,root_kind='aggregation',cid=ids.cid(retained),
            source_decision=ids.sha256(retained),pin_generation=1)))
        alias='faa/'+name+'/0'
        require(reads.get(alias) is None,D.REFUSED_PREDECESSOR)
        tx.absent(alias).put(alias,self.parent)
        T.candidate_effect(tx,reads,run_object=run_object,
            candidate=dict(state_digest=ids.sha256(raw),rank_digests=[ids.sha256(raw)]),
            kind='faa',object_id=name,term=2,sequence=1,parent_key='faa/'+name,
            verifier_key='verifier/faa/'+name)
        return aggregate


class CpuFaaRounds:
    def __init__(self,source):
        L.work_policy(source.runtime.ro)
        self.source,self.r,self.run=source,source.runtime,source.runtime.ro
        self.bundles={}
        self._bundle_locks={name:threading.Lock() for name in ('indexer','router')}
        self.proposals={}

    def keys(self,name,*,store=None):
        from mesh.runtime.cpu_faa_pending import retention_key
        keys=[*self.source.keys(name),'faa/'+name,'faa/'+name+'/0','faa-pending/'+name,
            'aggregation/'+name+'/1',retention_key(name),*CpuFaaScreenSource(self.source,name).keys()]
        selected=self.r.store if store is None else store
        grouped=(self.source.trained.work_keys_many(
            [s['participant_id'] for s in self.run['cpu_execution']['subjects']],name,store=selected)
            if callable(getattr(selected,'get_many',None)) else None)
        for subject in self.run['cpu_execution']['subjects']:
            pid=subject['participant_id']
            keys.extend(grouped[pid] if grouped is not None else
                self.source.trained.work_keys(pid,name,store=selected))
            keys.append(S.rest('faa-admit',name,pid,1,1))
        return tuple(dict.fromkeys(keys))

    def accepted(self,name,*,deadline):
        return self.accepted_source(name,deadline=deadline)[0]

    def _screen_source(self,reads):
        """Obtain the original signed T43 bytes cited by this actual T58 cut."""
        from mesh.runtime.cpu_faa_candidate import _retain_screen
        from mesh.runtime.committed_reads import ReadBudget
        end=time.monotonic()+self.run['limits']['rpc_query_deadline_ms']/1000
        inherited=getattr(getattr(self.r.store,'_local',None),'deadline',None)
        if inherited is not None:end=min(end,inherited)
        with self.r.store.request_deadline(end):
            _retain_screen(self.source,reads)
            ReadBudget(end,self.r._stop).check()

    def accepted_source(self,name,*,deadline,expected_head=None):
        from mesh.runtime.committed_reads import CommittedReads,ReadBudget
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        inherited=getattr(getattr(self.r.store,'_local',None),'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        caller=getattr(getattr(self.r.store,'_local',None),'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:self.r._stop.is_set() or caller is not None and caller.is_set())
        budget=ReadBudget(deadline,cancel)
        # The cut binds every admission, blob and work import to the original
        # head. Each read checks the floor around its IO. Recheck both
        # admissions together before handing them to the numerical replay.
        with self.r.store.request_deadline(deadline), cbor.decoding_scope():
            cut = CommittedReads(RelayReadKeeper(self.r), fetch=self.r.sink.required_get)._cut(
                binding=self.r.binding, participant_id=self.run['cpu_ownership']['initial_holder'],
                incarnation=1, deadline=deadline, cancel=cancel, expected_head=expected_head)
            cut._check_current()
            admissions = []
            for subject in self.run['cpu_execution']['subjects']:
                pid = subject['participant_id']
                work_key = self.source.trained._work_hint(pid, name)
                admissions.append(FaaAsyncAdmission.from_cut(cut, name=name, participant_id=pid,
                    incarnation=1, sequence=1, work_key=work_key, deadline=deadline))
            with budget.locked(self.r._head_lock):
                cut._participant_fences()
                cut._check_current()
                budget.check()
                return tuple(admissions), cut

    def compute(self,name,reads,*,tx,acceptances,sign_metadata=True):
        """Read-only preparation or the original N effect's actual transaction."""
        require(tx.p == reads.partition == self.r.services_partition,D.REFUSED_BINDING)
        def selected(key):
            require(key in reads.rows,D.REFUSED_RECEIPT,'original FAA cut omits a selector row')
            return reads.rows[key],reads.revision
        # Discover the SAME full inventory from this actual cut. A newer
        # independent quorum lookup cannot supply a historical selector or
        # turn a missing explicit absence into a proven source row.
        source_keys=self.keys(name,store=SimpleNamespace(get=selected))
        require(all(reads.partition.key(key) in reads.rows for key in source_keys),D.REFUSED_RECEIPT,
            'original FAA cut omits a dependency or explicit absence')
        self.source.trained.authorize_admission(tx,reads)
        self._screen_source(reads)
        parent=reads.get('faa/'+name)
        require(parent is not None,D.RETRY_UNAVAILABLE)
        current=S.FAA_RECORD_V2.decode(parent.value)
        require((current['term'],current['version'],current['round'],current['settlement']) == (1,0,0,'canonical'),
            D.REFUSED_PREDECESSOR)
        expected=tuple(sorted(S.rest('faa-admit',name,s['participant_id'],1,1)
            for s in self.run['cpu_execution']['subjects']))
        pending=reads.decoded('faa-pending/'+name,S.FAA_PENDING_V2)
        require(pending is not None and pending['count'] == len(expected)
            and self.source.blobs.read(pending['entries_cid']) == cbor.encode(list(expected)),D.RETRY_UNAVAILABLE,
            'every original CPU subject must be admitted before FAA version one')
        by_identity={a.identity:a for a in acceptances}
        require(len(by_identity) == len(expected),D.REFUSED_RECEIPT)
        # T24 checks an individual request against every pending member. T25
        # already has the complete pending set, matched byte-for-byte above.
        # Bind its requests to those same keys and replay each member in this
        # one cut. No evidence crosses into another computation or revision.
        requests=[]
        produced=[]
        work_deadlines={}
        for key in expected:
            row=reads.get(key)
            require(row is not None,D.RETRY_UNAVAILABLE)
            a=S.FAA_ADMISSION_V2.decode(row.value)
            pid=a['contributor_pid']
            require(key == S.rest('faa-admit',a['name'],pid,a['contributor_inc'],a['seq'])
                and (pid,1,1) in by_identity, D.REFUSED_BINDING)
            work,metadata,replayed,cert=self.source.trained.validate_work(reads,tx,pid,name)
            request=S.FAA_SUBMIT.validate(dict(metadata,v=1))
            require(key == S.rest('faa-admit',request['name'],request['participant_id'],
                request['incarnation'],request['seq']), D.REFUSED_BINDING)
            work_deadlines[pid]=work['original_deadline_unix_ms']
            self.r.composition.inputs.faa.checks.evidence(reads,tx,request,replayed.packet,
                measured_work=cert['work'])
            require(S.FAA_ADMISSION_V2.encode(a) == by_identity[pid,1,1].raw
                and by_identity[pid,1,1].packet == replayed.packet,D.REFUSED_RECEIPT)
            requests.append(S.FAA_SUBMIT.encode(request));produced.append(replayed)
            tx.row(key,row)
        # A later member's replay may spend the earlier member's lease or
        # measurement lifetime. Close the entire set on the original guards.
        self.source.trained.authorize_admission(tx,reads)
        for pid,expiry in work_deadlines.items():
            now=self.r.clock()
            self.source.ownership.authorize(tx,reads,self.run,pid,1,now_ms=now)
            require(now < expiry,D.REFUSED_DEADLINE)
        request_by_pid={S.FAA_SUBMIT.decode(raw)['participant_id']:S.FAA_SUBMIT.decode(raw) for raw in requests}
        def authenticate(raw,cut):
            a=S.FAA_ADMISSION_V2.decode(raw)
            request=request_by_pid[a['contributor_pid']]
            require(cut.get(S.rest('faa-admit',name,a['contributor_pid'],1,1)).value == raw,D.REFUSED_RECEIPT)
            accepted=by_identity[a['contributor_pid'],1,1]
            work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(self.source.blobs.read(request['work_cid']))
            return AuthenticatedContribution(a['contributor_pid'],1,1,accepted.packet,
                cbor.from_f64be(work['norm']),a['actual_tokens'],accepted.staleness)
        source=CpuFaaScreenSource(self.source,name)
        hidden = S.cpu_model_width(self.run['model']['shape_cid'])
        reference=vector(name,produced[0].packet,hidden=hidden)
        screen=FleetScreen(self.run,owner_policy=self.source.ownership.policy,fetch_blob=self.source.blobs.read,
            authenticate=authenticate,decode=lambda raw:vector(name,raw,hidden=hidden),payload_norm=lambda raw:W.measure_norm(name,raw),
            reference=lambda cut:reference,source=source)
        result=screen.screen_set(tuple(reads.get(k).value for k in expected),tx=tx,reads=reads,now_ms=self.r.clock())
        require(len(result.accepted) == len(expected) and all(d.status == D.OK for d in result.decisions),D.REFUSED_RECEIPT)
        canonical=canonical_async_set(result,acceptances)
        # apply() refuses a wholly zero terminal set. It never restores mass
        # to an unproven/ejected/stale contributor or resets the trained model.
        raw=apply(name,self.source.blobs.read(current['state_cid']),canonical,run=self.run,round_id='cpu-faa-1')
        accepted=cbor.decode(canonical.accepted_entries)
        filtered=cbor.encode(sorted({S.FAA_SUBMIT.decode(r)['packet_cid'] for r in requests}))
        history=cbor.encode([[pid,digest] for pid,digest in sorted(source.seen(reads)|frozenset(result.seen_additions))])
        entries=[]
        # Aggregation opens its own fresh signed cut after numerical apply.
        # Every member and its original live guards are verified again here.
        members=tuple((item.contribution.participant_id,item.contribution.incarnation)
            for item in result.accepted)
        snapshots=source.snapshots(tx,reads,members)
        for item in result.accepted:
            c=item.contribution
            snapshot=snapshots[c.participant_id,c.incarnation]
            from mesh.control.services.reputation import REPUTATION_RECORD,_reputation_factor
            reputation=_reputation_factor(self.run['weight_mode'],None,None) if self.run['weight_mode'] != 'reputation' else Fraction(0,1)
            if self.run['weight_mode'] == 'reputation' and snapshot.reputation is not None:
                r=REPUTATION_RECORD.decode(snapshot.reputation)
                reputation=_reputation_factor('reputation',r['score_num'],r['score_den'])
            if snapshot.ejected:reputation=Fraction(0,1)
            probation=Fraction(int(snapshot.admission.eligible(self.r.clock(), run_object=self.run)),1)
            entries.append(dict(participant_id=c.participant_id,incarnation=c.incarnation,sequence=c.sequence,
                packet_digest=ids.sha256(c.payload),admission_digest=ids.sha256(item.raw),actual_tokens=c.actual_tokens,weight=item.weight,
                staleness=[c.staleness.numerator,c.staleness.denominator],probation=[probation.numerator,probation.denominator],
                reputation=[reputation.numerator,reputation.denominator]))
        guards=cbor.encode([dict(key=k,absent=True) if reads.get(k) is None else
            dict(key=k,value=reads.get(k).value,revision=reads.get(k).mod_revision,lease=reads.get(k).lease)
            for k in source_keys])
        aggregation=S.FAA_AGGREGATION_SET.encode(dict(v=1,**S.binding_of(self.run),object_id=name,term=2,round_id=1,
            policy_cid=ids.cid(reads.get('policy').value),accepted_set_cid=ids.cid(filtered),accepted_set_digest=ids.sha256(filtered),
            entries=entries,decisions=cbor.decode(result.canonical_decisions()),replay_history_cid=ids.cid(history),
            source_generation=2,source_revision=reads.get('faa-pending/'+name).mod_revision,dependencies=ids.cid(guards)))
        proposal=S.CPU_FAA_ROUND_PROPOSAL.encode(dict(v=1,**S.binding_of(self.run),name=name,version=1,
            parent_cid=ids.cid(parent.value),state_cid=ids.cid(raw),accepted_set_cid=ids.cid(canonical.accepted_entries),
            aggregation_cid=ids.cid(aggregation),requests=list(requests)))
        deps=S.dependency_vector_bytes(cbor.sorted_iarray([
            dict(cid=ids.cid(parent.value),record='faa-record'),dict(cid=ids.cid(proposal),record='cpu-faa-round-proposal'),
            dict(cid=ids.cid(aggregation),record='faa-aggregation-set'),dict(cid=ids.cid(guards),record='aggregation-dependencies'),
            dict(cid=ids.cid(filtered),record='aggregation-list'),dict(cid=ids.cid(history),record='aggregation-list')],('cid',)))
        record=dict(v=2,**S.binding_of(self.run),name=name,term=2,version=1,base=0,round=1,
            cohort_digest=ids.sha256(cbor.encode(dict(accepted=accepted,excluded=[]))),
            proposal_cid=ids.cid(proposal),proposal_digest=ids.sha256(proposal),source_cid=ids.cid(parent.value),
            dependencies=ids.cid(deps),state_cid=ids.cid(raw),state_digest=ids.sha256(raw),
            accepted_set_cid=ids.cid(canonical.accepted_entries),accepted_set_digest=ids.sha256(canonical.accepted_entries),
            accepted_count=len(accepted),settlement='canonical')
        S.FAA_RECORD_V2.validate(record)
        for data in (raw,parent.value,proposal,aggregation,guards,filtered,history,deps,canonical.accepted_entries,EMPTY):
            self.source.blobs.put(data)
        metadata=S.FAA_STATE_METADATA.encode({f.name:record[f.name] if f.name != 'v' else 2 for f in S.FAA_STATE_METADATA.fields})
        signed=envelope.sign('faa-state',metadata,self.r.control_seed) if sign_metadata else b''
        if signed:self.source.blobs.put(signed)
        return dict(raw=raw,parent=parent.value,record=record,metadata=signed,requests=tuple(requests),
            selected=expected,aggregation=aggregation,canonical=canonical,acceptances=acceptances,
            sources=tuple((k,reads.get(k)) for k in source_keys),evidence=filtered,filtered=filtered,
            source_revision=reads.revision)

    def bundle(self,name,*,deadline):
        from mesh.runtime.cpu_faa_replay import replay_scope
        from mesh.runtime.committed_reads import ReadBudget
        inherited=getattr(getattr(self.r.store,'_local',None),'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        caller=getattr(getattr(self.r.store,'_local',None),'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:self.r._stop.is_set() or caller is not None and caller.is_set())
        budget=ReadBudget(deadline,cancel)
        # The public Ack producer repeats full work validation through each
        # contributor and cohort. Reuse only deterministic numerical buffers
        # inside this ONE original request, as Submit/canonicalize already do.
        # Every source fetch, signature, live guard and deadline still runs.
        require(name in self._bundle_locks,D.REFUSED_BINDING)
        # Background production and the original rank query must return the
        # SAME signed candidate, even across a current-source transition.
        # Waiting never changes either original caller's query allocation.
        # Use the same bounded fair queue priority as its copy verifier;
        # numerical replay never holds the adoption lock.
        with self.r._head_lock.priority(),budget.locked(self._bundle_locks[name]), \
                self.r.store.request_deadline(deadline),cbor.decoding_scope(),replay_scope():
            if name in self.bundles:return self.bundles[name]
            reads=T.read(self.r.store,self.r.services_partition,self.keys(name))
            # T58 can be produced on another elected relay before this
            # producer receives the next native head. Supply its EXACT signed
            # quorum closure before the full accepted-N read and replay.
            self.source.authorize(T.Txn(reads.partition),reads)
            self._screen_source(reads)
            value=self.compute(name,reads,tx=T.Txn(reads.partition),acceptances=self.accepted(name,deadline=deadline))
            budget.check()
            self.bundles[name]=value
            return value

    def prepare(self,authority):
        from mesh.runtime.fleet_faa import PreparedFaaCommit
        name=authority.name
        if name in self.proposals:return self.proposals[name]
        if name not in self.bundles:
            # The real canonical producer can prepare its immutable signed
            # candidate while the rank receives the same accepted N head.
            # This creates NO T25 proposal/window or copy receipt. The full
            # original bundle validates every current source below, and the
            # original physical r=2 guard still precedes canonical preparation.
            from mesh.runtime.committed_reads import ReadBudget
            end=time.monotonic()+self.run['limits']['rpc_query_deadline_ms']/1000
            inherited=getattr(getattr(self.r.store,'_local',None),'deadline',None)
            if inherited is not None:end=min(end,inherited)
            budget=ReadBudget(end,self.r._stop)
            with self.r.store.request_deadline(end),cbor.decoding_scope():
                with budget.locked(self.r._head_lock):
                    accepted=self.r.current_head()
                    bundle=S.HEAD_BUNDLE.decode(self.r.sink.required_get(accepted.head['head_bundle_cid']))
                    rows=cbor.decode(self.r.sink.required_get(bundle['snapshot_cid']))
                    present={row['k'] for row in rows
                        if (row['domain'],row['partition'])==('services','0')}
                    expected={S.rest('faa-admit',name,s['participant_id'],1,1)
                        for s in self.run['cpu_execution']['subjects']}
                    # Absence in this immutable head cannot unblock this
                    # producer. This is scheduling only, never N authority.
                    require(expected<=present,D.RETRY_UNAVAILABLE,'complete accepted N cohort required')
                    budget.check()
                self.bundle(name,deadline=end)
        value=self.bundles[name]
        record=value['record']
        receipt=self.r.store.get(authority.p.key('receipt/faa/'+name+'/1'))[0]
        require(receipt is not None,D.RETRY_UNAVAILABLE,'two full candidate copies must precede canonical preparation')
        outcome={f.name:record[f.name] for f in S.FAA_OUTCOME_V2.fields if f.name in record}
        outcome.update(excluded_set_cid=ids.cid(EMPTY),excluded_set_digest=ids.sha256(EMPTY),excluded_count=0)
        # Candidate copies authenticate immutable numerical bytes. This is
        # the FIRST N canonical operation: obtain its actual current authority
        # cut now, before creating its original five-second commit deadline.
        # Subsequent attempts retain these exact rows, proof and deadline.
        from mesh.runtime.committed_reads import ReadBudget
        end=time.monotonic()+min(self.run['limits']['rpc_query_deadline_ms'],
            self.run['limits']['rpc_submit_deadline_ms'])/1000
        inherited=getattr(getattr(self.r.store,'_local',None),'deadline',None)
        if inherited is not None:end=min(end,inherited)
        caller=getattr(getattr(self.r.store,'_local',None),'cancelled',None)
        budget=ReadBudget(end,SimpleNamespace(is_set=lambda:self.r._stop.is_set()
            or caller is not None and caller.is_set()))
        while True:
            budget.check()
            reads=T.read(self.r.store,authority.p,self.keys(name))
            pending=self.source.trained.pending(reads,(),name=name)
            guards=T.Txn(reads.partition)
            current=self.compute(name,reads,tx=guards,acceptances=value['acceptances'])
            require(current['raw'] == value['raw'] and current['canonical'] == value['canonical'],D.REFUSED_DIGEST)
            # Replay can outlast a live source projection. No proposal/window exists
            # yet: supply a fresh original authority cut and repeat EVERY
            # source/signature/lease/fence/numerical comparison before pinning
            # the first CAS rows. The enclosing original preparation budget
            # bounds this loop; an existing proposal above is never renewed.
            closing=T.read(self.r.store,authority.p,self.keys(name))
            budget.check()
            if closing.rows==reads.rows:break
        proof=CpuFaaRoundGuard(self.source,name,value['parent'],value['evidence'],value['filtered'],
            value['aggregation'],current['sources'],value['acceptances'],value['canonical'])
        self.proposals[name]=PreparedFaaCommit(value['raw'],S.FAA_RECORD_V2.encode(record),S.FAA_OUTCOME_V2.encode(outcome),
            pending,value['metadata'],value['requests'],value['selected'],current['sources'],proof,
            time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000,screened=value['canonical'],
            aggregation_key='aggregation/'+name+'/1')
        return self.proposals[name]

    def import_receipts(self,authority,metadata,signed,*,deadline):
        from mesh.runtime.cpu_faa_replay import replay_scope
        from mesh.runtime.committed_reads import ReadBudget
        inherited=getattr(getattr(self.r.store,'_local',None),'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        cancelled=getattr(getattr(self.r.store,'_local',None),'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:self.r._stop.is_set() or
            cancelled is not None and cancelled.is_set())
        budget=ReadBudget(deadline,cancel)
        # All repeated work consumers belong to this ONE original receipt
        # import. Share only their private deterministic numerical execution;
        # every source/signature/full-physical/live/CAS check still repeats.
        # No buffers or successful result survive this original call.
        with self.r.store.request_deadline(deadline):
            while True:
                budget.check()
                with cbor.decoding_scope(), replay_scope():
                    result = self._import_receipts(authority, metadata, signed, deadline=deadline)
                budget.check()
                # T.commit proved this CAS lost and its receipt is absent.
                # Rebuild the full live source and numerical proof for the
                # same signed copies, effect key, and original deadline.
                if result.status != D.REFUSED_PREDECESSOR or result.detail != 'compare failed':
                    break
            if result.ok:
                # The original r=2 receipt effect is now definite. Wake its
                # elected worker rather than waiting an idle/backoff period;
                # its actual T55/source/receipt/T25 checks all run afresh.
                elected=self.r.composition.faa_services.get(authority.name)
                if elected is not None:elected.request_reconcile()
            return result

    def _import_receipts(self,authority,metadata,signed,*,deadline):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.indexer_faa_authority import _verify_receipts
        value=self.bundle(authority.name,deadline=deadline)
        require(metadata == value['metadata'],D.PAYLOAD_FORK)
        rs=E.RECEIPT_SET.encode(E.faa_receipt_set(authority.binding,metadata,signed))
        name=authority.name
        rk='receipt/faa/'+name+'/1'
        copies=[S.rest('relay-copy',peer) for peer in E.RECEIPT_SET.decode(rs)['replica_ids']]
        scope='faa-round-import.'+name
        replay='replay/index/'+scope
        q=T.q_key('faa-round-import',name,1,ids.sha256(metadata))
        phash=T.payload_hash(dict(metadata=metadata,receipt_set=rs))
        keys=[*self.keys(name),rk,replay,*copies]
        def build(reads):
            require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            tx=authority._base_tx(reads)
            actual=self.compute(name,reads,tx=tx,acceptances=value['acceptances'])
            require(actual['raw'] == value['raw'] and actual['canonical'] == value['canonical'],D.REFUSED_DIGEST)
            require(reads.get(rk) is None,D.REFUSED_DUPLICATE)
            class WithReceipt:
                def get(self,key):return SimpleNamespace(value=rs) if key == rk else reads.get(key)
            for key in _verify_receipts(WithReceipt(),name=name,version=1,record=value['record'],
                    binding=authority.binding,read_blob=self.source.blobs.read,raw=value['raw']):
                if key != rk:tx.row(key,reads.get(key))
            tx.absent(rk).put(rk,rs)
            tx.charge_replay(scope,reads.get(replay),live_window=self.run['limits']['replay_window_keys'],
                source_lineage=self.run['lineage_id'])
            tx.receipt(q,phash,'OK',dict(v=1,**authority.binding))
            tx.compares[:]=list(dict.fromkeys(tx.compares))
            require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            return tx
        return authority._commit(q,phash,keys,build)


def export_dependencies(combined,record,*,run,add):
    from mesh.runtime.cpu_faa_closure import WorkSources
    _export_dependencies(combined, record, run=run, add=add, work_sources=WorkSources(combined, run))


def _export_dependencies(combined, record, *, run, add, work_sources):
    L.work_policy(run)
    require((record['version'],record['base'],record['term'],record['round']) == (1,0,2,1),D.REFUSED_PREDECESSOR)
    raw=add(record['state_cid'],'faa-full-state')
    from mesh.runtime.fleet_proofs import FaaSnapshot
    measured=FaaSnapshot(record['name'],raw)
    require(measured.version == 1 and ids.sha256(raw) == record['state_digest'],D.REFUSED_DIGEST)
    proposal=S.CPU_FAA_ROUND_PROPOSAL.decode(add(record['proposal_cid'],'cpu-faa-round-proposal'))
    require(S.binding_of(proposal) == S.binding_of(run) and proposal['name'] == record['name']
        and all(proposal[k] == record[v] for k,v in (('parent_cid','source_cid'),('state_cid','state_cid'),
            ('accepted_set_cid','accepted_set_cid'))),D.REFUSED_BINDING)
    parent_raw=add(record['source_cid'],'faa-record')
    parent=S.FAA_RECORD_V2.decode(parent_raw)
    require((parent['name'],parent['term'],parent['version']) == (record['name'],1,0),D.REFUSED_PREDECESSOR)
    aliases=[r for r in combined if (r['domain'],r['partition'],r['k']) == ('services','0','faa/'+record['name']+'/0')]
    require(len(aliases) == 1 and aliases[0]['row'] == parent_raw,D.REFUSED_RECEIPT)
    accepted_raw=add(record['accepted_set_cid'],'faa-accepted-set')
    accepted=cbor.decode(accepted_raw)
    require(len(accepted) == record['accepted_count'] == len(run['cpu_execution']['subjects'])
        and ids.sha256(accepted_raw) == record['accepted_set_digest'],D.REFUSED_DIGEST)
    aggregate_raw=add(proposal['aggregation_cid'],'faa-aggregation-set')
    aggregates=[r for r in combined if (r['domain'],r['partition'],r['k']) ==
        ('services','0','aggregation/'+record['name']+'/1')]
    require(len(aggregates) == 1 and aggregates[0]['row'] == aggregate_raw,D.REFUSED_RECEIPT)
    aggregate=S.FAA_AGGREGATION_SET.decode(aggregate_raw)
    require(aggregate['object_id'] == record['name'] and aggregate['term'] == record['term']
        and aggregate['round_id'] == record['round'] and any(e['weight'] > 0 for e in aggregate['entries']),D.REFUSED_RECEIPT)
    # T25 consumes the live admissions/pending queue. Its signed aggregation
    # retains their EXACT compared bytes, including the original screen cut.
    # Export that cut's closure even after the live projector has advanced;
    # the current screen cannot stand in for the original T2 input.
    from mesh.discovery.records import validate_closure_schema
    guards_raw=add(aggregate['dependencies'],'aggregation-dependencies')
    guards=cbor.decode(guards_raw)
    validate_closure_schema('aggregation-dependencies',guards)
    prior={row['key']:row.get('value') for row in guards}
    pending=S.FAA_PENDING_V2.decode(prior.get('faa-pending/'+record['name']))
    # Once BOTH queues are consumed, the original dependency kind still
    # needs an authenticated successor. Keep a distinct proof of the exact
    # original T25 reads; never relabel the old admission-key CID.
    from mesh.runtime.cpu_faa_pending import retention,validate_retention,KIND
    retained=retention(record,S.CPU_FAA_ROUND_PROPOSAL.encode(proposal),guards_raw,run=run)
    validate_retention(cbor.decode(retained),run=run,combined=combined)
    add(ids.cid(retained),KIND,retained)
    entries=cbor.encode(sorted(S.rest('faa-admit',record['name'],s['participant_id'],1,1)
        for s in run['cpu_execution']['subjects']))
    require(pending['name'] == record['name'] and pending['count'] == len(run['cpu_execution']['subjects'])
        and ids.sha256(entries) == pending['entries_digest'],D.REFUSED_RECEIPT)
    # Like dependency_vector(), these are canonical bytes of committed typed
    # identities. add() still requires their ORIGINAL CID. No new queue or
    # source authority is created on a different publishing relay.
    add(pending['entries_cid'],'cpu-faa-admission-keys',entries)
    from mesh.control.services.cpu_screen import KEY
    from mesh.control.services.cpu_work_batch import dependency_vector
    screen=S.CPU_SCREEN_CUT.decode(prior.get(KEY))
    require(S.binding_of(screen) == S.binding_of(run),D.REFUSED_BINDING)
    vector=add(screen['dependencies'],'source-dependency-vector',dependency_vector(screen,schema=S.CPU_SCREEN_CUT))
    for dep in cbor.decode(vector):add(dep['cid'],dep['record'])
    for raw_request in proposal['requests']:
        request=S.FAA_SUBMIT.decode(raw_request)
        work=work_sources.verify(add(request['work_cid'],'productive-work-evidence'), run=run, rows=combined)
        require((work['participant_id'],work['payload_cid'],work['payload_digest']) ==
            (request['participant_id'],request['packet_cid'],request['packet_digest']),D.REFUSED_BINDING)
    vector_raw=add(record['dependencies'],'source-dependency-vector')
    for dep in cbor.decode(vector_raw):add(dep['cid'],dep['record'])
