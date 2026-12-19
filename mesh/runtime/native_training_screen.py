"""Native ordinary-history source for the original FleetScreen transaction ABI.

An instance belongs to ONE original effect/read budget. It authenticates no
packet or numerical vector and grants no owner/candidate/publication authority.
The E/F caller must supply those independent producers before mounting it.
"""
from mesh.control import members as M, schema as S, txn as T
from mesh.control import native_training_source as N
from mesh.control.services.admission_queue import RecordEvidence
from mesh.control.services.native_execution import for_runtime
from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.runtime.fleet_native_registry import inventory
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_training_admission import NativeTrainingAdmission
from mesh.wire import cbor,ids
from mesh.wire.status import DynStatus as D


class NativeTrainingScreenSource:
    def __init__(self, runtime, publication, cut, *, block=None, name=None, contributors=None):
        from mesh.control.native_faa_paging import accepted_work
        require(type(cut) is CommittedReadCut and runtime is not None and N.enabled(runtime.ro),
                D.REFUSED_POLICY)
        if name is None:
            require(contributors is None and type(publication) is PublicationService and publication.store is runtime.store and
                    type(block) is int and 0 <= block < runtime.ro['geometry']['B'], D.REFUSED_POLICY)
            self.p, self.policy = publication.p, publication.owner_policy
            require(self.p.domain == 'ownership' and self.p.partition == '0', D.REFUSED_BINDING)
            self.object_id = str(block)
            self.aggregation = S.AGGREGATION_SET
        else:
            from mesh.runtime.native_faa_canonical import NativeKernelSource
            require(accepted_work(runtime.ro) and block is None and type(publication) is NativeKernelSource and
                    publication.r is runtime and name == publication.name and name in S.FAA_NAMES, D.REFUSED_POLICY)
            self.p, self.policy = publication.p, publication.issuer.source.policy
            require(self.p == S.Partition(runtime.ro['run_id'], 'services'), D.REFUSED_BINDING)
            self.object_id = name
            self.aggregation = S.FAA_AGGREGATION_SET
        require(self.policy is not None and
                self.policy.raw == S.RUN_OBJECTS.encode(runtime.ro) == S.RUN_OBJECTS.encode(cut._run), D.REFUSED_POLICY)
        cut._check_current()
        self.r,self.cut,self.run = runtime,cut,cut._run
        self.execution = for_runtime(runtime,self.policy)
        self.admission = NativeTrainingAdmission(self.run)
        from mesh.control.native_learner_roster import learner_exports
        exports = inventory(cut.blob(self.run['native_exports_cid']), self.run)['exports']
        self.subjects = tuple((e['participant_id'], e['incarnation']) for e in learner_exports(self.run, exports))
        if name is not None:
            require(type(contributors) is tuple and 0 < len(contributors) <= self.run['limits']['faa_contributor_batch']
                    and set(contributors) <= set(self.subjects), D.REFUSED_ROLE)
            self.subjects = tuple(dict.fromkeys(contributors))
        self.witnesses,self._keys = {},['lineage','policy','root/aggregation/'+self.object_id]
        # Select immutable witness names only. No admission or qualification
        # decision from this preparation survives into snapshot's live checks.
        for pid,inc in self.subjects:
            selected = self._cut(pid,inc)
            decision = self.admission.from_cut(selected, domain=self.p.domain)
            work = set() if type(decision.admission.record) is not RecordEvidence else {
                cid for _,cid in decision.admission.record.windows}
            original = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == (self.p.domain,self.p.partition) and
                k.startswith(N.PREFIX) and N.SOURCE.decode(raw)['training_cid'] in work}
            require({N.SOURCE.decode(raw)['training_cid'] for raw in original.values()} == work,D.REFUSED_RECEIPT)
            self.witnesses[pid,inc] = original
            self._keys.extend(PublicationService.auth_keys(pid,inc))
            for key in sorted(original):self._keys.extend((key,'source/'+key))
        self._keys = tuple(dict.fromkeys(self._keys))
        cut._check_current()

    def _cut(self,pid,inc):
        self.cut._check_current()
        selected = CommittedReadCut(self.cut.keeper,binding=self.cut.binding,
            participant_id=pid,incarnation=inc,budget=self.cut.budget,cache=self.cut.cache,fetch=self.cut._fetch)
        require(selected.head_cid == self.cut.head_cid,D.HEAD_BELOW_FLOOR)
        return selected

    def keys(self):return self._keys

    def seen(self,reads):
        self.cut._check_current()
        key = 'root/aggregation/'+self.object_id
        require(reads.partition == self.p and reads.partition.key(key) in reads.rows,D.REFUSED_BINDING)
        root = reads.decoded(key,S.RETENTION_ROOT)
        if root is None:return frozenset()
        raw = self.cut.blob(root['cid'])
        require(ids.sha256(raw) == root['source_decision'],D.REFUSED_DIGEST)
        require(root['root_kind'] == 'aggregation' and root['object'] == self.object_id, D.REFUSED_BINDING)
        prior = self.aggregation.decode(raw)
        require(S.binding_of(prior) == self.cut.binding and prior['object_id'] == self.object_id,D.WRONG_RUN)
        history = cbor.decode(self.cut.blob(prior['replay_history_cid']))
        require(type(history) is list and all(type(row) is list and len(row) == 2 and
            ids.is_hex64(row[0]) and type(row[1]) is bytes and len(row[1]) == 32 for row in history),D.REFUSED_REPLAY)
        require(history == sorted(history) and len(history) == len({tuple(row) for row in history}),D.REFUSED_REPLAY)
        self.cut._check_current()
        return frozenset(tuple(row) for row in history)

    def snapshot(self,tx,reads,pid,inc,*,now_ms):
        require(type(tx) is T.Txn and type(reads) is T.Reads and tx.p == reads.partition == self.p and
            (pid,inc) in self.subjects and type(now_ms) is int and 0 <= now_ms <= cbor.UINT64_MAX,D.REFUSED_BINDING)
        original_effects = tuple(tx.success)
        self.cut._check_current()
        require(reads.get('policy') is not None and reads.get('policy').value == self.cut.policy().raw,
            D.REFUSED_POLICY)
        self.policy.check(self.run,reads.get('policy'),self.cut.blob)
        tx.lineage(dict(v=1,**self.cut.binding)).policy(reads.get('policy'),supported_versions=(2,))
        for key in self.keys():
            require(reads.partition.key(key) in reads.rows,D.RETRY_UNAVAILABLE)
            tx.row(key,reads.get(key))
        pt = PublicationService.authorize(tx,reads,pid,inc)
        selected = self._cut(pid,inc)
        member = selected.current_participant(pid).value
        from mesh.control import native_member_projection
        native_member_projection.pin(self.r.store, tx, reads, selected, pt, now_ms=now_ms)
        self.execution._head(tx,selected,reads.revision)
        certificate,home,joins = self.execution._join(selected,reads.revision)
        from mesh.runtime.native_replay_jobs import _qualify
        original,_,assessment = _qualify(selected,certificate)
        require(original == member,D.REFUSED_PREDECESSOR)
        require(all(row.mod_revision <= selected._source('members','0')['revision']
            for row in joins.values()),D.HEAD_BELOW_FLOOR)
        self.execution._pin(tx,joins,home)
        # These were independent scalar reads at the SAME fixed physical
        # revision. Group only their IO; every original check and CAS compare
        # below still consumes the actual returned etcd Row, including leases.
        from mesh.runtime.native_training_reads import read_rows
        current_keys = [S.Partition(self.run['run_id'],d,p).key(k)
            for d,p,k,_ in assessment.sources.records]
        current_keys.extend(S.Partition(self.run['run_id'],a.domain,a.partition).key(S.rest('fence',pid,inc))
            for a in assessment.sources.fence_absences)
        current_keys.extend(S.Partition(self.run['run_id'],d).key(k) for d,k in
            (('members','admission-queue/state'),('services',f'verification/ejection/{pid}/{inc}'),
             ('services',f'reputation/{pid}/{inc}')))
        history_keys = ()
        if 'native_member_history' in self.run:
            from mesh.control.native_owner_seal import receipt_key, marker_key
            member_home = S.Partition(self.run['run_id'], 'members')
            history_keys = (receipt_key(self.run, pid, inc), marker_key(pid, inc))
            current_keys.extend(member_home.key(name) for name in history_keys)
        current = read_rows(self.r.store,current_keys,revision=reads.revision,budget=selected.budget)
        for domain,partition,key,expected in assessment.sources.records:
            home = S.Partition(self.run['run_id'],domain,partition)
            row = current[home.key(key)]
            require(row is not None and row.value == expected.raw and
                row.mod_revision <= selected._source(domain,partition)['revision'],D.REFUSED_PREDECESSOR)
            self.execution._pin(tx,{key:row},home)
            if domain == 'members' and key == 'sess/'+pid:
                session = M.SESSION_RECORD.decode(row.value)
                require(row.lease > 0 and str(row.lease) == session['lease_id'] and session['training_entitled'] and
                    session['fresh_until'] > now_ms,D.REFUSED_AUTH)
                tx.compares.extend(T.Txn(home).lease(key,row.lease).compares)
        for absence in assessment.sources.fence_absences:
            home = S.Partition(self.run['run_id'],absence.domain,absence.partition)
            key = S.rest('fence',pid,inc)
            row = current[home.key(key)]
            require(row is None,D.REFUSED_AUTH)
            self.execution._pin(tx,{key:None},home)
        for name in history_keys:
            row = current[member_home.key(name)]
            expected = selected._rows.get(('members','0',name))
            require((row is None and expected is None) or (row is not None and row.lease == 0 and
                row.value == expected and row.mod_revision <= selected._source('members','0')['revision']),
                D.REFUSED_PREDECESSOR)
            self.execution._pin(tx, {name:row}, member_home)
        decision = self.admission.from_cut(selected, domain=self.p.domain)
        work = set() if type(decision.admission.record) is not RecordEvidence else {
            cid for _,cid in decision.admission.record.windows}
        witnesses = self.witnesses[pid,inc]
        require({N.SOURCE.decode(raw)['training_cid'] for raw in witnesses.values()} == work,D.REFUSED_PREDECESSOR)
        for key,raw in witnesses.items():
            actual = reads.get(key)
            require(actual is not None and actual.value == raw and actual.lease == 0 and
                actual.mod_revision <= selected._source(self.p.domain,self.p.partition)['revision'],D.REFUSED_PREDECESSOR)
            N.cursor_matches(reads.decoded('source/'+key,M.PROJECTION_CURSOR),N.SOURCE.decode(raw),self.run)
        # Current FIFO and explicit negative sources participate in this SAME
        # effect. A new ejection, removed reservation, or reputation update
        # between the read and CAS cannot inherit the old weight decision.
        for domain,key in (('members','admission-queue/state'),
                ('services',f'verification/ejection/{pid}/{inc}'),('services',f'reputation/{pid}/{inc}')):
            home = S.Partition(self.run['run_id'],domain)
            row = current[home.key(key)]
            expected = selected._rows.get((domain,'0',key))
            require((None if row is None else row.value) == expected and (row is None or
                row.lease == 0 and row.mod_revision <= selected._source(domain,'0')['revision']),D.REFUSED_PREDECESSOR)
            self.execution._pin(tx,{key:row},home)
        require(tuple(tx.success) == original_effects,D.REFUSED_AUTH,'native T2 source may only compare')
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        selected._participant_fences();selected._check_current()
        return decision
