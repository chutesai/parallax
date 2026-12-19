"""T2 CPU reader: original admission, explicit negative sources and replay.

Ordinary subjects need their complete authenticated post-probation G history.
An explicit root-bound bootstrap record supplies separately labelled genesis
trust for only its exact founding incarnations. Numerical G is never history.
"""
from mesh.control import genesis as G, members as M, schema as S
from mesh.control.services.admission_queue import AdmissionSnapshot, DurableAdmissionQueue, RecordEvidence, proven_record
from mesh.control.services.cpu_screen import KEY, verify
from mesh.control.services.reputation import REPUTATION_RECORD
from mesh.identity.admission_policy import AdmissionSettings
from mesh.runtime.fleet_screen import WeightSnapshot
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


class CpuTrainedScreenSource:
    def __init__(self,run_object,*,ownership,fetch):
        require(ownership.raw == S.RUN_OBJECTS.encode(run_object),D.REFUSED_POLICY)
        self.run,self.ownership,self.fetch = S.RUN_OBJECTS.decode(ownership.raw),ownership,fetch

    def keys(self):
        keys = [KEY,'source/'+KEY,'root/aggregation/0']
        for subject in self.run['cpu_execution']['subjects']:
            keys.extend(self.ownership.keys(subject['participant_id'],1))
        return tuple(dict.fromkeys(keys))

    def _blob(self,cid):
        raw = self.fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid,D.REFUSED_DIGEST)
        return raw

    def seen(self,reads):
        require(reads.partition.key('root/aggregation/0') in reads.rows,D.RETRY_UNAVAILABLE)
        root = reads.decoded('root/aggregation/0',S.RETENTION_ROOT)
        if root is None: return frozenset()
        record = self._blob(root['cid'])
        require(ids.sha256(record) == root['source_decision'],D.REFUSED_DIGEST)
        prior = S.AGGREGATION_SET.decode(record)
        require(S.binding_of(prior) == S.binding_of(self.run) and prior['object_id'] == '0',D.REFUSED_BINDING)
        history = cbor.decode(self._blob(prior['replay_history_cid']))
        require(type(history) is list and all(type(row) is list and len(row) == 2
            and ids.is_hex64(row[0]) and type(row[1]) is bytes and len(row[1]) == 32 for row in history),D.REFUSED_REPLAY)
        require(history == sorted(history) and len(history) == len({tuple(row) for row in history}),D.REFUSED_REPLAY)
        return frozenset(tuple(row) for row in history)

    def snapshot(self,tx,reads,pid,inc,*,now_ms):
        require(reads.partition.domain == 'ownership' and reads.partition.partition == '0'
            and tx.p == reads.partition,D.REFUSED_BINDING)
        for key in self.keys():
            require(reads.partition.key(key) in reads.rows,D.RETRY_UNAVAILABLE,'CPU screen guard omitted')
            tx.row(key,reads.get(key))
        self.ownership.authorize(tx,reads,self.run,pid,inc,now_ms=now_ms)
        cluster = S.CLUSTER_GENESIS.decode(self.ownership.policy.cluster_genesis)
        cert = G.CONTROL_SERVICE_CERT.decode(envelope.verify('control-service-cert',
            self._blob(cluster['control_service_cert_cid']),self.ownership.policy.root_pubkey).body_bytes)
        require(cert['lineage_id'] == self.run['lineage_id'] and 'sign-head' in cert['caps']
            and cert['not_before_unix_ms'] <= now_ms <= cert['not_after_unix_ms'],D.CERT_INVALID)
        row = reads.get(KEY)
        require(row is not None,D.RETRY_UNAVAILABLE,'original current screen source unavailable')
        source,head,rows = verify(row.value,run=self.run,fetch=self._blob,control_key=cert['subject_pubkey'])
        cursor = reads.decoded('source/'+KEY,M.PROJECTION_CURSOR)
        require(cursor is not None and (cursor['source_partition'],cursor['source_lineage'],
            cursor['source_generation'],cursor['floor_generation'],cursor['source_revision'],cursor['source_digest'],cursor['dependencies']) ==
            ('0',self.run['lineage_id'],source['source_generation'],source['source_generation'],source['source_revision'],
             source['source_digest'],source['dependencies']),D.REFUSED_PREDECESSOR)
        require(head['policy_cid'] == ids.cid(reads.get('policy').value)
            and 0 <= now_ms-head['time_unix_ms'] <= self.run['timing']['T_stale'],D.HEAD_STALE)
        current_source = reads.decoded('src/member/'+pid,M.SOURCE_MEMBER)
        current = M.PARTICIPANT_RECORD.decode(self._blob(ids.CID_PREFIX+current_source['source_digest']))
        member_raw = rows.get(('members','0','part/'+pid))
        require(member_raw is not None and M.PARTICIPANT_RECORD.decode(member_raw) == current,D.REFUSED_PREDECESSOR)
        member = current
        require(member['incarnation'] == inc and member['status'] == 'live' and not member.get('pending_revoke_id'),D.REFUSED_AUTH)
        return self._decision(rows,head,member,S.POLICY_COPIES.decode(reads.get('policy').value),now_ms)

    def from_cut(self,cut):
        """Read-only numerical proposal input; E still owns the effect CAS."""
        from mesh.runtime.committed_reads import CommittedReadCut
        require(type(cut) is CommittedReadCut and S.RUN_OBJECTS.encode(cut._run) == self.ownership.raw,D.REFUSED_AUTH)
        member = cut.current_participant(cut.participant_id).value
        session = cut.session(cut.participant_id,cut.incarnation).value
        import time
        now_ms = time.time_ns()//1_000_000
        require((member['incarnation'],member['status']) == (cut.incarnation,'live')
            and not member.get('pending_revoke_id') and int(session['lease_id']) > 0 and session['fresh_until'] > now_ms,D.REFUSED_AUTH)
        original = cut.record('ownership',KEY,S.CPU_SCREEN_CUT)
        cursor = cut.record('ownership','source/'+KEY,M.PROJECTION_CURSOR).value
        cluster = S.CLUSTER_GENESIS.decode(self.ownership.policy.cluster_genesis)
        cert = G.CONTROL_SERVICE_CERT.decode(envelope.verify('control-service-cert',
            cut.blob(cluster['control_service_cert_cid']),self.ownership.policy.root_pubkey).body_bytes)
        value,head,rows = verify(original.raw,run=self.run,fetch=cut.blob,control_key=cert['subject_pubkey'])
        require((cursor['source_partition'],cursor['source_lineage'],cursor['source_generation'],cursor['floor_generation'],
            cursor['source_revision'],cursor['source_digest'],cursor['dependencies']) ==
            ('0',self.run['lineage_id'],value['source_generation'],value['source_generation'],value['source_revision'],
                value['source_digest'],value['dependencies']),D.REFUSED_PREDECESSOR)
        require(head['policy_cid'] == ids.cid(cut.policy().raw)
            and 0 <= now_ms-head['time_unix_ms'] <= self.run['timing']['T_stale']
            and rows.get(('members','0','part/'+cut.participant_id)) == M.PARTICIPANT_RECORD.encode(member),D.REFUSED_PREDECESSOR)
        result = self._decision(rows,head,member,cut.policy().value,now_ms)
        cut._participant_fences()
        cut._check_current()
        return result

    def _decision(self,rows,head,member,policy,now_ms):
        pid,inc = member['participant_id'],member['incarnation']
        queue_raw = rows.get(('members','0','admission-queue/state'))
        require(queue_raw is not None,D.REFUSED_RECEIPT)
        queue = S.ADMISSION_QUEUE_STATE.decode(queue_raw)
        require(S.binding_of(queue) == S.binding_of(self.run) and queue['policy_cid'] == self.run['rate_limits'],D.REFUSED_POLICY)
        entries = [e for outer in queue['entries'] for e in (outer,outer.get('previous')) if e is not None
            and e['state'] in ('active','admitted') and DurableAdmissionQueue._matches(member,e['admission'])]
        require(len(entries) == 1,D.REFUSED_RECEIPT,'original FIFO reservation required')
        entry = entries[0]
        require(entry['ticket'] == ids.sha256(cbor.encode(entry['admission'])),D.REFUSED_RECEIPT)
        settings = AdmissionSettings.from_policy(self.run,policy,cbor.decode(self._blob(self.run['rate_limits'])))
        ejection_raw = rows.get(('services','0',f'verification/ejection/{pid}/{inc}'))
        ejected = False
        if ejection_raw is not None:
            from mesh.control.services.verifier import EJECTION
            ejection = EJECTION.decode(ejection_raw)
            require(S.binding_of(ejection) == S.binding_of(self.run)
                and (ejection['participant_id'],ejection['incarnation']) == (pid,inc),D.REFUSED_BINDING)
            ejected = True
        reputation = rows.get(('services','0',f'reputation/{pid}/{inc}'))
        if reputation is not None:
            value = REPUTATION_RECORD.decode(reputation)
            require(S.binding_of(value) == S.binding_of(self.run)
                and (value['participant_id'],value['incarnation']) == (pid,inc),D.REFUSED_BINDING)
        # Only original G Complete observations assign work to windows. The
        # signed head must already contain that work at or after the end of
        # the COMPLETE original history, never a recent sliding suffix.
        record,proven = self._proven(rows,member,settings,head,now_ms)
        admission = AdmissionSnapshot(pid,inc,member['admitted_unix_ms'],settings.record_cid,entry['ticket'],
            member['admitted_unix_ms']+settings.probation_ms,proven,record)
        return WeightSnapshot(admission,ejected,reputation)

    def _proven(self,rows,member,settings,head,now_ms):
        from mesh.identity.bootstrap_contributors import GenesisEvidence
        if 'bootstrap_contributors_cid' in self.run:
            bootstrap = GenesisEvidence.from_policy(self.ownership.policy, self.run, self._blob, member, now_ms=now_ms)
            if bootstrap is not None:
                return bootstrap,proven_record(member,bootstrap,settings,now_ms=now_ms,verify_completion=None)
        from mesh.discovery.source_schemas import validate_source_row
        pid,inc = member['participant_id'],member['incarnation']
        end = member['admitted_unix_ms']+settings.probation_ms
        width = settings.probation_window_s*1000
        final = end+settings.proven_windows*width
        if min(head['time_unix_ms'],now_ms) < final:
            return None,False
        combined = cbor.sorted_iarray([dict(domain=d,partition=p,k=k,row=v) for (d,p,k),v in rows.items()],('domain','partition','k'))
        windows = [[] for _ in range(settings.proven_windows)]
        used = set()
        for (d,p,k),raw in rows.items():
            if (d,p) != ('grants','0') or not k.startswith('cpu-work-observation/'):
                continue
            observation = S.CPU_WORK_OBSERVATION.decode(raw)
            if (observation['participant_id'],observation['incarnation']) != (pid,inc):
                continue
            validate_source_row(dict(domain=d,partition=p,k=k,row=raw),run_object=self.run,source_rows=combined)
            require((observation['participant_term'],observation['admitted_unix_ms']) ==
                (member['term'],member['admitted_unix_ms']),D.REFUSED_RECEIPT)
            require(observation['range_id'] not in used,D.REFUSED_REPLAY)
            used.add(observation['range_id'])
            i = (observation['completed_unix_ms']-end)//width
            if 0 <= i < len(windows):
                windows[i].append((observation['capture_seq'],ids.cid(raw)))
        if not all(windows): return None,False
        evidence = RecordEvidence(pid,inc,member['admitted_unix_ms'],
            tuple((i,min(work)[1]) for i,work in enumerate(windows)))
        accepted = dict(evidence.windows)
        proven = proven_record(member,evidence,settings,now_ms=now_ms,
            verify_completion=lambda cid,p,n,w:(p,n) == (pid,inc) and accepted.get(w) == cid)
        return evidence,proven
