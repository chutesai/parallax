"""N's actual T2 source: unchanged FIFO/probation/proven/ejection rules."""
from mesh.control import genesis as G,members as M,schema as S
from mesh.control.services.cpu_screen import KEY,verify
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.cpu_trained_screen import CpuTrainedScreenSource
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


class CpuFaaScreenSource:
    def __init__(self,source,name):
        L.work_policy(source.runtime.ro)
        require(name in ('indexer','router'),D.REFUSED_BINDING)
        self.source,self.run,self.name=source,source.runtime.ro,name
        self.original=CpuTrainedScreenSource(self.run,ownership=source.ownership,fetch=source.blobs.read)

    def keys(self):
        keys=[KEY,'source/'+KEY,'root/aggregation/'+self.name]
        for subject in self.run['cpu_execution']['subjects']:
            keys.extend(self.source.ownership.keys(subject['participant_id'],1))
        return tuple(dict.fromkeys(keys))

    def seen(self,reads):
        key='root/aggregation/'+self.name
        require(reads.partition.key(key) in reads.rows,D.REFUSED_RECEIPT)
        root=reads.decoded(key,S.RETENTION_ROOT)
        if root is None:return frozenset()
        require(root['root_kind'] == 'aggregation' and root['object'] == self.name,D.REFUSED_BINDING)
        raw=self.original._blob(root['cid'])
        require(ids.sha256(raw) == root['source_decision'],D.REFUSED_DIGEST)
        prior=S.FAA_AGGREGATION_SET.decode(raw)
        require(S.binding_of(prior) == S.binding_of(self.run) and prior['object_id'] == self.name,D.REFUSED_BINDING)
        raw=self.original._blob(prior['replay_history_cid'])
        history=cbor.decode(raw)
        require(type(history) is list and all(type(row) is list and len(row) == 2
            and ids.is_hex64(row[0]) and type(row[1]) is bytes and len(row[1]) == 32 for row in history),D.REFUSED_REPLAY)
        require(history == sorted(history) and len(history) == len({tuple(row) for row in history}),D.REFUSED_REPLAY)
        return frozenset(tuple(row) for row in history)

    def snapshot(self,tx,reads,pid,inc,*,now_ms):
        return self.snapshots(tx, reads, ((pid, inc),), now_ms=now_ms)[pid, inc]

    def snapshots(self, tx, reads, identities, *, now_ms=None):
        """Verify the single signed T58 cut and each requested member at this observation."""
        require(identities and len(set(identities)) == len(identities), D.REFUSED_BINDING)
        require(reads.partition.domain == 'services' and reads.partition.partition == '0' and tx.p == reads.partition,
            D.REFUSED_BINDING)
        for key in self.keys():
            require(reads.partition.key(key) in reads.rows,D.REFUSED_RECEIPT)
            tx.row(key,reads.get(key))
        for pid, inc in identities:
            self.source.ownership.authorize(tx, reads, self.run, pid, inc,
                now_ms=self.source.runtime.clock() if now_ms is None else now_ms)
        cluster=S.CLUSTER_GENESIS.decode(self.source.ownership.policy.cluster_genesis)
        cert=G.CONTROL_SERVICE_CERT.decode(envelope.verify('control-service-cert',
            self.original._blob(cluster['control_service_cert_cid']),self.source.ownership.policy.root_pubkey).body_bytes)
        observed = self.source.runtime.clock() if now_ms is None else now_ms
        require(cert['lineage_id'] == self.run['lineage_id'] and 'sign-head' in cert['caps']
            and cert['not_before_unix_ms'] <= observed <= cert['not_after_unix_ms'], D.CERT_INVALID)
        row=reads.get(KEY)
        require(row is not None,D.RETRY_UNAVAILABLE)
        source,head,rows=verify(row.value,run=self.run,fetch=self.original._blob,control_key=cert['subject_pubkey'])
        cursor=reads.decoded('source/'+KEY,M.PROJECTION_CURSOR)
        require(cursor is not None and (cursor['source_partition'],cursor['source_lineage'],cursor['source_generation'],
            cursor['floor_generation'],cursor['source_revision'],cursor['source_digest'],cursor['dependencies']) ==
            ('0',self.run['lineage_id'],source['source_generation'],source['source_generation'],source['source_revision'],
             source['source_digest'],source['dependencies']),D.REFUSED_PREDECESSOR)
        require(head['policy_cid'] == ids.cid(reads.get('policy').value),D.HEAD_STALE)
        decisions = {}
        policy = S.POLICY_COPIES.decode(reads.get('policy').value)
        for pid, inc in identities:
            observed = self.source.runtime.clock() if now_ms is None else now_ms
            require(cert['not_before_unix_ms'] <= observed <= cert['not_after_unix_ms'], D.CERT_INVALID)
            require(0 <= observed-head['time_unix_ms'] <= self.run['timing']['T_stale'], D.HEAD_STALE)
            if now_ms is None:
                self.source.ownership.authorize(tx, reads, self.run, pid, inc, now_ms=observed)
            current_source=reads.decoded('src/member/'+pid,M.SOURCE_MEMBER)
            require(current_source is not None,D.REFUSED_AUTH)
            member_raw=self.original._blob(ids.CID_PREFIX+current_source['source_digest'])
            member=M.PARTICIPANT_RECORD.decode(member_raw)
            require(rows.get(('members','0','part/'+pid)) == member_raw
                and (member['participant_id'],member['incarnation'],member['status']) == (pid,inc,'live')
                and not member.get('pending_revoke_id'),D.REFUSED_AUTH)
            # Shared admission reader: original post-probation history or exact
            # separately authenticated genesis trust. A measurement or elapsed
            # timer cannot create either authority.
            decisions[pid, inc] = self.original._decision(rows, head, member, policy, observed)
        return decisions
