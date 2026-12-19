"""Original N T-24 inputs from actual imported CPU G/FAA work and r=2 copies.

These methods are mounted on CpuFaaSeeds' trained source. They never commit a
canonical version. The elected N authority retains its own original RpcAuth,
request/deadline, queue/replay accounting, signatures and same-CAS guards.
"""
from mesh.control import schema as S,txn as T
from mesh.control.services.cpu_work_batch import key_for
from mesh.runtime import cpu_faa_work as W,cpu_faa_packets as F,cpu_lifecycle as L
from mesh.runtime.cpu_faa_import import cert_key,work_key,receipt_key,cursor_matches
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


class CpuFaaAdmission:
    def __init__(self,source):
        L.work_policy(source.runtime.ro)
        self.source,self.r,self.run=source,source.runtime,source.runtime.ro

    def _work_hint(self,pid,name,*,store=None):
        require(pid in {s['participant_id'] for s in self.run['cpu_execution']['subjects']}
            and name in W.KERNELS,D.REFUSED_BINDING)
        store=self.r.store if store is None else store
        batch=store.get(self.r.services_partition.key(key_for(pid,1)))[0]
        require(batch is not None,D.RETRY_UNAVAILABLE)
        batch=S.CPU_WORK_BATCH.decode(batch.value)
        return 'productive-work/'+W.work_identity(self.run,name,pid,batch['work_cids']).hex()

    def work_keys(self,pid,name,*,store=None):
        store=self.r.store if store is None else store
        key=self._work_hint(pid,name,store=store)
        row=store.get(self.r.services_partition.key(key))[0]
        require(row is not None,D.RETRY_UNAVAILABLE)
        work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(row.value)
        require(work_key(work) == key and (work['participant_id'],work['incarnation'],work['name']) == (pid,1,name),
            D.REFUSED_BINDING)
        receipt=store.get(self.r.services_partition.key(receipt_key(work)))[0]
        require(receipt is not None,D.RETRY_UNAVAILABLE)
        from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
        rs=RECEIPT_SET.decode(receipt.value)
        return tuple(dict.fromkeys((key_for(pid,1),'source/'+key_for(pid,1),key,'source/'+key,
            cert_key(work),receipt_key(work),*[S.rest('relay-copy',peer) for peer in rs['replica_ids']],
            *self.source.ownership.keys(pid,1))))

    def work_keys_many(self,pids,name,*,store):
        """Discover original selectors at ONE real revision, never authority."""
        from types import SimpleNamespace
        require(0<len(pids)<=8 and len(set(pids))==len(pids),D.REFUSED_BINDING)
        p=self.r.services_partition
        batches=[p.key(key_for(pid,1)) for pid in pids]
        cache={};revision=0
        def get(key):
            nonlocal revision
            if key not in cache:
                if key in batches:keys=batches
                else:
                    # Every original hint/key/receipt validator below still
                    # runs against these exact rows. The temporary map lives
                    # only inside this one read-only selector discovery.
                    works=[p.key(self._work_hint(pid,name,store=selected)) for pid in pids]
                    if key in works:keys=works
                    else:
                        require(all(cache.get(k) is not None for k in works),D.RETRY_UNAVAILABLE)
                        keys=[p.key(receipt_key(S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(cache[k].value)))
                            for k in works]
                require(key in keys,D.REFUSED_BINDING)
                rows,actual=store.get_many(keys,revision=revision)
                require(set(rows)==set(keys) and type(actual) is int and actual>0
                    and (revision==0 or actual==revision),D.REFUSED_RECEIPT)
                revision=actual;cache.update(rows)
            return cache[key],revision
        selected=SimpleNamespace(get=get)
        return {pid:self.work_keys(pid,name,store=selected) for pid in pids}

    def work_for_request(self,request):
        work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(self.source.blobs.read(request['work_cid']))
        require(work['name'] == request['name'] and (work['participant_id'],work['incarnation'],work['seq'],
            work['base_version'],work['payload_cid'],work['payload_digest']) ==
            (request['participant_id'],request['incarnation'],request['seq'],request['base_version'],
             request['packet_cid'],request['packet_digest']),D.REFUSED_BINDING)
        return work

    def work_key(self,request):
        return work_key(self.work_for_request(request))

    def signed_work(self,request):
        work=self.work_for_request(request)
        row=self.r.store.get(self.r.services_partition.key(cert_key(work)))[0]
        require(row is not None,D.RETRY_UNAVAILABLE)
        cert,actual,_=F.verify_certificate(row.value,run=self.run)
        require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(actual) == S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work),D.REFUSED_BINDING)
        return cert['work']

    def base_key(self,request):
        # Only the first complete CPU auxiliary round is part of this recipe.
        # N compares the complete original selector with this current row;
        # a late old request refuses instead of reading another version.
        require(request['name'] in W.KERNELS and request['base_version'] == request['version'] == 0,D.REFUSED_PREDECESSOR)
        return 'faa/'+request['name']

    def admission_keys(self,request):
        self.base_key(request)
        require(request['incarnation'] == request['seq'] == 1,D.REFUSED_BINDING)
        # Obtain only key selectors before N's linearizable cut. Their values,
        # signed work, current AuthKey lease and fence are rechecked below.
        keys=['genesis','route',*self.source.ownership.keys(self.run['cpu_ownership']['initial_holder'],1)]
        for pid in self.participants(request):
            keys.extend(self.work_keys(pid,request['name']))
        return tuple(dict.fromkeys(keys))

    def participants(self,request,reads=None):
        # T24 admits an individual contributor. Waiting for the complete CPU
        # cohort belongs to canonical preparation; it cannot prevent the first
        # real admission. Retained queue members still enter this exact CAS.
        key='faa-pending/'+request['name']
        row=(self.r.store.get(self.r.services_partition.key(key))[0] if reads is None else reads.get(key))
        keys=[] if row is None else cbor.decode(self.source.blobs.read(S.FAA_PENDING_V2.decode(row.value)['entries_cid']))
        require(type(keys) is list and all(type(k) is str for k in keys),D.REFUSED_BINDING)
        parts=[key.split('/') for key in keys]
        require(all(len(p)==5 and p[:2] == ['faa-admit',request['name']] and p[3:]==['1','1'] for p in parts),
            D.REFUSED_BINDING)
        return tuple(sorted({request['participant_id'],*[part[2] for part in parts]}))

    def validate_work(self,reads,tx,pid,name):
        key=key_for(pid,1)
        batch_row=reads.get(key)
        require(batch_row is not None,D.REFUSED_RECEIPT)
        batch=S.CPU_WORK_BATCH.decode(batch_row.value)
        require(S.binding_of(batch) == S.binding_of(self.run)
            and (batch['participant_id'],batch['incarnation']) == (pid,1),D.REFUSED_BINDING)
        from mesh.control import members as M
        cursor_matches(reads.decoded('source/'+key,M.PROJECTION_CURSOR),batch,self.run)
        wid=W.work_identity(self.run,name,pid,batch['work_cids'])
        row=reads.get('productive-work/'+wid.hex())
        require(row is not None,D.REFUSED_RECEIPT)
        work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(row.value)
        cert_row=reads.get(cert_key(work))
        require(cert_row is not None,D.REFUSED_RECEIPT)
        cert,original,_=F.verify_certificate(cert_row.value,run=self.run)
        require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(original) == row.value and work['work_id'] == wid,D.REFUSED_BINDING)
        def fetch(cid):return batch_row.value if cid == ids.cid(batch_row.value) else self.source.blobs.read(cid)
        produced,metadata=F.validate_packet(cert['work'],cert['metadata'],fetch(work['payload_cid']),run=self.run,
            batch_raw=batch_row.value,policy_raw=reads.get('policy').value,fetch=fetch,
            control_key=self.r.plan.control_service_pubkey,now_ms=self.r.clock())
        cursor=reads.decoded('source/'+work_key(work),M.PROJECTION_CURSOR)
        require(cursor is not None and (cursor['source_lineage'],cursor['source_generation'],cursor['floor_generation'],
            cursor['source_revision'],cursor['source_digest'],cursor['dependencies']) ==
            (self.run['lineage_id'],3,3,batch['source_revision'],batch['source_digest'],work['dependencies']),D.REFUSED_PREDECESSOR)
        rs=reads.get(receipt_key(work))
        require(rs is not None,D.REFUSED_RECEIPT)
        for key in F.verify_receipts(reads,rs.value,cert['work'],cert['metadata'],binding=self.run,fetch=fetch):
            tx.row(key,reads.get(key))
        self.source.ownership.authorize(tx,reads,self.run,pid,1,now_ms=self.r.clock())
        for key in (key_for(pid,1),'source/'+key_for(pid,1),work_key(work),'source/'+work_key(work),
                cert_key(work),receipt_key(work)):
            require(reads.partition.key(key) in reads.rows,D.REFUSED_RECEIPT)
            tx.row(key,reads.get(key))
        return work,metadata,produced,cert

    def authorize_admission(self,tx,reads):
        require(tx.p == reads.partition == self.r.services_partition,D.REFUSED_BINDING)
        self.source.authorize(tx,reads)
        policy=reads.decoded('policy',S.POLICY_COPIES)
        require(policy is not None and policy['run_status'] == 'TRAINING',D.REFUSED_STATE)

    def conjoin_admission(self,tx,reads,request):
        self.authorize_admission(tx,reads)
        matched=[]
        for pid in self.participants(request,reads):
            work,metadata,_,_=self.validate_work(reads,tx,pid,request['name'])
            if pid == request['participant_id']:
                require(S.FAA_SUBMIT.validate(dict(metadata,v=1)) == request,D.REFUSED_BINDING)
                matched.append(work['work_id'])
        require(len(matched) == 1,D.REFUSED_BINDING)

    def pending(self,reads,successor,*,name=None):
        require(reads.partition == self.r.services_partition and type(successor) is tuple,D.REFUSED_BINDING)
        parts=[key.split('/') for key in successor]
        require(all(len(p)==5 and p[0]=='faa-admit' and p[1] in W.KERNELS and p[3:] == ['1','1'] for p in parts)
            and len({p[1] for p in parts}) <= 1,D.REFUSED_BINDING)
        if parts:
            require(name is None or name == parts[0][1],D.REFUSED_BINDING)
            name=parts[0][1]
        require(name in W.KERNELS,D.REFUSED_BINDING)
        require(successor == tuple(sorted(set(successor))) and len(parts) <= len(self.run['cpu_execution']['subjects']),D.REFUSED_LIMIT)
        self.source.authorize(T.Txn(reads.partition),reads)
        works=[]
        guards=T.Txn(reads.partition)
        for part in parts:
            work,_,_,_=self.validate_work(reads,guards,part[2],name)
            works.append(work)
        # Queue serialization is read-only. The admission builder separately
        # conjoins every CPU source and live lease into its actual transaction.
        entries=self.source.blobs.put(cbor.encode(list(successor)))
        deps=S.dependency_vector_bytes(cbor.sorted_iarray([
            dict(cid=ids.cid(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)),record='productive-work-evidence')
            for work in works],('cid',)))
        old=reads.decoded('faa-pending/'+name,S.FAA_PENDING_V2)
        return S.FAA_PENDING_V2.encode(dict(v=2,**S.binding_of(self.run),name=name,
            term=1 if old is None else old['term']+1,entries_cid=entries,entries_digest=ids.sha256(cbor.encode(list(successor))),
            count=len(successor),source_cid=entries,dependencies=self.source.blobs.put(deps)))

    def replicate_packet(self,cid,raw):
        require(type(raw) is bytes and ids.cid(raw) == cid,D.REFUSED_DIGEST)
        matches=[]
        for name,kernel in W.KERNELS.items():
            try:packet=kernel.decode_packet(raw)
            except (ValueError,TypeError,KeyError):continue
            require(0 <= packet['node_id'] < len(self.run['cpu_execution']['subjects']),D.REFUSED_BINDING)
            pid=sorted(s['participant_id'] for s in self.run['cpu_execution']['subjects'])[packet['node_id']]
            keys=['lineage','policy','genesis','route',*self.work_keys(pid,name)]
            reads=T.read(self.r.store,self.r.services_partition,keys)
            work,_,_,_=self.validate_work(reads,T.Txn(reads.partition),pid,name)
            require(work['payload_cid'] == cid,D.REFUSED_RECEIPT)
            matches.append(name)
        require(len(matches) == 1,D.REFUSED_RECEIPT)
        return True
