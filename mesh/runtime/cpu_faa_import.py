"""Elected services T-58 import of actual signed CPU FAA work and packet copies."""
import os
import time

from mesh.control import members as M,schema as S,txn as T
from mesh.control.services.cpu_work_batch import key_for
from mesh.runtime import cpu_lifecycle as L,cpu_faa_packets as F
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


def work_key(work):return 'productive-work/'+work['work_id'].hex()
def receipt_key(work):return S.rest('receipt','faa-packet',work['work_id'].hex(),0)
def cert_key(work):return 'cpu-faa-work-cert/'+work['work_id'].hex()


def cursor_matches(cursor,batch,run,*,domain='services'):
    expected = S.cpu_batch_steps(run, domain)
    require(batch['source_generation'] == expected and cursor is not None and
        (cursor['source_partition'],cursor['source_lineage'],cursor['source_generation'],
         cursor['source_revision'],cursor['source_digest'],cursor['floor_generation'],cursor['dependencies']) ==
        ('0',run['lineage_id'],expected,batch['source_revision'],batch['source_digest'],expected,batch['dependencies']),D.REFUSED_PREDECESSOR)


def hint_path(runtime,work):
    return runtime.sink.directory/('cpu-faa-packet.'+work['work_id'].hex()+'.cbor')


def retain_hint(runtime,*,signed_work,signed_metadata,receipts):
    """Caller verified its original ingress. This immutable hint grants no CAS."""
    from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
    L.work_policy(runtime.ro)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(signed_work)['body'])
    require(S.binding_of(work) == S.binding_of(runtime.ro),D.WRONG_RUN)
    body=cbor.encode(dict(v=1,work=signed_work,metadata=signed_metadata,receipts=receipts))
    require(len(body) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
    # Full replay and both receipt signatures are independently repeated by
    # the elected importer. A file name is scheduling, never authorization.
    F.receipt_set(runtime.binding,signed_work,signed_metadata,receipts)
    path=hint_path(runtime,work)
    if path.exists():
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= S.CONTROL_BYTES
            and path.read_bytes() == body,D.PAYLOAD_FORK,'original CPU FAA import changed signed bytes/copies')
    else:
        atomic_write(path,body)
        # After durable two-copy ingress, interrupt the local elected
        # importer's idle sleep. Projection still validates the original
        # signed copies and current election before its T58 transaction.
        runtime._service_wakes['services', 'source-proj'].set()
    return ids.cid(body)


class CpuFaaWorkProjection:
    def __init__(self,runtime,partition,guard):
        L.work_policy(runtime.ro)
        require(partition.domain == 'services' and partition.partition == '0',D.REFUSED_BINDING)
        T.require_service(guard,partition,'source-proj')
        self.r,self.p,self.guard=runtime,partition,guard
        self.source=runtime.composition.inputs.faa.canonical_source

    def _retire_completed(self, path, journal_path, retained, work, batch, rs_raw, out):
        """Remove only scheduling input for an independently proved commit.

        Keep the original signed hint/boot/deadline in its durable journal.
        A new pure outcome read cannot renew or authorize that mutation.
        """
        r, run = self.r, self.r.ro
        require(out.ok and type(out.receipt) is dict, D.REFUSED_RECEIPT)
        hint_raw = retained['hint']
        payload = dict(v=1, **S.binding_of(run), kind='cpu-faa-work-import', hint=hint_raw)
        phash = T.payload_hash(payload)
        receipt = S.OPERATION_RECEIPT.validate(out.receipt)
        keys = (work_key(work), 'source/'+work_key(work), receipt_key(work), cert_key(work))
        require(S.binding_of(receipt) == S.binding_of(run)
            and receipt['q'] == T.q_key('copy', phash.hex()) and receipt['payload_hash'] == phash
            and receipt['result'] == 'OK' and set(keys) <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k]
                for k in ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
        end = time.monotonic()+run['limits']['rpc_query_deadline_ms']/1000
        with r.store.request_deadline(end):
            reads = T.read(r.store, self.p, keys)
        rows = [reads.get(key) for key in keys]
        require(all(row is not None for row in rows), D.REFUSED_RECEIPT)
        hint = cbor.decode(hint_raw)
        require(rows[0].value == S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work)
            and rows[2].value == rs_raw
            and rows[3].value == F.certificate(hint['work'], hint['metadata']), D.REFUSED_RECEIPT)
        expected_cursor=M.PROJECTION_CURSOR.encode(dict(v=1,term=1,source_partition='0',
            source_lineage=run['lineage_id'],source_generation=work['source_generation'],
            source_revision=work['source_revision'],source_digest=batch['source_digest'],
            floor_generation=work['source_generation'],dependencies=work['dependencies'],
            heartbeat_seq=0,fresh_until=0,lease_generation=0))
        require(rows[1].value == expected_cursor, D.REFUSED_PREDECESSOR)
        require(all(row.mod_revision == out.revision for row in rows), D.REFUSED_RECEIPT)
        require(journal_path.is_file() and not journal_path.is_symlink()
            and journal_path.stat().st_size <= 2*S.CONTROL_BYTES
            and journal_path.read_bytes() == cbor.encode(retained), D.PAYLOAD_FORK)
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= S.CONTROL_BYTES
            and path.read_bytes() == hint_raw, D.PAYLOAD_FORK)
        path.unlink()
        fd = os.open(path.parent, os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)

    def project(self,pid,name):
        # One original T58 request owns only bounded immutable decode/hash
        # calculations. The elected loop has no RPC decoding scope. Repeat
        # every signature, live source/fence, lease, deadline and CAS check;
        # retain no authorization or computation across separate effects.
        with cbor.decoding_scope():
            return self._project(pid,name)

    def _project(self,pid,name):
        from mesh.runtime import cpu_faa_work as W
        from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        r,run=self.r,self.r.ro
        require(name in ('indexer','router') and pid in {s['participant_id'] for s in run['cpu_execution']['subjects']},D.REFUSED_ROLE)
        batch_key=key_for(pid,1)
        batch_row=r.store.get(self.p.key(batch_key))[0]
        if batch_row is None:return None
        batch=S.CPU_WORK_BATCH.decode(batch_row.value)
        work_id=W.work_identity(run,name,pid,batch['work_cids'])
        path=r.sink.directory/('cpu-faa-packet.'+work_id.hex()+'.cbor')
        if not path.exists():return None
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
        hint_raw=path.read_bytes()
        hint=cbor.decode(hint_raw)
        require(type(hint) is dict and set(hint) == {'v','work','metadata','receipts'} and hint['v'] == 1,D.REFUSED_BINDING)
        work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(envelope.open_envelope(hint['work'])['body'])
        require((work['work_id'],work['participant_id'],work['incarnation'],work['name']) ==
            (work_id,pid,1,name),D.REFUSED_BINDING)
        rs_raw=F.receipt_set(r.binding,hint['work'],hint['metadata'],hint['receipts'])
        rs=E_receipt(rs_raw)
        copies=[S.rest('relay-copy',peer) for peer in rs['replica_ids']]
        wk,rk,ck=work_key(work),receipt_key(work),cert_key(work)
        source_key='source/'+wk
        payload=dict(v=1,**S.binding_of(run),kind='cpu-faa-work-import',hint=hint_raw)
        phash=T.payload_hash(payload)
        q=T.q_key('copy',phash.hex())
        journal_path=r.sink.directory/('cpu-faa-import.'+work_id.hex()+'.cbor')
        if journal_path.exists():
            require(journal_path.is_file() and not journal_path.is_symlink()
                and journal_path.stat().st_size <= 2*S.CONTROL_BYTES,D.REFUSED_LIMIT)
            retained=cbor.decode(journal_path.read_bytes())
            require(type(retained) is dict and set(retained) == {'hint','deadline','boot'}
                and retained['hint'] == hint_raw,D.PAYLOAD_FORK)
            resolved=T.resolve_unknown(r.store,self.p,q,phash,attempts=1)
            if resolved.ok:
                self._retire_completed(path,journal_path,retained,work,batch,rs_raw,resolved)
                return resolved
            require(resolved.status == D.UNKNOWN_COMMIT,resolved.status)
        else:
            retained=dict(hint=hint_raw,deadline=cbor.f64be(time.monotonic()+run['limits']['rpc_submit_deadline_ms']/1000),
                boot=OwnerRpcJournal._boot_identity())
            atomic_write(journal_path,cbor.encode(retained))
        deadline=cbor.from_f64be(retained['deadline'])
        require(retained['boot'] == OwnerRpcJournal._boot_identity() and time.monotonic() < deadline,D.UNKNOWN_COMMIT,
            'retain original FAA source import host clock, bytes and deadline')
        replay='replay/index/source-copy'
        keys=['lineage','policy','genesis','route','faa/'+name,batch_key,'source/'+batch_key,wk,source_key,rk,ck,replay,
            *copies,*self.source.ownership.keys(pid,1)]
        def build(reads):
            require(time.monotonic() < deadline and r.clock() < work['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
            tx=T.Txn(self.p).lineage(dict(v=1,**S.binding_of(run))).leader(self.guard,service='source-proj')
            T.effect_policy(tx,reads,run,self.source.ownership.policy,r._cpu_source_blob)
            policy=reads.decoded('policy',S.POLICY_COPIES)
            require(policy['run_status'] == 'TRAINING',D.REFUSED_STATE)
            self.source.ownership.authorize(tx,reads,run,pid,1,now_ms=r.clock())
            genesis=reads.decoded('genesis',S.GENESIS_INSTALL)
            route=reads.decoded('route',S.ROUTE_RECORD)
            require(genesis is not None and route is not None and genesis['state'] == 'COMPLETE'
                and S.binding_of(genesis) == S.binding_of(run)
                and genesis['run_object_cid'] == route['run_object_cid'] == ids.cid(self.source.ownership.policy.signed)
                and route['route_generation'] == run['route_generation'],D.REFUSED_POLICY)
            tx.row('genesis',reads.get('genesis')).enabled(reads.get('route'))
            row=reads.get(batch_key)
            require(row is not None and ids.cid(row.value) == work['assignment_cid'],D.REFUSED_PREDECESSOR)
            batch=S.CPU_WORK_BATCH.decode(row.value)
            require((batch['participant_id'],batch['incarnation']) == (pid,1),D.REFUSED_BINDING)
            cursor_matches(reads.decoded('source/'+batch_key,M.PROJECTION_CURSOR),batch,run)
            def fetch(cid):return row.value if cid == ids.cid(row.value) else r._cpu_source_blob(cid)
            packet=fetch(work['payload_cid'])
            produced,metadata=F.validate_packet(hint['work'],hint['metadata'],packet,run=run,
                batch_raw=row.value,policy_raw=reads.get('policy').value,fetch=fetch,
                control_key=r.plan.control_service_pubkey,now_ms=r.clock())
            current=reads.decoded('faa/'+name,S.FAA_RECORD_V2)
            require(current is not None and current['settlement'] == 'canonical'
                and (current['term'],current['version']) == (1,0)
                and all(metadata[k] == current[k] for k in
                    ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')),D.REFUSED_PREDECESSOR)
            for key in F.verify_receipts(reads,rs_raw,hint['work'],hint['metadata'],binding=r.binding,fetch=fetch):
                tx.row(key,reads.get(key))
            for key in (batch_key,'source/'+batch_key,'faa/'+name):tx.row(key,reads.get(key))
            require(all(reads.get(k) is None for k in (wk,source_key,rk,ck)),D.REFUSED_DUPLICATE)
            for cid,raw in produced.objects.items():r.sink.put(cid,raw)
            for raw in (produced.work,hint['work'],hint['metadata'],rs_raw):r.sink.put(ids.cid(raw),raw)
            cursor=M.PROJECTION_CURSOR.encode(dict(v=1,term=1,source_partition='0',source_lineage=run['lineage_id'],
                source_generation=work['source_generation'],source_revision=work['source_revision'],
                source_digest=batch['source_digest'],floor_generation=work['source_generation'],
                dependencies=work['dependencies'],heartbeat_seq=0,fresh_until=0,lease_generation=0))
            cert=F.certificate(hint['work'],hint['metadata'])
            F.verify_certificate(cert,run=run)
            tx.absent(wk).absent(source_key).absent(rk).absent(ck)
            tx.put(wk,produced.work).put(source_key,cursor).put(rk,rs_raw).put(ck,cert)
            tx.charge_replay('source-copy',reads.get(replay),live_window=run['limits']['replay_window_keys'],
                source_lineage=run['lineage_id'])
            require(time.monotonic() < deadline and r.clock() < work['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
            tx.receipt(q,phash,'OK',dict(v=1,**S.binding_of(run)))
            return tx
        with r.store.request_deadline(deadline):
            out=T.commit(r.store,self.p,q=q,phash=phash,read_suffixes=keys,build=build)
        if out.ok:self._retire_completed(path,journal_path,retained,work,batch,rs_raw,out)
        return out


def E_receipt(raw):
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    return RECEIPT_SET.decode(raw)
