"""Accepted-cut provenance for original CPU FAA work and transport codecs."""
from mesh.control import schema as S
from mesh.runtime import cpu_lifecycle as L,cpu_faa_work as W,cpu_faa_packets as F
from mesh.runtime.cpu_faa_import import cert_key,work_key
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


def source_rows(rows):
    require(type(rows) is list,D.REFUSED_RECEIPT)
    S.snapshot_bytes(rows)
    return {r['k']:r['row'] for r in rows if (r['domain'],r['partition']) == ('services','0')}


def work_source(raw,*,run,rows):
    return _verify_work(raw, run, rows, None)


def _verify_work(raw, run, rows, by_key, *, batch_services=None):
    L.work_policy(run)
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(raw)
    if by_key is None:
        by_key = source_rows(rows) if batch_services is None else batch_services()
    require(by_key.get(work_key(work)) == raw and cert_key(work) in by_key,D.REFUSED_RECEIPT)
    _,bound,meta=F.verify_certificate(by_key[cert_key(work)],run=run)
    require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(bound) == raw,D.REFUSED_BINDING)
    bk=S.rest('cpu-work-batch',work['participant_id'],work['incarnation'])
    require(bk in by_key and ids.cid(by_key[bk]) == work['assignment_cid'],D.REFUSED_RECEIPT)
    batch=S.CPU_WORK_BATCH.decode(by_key[bk])
    require(S.binding_of(batch) == S.binding_of(run)
        and (batch['participant_id'],batch['incarnation'],batch['source_generation'],
            batch['input_tokens'],batch['productive_unmasked_tokens']) ==
            (work['participant_id'],work['incarnation'],3,24,21)
        and work['work_id'] == W.work_identity(run,work['name'],work['participant_id'],batch['work_cids'])
        and (work['input_tokens'],work['productive_unmasked_tokens'],work['capture_seq']) == (24,21,3)
        and work['source_head_cid'] == batch['source_head_cid']
        and work['source_vector_cid'] == batch['source_vector_cid']
        and work['source_revision'] == batch['source_revision']
        and meta['grant_context'] == ids.sha256(cbor.encode(batch['grant_cids'])),D.REFUSED_BINDING)
    from mesh.control import members as M
    cursor_raw=by_key.get('source/'+work_key(work))
    require(cursor_raw is not None,D.REFUSED_RECEIPT)
    cursor=M.PROJECTION_CURSOR.decode(cursor_raw)
    require((cursor['source_partition'],cursor['source_lineage'],cursor['source_generation'],
        cursor['floor_generation'],cursor['source_revision'],cursor['source_digest'],cursor['dependencies']) ==
        ('0',run['lineage_id'],3,3,batch['source_revision'],batch['source_digest'],work['dependencies'])
        and work['source_generation'] == 3 and work['dependency_vector_cid'] == work['dependencies'],
        D.REFUSED_PREDECESSOR)
    return work


class WorkSources:
    """Verify work against the services rows of one original source snapshot."""

    def __init__(self, combined, run):
        self._combined = combined
        self._run = run
        self._services = source_rows(combined)

    def verify(self, raw, *, run, rows):
        require(run is self._run and rows is self._combined, D.REFUSED_BINDING)
        return _verify_work(raw, run, rows, self._services)

    def export(self, add):
        L.work_policy(self._run)
        for key,raw in self._services.items():
            if not key.startswith('productive-work/'):continue
            work=self.verify(raw, run=self._run, rows=self._combined)
            cert_raw=self._services[cert_key(work)]
            cert,_,_=F.verify_certificate(cert_raw,run=self._run)
            add(ids.cid(raw),'productive-work-evidence',raw)
            add(ids.cid(cert_raw),'cpu-faa-work-cert',cert_raw)
            add(ids.cid(cert['work']),'cpu-faa-signed-work',cert['work'])
            add(ids.cid(cert['metadata']),'faa-packet',cert['metadata'])
            # The signed work still cites its TRAINING policy after a drain order
            # replaces the current head's policy.
            add(work['policy_cid'], 'policy-copy')
            add(work['payload_cid'],'faa-packet-data')
            add(work['measurement_cid'],'productive-mask')
            vector=add(work['dependencies'],'source-dependency-vector')
            deps=cbor.decode(vector)
            S.dependency_vector_bytes(deps)
            for dep in deps:add(dep['cid'],dep['record'])


def export_dependencies(combined,*,run_object,add):
    WorkSources(combined, run_object).export(add)


def validate(record,value,*,run,rows):
    """Full source-bound binary codec; no untyped raw-blob acceptance arm."""
    return _verify_record(record, value, run, rows, None)


def _verify_record(record, value, run, rows, by_key, *, batch_services=None):
    L.work_policy(run)
    if by_key is None:
        by_key = source_rows(rows) if batch_services is None else batch_services()
    if record == 'cpu-faa-work-cert':
        raw=cbor.encode(value)
        _,work,_=F.verify_certificate(raw,run=run)
        require(by_key.get(cert_key(work)) == raw,D.REFUSED_RECEIPT)
        _verify_work(by_key.get(work_key(work)), run, rows, by_key)
        return
    if record in ('cpu-faa-signed-work','faa-packet'):
        raw=cbor.encode(value)
        found=[]
        for key,cert_raw in by_key.items():
            if not key.startswith('cpu-faa-work-cert/'):continue
            cert,work,_=F.verify_certificate(cert_raw,run=run)
            if cert['work' if record == 'cpu-faa-signed-work' else 'metadata'] == raw:
                _verify_work(by_key.get(work_key(work)), run, rows, by_key)
                found.append(work['work_id'])
        require(len(set(found)) == 1,D.REFUSED_RECEIPT)
        return
    require(record in ('productive-mask','faa-packet-data') and type(value) is bytes,D.REFUSED_BINDING)
    matches=[]
    for key,raw in by_key.items():
        if not key.startswith('productive-work/'):continue
        work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(raw)
        cid=work['measurement_cid' if record == 'productive-mask' else 'payload_cid']
        if cid == ids.cid(value):matches.append(_verify_work(raw, run, rows, by_key))
    require(bool(matches),D.REFUSED_RECEIPT)
    for work in matches:
        if record == 'productive-mask':
            require(len(value) == 24 and value == bytes([1]*7+[0])*3
                and sum(value) == work['productive_unmasked_tokens'],D.REFUSED_DIGEST)
        else:
            require(len(value) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
            kernel=W.KERNELS[work['name']]
            packet=kernel.decode_packet(value)
            node_id=sorted(s['participant_id'] for s in run['cpu_execution']['subjects']).index(work['participant_id'])
            require((packet['run_id'],packet['generation'],packet['node_id'],packet['packet_id'],packet['base_version']) ==
                (run['run_id'],run['lineage_id'],node_id,work['work_id'].hex(),0)
                and ids.sha256(value) == work['payload_digest']
                and cbor.f64be(W.measure_norm(work['name'],value)) == work['norm'],D.REFUSED_DIGEST)
            counts=packet['query_counts' if work['name'] == 'indexer' else 'T']
            require(counts == {'embedding-prefix':21},D.REFUSED_DIGEST)
            if work['name'] == 'router':
                require(packet['source_step'] == 3 and packet['source_tokens'] == 21,D.REFUSED_DIGEST)
