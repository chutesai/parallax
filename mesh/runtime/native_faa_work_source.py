"""Validate the original native N import in a combined services source cut."""
from mesh.control import members as M, native_training_source as N, schema as S, txn as T
from mesh.control.native_faa_paging import checkpoint_samples, validate, work_certificate_schema
from mesh.control.native_learner_roster import admit
from mesh.runtime import cpu_faa_packets as packets
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def import_keys(wid):
    wk = 'productive-work/' + wid
    return (wk, 'native-faa-work-cert/' + wid, S.rest('receipt', 'faa-packet', wid, 0),
            'source/' + wk, 'op/' + T.q_key('native-faa-work-import', wid))


def certificate(run, rows, wid):
    """Bind the signer, G projection, import decision and both packet copies."""
    validate(run)
    require(checkpoint_samples(run) and 'native_learner_roster' in run and ids.is_hex64(wid), D.REFUSED_POLICY)
    keys = import_keys(wid)
    wk, ck, rk, _, operation = keys
    q = operation.removeprefix('op/')
    require(all(type(rows.get(key)) is bytes for key in keys), D.REFUSED_RECEIPT)
    work = S.validate_productive_work(S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(rows[wk]))
    pid, inc = work['participant_id'], work['incarnation']
    admit(run, pid, inc)
    cert = work_certificate_schema(run).decode(rows[ck])
    pub = work['producer_pubkey']
    require(S.binding_of(cert) == S.binding_of(work) == S.binding_of(run) and
            cert['work_id'] == work['work_id'] == bytes.fromhex(wid) and ids.participant_id(pub) == pid,
            D.REFUSED_BINDING)
    require(envelope.verify('productive-work-evidence', cert['work'], pub).body_bytes == rows[wk],
            D.REFUSED_SIGNATURE)
    metadata = S.FAA_PACKET_METADATA.decode(envelope.verify('faa-packet', cert['metadata'], pub).body_bytes)
    require(S.binding_of(metadata) == S.binding_of(run) and
            all(metadata[k] == work[k] for k in ('name', 'participant_id', 'incarnation', 'seq', 'base_version',
                                                'rng_context')) and
            (metadata['work_cid'], metadata['work_digest'], metadata['packet_cid'], metadata['packet_digest'],
             metadata['actual_tokens']) == (ids.cid(rows[wk]), ids.sha256(rows[wk]), work['payload_cid'],
                                            work['payload_digest'], work['productive_unmasked_tokens']),
            D.REFUSED_DIGEST)
    source_key = N.key_for(pid, inc, work['capture_seq'])
    require(source_key in rows, D.REFUSED_RECEIPT)
    source = N.SOURCE.decode(rows[source_key])
    cursor = M.PROJECTION_CURSOR.decode(rows['source/' + wk])
    require(S.binding_of(source) == S.binding_of(run) and source['participant_id'] == pid and
            source['incarnation'] == inc and source['sequence'] == work['capture_seq'] and
            all(source[k] == work[k] for k in ('source_head_cid', 'source_vector_cid',
                                               'source_generation', 'source_revision')) and
            cursor['source_digest'] == source['source_digest'] and cursor['source_partition'] == '0' and
            cursor['source_lineage'] == work['lineage_id'] and cursor['dependencies'] == work['dependencies'] and
            cursor['source_generation'] == cursor['floor_generation'] == work['source_generation'] and
            cursor['source_revision'] == work['source_revision'], D.REFUSED_PREDECESSOR)
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    copies = RECEIPT_SET.decode(rows[rk])
    require(packets.receipt_set(run, cert['work'], cert['metadata'], copies['receipt_bytes']) == rows[rk],
            D.REFUSED_RECEIPT)
    receipt = S.OPERATION_RECEIPT.decode(rows['op/' + q])
    require(S.binding_of(receipt) == S.binding_of(run) and receipt['q'] == q and receipt['result'] == 'OK' and
            set(keys[:4]) <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
            T.payload_hash({k: receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}),
            D.REFUSED_RECEIPT)
    if cert['v'] == 2:
        from mesh.runtime.native_faa_work_import import identity
        body = dict(kind='native-faa-work-import', work=cert['work'], metadata=cert['metadata'],
                    index=cert['index'], dependencies=cert['dependencies'], receipts=rows[rk])
        measured, index, _, original_q, phash = identity(body, run)
        source_cids = sorted(set(index['source_pages']) | {d['cid'] for d in cbor.decode(cert['dependencies'])})
        require(source_cids == cert['source_cids'] and measured == work and original_q == q and receipt['payload_hash'] == phash, D.REFUSED_RECEIPT)
    return cert, work, metadata


def from_snapshot(run, combined, indexed, wid):
    require(combined is not None, D.REFUSED_RECEIPT)
    if indexed is None:
        indexed = {r['k']: r['row'] for r in combined if (r['domain'], r['partition']) == ('services', '0')}
    return certificate(run, indexed, wid)


def original_import(run, rows, wid, fetch):
    """Reopen exactly the body whose hash the elected source CAS retained."""
    from mesh.runtime.native_faa_work_import import identity
    cert, work, metadata = certificate(run, rows, wid)
    vector = fetch(work['dependencies'])
    require(type(vector) is bytes and ids.cid(vector) == work['dependencies'], D.REFUSED_DIGEST)
    entries = cbor.decode(vector)
    S.dependency_vector_bytes(entries)
    indexes = [e['cid'] for e in entries if e['record'] == 'native-faa-packet-pages']
    require(len(indexes) == 1, D.REFUSED_RECEIPT)
    index = fetch(indexes[0])
    require(type(index) is bytes and ids.cid(index) == indexes[0], D.REFUSED_DIGEST)
    request = dict(kind='native-faa-work-import', work=cert['work'], metadata=cert['metadata'],
                   receipts=rows[S.rest('receipt', 'faa-packet', wid, 0)], index=index, dependencies=vector)
    bound, descriptor, _, q, digest = identity(request, run)
    receipt = S.OPERATION_RECEIPT.decode(rows['op/' + q])
    require(bound == work and receipt['payload_hash'] == digest, D.REFUSED_RECEIPT)
    return work, metadata, descriptor
