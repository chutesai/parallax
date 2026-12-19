"""Reopen the terminal replay set and accepted reference packets of the installed N round."""
import math

from mesh.control import schema as S, txn as T
from mesh.control.native_faa_paging import round_history
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def previous(cut, parent):
    from mesh.runtime.cpu_faa_packets import verify_receipts
    from mesh.runtime.fleet_faa import admission_record
    from mesh.runtime.fleet_native_faa_verifier import ServiceRows
    from mesh.runtime.native_faa_work_pages import read_packet
    from mesh.runtime.native_faa_work_source import original_import
    from mesh.runtime.fleet_native_faa import accepted_version
    from mesh.runtime.native_faa_round_bundle import proposal_schema, verify_projected
    from mesh.runtime.native_faa_round_screen import vector

    run, record = cut._run, parent.value
    name = record['name']
    rows = {k:raw for (d,p,k), raw in cut._rows.items() if (d,p) == ('services','0')}
    require(parent.raw == rows.get('faa/'+name), D.REFUSED_PREDECESSOR)
    if record['version'] == 0:
        require(record['term'] == 1 and record['round'] == record['accepted_count'] == 0 and
                record['settlement'] == 'canonical' and 'base' not in record and
                record['accepted_set_cid'] == ids.cid(cbor.encode([])) and
                'root/aggregation/'+name not in rows, D.REFUSED_PREDECESSOR)
        return frozenset(), None

    require(round_history(run), D.REFUSED_POLICY)
    accepted_version(cut, parent, name)
    staged = verify_projected(rows, run, name)
    aggregate = S.FAA_AGGREGATION_SET.decode(staged['aggregation'])
    proposal = proposal_schema(run, record['version']).decode(staged['proposal'])
    require(proposal['aggregation_cid'] == ids.cid(staged['aggregation']) and
            (aggregate['object_id'], aggregate['round_id'], aggregate['term']) ==
            (name, record['round'], record['term']), D.REFUSED_RECEIPT)
    history = cbor.decode(cut.blob(aggregate['replay_history_cid']))
    S.aggregation_replay_history(history)
    seen = frozenset(tuple(row) for row in history)
    entries = {(e['participant_id'], e['incarnation'], e['sequence']):e for e in aggregate['entries']}
    vectors, weights, accepted = [], [], []
    for raw in proposal['requests']:
        cut._check_current()
        request = S.FAA_SUBMIT.decode(raw)
        pid, inc, seq = request['participant_id'], request['incarnation'], request['seq']
        entry = entries.pop((pid, inc, seq), None)
        work = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(cut.blob(request['work_cid']))
        wid = work['work_id'].hex()
        original, metadata, index = original_import(run, rows, wid, cut.blob)
        q = T.q_key('faa-admit', name, pid, inc, seq)
        receipt = cut.record('services', 'op/'+q, S.OPERATION_RECEIPT).value
        cert = S.NATIVE_FAA_WORK_CERT_V2.decode(rows['native-faa-work-cert/'+wid])
        verify_receipts(ServiceRows(cut), rows[S.rest('receipt','faa-packet',wid,0)], cert['work'],
                        cert['metadata'], binding=cut.binding, fetch=cut.blob)
        require(original == work and request == dict(metadata, v=1) and request['name'] == name and
                S.binding_of(receipt) == cut.binding and receipt['q'] == q and receipt['result'] == 'OK' and
                receipt['payload_hash'] == T.payload_hash(request) and
                {S.rest('faa-admit',name,pid,inc,seq),'faa-pending/'+name} <= set(receipt['affected_keys']) and
                receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                    ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
        raw_admission = S.FAA_ADMISSION_V2.encode(admission_record(cut.binding, request))
        require(entry is not None and entry['admission_digest'] == ids.sha256(raw_admission) and
                (pid, request['packet_digest']) in seen and entry['packet_digest'] == request['packet_digest']
                and entry['actual_tokens'] == request['actual_tokens'], D.REFUSED_RECEIPT)
        packet = read_packet(index, run, cut.blob, boundary=cut._check_current)
        require(ids.cid(packet) == request['packet_cid'] and ids.sha256(packet) == entry['packet_digest'],
                D.REFUSED_DIGEST)
        accepted.append(dict(participant_id=pid, incarnation=inc, seq=seq, packet_digest=entry['packet_digest']))
        if entry['weight']:
            vectors.append(vector(name, packet))
            weights.append(entry['weight'])
    require(not entries and ids.cid(cbor.encode(cbor.sorted_iarray(accepted, ('participant_id','incarnation','seq'))))
            == record['accepted_set_cid'], D.REFUSED_RECEIPT)
    mass = sum(weights)
    require(mass > 0 and len({len(v) for v in vectors}) == 1, D.REFUSED_QUORUM)
    reference = tuple(math.fsum(x * w for x, w in zip(column, weights, strict=True)) / mass
                      for column in zip(*vectors, strict=True))
    require(all(math.isfinite(x) for x in reference), D.REFUSED_LIMIT)
    cut._check_current()
    return seen, reference
