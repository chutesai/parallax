"""Retain and authenticate the wire evidence of the installed stopped trainer."""
from mesh.control import members as M, schema as S
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.committed_reads import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_artifacts import decode_native_snapshot, native_health_reads, verify_health_response
from ops.qual.dyn_fin.causal_heartbeat import verify_progress_ack
from ops.qual.dyn_fin.causal_heartbeat_wire import verify_heartbeat_bytes
from ops.qual.dyn_fin.m1 import evidence_bytes


# Paths are fixed by the original controller, never selected by a receipt.
WIRE_LIMITS = dict(acknowledged_heartbeat=64 << 10, refused_heartbeat=64 << 10, heartbeat_auth=4096,
    progress_source=MAX_BYTES, health_source=MAX_BYTES, relay_health=S.READ_RESULT_V2.max_size)


def retain(directory, earlier, refusal):
    wire, health = refusal.attempt.wire, refusal.health
    directory.mkdir(mode=0o700)
    payloads = dict(acknowledged_heartbeat=earlier.heartbeat, refused_heartbeat=wire.heartbeat, heartbeat_auth=wire.rpc_auth,
        progress_source=earlier.source, health_source=health.source, relay_health=health.native_result)
    digests = {}
    for name, limit in WIRE_LIMITS.items():
        raw = payloads[name]
        require(type(raw) is bytes and 0 < len(raw) <= limit, D.REFUSED_LIMIT)
        with (directory/(name+'.cbor')).open('xb') as handle:
            handle.write(raw)
        digests[name+'_sha256'] = ids.sha256(raw).hex()
    return digests


def read(directory, row):
    return {name: evidence_bytes(directory, dict(path=name+'.cbor', sha256=row.get(name+'_sha256')),
        limit=limit) for name, limit in WIRE_LIMITS.items()}


def verify(directory, row, oracle):
    """Check historical signatures. The private process receipt supplies the observed IO outcome."""
    raw = read(directory, row)
    donor = oracle.run['cpu_ownership']['initial_holder']
    require(row.get('run_object_sha256') == ids.sha256(oracle.run_env).hex()
        and row.get('participant_id') == donor, D.REFUSED_BINDING)
    subject = next(s for s in oracle.run['cpu_execution']['subjects'] if s['participant_id'] == donor)
    heartbeat, _ = verify_heartbeat_bytes(oracle.run, subject, raw['heartbeat_auth'], raw['refused_heartbeat'])
    snapshot = decode_native_snapshot(oracle, raw['health_source'])
    head_env, head, rows, fetch, reads = snapshot
    peer = row.get('relay_peer')
    originals = []
    for item in native_health_reads(reads):
        if item['serving_peer'].hex() != peer:
            continue
        request = S.READ_REQUEST_V2.decode(item['request'])
        if request['participant_id'] != donor and request['incarnation'] == 1:
            originals.append(item)
    require(len(originals) == 1, D.REFUSED_RECEIPT, 'stopped trainer requires the original serving relay')
    verify_health_response(oracle, snapshot, originals[0], raw['relay_health'])
    from ops.qual.dyn_fin.causal_collect import check_head_order
    from ops.qual.dyn_fin.causal_rank_expiry import check_expiry_cut

    original, first, earlier_rows, earlier_blob, _ = decode_native_snapshot(oracle, raw['progress_source'])
    check_head_order(original, head_env)
    before = earlier_rows.get(('members', '0', 'sess/'+donor))
    require(before is not None, D.REFUSED_RECEIPT, 'numerical cutoff requires the original donor session')
    policy = S.POLICY_COPIES.decode(earlier_blob(first['policy_cid']))
    require(policy['run_status'] == 'TRAINING', D.REFUSED_STATE)
    session = M.SESSION_RECORD.decode(before)
    check_expiry_cut(oracle.run, session, policy['training_started_unix_ms'],
        first['time_unix_ms'], heartbeat, head, S.POLICY_COPIES.decode(fetch(head['policy_cid'])), rows)
    verify_progress_ack(oracle.run, subject, earlier_rows, session, raw['acknowledged_heartbeat'])
