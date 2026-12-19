"""The original T-46 decision supplies T-47 before a coherent new head exists.

This is a same-cluster protocol. A current, fully verified head supplies trust
and the predecessor; a certified signature AND the original quorum receipt
and commit revision supply the next policy. Readers compare every live source
row in their own original transaction. No decision authorizes ordinary work.
"""
from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import Cmp
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def key(policy):
    return S.rest('policy-decision', policy['policy_seq'])


def _successor(previous, value):
    M.require(previous['v'] == value['v'] == 2
        and S.binding_of(previous) == S.binding_of(value)
        and value['policy_seq'] == previous['policy_seq']+1
        and value['term'] == previous['term']+1
        and value['source_revision'] > previous['source_revision'], D.REFUSED_PREDECESSOR)
    allowed = {'policy_seq', 'term', 'source_revision'}
    edge = previous['run_status'], value['run_status']
    if edge[0] == edge[1] and edge[0] != 'CLOSED':
        allowed |= {'orders_cid', 'controls_cid'}
    else:
        M.require(edge in {('OPENING','GENESIS'), ('GENESIS','OPENING'),
            ('GENESIS','TRAINING'), ('TRAINING','DRAINING'), ('DRAINING','CLOSED')}, D.REFUSED_POLICY)
        allowed.add('run_status')
        if edge == ('GENESIS','TRAINING') and 'cpu_lifecycle' in previous:
            M.require('training_started_unix_ms' not in previous
                and type(value.get('training_started_unix_ms')) is int
                and value['training_started_unix_ms'] > 0,D.REFUSED_POLICY)
            allowed.add('training_started_unix_ms')
    M.require({k:v for k,v in previous.items() if k not in allowed}
        == {k:v for k,v in value.items() if k not in allowed}, D.REFUSED_POLICY)


def put_decision(tx, previous_raw, raw, *, q, phash, signer, binding):
    previous, value = [S.POLICY_COPIES.decode(b) for b in (previous_raw,raw)]
    _successor(previous,value)
    M.require(S.binding_of(value) == S.binding_of(binding), D.REFUSED_BINDING)
    body = dict(v=1, **S.binding_of(binding), previous_policy=previous_raw, policy=raw,
        q=q, payload_hash=phash)
    S.POLICY_DECISION.validate(body)
    suffix = key(value)
    tx.absent(suffix).put(suffix,envelope.sign('policy-decision',body,signer))


def comparisons(rows):
    out = []
    for k,row in rows.items():
        if row is None:
            out.append(Cmp(k,'VERSION','EQUAL',0))
        else:
            out.extend([Cmp(k,'MOD','EQUAL',row.mod_revision), Cmp(k,'VALUE','EQUAL',row.value),
                Cmp(k,'LEASE','EQUAL',row.lease)])
    return out


def read_source(runtime, accepted):
    """Return exact current services policy and rows to compare, or refuse.

    The head is CURRENT throughout the caller's cut. Intermediate decisions
    are authenticated data in a bounded predecessor chain, never old-head
    authority. A signature without its original same-commit receipt refuses.
    """
    r,p = runtime,runtime.services_partition
    homes = {(e['domain'],e['partition']):e['cluster_id'] for e in r.plan.cluster_map['routes']}
    M.require(set(homes.values()) == {r.store.cluster_id},D.REFUSED_BINDING,
        'policy decision requires the original same-cluster source protocol')
    rows,_ = r.store.get_many([p.key('lineage'),p.key('policy')])
    row = rows[p.key('policy')]
    M.require(rows[p.key('lineage')] is not None
        and S.LINEAGE_BINDING.decode(rows[p.key('lineage')].value) == r.binding
        and row is not None,D.REFUSED_BINDING)
    value = S.POLICY_COPIES.decode(row.value)
    S.validate_policy_binding(value,r.ro,r.plan.run_object_env)
    previous_raw = S.POLICY_COPIES.encode(accepted.policy)
    previous = accepted.policy
    if previous_raw == row.value:
        return value,rows
    count = value['policy_seq']-previous['policy_seq']
    M.require(0 < count <= r.ro['retained_head_window'],D.REFUSED_PREDECESSOR)
    for seq in range(previous['policy_seq']+1,value['policy_seq']+1):
        suffix = S.rest('policy-decision',seq)
        decision,_ = r.store.get(p.key(suffix))
        M.require(decision is not None,D.REFUSED_RECEIPT,'original signed policy decision absent')
        body = S.POLICY_DECISION.decode(envelope.verify('policy-decision',decision.value,
            r.plan.control_service_pubkey).body_bytes)
        M.require(S.binding_of(body) == S.binding_of(accepted.head)
            and body['previous_policy'] == previous_raw,D.REFUSED_BINDING)
        current = S.POLICY_COPIES.decode(body['policy'])
        S.validate_policy_binding(current,r.ro,r.plan.run_object_env)
        _successor(previous,current)
        M.require(current['policy_seq'] == seq,D.REFUSED_PREDECESSOR)
        receipt,_ = r.store.get(p.key(S.rest('op',body['q'])))
        M.require(receipt is not None and receipt.mod_revision == decision.mod_revision,
            D.REFUSED_RECEIPT,'policy decision lacks its original same-commit receipt')
        rec = S.OPERATION_RECEIPT.decode(receipt.value)
        digest = ids.sha256(cbor.encode({k:rec[k] for k in
            ('q','payload_hash','result','affected_keys')}))
        M.require(S.binding_of(rec) == S.binding_of(body) and rec['q'] == body['q']
            and rec['payload_hash'] == body['payload_hash'] and rec['result'] == 'OK'
            and rec['decision_digest'] == digest
            and {'policy',suffix} <= set(rec['affected_keys']),D.REFUSED_RECEIPT)
        if previous['run_status'] != current['run_status']:
            M.require('run-state' in rec['affected_keys'],D.REFUSED_RECEIPT)
        rows.update({decision.key:decision,receipt.key:receipt})
        previous,previous_raw = current,body['policy']
    M.require(previous_raw == row.value and row.mod_revision == decision.mod_revision,
        D.REFUSED_RECEIPT,'live policy differs from its original signed commit')
    return value,rows
