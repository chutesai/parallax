"""T-47 copies of the actual accepted services policy in one control cluster.

A lagging destination is a predecessor, never service authority. Only this
named projection can run before the ordinary relay policy equality check; it
requires its own original E(policy-proj), current certified unfenced relay
session and the exact original signed committed source. Ordinary effects still refuse
until their complete local copy equals that source.
"""
from mesh.control import members as M, schema as S, txn as T
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def project(runtime, partition, guard):
    try:
        # A committed policy edge starts the original rank interval before
        # its copies and coherent head can release the trainers. Schedule
        # this complete T-47 operation in the existing bounded urgent queue;
        # its source, role, election, lease, fence and CAS checks still run.
        with runtime._head_lock.priority():
            return _project(runtime,partition,guard)
    except (T.Refuse,DynError) as exc:
        return T.Outcome(exc.status,detail=str(exc))


def _project(runtime, partition, guard):
    r, peer = runtime, runtime.node.peer_id
    M.require(r.ro['v'] == 2 and partition != r.services_partition, D.REFUSED_POLICY)
    M.require(guard.suffix == S.svc_key('policy-proj',partition)
        and S.LEADER_RECORD.decode(guard.value)['principal_peer_id'] == peer,D.RETRY_NOT_LEADER)
    # These comparisons are local-cluster CAS. A remote source needs its
    # authenticated cross-cluster projection protocol, never a substituted row.
    homes = {(e['domain'],e['partition']):e['cluster_id'] for e in r.plan.cluster_map['routes']}
    M.require({homes[partition.domain,partition.partition],homes['services','0'],homes['relays','0']}
        == {r.store.cluster_id},D.REFUSED_BINDING)
    source_key,destination_key = r.services_partition.key('policy'),partition.key('policy')
    hint,revision = r.store.get_many([source_key,destination_key])
    if hint[source_key] is not None and hint[destination_key] is not None \
            and hint[source_key].value == hint[destination_key].value:
        # Equality only schedules no work. It grants no service authority,
        # writes no effect and renews no lease. A real copy always repeats the
        # complete accepted source/role/clock/fence/lease validation below.
        return T.Outcome(D.OK,revision,detail='exact policy already installed')
    sources = r.current_sources
    with sources.verification_scope(),sources.cut() as accepted:
        value, source_rows = r.eligible_relays.policy_transition(r,accepted)
        row = source_rows[source_key]
        old,_ = r.store.get(destination_key)
        if old is not None and old.value == row.value:
            return T.Outcome(D.OK,revision,detail='exact policy already installed')
        deps = S.dependency_vector_bytes(cbor.sorted_iarray([dict(cid=cid,record=record) for cid,record in
            [(r.plan.run_object_cid,'run-object'),*S.run_policy_dependencies(r.ro)]],('cid',)))
        dependency_cid = ids.cid(deps)
        r.sink.put(dependency_cid,deps)
        semantic = dict(source_policy_seq=value['policy_seq'],source_digest=ids.sha256(row.value))
        q,scope = T.q_key('policy',value['policy_seq'],semantic['source_digest'].hex()),'policy'
        index = S.rest('replay','index',scope)

        def build(reads):
            previous = reads.get('policy')
            M.require(previous is not None,D.REFUSED_POLICY)
            before = S.POLICY_COPIES.decode(previous.value)
            S.validate_policy_binding(before,r.ro,r.plan.run_object_env)
            M.require(value['policy_seq'] > before['policy_seq'] and value['term'] > before['term'],
                D.REFUSED_PREDECESSOR)
            cursor = reads.decoded('source/policy',M.PROJECTION_CURSOR)
            M.require(cursor is None or value['policy_seq'] > cursor['floor_generation']
                and value['source_revision'] > cursor['source_revision'],D.REFUSED_PREDECESSOR)
            tx = T.Txn(partition).lineage(r.binding).leader(guard,service='policy-proj')
            tx.policy(previous,supported_versions=(2,))
            tx.row('source/policy',reads.get('source/policy'))
            from mesh.control.policy_decision import comparisons
            tx.compares.extend(comparisons(source_rows))
            tx.put('policy',row.value).put('source/policy',M.PROJECTION_CURSOR.encode(dict(v=1,
                term=1 if cursor is None else M.successor(cursor['term']),source_partition='0',
                source_lineage=r.binding['lineage_id'],source_generation=value['policy_seq'],
                source_revision=value['source_revision'],source_digest=ids.sha256(row.value),
                floor_generation=value['policy_seq'],heartbeat_seq=0,fresh_until=0,
                dependencies=dependency_cid,lease_generation=0)))
            tx.charge_replay(scope,reads.get(index),live_window=r.ro['replay_window_keys'],
                source_lineage=r.binding['lineage_id'])
            tx.receipt(q,T.payload_hash(semantic),'OK',r.binding)
            return tx

        out = T.commit(r.store,partition,q=q,phash=T.payload_hash(semantic),
            read_suffixes=['policy','source/policy',index],build=build,attempts=1)
        return out
