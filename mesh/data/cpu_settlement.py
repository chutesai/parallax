"""Authenticated v2 CPU source conjunct for the original G T31 algorithm.

Only the elected data service settles an irreversibly fenced incarnation.
No live participant authorization, measurement lifetime or productive credit
is granted by cleanup. The v1 algorithm/guards remain unchanged.
"""
from mesh.control import members as M,schema as S,txn as T
from mesh.wire.status import DynError,DynStatus as D


def require(ok,status=D.REFUSED_RECEIPT,detail='original CPU grants settlement source differs'):
    if not ok:raise DynError(status,detail)


def keys(pid,inc,rid):
    return [S.rest('src','member',pid),S.rest('source','member',pid),S.rest('pterm',pid),
        S.rest('auth',pid,inc),S.rest('revoke-ack',rid),'op/'+T.q_key('revoke',rid,'grants')]


def conjoin(authority,tx,reads,pid,inc,rid,fence):
    from mesh.control.services.cpu_execution import CpuExecution
    execution=authority.cpu_execution
    require(type(execution) is CpuExecution and execution.supports_work
        and execution.raw==S.RUN_OBJECTS.encode(authority.ro)
        and 2 in authority.supported_run_versions,D.REFUSED_POLICY)
    policy=execution.owner_policy.check(authority.ro,reads.get('policy'),execution.read_blob)
    require(policy is not None and policy['v']==2 and policy['cpu_execution']==authority.ro['cpu_execution'],D.REFUSED_POLICY)
    require(inc==1 and any(s['participant_id']==pid for s in authority.ro['cpu_execution']['subjects']),D.REFUSED_AUTH)
    conjoin_sources(authority,tx,reads,pid,inc,rid,fence)


def conjoin_sources(authority,tx,reads,pid,inc,rid,fence):
    """Original G fence/source/revoke-receipt conjunction, shared verbatim."""
    sk,ck,pk,ak,rk,qk=keys(pid,inc,rid)
    source=reads.decoded(sk,M.SOURCE_MEMBER)
    cursor=reads.decoded(ck,M.PROJECTION_CURSOR)
    term=reads.decoded(pk,M.PARTICIPANT_TERM)
    ack=reads.decoded(rk,M.PROJECTION_ACK)
    receipt=reads.decoded(qk,S.OPERATION_RECEIPT)
    require(all(value is not None for value in (source,cursor,term,ack,receipt)),
        detail='CPU settlement requires original source/cursor/pterm/ack/revoke receipt')
    digest=M.digest(fence)
    require((source['participant_id'],source['incarnation'],source['status'],source.get('revoke_id'),
            source.get('fence_digest'),source['source_digest'])==(pid,inc,'fenced',rid,digest,digest)
        and source['source_generation']>=fence['source_generation']
        and source['source_revision']>=fence['source_revision'],detail='CPU settlement original fenced source differs')
    require((cursor['source_partition'],cursor['source_lineage'],cursor['source_generation'],
            cursor['floor_generation'],cursor['source_revision'],cursor['source_digest'],cursor['fresh_until'])==
        ('0',authority.binding['lineage_id'],source['source_generation'],source['source_generation'],
            source['source_revision'],digest,0),D.REFUSED_PREDECESSOR)
    require((term['participant_id'],term['incarnation'],term['status'],term['participant_term'],
            term['source_generation'],term['source_revision'],term['source_digest'],term['role'],term['effect_scope'])==
        (pid,inc,'revoked',source['participant_term'],source['source_generation'],source['source_revision'],digest,'trainer','participant')
        and reads.get(ak) is None,D.REFUSED_AUTH)
    require(S.binding_of(ack)==S.binding_of(authority.binding) and ack['revoke_id']==rid
        and ack['destination']==authority.p.label and ack['fence_digest']==digest and ack['auth_deleted'] is True
        and (ack['floor_generation'],ack['source_revision'])==(source['source_generation'],source['source_revision'])
        and ack['decision_digest']==M.digest(dict(revoke_id=rid,affected_keys=ack['affected_keys'],fence_digest=digest))
        and all(key in ack['affected_keys'] for key in (ak,pk,S.rest('fence',pid,inc))),
        detail='CPU settlement original authorization deletion ack differs')
    q=T.q_key('revoke',rid,'grants')
    require(S.binding_of(receipt)==S.binding_of(authority.binding) and receipt['q']==q and receipt['result']=='OK'
        and receipt['payload_hash']==T.payload_hash(dict(fence=fence,destination=authority.p.label))
        and receipt['decision_digest']==T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')})
        and rk in receipt['affected_keys'],detail='CPU settlement original revoke operation receipt differs')
    for key in keys(pid,inc,rid):tx.row(key,reads.get(key))
