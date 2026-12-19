"""Externally rooted final departure, with the original complete T03/T06 reader.

The donor's exit signature supplies no observer key or departure permission.
The independent observer must be the exact authenticated run's live adopter;
all original handoff, source, session, fence and retirement receipts still run.
"""
from mesh.control import schema as S
from mesh.runtime import cpu_departure as P
from mesh.runtime.committed_reads import require
from mesh.wire import envelope
from mesh.wire.status import DynStatus as D


FINAL = S.Schema('cpu-node-drain-exit', (
    S.F('v',S.UINT), S.F('participant_id',S.HEX64), S.POS_UINT('incarnation'),
    S.F('proof',S.BSTR,max_len=S.CONTROL_BYTES),
    S.F('observer_pubkey',S.BSTR,check=lambda key: require(len(key)==32,D.REFUSED_BINDING)),
    S.F('pids',S.ARRAY,elem=S.F('pid',S.UINT),max_len=8),
    *(S.F(key,S.BOOL) for key in ('training_stopped','session_stopped','authorization_lost','clean_leave')),
    S.F('revoke_id',S.HEX32)))


def verify_exit_record(run,signed,*,participant_id,incarnation):
    """Authenticate the donor's final record against the sealed participants."""
    require(participant_id==run['cpu_ownership']['initial_holder'] and incarnation==1,D.REFUSED_AUTH)
    subjects={s['participant_id']:s for s in run['cpu_execution']['subjects']}
    require(participant_id in subjects,D.REFUSED_AUTH)
    body=FINAL.decode(envelope.verify('cpu-node-drain-exit',signed,
        subjects[participant_id]['node_pubkey']).body_bytes)
    require((body['participant_id'],body['incarnation'])==(participant_id,incarnation)
        and all(body[key] is True for key in
            ('training_stopped','session_stopped','authorization_lost','clean_leave')),D.REFUSED_AUTH)
    target=next((pid for pid in subjects if pid!=participant_id),None)
    require(target is not None and body['observer_pubkey']==subjects[target]['node_pubkey'],D.REFUSED_AUTH)
    require(body['pids'] and body['pids']==sorted(set(body['pids']))
        and all(type(pid) is int and pid>1 for pid in body['pids']),D.REFUSED_STATE)
    return body,target


def verify(oracle,checked,signed,*,participant_id,incarnation,deadline):
    run=oracle.run
    body,target=verify_exit_record(run,signed,participant_id=participant_id,incarnation=incarnation)
    require((target,1) in checked.native_subjects,D.REFUSED_AUTH,
        'the actual live adopter must supply its original native reads')
    cut=oracle.committed_cut(checked,participant_id=target,incarnation=1,deadline=deadline)
    proof=P.verify_proof(body['proof'],cut)
    request=P.verify_request(proof['request'],run)
    require(proof['revoke_id']==body['revoke_id']
        and (proof['participant_id'],proof['incarnation'])==(participant_id,incarnation)
        and cut._rows.get(('members','0',P.proof_key(request)))==body['proof'],D.REFUSED_RECEIPT)
    cut._participant_fences();cut._check_current()
    return body,proof
