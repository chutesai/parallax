"""Original signed heartbeat plus independent productive G and live source."""
import time

from mesh.control import members as M,schema as S
from mesh.control.liveness import LIVENESS_DELTA,RELAY_LEASE
from mesh.runtime.committed_reads import require
from mesh.wire import envelope
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal import CheckedCut
from ops.qual.dyn_fin.causal_work import verify as verify_work


def original_ack(cut,body,session):
    """A node signature is not an R1 acceptance receipt for that body.

    R1-LD writes the full body hash in the SAME original CAS as SessionRecord.
    Consume that exact retained row and its original relay registration; no
    producer flag, counter, later timestamp or heartbeat sequence substitutes.
    """
    require(type(cut) is CheckedCut,D.REFUSED_AUTH)
    verify_snapshot_ack(cut.rows, S.binding_of(cut.run), body, session)


def verify_snapshot_ack(rows, binding, body, session):
    """Check the R1 body against its committed delta and owning relay lease."""
    require(snapshot_ack_retained(rows, binding, body, session), D.REFUSED_RECEIPT,
        'exact original R1 heartbeat acceptance is absent')


def snapshot_ack_retained(rows, binding, body, session):
    """Return false only when no delta names the original signed sequence."""
    matches=[]
    for (domain,partition,key),raw in rows.items():
        if (domain,partition)!=('members','0') or not key.startswith('liveness-delta/'):continue
        delta=LIVENESS_DELTA.decode(raw)
        require(S.binding_of(delta)==binding
            and key==S.rest('liveness-delta',delta['relay_peer_id'].hex(),delta['slot']),D.REFUSED_BINDING)
        for entry in delta['entries']:
            if (entry['participant_id'],entry['incarnation'],entry['heartbeat_seq'])!=\
                    (body['participant_id'],body['incarnation'],body['sequence']):continue
            require(entry['payload_hash']==M.digest(body)
                and entry['owner_term']==session['liveness_owner_term']
                and delta['relay_peer_id']==session['liveness_owner']
                and 0<entry['fresh_until']<=session['fresh_until'],D.REFUSED_RECEIPT,
                'heartbeat differs from its original committed R1 body')
            peer=delta['relay_peer_id']
            registration_raw = rows.get(('members', '0', S.rest('liveness-relay', peer.hex())))
            relay_raw = rows.get(('relays', '0', S.rest('relay', peer.hex())))
            require(registration_raw is not None and relay_raw is not None, D.REFUSED_RECEIPT)
            registration=RELAY_LEASE.decode(registration_raw)
            relay=S.RELAY_RECORD.decode(relay_raw)
            require(registration['peer_id']==peer and registration['lease_id']==delta['lease_id']
                and (relay['peer_id'],relay['status'])==(peer,'active'),D.REFUSED_RECEIPT)
            matches.append(entry)
    require(len(matches) <= 1, D.REFUSED_RECEIPT, 'ambiguous original R1 heartbeat acceptance')
    return bool(matches)


def verify_progress_ack(run, subject, rows, session, signed):
    """Authenticate the exact R1 acknowledgment that established the donor's cutoff."""
    body = M.HEARTBEAT.decode(envelope.verify('heartbeat', signed, subject['node_pubkey']).body_bytes)
    binding = S.binding_of(run)
    require(S.binding_of(body) == binding
        and (body['participant_id'], body['incarnation']) == (subject['participant_id'], 1), D.REFUSED_BINDING)
    require(session['heartbeat_seq'] == body['sequence'] > 0 and session['rank_progress'] == body['rank_progress']
        and len(session['rank_progress']) == len(session['rank_progress_at']) == len(session['rank_baseline']) == 1,
        D.REFUSED_RECEIPT, 'acknowledged heartbeat differs from the original donor session')
    verify_snapshot_ack(rows, binding, body, session)
    return body


def verify(cut,signed,*,participant_id):
    require(type(cut) is CheckedCut,D.REFUSED_AUTH)
    run=cut.run
    steps = S.cpu_qualification_steps(run)
    subject=next((s for s in run['cpu_execution']['subjects'] if s['participant_id']==participant_id),None)
    require(subject is not None,D.REFUSED_AUTH)
    body=M.HEARTBEAT.decode(envelope.verify('heartbeat',signed,subject['node_pubkey']).body_bytes)
    require(S.binding_of(body)==S.binding_of(run)
        and (body['participant_id'],body['incarnation'],body['rank_progress']) == (participant_id,1,[steps]),D.REFUSED_BINDING)
    head=S.CONTROL_HEAD.decode(envelope.open_envelope(cut.head_env)['body'])
    policy=S.POLICY_COPIES.decode(cut.blob(head['policy_cid']))
    require(policy['run_status']=='TRAINING',D.REFUSED_STATE)
    member=M.PARTICIPANT_RECORD.decode(cut.row('members','0','part/'+participant_id,M.PARTICIPANT_RECORD))
    session=M.SESSION_RECORD.decode(cut.row('members','0','sess/'+participant_id,M.SESSION_RECORD))
    require((member['incarnation'],member['status'],member['node_pubkey'])==(1,'live',subject['node_pubkey'])
        and not member.get('pending_revoke_id') and session['incarnation']==1 and int(session['lease_id'])>0
        and not any(key==f'fence/{participant_id}/1' for _,_,key in cut.rows),D.REFUSED_AUTH)
    require(session['training_entitled'] and session['rank_progress']==[steps] and session['rank_baseline']==[0]
        and session['heartbeat_seq']>=body['sequence']>0,D.REFUSED_RECEIPT,
        'heartbeat must carry all signed post-release numerical boundaries')
    original_ack(cut,body,session)
    now=time.time_ns()//1_000_000
    require(session['fresh_until']>now and 0<session['rank_progress_at'][0]<=head['time_unix_ms']+run['timing']['max_skew']
        and -run['timing']['max_skew']<=now-body['time_unix_ms']<=run['timing']['T_hb_max']+run['timing']['max_skew'],D.HEAD_STALE)
    work=verify_work(cut,participant_id)
    return dict(participant_id=participant_id,incarnation=1,sequence=body['sequence'],rank_progress=[steps],
        source_head_cid=cut.head_cid,numerical_digest=work['numerical_digest'],completion_cids=work['completion_cids'])
