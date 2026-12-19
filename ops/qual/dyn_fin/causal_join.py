"""Original proof of possession, signed Join reply/certificate and membership."""
from mesh.control import members as M,schema as S,txn as T
from mesh.identity.join import _request_schema
from mesh.participant.rpc import verify_join_reply
from mesh.runtime.committed_reads import require
from mesh.wire import envelope,ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal import CheckedCut
from ops.qual.dyn_fin.causal_receipt import committed_receipt_bytes


def verify(cut,*,participant_id,request,reply):
    require(type(cut) is CheckedCut,D.REFUSED_AUTH)
    _, outcome = verify_snapshot_join(cut.run, cut.rows, cut.control_pubkey, cut.trust_store,
        participant_id=participant_id, request=request, reply=reply)
    return dict(participant_id=participant_id,incarnation=1,request_cid=ids.cid(request),reply_cid=ids.cid(reply),
        certificate_cid=ids.cid(outcome.reply['join_cert']),source_head_cid=cut.head_cid)


def verify_snapshot_join(run, rows, control_key, trust, *, participant_id, request, reply):
    """Match both signed messages to membership and the original Join transaction."""
    subject=next((s for s in run['cpu_execution']['subjects'] if s['participant_id']==participant_id),None)
    require(subject is not None,D.REFUSED_AUTH)
    member_raw = rows.get(('members', '0', 'part/'+participant_id))
    require(member_raw is not None, D.REFUSED_RECEIPT)
    member=M.PARTICIPANT_RECORD.decode(member_raw)
    proof=envelope.verify('join-request',request,subject['node_pubkey']).body
    _request_schema(proof)
    require(S.binding_of(proof)==S.binding_of(run)
        and (proof['node_pubkey'],ids.sha256(proof['launch_nonce']),proof['launch_generation'],proof['package_digest'])==
        (member['node_pubkey'],member['launch_nonce_digest'],member['launch_generation'],member['package_digest'])
        and member['participant_id']==participant_id and member['incarnation']==1 and member['status']=='live'
        and not member.get('pending_revoke_id'),D.REFUSED_BINDING)
    fences={(participant_id,1)} if any(key==f'fence/{participant_id}/1' for _,_,key in rows) else set()
    outcome=verify_join_reply(reply,control_pubkey=control_key,trust=trust,
        binding=S.binding_of(run),participant_id=participant_id,node_pubkey=subject['node_pubkey'],
        launch_generation=member['launch_generation'],capacity_classes=set(run['allowed_capacity_classes']),fenced=fences)
    require((outcome.reply['incarnation'],outcome.reply['composer_base'],outcome.reply['composer_count'],
        outcome.certificate['capacity_class'])==(member['incarnation'],member['composer_base'],member['composer_count'],
        member['capacity_class']),D.REFUSED_BINDING)
    generation = member['launch_generation']
    q = T.q_key('join', participant_id, generation)
    receipt_raw = committed_receipt_bytes(rows, 'members', '0', q, 'T01')
    require(rows.get(('members', '0', S.rest('op', q))) == receipt_raw, D.REFUSED_RECEIPT,
        'expected the live T01 membership receipt')
    receipt = S.OPERATION_RECEIPT.decode(receipt_raw)
    # T01 installs the member, its original leased session and renewal owner,
    # and reserves this rank's composer allocation in the same decision.
    effects = {S.rest('part', participant_id), S.rest('sess', participant_id),
        S.rest('pterm', participant_id), S.rest('liveness', participant_id),
        S.rest('composer', participant_id, 1), 'composer/next', S.rest('replay', 'index', 'member.'+participant_id),
        S.rest('join', participant_id, generation), S.rest('token', member['token_id']),
        S.rest('join-artifact', ids.cid(reply))}
    require(S.binding_of(receipt) == S.binding_of(run) and receipt['q'] == q
        and receipt['result'] == 'OK' and receipt['payload_hash'] == T.payload_hash(M.join_semantics(proof))
        and outcome.certificate['token_id'] == member['token_id']
        and effects.issubset(receipt['affected_keys'])
        and receipt['decision_digest'] == T.payload_hash({field: receipt[field] for field in
            ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT,
        'original Join receipt must commit this request and signed reply')
    return proof, outcome
