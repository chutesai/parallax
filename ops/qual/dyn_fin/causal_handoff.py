"""Independent full I/READY byte facts from an originally signed accepted cut.

This verifies a completed handoff, including an initial E1 component handoff.
M1 must additionally require productive E2/G3, committed departure, original
request denial and actual session/process closure. No local completion flag
or a successful byte comparison can supply those separate authorizations.
"""
from types import SimpleNamespace

from mesh.control import members as M,schema as S,txn as T
from mesh.runtime import cpu_handoff as I
from mesh.runtime.committed_reads import require
from mesh.runtime.dyn_ownership.receipts import validate_set
from mesh.runtime.owner_assignment import OWN_ROW
from mesh.runtime.backbone.dyn_handlers.publication import HEAD
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal import CheckedCut
from ops.qual.dyn_fin.causal_receipt import committed_receipt_bytes, verify_receipt_effects


def _verify_handoff_decisions(run, rows, home, transfer):
    """Replay the original CPU planner, donor seal and receiver activation decisions."""
    binding = S.binding_of(run)
    attempt = transfer['attempt_id']
    donor, target = transfer['from_pid'], transfer['to_pid']
    signed = rows.get(('ownership', home, 'safe-point/0'))
    require(type(signed) is bytes and ids.sha256(signed)[:16].hex() == attempt, D.REFUSED_ATTEMPT)
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(signed)['body'])
    require((point['participant_id'], point['incarnation'], point['target_pid'], point['target_inc']) ==
        (donor, 1, target, 1) and transfer['expected_own_term'] == point['own_term'] + 2,
        D.REFUSED_TERM, 'handoff terms or participants differ from the original donor point')
    donor_slot, target_slot = S.rest('donor-slot', donor), S.rest('target-slot', target)
    donor_reservation, target_reservation = 'donor-' + attempt, 'target-' + attempt
    common = {'own/0', 'xfer/0'}
    planner = dict(block=0, own_term=point['own_term'], effect='T-13', attempt_id=attempt,
        donor_pid=donor, donor_inc=1, target_pid=target, target_inc=1, head_digest=point['head_digest'],
        safe_point_digest=ids.sha256(signed), donor_reservation_id=donor_reservation,
        target_reservation_id=target_reservation)
    q = T.q_key('planner', 0, point['own_term'], 'T-13')
    decision = committed_receipt_bytes(rows, 'ownership', home, q, 'T13')
    verify_receipt_effects(decision, binding, q, T.payload_hash(planner),
        common | {donor_slot, target_slot, 'replay/index/planner.0'}, 'T13')

    ready_key = S.rest('ready', 0, attempt)
    seal_writes = {'root/xfer/0', 'root/last-manifest/0'}
    activation_writes = {ready_key, donor_slot, target_slot, S.rest('terminal-slot', donor_reservation),
        S.rest('terminal-slot', target_reservation)}
    for effect, kind, actor, raw, term, writes, transaction in (
            ('seal', 'manifest', donor, point['manifest'], point['own_term'] + 1, seal_writes, 'T14'),
            ('activate', 'ready', target, rows.get(('ownership', home, ready_key)),
             transfer['expected_own_term'], activation_writes, 'T16')):
        receipt_key = S.rest('receipt', kind, 0, attempt)
        replica_set = rows.get(('ownership', home, receipt_key))
        require(type(raw) is bytes and type(replica_set) is bytes, D.REFUSED_RECEIPT,
            f'{transaction} lacks its original envelope or replica receipts')
        q = T.q_key('handoff', 0, attempt, effect)
        _, digest = S.handoff_transaction_identity(dict(v=1, binding=binding, kind=effect,
            attempt_id=attempt, expected_own_term=term, q=q, payload=dict(block=0,
                participant_id=actor, incarnation=1, envelope=raw, receipt_set=replica_set)))
        decision = committed_receipt_bytes(rows, 'ownership', home, q, transaction)
        verify_receipt_effects(decision, binding, q, digest,
            common | writes | {receipt_key, 'replay/index/handoff.0'}, transaction)


def activated_transfer(run, rows, home):
    """Read the ownership and transfer records committed together by T16."""
    own_raw = rows.get(('ownership', home, 'own/0'))
    transfer_raw = rows.get(('ownership', home, 'xfer/0'))
    require(type(own_raw) is bytes and type(transfer_raw) is bytes, D.REFUSED_RECEIPT,
        'handoff activation requires both ownership records')
    own = OWN_ROW.decode(own_raw)
    transfer = S.ownership_schema('xfer', run).decode(transfer_raw)
    donor = run['cpu_ownership']['initial_holder']
    require(own['block'] == transfer['block'] == 0 and transfer['kind'] == 'handoff'
        and transfer['status'] == 'DONE' and not transfer['attempt_active']
        and (transfer['from_pid'], transfer['from_inc']) == (donor, 1)
        and transfer['to_pid'] != donor and transfer['to_inc'] == 1
        and own['state'] == 'ACTIVE' and 'xfer_attempt' not in own
        and (own['holder_pid'], own['holder_inc'], own['term']) ==
            (transfer['to_pid'], transfer['to_inc'], transfer['expected_own_term'] + 1)
        and 'manifest_cid' in transfer and own.get('retained_manifest_cid') == transfer['manifest_cid'],
        D.REFUSED_STATE, 'handoff activation requires the completed transfer and active receiver')
    _verify_handoff_decisions(run, rows, home, transfer)
    return own, transfer


def verify_handoff_receipts(run, rows, home, attempt, manifest_raw, ready_raw, ready, fetch):
    """Reopen both signed replica sets and their relay authorizations at handoff."""
    class Copies:
        def get(self, key):
            raw = rows.get(('ownership', home, key))
            return None if raw is None else SimpleNamespace(value=raw)

    manifest = S.ownership_schema('handoff-manifest', run).decode(envelope.open_envelope(manifest_raw)['body'])
    receipts = []
    for kind, payload, body in (('manifest', manifest_raw, manifest), ('ready', ready_raw, ready)):
        key = S.rest('receipt', kind, 0, attempt)
        receipt = rows.get(('ownership', home, key))
        require(type(receipt) is bytes, D.REFUSED_RECEIPT, 'missing handoff receipt set')
        validate_set(Copies(), receipt_set=receipt, binding=S.binding_of(run), kind=kind, block=0,
            attempt_id=attempt, raw=payload, body=body, read_blob=fetch)
        receipts.append(receipt)
    return receipts


def verify_handoff_state(run, own, transfer, signed, head_raw, fetch):
    """Reconstruct the donor pages and their E predecessor at the handoff cut."""
    require(type(signed) is bytes and type(head_raw) is bytes, D.REFUSED_RECEIPT,
        'missing signed donor safe point or ownership head')
    require(ids.sha256(signed)[:16].hex() == transfer['attempt_id'], D.REFUSED_ATTEMPT)
    donor = run['cpu_ownership']['initial_holder']
    # Only the original ACTIVE tuple can validate the historical donor point.
    # The current ACTIVE receiver and terminal attempt are verified by T16.
    original = dict(own, state='ACTIVE', holder_pid=donor, holder_inc=1, term=transfer['source_term'])
    point, state, _ = I.verify(signed, run=run, own=original, head_raw=head_raw, fetch=fetch, retain_pages=False)
    require((point['target_pid'], point['target_inc']) == (transfer['to_pid'], 1)
        and ids.cid(point['manifest']) == transfer['manifest_cid']
        and transfer['cut_fold_seq'] == HEAD.decode(head_raw)['fold_seq']
        and transfer['state_digest'] == state.state_digest, D.REFUSED_DIGEST)
    return point, state


def verify(cut):
    require(type(cut) is CheckedCut,D.REFUSED_AUTH)
    run=cut.run
    matches=[(p,raw) for (d,p,k),raw in cut.rows.items() if (d,k)==('ownership','xfer/0')]
    require(len(matches)==1,D.REFUSED_RECEIPT,'original handoff source required')
    home,_=matches[0]
    own,xfer=activated_transfer(run,cut.rows,home)
    donor=run['cpu_ownership']['initial_holder']
    state,head_raw,_=cut.owner_state()
    point, transferred = verify_handoff_state(run, own, xfer, cut.rows.get(('ownership', home, 'safe-point/0')),
        head_raw, cut.blob)
    require(transferred.to_bytes() == state.to_bytes(), D.REFUSED_DIGEST)
    ready_raw=cut.rows.get(('ownership',home,S.rest('ready',0,xfer['attempt_id'])))
    require(type(ready_raw) is bytes,D.REFUSED_RECEIPT,'original signed physical READY required')
    # The source row itself is Signed<READY>; its body uses the selected schema.
    ready=S.ownership_schema('ready',run).decode(envelope.verify('ready',ready_raw,
        I.subject(run,xfer['to_pid'])['node_pubkey']).body_bytes)
    expected=dict(**S.binding_of(run),block=0,attempt_id=xfer['attempt_id'],target_pid=xfer['to_pid'],target_inc=1,
        expected_own_term=xfer['expected_own_term'],manifest_cid=xfer['manifest_cid'],cut_fold_seq=xfer['cut_fold_seq'],
        rank_count=xfer['rank_count'],state_digest=state.state_digest)
    require(all(ready.get(k)==value for k,value in expected.items())
        and ready['rank_digests']==list(state.rank_digests())
        and xfer['ready_digest']==ids.sha256(cbor.encode(ready['rank_digests'])),D.REFUSED_RECEIPT)
    member=M.PARTICIPANT_RECORD.decode(cut.row('members','0','part/'+xfer['to_pid'],M.PARTICIPANT_RECORD))
    require((member['participant_id'],member['incarnation'],member['node_pubkey'],member['status'])==
        (xfer['to_pid'],1,I.subject(run,xfer['to_pid'])['node_pubkey'],'live')
        and not member.get('pending_revoke_id')
        and not any(key==f'fence/{xfer["to_pid"]}/1' for _,_,key in cut.rows),D.REFUSED_AUTH)

    receipts = verify_handoff_receipts(run, cut.rows, home, xfer['attempt_id'], point['manifest'],
        ready_raw, ready, cut.blob)
    # The install writer records the SEALED input. T16 changes the holder,
    # increments both terms and closes this transfer. Reverse only those
    # fields to identify the original journal row from the authenticated cut.
    sealed_own = dict(own, state='SEALED', holder_pid=donor, holder_inc=point['incarnation'],
        term=xfer['expected_own_term'], xfer_attempt=xfer['attempt_id'])
    sealed_xfer = dict(xfer, term=xfer['term'] - 1, status='OPEN', attempt_active=True)
    install_identity = cbor.encode(dict(own=OWN_ROW.encode(sealed_own),
        xfer=S.ownership_schema('xfer', run).encode(sealed_xfer), head=head_raw, model=point['model']))
    return dict(donor_pid=donor,target_pid=xfer['to_pid'],attempt_id=xfer['attempt_id'],
        cut_fold_seq=xfer['cut_fold_seq'],state=state.to_bytes(),state_digest=state.state_digest,
        manifest=point['manifest'],ready=ready_raw,install_identity=install_identity,
        receipt_sets=receipts,source_head_cid=cut.head_cid)
