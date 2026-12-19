"""Link a live-observed signed input to original E2 aggregation/state bytes.

Only an observation verified by this process while live can supply historical
input. The current cut still needs its original native/source authorization.
This component supplies neither FAA qualification nor whole-run acceptance.
"""
import time

from mesh.control import schema as S
from mesh.participant.backends.cpu_owner import CpuOwnerState
from mesh.runtime import fleet_cpu_state as C,fleet_state_pages as P
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.committed_reads import require
from mesh.runtime.cpu_trained_fold import with_intake
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_contribution_journal import ObservedContribution


def frame_served(block, frame, *, binding, signer):
    """Read the committed G sample from the frame named by this block head."""
    require(block['frame_cids'] == [ids.cid(frame)], D.REFUSED_DIGEST)
    header, payload = E.decode_frame(frame, signer)
    require(S.binding_of(header) == binding
        and all(header[key] == block[key] for key in ('block', 'term', 'fold_seq'))
        and block['frame_bindings'] == [E.frame_binding(header)]
        and block['chain_hash'] == header['chain_hash'], D.REFUSED_BINDING)
    return E._payload(payload)['clock']['served']


def accepted_entry(run, aggregate, pid, signed):
    """The single accepted E2 input must be the exact signed donor packet."""
    require(S.binding_of(aggregate) == S.binding_of(run), D.WRONG_RUN)
    require((aggregate['object_id'], aggregate['term'], aggregate['round_id']) == ('0', 2, 2)
        and aggregate['policy_cid'] == ids.cid(cbor.encode(run['aggregation_policy']))
        and len(aggregate['entries']) == 1, D.REFUSED_RECEIPT)
    tokens = 7*S.cpu_qualification_steps(run)
    entry = aggregate['entries'][0]
    require((entry['participant_id'], entry['incarnation'], entry['sequence']) == (pid, 1, 1)
        and entry['packet_digest'] == ids.sha256(signed) and entry['actual_tokens'] == tokens
        and 0 < entry['weight'] <= tokens, D.REFUSED_RECEIPT, 'E2 must accept the original signed donor packet')
    return entry


def verify_aggregation_input(run, aggregate, pid, signed, base_head, fetch):
    """Resolve the accepted input and its predecessor from the fold's own native cut."""
    entry = accepted_entry(run, aggregate, pid, signed)
    packet = CONTRIBUTION.decode(envelope.open_envelope(signed)['body'])
    require(fetch(ids.cid(signed)) == signed, D.REFUSED_DIGEST)
    payload = fetch(packet['payload_cid'])
    require(ids.sha256(payload) == packet['payload_digest'], D.REFUSED_DIGEST)
    require(S.CPU_TRAINED_CONTRIBUTION.decode(payload)['base_head'] == base_head, D.REFUSED_PREDECESSOR)
    accepted = cbor.encode([ids.cid(signed)])
    require(fetch(aggregate['accepted_set_cid']) == accepted
        and aggregate['accepted_set_digest'] == ids.sha256(accepted)
        and aggregate['decisions'] == [dict(packet_digest=ids.sha256(signed), participant_id=pid,
            incarnation=1, status=D.OK.value, weight=entry['weight'])]
        and fetch(aggregate['replay_history_cid']) == cbor.encode([[pid, packet['payload_digest']]]),
        D.REFUSED_RECEIPT)
    guards = cbor.decode(fetch(aggregate['dependencies']))
    prior = [row for row in guards if row.get('key') == 'head/0']
    require(len(prior) == 1 and prior[0].get('value') == base_head, D.REFUSED_PREDECESSOR)
    return entry, payload


def folded_capture(run, captured, base_head, block_raw, fetch, *, deadline=None):
    """Compare the fold journal's wire pages to the donor capture before pinning lineage."""
    donor = run['cpu_ownership']['initial_holder']
    signer = next(s['node_pubkey'] for s in run['cpu_execution']['subjects'] if s['participant_id'] == donor)
    prior, block = E.HEAD.decode(base_head), E.HEAD.decode(block_raw)
    streams = [dict(stream_id=donor, seq=1)]
    require((prior['term'], prior['fold_seq'], block['term'], block['fold_seq']) == (1, 1, 1, 2)
        and block['previous_head_digest'] == ids.sha256(base_head) and len(block['frame_cids']) == 1,
        D.REFUSED_PREDECESSOR)
    header, payload = E.decode_frame(fetch(block['frame_cids'][0]), signer)
    frame = E._payload(payload)
    require(header['prev_chain_hash'] == prior['chain_hash']
        and frame['prior_consumed_vector'] == prior['consumed_vector'] == []
        and frame['contribution_ids'] == frame['new_consumed_vector'] == block['consumed_vector'] == streams,
        D.REFUSED_BINDING)
    expected = with_intake(captured, run, streams)
    model = P.describe(frame['model'], run_object=run, block=0, term=1, fold_seq=2)
    require(model is not None, D.REFUSED_BINDING)
    P.read(model, fetch, run_object=run, expected=expected.to_bytes(), retain_pages=False, deadline=deadline)
    return CpuOwnerState._pin(expected, run, block_raw)


def verify(oracle,checked,observed,*,deadline):
    require(type(observed) is ObservedContribution and observed.checked.run_env==checked.run_env==oracle.run_env,
        D.REFUSED_AUTH,'original live contribution observation required')
    run=oracle.run
    pid=run['cpu_ownership']['initial_holder']
    subject=next(s for s in run['cpu_execution']['subjects'] if s['participant_id']==pid)
    require((pid,1) in checked.native_subjects and (pid,1) in observed.checked.native_subjects,D.REFUSED_AUTH)
    cut=oracle.committed_cut(checked,participant_id=pid,incarnation=1,deadline=deadline)
    _live_cut(cut)
    require(cut.policy().value['run_status']=='TRAINING',D.REFUSED_STATE)
    own=cut.ownership(0).value
    current=cut.head(0)
    require((own['holder_pid'],own['holder_inc'],own['term'],own['state'])==(pid,1,1,'ACTIVE')
        and (current.value['term'],current.value['fold_seq'])==(1,2),D.REFUSED_PREDECESSOR)
    packet=CONTRIBUTION.decode(envelope.verify('trunk-contribution',observed.signed,subject['node_pubkey']).body_bytes)
    value=S.CPU_TRAINED_CONTRIBUTION.decode(observed.payload)
    require((packet['participant_id'],packet['incarnation'],packet['sequence'])==(pid,1,1)
        and packet['payload_cid']==ids.cid(observed.payload)
        and packet['payload_digest']==ids.sha256(observed.payload),D.REFUSED_BINDING)
    home=cut._home(0)
    # E2 publishes block zero at the signed final numerical boundary, chunk zero.
    q=E.fold_q(pid, 1, S.cpu_qualification_steps(run), 0, partition=home)
    state,head_raw,receipts=checked.owner_state(expected_fold_q=q)
    require(head_raw==current.raw,D.REFUSED_BINDING)
    aggregate=cut.record('ownership','aggregation/0/2',S.AGGREGATION_SET,partition=home).value
    entry, payload_raw = verify_aggregation_input(run, aggregate, pid, observed.signed,
        value['base_head'], checked.blob)
    require(payload_raw == observed.payload, D.REFUSED_DIGEST, 'E2 signed input differs')
    descriptor=P.describe(value['model'],run_object=run,block=0,term=1,fold_seq=2)
    require(descriptor is not None,D.REFUSED_BINDING)
    raw,_=P.read(descriptor,observed.checked.blob,run_object=run,collect=True)
    captured=load_block(raw,geometry=C.geometry(run),block=0,expected_digest=ids.sha256(raw),state_type=BlockInstallState)
    expected=folded_capture(run,captured,value['base_head'],head_raw,checked.blob,deadline=deadline)
    require(state.to_bytes()==expected.to_bytes(),D.REFUSED_DIGEST,'E2 original lineage pin differs')
    cut._participant_fences();cut._check_current()
    require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
    return dict(participant_id=pid,contribution=observed.signed,payload=observed.payload,
        state=state.to_bytes(),head=head_raw,receipts=receipts,weight=entry['weight'],source_head_cid=checked.head_cid)
