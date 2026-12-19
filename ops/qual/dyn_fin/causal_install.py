"""Independently consume an exact, signed physical E2 installation fact.

Original E/source/receipt validators still run. No local digest, unsigned
report, participant-selected key or masters-only capture can supply this row.
"""
import time

from mesh.control import schema as S
from mesh.control.services.genesis_producers import GenesisProducers
from mesh.runtime import fleet_cpu_state as C
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.runtime.committed_reads import require
from mesh.wire import envelope,ids
from mesh.wire.status import DynStatus as D


def signed_readback(oracle, signed, *, participant_id, source_cid):
    run = oracle.run
    subject=next((s for s in run['cpu_execution']['subjects'] if s['participant_id']==participant_id),None)
    require(subject is not None and participant_id!=run['cpu_ownership']['initial_holder'],D.REFUSED_AUTH)
    body=S.CPU_TRAINED_INSTALL.decode(envelope.verify('cpu-trained-install',signed,subject['node_pubkey']).body_bytes)
    require(body['steps'] == S.cpu_qualification_steps(run), D.REFUSED_BINDING,
        'receiver install step count differs from the signed CPU profile')
    require(S.binding_of(body)==S.binding_of(run) and body['source_head_cid']==source_cid
        and (body['participant_id'],body['incarnation'],body['run_object_cid'])==
            (participant_id,1,ids.cid(oracle.run_env)),D.REFUSED_BINDING)
    return subject, body


def check_physical_state(run, subject, body, raw, state):
    values,_=C.validate(state,run)
    require(body['state_digest']==state.state_digest and body['state_cid']==ids.cid(raw)
        and body['rank_digests']==list(state.rank_digests())
        and all(row['optimizer_steps']['steps']==S.cpu_qualification_steps(run) for row in values.values()),D.REFUSED_DIGEST)
    measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'],subject['node_pubkey']).body_bytes)
    require(measurement['not_before_unix_ms']<=body['observed_unix_ms']<measurement['expiry_unix_ms']
        and body['observed_unix_ms']<=time.time_ns()//1_000_000+run['timing']['max_skew'],D.REFUSED_DEADLINE)


def verify(oracle,checked,signed,raw,*,participant_id,deadline):
    run=oracle.run
    require((participant_id,1) in checked.native_subjects,D.REFUSED_AUTH,
        'the installer must supply the original authenticated native reads')
    require(type(raw) is bytes and 0<len(raw)<=run['state_paging']['max_state_bytes'],D.REFUSED_LIMIT)
    subject, body = signed_readback(oracle, signed, participant_id=participant_id, source_cid=checked.head_cid)
    cut=oracle.committed_cut(checked,participant_id=participant_id,incarnation=1,deadline=deadline)
    require(body['observed_unix_ms'] >= cut._head['time_unix_ms'] - run['timing']['max_skew'],
        D.HEAD_SKEW, 'install predates its signed source head')
    from mesh.runtime.fleet_cpu_capture import _live_cut
    _live_cut(cut)
    head=cut.head(0)
    require((head.value['term'],head.value['fold_seq'])==(1,2)
        and ids.sha256(head.raw)==body['head_digest'],D.REFUSED_PREDECESSOR)
    state=load_block(raw,geometry=C.geometry(run),block=0,expected_digest=body['state_digest'],state_type=BlockInstallState)
    check_physical_state(run, subject, body, raw, state)
    # The actual source reader repeats the complete original frame/page and
    # component-by-component comparison; no etcd MOD/lease is synthesized.
    from mesh.participant.reads import ParticipantReads
    reads=ParticipantReads(cut.keeper,binding=cut.binding,participant_id=participant_id,
        incarnation=1,timeout_s=run['limits']['rpc_query_deadline_ms']/1000)
    own=cut.ownership(0).value
    if (own['holder_pid'],own['holder_inc'],own['term'],own['state']) == (
            run['cpu_ownership']['initial_holder'],1,1,'ACTIVE'):
        GenesisProducers(reads).validate_installed_state(cut,state)
    else:
        from mesh.runtime.cpu_trained_source import current_target_state
        source,_,deadline,_=current_target_state(reads,cut,deadline=deadline)
        require(source.to_bytes()==raw,D.REFUSED_DIGEST)
    committed,_,receipts=checked.owner_state()
    require(committed.to_bytes()==raw,D.REFUSED_DIGEST)
    cut._participant_fences();cut._check_current()
    require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
    return dict(participant_id=participant_id,state=raw,head=head.raw,receipts=receipts,
        signed=signed,source_head_cid=body['source_head_cid'])
