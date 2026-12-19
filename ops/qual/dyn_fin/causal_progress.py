"""Join -> original Issue/G3/Complete -> signed heartbeat, under one live cut.

Only this observer's original verifiers create a ProgressObservation. It is
immutable observed history, never a permission to submit or renew an effect.
The upload, FAA installs, E2, handoff and departure remain separate premises
of full M1 acceptance.
"""
from dataclasses import dataclass
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal import CheckedCut
from ops.qual.dyn_fin.causal_join import verify as verify_join
from ops.qual.dyn_fin.causal_work import verify as verify_work
from ops.qual.dyn_fin.causal_heartbeat import verify as verify_heartbeat


@dataclass(frozen=True, init=False)
class ProgressObservation:
    participant_id: str
    checked: object
    native_source: bytes
    request: bytes
    reply: bytes
    heartbeat: bytes
    certificate_cid: bytes
    range_ids: tuple
    completion_cids: tuple
    before_parameters: bytes
    after_parameters: bytes
    numerical_digest: bytes
    heartbeat_sequence: int
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use causal_progress.verify')


def verify(oracle, checked, *, participant_id, request, reply, heartbeat, deadline, native_source=None):
    require(type(checked) is CheckedCut and checked.run_env == oracle.run_env
        and (participant_id, 1) in checked.native_subjects, D.REFUSED_AUTH)
    require(all(type(raw) is bytes for raw in (request, reply, heartbeat)), D.RECORD_REJECTED)
    if native_source is not None:
        require(type(native_source) is bytes and ids.sha256(native_source) == checked.native_source_digest,
            D.REFUSED_DIGEST, 'progress must retain the exact verified native export')
    cut = oracle.committed_cut(checked, participant_id=participant_id, incarnation=1, deadline=deadline)
    _live_cut(cut)
    joined = verify_join(checked, participant_id=participant_id, request=request, reply=reply)
    work = verify_work(checked, participant_id)
    progress = verify_heartbeat(checked, heartbeat, participant_id=participant_id)
    steps = S.cpu_qualification_steps(oracle.run)
    require(work['auxiliary_work'] and work['steps'] == steps and work['input_tokens'] == 8*steps
        and work['productive_unmasked_tokens'] == 7*steps
        and (joined['participant_id'], joined['incarnation']) == (work['participant_id'], work['incarnation'])
            == (progress['participant_id'], progress['incarnation']) == (participant_id, 1)
        and progress['numerical_digest'] == work['numerical_digest']
        and progress['completion_cids'] == work['completion_cids']
        and len(set(work['range_ids'])) == len(set(work['completion_cids'])) == steps
        and joined['request_cid'] == ids.cid(request) and joined['reply_cid'] == ids.cid(reply), D.REFUSED_RECEIPT)
    _live_cut(cut)
    require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
    observed = object.__new__(ProgressObservation)
    fields = dict(participant_id=participant_id, checked=checked, native_source=native_source or b'',
        request=request, reply=reply, heartbeat=heartbeat,
        certificate_cid=joined['certificate_cid'], range_ids=tuple(work['range_ids']),
        completion_cids=tuple(work['completion_cids']), before_parameters=work['before_parameters'],
        after_parameters=work['after_parameters'], numerical_digest=work['numerical_digest'],
        heartbeat_sequence=progress['sequence'], observed_ns=time.monotonic_ns())
    for name, value in fields.items(): object.__setattr__(observed, name, value)
    return observed
