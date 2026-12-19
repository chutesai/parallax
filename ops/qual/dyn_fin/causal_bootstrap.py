"""Observe the finite R-BOOTSTRAP permission under an original live CPU cut.

Genesis trust is distinct from measured history and gives no hardware credit.
This component cannot replace G, positive terminal weights, FAA or M1 checks.
"""
import time

from mesh.control import members as M
from mesh.identity.bootstrap_contributors import GenesisEvidence
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_faa_replay import _policy


def verify(oracle, checked, *, participant_id, deadline):
    require(checked.run_env == oracle.run_env and (participant_id, 1) in checked.native_subjects, D.REFUSED_AUTH)
    cut = oracle.committed_cut(checked, participant_id=participant_id, incarnation=1, deadline=deadline)
    _live_cut(cut)
    member = M.PARTICIPANT_RECORD.decode(checked.row('members', '0', 'part/'+participant_id, M.PARTICIPANT_RECORD))
    now = time.time_ns()//1_000_000
    evidence = GenesisEvidence.from_policy(_policy(oracle, checked), oracle.run, checked.blob, member, now_ms=now)
    require(type(evidence) is GenesisEvidence and evidence.matches(member, now_ms=now), D.REFUSED_AUTH,
        'this live subject is outside the original finite genesis founding cohort')
    require(member['owner_eligibility'] is False, D.REFUSED_POLICY)
    cut._participant_fences(); cut._check_current()
    require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
    return dict(participant_id=participant_id, incarnation=1, trust_basis='genesis',
        authorization_cid=ids.cid(evidence.raw).hex(), hardware_owner_eligible=False)
