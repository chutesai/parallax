"""Signed CPU policy adapter for the original planner's exact T13 effect."""
from dataclasses import dataclass
import time

from mesh.control import schema as S
from mesh.control.services.planner import Planner
from mesh.runtime import cpu_handoff as I
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass(frozen=True)
class CpuPlannerEligibility:
    participant_id: str
    incarnation: int
    policy: bytes


class CpuHandoffPlanner:
    def __init__(self,runtime,guard,ownership):
        self.r,self.guard,self.ownership = runtime,guard,ownership
        self.p=S.Partition(runtime.ro['run_id'],'ownership')
        from .cpu_handoff_source import CpuHandoffInputGuard
        self.planner=Planner(runtime.store,self.p,dict(v=1,**S.binding_of(runtime.ro)),guard,runtime.ro,
            read_blob=runtime._cpu_source_blob,verify_recovery=self.unavailable,reservation_for=self.unavailable,
            verify_policy=self.policy,verify_safe_point=self.safe_point,clock=runtime.clock,cpu_ownership=ownership,cpu_handoff_inputs=CpuHandoffInputGuard(runtime))

    @staticmethod
    def unavailable(*args):
        raise DynError(D.RETRY_UNAVAILABLE,'CPU exact handoff does not supply a failover/assignment proof')

    def policy(self,eligibility,policy,capacity):
        run=self.r.ro
        I.require(type(eligibility) is CpuPlannerEligibility and eligibility.policy == self.ownership.raw
            and eligibility.incarnation == 1 and capacity['participant_id'] == eligibility.participant_id,D.REFUSED_POLICY)
        I.subject(run,eligibility.participant_id)
        I.require(policy['v'] == 2 and policy['cpu_ownership'] == run['cpu_ownership']
            and policy['run_object_cid'] == ids.cid(self.ownership.policy.signed)
            and capacity['recovery_generation'] == 0
            and capacity['byte_limit'] == run['state_paging']['max_state_bytes']
            and capacity['block_limit'] == run['cpu_ownership']['max_blocks_per_subject'],D.REFUSED_POLICY)
        return True

    def safe_point(self,own,head,row):
        I.verify(row.value,run=self.r.ro,own=own,head_raw=cbor.encode(head),
            fetch=self.r._cpu_source_blob,now_ms=self.r.clock(),retain_pages=False)
        return True

    def start(self,signed):
        from types import SimpleNamespace
        from mesh.runtime.committed_reads import ReadBudget
        point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(signed)['body'])
        attempt=ids.sha256(signed)[:16].hex()
        r=self.r
        expiry=point['original_deadline_unix_ms']
        for pid in (point['participant_id'],point['target_pid']):
            subject=I.subject(r.ro,pid)
            measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
                subject['measurement'],subject['node_pubkey']).body_bytes)
            I.require(S.binding_of(measurement) == S.binding_of(r.ro)
                and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
                    (pid,1,r.ro['execution_profile']),D.REFUSED_BINDING)
            I.require(measurement['not_before_unix_ms'] <= r.clock() < measurement['expiry_unix_ms'],D.REFUSED_DEADLINE)
            expiry=min(expiry,measurement['expiry_unix_ms'])
        deadline=time.monotonic()+max(0,expiry-r.clock())/1000
        local=getattr(r.store,'_local',None)
        inherited=getattr(local,'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        cancelled=getattr(local,'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:r._stop.is_set()
            or cancelled is not None and cancelled.is_set())
        budget=ReadBudget(deadline,cancel)
        # Decoding can only narrow this IO budget. The ORIGINAL planner
        # still authenticates the complete signed point, both participants
        # and global reservations inside its owning guarded transaction.
        # Either subject's original signed measurement also bounds the
        # owning CAS after its full builder has validated both subjects.
        # Retain its receipt/UNKNOWN outcome after a dispatched CAS.
        with r.store.request_deadline(deadline),r.store.request_cancellation(cancel):
            budget.check()
            return self.planner.handoff_start(0,point['own_term'],attempt_id=attempt,
                donor_pid=point['participant_id'],donor_inc=1,target_pid=point['target_pid'],target_inc=1,
                head_digest=point['head_digest'],safe_point_digest=ids.sha256(signed),
                donor_reservation_id='donor-'+attempt,target_reservation_id='target-'+attempt)
