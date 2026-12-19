"""Measured CPU caps and original global T-11.R handoff reservations.

These caps come from the separately signed CPU ownership policy. They never
set hardware eligibility. Both original live member sessions/fences and every
numerical safe-point binding are checked before reserving a global slot.
"""
import time
from types import SimpleNamespace

from mesh.control import members as M, schema as S, txn as T
from mesh.runtime import cpu_handoff as H
from mesh.runtime.committed_reads import ReadBudget
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


class CpuHandoffCapacityGuard:
    def __init__(self, runtime, signed, *, deadline):
        H.require('cpu_ownership' in runtime.ro, D.REFUSED_POLICY)
        self.r, self.signed, self.deadline = runtime, signed, deadline
        self.point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(signed)['body'])
        from mesh.control.services.planner import OWN
        p = S.Partition(runtime.ro['run_id'],'ownership')
        budget = self._budget(deadline)

        def check_point():
            budget.check()
            H.require(runtime.clock() < self.point['original_deadline_unix_ms'], D.REFUSED_DEADLINE)

        def bind_point(expiry):
            nonlocal budget
            # verify invokes this only after authenticating the donor and descriptor.
            budget = ReadBudget(min(budget.deadline, started + (expiry-now)/1000), budget.cancel)
            check_point()

        def fetch(cid):
            check_point()
            with runtime.store.request_deadline(budget.deadline):
                raw = runtime._cpu_source_blob(cid)
            check_point()
            return raw

        with runtime.store.request_deadline(budget.deadline), runtime.store.request_cancellation(budget.cancel):
            budget.check()
            reads = T.read(runtime.store,p,['own/0','head/0'])
            own, head = reads.decoded('own/0',OWN), reads.get('head/0')
            H.require(own is not None and head is not None and own['state'] == 'ACTIVE',D.REFUSED_STATE)
            started, now = time.monotonic(), runtime.clock()
            H.verify(signed,run=runtime.ro,own=own,head_raw=head.value,
                fetch=fetch,now_ms=now,bound_page_reads=bind_point,retain_pages=False)
            check_point()
        self.pids = (self.point['participant_id'], self.point['target_pid'])
        self.attempt = ids.sha256(signed)[:16].hex()

    def _budget(self, deadline):
        local=getattr(self.r.store,'_local',None)
        inherited=getattr(local,'deadline',None)
        if inherited is not None:deadline=min(deadline,inherited)
        cancelled=getattr(local,'cancelled',None)
        cancel=SimpleNamespace(is_set=lambda:self.r._stop.is_set()
            or cancelled is not None and cancelled.is_set())
        return ReadBudget(deadline,cancel)

    def keys(self):
        return [key for pid in self.pids for key in
            (S.rest('part',pid), S.rest('pterm',pid), S.rest('sess',pid), S.rest('fence',pid,1))]

    def conjoin(self, tx, reads, policy):
        r, run = self.r, self.r.ro
        H.require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)
        H.require(S.binding_of(self.point) == S.binding_of(run) and policy['v'] == 2
            and policy['cpu_ownership'] == run['cpu_ownership']
            and policy['run_object_cid'] == ids.cid(r.plan.run_object_env), D.REFUSED_POLICY)
        S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point', self.signed,
            H.subject(run,self.pids[0])['node_pubkey']).body_bytes)
        now = r.clock()
        H.require(now < self.point['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        for pid in self.pids:
            pk, tk, sk, fk = (S.rest('part',pid), S.rest('pterm',pid), S.rest('sess',pid), S.rest('fence',pid,1))
            part, pt, sess = (reads.decoded(pk,M.PARTICIPANT_RECORD), reads.decoded(tk,M.PARTICIPANT_TERM),
                reads.decoded(sk,M.SESSION_RECORD))
            H.require(part is not None and pt is not None and sess is not None, D.RETRY_UNAVAILABLE)
            H.require((part['participant_id'],part['incarnation'],part['status'],part['node_pubkey'],part['owner_eligibility']) ==
                (pid,1,'live',H.subject(run,pid)['node_pubkey'],False)
                and (pt['participant_id'],pt['incarnation'],pt['participant_term'],pt['status'],pt['role'],pt['effect_scope']) ==
                    (pid,1,part['term'],'live','trainer','participant')
                and (sess['participant_id'],sess['incarnation'],int(sess['lease_id'])) == (pid,1,reads.get(sk).lease)
                and reads.get(sk).lease > 0 and sess['fresh_until'] > now and reads.get(fk) is None, D.REFUSED_AUTH)
            measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
                H.subject(run,pid)['measurement'],part['node_pubkey']).body_bytes)
            H.require(measurement['not_before_unix_ms'] <= now < measurement['expiry_unix_ms'], D.REFUSED_DEADLINE)
            H.require(measurement['package_digest'] == part['package_digest']
                and part['package_digest'] not in policy['packages_revoked']
                and any(p['digest'] == part['package_digest'] and p['valid_from_token'] == 0 for p in policy['packages']),
                D.REFUSED_PACKAGE)
            tx.row(pk,reads.get(pk)).row(tk,reads.get(tk)).row(sk,reads.get(sk)).lease(sk,reads.get(sk).lease).absent(fk)

    def reservation(self, pid, kind):
        value = dict(v=1,term=1,participant_id=pid,incarnation=1,reservation_id=kind+'-'+self.attempt,
            workflow_id=self.attempt,destination_partition=S.Partition(self.r.ro['run_id'],'ownership').label,
            block=0,slot_kind=kind,state='RESERVED')
        value['capacity_proof'] = M.digest({k:value[k] for k in
            ('participant_id','incarnation','reservation_id','slot_kind','block')})
        return M.CAPACITY_RESERVATION.validate(value)

    def initialize(self, members, pid):
        ck = S.rest('capacity-counter',pid)
        value = dict(v=1,term=1,participant_id=pid,active_donor_count=0,active_target_count=0,
            byte_limit=self.r.ro['state_paging']['max_state_bytes'],
            block_limit=self.r.ro['cpu_ownership']['max_blocks_per_subject'])
        M.CAPACITY_COUNTER.validate(value)
        def build(tx, reads, policy):
            self.conjoin(tx,reads,policy)
            H.require(reads.get(ck) is None,D.REFUSED_PREDECESSOR)
            tx.absent(ck).put(ck,M.CAPACITY_COUNTER.encode(value))
        return members.effect(T.q_key('cpu-capacity',pid,1),value,[ck,*self.keys()],build,pid=pid)

    def reserve(self, members):
        r=self.r
        started=time.monotonic()
        expiry=self.point['original_deadline_unix_ms']
        for pid in self.pids:
            subject=H.subject(r.ro,pid)
            measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
                subject['measurement'],subject['node_pubkey']).body_bytes)
            H.require(S.binding_of(measurement) == S.binding_of(r.ro)
                and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
                    (pid,1,r.ro['execution_profile']),D.REFUSED_BINDING)
            H.require(measurement['not_before_unix_ms'] <= r.clock() < measurement['expiry_unix_ms'],D.REFUSED_DEADLINE)
            expiry=min(expiry,measurement['expiry_unix_ms'])
        deadline=min(self.deadline,started+max(0,expiry-r.clock())/1000)
        budget=self._budget(deadline)
        # The signature was authenticated by construction. Its original wall
        # expiry also caps the OUTER members reads and CAS, including after
        # the builder's live/session/fence validation has completed. Both
        # original authenticated measurements independently cap EVERY global
        # counter/reservation CAS; a later refusal cannot undo a late write.
        with r.store.request_deadline(budget.deadline),r.store.request_cancellation(budget.cancel):
            budget.check()
            result=self._reserve(members)
            budget.check()
            H.require(r.clock()<self.point['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
            return result

    def _reserve(self, members):
        H.require(members.p == self.r.members_partition,D.REFUSED_BINDING)
        for kind,pid in zip(('donor','target'),self.pids):
            initialized = self.initialize(members,pid)
            if not initialized.ok:return initialized
            value = self.reservation(pid,kind)
            def verify(reservation,policy):
                return reservation == value and policy['cpu_ownership'] == self.r.ro['cpu_ownership']
            out = members.capacity(value,verify=verify,cpu_guard=self)
            if not out.ok:return out
        return out
