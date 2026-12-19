"""Ordinary R4 history from original native G training, never verification.

The caller supplies a real accepted cut. Every selected work record must have
its original immutable T58 source and cursor, G completion time, pre-result
commitment, completed inputs and exact canonical checkpoint. This reader does
not shorten probation, produce a capacity qualification, or authorize E/F/FAA.
"""
from mesh.control import members as M, schema as S
from mesh.control import native_training_source as N
from mesh.control.services.admission_queue import (
    AdmissionSnapshot, DurableAdmissionQueue, RecordEvidence, proven_record)
from mesh.control.services.reputation import REPUTATION_RECORD
from mesh.identity.admission_policy import AdmissionSettings
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.runtime.fleet_screen import WeightSnapshot
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def history(member, settings, records, *, source_time_ms, now_ms):
    """Window arithmetic over ALREADY authenticated original G records.

    This pure helper creates no source authority. The public cut reader below
    obtains records solely from verified original T58 imports. It retains the
    original complete history beginning at the member's probation boundary.
    """
    require(type(source_time_ms) is int and type(now_ms) is int and
        0 <= source_time_ms <= now_ms and settings.proven_windows > 0, D.REFUSED_BINDING)
    pid,inc = member['participant_id'],member['incarnation']
    end = member['admitted_unix_ms']+settings.probation_ms
    width = settings.probation_window_s*1000
    final = end+settings.proven_windows*width
    # Storage follows actual authenticated work, not an operator-supplied
    # window count. An impossible large policy remains unproven without
    # allocating an equally large list before the first source read.
    windows = {}
    seen_sequences,seen_cids = set(),set()
    for cid,r in records:
        require(ids.is_cid(cid) and cid not in seen_cids and type(r) is dict and
            (r['participant_id'],r['incarnation'],r['participant_term'],r['admitted_unix_ms']) ==
            (pid,inc,member['term'],member['admitted_unix_ms']) and r['work_class'] == 'training' and
            type(r['sequence']) is int and r['sequence'] > 0 and r['sequence'] not in seen_sequences and
            type(r['completed_unix_ms']) is int and 0 < r['completed_unix_ms'] <= source_time_ms and
            type(r['productive_unmasked_tokens']) is int and r['productive_unmasked_tokens'] >= 0,
            D.REFUSED_RECEIPT)
        seen_sequences.add(r['sequence']);seen_cids.add(cid)
        index = (r['completed_unix_ms']-end)//width
        if r['productive_unmasked_tokens'] > 0 and 0 <= index < settings.proven_windows:
            selected = r['sequence'],cid
            if index not in windows or selected < windows[index]:windows[index] = selected
    if min(source_time_ms,now_ms) < final or len(windows) != settings.proven_windows:return None,False
    evidence = RecordEvidence(pid,inc,member['admitted_unix_ms'],
        tuple((i,work[1]) for i,work in sorted(windows.items())))
    accepted = dict(evidence.windows)
    return evidence,proven_record(member,evidence,settings,now_ms=now_ms,
        verify_completion=lambda cid,p,n,w:(p,n) == (pid,inc) and accepted.get(w) == cid)


class NativeTrainingAdmission:
    """Read-only T2 input; effect writers still pin this same original cut."""
    def __init__(self, run):
        require(N.enabled(run),D.REFUSED_POLICY)
        self.raw = S.RUN_OBJECTS.encode(run)

    def from_cut(self, cut, *, domain='ownership'):
        require(type(cut) is CommittedReadCut and S.RUN_OBJECTS.encode(cut._run) == self.raw and
            N.destination(cut._run, domain),D.REFUSED_AUTH)
        run = cut._run
        pid,inc = cut.participant_id,cut.incarnation
        member = cut.current_participant(pid).value
        session = cut.session(pid,inc).value
        import time
        now = time.time_ns()//1_000_000
        require((member['incarnation'],member['status']) == (inc,'live') and
            not member.get('pending_revoke_id') and session['training_entitled'] and
            int(session['lease_id']) > 0 and session['fresh_until'] > now,D.REFUSED_AUTH)
        policy = cut.policy().value
        settings = AdmissionSettings.from_policy(run,policy,cbor.decode(cut.blob(run['rate_limits'])))
        require(settings.probation_ms+settings.proven_windows*settings.probation_window_s*1000 >= 40*60*1000,
            D.REFUSED_POLICY,'native admission retains ordinary forty-minute qualification')
        queue = cut.record('members','admission-queue/state',S.ADMISSION_QUEUE_STATE).value
        require(S.binding_of(queue) == cut.binding and queue['policy_cid'] == run['rate_limits'],D.REFUSED_POLICY)
        entries = [e for outer in queue['entries'] for e in (outer,outer.get('previous')) if e is not None and
            e['state'] in ('active','admitted') and DurableAdmissionQueue._matches(member,e['admission'])]
        require(len(entries) == 1 and entries[0]['ticket'] == ids.sha256(cbor.encode(entries[0]['admission'])),
            D.REFUSED_RECEIPT)
        records = []
        key = lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid)
        for (d,p,k),raw in cut._rows.items():
            if (d,p) != (domain,'0') or not k.startswith(N.PREFIX):continue
            value = N.SOURCE.decode(raw)
            if (value['participant_id'],value['incarnation']) != (pid,inc):continue
            # record() supplies the original accepted source proof in addition
            # to the nested signed G proof; neither a raw dictionary nor a
            # caller-selected completion timestamp crosses the public seam.
            require(cut.record(domain,k,N.SOURCE).raw == raw,D.REFUSED_RECEIPT)
            value,_,snapshot,_,original = N.verify(raw,run=run,fetch=cut.blob,control_key=key)
            cursor = cut.record(domain,'source/'+k,M.PROJECTION_CURSOR).value
            N.cursor_matches(cursor,value,run)
            require(original['sequence'] == value['sequence'],D.REFUSED_BINDING)
            if 'native_member_history' in run and original['participant_term'] != member['term']:
                from mesh.control.native_owner_seal import prior_training_term
                require(prior_training_term(cut,member,snapshot) == original['participant_term'], D.REFUSED_RECEIPT)
                original = dict(original, participant_term=member['term'])
            records.append((value['training_cid'],original))
        evidence,proven = history(member,settings,records,source_time_ms=cut._head['time_unix_ms'],now_ms=now)
        # The complete current services source proves both negative absences.
        # A missing source cannot become an implicit non-ejection/default rep.
        cut._source('services','0')
        ejection = cut._rows.get(('services','0',f'verification/ejection/{pid}/{inc}'))
        if ejection is not None:
            from mesh.control.services.verifier import EJECTION
            value = EJECTION.decode(ejection)
            require(S.binding_of(value) == cut.binding and
                (value['participant_id'],value['incarnation']) == (pid,inc),D.REFUSED_BINDING)
        reputation = cut._rows.get(('services','0',f'reputation/{pid}/{inc}'))
        if reputation is not None:
            value = REPUTATION_RECORD.decode(reputation)
            require(S.binding_of(value) == cut.binding and
                (value['participant_id'],value['incarnation']) == (pid,inc),D.REFUSED_BINDING)
        cut._participant_fences();cut._check_current()
        return WeightSnapshot(AdmissionSnapshot(pid,inc,member['admitted_unix_ms'],settings.record_cid,
            entries[0]['ticket'],member['admitted_unix_ms']+settings.probation_ms,proven,evidence),
            ejection is not None,reputation)
