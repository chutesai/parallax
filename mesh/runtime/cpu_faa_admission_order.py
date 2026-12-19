"""Read-only scheduling from accepted productive sources/N effects, never authority."""
import time
from mesh.control import schema as S,txn as T
from mesh.control.services.cpu_work_batch import key_for
from mesh.runtime import cpu_faa_work as W,cpu_faa_packets as F
from mesh.runtime.cpu_faa_import import cert_key,receipt_key,cursor_matches
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynError,DynStatus as D


def admitted(cut,name,pid):
    """Verify one original admitted packet and the exact T24 receipt."""
    run=cut._run
    key=S.rest('faa-admit',name,pid,1,1)
    if ('services','0',key) not in cut._rows:return False
    batch=cut.record('services',key_for(pid,1),S.CPU_WORK_BATCH).value
    from mesh.control import members as M
    cursor_matches(cut.record('services','source/'+key_for(pid,1),M.PROJECTION_CURSOR).value,batch,run)
    wid=W.work_identity(run,name,pid,batch['work_cids'])
    work=cut.record('services','productive-work/'+wid.hex(),S.PRODUCTIVE_WORK_EVIDENCE_V2)
    cert=cut.record('services',cert_key(work.value),S.CPU_FAA_WORK_CERT)
    _,original,metadata=F.verify_certificate(cert.raw,run=run)
    require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(original)==work.raw
        and (original['name'],original['participant_id'],original['work_id'])==(name,pid,wid),D.REFUSED_RECEIPT)
    request=S.FAA_SUBMIT.validate(dict(metadata,v=1))
    from mesh.runtime.async_canonical_faa import FaaAsyncAdmission
    acceptance=FaaAsyncAdmission.from_cut(cut,name=name,participant_id=pid,incarnation=1,sequence=1,
        work_key='productive-work/'+wid.hex(),deadline=cut.budget.deadline)
    admission=S.FAA_ADMISSION_V2.decode(acceptance.raw)
    require(all(admission[k]==request[k] for k in ('name','seq','base_version','round','packet_cid',
        'packet_digest','actual_tokens','grant_context','rng_context','work_cid','work_digest')),D.REFUSED_RECEIPT)
    q=T.q_key('faa-admit',name,pid,1,1)
    receipt=cut.record('services','op/'+q,S.OPERATION_RECEIPT).value
    require(S.binding_of(receipt)==S.binding_of(run) and receipt['q']==q
        and receipt['payload_hash']==T.payload_hash(request) and receipt['result']=='OK'
        and {key,'faa-pending/'+name}<=set(receipt['affected_keys']),D.REFUSED_RECEIPT)
    return True


def admission_turn(cut,name):
    run=cut._run
    subjects=sorted(subject['participant_id'] for subject in run['cpu_execution']['subjects'])
    require(cut.participant_id in subjects and name in W.KERNELS,D.REFUSED_BINDING)
    # Serialize this finite cohort BEFORE any original submit window exists.
    # Waiting supplies no progress, receipt, lease or permission to send. N
    # repeats every original source/live/receipt/CAS check at the actual effect.
    return all(admitted(cut,name,pid) for pid in subjects[:subjects.index(cut.participant_id)])


def _query_receipt(raw,run,name,pid,request):
    """Validate the original retained T24 Query body, without granting N credit."""
    q=T.q_key('faa-admit',name,pid,1,1)
    value=cbor.decode(raw,max_size=S.CONTROL_BYTES)
    require(type(value) is dict and set(value)=={'status','revision','receipt','accepted','excluded'}
        and type(value['status']) is int and value['status']==int(D.OK)
        and type(value['revision']) is int and value['revision']>0
        and value['accepted']==value['excluded']==[],D.REFUSED_RECEIPT)
    receipt=S.OPERATION_RECEIPT.validate(value['receipt'])
    semantic={key:receipt[key] for key in ('q','payload_hash','result','affected_keys')}
    require(S.binding_of(receipt)==S.binding_of(run) and receipt['q']==q
        and receipt['payload_hash']==T.payload_hash(request) and receipt['result']=='OK'
        and receipt['decision_digest']==ids.sha256(cbor.encode(semantic))
        and {S.rest('faa-admit',name,pid,1,1),'faa-pending/'+name}<=set(receipt['affected_keys']),D.REFUSED_RECEIPT)


def queried_admission_turn(cut,name,transport,*,cancel=None):
    """Read-only scheduling from original N Query; never an accepted-head proof.

    N and canonical preparation still require their complete original cuts.
    Querying the preceding effect merely avoids funding a new frame while
    that effect is running, without waiting for another head publication.
    """
    run=cut._run
    subjects=sorted(subject['participant_id'] for subject in run['cpu_execution']['subjects'])
    require(cut.participant_id in subjects and name in W.KERNELS
        and transport.METHODS.get(('DynFAA','Query')) is False,D.REFUSED_BINDING)
    from mesh.runtime.committed_reads import ReadBudget
    budget=ReadBudget(cut.budget.deadline,cancel)
    for pid in subjects[:subjects.index(cut.participant_id)]:
        if admitted(cut,name,pid):continue
        batch=cut.record('services',key_for(pid,1),S.CPU_WORK_BATCH).value
        wid=W.work_identity(run,name,pid,batch['work_cids'])
        work=cut.record('services','productive-work/'+wid.hex(),S.PRODUCTIVE_WORK_EVIDENCE_V2)
        certificate=cut.record('services',cert_key(work.value),S.CPU_FAA_WORK_CERT)
        _,original,metadata=F.verify_certificate(certificate.raw,run=run)
        require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(original)==work.raw
            and (original['name'],original['participant_id'],original['work_id'])==(name,pid,wid),D.REFUSED_RECEIPT)
        request=S.FAA_SUBMIT.validate(dict(metadata,v=1))
        q=T.q_key('faa-admit',name,pid,1,1)
        raw=S.FAA_QUERY.encode(dict(v=1,**S.binding_of(run),name=name,q=q))
        budget.check()
        # Leave closing source/fence checks inside the SAME original pure
        # observation. This allocation cannot renew any mutation or budget.
        end=time.monotonic()+max(0,budget.deadline-time.monotonic())*.8
        while time.monotonic()<end:
            budget.check();cut._check_current()
            signed=transport.signer.sign('Query',raw)
            try:
                with transport.wire.scope(deadline=end,cancel=cancel):
                    reply=transport.wire.call('DynFAA','Query',signed,raw)
            except DynError as exc:
                # Y surfaces an all-replica PENDING as the original status.
                # This is a pure observation, not an unknown mutation.
                if exc.status!=D.PENDING:raise
                pending=True
            else:
                pending=reply.status==D.PENDING
                if pending:require(reply.body==b'',D.REFUSED_RECEIPT)
            budget.check()
            if pending:
                delay=min(.05,max(0,end-time.monotonic()))
                wait=getattr(cancel,'wait',None)
                if callable(wait):wait(delay)
                else:time.sleep(delay)
                continue
            require(reply.status==D.OK,reply.status)
            _query_receipt(reply.body,run,name,pid,request)
            break
        else:return False
    # The Query wait can cross a measured-work/session expiry. Repeat the
    # full original cohort proof at its closing clock before returning ready.
    return cohort_prepared(cut,name)


def cohort_prepared(cut,name):
    """Join genuine G3/two-copy producers before funding any founding N frame.

    A prior N admission is not authority for another subject's independent
    T24. The original authority serializes those CASs itself. This hint reads
    the complete productive cohort instead of spending a head round on each
    preceding subject. Existing admissions still get their full receipt check;
    every actual submit repeats all original live/source/lease/fence guards.
    """
    from mesh.control import members as M
    from mesh.runtime.cpu_faa_closure import work_source
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    run=cut._run
    subjects=run['cpu_execution']['subjects']
    require(run.get('bootstrap_contributors_cid') is not None and name in W.KERNELS
        and 0<len(subjects)<=8 and cut.participant_id in {s['participant_id'] for s in subjects},D.REFUSED_BINDING)
    current=cut.record('services','faa/'+name,S.FAA_RECORD_V2).value
    require((current['term'],current['version'],current['settlement'])==(1,0,'canonical'),D.REFUSED_PREDECESSOR)
    available=True
    for subject in subjects:
        pid=subject['participant_id']
        if ('services','0',S.rest('faa-admit',name,pid,1,1)) in cut._rows:
            require(admitted(cut,name,pid),D.REFUSED_RECEIPT)
        bk=key_for(pid,1)
        if ('services','0',bk) not in cut._rows:
            available=False;continue
        batch_row=cut.record('services',bk,S.CPU_WORK_BATCH)
        batch=batch_row.value
        cursor_matches(cut.record('services','source/'+bk,M.PROJECTION_CURSOR).value,batch,run)
        require((batch['participant_id'],batch['incarnation'])==(pid,1),D.REFUSED_BINDING)
        wid=W.work_identity(run,name,pid,batch['work_cids'])
        wk='productive-work/'+wid.hex()
        if ('services','0',wk) not in cut._rows:
            available=False;continue
        work=cut.record('services',wk,S.PRODUCTIVE_WORK_EVIDENCE_V2)
        certificate=cut.record('services',cert_key(work.value),S.CPU_FAA_WORK_CERT)
        cert,original,metadata=F.verify_certificate(certificate.raw,run=run)
        require(S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(original)==work.raw
            and (original['name'],original['participant_id'],original['incarnation'],original['work_id'])==(name,pid,1,wid)
            and original['assignment_cid']==ids.cid(batch_row.raw),D.REFUSED_RECEIPT)
        require(all(metadata[k]==current[k] for k in
            ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')),D.REFUSED_PREDECESSOR)
        work_source(work.raw,run=run,rows=cbor.decode(cut.blob(cut._bundle['snapshot_cid'])))
        receipts=cut.record('services',receipt_key(original),RECEIPT_SET)
        require(F.receipt_set(run,cert['work'],cert['metadata'],receipts.value['receipt_bytes'])==receipts.raw,D.REFUSED_RECEIPT)
        require(time.time_ns()//1_000_000<original['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
        member=cut.current_participant(pid).value
        session=cut.session(pid,1).value
        require((member['incarnation'],member['status'],member['node_pubkey'])==(1,'live',subject['node_pubkey'])
            and int(session['lease_id'])>0 and time.time_ns()//1_000_000<session['fresh_until'],D.REFUSED_AUTH)
    cut._participant_fences();cut._check_current()
    return available
