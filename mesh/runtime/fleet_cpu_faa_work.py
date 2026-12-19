"""Supervisor's real CPU FAA packet signer, backed by an accepted G batch."""
import time

from mesh.control import members as M,schema as S
from mesh.control.services.cpu_work_batch import key_for
from mesh.runtime import cpu_lifecycle as L,cpu_faa_work as W
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


def supervisor_prepare(fleet,body,*,deadline,cancel):
    require(type(body) is dict and set(body) == {'name','packet','capture_digest'}
        and body['name'] in W.KERNELS,D.REFUSED_BINDING)
    require(type(body['packet']) is bytes and len(body['packet']) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
    S._check_scalar('capture_digest',S.DIGEST,body['capture_digest'])
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    run=fleet.learner.run_object
    L.work_policy(run)
    original=cbor.encode(dict(body,deadline=cbor.f64be(deadline)))
    budget=ReadBudget(deadline,cancel)
    from mesh.runtime.fleet_state_transfer import _bounded_statements

    db = fleet.journal.db
    lookup = 'SELECT request,reply FROM trainer_cpu_faa_work WHERE name=?'
    def existing(execute):
        saved = execute(lookup, (body['name'],)).fetchone()
        require(saved is None or saved[0] == original, D.PAYLOAD_FORK,
                'CPU FAA retry changed original packet/capture/deadline')
        return saved

    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock), _bounded_statements(
            db, deadline, cancel) as execute:
        require(not fleet._closed, D.REFUSED_STATE)
        execute('CREATE TABLE IF NOT EXISTS trainer_cpu_faa_work '
                '(name TEXT PRIMARY KEY,request BLOB NOT NULL,reply BLOB NOT NULL)')
        existing(execute)

    # Replay uses the immutable G inputs from this accepted cut. No journal
    # or signer is touched until its original session and floor close below.
    cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
    policy=cut.policy()
    require(policy.value['run_status'] == 'TRAINING',D.REFUSED_STATE,
        'productive FAA signing requires the actual opening release')
    pid,inc=fleet.learner.pid,fleet.learner.inc
    member=cut.current_participant(pid).value
    session=cut.session(pid,inc).value
    require((member['incarnation'],member['status'],member['node_pubkey'],member['owner_eligibility']) ==
        (inc,'live',fleet.learner.identity.node_pubkey,False)
        and time.time_ns()//1_000_000 < session['fresh_until'] and int(session['lease_id']) > 0,
        D.REFUSED_AUTH)
    batch=cut.record('services',key_for(pid,inc),S.CPU_WORK_BATCH)
    cursor=cut.record('services','source/'+key_for(pid,inc),M.PROJECTION_CURSOR).value
    value=batch.value
    require((cursor['source_partition'],cursor['source_lineage'],cursor['source_generation'],
        cursor['source_revision'],cursor['source_digest'],cursor['floor_generation'],cursor['dependencies']) ==
        ('0',run['lineage_id'],3,value['source_revision'],value['source_digest'],3,value['dependencies']),D.REFUSED_PREDECESSOR)
    current=cut.record('services','faa/'+body['name'],S.FAA_RECORD_V2).value
    require((current['term'],current['version'],current['settlement']) == (1,0,'canonical'),D.REFUSED_PREDECESSOR)
    control_key=lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid)
    produced=W.from_batch(batch.raw,name=body['name'],run=run,fetch=cut.blob,
        control_key=control_key,policy_raw=policy.raw)
    require(produced.packet == body['packet'] and
        ids.sha256(produced.capture.snapshot()) == body['capture_digest'],D.REFUSED_DIGEST,
        'actual rank packet/capture differs from independently replayed G backward')
    work=S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(produced.work)
    require(time.time_ns()//1_000_000 < work['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    metadata=S.FAA_PACKET_METADATA.validate(dict(v=2,**S.binding_of(run),
        **{key:current[key] for key in ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')},
        participant_id=pid,incarnation=inc,seq=1,base_version=0,
        packet_cid=ids.cid(produced.packet),packet_digest=ids.sha256(produced.packet),actual_tokens=21,
        grant_context=ids.sha256(cbor.encode(value['grant_cids'])),rng_context=work['rng_context'],
        work_cid=ids.cid(produced.work),work_digest=ids.sha256(produced.work)))

    def check_current():
        budget.check()
        require(not fleet._closed, D.REFUSED_STATE)
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        require((fleet.learner.pid, fleet.learner.inc, fleet.learner.identity.node_pubkey) ==
                (pid, inc, member['node_pubkey']), D.REFUSED_AUTH)
        require(time.time_ns()//1_000_000 < session['fresh_until'], D.REFUSED_AUTH)
        require(time.time_ns()//1_000_000 < work['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        cut._participant_fences()
        cut._check_current()
        budget.check()

    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock), _bounded_statements(
            db, deadline, cancel) as execute:
        check_current()
        saved = existing(execute)
        # An independent connection may finish the same request while the writer
        # is busy. Re-read its exact bytes before issuing either signature.
        write = saved is None
        if write:
            execute('BEGIN IMMEDIATE')
        try:
            if write:
                saved = existing(execute)
            check_current()
            if saved is not None:
                reply=cbor.decode(saved[1])
                require(type(reply) is dict and set(reply)=={'work','metadata','packet'}
                    and reply['packet']==produced.packet,D.PAYLOAD_FORK)
                pub=fleet.learner.identity.node_pubkey
                require(envelope.verify('productive-work-evidence',reply['work'],pub).body_bytes==produced.work
                    and envelope.verify('faa-packet',reply['metadata'],pub).body_bytes==S.FAA_PACKET_METADATA.encode(metadata),
                    D.PAYLOAD_FORK,'original CPU FAA signed source/base changed')
            else:
                reply = dict(work=envelope.sign('productive-work-evidence', produced.work, fleet.learner.identity.seed),
                             metadata=envelope.sign('faa-packet', metadata, fleet.learner.identity.seed),
                             packet=produced.packet)
                check_current()
                execute('INSERT INTO trainer_cpu_faa_work VALUES (?,?,?)',
                        (body['name'], original, cbor.encode(reply)))
            check_current()
            if write:
                execute('COMMIT')
        except BaseException:
            if write and db.in_transaction:
                db.execute('ROLLBACK')
            raise
        return reply
