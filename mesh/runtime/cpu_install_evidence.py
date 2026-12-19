"""Passive signed retention after the original exact physical install check.

Only bounded original full bytes enter this journal. An attestation grants no
training, ownership, installation or departure permission. Replays keep their
original signed observation; every request still repeats all live checks.
"""
from concurrent.futures import ThreadPoolExecutor
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget,require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D


@ids.component_digest_scope()
@cbor.bulk_decoding_scope()
def _measure_readback(state, run):
    from mesh.runtime import fleet_cpu_state as C

    slots, _ = C.validate(state, run)
    steps = slots[0, 0]['optimizer_steps']['steps']
    require(steps == S.cpu_qualification_steps(run)
        and all(slot['optimizer_steps']['steps'] == steps for slot in slots.values()), D.REFUSED_STATE)
    del slots
    raw = state.to_bytes()
    require(len(raw) <= run['state_paging']['max_state_bytes'], D.REFUSED_LIMIT)
    return steps, raw, ids.cid(raw), state.state_digest, list(state.rank_digests())


def retain(fleet,cut,state,*,deadline,cancel):
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut
        and S.RUN_OBJECTS.encode(cut._run)==S.RUN_OBJECTS.encode(fleet.learner.run_object)
        and (cut.participant_id,cut.incarnation)==(fleet.learner.pid,fleet.learner.inc),D.REFUSED_AUTH)
    cut._participant_fences();cut._check_current()
    require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    head=cut.head(0)
    digest=ids.sha256(head.raw)
    # A later checkpoint can legitimately adopt another control head with
    # the same E2. Retain THIS exact authenticated cut before that happens;
    # the observer must never substitute the later source or relax equality.
    from mesh.runtime.accepted_cut_export import collect_live_attested
    class EvidenceCancel:
        def is_set(self):
            return bool((cancel is not None and cancel.is_set())
                or (cut.budget.cancel is not None and cut.budget.cancel.is_set()))
    budget=ReadBudget(min(deadline,cut.budget.deadline),EvidenceCancel())
    # The rank has physically installed and recaptured E2, and the supervisor
    # checked that measurement before entering retention. Authenticate the
    # exact native head while independently decoding that immutable readback.
    # Join both under this request before touching the evidence journal.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='e2-readback') as worker:
        physical = worker.submit(_measure_readback, state, cut._run)
        source = collect_live_attested(cut)
        steps, raw, state_cid, state_digest, rank_digests = physical.result()
    budget.check()
    cut._participant_fences()
    cut._check_current()
    from mesh.runtime.fleet_state_transfer import _bounded_statements
    from mesh.runtime.cpu_faa_install_evidence import ensure_install_table
    source_cid = ids.cid(source)
    db=fleet.journal.db
    with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
            db, budget.deadline, budget.cancel) as execute:
        # A complete immutable source collected before this wait cannot
        # renew the caller or replace its current accepted source afterward.
        cut._participant_fences();cut._check_current()
        ensure_install_table(execute, 'trainer_cpu_installed_evidence',
            'head_digest BLOB PRIMARY KEY,signed BLOB NOT NULL,raw BLOB NOT NULL')
        ensure_install_table(execute, 'trainer_cpu_install_source',
            'head_digest BLOB PRIMARY KEY,export_cid BLOB NOT NULL,raw BLOB NOT NULL')
        old=execute('SELECT signed,raw FROM trainer_cpu_installed_evidence WHERE head_digest=?',(digest,)).fetchone()
        if old is not None:
            retained=execute('SELECT export_cid,raw FROM trainer_cpu_install_source WHERE head_digest=?',(digest,)).fetchone()
            value=S.CPU_TRAINED_INSTALL.decode(envelope.verify('cpu-trained-install',old[0],
                fleet.learner.identity.node_pubkey).body_bytes)
            require(old[1]==raw and value['state_digest']==state_digest,D.PAYLOAD_FORK)
            require(retained is not None and ids.cid(retained[1])==retained[0],D.REFUSED_RECEIPT)
            # The original signature is historical evidence. Its verification
            # and source digest still spend THIS caller's current allocation.
            cut._participant_fences();cut._check_current()
            require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            return
        # Reserve the real SQLite writer before signing. Another connection
        # can finish the first observation while this caller is waiting.
        execute('BEGIN IMMEDIATE')
        try:
            cut._participant_fences();cut._check_current()
            require(execute('SELECT 1 FROM trainer_cpu_installed_evidence WHERE head_digest=?',
                (digest,)).fetchone() is None,D.RETRY_UNAVAILABLE,'concurrent install retained; reread original')
            body=dict(v=2 if steps == 4 else 1,**cut.binding,participant_id=cut.participant_id,incarnation=cut.incarnation,
                run_object_cid=cut._head['run_object_cid'],source_head_cid=cut.head_cid,head_digest=digest,
                state_cid=state_cid,state_digest=state_digest,rank_digests=rank_digests,
                steps=steps,observed_unix_ms=time.time_ns()//1_000_000)
            encoded=S.CPU_TRAINED_INSTALL.encode(body)
            # The first attestation's canonical bytes still spend this current
            # source and caller. A closing refusal must precede real signing.
            cut._participant_fences();cut._check_current()
            require(time.monotonic()<min(deadline,cut.budget.deadline)
                and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            signed=envelope.sign('cpu-trained-install',encoded,fleet.learner.identity.seed)
            cut._participant_fences();cut._check_current()
            require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            execute('INSERT INTO trainer_cpu_installed_evidence VALUES (?,?,?)',(digest,signed,raw))
            execute('INSERT INTO trainer_cpu_install_source VALUES (?,?,?)',(digest,source_cid,source))
            # Writing the full state and native closure can span adoption.
            # Both rows are still private to this transaction at this point.
            cut._participant_fences();cut._check_current()
            execute('COMMIT')
        except BaseException:
            db.execute('ROLLBACK')
            raise
        # The durable pair is historical evidence if the accepted head or
        # caller changed during SQLite IO. Retain it for exact replay, while
        # the original request still has to close under its current source.
        cut._participant_fences();cut._check_current()
        require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
