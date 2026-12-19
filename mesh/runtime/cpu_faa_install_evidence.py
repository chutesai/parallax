"""Original physical FAA1 bytes and native source, retained after exact Get.

The signature records a completed observation, never a new authorization or
G progress. Every request still performs the original live FAA checks first.
"""
import time

from mesh.control import schema as S
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.committed_reads import CommittedReadCut,ReadBudget,require
from mesh.wire import envelope,ids
from mesh.wire.status import DynError, DynStatus as D


def ensure_install_table(execute, table, columns):
    # SQLite may acquire its writer lock even for CREATE IF NOT EXISTS.
    # A replay of retained evidence only needs a reader.
    exists = execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    if exists is None:
        execute('CREATE TABLE IF NOT EXISTS '+table+' ('+columns+')')


def retain(fleet,cut,name,record,metadata,raw,*,deadline,cancel):
    run=fleet.learner.run_object
    L.work_policy(run)
    require(type(cut) is CommittedReadCut and fleet.journal.same_boot
        and S.RUN_OBJECTS.encode(cut._run)==S.RUN_OBJECTS.encode(run)
        and (cut.participant_id,cut.incarnation)==(fleet.learner.pid,fleet.learner.inc),D.REFUSED_AUTH)
    value=S.FAA_RECORD_V2.decode(record)
    require((value['name'],value['version'],value['term'],value['settlement'])==(name,1,2,'canonical')
        and ids.cid(raw)==value['state_cid'] and ids.sha256(raw)==value['state_digest']
        and 0<len(raw)<=S.BULK_BYTES,D.REFUSED_DIGEST)
    cut._participant_fences();cut._check_current()
    require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    from dataclasses import replace
    from mesh.runtime.accepted_cut_export import collect_live_attested
    # Wait for the original replica signatures and closure under a shorter
    # read allocation. A stalled export has not signed or written an install.
    # This cut is private to this report and the collector joins its workers.
    physical = cut.budget
    start = time.monotonic()
    read_end = start + max(0, min(deadline, physical.deadline) - start) * .8
    cut.budget = replace(physical, deadline=read_end)
    try:
        source = collect_live_attested(cut)
        cut.budget.check()
    except DynError as exc:
        if exc.status == D.REFUSED_DEADLINE and read_end <= time.monotonic() < deadline:
            physical.check()
            raise DynError(D.RETRY_UNAVAILABLE, 'FAA install native evidence unavailable') from None
        raise
    finally:
        cut.budget = physical
    class EvidenceCancel:
        def is_set(self):
            return bool((cancel is not None and cancel.is_set())
                or (cut.budget.cancel is not None and cut.budget.cancel.is_set()))
    budget=ReadBudget(min(deadline,cut.budget.deadline),EvidenceCancel())
    from mesh.runtime.fleet_state_transfer import _bounded_statements

    db = fleet.journal.db
    source_cid = ids.cid(source)
    lookup = 'SELECT signed,metadata,raw FROM trainer_cpu_faa_installed_evidence WHERE name=?'
    with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
            db,budget.deadline,budget.cancel) as execute:
        cut._participant_fences();cut._check_current()
        ensure_install_table(execute, 'trainer_cpu_faa_installed_evidence',
            'name TEXT PRIMARY KEY,signed BLOB NOT NULL,metadata BLOB NOT NULL,raw BLOB NOT NULL')
        ensure_install_table(execute, 'trainer_cpu_faa_install_source',
            'name TEXT PRIMARY KEY,export_cid BLOB NOT NULL,raw BLOB NOT NULL')
        old = execute(lookup, (name,)).fetchone()
        if old is None:
            # The journal mutex cannot exclude another SQLite connection.
            # Reserve the writer before signing and close the cut again before commit.
            execute('BEGIN IMMEDIATE')
            try:
                cut._participant_fences();cut._check_current()
                old = execute(lookup, (name,)).fetchone()
                if old is None:
                    body=dict(v=1,**cut.binding,participant_id=cut.participant_id,incarnation=cut.incarnation,
                        run_object_cid=cut._head['run_object_cid'],source_head_cid=cut.head_cid,name=name,version=1,
                        record_digest=ids.sha256(record),metadata_cid=ids.cid(metadata),state_cid=ids.cid(raw),
                        state_digest=ids.sha256(raw),observed_unix_ms=time.time_ns()//1_000_000)
                    encoded=S.CPU_FAA_INSTALL.encode(body)
                    cut._participant_fences();cut._check_current()
                    require(time.monotonic()<min(deadline,cut.budget.deadline)
                        and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
                    signed=envelope.sign('cpu-faa-install',encoded,fleet.learner.identity.seed)
                    cut._participant_fences();cut._check_current()
                    execute('INSERT INTO trainer_cpu_faa_installed_evidence VALUES (?,?,?,?)',(name,signed,metadata,raw))
                    execute('INSERT INTO trainer_cpu_faa_install_source VALUES (?,?,?)',(name,source_cid,source))
                cut._participant_fences();cut._check_current()
                execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
        if old is not None:
            body=S.CPU_FAA_INSTALL.decode(envelope.verify('cpu-faa-install',old[0],fleet.learner.identity.node_pubkey).body_bytes)
            prior=execute('SELECT export_cid,raw FROM trainer_cpu_faa_install_source WHERE name=?',(name,)).fetchone()
            require(old[1:]==(metadata,raw) and body['record_digest']==ids.sha256(record),D.PAYLOAD_FORK)
            require(prior is not None and ids.cid(prior[1])==prior[0],D.REFUSED_RECEIPT)
        cut._participant_fences();cut._check_current()
