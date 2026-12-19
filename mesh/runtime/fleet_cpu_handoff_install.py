"""Exact current SEALED CPU target installation and retained rank-MAC READY."""
from contextlib import ExitStack
import time
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime import cpu_handoff as H, fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.dyn_ownership.handoff import HandoffAttempt
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass(frozen=True)
class _InstallBudget(ReadBudget):
    expiry_unix_ms: int = 0

    def check(self):
        super().check()
        H.require(time.time_ns()//1_000_000 < self.expiry_unix_ms,D.REFUSED_DEADLINE)

    @classmethod
    def from_snapshot(cls, snapshot, deadline, cancel):
        expiry = snapshot.get('source_expiry_unix_ms')
        now = time.time_ns()//1_000_000
        H.require(type(expiry) is int and now < expiry, D.REFUSED_DEADLINE)
        return cls(min(deadline, time.monotonic()+(expiry-now)/1000), cancel, expiry)


def check_resident_target(owner, snapshot, state_digest, *, deadline, cancel):
    budget = _InstallBudget.from_snapshot(snapshot, deadline, cancel)
    with budget.locked(owner.backend._lock):
        H.require(owner.capture_block().state_digest == state_digest,
            D.REFUSED_DIGEST, 'resident target differs from its retained READY attempt')
        budget.check()


def supervisor_install(fleet,op,body,*,deadline,cancel):
    f,run=fleet,fleet.learner.run_object
    H.require(f.journal.same_boot,D.UNKNOWN_COMMIT)
    H.require(type(body) is dict and set(body) == (set() if op == 'CpuHandoffSnapshot' else {'model'}),D.REFUSED_BINDING)
    cut=f.reads.cut(deadline=deadline,cancel=cancel)
    H.require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
    own,head=cut.ownership(0),cut.head(0)
    key=('ownership','0','xfer/0')
    xfer=None if key not in cut._rows else cut.record('ownership','xfer/0',S.ownership_schema('xfer',run))
    signed=cut._rows.get(('ownership','0','safe-point/0'),b'')
    result=dict(own=own.raw,head=head.raw,xfer=b'' if xfer is None else xfer.raw,
        point=signed,source_head_cid=cut.head_cid)
    if op == 'CpuHandoffSnapshot' and (xfer is None or own.value['state'] != 'SEALED' or xfer.value['to_pid'] != f.learner.pid):
        if (P.policy(run)['v'] >= 2 and xfer is not None and signed and own.value['state'] == 'ACTIVE'
                and xfer.value['status'] == 'DONE' and not xfer.value['attempt_active']
                and xfer.value['attempt_id'] == ids.sha256(signed)[:16].hex()):
            donor = H.subject(run, xfer.value['from_pid'])
            point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify(
                'cpu-handoff-safe-point', signed, donor['node_pubkey']).body_bytes)
            with f.live_journal(cut.budget):
                f.state_pages.forget(point['model'], owner='handoff', budget=cut.budget)
        cut._participant_fences();cut._check_current()
        H.require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
        return result
    H.require(xfer is not None and signed and own.value['state'] == 'SEALED',D.REFUSED_STATE)
    x=xfer.value
    H.require((x['to_pid'],x['to_inc']) == (f.learner.pid,f.learner.inc)
        and x['kind'] == 'handoff' and x['status'] == 'OPEN' and x['attempt_active'],D.REFUSED_AUTH)
    # READY belongs to the target's original signed CPU authorization too.
    # A live membership lease or retained READY cannot extend a measurement.
    # Authenticate it before using its expiry to bound full reconstruction.
    from mesh.runtime.fleet_cpu_capture import _live_cut
    _live_cut(cut)
    target=H.subject(run,f.learner.pid)
    measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        target['measurement'],target['node_pubkey']).body_bytes)
    member=cut.current_participant(f.learner.pid).value
    H.require(S.binding_of(measurement) == cut.binding
        and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
            (f.learner.pid,f.learner.inc,run['execution_profile'])
        and (member['node_pubkey'],member['capacity_class'],member['package_digest']) ==
            (target['node_pubkey'],measurement['capacity_class'],measurement['package_digest']),D.REFUSED_BINDING)
    now=time.time_ns()//1_000_000
    H.require(measurement['not_before_unix_ms'] <= now < measurement['expiry_unix_ms'],D.REFUSED_DEADLINE)
    deadline=min(deadline,cut.budget.deadline,time.monotonic()+(measurement['expiry_unix_ms']-now)/1000)
    cut.budget=_InstallBudget(deadline,cut.budget.cancel,measurement['expiry_unix_ms'])
    def bound_page_reads(point_expiry):
        # The donor signature has been checked. Cap the very first page
        # read, including a cache hit, at the earliest original authority.
        expiry = min(point_expiry, x['deadline_unix_ms'], measurement['expiry_unix_ms'])
        now = time.time_ns()//1_000_000
        end = min(cut.budget.deadline, time.monotonic()+(expiry-now)/1000)
        cut.budget = _InstallBudget(end, cut.budget.cancel, expiry)
        cut.budget.check()

    point,state,pages=H.verify(signed,run=run,own=own.value,head_raw=head.raw,fetch=cut.blob,
        now_ms=time.time_ns()//1_000_000,bound_page_reads=bound_page_reads,
        retain_pages=op == 'CpuHandoffSnapshot', parallel_predecessor=True)
    H.require(x['attempt_id'] == ids.sha256(signed)[:16].hex() and own.value['retained_manifest_cid'] ==
        x['manifest_cid'] == ids.cid(point['manifest']),D.REFUSED_ATTEMPT)
    # Reconcile the wall clock again before passing a monotonic end to disk.
    bound_page_reads(point['original_deadline_unix_ms'])
    expiry, deadline = cut.budget.expiry_unix_ms, cut.budget.deadline
    attempt=HandoffAttempt(S.LINEAGE_BINDING.encode(dict(v=1,**cut.binding)),own.raw,xfer.raw,head.raw,
        own.proof.revision,S.RUN_OBJECTS.encode(run))
    H.require(time.time_ns()//1_000_000 < x['deadline_unix_ms'],D.REFUSED_DEADLINE)
    if op == 'CpuHandoffSnapshot':
        # The verified SEALED snapshot is one allocation on the target's disk.
        # Keep the supervisor journal open until every physical page commits.
        store = f.state_pages_for(deadline=deadline, cancel=cancel)
        custody = dict(owner='handoff', model=point['model']) if P.policy(run)['v'] >= 2 else {}
        store.stage_pages(pages, deadline=deadline, cancel=cancel, **custody, write_scope=f.live_journal(cut.budget))
        result['model']=point['model']
        # Carry the fully authenticated minimum through the rank's physical
        # restoration too. A healthy MAC reply may arrive after its source
        # authorization has ended, before the resident swap or final report.
        result['source_expiry_unix_ms']=expiry
        cut._participant_fences()
        with f.live_journal(cut.budget):
            cut._check_current()
            H.require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
            return result
    actual = f.assemble_state_pages(body['model'], block=0, budget=cut.budget)
    # Verify the assembled readback against the exact donor-signed state
    # before decoding it or returning the receiver's READY.
    state_digest = point['state_digest']
    installed=load_block(actual,geometry=C.geometry(run),block=0,expected_digest=state_digest,state_type=BlockInstallState)
    C.validate(installed,run)
    H.require(installed == state,D.REFUSED_DIGEST,
        'rank physical readback differs from complete current SEALED state')
    del actual, state
    ready_body=attempt.ready_body(installed.rank_digests(),state_digest)
    # The journal only needs the verified READY fields, including when it
    # has to wait for a concurrent writer to finish the same attempt.
    del installed
    H.require(ready_body['participant_id'] == f.learner.pid,D.REFUSED_AUTH)
    identity=cbor.encode(dict(own=own.raw,xfer=xfer.raw,head=head.raw,model=body['model']))
    budget=cut.budget
    from mesh.runtime.fleet_state_transfer import _bounded_statements
    db = f.journal.db
    lookup = 'SELECT identity,ready FROM trainer_cpu_handoff_install WHERE attempt=?'
    attempt_key = (x['attempt_id'],)
    with budget.locked(f._lock), budget.locked(f.journal.lock), ExitStack() as stack:
        # Shutdown can win during the immutable comparison. Refuse before
        # touching a closed connection or signing the first READY.
        H.require(not f._closing and not f._closed, D.REFUSED_STATE)
        execute = stack.enter_context(_bounded_statements(db, budget.deadline, budget.cancel))
        # CREATE IF NOT EXISTS can require the SQLite writer even when the
        # table already exists. Exact READY replay only needs a reader.
        if execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_handoff_install'").fetchone() is None:
            execute('CREATE TABLE IF NOT EXISTS trainer_cpu_handoff_install '
                '(attempt TEXT PRIMARY KEY, identity BLOB NOT NULL, ready BLOB NOT NULL)')
        old = execute(lookup, attempt_key).fetchone()
        if old is None:
            # Another connection can finish the same attempt while we wait.
            # Acquire the durable writer before issuing the first signature.
            execute('BEGIN IMMEDIATE')
            try:
                cut._participant_fences();cut._check_current()
                old = execute(lookup, attempt_key).fetchone()
                if old is None:
                    H.require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
                    encoded=S.ownership_schema('ready',run).encode(ready_body)
                    cut._participant_fences();cut._check_current()
                    ReadBudget(min(deadline,cut.budget.deadline),cancel).check()
                    budget.check()
                    ready=envelope.sign('ready',encoded,f.learner.identity.seed)
                    execute('INSERT INTO trainer_cpu_handoff_install VALUES (?,?,?)',(x['attempt_id'],identity,ready))
                    if P.policy(run)['v'] >= 2:
                        f.state_pages.release_in_transaction(execute, body['model'], 'handoff')
                execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
        if old is not None:
            H.require(bytes(old[0]) == identity,D.PAYLOAD_FORK)
            ready=bytes(old[1])
            H.require(envelope.verify('ready',ready,f.learner.identity.node_pubkey).body_bytes ==
                S.ownership_schema('ready',run).encode(ready_body),D.REFUSED_DIGEST)
    if old is not None and P.policy(run)['v'] >= 2:
        with f.live_journal(budget):
            f.state_pages.forget(body['model'], owner='handoff', budget=budget)
    cut._participant_fences();cut._check_current()
    # A replay uses the retained READY, but still belongs to THIS caller.
    # Its cancellation can arrive during the original signature/source
    # verification; the cut's supervisor-wide cancellation is independent.
    H.require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    return dict(ready=ready,state_digest=state_digest,head_digest=ids.sha256(head.raw))


def install_target(fleet,owner,snapshot,*,deadline):
    """Production target caller: atomic full install, two physical readbacks."""
    # Reading the sealed pages and preparing the independently measured
    # physical readbacks inspect identical immutable bytes in ONE install.
    # Share only bounded byte arithmetic; every current supervisor/source,
    # signature, READY, receipt and original deadline check still runs.
    with cbor.decoding_scope():
        return _install_target(fleet,owner,snapshot,deadline=deadline)


def _install_target(fleet,owner,snapshot,*,deadline):
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    H.require(type(owner) is CpuOwnerState and owner.backend.run['rank_count'] == 1,D.REFUSED_BINDING)
    run=owner.backend.run
    point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(snapshot['point'])['body'])
    install_budget = _InstallBudget.from_snapshot(snapshot, deadline, fleet.client.endpoint.cancel)
    deadline = install_budget.deadline
    install_budget.check()
    from mesh.runtime.fleet_state_transfer import paired_page_reader
    model_schema = P.descriptor_schema(run)
    descriptor = model_schema.decode(snapshot['model'])
    with paired_page_reader(fleet, descriptor, install_budget) as fetch:
        raw,_=P.read(descriptor,fetch,run_object=run,deadline=deadline,cancel=install_budget.cancel,
            collect=True,retain_pages=False)
    state=load_block(raw,geometry=owner.geometry,block=0,expected_digest=point['state_digest'],state_type=BlockInstallState)
    del raw
    def before_commit():
        install_budget.check()
        H.require(time.time_ns()//1_000_000 < point['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
        # Complete candidate reconstruction can outlive the target's source
        # authority. Revalidate the original SEALED tuple through its actual
        # supervisor before changing any resident numerical state. Unrelated
        # signed heads may advance; the exact I/E/point/model bytes may not.
        from mesh.runtime.join_provider import _retry_read
        current=_retry_read(lambda:fleet.client.request('CpuHandoffSnapshot',{},deadline=deadline),
            max(0,deadline-time.monotonic()),deadline=deadline,cancel=fleet.client.endpoint.cancel)
        H.require(all(current.get(key) == snapshot[key] for key in
            ('own','head','xfer','point','model','source_expiry_unix_ms')),
            D.HEAD_BELOW_FLOOR,'current SEALED handoff differs from the restored candidate')
        install_budget.check()
        H.require(time.time_ns()//1_000_000 < point['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    with install_budget.locked(owner.backend._lock):
        owner.install_block(state,expected_digest=point['state_digest'],head_bytes=snapshot['head'],
            before_commit=before_commit)
        first,second=owner.capture_block(),owner.capture_block()
        # Each independently captured block includes all twelve immutable component bytes.
        H.require(first == second == state,D.REFUSED_DIGEST)
        del second, state
        measured = first.to_bytes()
        del first
        model,pages=P.prepare(measured,run_object=run,block=0,
            term=descriptor['term'],fold_seq=descriptor['fold_seq'])
        del measured
        # The freshly prepared descriptor contains the digest of this physical readback.
        measured_digest = model_schema.decode(model)['state_digest']
        from mesh.runtime.fleet_state_transfer import restore_capture_pages, stage_local_pages
        stage_local_pages(fleet, run, model, pages, deadline, owner='handoff')
        del pages
        # A genuine head adoption can reject the closing source check even
        # after the supervisor has durably retained this exact READY. Repeat
        # the SAME preparation/body inside the original install deadline;
        # its journal and all current SEALED/source/physical checks still run.
        # An ambiguous MAC outcome or an authority refusal remains terminal.
        while True:
            install_budget.check()
            H.require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            H.require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
            try:
                result=fleet.client.request('CpuHandoffInstalled',dict(model=model),deadline=deadline)
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.RETRY_UNAVAILABLE):raise
                H.require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
                time.sleep(min(.02,max(0,deadline-time.monotonic())))
                install_budget.check()
                restore_capture_pages(fleet, owner, model, 'handoff', deadline)
        H.require(result['state_digest'] == measured_digest and result['head_digest'] == ids.sha256(snapshot['head']),D.REFUSED_DIGEST)
        # The original READY can already be durable when the authenticated
        # reply returns. Retain it, but close THIS physical caller's original
        # allocation before reporting installation success to the workflow.
        from mesh.runtime.committed_reads import ReadBudget as ReplyBudget
        ReplyBudget(deadline,fleet.client.endpoint.cancel).check()
        install_budget.check()
        return result
