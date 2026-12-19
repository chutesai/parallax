"""Reconcile an already installed I target with the ordinary E install journal.

The original handoff workflow owns physical installation and its deadline.
This adapter only reads back that completed installation and obtains the
existing supervisor's full I/E report. It never installs or authorizes work.
Its local anchor records the different owner and publisher terms explicitly;
the first new E still needs its own unchanged full candidate/source checks.
"""
from contextlib import nullcontext

from mesh.control import schema as S
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.runtime.owner_assignment import OWN_ROW
from mesh.runtime.promotion_adoption import HEAD_RECORD
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


TABLE = 'native_committed_handoff'


def initialize(installer):
    db = installer.journal.db
    db.execute(f'CREATE TABLE IF NOT EXISTS {TABLE} '
        '(attempt TEXT PRIMARY KEY, active INTEGER NOT NULL, raw BLOB NOT NULL)')
    rows = db.execute(f'SELECT attempt,active,raw FROM {TABLE}').fetchall()
    require(len(rows) <= installer.run['replay_window_keys'], D.REFUSED_LIMIT)
    installer.completed_handoffs = {}
    active = []
    for attempt, enabled, raw in rows:
        value = validate(installer, cbor.decode(raw))
        require(attempt == value['attempt'] and enabled in (0, 1), D.UNKNOWN_COMMIT)
        installer.completed_handoffs[attempt] = value
        if enabled:active.append(value)
    require(len(active) <= 1, D.UNKNOWN_COMMIT)
    installer.handoff = active[0] if active else None
    if installer.handoff is not None:
        require(installer.value is not None and
            installer.value['installed'] == installer.handoff['head'], D.UNKNOWN_COMMIT)


def validate(installer, value):
    require(type(value) is dict and set(value) ==
        {'v', 'run', 'participant_id', 'incarnation', 'attempt', 'own', 'head', 'xfer',
         'model', 'state_digest', 'report'} and type(value['v']) is int and value['v'] == 1 and
        value['run'] == S.RUN_OBJECTS.encode(installer.run) and
        (value['participant_id'], value['incarnation']) == installer.subject, D.UNKNOWN_COMMIT)
    own, head = OWN_ROW.decode(value['own']), HEAD_RECORD.decode(value['head'])
    x = S.ownership_schema('xfer', installer.run).decode(value['xfer'])
    require(x['attempt_id'] == value['attempt'] and x['kind'] == 'handoff' and
        x['status'] == 'DONE' and not x['attempt_active'] and own['state'] == 'ACTIVE' and
        (own['holder_pid'], own['holder_inc']) == (x['to_pid'], x['to_inc']) == installer.subject and
        own['block'] == head['block'] == x['block'] and own['term'] == x['expected_own_term']+1 and
        head['term'] < x['expected_own_term'] and head['fold_seq'] == x['cut_fold_seq'] and
        own.get('retained_manifest_cid') == x.get('manifest_cid') and 'xfer_attempt' not in own and
        value['state_digest'] == x['state_digest'], D.UNKNOWN_COMMIT)
    doc = P.describe(value['model'], run_object=installer.run, block=head['block'],
        term=head['term'], fold_seq=head['fold_seq'])
    require(doc is not None and doc['v'] == 5, D.UNKNOWN_COMMIT)
    report = value['report']
    require(type(report) is dict and set(report) ==
        {'state_digest', 'rank_digests', 'head_digest', 'source_head_cid'} and
        report['state_digest'] == value['state_digest'] and report['head_digest'] == ids.sha256(value['head']) and
        type(report['rank_digests']) is list and len(report['rank_digests']) == installer.run['rank_count'] and
        all(type(d) is bytes and len(d) == 32 for d in report['rank_digests']) and
        ids.is_cid(report['source_head_cid']), D.UNKNOWN_COMMIT)
    return value


def _source(installer, observed, budget, *, expected=None):
    """The installed MAC host repeats both physical receipt sets and all pages."""
    budget.check()
    require(type(observed) is dict and set(observed) == {'own', 'head', 'xfer', 'source_head_cid'} and
        ids.is_cid(observed['source_head_cid']), D.REFUSED_BINDING)
    own = OWN_ROW.decode(observed['own'])
    head = HEAD_RECORD.decode(observed['head'])
    x = S.ownership_schema('xfer', installer.run).decode(observed['xfer'])
    require(own['state'] == 'ACTIVE' and x['kind'] == 'handoff' and x['status'] == 'DONE' and
        not x['attempt_active'] and (own['holder_pid'], own['holder_inc']) ==
        (x['to_pid'], x['to_inc']) == installer.subject and own['term'] == x['expected_own_term']+1 and
        own['block'] == head['block'] == x['block'] and head['term'] < x['expected_own_term'] and
        head['fold_seq'] == x['cut_fold_seq'], D.REFUSED_ATTEMPT)
    if expected is not None:
        require(all(observed[k] == expected[k] for k in ('own', 'head', 'xfer')), D.HEAD_BELOW_FLOOR)
    client = installer.fleet.client
    result = client.request('NativeStateSnapshot', dict(block=head['block']), deadline=budget.deadline)
    budget.check()
    require(type(result) is dict and set(result) == {'model', 'head', 'state_digest',
        'rank_digests', 'source_head_cid'} and result['head'] == observed['head'] and
        result['state_digest'] == x['state_digest'] and ids.is_cid(result['source_head_cid']), D.REFUSED_DIGEST)
    current = client.request('NativeHandoffObserve', dict(block=head['block']), deadline=budget.deadline)
    budget.check()
    require(type(current) is dict and set(current) == set(observed) and
        ids.is_cid(current['source_head_cid']) and
        all(current[k] == observed[k] for k in ('own', 'head', 'xfer')), D.HEAD_BELOW_FLOOR)
    with client.operation_deadline(budget.deadline):
        require(installer.bootstrap.inputs.fence_source() is None, D.REVOKED)
    budget.check()
    return result


def reconcile(installer, execution, workflow):
    """Adopt only an original DONE target already installed by the I workflow."""
    from mesh.runtime.fleet_native_transfer import NativeHandoffWorkflow, NativeTransferControl
    from mesh.runtime.fleet_provider import NativeExecution
    require(type(workflow) is NativeHandoffWorkflow and type(execution) is NativeExecution and
        workflow.bootstrap is installer.bootstrap and execution.inputs is installer.bootstrap.inputs and
        workflow.value['phase'] == 'done' and workflow.value['install_source'] and
        workflow.value['ready'] and workflow.journal.same_boot and installer.journal.same_boot,
        D.REFUSED_BINDING)
    known = installer.completed_handoffs.get(workflow.value['attempt'])
    if known is not None:
        require(not installer.fleet.client.endpoint.cancel.is_set(), D.REVOKED)
        previous = validate(installer, known)
        require(previous['state_digest'] == workflow.value['state_digest'] and
            previous['model'] == workflow.value['model'], D.PAYLOAD_FORK)
        return False  # A retained completion creates no new work/allocation.
    budget = ReadBudget(workflow.end, installer.fleet.client.endpoint.cancel)
    # An earlier unresolved E install can never be discarded by an I receipt.
    if installer.value is not None and installer.value['target']:
        budget = ReadBudget(min(budget.deadline, cbor.from_f64be(installer.value['end'])), budget.cancel)
    with budget.locked(installer.journal.lock):
        budget.check()
        old = installer.journal.db.execute(f'SELECT raw FROM {TABLE} WHERE attempt=?',
            (workflow.value['attempt'],)).fetchone()
        if old is not None:
            previous = validate(installer, cbor.decode(old[0]))
            require(previous['state_digest'] == workflow.value['state_digest'] and
                previous['model'] == workflow.value['model'], D.PAYLOAD_FORK)
            return False  # Never rebase again after productive work or a later E.
        require(installer.value is None or not installer.value['target'], D.UNKNOWN_COMMIT)
        require(installer.handoff is None, D.UNKNOWN_COMMIT)
        client = installer.fleet.client
        observed = client.request('NativeHandoffObserve', dict(block=workflow.value['block']),
            deadline=budget.deadline)
        budget.check()
        control = NativeTransferControl(installer.bootstrap, observed, deadline=budget.deadline)
        require(not control.donor and control.x['status'] == 'DONE' and
            control.x['attempt_id'] == workflow.value['attempt'] and
            control.state_digest == workflow.value['state_digest'], D.REFUSED_ATTEMPT)
        original = cbor.decode(workflow.value['install_source'])
        sealed = S.ownership_schema('xfer', installer.run).decode(original['xfer'])
        prior_owner = OWN_ROW.decode(original['own'])
        require(sealed['status'] == 'OPEN' and sealed['attempt_active'] and
            prior_owner['state'] == 'SEALED' and prior_owner['block'] == control.block and
            prior_owner['term'] == sealed['expected_own_term'] and
            prior_owner.get('xfer_attempt') == sealed['attempt_id'] and
            prior_owner.get('retained_manifest_cid') == sealed['manifest_cid'] and
            sealed['attempt_id'] == control.x['attempt_id'] and original['head'] == control.head and
            all(sealed[k] == control.x[k] for k in ('block', 'from_pid', 'from_inc', 'to_pid', 'to_inc',
                'expected_own_term', 'manifest_cid', 'state_digest', 'ready_digest', 'cut_fold_seq')),
            D.PAYLOAD_FORK)
        # Hold the same host locks across the entire readback/report. Keep all
        # ordinary gates outside I's narrow permission scope, too.
        native = nullcontext() if execution.spark else budget.locked(execution._backend._lock)
        with (client.operation_deadline(budget.deadline), budget.locked(execution._operations),
              budget.locked(execution._lock), native):
            try:
                execution._check(budget=budget)
                installer.fleet.require_mounts()
                expected = _source(installer, observed, budget)
                require(expected['model'] == workflow.value['model'], D.REFUSED_DIGEST)
                actual = execution.owner_transfer(control, 'capture')
                require(actual.state_digest == expected['state_digest'] and
                    list(actual.rank_digests()) == expected['rank_digests'], D.UNKNOWN_COMMIT)
                model, pages = P.prepare(actual.to_bytes(), run_object=installer.run,
                    block=control.block, term=HEAD_RECORD.decode(control.head)['term'],
                    fold_seq=control.x['cut_fold_seq'])
                require(model == expected['model'], D.UNKNOWN_COMMIT)
                for cid, raw in pages.items():
                    budget.check()
                    require(client.request('StatePageStage', dict(raw=raw), deadline=budget.deadline) ==
                        dict(cid=cid), D.REFUSED_DIGEST)
                report = client.request('NativeStateInstalled', dict(block=control.block, model=model),
                    deadline=budget.deadline)
                budget.check()
                require(_source(installer, observed, budget) == expected, D.HEAD_BELOW_FLOOR)
                execution._check(budget=budget)
                installer.fleet.require_mounts()
                value = validate(installer, dict(v=1, run=S.RUN_OBJECTS.encode(installer.run),
                    participant_id=installer.subject[0], incarnation=installer.subject[1],
                    attempt=workflow.value['attempt'], own=control.own, head=control.head, xfer=control.xfer,
                    model=model, state_digest=actual.state_digest, report=report))
                require(report['rank_digests'] == list(actual.rank_digests()), D.REFUSED_DIGEST)
                count, = installer.journal.db.execute(f'SELECT COUNT(*) FROM {TABLE}').fetchone()
                require(count < installer.run['replay_window_keys'], D.REFUSED_LIMIT)
                control.check(); budget.check()
                # Both local journal records commit together. A lost report
                # reply simply repeats readback under the SAME I deadline.
                installed = dict(v=2, phase='idle', run=value['run'], participant_id=installer.subject[0],
                    incarnation=installer.subject[1], installed=control.head, target=b'', end=b'',
                    state_digest=b'', report=report)
                db = installer.journal.db
                db.execute('BEGIN IMMEDIATE')
                try:
                    db.execute(f'INSERT INTO {TABLE} VALUES (?,1,?)',
                        (value['attempt'], cbor.encode(value)))
                    db.execute('INSERT OR REPLACE INTO native_committed_install VALUES (1,?)',
                        (cbor.encode(installed),))
                    db.execute('COMMIT')
                except BaseException:
                    db.execute('ROLLBACK')
                    raise
                installer.value, installer.handoff = installed, value
                installer.completed_handoffs[value['attempt']] = value
                return True
            except BaseException:
                execution.window.abort()
                raise


def same_head(installer, observed, budget):
    value = validate(installer, installer.handoff)
    result = _source(installer, observed, budget, expected=value)
    require(result['model'] == value['model'] and result['state_digest'] == value['state_digest'] and
        result['rank_digests'] == value['report']['rank_digests'], D.REFUSED_DIGEST)
    # Deliberately no physical capture/install: productive local bytes may
    # already differ from their accepted base and must remain untouched.


def successor_term(installer, observed):
    value = validate(installer, installer.handoff)
    require(all(observed[k] == value[k] for k in ('own', 'xfer')), D.HEAD_BELOW_FLOOR)
    return OWN_ROW.decode(value['own'])['term']


def finish(installer, installed):
    """Retire the old-term anchor atomically with its first accepted successor."""
    require(installer.handoff is not None, D.REFUSED_STATE)
    db = installer.journal.db
    db.execute('BEGIN IMMEDIATE')
    try:
        db.execute('INSERT OR REPLACE INTO native_committed_install VALUES (1,?)',
            (cbor.encode(installed),))
        db.execute(f'UPDATE {TABLE} SET active=0 WHERE attempt=?', (installer.handoff['attempt'],))
        db.execute('COMMIT')
    except BaseException:
        db.execute('ROLLBACK')
        raise
    installer.value, installer.handoff = installed, None
