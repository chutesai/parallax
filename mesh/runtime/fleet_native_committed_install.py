"""Install an accepted native owner successor through the existing safe point.

The original E head, publisher signature and complete twelve-component state
come from SupervisorNativeState. This workflow supplies neither numerical
authorization nor training permission. Full TrainerMounts, LR, qualification
and permission remain mandatory in NativeExecution.install_committed.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import os
import time

from mesh.control import schema as S
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
from mesh.runtime.join_control_pack import require
from mesh.runtime.owner_assignment import OWN_ROW
from mesh.runtime.promotion_adoption import HEAD_RECORD
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class NativeCommittedControl:
    """An unchanged ACTIVE owner/head source; never a training capability."""
    def __init__(self, bootstrap, snapshot, *, deadline, verify_source: bool = True):
        require(type(bootstrap) is NativeBootstrap and type(snapshot) is dict and
            set(snapshot) == {'own', 'head', 'xfer', 'source_head_cid'} and
            ids.is_cid(snapshot['source_head_cid']), D.REFUSED_BINDING)
        self.bootstrap, self.inputs = bootstrap, bootstrap.inputs
        self.fleet, self.run = bootstrap.fleet, bootstrap.inputs.run_object
        require(S.is_native_owner_layout(self.run) and
            self.run.get('state_paging', {}).get('v') == 4, D.REFUSED_POLICY)
        require(S.binding_of(self.fleet.client.context) == S.binding_of(self.run) and
            (self.fleet.client.context['participant_id'], self.fleet.client.context['incarnation']) ==
            (self.inputs.participant_id, self.inputs.incarnation), D.WRONG_INCARNATION)
        self.own, self.head, self.xfer = (snapshot[n] for n in ('own', 'head', 'xfer'))
        own, head = OWN_ROW.decode(self.own), HEAD_RECORD.decode(self.head)
        self.block = own['block']
        require(own['state'] == 'ACTIVE' and own['block'] == head['block'] and
            own['term'] == head['term'] and (own['holder_pid'], own['holder_inc']) ==
            (self.inputs.participant_id, self.inputs.incarnation), D.REFUSED_TERM)
        if self.xfer:
            x = S.ownership_schema('xfer', self.run).decode(self.xfer)
            require(x['block'] == self.block and x['status'] == 'DONE' and not x['attempt_active'],
                D.REFUSED_ATTEMPT)
        self.budget = ReadBudget(deadline, self.fleet.client.endpoint.cancel)
        self.state_digest = None
        self._execution = None
        if verify_source:
            self.check()
        else:
            self.budget.check()
            with self.fleet.client.operation_deadline(self.budget.deadline):
                require(self.inputs.fence_source() is None, D.REVOKED)
            self.budget.check()

    def query(self, op, body):
        self.budget.check()
        result = None
        for attempt in range(10):
            try:
                result = self.fleet.client.request(op, body, deadline=self.budget.deadline)
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 9:
                    raise
                self.budget.check()
                if self.fleet.client.endpoint.cancel.wait(min(0.2, max(0.0, self.budget.deadline - time.monotonic()))):
                    raise DynError(D.REVOKED) from None
        self.budget.check()
        return result

    def check(self):
        self.budget.check()
        with self.fleet.client.operation_deadline(self.budget.deadline):
            self._check_sources()
        self.budget.check()

    def _check_sources(self):
        if self._execution is not None:
            # A backend's final physical commit guard calls this via its
            # original bootstrap permission callback. Unlike I transfer, this
            # scope retains EVERY ordinary training/LR/LT/mount predicate.
            self._execution._check(budget=self.budget)
        require(self.inputs.fence_source() is None, D.REVOKED)
        observed = self.query('NativeHandoffObserve', dict(block=self.block))
        require(type(observed) is dict and set(observed) ==
            {'own', 'head', 'xfer', 'source_head_cid'} and ids.is_cid(observed['source_head_cid']) and
            (observed['own'], observed['head'], observed['xfer']) == (self.own, self.head, self.xfer),
            D.HEAD_BELOW_FLOOR, 'accepted owner installation source changed')
        require(self.inputs.fence_source() is None, D.REVOKED)

    @contextmanager
    def scope(self, execution):
        from mesh.runtime.fleet_provider import NativeExecution
        require(type(execution) is NativeExecution and execution.inputs is self.inputs and
            not self.bootstrap._active and self.bootstrap._owner_operation is None and
            self._execution is None, D.REFUSED_STATE)
        self._execution = execution
        self.bootstrap._owner_operation = self
        try:
            self.check()
            yield
            self.check()
        finally:
            self.bootstrap._owner_operation = None
            self._execution = None

    def state(self):
        from mesh.runtime.fleet_native_pages import read_verified_state
        value = self.query('NativeStateSnapshot', dict(block=self.block))
        require(type(value) is dict and set(value) == {'model', 'head', 'state_digest',
            'rank_digests', 'source_head_cid'} and value['head'] == self.head and
            ids.is_cid(value['source_head_cid']), D.HEAD_BELOW_FLOOR)
        head = HEAD_RECORD.decode(self.head)
        from mesh.runtime.fleet_native_opening_numerical import enabled
        if enabled(self.run) and head['fold_seq'] == 2:
            result = self.query('NativeAcceptedResult', dict(head_cid=ids.cid(self.head)))
            require(type(result) is dict and set(result) == {'head_cid','source_head_cid','packet','record'}
                    and result['head_cid'] == ids.cid(self.head) and
                    result['source_head_cid'] == value['source_head_cid'], D.HEAD_BELOW_FLOOR)
            aggregate = S.AGGREGATION_SET.decode(result['record'])
            require(S.binding_of(aggregate) == S.binding_of(self.run) and
                    (aggregate['object_id'], aggregate['round_id']) == (str(self.block), head['fold_seq']) and
                    aggregate['accepted_set_cid'] == ids.cid(cbor.encode([ids.cid(result['packet'])])),
                    D.REFUSED_DIGEST)
        doc = P.describe(value['model'], run_object=self.run, block=self.block,
            term=head['term'], fold_seq=head['fold_seq'])
        require(doc is not None and doc['v'] == 5, D.REFUSED_POLICY)
        actual = read_verified_state(doc, lambda cid: self.query('StatePageRead', dict(cid=cid))['raw'],
            run_object=self.run, deadline=self.budget.deadline, cancel=self.budget.cancel)
        require(actual.state_digest == value['state_digest'] and
            list(actual.rank_digests()) == value['rank_digests'], D.REFUSED_DIGEST)
        self.check()
        self.state_digest = actual.state_digest
        return actual, value['model']

    def report_install(self, actual, model):
        from mesh.runtime.fleet_native_pages import stage_fold_pages
        # Match the repeated physical readback to every original page.
        # A warm supervisor only needs the bytes missing from its own disk.
        head = HEAD_RECORD.decode(self.head)
        require(actual.block == self.block and actual.state_digest == self.state_digest, D.REFUSED_DIGEST)
        descriptor, pages = P.prepare(actual.to_bytes(), run_object=self.run,
            block=self.block, term=head['term'], fold_seq=head['fold_seq'])
        require(descriptor == model, D.REFUSED_DIGEST)
        stage_fold_pages(self.fleet, descriptor, pages, self.budget)
        report = self.query('NativeStateInstalled', dict(block=self.block, model=descriptor))
        require(type(report) is dict and set(report) ==
            {'state_digest', 'rank_digests', 'head_digest', 'source_head_cid'} and
            report['state_digest'] == actual.state_digest and
            report['rank_digests'] == list(actual.rank_digests()) and
            report['head_digest'] == ids.sha256(self.head) and ids.is_cid(report['source_head_cid']),
            D.REFUSED_DIGEST)
        self.check()
        return report


class NativeCommittedInstaller:
    """Retain the original successor/deadline until exact physical reporting.

    Same-head polling cannot overwrite productive local adapter progress with
    its earlier E base. An uncertain physical install requires exact readback;
    neither a restart nor a new poll funds a replacement original deadline or
    repeats device installation. A gap or new term still refuses.
    """
    def __init__(self, fleet, bootstrap, state_path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        require(type(bootstrap) is NativeBootstrap and bootstrap.fleet is fleet, D.REFUSED_BINDING)
        self.fleet, self.bootstrap, self.run = fleet, bootstrap, bootstrap.inputs.run_object
        self.subject = (bootstrap.inputs.participant_id, bootstrap.inputs.incarnation)
        self.journal = OwnerRpcJournal(Path(state_path).with_suffix('.native-committed.sqlite'))
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS native_committed_install '
                '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
            row = self.journal.db.execute('SELECT raw FROM native_committed_install WHERE id=1').fetchone()
            self.value = None if row is None else cbor.decode(row[0])
            if self.value is not None:
                fields = {'run', 'participant_id', 'incarnation', 'installed', 'target', 'end', 'state_digest', 'report'}
                legacy = type(self.value) is dict and set(self.value) == fields
                require(type(self.value) is dict and (legacy or set(self.value) == fields | {'v', 'phase'}) and
                    self.value['run'] == S.RUN_OBJECTS.encode(self.run) and
                    (self.value['participant_id'], self.value['incarnation']) == self.subject, D.PAYLOAD_FORK)
                if legacy:
                    # Old pending rows cannot tell whether physical mutation
                    # ran. Keep the exact original target/deadline and demand
                    # readback; never reinterpret them as unstarted work.
                    self.value.update(v=2, phase='uncertain' if self.value['target'] else 'idle')
                require(type(self.value['v']) is int and self.value['v'] == 2 and
                    self.value['phase'] in ('idle', 'prepared', 'uncertain', 'captured') and
                    type(self.value['report']) is dict, D.UNKNOWN_COMMIT)
                HEAD_RECORD.decode(self.value['installed'])
                if self.value['target']:
                    HEAD_RECORD.decode(self.value['target'])
                    require(math.isfinite(cbor.from_f64be(self.value['end'])) and
                        self.value['end'] and type(self.value['state_digest']) is bytes and
                        len(self.value['state_digest']) in (0, 32) and
                        self.value['phase'] in ('prepared', 'uncertain', 'captured') and
                        (self.value['phase'] != 'captured' or len(self.value['state_digest']) == 32),
                        D.UNKNOWN_COMMIT)
                else:
                    require(self.value['end'] == self.value['state_digest'] == b'' and
                        self.value['phase'] == 'idle', D.UNKNOWN_COMMIT)
                if legacy:self.save()
            from mesh.runtime.fleet_native_install_handoff import initialize
            initialize(self)
        except BaseException:
            self.journal.close()
            raise

    def save(self, value=None):
        value = self.value if value is None else value
        self.journal.db.execute('INSERT OR REPLACE INTO native_committed_install VALUES (1,?)',
            (cbor.encode(value),))
        self.value = value

    def close(self):
        self.journal.close()

    def reconcile_handoff(self, execution, workflow):
        from mesh.runtime.fleet_native_install_handoff import reconcile
        return reconcile(self, execution, workflow)

    def __call__(self, execution, *, mounts_checked: bool = False):
        require(execution.inputs is self.bootstrap.inputs and self.journal.same_boot, D.REFUSED_BINDING)
        end = (cbor.from_f64be(self.value['end']) if self.value is not None and self.value['target'] else
            time.monotonic() + self.run['limits']['rpc_query_deadline_ms']/1000)
        budget = ReadBudget(end, self.fleet.client.endpoint.cancel)
        with budget.locked(self.journal.lock):
            return self._turn(execution, budget, mounts_checked=mounts_checked)

    def _turn(self, execution, budget, *, mounts_checked: bool = False):
        # In particular, this path cannot use the pre-training owner-service
        # call in NativeRankHost.turn to evade missing numerical/FAA/LT mounts.
        if self.value is not None and self.value['target']:
            # A competing caller may have retained a pending operation while
            # this caller waited for the journal. Its EARLIER original end
            # governs every read, including the first mount observation.
            budget = ReadBudget(min(budget.deadline, cbor.from_f64be(self.value['end'])), budget.cancel)
        budget.check()
        dedup_enabled = os.environ.get('MESH_COMMITTED_OBSERVE_DEDUP', '1').strip().lower() not in ('0', 'false', 'no', 'off')
        if (not dedup_enabled) or (not mounts_checked) or (self.value is not None and self.value['target']):
            with self.fleet.client.operation_deadline(budget.deadline):
                self.fleet.require_mounts()
        budget.check()
        if self.value is None:
            original = self.bootstrap.snapshot
            require(type(original) is dict and bool(original['head']), D.RETRY_UNAVAILABLE)
            HEAD_RECORD.decode(original['head'])
            self.save(dict(v=2, phase='idle', run=S.RUN_OBJECTS.encode(self.run),
                participant_id=self.subject[0], incarnation=self.subject[1], installed=original['head'],
                target=b'', end=b'', state_digest=b'', report={}))
        v = self.value
        previous = HEAD_RECORD.decode(v['installed'])
        # The journal wait and mount observation consume THIS original poll.
        # Neither can renew its read allocation before the accepted target is
        # known. A genuinely new successor below retains its distinct original
        # active-workflow allocation, persisted before any physical entry.
        end = budget.deadline
        budget.check()
        observed = None
        for attempt in range(10):
            try:
                observed = self.fleet.client.request('NativeHandoffObserve', dict(block=previous['block']), deadline=end)
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 9:
                    raise
                budget.check()
                if self.fleet.client.endpoint.cancel.wait(min(0.2, max(0.0, end - time.monotonic()))):
                    raise DynError(D.REVOKED) from None
        budget.check()
        require(type(observed) is dict and type(observed.get('head')) is bytes, D.REFUSED_BINDING)
        if not v['target'] and observed['head'] == v['installed']:
            # Identical head bytes alone cannot inherit a departed owner's
            # subject, term or fence. This does not read or reset local tensors.
            if self.handoff is None:
                NativeCommittedControl(self.bootstrap, observed, deadline=end, verify_source=not dedup_enabled)
            else:
                from mesh.runtime.fleet_native_install_handoff import same_head
                same_head(self, observed, budget)
            return False
        head = HEAD_RECORD.decode(observed['head'])
        term = previous['term']
        if self.handoff is not None:
            from mesh.runtime.fleet_native_install_handoff import successor_term
            term = successor_term(self, observed)
        require((head['block'], head['term'], head['fold_seq'], head['previous_head_digest']) ==
            (previous['block'], term, previous['fold_seq']+1, ids.sha256(v['installed'])),
            D.REFUSED_PREDECESSOR, 'native owner installation requires its direct accepted successor')
        require(not v['target'] or observed['head'] == v['target'], D.PAYLOAD_FORK)
        if not v['target']:
            budget.check()
            # Only a new original accepted successor receives an allocation.
            # Persist it BEFORE fetching pages or entering device installation.
            v = dict(v, target=observed['head'], phase='prepared', end=cbor.f64be(time.monotonic() +
                self.run['limits']['active_workflow_budget_ms']/1000))
            self.save(v)
        control = NativeCommittedControl(self.bootstrap, observed, deadline=cbor.from_f64be(v['end']))
        state, model = control.state()
        require(not v['state_digest'] or v['state_digest'] == state.state_digest, D.PAYLOAD_FORK)
        # Keep the reported resident exclusive until its receipt is durable.
        # Cancellation still reaches the backend independently of these locks.
        with control.budget.locked(execution._operations), control.budget.locked(execution._lock):
            if v['phase'] == 'prepared':
                # A crash on either side of the device call requires readback.
                self.save(dict(v, phase='uncertain', state_digest=state.state_digest))
                actual = execution.install_committed(control, state)
            else:
                from mesh.runtime.fleet_native_install_recovery import readback
                actual = readback(execution, control, state)
            require(actual.to_bytes() == state.to_bytes(), D.REFUSED_DIGEST)
            self.save(dict(v, phase='captured', state_digest=state.state_digest))
            report = control.report_install(actual, model)
            with self.fleet.client.operation_deadline(control.budget.deadline):
                self.fleet.require_mounts()
            control.check()
            installed = dict(v, installed=v['target'], target=b'', end=b'', state_digest=b'',
                             report=report, phase='idle')
            if self.handoff is None:
                self.save(installed)
            else:
                from mesh.runtime.fleet_native_install_handoff import finish
                finish(self, installed)
            return True
