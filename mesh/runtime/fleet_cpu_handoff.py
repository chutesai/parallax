"""Rank MAC preparation for CPU I handoff; signer stays in the supervisor."""
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from mesh.control import schema as S
from mesh.runtime import cpu_handoff as H, fleet_cpu_state as C
from mesh.runtime.fleet_state_pages import descriptor_schema
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.fleet_state_transfer import _bounded_statements, stage_local_pages as _stage_local_pages
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def stop_donor(fleet,owner,own_raw,*,deadline):
    """Latch the original numerical fence before this donor can Seal."""
    from mesh.runtime.committed_reads import ReadBudget as StopBudget
    budget=StopBudget(deadline,fleet.client.endpoint.cancel)
    with budget.locked(owner.backend._lock):
        owner.stop_after_handoff(own_raw,
            participant_id=fleet.client.context['participant_id'],incarnation=1)
        budget.check()


class CpuHandoffPipeline:
    """Concrete donor, exact target and durable rank workflow mount."""
    operations = frozenset(('CpuHandoffPrepare','CpuHandoffSnapshot','CpuHandoffInstalled'))

    def __init__(self, fleet):
        C.seal(fleet.learner.run_object)
        H.require('cpu_ownership' in fleet.learner.run_object, D.REFUSED_POLICY)
        H.require(callable(getattr(fleet.reads, 'cut', None)), D.RETRY_UNAVAILABLE)
        self.fleet = fleet
        self.driver_type = CpuExactHandoff

    def request(self, op, body, *, deadline, cancel):
        if op in ('CpuHandoffSnapshot','CpuHandoffInstalled'):
            from mesh.runtime.fleet_cpu_handoff_install import supervisor_install
            return supervisor_install(self.fleet,op,body,deadline=deadline,cancel=cancel)
        H.require(op in self.operations and type(body) is dict and set(body) == {'model', 'target_pid'})
        f, run = self.fleet, self.fleet.learner.run_object
        H.require(f.journal.same_boot, D.UNKNOWN_COMMIT)
        cut = f.reads.cut(deadline=deadline, cancel=cancel)
        H.require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.WRONG_RUN)
        # A live session and a new workflow allocation cannot extend the
        # donor's original signed CPU authorization, including on replay.
        from mesh.runtime.fleet_cpu_capture import _live_cut
        from mesh.runtime.cpu_trained_source import _TargetBudget
        _live_cut(cut)
        subject = H.subject(run, f.learner.pid)
        measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
            subject['measurement'], subject['node_pubkey']).body_bytes)
        member = cut.current_participant(f.learner.pid).value
        H.require(S.binding_of(measurement) == cut.binding
            and (measurement['participant_id'], measurement['incarnation'], measurement['execution_profile']) ==
                (f.learner.pid, f.learner.inc, run['execution_profile'])
            and (member['node_pubkey'], member['capacity_class'], member['package_digest']) ==
                (subject['node_pubkey'], measurement['capacity_class'], measurement['package_digest']), D.REFUSED_BINDING)
        expiry = measurement['expiry_unix_ms']
        now = time.time_ns()//1_000_000
        H.require(measurement['not_before_unix_ms'] <= now < expiry, D.REFUSED_DEADLINE)
        deadline = min(deadline, cut.budget.deadline, time.monotonic()+(expiry-now)/1000)
        cut.budget = _TargetBudget(deadline, cut.budget.cancel, expiry)
        own, head = cut.ownership(0), cut.head(0)
        H.require(own.value['state'] == 'ACTIVE' and (own.value['holder_pid'], own.value['holder_inc']) ==
            (f.learner.pid, f.learner.inc), D.REFUSED_TERM)
        H.subject(run, body['target_pid'])
        budget = cut.budget
        model = body['model']
        raw = f.assemble_state_pages(model, block=0, budget=budget)
        # The same rank-MAC descriptor bound every physical page read.
        # Compare the assembled buffer to its independently supplied digest.
        expected_digest = descriptor_schema(run).decode(model)['state_digest']
        state = load_block(raw, geometry=C.geometry(run), block=0,
            expected_digest=expected_digest, state_type=BlockInstallState)
        identity = cbor.encode(dict(model=model, target_pid=body['target_pid'],
            head=head.raw, own=own.raw))
        key = ids.cid(identity)
        db = f.journal.db
        lookup = 'SELECT request,point FROM trainer_cpu_handoff WHERE identity=?'
        @contextmanager
        def journal_access():
            with budget.locked(f._lock), budget.locked(f.journal.lock):
                H.require(not f._closing and not f._closed, D.REFUSED_STATE)
                with _bounded_statements(db, budget.deadline, budget.cancel) as execute:
                    yield execute

        with journal_access() as execute:
            # The statement that originally created the table can still need
            # the SQLite writer on its next execution. Replay is a read.
            if execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_handoff'").fetchone() is None:
                execute('CREATE TABLE IF NOT EXISTS trainer_cpu_handoff '
                    '(identity BLOB PRIMARY KEY, request BLOB NOT NULL, point BLOB NOT NULL)')
            old = execute(lookup, (key,)).fetchone()
        if old is not None:
            H.require(bytes(old[0]) == identity, D.PAYLOAD_FORK)
            signed = bytes(old[1])
            point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point', signed,
                f.learner.identity.node_pubkey).body_bytes)
            H.require(time.time_ns()//1_000_000 < point['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
            expected = H.state_from_head(run, head.raw, cut.blob)
            H.require(state == expected, D.REFUSED_DIGEST)
            with journal_access() as execute:
                H.require(execute(lookup, (key,)).fetchone() == old, D.PAYLOAD_FORK)
        else:
            end = min(expiry, time.time_ns()//1_000_000+run['limits']['active_workflow_budget_ms'])
            with ExitStack() as signer:
                write = None

                def reserve_signer():
                    nonlocal write
                    if write is None:
                        # Compare the complete committed state without excluding
                        # rank reads. Both signatures and the insert then share
                        # the original locks and a single SQLite reservation.
                        execute = signer.enter_context(journal_access())
                        execute('BEGIN IMMEDIATE')
                        write = execute
                        H.require(write(lookup, (key,)).fetchone() is None, D.RETRY_UNAVAILABLE,
                            'concurrent donor point retained; reread the original')
                    cut._participant_fences()
                    cut._check_current()
                    budget.check()
                    H.require(time.time_ns()//1_000_000 < end, D.REFUSED_DEADLINE)

                try:
                    signed, _, _ = H.prepare(state, cut, target_pid=body['target_pid'],
                        seed=f.learner.identity.seed, original_deadline_unix_ms=end, before_sign=reserve_signer)
                    cut._participant_fences()
                    cut._check_current()
                    write('INSERT INTO trainer_cpu_handoff VALUES (?,?,?)', (key, identity, signed))
                    cut._participant_fences()
                    cut._check_current()
                    H.require(time.time_ns()//1_000_000 < end, D.REFUSED_DEADLINE)
                    write('COMMIT')
                except BaseException:
                    if write is not None and db.in_transaction:
                        db.execute('ROLLBACK')
                    raise
        cut._participant_fences()
        cut._check_current()
        H.require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        # Full reconstruction and closing source validation also spend the
        # retained signature's lifetime. Replaying it cannot renew authority.
        point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(signed)['body'])
        H.require(time.time_ns()//1_000_000 < point['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        return dict(point=signed)


def prepare_donor(fleet, owner, *, target_pid, deadline):
    """Read every physical byte twice while holding the numerical lock."""
    # Reuse only bounded immutable byte arithmetic in this preparation;
    # tensor reads, comparisons and all supervisor source checks still run.
    with cbor.decoding_scope():
        return _prepare_donor(fleet,owner,target_pid=target_pid,deadline=deadline)


def _prepare_donor(fleet, owner, *, target_pid, deadline):
    from mesh.runtime import fleet_state_pages as P
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    H.require(type(owner) is CpuOwnerState, D.REFUSED_STATE)
    from mesh.runtime.committed_reads import ReadBudget
    with ReadBudget(deadline,fleet.client.endpoint.cancel).locked(owner.backend._lock):
        first, second = owner.capture_block(), owner.capture_block()
        H.require(first == second, D.REFUSED_DIGEST)
        lineage = [cbor.decode(raw) for l, e, raw in first._rows(first.component('publication_lineage'))
            if l is None and e is None]
        H.require(len(lineage) == 1 and S.binding_of(lineage[0]) == S.binding_of(owner.backend.run))
        model, pages = P.prepare(first.to_bytes(), run_object=owner.backend.run, block=0,
            term=lineage[0]['term'], fold_seq=lineage[0]['fold_seq'])
        _stage_local_pages(fleet, owner.backend.run, model, pages, deadline, owner='handoff')
        body = dict(model=model, target_pid=target_pid)
        while True:
            H.require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            H.require(not fleet.client.endpoint.cancel.is_set(), D.RETRY_UNAVAILABLE)
            try:
                return fleet.client.request('CpuHandoffPrepare', body, deadline=deadline)
            except DynError as exc:
                # A genuine accepted successor can race the original closing
                # source guard, including on an already retained safe point.
                # Repeat only this exact preparation/body under the SAME
                # original deadline. Its durable signature, full physical
                # state and current ownership/fence checks remain mandatory.
                # UNKNOWN or authority loss cannot authorize another attempt.
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE): raise
                H.require(not fleet.client.endpoint.cancel.is_set(), D.RETRY_UNAVAILABLE)
                time.sleep(min(.02, max(0, deadline-time.monotonic())))


_HANDOFF_RETRY = (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.UNKNOWN_COMMIT)


class _DonorDiscoveryExpired(DynError):
    """Only the topology query for a durably retained donor point expired."""


class CpuExactHandoff:
    """Persistent real rank caller for preparation, Seal, install and Activate.

    Every physical RPC uses the existing original owner request journal. The
    workflow's original lifetime and captured source survive rank restart.
    """
    def __init__(self,fleet,owner,path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.fleet,self.owner,self.run=fleet,owner,owner.backend.run
        self.journal=OwnerRpcJournal(path)
        try:
            H.require(self.journal.same_boot,D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_exact_handoff '
                '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
            old=self.journal.db.execute('SELECT raw FROM cpu_exact_handoff WHERE id=1').fetchone()
            self._saved_raw = None if old is None else old[0]
            self.value = None if old is None else self._decode_journal(old[0])
        except BaseException:
            self.journal.close();raise

    def _decode_journal(self, raw):
        value = cbor.decode(raw)
        H.require(type(value) is dict and value.get('layout') in ('cpu-exact-handoff-drain-v1',
            'cpu-exact-handoff-drain-v2', 'cpu-exact-handoff-drain-v3', 'cpu-exact-handoff-drain-v4'),
            D.UNKNOWN_COMMIT)
        H.require(value['run'] == S.RUN_OBJECTS.encode(self.run), D.PAYLOAD_FORK)
        return value

    def save(self, *, deadline=None):
        # A second opener can settle the very same signed RPC while this
        # opener is proving its recipients or waiting for its reply.
        raw = cbor.encode(self.value)
        end = cbor.from_f64be(self.value['end'])
        if self.value.get('deadline'):
            end = min(end, cbor.from_f64be(self.value['deadline']))
        # A settled action clears its journal deadline in the new row.
        # Its final write still spends the original action allocation.
        if deadline is not None:
            end = min(end, deadline)
        budget = ReadBudget(end, self.fleet.client.endpoint.cancel)
        try:
            with budget.locked(self.journal.lock), _bounded_statements(
                    self.journal.db, end, budget.cancel) as execute:
                if self._saved_raw is None:
                    written = execute('INSERT INTO cpu_exact_handoff VALUES (1,?) ON CONFLICT(id) DO NOTHING', (raw,))
                else:
                    written = execute('UPDATE cpu_exact_handoff SET raw=? WHERE id=1 AND raw=?', (raw, self._saved_raw))
                H.require(written.rowcount == 1, D.PAYLOAD_FORK, 'handoff checkpoint advanced concurrently')
                self._saved_raw = raw
        except BaseException:
            # In-memory mutations may only describe a successful durable write.
            self.value = None if self._saved_raw is None else cbor.decode(self._saved_raw)
            raise

    def _retain_completion(self, budget):
        complete = dict(self.value, phase='done')
        before, after = cbor.encode(self.value), cbor.encode(complete)
        with budget.locked(self.journal.lock), _bounded_statements(
                self.journal.db, budget.deadline, budget.cancel) as execute:
            if before != after:
                # One autocommit write. A second finisher can only replay
                # the same complete record, never overwrite a newer one.
                execute('UPDATE cpu_exact_handoff SET raw=? WHERE id=1 AND raw=?', (after, before))
            stored = execute('SELECT raw FROM cpu_exact_handoff WHERE id=1').fetchone()
            H.require(stored == (after,), D.PAYLOAD_FORK)
        self._saved_raw = after
        self.value = complete

    def retry(self,call,deadline):
        from mesh.wire.status import DynError
        while True:
            H.require(time.monotonic() < deadline and not self.fleet.client.endpoint.cancel.is_set(),D.REFUSED_DEADLINE)
            try:return call()
            except DynError as exc:
                if exc.status not in _HANDOFF_RETRY:raise
                time.sleep(min(.02,max(0,deadline-time.monotonic())))

    def query(self,op,body,*,deadline=None):
        end=min(cbor.from_f64be(self.value['end']),time.monotonic()+self.run['limits']['rpc_query_deadline_ms']/1000)
        if deadline is not None:end=min(end,deadline)
        return self.retry(lambda:self.fleet.client.request(op,body,deadline=end),end)

    def _observation_budget(self):
        from mesh.runtime.cpu_trained_source import _TargetBudget
        H.require(not self.value['pending'] and not self.value['deadline'], D.UNKNOWN_COMMIT)
        context = self.fleet.client.context
        subject = H.subject(self.run, context['participant_id'])
        measured = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
            subject['measurement'], subject['node_pubkey']).body_bytes)
        H.require(S.binding_of(measured) == S.binding_of(self.run)
            and (measured['participant_id'], measured['incarnation'], measured['execution_profile']) ==
            (context['participant_id'], context['incarnation'], self.run['execution_profile']), D.REFUSED_BINDING)
        now = time.time_ns() // 1_000_000
        expiry = measured['expiry_unix_ms']
        H.require(measured['not_before_unix_ms'] <= now < expiry, D.REFUSED_DEADLINE)
        end = min(cbor.from_f64be(self.value['end']), time.monotonic() + (expiry-now)/1000)
        return _TargetBudget(end, self.fleet.client.endpoint.cancel, expiry)

    def _initial_observation(self, op):
        """Wait for the donor order or either rank's first visible transfer."""
        from mesh.runtime.join_provider import READ_TRANSIENTS

        H.require(op in ('CpuDrainObserve', 'CpuHandoffSnapshot'), D.REFUSED_BINDING)
        wait = self._observation_budget()
        end, expiry = wait.deadline, wait.expiry_unix_ms
        query_seconds = self.run['limits']['rpc_query_deadline_ms'] / 1000
        while True:
            wait.check()
            deadline = min(end, time.monotonic() + query_seconds)
            try:
                observation = self.fleet.client.request(op, {}, deadline=deadline)
            except DynError as exc:
                if exc.status not in (*READ_TRANSIENTS, D.RETRY_NOT_LEADER):
                    raise
            else:
                ReadBudget(deadline, wait.cancel).check()
                wait.check()
                if op == 'CpuHandoffSnapshot' and not observation['xfer']:
                    # Transfer absence is part of this exact accepted cut.
                    # Only a successor can supply the first handoff. The
                    # waiting rank still reads the complete new snapshot there.
                    from mesh.runtime.fleet_cpu_window import await_source_successor
                    await_source_successor(self.fleet, self.run, dict(
                        source_head_cid=observation['source_head_cid'], source_expiry_unix_ms=expiry), end=end)
                    continue
                if op == 'CpuHandoffSnapshot' or observation['order']:
                    return observation, wait
            time.sleep(min(.05, max(0, end-time.monotonic())))

    def initialize(self):
        pid=self.fleet.client.context['participant_id']
        if self.value is None:
            layout = ('cpu-exact-handoff-drain-v4' if self.run.get('cpu_execution', {}).get('v') == 2
                else 'cpu-exact-handoff-drain-v1')
            end=time.monotonic()+self.run['limits']['active_workflow_budget_ms']/1000
            initial=dict(layout=layout,order=b'',run=S.RUN_OBJECTS.encode(self.run),phase='prepare' if pid == self.run['cpu_ownership']['initial_holder'] else 'waiting',
                end=cbor.f64be(end),
                point=b'',peers=[],index=0,receipts=[],pending=b'',deadline=b'',reply=b'',ready=b'')
            budget = ReadBudget(end, self.fleet.client.endpoint.cancel)
            with budget.locked(self.journal.lock), _bounded_statements(
                    self.journal.db, end, budget.cancel) as execute:
                # Another same-boot opener can advance this workflow after
                # our constructor saw an empty journal. Only allocate once.
                lookup = 'SELECT raw FROM cpu_exact_handoff WHERE id=1'
                row = execute(lookup).fetchone()
                if row is None:
                    execute('INSERT INTO cpu_exact_handoff VALUES (1,?) ON CONFLICT(id) DO NOTHING',
                            (cbor.encode(initial),))
                    row = execute(lookup).fetchone()
                H.require(row is not None, D.UNKNOWN_COMMIT)
                durable = self._decode_journal(row[0])
            self._saved_raw = row[0]
            self.value = durable
        if self.value['phase'] == 'prepare' and not self.value['point']:
            from mesh.control.controls import ORDER
            if not self.value['order']:
                observed, _ = self._initial_observation('CpuDrainObserve')
                order=ORDER.decode(observed['order'])
                H.require((order['participant_id'],order['incarnation'],order['action']) == (pid,1,'drain')
                    and observed['held_blocks'] == [0] and observed['complete'] is False,D.REFUSED_AUTH)
                controls=getattr(self.owner.backend,'_trainer_controls',None)
                H.require(controls is not None,D.RETRY_UNAVAILABLE,'real TrainerControls drain source is unbound')
                now=time.time_ns()//1_000_000
                H.require(now < order['expiry_unix_ms'],D.REFUSED_DEADLINE)
                # The original T45 wall authority and retained workflow end
                # also bound the physical-control guard, before any order is
                # retained. A stopped rank must not wait for the model lock.
                from mesh.runtime.cpu_trained_source import _TargetBudget
                order_budget=_TargetBudget(min(cbor.from_f64be(self.value['end']),
                    time.monotonic()+(order['expiry_unix_ms']-now)/1000),self.fleet.client.endpoint.cancel,
                    order['expiry_unix_ms'])
                with order_budget.locked(self.owner.backend._lock):
                    H.require(controls.drain_source(deadline=order_budget.deadline) == (0,),D.REFUSED_BINDING)
                    order_budget.check()
                now=time.time_ns()//1_000_000
                H.require(now < order['expiry_unix_ms'],D.REFUSED_DEADLINE)
                self._retain_preparation(order_budget, order=observed['order'],
                    end=cbor.f64be(min(order_budget.deadline, time.monotonic()+(order['expiry_unix_ms']-now)/1000)))
            self.check_order()
            snapshot=self.query('CpuHandoffSnapshot',{})
            from mesh.runtime.promotion_adoption import HEAD_RECORD
            H.require(HEAD_RECORD.decode(snapshot['head'])['fold_seq'] == 2 and self.owner.backend.steps == S.cpu_qualification_steps(self.run),D.REFUSED_STATE)
            target=next(s['participant_id'] for s in self.run['cpu_execution']['subjects'] if s['participant_id'] != pid)
            deadline=min(cbor.from_f64be(self.value['end']),time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)
            signed = prepare_donor(self.fleet, self.owner, target_pid=target, deadline=deadline)['point']
            _, budget = self._donor_point(signed, deadline=deadline, require_order=True)
            self._retain_preparation(budget, point=signed, phase='discover-peers')
        elif self.value['phase'] == 'discover-peers':
            # Discovery stopped after the original signature was durable. Recheck
            # that same donor and physical source without requesting a second point.
            H.require(self.value['order'] and self.value['point'] and not self.value['peers']
                and not self.value['index'] and not self.value['pending']
                and not self.value['deadline'] and not self.value['receipts'] and not self.value['reply'],
                D.UNKNOWN_COMMIT)
            _, budget = self._donor_point(self.value['point'], require_order=True)
            self.check_order(deadline=budget.deadline)
            self.prepared_pages(before_discovery=True)
        if self.value['phase'] == 'discover-peers':
            deadline = time.monotonic() + self.run['limits']['rpc_query_deadline_ms']/1000
            _, budget = self._donor_point(self.value['point'], deadline=deadline, require_order=True)
            try:
                peers = self._discover_replicas(budget)
            except DynError as exc:
                if exc.status != D.REFUSED_DEADLINE or time.monotonic() < budget.deadline:
                    raise
                # Distinguish a spent topology query from a terminal point,
                # order or workflow expiry. A retained mutation never enters here.
                self._donor_point(self.value['point'], require_order=True)
                raise _DonorDiscoveryExpired(exc.status) from exc
            self._retain_preparation(budget, peers=peers, phase='prepare')

    def _discover_replicas(self, budget):
        relays = self.query('OwnerRelays', {}, deadline=budget.deadline)['relays']
        budget.check()
        peers = [entry['peer_id'] for entry in relays['entries']]
        H.require(2 <= len(peers) <= 7 and len(set(peers)) == len(peers), D.REFUSED_RECEIPT)
        return peers

    def _retain_preparation(self, budget, **change):
        previous = self.value
        next_value = dict(previous, **change)
        before, after = cbor.encode(previous), cbor.encode(next_value)
        with budget.locked(self.journal.lock), _bounded_statements(
                self.journal.db, budget.deadline, budget.cancel) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                budget.check()
                updated = execute('UPDATE cpu_exact_handoff SET raw=? WHERE id=1 AND raw=?',
                    (after, before))
                H.require(updated.rowcount == 1, D.PAYLOAD_FORK)
                budget.check()
                execute('COMMIT')
            except BaseException:
                if self.journal.db.in_transaction:
                    self.journal.db.execute('ROLLBACK')
                raise
            self._saved_raw = after
            self.value = next_value
            budget.check()

    def _action_query(self,op,body,*,deadline):
        end=min(deadline,cbor.from_f64be(self.value['end']),
            time.monotonic()+self.run['limits']['rpc_query_deadline_ms']/1000)
        return self.retry(lambda:self.fleet.client.request(op,body,deadline=end),end)

    def check_order(self,*,deadline=None):
        from mesh.control.controls import ORDER
        raw=self.value['order']
        if not raw:return
        order=ORDER.decode(raw)
        H.require(time.time_ns()//1_000_000 < order['expiry_unix_ms'],D.REFUSED_DEADLINE)
        observed=(self.query('CpuDrainObserve',{}) if deadline is None else
            self._action_query('CpuDrainObserve',{},deadline=deadline))
        H.require(observed['order'] == raw,D.PAYLOAD_FORK,'retain the original current operator drain order')

    def action(self,kind,body,peer=None):
        """One durably retained original RPC; never rebudget an unknown send."""
        from mesh.wire.status import SUCCESS
        from mesh.runtime.fleet_provider import _AttemptCancel
        v=self.value
        donor=self.run['cpu_ownership']['initial_holder']
        point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point',v['point'],
            H.subject(self.run,donor)['node_pubkey']).body_bytes)
        H.require(S.binding_of(point)==S.binding_of(self.run)
            and (point['participant_id'],point['incarnation'])==(donor,1)
            and point['target_pid']!=donor and point['target_inc']==1
            and self.fleet.client.context['participant_id'] in (donor,point['target_pid']),D.REFUSED_BINDING)
        H.subject(self.run,point['target_pid'])
        now=time.time_ns()//1_000_000
        H.require(now<point['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
        end=min(cbor.from_f64be(v['end']),time.monotonic()+(point['original_deadline_unix_ms']-now)/1000)
        grouped = isinstance(peer, tuple)
        if grouped:
            H.require(kind in ('upload', 'prepare', 'ack') and 0 < len(peer) <= 3, D.REFUSED_BINDING)
            if kind == 'ack':
                H.require(len(peer) == 2 and peer == tuple(v['peers'][:2]) and v['index'] == 0
                    and not v['receipts'], D.REFUSED_RECEIPT)
            if kind == 'prepare':
                H.require(body == dict(v=2, kind='cpu-handoff', point=v['point']), D.PAYLOAD_FORK)
        if not v['deadline']:
            if grouped:
                # Neither read allocates a Put or Ack. Join the original
                # drain observation and every physical target before saving
                # a deadline or signing. Delivery checks the targets again.
                peers = list(peer)
                with ThreadPoolExecutor(1, thread_name_prefix='handoff-targets') as worker:
                    topology = worker.submit(self._action_query, 'OwnerRelays',
                        dict(peer_ids=peers, exact=True), deadline=end)
                    self.check_order(deadline=end)
                    proof = topology.result()
                H.require(ids.is_cid(proof['source_head_cid'])
                    and [entry['peer_id'] for entry in proof['relays']] == peers, D.NOT_IN_RELAY_SET)
            else:
                self.check_order(deadline=end)
                if peer is not None:
                    self._action_query('OwnerRelays',dict(peer_id=peer),deadline=end)
            ReadBudget(end, self.fleet.client.endpoint.cancel).check()
            v['deadline']=cbor.f64be(min(end,
                time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000))
            self.save()
        # New preparations inherit the authenticated point's original end.
        # Existing pending bytes/deadlines remain exact; narrow only this
        # physical attempt so an unresolved old operation cannot renew it.
        deadline=min(cbor.from_f64be(v['deadline']),end)
        if not v['pending']:
            if kind == 'upload':
                cids = [ids.cid(raw) for raw in body['pages']]
                _stage_local_pages(self.fleet, self.run, point['model'], dict(zip(cids, body['pages'])), deadline, owner='handoff')
                v['pending']=self.retry(lambda:self.fleet.prepare_upload_pages(cids,deadline=deadline),deadline)
            else:v['pending']=self.retry(lambda:self.fleet.prepare('DynPublication','Ack',body,deadline=deadline),deadline)
            self.save(deadline=deadline)
        if kind == 'ack':
            expected = v['ready'] if body['kind'] == 'ready' else point['manifest']
        if grouped:
            if kind == 'prepare':
                expected = cbor.encode(dict(point_cid=ids.cid(v['point'])))
            elif kind == 'upload':
                cids = [ids.cid(page) for page in body['pages']]
                expected = cbor.encode(dict(cid=cids[0]) if len(cids) == 1 else dict(cids=cids))
            self.send_replicas(peer, expected, deadline, receipt=kind == 'ack')
            return
        if not v['reply']:
            def send():
                result=self.fleet.send(v['pending'],peer_id=peer,
                    cancel=_AttemptCancel(deadline,self.fleet.client.endpoint.cancel))
                H.require(D(result['status']) in SUCCESS,D(result['status']))
                return result
            v['reply']=self.retry(send,deadline);self.save(deadline=deadline)
        if kind == 'ack':
            self._verify_replica_receipt(peer, v['reply']['body'], expected)
        self.fleet.retire(v['pending'], deadline=deadline)
        if kind == 'ack' and len(v['receipts']) == v['index']:
            v['receipts'].append(v['reply']['body'])
        v.update(index=v['index']+1,pending=b'',deadline=b'',reply=b'');self.save(deadline=deadline)

    @staticmethod
    def _verify_replica_receipt(peer, raw, expected):
        receipt = envelope.verify('durability-receipt', raw, ids.pubkey_from_peer_id(peer)).body
        H.require(receipt['replica'] == peer and receipt['fsync'] and receipt['bytes_cid'] == ids.cid(expected)
            and receipt['readback_digest'] == ids.sha256(expected), D.REFUSED_RECEIPT)

    def send_replicas(self, peers, expected, deadline, *, receipt=False):
        from mesh.runtime.fleet_provider import _AttemptCancel
        from mesh.wire.status import SUCCESS

        v = self.value
        confirmed = v['reply'] or [b''] * len(peers)
        H.require(type(confirmed) is list and len(confirmed) == len(peers), D.REFUSED_RECEIPT)
        def check(index, raw):
            if receipt:
                self._verify_replica_receipt(peers[index], raw, expected)
            else:
                H.require(raw == expected, D.REFUSED_DIGEST)
        for index, raw in enumerate(confirmed):
            if raw != b'':
                check(index, raw)

        def deliver():
            missing = [i for i, reply in enumerate(confirmed) if not reply]
            replies = self.fleet.send_many(v['pending'], peer_ids=[peers[i] for i in missing],
                cancel=_AttemptCancel(deadline, self.fleet.client.endpoint.cancel))
            H.require(type(replies) is list and len(replies) == len(missing), D.REFUSED_RECEIPT)
            errors = []
            for index, reply in zip(missing, replies):
                status = D(reply['status'])
                if status in SUCCESS:
                    check(index, reply['body'])
                    confirmed[index] = reply['body']
                else:
                    errors.append(status)
            v['reply'] = confirmed
            self.save(deadline=deadline)
            for status in errors:
                if status not in _HANDOFF_RETRY:
                    raise DynError(status)
            if errors:
                raise DynError(errors[0])

        if not all(confirmed):
            self.retry(deliver, deadline)
        ReadBudget(deadline, self.fleet.client.endpoint.cancel).check()
        self.fleet.retire(v['pending'], deadline=deadline)
        if receipt:
            v['receipts'] = confirmed
        v.update(index=v['index']+len(peers), pending=b'', deadline=b'', reply=b'')
        self.save(deadline=deadline)

    def effect(self,kind,raw,receipts,own_term):
        from mesh.control import txn as T
        attempt=ids.sha256(self.value['point'])[:16].hex()
        return dict(v=1,binding=S.binding_of(self.run),kind=kind,attempt_id=attempt,expected_own_term=own_term,
            q=T.q_key('handoff',0,attempt,kind),payload=dict(block=0,
                participant_id=self.fleet.client.context['participant_id'],incarnation=1,envelope=raw,receipt_set=receipts))

    def _donor_point(self, signed, *, deadline=None, require_order=False):
        from mesh.control.controls import ORDER
        from mesh.runtime.cpu_trained_source import _TargetBudget
        pid=self.fleet.client.context['participant_id']
        point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point',signed,
            H.subject(self.run,pid)['node_pubkey']).body_bytes)
        H.require(S.binding_of(point)==S.binding_of(self.run)
            and (point['participant_id'],point['incarnation'])==(pid,self.fleet.client.context['incarnation']),
            D.REFUSED_BINDING)
        # The actual retained point can end before its surrounding workflow.
        # Its authenticated expiry bounds capture, encoding and both source reads.
        expiry=point['original_deadline_unix_ms']
        if require_order:
            expiry = min(expiry, ORDER.decode(self.value['order'])['expiry_unix_ms'])
        now=time.time_ns()//1_000_000
        H.require(now<expiry,D.REFUSED_DEADLINE)
        end = min(cbor.from_f64be(self.value['end']), time.monotonic()+(expiry-now)/1000)
        budget = _TargetBudget(min(end, deadline) if deadline is not None else end,
            self.fleet.client.endpoint.cancel, expiry)
        budget.check()
        return point, budget

    def prepared_pages(self, *, before_discovery=False):
        """Reconstruct the retained donor point before preparing any upload."""
        from mesh.control.services.planner import OWN
        from mesh.runtime import fleet_state_pages as P
        from mesh.runtime.backbone.dyn_handlers import publication as E
        point, budget = self._donor_point(self.value['point'], require_order=before_discovery)
        def current_head():
            snapshot = self.query('CpuHandoffSnapshot', {}, deadline=budget.deadline)
            own = OWN.decode(snapshot['own'])
            H.verify_donor_ownership(point, own)
            if before_discovery:
                H.require(own['state'] == 'ACTIVE', D.REFUSED_TERM)
                H.require(E.HEAD.decode(snapshot['head'])['fold_seq'] == 2 and self.owner.backend.steps == S.cpu_qualification_steps(self.run),
                    D.REFUSED_STATE)
            return snapshot['head']

        with budget.locked(self.owner.backend._lock):
            state=self.owner.capture_block()
            head_raw = current_head()
            H.require(ids.sha256(head_raw) == point['head_digest'], D.REFUSED_PREDECESSOR)
            head = E.HEAD.decode(head_raw)
            model,pages=P.prepare(state.to_bytes(),run_object=self.run,block=0,
                term=head['term'],fold_seq=head['fold_seq'])
            H.require(model == point['model'] and state.state_digest == point['state_digest'],D.PAYLOAD_FORK)
            budget.check()
            H.require(current_head() == head_raw, D.REFUSED_PREDECESSOR)
            budget.check()
        return pages

    def _retain_observed_point(self, snapshot, budget):
        """Recover a concurrent receiver's progress on this exact transfer."""
        previous = self.value
        if 'source_expiry_unix_ms' in snapshot:
            from mesh.runtime.fleet_cpu_handoff_install import _InstallBudget
            budget = _InstallBudget.from_snapshot(snapshot, budget.deadline, budget.cancel)
        before = cbor.encode(previous)
        after = cbor.encode(dict(previous, point=snapshot['point']))
        lookup = 'SELECT raw FROM cpu_exact_handoff WHERE id=1'
        with budget.locked(self.journal.lock), _bounded_statements(
                self.journal.db, budget.deadline, budget.cancel) as execute:
            row = execute(lookup).fetchone()
            if row == (before,):
                budget.check()
                execute('UPDATE cpu_exact_handoff SET raw=? WHERE id=1 AND raw=?', (after, before))
                row = execute(lookup).fetchone()
            H.require(row is not None, D.UNKNOWN_COMMIT)
            retained = self._decode_journal(row[0])
            H.require(retained['point'] == snapshot['point'] and retained['end'] == previous['end']
                and retained['layout'] == previous['layout'], D.PAYLOAD_FORK)
            budget.check()
        self._saved_raw = row[0]
        self.value = retained
        return row[0] != after

    def _recipients(self, offset, *, point=False):
        v = self.value
        # A v2 journal may already hold a scalar safe-point RPC, including a
        # settled reply. Page Puts were grouped in v2; points first group in v3.
        if v['layout'] == 'cpu-exact-handoff-drain-v1' or (point and v['layout'] == 'cpu-exact-handoff-drain-v2'):
            return v['peers'][offset]
        H.require(offset % 3 == 0, D.PAYLOAD_FORK)
        return tuple(v['peers'][offset:offset+3])

    def _ack_recipients(self):
        v = self.value
        # A paused v1-v3 rank may have a scalar handle or one signed receipt.
        if v['layout'] == 'cpu-exact-handoff-drain-v4':
            return tuple(v['peers'][:2])
        return v['peers'][v['index']]

    def run_exact(self, *, before_transfer=None):
        from mesh.runtime import fleet_state_pages as P
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.fleet_cpu_handoff_install import install_target, _InstallBudget
        from mesh.control.services.planner import OWN
        while True:
            try:
                self.initialize()
                break
            except _DonorDiscoveryExpired:
                # Re-enter the existing recovery path with the original point.
                # It rechecks the live order, holder and resident E2 bytes.
                continue
        if before_transfer is not None:
            before_transfer(cbor.from_f64be(self.value['end']))
        v=self.value
        while True:
            H.require(time.monotonic() < cbor.from_f64be(v['end']),D.REFUSED_DEADLINE)
            if v['phase'] == 'prepare':
                H.require(2 <= len(v['peers']) <= 7, D.REFUSED_RECEIPT)
                pages = list(self.prepared_pages().values())
                pages_per_batch = 8*S.BULK_BYTES//(P.policy(self.run)['page_bytes']+4096)
                peer_count = len(v['peers'])
                batch_count = (len(pages)+pages_per_batch-1)//pages_per_batch
                upload_end = batch_count * peer_count
                # Recovery verified every original page above. Keep the
                # partially settled group until its last recipient replies.
                settled_batches = v['index']//peer_count
                del pages[:settled_batches*pages_per_batch]
                while v['index'] < upload_end:
                    offset = v['index'] % peer_count
                    self.action('upload', dict(pages=pages[:pages_per_batch]), self._recipients(offset))
                    if v['index'] % peer_count == 0:
                        del pages[:pages_per_batch]
                while v['index'] < upload_end+peer_count:
                    recipients = self._recipients(v['index']-upload_end, point=True)
                    self.action('prepare', dict(v=2, kind='cpu-handoff', point=v['point']), recipients)
                if v['index'] == upload_end+peer_count:self.action('reserve',dict(v=2,kind='cpu-handoff-reserve',point=v['point']))
                v.update(phase='waiting-handoff',index=0);self.save()
            observation_budget = None
            if v['phase'] == 'waiting-handoff' or (v['phase'] == 'waiting' and not v['point']):
                # A settled reservation cannot become HANDOFF on the same
                # accepted head. Both ranks await the planner's publication.
                snapshot, observation_budget = self._initial_observation('CpuHandoffSnapshot')
            else:
                snapshot=self.query('CpuHandoffSnapshot',{})
            own=OWN.decode(snapshot['own'])
            if snapshot['xfer']:
                x=S.ownership_schema('xfer',self.run).decode(snapshot['xfer'])
                H.require(x['kind'] == 'handoff' and x['from_pid'] == self.run['cpu_ownership']['initial_holder']
                    and x['attempt_id'] == ids.sha256(snapshot['point'])[:16].hex(),D.REFUSED_ATTEMPT)
                if not v['point']:
                    budget = observation_budget or ReadBudget(cbor.from_f64be(v['end']), self.fleet.client.endpoint.cancel)
                    resumed = self._retain_observed_point(snapshot, budget)
                    v = self.value
                    if resumed:
                        # Another opener already advanced. Re-read the live
                        # transfer before acting on the recovered phase.
                        continue
                H.require(v['point'] == snapshot['point'],D.PAYLOAD_FORK)
                if own['state'] == 'ACTIVE' and x['status'] == 'DONE' and not x['attempt_active']:
                    H.require((own['holder_pid'],own['holder_inc'],own['term']) == (x['to_pid'],1,x['expected_own_term']+1)
                        and own['retained_manifest_cid'] == x['manifest_cid'],D.REFUSED_TERM)
                    completed_budget=ReadBudget(cbor.from_f64be(v['end']),self.fleet.client.endpoint.cancel)
                    if self.fleet.client.context['participant_id'] == x['to_pid']:
                        # The actual physical comparison still spends this
                        # original workflow's deadline and rank cancellation.
                        with completed_budget.locked(self.owner.backend._lock):
                            H.require(self.owner.capture_block().state_digest == x['state_digest'],D.REFUSED_DIGEST)
                    completed_budget.check()
                    self._retain_completion(completed_budget)
                    completed_budget.check()
                    return dict(state_digest=x['state_digest'],manifest_cid=x['manifest_cid'],
                        own_digest=ids.sha256(snapshot['own']),source_head_cid=snapshot['source_head_cid'])
                donor=self.fleet.client.context['participant_id'] == x['from_pid']
                if not donor and own['state'] == 'HANDOFF' and v['phase'] == 'waiting':
                    # The verified transfer is already journaled. Only a
                    # successor can carry the donor's Seal and authorize install.
                    from mesh.runtime.fleet_cpu_window import await_source_successor
                    budget = observation_budget or self._observation_budget()
                    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point',
                        v['point'], H.subject(self.run, x['from_pid'])['node_pubkey']).body_bytes)
                    expiry = min(budget.expiry_unix_ms, point['original_deadline_unix_ms'], x['deadline_unix_ms'])
                    await_source_successor(self.fleet, self.run, dict(source_head_cid=snapshot['source_head_cid'],
                        source_expiry_unix_ms=expiry), end=budget.deadline)
                    continue
                if not donor and own['state'] == 'SEALED' and v['ready'] and v['index'] <= 2:
                    # A reopened rank journal proves what the previous resident
                    # signed. Confirm the current backend before resuming its
                    # READY receipts or activation, including a retained frame.
                    from mesh.runtime.fleet_cpu_handoff_install import check_resident_target
                    end = cbor.from_f64be(v['end'])
                    if v['deadline']:
                        end = min(end, cbor.from_f64be(v['deadline']))
                    check_resident_target(self.owner, snapshot, x['state_digest'],
                        deadline=end, cancel=self.fleet.client.endpoint.cancel)
                if donor and own['state'] == 'HANDOFF':
                    stop_donor(self.fleet,self.owner,snapshot['own'],deadline=cbor.from_f64be(v['end']))
                    # Seal can commit before its T43 successor is delivered.
                    # Keep the donor stopped on this cut, including on restart.
                    # Only an unfinished Seal may send or resume its original ACKs.
                    if v['phase'] == 'waiting-handoff':
                        v.update(phase='sealing', index=0, receipts=[])
                        self.save()
                    if v['phase'] == 'sealing':
                        point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(v['point'])['body'])
                        while v['index'] < 2:
                            self.action('ack',dict(kind='manifest',attempt_id=x['attempt_id'],manifest=point['manifest']),self._ack_recipients())
                        if v['index'] == 2:
                            receipts=E.RECEIPT_SET.encode(E.manifest_receipt_set(self.run,x['attempt_id'],v['receipts']))
                            self.action('seal',self.effect('seal',point['manifest'],receipts,own['term']))
                        v['phase']='waiting-active';self.save()
                if donor and v['phase'] == 'waiting-active' and own['state'] in ('HANDOFF', 'SEALED'):
                    # Seal is durable and HANDOFF has latched the numerical
                    # fence. Only another accepted head can show a new state.
                    from mesh.runtime.fleet_cpu_window import await_accepted_successor
                    H.require(not v['pending'] and not v['deadline'], D.UNKNOWN_COMMIT)
                    budget = ReadBudget(cbor.from_f64be(v['end']), self.fleet.client.endpoint.cancel)
                    await_accepted_successor(self.fleet, self.run, snapshot['source_head_cid'], budget)
                    continue
                if not donor and own['state'] == 'SEALED':
                    if not v['ready']:
                        # Discover before swapping the physical model and signing READY.
                        # Only this pure read can be reacquired on a fresh SEALED cut.
                        expiry = snapshot['source_expiry_unix_ms']
                        end = min(cbor.from_f64be(v['end']), time.monotonic() + (expiry-time.time_ns()//1_000_000)/1000)
                        cancel = self.fleet.client.endpoint.cancel
                        source_budget = _InstallBudget(end, cancel, expiry)
                        source_budget.check()
                        query_end = min(end, time.monotonic()+self.run['limits']['rpc_query_deadline_ms']/1000)
                        try:
                            peers = self._discover_replicas(_InstallBudget(query_end, cancel, expiry))
                        except DynError as exc:
                            if exc.status != D.REFUSED_DEADLINE or time.monotonic() < query_end:
                                raise
                            source_budget.check()
                            continue
                        deadline = min(end, time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)
                        installed = install_target(self.fleet, self.owner, snapshot, deadline=deadline)
                        self._retain_preparation(_InstallBudget(deadline, cancel, expiry),
                            ready=installed['ready'], phase='activating', index=0, receipts=[], peers=peers)
                        v = self.value
                    while v['index'] < 2:
                        self.action('ack',dict(v=1,kind='ready',attempt_id=x['attempt_id'],ready=v['ready']),self._ack_recipients())
                    if v['index'] == 2:
                        receipts=E.RECEIPT_SET.encode(E.ready_receipt_set(self.run,x['attempt_id'],v['receipts']))
                        self.action('activate',self.effect('activate',v['ready'],receipts,own['term']))
                    if v['phase'] != 'waiting-active':
                        # A reopened target already persisted its activation.
                        # Another opener may finish on ACTIVE while this
                        # SEALED snapshot is returning.
                        v['phase']='waiting-active';self.save()
                    # Activate has settled. This SEALED cut cannot contain the
                    # result, and its 25 MB physical snapshot is already installed.
                    from mesh.runtime.fleet_cpu_window import await_source_successor
                    try:
                        await_source_successor(self.fleet, self.run, snapshot, end=cbor.from_f64be(v['end']))
                    except DynError as exc:
                        if exc.status != D.REFUSED_DEADLINE or time.time_ns()//1_000_000 < snapshot['source_expiry_unix_ms']:
                            raise
                        # A settled activation can already be visible as DONE
                        # when its old SEALED authority expires. Read the actual
                        # current snapshot; a still-SEALED expired point refuses.
                    continue
            time.sleep(.05)


def complete_handoff(fleet, owner, *, state_dir, record_e2=None):
    from pathlib import Path
    from threading import Event
    from mesh.runtime.fleet_cpu_faa_packet import training_abort_scope

    workflow = CpuExactHandoff(fleet, owner, Path(state_dir)/'cpu-exact-handoff.sqlite')
    try:
        if record_e2 is None:
            return workflow.run_exact()
        if (workflow.value is not None or S.cpu_qualification_steps(workflow.run) != 4 or
                fleet.client.context['participant_id'] != workflow.run['cpu_ownership']['initial_holder']):
            record_e2()
            return workflow.run_exact()

        # The first donor can capture its physical E2 state, sign the original
        # point and discover its replicas while the independent export reads
        # E2. No handoff upload or reservation may precede a successful export.
        stopped = Event()
        def record():
            with training_abort_scope(lambda: H.require(not stopped.is_set(), D.RETRY_UNAVAILABLE)):
                record_e2()

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='e2-checkpoint') as worker:
            evidence = worker.submit(record)

            def join_export(deadline):
                try:
                    evidence.result(timeout=max(0, deadline - time.monotonic()))
                except TimeoutError:
                    if evidence.done():
                        evidence.result()
                    raise DynError(D.REFUSED_DEADLINE, 'E2 checkpoint exceeded the handoff lifetime')

            try:
                return workflow.run_exact(before_transfer=join_export)
            finally:
                stopped.set()
    finally:
        workflow.journal.close()
