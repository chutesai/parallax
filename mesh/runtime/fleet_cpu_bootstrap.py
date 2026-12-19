"""Real CPU step-zero publication and exact received-state installation.

This is setup under the separately signed CPU ownership opt-in. It grants no
training, READY, FAA, handoff or departure permission. Those mandatory mounts
and the original opening barrier remain independently required.
"""
import time
import logging
from pathlib import Path

from mesh.control import schema as S, txn as T
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D, SUCCESS
from mesh.participant.session import RETRYABLE


def supervisor_initial(fleet, op, body, *, deadline, cancel):
    from mesh.control.services.genesis_producers import GenesisProducers
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    from mesh.runtime.fleet_formats.adapters import load_block
    from mesh.runtime.promotion_adoption import BlockInstallState
    run = fleet.learner.run_object
    require('cpu_ownership' in run, D.REFUSED_POLICY)
    C.seal(run)
    if op == 'CpuInitialObserve':
        require(set(body) in (set(),{'opening'}),D.REFUSED_BINDING)
        if 'opening' in body:
            require(body['opening'] is True and 'cpu_lifecycle' in run,D.REFUSED_BINDING)
    else:
        require(set(body) == ({'model'} if op == 'CpuInitialInstalled' else set()), D.REFUSED_BINDING)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.WRONG_RUN)
    own = cut.ownership_optional(0)
    if own is not None:
        source = cut.record('ownership', 'cpu-owner-bootstrap', S.CPU_OWNER_BOOTSTRAP).value
        require(S.binding_of(source) == cut.binding
            and source['run_object_cid'] == cut._head['run_object_cid']
            and (source['block'], source['holder_pid'], source['holder_inc'], source['own_term']) ==
                (0, run['cpu_ownership']['initial_holder'], 1, 1)
            and source['q'] == T.q_key('cpu-owner-bootstrap', ids.cid(S.RUN_OBJECTS.encode(run)).hex())
            and (own.value['holder_pid'], own.value['holder_inc'], own.value['term'], own.value['state']) ==
                (source['holder_pid'], 1, 1, 'ACTIVE'), D.REFUSED_TERM)
        GenesisProducers(fleet.reads)._receipt(cut, 'ownership', 'cpu-owner-bootstrap', source,
            affected=('own/0',))
    head = cut.head_optional(0)
    if op == 'CpuInitialObserve':
        # Physical destination eligibility is needed by a new publisher.
        # An installer consumes the independently committed E source instead.
        relays = (cut.relay_set() if own is not None and head is None
            and own.value['holder_pid'] == fleet.learner.pid else {})
        result = dict(own=b'' if own is None else own.raw,head=b'' if head is None else head.raw,
            relays=relays,source_head_cid=cut.head_cid)
        if body.get('opening'):
            # A waiting receiver also performs genuine closed-phase work.
            # Return the complete original opening proof from THIS cut, so
            # its successful MAC observation reaches the existing watchdog.
            result['opening'] = fleet.opening.snapshot(deadline=cut.budget.deadline,cut=cut)
        cut._check_current()
        observed = (own is not None,head is not None,cut._head['seq'])
        if getattr(fleet,'_cpu_initial_observed',None) != observed:
            logging.getLogger(__name__).warning('CPU initial source own=%s head=%s accepted_seq=%s',*observed)
            fleet._cpu_initial_observed = observed
        return result
    require(own is not None and head is not None and
        (head.value['term'], head.value['fold_seq']) == (1,1), D.REFUSED_PREDECESSOR)
    budget = cut.budget
    if op == 'CpuInitialSnapshot':
        state, head_bytes = CpuOwnerState.committed_source(cut, run)
        values, _ = C.validate(state, run)
        require(all(row['optimizer_steps']['steps'] == 0 for row in values.values()), D.REFUSED_STATE)
        model, pages = P.prepare(state.to_bytes(), run_object=run, block=0, term=1, fold_seq=1)
        custody = dict(owner='initial', model=model) if P.policy(run)['v'] >= 2 else {}
        store = fleet.state_pages_for(deadline=budget.deadline, cancel=budget.cancel)
        store.stage_pages(pages, deadline=budget.deadline, cancel=budget.cancel,
                          write_scope=fleet.live_journal(budget), **custody)
        with fleet.live_journal(budget):
            cut._check_current()
            return dict(model=model, head=head_bytes, source_head_cid=cut.head_cid)
    pages = fleet.state_pages_for(deadline=budget.deadline, cancel=budget.cancel)
    raw = pages.assemble(body['model'], block=0, deadline=budget.deadline, cancel=budget.cancel,
                         snapshot_scope=fleet.live_journal(budget))
    state = load_block(raw, geometry=C.geometry(run), block=0,
        expected_digest=ids.sha256(raw), state_type=BlockInstallState)
    values, _ = C.validate(state, run)
    require(all(row['optimizer_steps']['steps'] == 0 for row in values.values()), D.REFUSED_STATE)
    published = GenesisProducers(fleet.reads).validated_install_page_source(cut, state)
    report = dict(head_digest=ids.sha256(head.raw), state_digest=state.state_digest,
                  source_head_cid=cut.head_cid)
    cut._participant_fences()
    cut._check_current()
    from mesh.runtime.fleet_state_transfer import _bounded_statements
    db = fleet.journal.db
    with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
            db, budget.deadline, budget.cancel) as execute:
        execute('BEGIN IMMEDIATE')
        try:
            execute('CREATE TABLE IF NOT EXISTS trainer_cpu_initial_install '
                    '(head_digest BLOB PRIMARY KEY, state_digest BLOB NOT NULL, report BLOB NOT NULL)')
            old = execute('SELECT state_digest FROM trainer_cpu_initial_install WHERE head_digest=?',
                          (report['head_digest'],)).fetchone()
            require(old is None or old[0] == report['state_digest'], D.PAYLOAD_FORK)
            if old is None:
                execute('INSERT INTO trainer_cpu_initial_install VALUES (?,?,?)',
                        (report['head_digest'], report['state_digest'], cbor.encode(report)))
            pages.release_in_transaction(execute, body['model'], 'initial')
            # Installing pins the committed head into the lineage component.
            # The donor uploaded the descriptor from the verified frame before that pin.
            if (pages.policy['v'] >= 2 and fleet.learner.pid == run['cpu_ownership']['initial_holder']
                    and published is not None and published != body['model']):
                pages.release_in_transaction(execute, published, 'initial')
            cut._participant_fences()
            cut._check_current()
            execute('COMMIT')
        finally:
            if db.in_transaction:
                db.execute('ROLLBACK')
    cut._check_current()
    return report


class InitialPublication:
    """Durable rank workflow; every network mutation has its original journal.

    Persist the action deadline before preparation, and successful result before
    retirement. A restart resumes the exact same handle/body/deadline, including
    an ambiguous Put/import/PublishState. No numerical boundary is retried here.
    """
    layout = 'streamed-pages-v1'
    def __init__(self, fleet, owner, path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.fleet, self.owner, self.run = fleet, owner, owner.backend.run
        self.journal = OwnerRpcJournal(path)
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT, 'retain original bootstrap budget after reboot')
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_initial (id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
            saved = self.journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
            self.value = None if saved is None else cbor.decode(saved[0])
            self.model, self.pages = P.prepare(owner.capture_block().to_bytes(),
                run_object=self.run, block=0, term=1, fold_seq=1)
            if self.value is not None:
                require(self.value.get('layout') == self.layout and
                    self.value['run'] == S.RUN_OBJECTS.encode(self.run) and self.value['model'] == self.model,
                    D.PAYLOAD_FORK, 'original CPU bootstrap capture changed')
        except BaseException:
            self.journal.close()
            raise

    def close(self):
        self.journal.close()

    def save(self):
        self.journal.db.execute('INSERT OR REPLACE INTO cpu_initial VALUES (1,?)', (cbor.encode(self.value),))

    def initialize(self, observation):
        if self.value is not None:
            return
        own = cbor.decode(observation['own'])
        require((own['holder_pid'],own['holder_inc'],own['term'],own['state']) ==
            (self.fleet.client.context['participant_id'],self.fleet.client.context['incarnation'],1,'ACTIVE')
            and not observation['head'], D.REFUSED_TERM)
        relays = observation['relays']
        peers = [r['peer_id'] for r in relays['entries']]
        require(2 <= len(peers) <= 7 and len(set(peers)) == len(peers), D.REFUSED_RECEIPT)
        deadline = time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000
        body = dict(block=0,model=self.model,contribution_ids=[],consumed_vector=[],boundary=0,chunk=0)
        if 'cpu_ownership' in self.run:
            from mesh.runtime.fleet_cpu_frame import frame_for_rank
            frame = frame_for_rank(self.fleet,body,deadline=deadline)
        else:
            frame = self.fleet.client.request('OwnerFrame',body,deadline=deadline)
        self.value = dict(layout=self.layout,run=S.RUN_OBJECTS.encode(self.run),model=self.model, relays=relays,
            peers=peers, q=frame['q'],head=frame['head'],frame=frame['frame'], index=0,
            receipts=[], pending=b'', deadline=b'', reply=b'')
        self.save()

    def _action(self):
        v = self.value
        # Stage each page and frame on every potential publication leader's
        # independent disk. Exactly two original physical ACKs form the set.
        cache_key = (id(self.pages), len(self.pages), v['frame'])
        cached = getattr(self, '_cached_uploads', None)
        if cached is not None and cached[0] == cache_key:
            uploads = cached[1]
        else:
            pages = list(self.pages.values())
            page_count = 8*S.BULK_BYTES//(P.policy(self.run)['page_bytes']+4096)
            require(page_count > 0,D.REFUSED_LIMIT)
            uploads = [dict(kind='block-state-pages',pages=pages[start:start+page_count])
                for start in range(0,len(pages),page_count)]
            require(all(len(cbor.encode(body)) <= 8*S.BULK_BYTES for body in uploads),D.REFUSED_LIMIT)
            uploads.append(dict(kind='evl-frame',frame=v['frame']))
            self._cached_uploads = (cache_key, uploads)
        n = len(uploads)*len(v['peers'])
        i = v['index']
        if i < n:
            return 'upload', uploads[i//len(v['peers'])], v['peers'][i%len(v['peers'])]
        if i < n+2:
            return 'ack', dict(kind='fold',q=v['q'],heads=[v['head']]), v['peers'][i-n]
        if i == n+2:
            return 'import', dict(kind='fold-import',q=v['q'],heads=[self._head()],receipts=v['receipts']), None
        if i == n+3:
            return 'publish', dict(q=v['q'],heads=[self._head()],boundary=0,chunk=0), None
        return None

    def _head(self):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        v = self.value
        rs = E.receipt_set(self.run,v['q'],v['receipts'])
        require(len(set(rs['replica_ids'])) == len(set(rs['failure_domains'])) == 2, D.REFUSED_RECEIPT)
        return dict(v['head'],durability_receipts=ids.cid(E.RECEIPT_SET.encode(rs)))

    def preparation_target(self,peer):
        from mesh.runtime.fleet_cpu_window import await_preparation_target
        return await_preparation_target(self.fleet,self.run,peer)

    def prepare_action(self):
        if 'cpu_lifecycle' in self.run:
            from mesh.runtime.fleet_cpu_window import await_preparation_head,validate_preparation
            if self.value['index'] == 0:
                await_preparation_head(self.fleet,self.run)
            else:
                validate_preparation(self.fleet,self.run)

    def mutation_route(self,kind):
        return ('DynPublication','PublishState' if kind == 'publish' else 'Ack')

    def publish(self, observation):
        self.initialize(observation)
        while (action := self._action()) is not None:
            self._publish_action(action)

    def prepare_action_inputs(self, kind, body, peer):
        self.prepare_action()
        prepare_input=getattr(self,'preparation_input',None)
        if callable(prepare_input):prepare_input(kind,body,peer)
        if 'cpu_lifecycle' in self.run and peer is not None:
            # Target input belongs to preparation, before the new
            # mutation's original signature and deadline exist. It
            # must follow ALL other source IO: those queries can
            # advance adoption and obsolete an earlier paired proof.
            self.preparation_target(peer)

    def _prepare_page_upload(self, pages, deadline):
        cids = []
        scope = dict(owner='initial', model=self.model) if P.policy(self.run)['v'] >= 2 else {}
        for raw in pages:
            cid = self.fleet.client.request('StatePageStage',dict(raw=raw, **scope),deadline=deadline)['cid']
            require(cid == ids.cid(raw),D.REFUSED_DIGEST)
            cids.append(cid)
        return self.fleet.prepare_upload_pages(cids,deadline=deadline)

    def _prepare_pending(self, action, *, deadline_limit=float('inf')):
        kind, body, peer = action
        v = self.value
        if not v['deadline']:
            self.prepare_action_inputs(kind, body, peer)
            v['deadline'] = cbor.f64be(min(deadline_limit,
                time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000))
            self.save()
        deadline = cbor.from_f64be(v['deadline'])
        require(deadline <= deadline_limit, D.PAYLOAD_FORK)
        if not v['pending']:
            logging.getLogger(__name__).warning('%s original action=%s kind=%s',
                type(self).__name__,v['index'],kind)
            # Preparing auth reads the same live native floor as sending.
            # An adoption race before the handle exists is retryable too;
            # the durable action bytes and ORIGINAL budget already exist.
            while True:
                require(time.monotonic() < deadline,D.UNKNOWN_COMMIT)
                try:
                    if kind == 'upload' and body['kind'] == 'block-state-pages':
                        v['pending'] = self._prepare_page_upload(
                            body['cids'] if 'cids' in body else body['pages'], deadline,
                        )
                    else:
                        v['pending'] = (self.fleet.prepare_upload(body,deadline=deadline) if kind == 'upload' else
                            self.fleet.prepare(*self.mutation_route(kind),body,deadline=deadline))
                    break
                except DynError as exc:
                    if exc.status not in (D.RETRY_UNAVAILABLE,D.HEAD_BELOW_FLOOR,D.HEAD_STALE) or time.monotonic() >= deadline:
                        raise
                    time.sleep(min(.02,max(0,deadline-time.monotonic())))
            self.save()
            logging.getLogger(__name__).warning('%s prepared original action=%s remaining_s=%.3f',
                type(self).__name__,v['index'],deadline-time.monotonic())
        return deadline

    def _publish_action(self, action):
        kind, body, peer = action
        v = self.value
        deadline = self._prepare_pending(action)
        # Spending this invocation's send window ends at retirement. On
        # restart a fully retained reply needs only the local idempotent ACK.
        retire_deadline = None if v['reply'] else deadline
        if not v['reply']:
            while True:
                try:
                    reply = self.send_pending(v['pending'], peer)
                    require(D(reply['status']) in SUCCESS, D(reply['status']))
                    break
                except DynError as exc:
                    if exc.status not in (*RETRYABLE,D.UNKNOWN_COMMIT,D.HEAD_BELOW_FLOOR,D.HEAD_STALE) or time.monotonic() >= deadline:
                        raise
                    time.sleep(min(.02,max(0,deadline-time.monotonic())))
            if kind == 'ack':
                receipt = envelope.verify('durability-receipt',reply['body'],ids.pubkey_from_peer_id(peer)).body
                require(receipt['replica'] == peer, D.REFUSED_RECEIPT)
            v['reply'] = reply
            self.save()
        consume = getattr(self,'consume_reply',None)
        if callable(consume):consume(kind,body,v['reply'])
        self.fleet.retire(v['pending'], deadline=retire_deadline)
        if kind == 'ack':
            v['receipts'].append(v['reply']['body'])
        v.update(index=v['index']+1,pending=b'',deadline=b'',reply=b'')
        self.save()

    def send_pending(self, pending, peer):
        return self.fleet.send(pending, peer_id=peer)


def bootstrap_initial(backend, fleet, *, state_dir, deadline=None):
    """Called by the real rank at step zero, before training mount admission."""
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.fleet_formats.adapters import load_block
    from mesh.runtime.promotion_adoption import BlockInstallState
    require('cpu_ownership' in backend.run and backend.steps == 0, D.REFUSED_POLICY)
    owner = CpuOwnerState(backend)
    end = time.monotonic()+backend.run['timing']['T_ready']/1000
    if deadline is not None:
        require(type(deadline) in (int,float) and time.monotonic() < deadline < float('inf'), D.REFUSED_DEADLINE)
        end = min(end,deadline)
    holder = backend.run['cpu_ownership']['initial_holder'] == fleet.client.context['participant_id']
    workflow = InitialPublication(fleet,owner,Path(state_dir)/'cpu-initial.sqlite') if holder else None
    phase_due = 0
    def query(op,body):
        return fleet.client.request(op,body,deadline=min(end,
            time.monotonic()+backend.run['limits']['rpc_query_deadline_ms']/1000))
    def retry(read,*,read_only=False):
        prior = None
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try:
                return read()
            except DynError as exc:
                if fleet.client.endpoint.cancel.is_set():
                    raise
                retryable = (D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.RETRY_UNAVAILABLE)
                if read_only:
                    # The refused query remains refused. A NEW observation
                    # may obtain fresh original input inside this unchanged
                    # overall install window. Never reprice a mutation here.
                    retryable += (D.REFUSED_DEADLINE,)
                if exc.status not in retryable:
                    raise
                if prior != exc.status:
                    logging.getLogger(__name__).warning('CPU initial source read refused: %s',exc.status.name)
                    prior = exc.status
                if time.monotonic()+.05 >= end:
                    raise
                time.sleep(.05)
    try:
        while True:
            if 'cpu_lifecycle' in backend.run and time.monotonic() >= phase_due:
                from mesh.runtime.fleet_cpu_window import opening_phase
                # A waiting installer is doing opening protocol work, before
                # any optimizer step is authorized. Supply the ORIGINAL full
                # authenticated policy observation to the watchdog; a stopped
                # rank cannot complete another observation. This also refuses
                # initial installation after the closed opening barrier ends.
                retry(lambda:opening_phase(fleet,backend.run))
                phase_due = time.monotonic()+backend.run['timing']['T_hb']/1000
            observation = retry(lambda:query('CpuInitialObserve',
                dict(opening=True) if 'cpu_lifecycle' in backend.run else {}),read_only=True)
            if workflow is not None and observation['own'] and (workflow.value is not None or not observation['head']):
                workflow.publish(observation)
            if observation['head']:
                break
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            time.sleep(.05)
        snapshot = retry(lambda:query('CpuInitialSnapshot',{}),read_only=True)
        raw, _ = P.read(P.descriptor_schema(backend.run).decode(snapshot['model']),
            lambda cid:retry(lambda:query('StatePageRead',dict(cid=cid))['raw'],read_only=True),
            run_object=backend.run,deadline=end,collect=True)
        state = load_block(raw,geometry=owner.geometry,block=0,expected_digest=ids.sha256(raw),state_type=BlockInstallState)
        install_budget = ReadBudget(end, fleet.client.endpoint.cancel)
        with install_budget.locked(backend._lock):
            if holder:
                require(owner._pin(owner.capture_block(),backend.run,snapshot['head']).to_bytes() == state.to_bytes(),
                    D.REFUSED_DIGEST, 'original owner differs from its committed initial state')
            owner.install_block(state,expected_digest=state.state_digest,head_bytes=snapshot['head'],
                                before_commit=install_budget.check)
            first, second = owner.capture_block().to_bytes(), owner.capture_block().to_bytes()
            require(first == second == raw, D.REFUSED_DIGEST)
            model, pages = P.prepare(first,run_object=backend.run,block=0,term=1,fold_seq=1)
            custody = dict(owner='initial', model=model) if P.policy(backend.run)['v'] >= 2 else {}
            for page in pages.values():
                fleet.client.request('StatePageStage',dict(raw=page, **custody),deadline=end)
            def installed():
                try:
                    return fleet.client.request('CpuInitialInstalled', dict(model=model), deadline=end)
                except DynError as exc:
                    if (not fleet.client.endpoint.cancel.is_set()
                            and exc.status in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE)):
                        from mesh.runtime.fleet_state_transfer import stage_local_pages
                        # The first report can commit its page release before
                        # a successor invalidates the closing read.
                        stage_local_pages(fleet, backend.run, model, pages, end, owner='initial',
                                          inventory_exclusive=True)
                    raise
            report = retry(installed)
            require(report['state_digest'] == state.state_digest and report['head_digest'] == ids.sha256(snapshot['head']),
                D.REFUSED_DIGEST)
            install_budget.check()
        return owner, report
    finally:
        if workflow is not None:
            workflow.close()
