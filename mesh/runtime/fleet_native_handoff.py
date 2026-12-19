"""Native target installation over the original sealed I manifest and rank MAC.

The target never reconstructs a CPU qualification policy.  The original
HandoffAttempt, donor signature, full manifest closure and READY grammar are
shared with the CPU host.  A physical readback cannot create or activate an
attempt, and an ACK cannot stand in for the committed T-16 decision.
"""
import time

from mesh.control import schema as S
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.dyn_ownership.exact import HandoffAttempt, validate_exact_state
from mesh.runtime.fleet_geometry import validate_geometry
from mesh.runtime.fleet_native_pages import block_geometry, state as native_state
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import HEAD_RECORD, verify_block_manifest
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATIONS = frozenset(('NativeHandoffSnapshot', 'NativeHandoffInstalled',
                        'NativeHandoffObserve', 'NativeHandoffDonor', 'NativeHandoffWork'))


def geometry(run):
    P.policy(run)
    require(run['state_paging']['v'] == 4, D.REFUSED_POLICY)
    value = block_geometry(run)
    validate_geometry(value, run)
    return value


class NativeHandoffPipeline:
    """Supervisor and installed rank halves of the original native I path.

    Construction binds the signed native geometry and the actual accepted
    reader. It does not authorize an attempt or waive any opening, owner,
    FAA, departure, or numerical-work prerequisite.
    """
    operations = OPERATIONS

    def __init__(self, fleet):
        from mesh.runtime.fleet_native_transfer import NativeHandoffService
        require(callable(getattr(fleet.reads, 'cut', None)), D.RETRY_UNAVAILABLE)
        self.source = SupervisorNativeHandoff(fleet)
        self.driver_type = NativeHandoffService

    def request(self, op, body, *, deadline, cancel):
        return self.source.request(op, body, deadline=deadline, cancel=cancel)


class SupervisorNativeHandoff:
    """Full target preflight and retained READY; no donor or planner authority."""
    def __init__(self, fleet):
        self.fleet, self.run = fleet, S.RUN_OBJECTS.validate(fleet.learner.run_object)
        self.geometry = geometry(self.run)

    def request(self, op, body, *, deadline, cancel):
        if op == 'NativeHandoffWork':
            return self.work(body, deadline=deadline, cancel=cancel)
        require(op in OPERATIONS and type(body) is dict and set(body) ==
            ({'block'} if op in ('NativeHandoffSnapshot', 'NativeHandoffObserve')
             else {'block', 'model'}), D.REFUSED_BINDING)
        require(type(body['block']) is int and body['block'] in self.geometry.blocks, D.REFUSED_BINDING)
        f, run, block = self.fleet, self.run, body['block']
        budget = ReadBudget(deadline, cancel)
        budget.check()
        require(f.journal.same_boot, D.UNKNOWN_COMMIT,
                'native physical install cannot inherit an old-boot report')
        f.learner._check()
        cut = f.reads.cut(deadline=deadline, cancel=cancel)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.WRONG_RUN)
        own, head = cut.ownership(block), cut.head(block)
        if op in ('NativeHandoffObserve', 'NativeHandoffDonor'):
            return self._donor(cut, own, head, op, body, budget)
        xfer = cut.record('ownership', f'xfer/{block}', S.ownership_schema('xfer', run),
                          partition=cut._home(block))
        attempt = HandoffAttempt(S.LINEAGE_BINDING.encode(dict(v=1, **cut.binding)),
            own.raw, xfer.raw, head.raw, own.proof.revision, S.RUN_OBJECTS.encode(run))
        head_value = HEAD_RECORD.decode(head.raw)
        x = attempt.xfer
        require((x['to_pid'], x['to_inc']) == (f.learner.pid, f.learner.inc), D.REFUSED_AUTH)
        require(x['from_pid'] != x['to_pid'], D.REFUSED_BINDING)
        from mesh.discovery.records import PTERM
        target_term = cut.record('members', 'pterm/' + x['to_pid'], PTERM).value
        require((target_term['incarnation'], target_term['participant_term'], target_term['status']) ==
                (x['to_inc'], x['destination_term'], 'live'), D.REFUSED_TERM)
        require(time.time_ns() // 1_000_000 < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
        donor = cut.current_participant(x['from_pid']).value
        target = cut.current_participant(x['to_pid']).value
        require((donor['incarnation'], donor['status']) == (x['from_inc'], 'live') and
            (target['incarnation'], target['status']) == (x['to_inc'], 'live') and
            ids.participant_id(donor['node_pubkey']) == x['from_pid'] and
            ids.participant_id(target['node_pubkey']) == x['to_pid'], D.REFUSED_AUTH)
        raw = cut.blob(x['manifest_cid'])
        require(ids.cid(raw) == x['manifest_cid'], D.REFUSED_DIGEST)
        manifest = verify_block_manifest(raw, donor['node_pubkey'], binding=cut.binding,
            geometry=self.geometry, block=block, term=head_value['term'],
            cut_fold_seq=x['cut_fold_seq'], consumed_vector_cid=head_value['consumed_vector_cid'], run_object=run)
        state = manifest.load(cut.blob)
        validate_exact_state(state, head_bytes=head.raw, binding=cut.binding, run_object=run)
        require(state.state_digest == x['state_digest'] and
            ids.sha256(cbor.encode(list(state.rank_digests()))) == x['ready_digest'], D.REFUSED_DIGEST)
        model, pages = P.prepare(state.to_bytes(), run_object=run, block=block,
            term=head_value['term'], fold_seq=x['cut_fold_seq'])
        if op == 'NativeHandoffSnapshot':
            for page in pages.values():
                f.state_pages.stage(page, deadline=deadline, cancel=cancel)
            result = dict(own=own.raw, xfer=xfer.raw, head=head.raw, model=model,
                          state_digest=state.state_digest, source_head_cid=cut.head_cid)
        else:
            installed_raw = f.state_pages.assemble(body['model'], block=block, deadline=deadline, cancel=cancel)
            installed = native_state(installed_raw, run, block)
            require(installed.to_bytes() == state.to_bytes(), D.REFUSED_DIGEST,
                    'native physical readback differs from the complete current SEALED state')
            ready_body = attempt.ready_body(installed.rank_digests(), installed.state_digest)
            require(ready_body['participant_id'] == f.learner.pid, D.REFUSED_AUTH)
            identity = cbor.encode(dict(own=own.raw, xfer=xfer.raw, head=head.raw, model=body['model']))
            with budget.locked(f._lock), budget.locked(f.journal.lock):
                f.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_native_handoff_install '
                    '(attempt TEXT PRIMARY KEY, identity BLOB NOT NULL, ready BLOB NOT NULL)')
                old = f.journal.db.execute('SELECT identity,ready FROM trainer_native_handoff_install '
                    'WHERE attempt=?', (x['attempt_id'],)).fetchone()
                if old is not None:
                    require(bytes(old[0]) == identity, D.PAYLOAD_FORK)
                    ready = bytes(old[1])
                    require(envelope.verify('ready', ready, f.learner.identity.node_pubkey).body_bytes ==
                        S.ownership_schema('ready', run).encode(ready_body), D.REFUSED_DIGEST)
                else:
                    cut._participant_fences()
                    cut._check_current()
                    f.learner._check()
                    budget.check()
                    require(time.time_ns() // 1_000_000 < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
                    ready = envelope.sign('ready', S.ownership_schema('ready', run).encode(ready_body),
                                          f.learner.identity.seed)
                    f.journal.db.execute('INSERT INTO trainer_native_handoff_install VALUES (?,?,?)',
                                        (x['attempt_id'], identity, ready))
            result = dict(ready=ready, state_digest=installed.state_digest, head_digest=ids.sha256(head.raw))
        cut._participant_fences()
        cut._check_current()
        f.learner._check()
        budget.check()
        return result

    def work(self, body, *, deadline, cancel):
        require(body == {}, D.REFUSED_BINDING)
        require(self.fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        budget = ReadBudget(deadline, cancel)
        budget.check()
        f = self.fleet
        f.learner._check()
        cut = f.reads.cut(deadline=deadline, cancel=cancel)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
        attempts = []
        from mesh.control import open_admission as _OA_nh
        _zero_learner = _OA_nh.allow_zero_learners(self.run)
        if _zero_learner:
            _own_iter = (
                (block, cut._ownership_at(block, home))
                for block, home in cut.ownership_homes(self.geometry.blocks)
                if ('ownership', home, f'own/{block}') in cut._rows
            )
        else:
            # Require every original owner, even when there is no transfer work.
            _own_iter = cut.ownership_rows(self.geometry.blocks)
        for block, own in _own_iter:
            budget.check()
            home = own.proof.partition
            key = ('ownership', home, f'xfer/{block}')
            if key not in cut._rows:
                require(own.value['state'] not in ('HANDOFF', 'SEALED'), D.REFUSED_ATTEMPT)
                continue
            xfer = cut.record('ownership', f'xfer/{block}', S.ownership_schema('xfer', self.run),
                              partition=home)
            x = xfer.value
            subject = f.learner.pid, f.learner.inc
            if ((x['kind'], x['status'], x['attempt_active']) == ('handoff', 'DONE', False) and
                    subject == (x['to_pid'], x['to_inc'])):
                # A same-boot rank may have persisted its physical READY and
                # missed completion before reconstruction. Discovery supplies
                # no install authority: the existing local workflow and full
                # I/E readback must reconcile this exact original attempt.
                attempts.append(self._donor(cut, own, cut.head(block), 'NativeHandoffObserve',
                    dict(block=block), budget))
                continue
            if (x['kind'], x['status'], x['attempt_active']) != ('handoff', 'OPEN', True) or subject not in (
                    (x['from_pid'], x['from_inc']), (x['to_pid'], x['to_inc'])):
                continue
            attempts.append(self._donor(cut, own, cut.head(block), 'NativeHandoffObserve',
                                        dict(block=block), budget))
        cut._participant_fences(); cut._check_current(); f.learner._check(); budget.check()
        return dict(attempts=attempts, source_head_cid=cut.head_cid)

    def _donor(self, cut, own, head, op, body, budget):
        """Read an ORIGINAL planner attempt; never reserve one in the trainer.

        A published head remains in its pre-HANDOFF term. This distinct path
        verifies that exact original publisher and all twelve component bytes;
        it does not relax GenesisProducers' replacement/READY term check.
        """
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.fleet_native_state import pin
        from mesh.runtime.promotion_adoption import build_block_manifest, verify_committed_frames

        f, run, block = self.fleet, self.run, body['block']
        key = ('ownership', cut._home(block), f'xfer/{block}')
        xfer = None if key not in cut._rows else cut.record('ownership', f'xfer/{block}',
            S.ownership_schema('xfer', run), partition=cut._home(block))
        x = None if xfer is None else xfer.value
        subject = f.learner.pid, f.learner.inc
        require(subject == (own.value['holder_pid'], own.value['holder_inc']) or
            (x is not None and subject == (x['to_pid'], x['to_inc'])), D.REFUSED_AUTH)
        if op == 'NativeHandoffObserve':
            result = dict(own=own.raw, head=head.raw, xfer=b'' if xfer is None else xfer.raw,
                          source_head_cid=cut.head_cid)
        else:
            require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
            require(x is not None and x['kind'] == 'handoff' and x['status'] == 'OPEN'
                and x['attempt_active'] and own.value['state'] == 'HANDOFF'
                and subject == (x['from_pid'], x['from_inc']) ==
                    (own.value['holder_pid'], own.value['holder_inc'])
                and own.value.get('xfer_attempt') == x['attempt_id']
                and own.value['term'] == x['expected_own_term'] == head.value['term'] + 1
                and x['cut_fold_seq'] == head.value['fold_seq']
                and x.get('head_digest') == ids.sha256(head.raw), D.REFUSED_ATTEMPT)
            require(time.time_ns() // 1_000_000 < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
            from mesh.discovery.records import PTERM
            for pid, inc, term in ((x['from_pid'], x['from_inc'], x['source_term']),
                                   (x['to_pid'], x['to_inc'], x['destination_term'])):
                pt = cut.record('members', 'pterm/' + pid, PTERM).value
                member = cut.current_participant(pid).value
                require((pt['incarnation'], pt['participant_term'], pt['status']) == (inc, term, 'live')
                    and (member['incarnation'], member['status']) == (inc, 'live')
                    and ids.participant_id(member['node_pubkey']) == pid, D.REFUSED_TERM)
            donor = cut.current_participant(x['from_pid']).value
            payloads = verify_committed_frames(head.raw, binding=cut.binding, pubkey=donor['node_pubkey'],
                                               block=block, fetch_blob=cut.blob)
            require(len(payloads) == 1, D.REFUSED_RECEIPT)
            model = E._payload(payloads[0])['model']
            doc = P.describe(model, run_object=run, block=block,
                             term=head.value['term'], fold_seq=head.value['fold_seq'])
            require(doc is not None and doc['v'] == 5, D.REFUSED_POLICY)
            raw, _ = P.read(doc, cut.blob, run_object=run, deadline=budget.deadline,
                            cancel=budget.cancel, collect=True, retain_pages=False)
            expected = pin(native_state(raw, run, block), run, head.raw)
            validate_exact_state(expected, head_bytes=head.raw, binding=cut.binding, run_object=run)
            actual_raw = f.state_pages.assemble(body['model'], block=block,
                                               deadline=budget.deadline, cancel=budget.cancel)
            actual = native_state(actual_raw, run, block)
            require(actual.to_bytes() == expected.to_bytes(), D.REFUSED_DIGEST,
                    'donor has unpublished numerical, optimizer, router or intake changes')
            validate_exact_state(actual, head_bytes=head.raw, binding=cut.binding, run_object=run)
            identity = cbor.encode(dict(run=S.RUN_OBJECTS.encode(run), own=own.raw,
                head=head.raw, xfer=xfer.raw, model=body['model']))
            with budget.locked(f._lock), budget.locked(f.journal.lock):
                f.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_native_donor '
                    '(attempt TEXT PRIMARY KEY, identity BLOB NOT NULL, manifest BLOB NOT NULL)')
                old = f.journal.db.execute('SELECT identity,manifest FROM trainer_native_donor '
                    'WHERE attempt=?', (x['attempt_id'],)).fetchone()
                if old is not None:
                    require(bytes(old[0]) == identity, D.PAYLOAD_FORK)
                    manifest = bytes(old[1])
                    verified = verify_block_manifest(manifest, donor['node_pubkey'], binding=cut.binding,
                        geometry=self.geometry, block=block, term=head.value['term'],
                        cut_fold_seq=x['cut_fold_seq'], consumed_vector_cid=head.value['consumed_vector_cid'],
                        run_object=run)
                    vector = cbor.encode(head.value['consumed_vector'])
                    require(verified.load(lambda cid: vector if cid == ids.cid(vector) else
                        f.state_pages.read(cid, deadline=budget.deadline, cancel=budget.cancel)
                        ).to_bytes() == actual.to_bytes(),
                        D.REFUSED_DIGEST)
                else:
                    cut._participant_fences(); cut._check_current(); f.learner._check(); budget.check()
                    require(time.time_ns() // 1_000_000 < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
                    manifest, pages = build_block_manifest(actual, binding=cut.binding,
                        term=head.value['term'], cut_fold_seq=x['cut_fold_seq'],
                        consumed_vector_cid=head.value['consumed_vector_cid'],
                        seed=f.learner.identity.seed, run_object=run)
                    for page in pages.values():
                        # The consumed-vector object is not a state page.
                        if page != cbor.encode(head.value['consumed_vector']):
                            f.state_pages.stage(page, deadline=budget.deadline, cancel=budget.cancel)
                    budget.check()
                    f.journal.db.execute('INSERT INTO trainer_native_donor VALUES (?,?,?)',
                                        (x['attempt_id'], identity, manifest))
            result = dict(manifest=manifest, state_digest=actual.state_digest,
                rank_digests=list(actual.rank_digests()), head_digest=ids.sha256(head.raw),
                source_head_cid=cut.head_cid)
            require(time.time_ns() // 1_000_000 < x['deadline_unix_ms'], D.REFUSED_DEADLINE)
        cut._participant_fences(); cut._check_current(); f.learner._check(); budget.check()
        return result


def install_target(fleet, execution, snapshot, *, deadline):
    """Real safe-point install followed by two captures and Supervisor READY.

    NativeExecution owns the numerical lock. Its backend must implement the
    full block interface; a local checkpoint or digest callback is insufficient.
    """
    run = execution.inputs.run_object
    doc = P.descriptor_schema(run).decode(snapshot['model'])
    raw, _ = P.read(doc, lambda cid: fleet.client.request('StatePageRead', dict(cid=cid),
        deadline=deadline)['raw'], run_object=run, deadline=deadline,
        cancel=fleet.client.endpoint.cancel, collect=True, retain_pages=False)
    state = native_state(raw, run, doc['block'])
    require(state.state_digest == snapshot['state_digest'], D.REFUSED_DIGEST)
    # The execution holds both operation and backend locks over install and
    # both actual captures; no training or another install can interleave.
    first = execution.install_block(state, head_bytes=snapshot['head'],
                                    expected_digest=snapshot['state_digest'])
    model, pages = P.prepare(first.to_bytes(), run_object=run, block=state.block,
                             term=doc['term'], fold_seq=doc['fold_seq'])
    for cid, page in pages.items():
        require(fleet.client.request('StatePageStage', dict(raw=page), deadline=deadline) == dict(cid=cid),
                D.REFUSED_DIGEST)
    result = fleet.client.request('NativeHandoffInstalled', dict(block=state.block, model=model), deadline=deadline)
    require(result['state_digest'] == first.state_digest and
            result['head_digest'] == ids.sha256(snapshot['head']), D.REFUSED_DIGEST)
    return result
