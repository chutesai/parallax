"""Elected, read-only preparation of the first native FAA candidate for replica upload."""
import os
from threading import Lock
import time

from mesh.control import schema as S, txn as T
from mesh.control.native_faa_seed import validate
from mesh.runtime.committed_reads import ReadBudget
from mesh.control.native_faa_paging import round_history
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_pages import INDEX
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def proposal(run, name, *, run_cid, genesis, revision):
    """Rebuild every byte of the empty first round from its signed seed and actual T57 row."""
    seed = validate(run)
    require(name in seed['states'] and ids.is_cid(run_cid), D.REFUSED_BINDING)
    S.GENESIS_INSTALL.validate(genesis)
    require(S.binding_of(genesis) == S.binding_of(run) and genesis['state'] == 'COMPLETE'
            and genesis['run_object_cid'] == run_cid and genesis['route_generation'] == run['route_generation']
            and genesis['next_chunk'] == genesis['chunk_count'] and genesis['term'] > 0
            and type(revision) is int and revision > 0, D.REFUSED_PREDECESSOR)
    empty = cbor.encode([])
    deps = S.dependency_vector_bytes([dict(cid=seed['indexes'][name], record=INDEX)])
    state = seed['states'][name]
    parent = S.FAA_INITIAL_PARENT.encode(dict(v=2, **S.binding_of(run), name=name, term=1, version=0,
        seed_cid=state, seed_digest=state[len(ids.CID_PREFIX):], run_object_cid=run_cid,
        source_generation=genesis['term'], source_revision=revision, dependencies=ids.cid(deps)))
    first = cbor.encode(dict(v=1, **S.binding_of(run), name=name, version=0, parent_cid=ids.cid(parent),
                             state_cid=state, accepted_set_cid=ids.cid(empty)))
    record = S.FAA_RECORD_V2.validate(dict(v=2, **S.binding_of(run), name=name, version=0, term=1, round=0,
        state_cid=state, state_digest=state[len(ids.CID_PREFIX):], cohort_digest=ids.sha256(cbor.encode(
            dict(accepted=[], excluded=[]))), proposal_cid=ids.cid(first), proposal_digest=ids.sha256(first),
        source_cid=ids.cid(parent), dependencies=ids.cid(deps), accepted_set_cid=ids.cid(empty),
        accepted_set_digest=ids.sha256(empty), accepted_count=0, settlement='canonical'))
    return dict(record=record, parent=parent, proposal=first, dependencies=deps)


def linear_seed_prep_enabled() -> bool:
    """Kill switch: ``MESH_NATIVE_FAA_LINEAR_SEED_PREP=0`` restores legacy per-page
    full seed re-assembly and uncached root scanning (W12 row 2.4)."""
    return os.environ.get("MESH_NATIVE_FAA_LINEAR_SEED_PREP", "1") != "0"


_ORIGIN_CACHE_LOCK = Lock()
_ORIGIN_CACHE: dict[tuple[bytes, bytes], dict] = {}


def _resolve_seed_origin(r, budget, *, use_cache: bool) -> dict | None:
    export_cid = r.ro["native_faa_seed"]["export_cid"]
    cache_key = (r.plan.run_object_cid, export_cid)
    if use_cache:
        with _ORIGIN_CACHE_LOCK:
            cached = _ORIGIN_CACHE.get(cache_key)
        if cached is not None:
            return cached
    from mesh.runtime.fleet_native_registry import roots

    def original(cid):
        budget.check()
        return r._publication_blob(cid)

    origin = next(
        (
            entry
            for entry, _, _ in roots(r.ro, original, identities_only=True)
            if entry["cid"] == export_cid
        ),
        None,
    )
    if origin is not None and use_cache:
        with _ORIGIN_CACHE_LOCK:
            if len(_ORIGIN_CACHE) > 256:
                _ORIGIN_CACHE.clear()
            _ORIGIN_CACHE[cache_key] = origin
    return origin


def prepare(source, name, budget, *, signed=None, issuer=None, verify_pages: bool = True):
    """Check the leased FAA election and original sources before and after numerical readback."""
    r, p = source.r, source.p
    budget.check()
    role = 'faa-' + name
    leader = S.svc_key(role, p)
    key = 'faa/' + name
    with r.store.request_deadline(budget.deadline), r.store.request_cancellation(budget.cancel):
        reads = T.read(r.store, p, ['lineage', 'policy', 'genesis', 'route', key, leader])
        row = reads.get(leader)
        require(row is not None and row.lease > 0, D.RETRY_NOT_LEADER)
        election = T.ElectionGuard(leader, row.mod_revision, row.value, row.lease)
        require(issuer is None or issuer == election, D.RETRY_NOT_LEADER)
        if issuer is not None:
            require(S.LEADER_RECORD.decode(issuer.value)['principal_peer_id'] == r.node.peer_id,
                    D.RETRY_NOT_LEADER)
            r._assert_relay()
        require(reads.get(key) is None, D.REFUSED_PREDECESSOR)
        require(reads.decoded('lineage', S.LINEAGE_BINDING) == dict(v=1, **S.binding_of(r.ro)), D.WRONG_RUN)
        guard = T.Txn(p).lineage(dict(v=1, **S.binding_of(r.ro))).leader(election, service=role)
        T.effect_policy(guard, reads, r.ro, source.policy, r._publication_blob)
        policy = reads.decoded('policy', S.POLICY_COPIES)
        route = reads.decoded('route', S.ROUTE_RECORD)
        genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
        require(policy['run_status'] in ('OPENING', 'GENESIS') and genesis is not None and route is not None
                and route['run_object_cid'] == ids.cid(source.policy.signed) == r.plan.run_object_cid
                and route['route_generation'] == r.ro['route_generation'], D.REFUSED_POLICY)
        guard.enabled(reads.get('route')).row('genesis', reads.get('genesis')).absent(key)
        def current():
            budget.check()
            guard.check_budget()
            require(r.store.txn(guard.compares, []).succeeded, D.REFUSED_PREDECESSOR)
            budget.check()
        current()
        linear_mode = linear_seed_prep_enabled()
        origin = _resolve_seed_origin(r, budget, use_cache=linear_mode)
        require(origin is not None, D.REFUSED_RECEIPT)
        candidate = proposal(r.ro, name, run_cid=r.plan.run_object_cid, genesis=genesis,
                             revision=reads.get('genesis').mod_revision)
        metadata = {f.name:candidate['record'][f.name] for f in S.FAA_STATE_METADATA.fields}
        if signed is None:
            require(issuer is not None and r.control_seed is not None, D.REFUSED_AUTH)
            current()
            signed = envelope.sign('faa-state', metadata, r.control_seed)
        if not verify_pages and linear_mode:
            # Per-page upload path (W12 row 2.4): authenticate metadata signature
            # and RunObject binding in O(1) without re-reading and re-hashing all
            # P pages on every page upload. stage_part() checks each uploaded page
            # against the signed seed index, and replica_receipt()/import_copies()
            # still perform full assemble()+verify_logical() once at completion.
            _, verified = r.trust.verify_native_faa_metadata(
                signed,
                elected_signer_kid=ids.kid(r.plan.control_service_pubkey),
                expected=metadata,
                run_object_env=source.policy.signed,
                run_object_cid=r.plan.run_object_cid,
            )
        else:
            def fetch(cid):
                budget.check()
                return candidate['dependencies'] if cid == metadata['dependencies'] else r._publication_blob(cid)
            verified = r.trust.verify_paged_faa_state(signed, elected_signer_kid=ids.kid(r.plan.control_service_pubkey),
                expected=metadata, run_object_env=source.policy.signed, run_object_cid=r.plan.run_object_cid,
                read_blob=fetch, deadline=budget.deadline, cancel=budget.cancel)
        current()
        return dict(candidate, metadata=signed), verified, guard, origin


class NativeSeedIssuer:
    def __init__(self, reader, name, guard):
        self.source, self.name, self.guard = reader.source, name, guard
        self.writer = None
        self._numerical_candidate = None
        self._writer_lock = Lock()

    def authority(self, budget, *, committed):
        from mesh.runtime.native_faa_canonical import writer
        with budget.locked(self._writer_lock):
            if self.writer is None:
                self.writer = writer(self, budget, committed=committed)
            return self.writer

    def reconcile(self):
        import time
        from mesh.runtime.native_faa_assignment import assign
        r, p = self.source.r, self.source.p
        init_v = r.ro.get('native_initialization', {}).get('v')
        if init_v == 1 and 'verification_policy' not in r.ro:
            end = time.monotonic() + r.ro['limits']['rpc_submit_deadline_ms'] / 1000
            with r.store.request_deadline(end):
                budget = ReadBudget(*r.store.request_context)
                if self.writer is not None and self.writer._pending_effect is not None:
                    return (self.writer._resume_pending(),)
                current = 'faa/' + self.name
                seed_key = 'faa-seed/' + self.name
                receipt_key = f'receipt/faa/{self.name}/0'
                hint = T.read(r.store, p, [current, seed_key, receipt_key])
                if hint.get(current) is not None:
                    return ()
                if hint.get(seed_key) is None or hint.get(receipt_key) is None:
                    return ()
                return (self.authority(budget, committed=False).canonicalize(),)
        if init_v != 3:
            return ()
        end = time.monotonic() + r.ro['limits']['rpc_submit_deadline_ms']/1000
        with r.store.request_deadline(end):
            budget = ReadBudget(*r.store.request_context)
            if self.writer is not None and self.writer._pending_effect is not None:
                return (self.writer._resume_pending(),)
            from mesh.control.native_faa_paging import accepted_work, assigned_before_work
            pending, current = 'faa-pending/'+self.name, 'faa/'+self.name
            keys = ['faa-seed/'+self.name, 'native-faa-origin/'+self.name, 'native-faa-proof/'+self.name, current]
            if accepted_work(r.ro):
                keys.append(pending)
            early_assignment = assigned_before_work(r.ro)
            if early_assignment:
                keys.append('policy')
            hint = T.read(r.store, p, keys)
            if hint.get(current) is not None:
                parent, queue = hint.get(current), hint.get(pending)
                from mesh.runtime import native_faa_round_assignment as assignment
                policy = hint.decoded('policy', S.POLICY_COPIES) if early_assignment else None
                if early_assignment:
                    require(policy is not None, D.REFUSED_POLICY)
                if early_assignment and policy['run_status'] == 'TRAINING':
                    version = assignment.next_version(r.ro, self.name, parent.value)
                    assignment_key, _ = assignment.keys(self.name, version)
                    if r.store.get(p.key(assignment_key))[0] is None:
                        return (assignment.assign(self, parent, budget),)
                can_advance = accepted_work(r.ro) and (round_history(r.ro)
                    or hint.decoded(current, S.FAA_RECORD_V2)['version'] == 0)
                if not (can_advance and queue is not None and hint.decoded(pending, S.FAA_PENDING_V2)['count']):
                    self._numerical_candidate = None
                    return ()
                from mesh.runtime import native_faa_round_proof as proof, native_faa_round_staging as staging
                from mesh.runtime.native_faa_round_inputs import reconcile
                version = assignment.next_version(r.ro, self.name, parent.value)
                worker_budget = ReadBudget(budget.deadline, r._stop if budget.cancel is None else budget.cancel)
                proof_key, stage_key = proof.rows(self.name, version).proof, staging.key(self.name, version)
                pair = f'receipt/faa/{self.name}/{version}'
                prepared = T.read(r.store, p, [proof_key, stage_key, pair])
                with r.store.request_cancellation(worker_budget.cancel):
                    if prepared.get(proof_key) is not None and prepared.get(stage_key) is None:
                        return (staging.stage(self, prepared.get(proof_key).value, worker_budget),)
                    if prepared.get(stage_key) is not None and prepared.get(pair) is not None:
                        return (self.authority(worker_budget, committed=True).canonicalize(),)
                    if version > 1:
                        reconcile(self, parent, queue, worker_budget)
                    prior = self._numerical_candidate
                    if prior is not None and prior.state is not None and prior.sources[1:] == (
                            ids.cid(parent.value), ids.cid(queue.value)):
                        assignment_key, _ = assignment.keys(self.name, version)
                        if r.store.get(p.key(assignment_key))[0] is None:
                            return (assignment.assign(self, parent, worker_budget),)
                    if version == 1:
                        reconcile(self, parent, queue, worker_budget)
                return ()
            if hint.get('faa-seed/'+self.name) is None:
                return ()
            if hint.get('native-faa-origin/'+self.name) is None:
                return (assign(self, budget),)
            if hint.get('native-faa-proof/'+self.name) is None:
                return ()
            return (self.authority(budget, committed=False).canonicalize(),)

    def request(self, *, deadline, cancel):
        return prepare(self.source, self.name, ReadBudget(deadline, cancel), issuer=self.guard)[0]

    def import_copies(self, service, ctx, signed, receipts):
        from types import SimpleNamespace
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.indexer_faa_authority import _verify_copy_commitments
        source, name = self.source, self.name
        r, p = source.r, source.p
        budget = ReadBudget(ctx.deadline, ctx.cancel)
        budget.check()
        require(type(signed) is bytes and type(receipts) is list and len(receipts) == 2, D.REFUSED_RECEIPT)
        binding = S.binding_of(r.ro)
        copies = E.faa_receipt_set(binding, signed, receipts)
        require((copies['object_id'], copies['version']) == (name, 0), D.REFUSED_BINDING)
        encoded = E.RECEIPT_SET.encode(copies)
        receipt_key, parent_key = f'receipt/faa/{name}/0', 'faa-seed/' + name
        copy_keys = [S.rest('relay-copy', peer) for peer in copies['replica_ids']]
        scope = 'native-faa-seed-import.' + name
        replay = S.rest('replay', 'index', scope)
        q = T.q_key('native-faa-seed-import', name, ids.sha256(signed))
        phash = T.payload_hash(dict(**binding, participant_id=ctx.participant_id, incarnation=ctx.incarnation,
                                    metadata=signed, receipt_set=encoded))
        def build(reads):
            candidate, _, guard, origin = prepare(source, name, budget, signed=signed, issuer=self.guard)
            require((origin['participant_id'], origin['incarnation']) == (ctx.participant_id, ctx.incarnation),
                    D.REFUSED_AUTH)
            service.authorize(guard, reads, ctx.participant_id, ctx.incarnation)
            guard.row('policy', reads.get('policy'))
            service._package(reads, ctx.package_digest)
            class Copies:
                def get(self, key):
                    return SimpleNamespace(value=encoded) if key == receipt_key else reads.get(key)
            _verify_copy_commitments(Copies(), name=name, version=0, record=candidate['record'],
                                     binding=binding, read_blob=r._publication_blob)
            for key in copy_keys:
                guard.row(key, reads.get(key))
            for raw in (candidate['parent'], candidate['proposal'], candidate['dependencies'], cbor.encode([]), signed):
                budget.check()
                cid = ids.cid(raw)
                r.sink.put(cid, raw)
                require(r._publication_blob(cid) == raw, D.REFUSED_DIGEST)
            guard.absent(parent_key).put(parent_key, candidate['parent'])
            guard.absent(receipt_key).put(receipt_key, encoded)
            guard.charge_replay(scope, reads.get(replay), live_window=r.ro['replay_window_keys'],
                                source_lineage=binding['lineage_id'])
            guard.receipt(q, phash, 'OK', binding)
            budget.check()
            return guard
        keys = ['policy', parent_key, receipt_key, replay, *copy_keys,
                *service.auth_keys(ctx.participant_id, ctx.incarnation)]
        with r.store.request_deadline(budget.deadline), r.store.request_cancellation(budget.cancel):
            return T.commit(r.store, p, q=q, phash=phash, read_suffixes=keys, build=build, attempts=1)


def ingress(ctx, body):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.runtime.backbone.dyn_service import HandlerResult
    importing = body['kind'] in ('native-faa-seed-import','native-faa-round-import')
    proof = body['kind'] in ('native-faa-first-proof', 'native-faa-round-proof')
    fields = {'kind', 'name', 'metadata', 'receipts'} if importing else {'kind', 'name'}
    if proof:
        fields.add('signed')
    if body['kind'] == 'native-faa-round-candidate':
        fields.add('head_cid')
    require(set(body) == fields and body['name'] in ('indexer', 'router'), D.REFUSED_BINDING)
    service = _service(ctx)
    validate(service.ro)
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    def authorize():
        for attempt in range(5):
            budget.check()
            reads = service._read(service.p, ['lineage', 'policy', *service.auth_keys(ctx.participant_id, ctx.incarnation)])
            tx = service._base(reads, service.p)
            service.authorize(tx, reads, ctx.participant_id, ctx.incarnation)
            service._package(reads, ctx.package_digest)
            if service.store.txn(tx.compares, []).succeeded:
                budget.check()
                return
            if attempt < 4:
                time.sleep(0.01)
        raise DynError(D.REFUSED_AUTH)
    authorize()
    runtime = ctx.context.relay_runtime
    election = runtime.composition.native_seed_services.get(body['name'])
    issuer = None if election is None else election.authority
    require(type(issuer) is NativeSeedIssuer, D.RETRY_NOT_LEADER)
    if body['kind'] in ('native-faa-round-inputs', 'native-faa-round-candidate'):
        from mesh.runtime.native_faa_round_inputs import inputs, describe_candidate
        subject = ctx.participant_id, ctx.incarnation
        if body['kind'] == 'native-faa-round-candidate':
            value = describe_candidate(issuer, subject=subject, budget=budget, head=body['head_cid'])
        else:
            value = inputs(issuer, subject=subject, budget=budget)
        authorize()
        return HandlerResult(D.OK, cbor.encode(value))
    if proof:
        if body['kind'] == 'native-faa-round-proof':
            from mesh.runtime.native_faa_round_proof import publish
        else:
            from mesh.runtime.native_faa_first_proof import publish
        with service.store.request_deadline(budget.deadline), service.store.request_cancellation(budget.cancel):
            result = publish(issuer, service, ctx, body['signed'], budget)
        return HandlerResult(result.status, cbor.encode(dict(receipt=result.receipt, revision=result.revision))
                             if result.ok else b'')
    if importing:
        if body['kind'] == 'native-faa-round-import':
            from mesh.runtime.native_faa_round_import import import_copies
            result = import_copies(issuer, service, ctx, body['metadata'], body['receipts'], budget)
        else:
            result = issuer.import_copies(service, ctx, body['metadata'], body['receipts'])
        return HandlerResult(result.status, cbor.encode(dict(revision=result.revision)) if result.ok else b'')
    candidate = issuer.request(deadline=budget.deadline, cancel=budget.cancel)
    authorize()
    return HandlerResult(D.OK, cbor.encode(candidate))
