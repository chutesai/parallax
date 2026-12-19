"""Serve certified, already committed native FAA states from an installed relay."""
import time

from mesh.control import schema as S, txn as T
from mesh.runtime import faa_retention
from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.indexer_faa_authority import CommittedFaaVersionReader, _entries, _verify_copy_commitments
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


class CommittedNativeMetadata:
    def __init__(self, runtime, policy):
        self.r, self.policy = runtime, policy
        self.p = S.Partition(runtime.ro['run_id'], 'services')

    def original(self, name, budget):
        r, p = self.r, self.p
        budget.check()
        key = 'faa/' + name
        hint = T.read(r.store, p, [key])
        record = hint.decoded(key, S.FAA_RECORD_V2)
        require(record is not None and record['name'] == name and record['settlement'] == 'canonical',
                D.REFUSED_PREDECESSOR)
        q = T.q_key('faa', name, record.get('base', 'none'), record['cohort_digest'])
        receipt = f"receipt/faa/{name}/{record['version']}"
        receipts = T.read(r.store, p, [receipt])
        copies = receipts.decoded(receipt, RECEIPT_SET)
        require(copies is not None, D.REFUSED_RECEIPT)
        keys = ['lineage', 'policy', 'route', 'genesis', key, 'root/'+key, f"faa-outcome/{name}/{record['version']}", receipt,
                'faa-pending/'+name, 'op/'+q, *(S.rest('relay-copy', peer) for peer in copies['replica_ids'])]
        reads = T.read(r.store, p, keys)
        require(reads.get(key) == hint.get(key) and reads.get(receipt) == receipts.get(receipt), D.REFUSED_PREDECESSOR)
        require(reads.decoded('lineage', S.LINEAGE_BINDING) == dict(v=1, **S.binding_of(r.ro)), D.WRONG_RUN)
        guard = T.Txn(p)
        T.effect_policy(guard, reads, r.ro, self.policy, r._publication_blob)
        route = reads.decoded('route', S.ROUTE_RECORD)
        genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
        require(route is not None and genesis is not None and genesis['state'] == 'COMPLETE'
                and S.binding_of(genesis) == S.binding_of(r.ro) and
                route['run_object_cid'] == genesis['run_object_cid'] == ids.cid(self.policy.signed) and
                route['route_generation'] == genesis['route_generation'] == r.ro['route_generation'] and
                (route['domain'], route['partition']) == (p.domain, p.partition), D.REFUSED_POLICY)
        guard.enabled(reads.get('route'))
        def row(suffix, schema):
            original = reads.get(suffix)
            require(original is not None, D.REFUSED_RECEIPT)
            return original.value
        for suffix in keys:
            guard.row(suffix, reads.get(suffix))
        retention = S.RETENTION_ROOT.decode(row('root/'+key, S.RETENTION_ROOT))
        raw = r._publication_blob(retention['cid'])
        if raw is None and record['version'] == 0 and getattr(r, 'control_seed', None):
            raw = faa_retention.reconstruct_genesis_retention(
                {k: reads.get(k).value for k in keys if reads.get(k) is not None},
                name=name,
                control_seed=r.control_seed,
                expected_cid=retention['cid'],
            )
            if raw is not None and hasattr(r, 'sink') and r.sink is not None:
                r.sink.put(retention['cid'], raw)
        require(type(raw) is bytes and len(raw) <= S.BULK_BYTES and ids.cid(raw) == retention['cid'], D.REFUSED_DIGEST)
        original = cbor.decode(raw)
        faa_retention.verify(original, binding=S.binding_of(r.ro), read=row, control_key=r.plan.control_service_pubkey)
        _verify_copy_commitments(reads, name=name, version=record['version'], record=record,
                                 binding=S.binding_of(r.ro), read_blob=r._publication_blob)
        outcome = reads.decoded(f"faa-outcome/{name}/{record['version']}", S.FAA_OUTCOME_V2)
        accepted = _entries(r._publication_blob, record['accepted_set_cid'], record['accepted_set_digest'],
                            record['accepted_count'])
        excluded = _entries(r._publication_blob, outcome['excluded_set_cid'], outcome['excluded_set_digest'],
                            outcome['excluded_count'])
        require(ids.sha256(cbor.encode(dict(accepted=accepted, excluded=excluded))) == record['cohort_digest'],
                D.REFUSED_DIGEST)
        def current():
            budget.check()
            guard.check_budget()
            require(not guard.success and r.store.txn(guard.compares, []).succeeded, D.REFUSED_PREDECESSOR)
            budget.check()
            return tuple(guard.compares)
        current()
        return record, original['metadata'], current, reads.revision

    def genesis_committed(self, store, run_id, name):
        """Opening's read-only prerequisite for both original N replicas at version zero."""
        return bool(self.genesis_pins(store, run_id, name))

    def genesis_pins(self, store, run_id, name, *, source_revision=None):
        """Keep the original live FAA predicates through an enclosing opening decision."""
        from mesh.runtime.indexer_faa_authority import FaaContracts, faa_genesis_committed
        r = self.r
        require(store is r.store and run_id == r.ro['run_id'], D.WRONG_RUN)
        require(name in ('router', 'indexer') and 'native_faa_paging' in r.ro, D.REFUSED_POLICY)
        with store.request_deadline(time.monotonic() + r.ro['limits']['rpc_query_deadline_ms']/1000):
            end, cancel = store.request_context
            budget = ReadBudget(end, cancel)
            try:
                record, signed, current, _ = self.original(name, budget)
            except T.Refuse:
                return ()
            def authenticate():
                budget.check()
                r.trust.verify_native_faa_metadata(signed, elected_signer_kid=ids.kid(r.plan.control_service_pubkey),
                    expected={f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields},
                    run_object_env=self.policy.signed, run_object_cid=r.plan.run_object_cid)
            authenticate()
            # A successor can have different replica identities. Pin the original
            # version-zero evidence across its physical readback in that case too.
            receipts = f'receipt/faa/{name}/0'
            hint = T.read(store, self.p, [receipts])
            copies = hint.decoded(receipts, RECEIPT_SET)
            require(copies is not None, D.REFUSED_RECEIPT)
            keys = [receipts, f'faa-outcome/{name}/0', *(S.rest('relay-copy', peer) for peer in copies['replica_ids'])]
            rows = T.read(store, self.p, keys)
            require(rows.get(receipts) == hint.get(receipts), D.REFUSED_PREDECESSOR)
            pin = T.Txn(self.p)
            for key in keys:
                require(rows.get(key) is not None, D.REFUSED_RECEIPT)
                pin.row(key, rows.get(key))
            def fetch(cid):
                budget.check()
                raw = r._publication_blob(cid)
                budget.check()
                return raw
            proven = faa_genesis_committed(store, run_id, name, read_blob=fetch,
                                           contracts=FaaContracts.from_control(2))
            authenticate()
            pin.check_budget()
            require(store.txn(pin.compares, []).succeeded, D.REFUSED_PREDECESSOR)
            guards = tuple(dict.fromkeys((*current(), *pin.compares)))
            if source_revision is not None:
                require(all(c.value <= source_revision for c in guards if c.target == 'MOD'),
                        D.REFUSED_PREDECESSOR, 'FAA source moved past the accepted snapshot')
            return guards if proven else ()

    def state_metadata(self, version, *, deadline):
        budget = ReadBudget(deadline)
        with self.r.store.request_deadline(deadline):
            record, signed, current, _ = self.original(version.record['name'], budget)
            require(record == version.record, D.REFUSED_PREDECESSOR)
            current()
            return signed

    def verify_state(self, signed, *, deadline):
        r = self.r
        budget = ReadBudget(deadline)
        with r.store.request_deadline(deadline):
            claimed = S.FAA_STATE_METADATA.validate(envelope.open_envelope(signed)['_body'])
            record, original, current, _ = self.original(claimed['name'], budget)
            require(original == signed, D.REFUSED_RECEIPT)
            expected = {f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields}
            verified = r.trust.verify_paged_faa_state(signed, elected_signer_kid=ids.kid(r.plan.control_service_pubkey),
                expected=expected, run_object_env=self.policy.signed, run_object_cid=r.plan.run_object_cid,
                read_blob=r._publication_blob, deadline=deadline)
            current()
            return verified


class NativeCommittedReader(CommittedFaaVersionReader):
    def __init__(self, runtime, owner_policy):
        self.source = CommittedNativeMetadata(runtime, owner_policy)
        super().__init__(runtime.store, runtime.ro['run_id'], binding=S.binding_of(runtime.ro),
            read_blob=runtime._publication_blob, run_object=runtime.ro, owner_policy=owner_policy,
            state_metadata=self.source.state_metadata, verify_state=self.source.verify_state)

    def verify_preparation(self, signed, *, deadline, cancel, page_upload: bool = False):
        """Authenticate an unsettled seed or a receipted, independently reproduced first successor."""
        from mesh.runtime.native_faa_origin import linear_seed_prep_enabled, prepare
        budget = ReadBudget(deadline, cancel)
        budget.check()
        claimed = S.FAA_STATE_METADATA.validate(envelope.open_envelope(signed)['_body'])
        if claimed['version'] > 0:
            from mesh.control.native_faa_paging import accepted_work
            if accepted_work(self.run_object):
                with self.store.request_deadline(deadline), self.store.request_cancellation(cancel):
                    parent = T.read(self.store, self.source.p, ['faa/'+claimed['name']]).decoded(
                        'faa/'+claimed['name'], S.FAA_RECORD_V2)
                    if parent is not None and parent['version'] + 1 == claimed['version']:
                        from mesh.runtime.native_faa_round_replica import verify_preparation
                        return verify_preparation(self.source, signed, budget=budget)
        if claimed['version'] == 0 and 'native_faa_seed' in self.run_object:
            with self.store.request_deadline(deadline), self.store.request_cancellation(cancel):
                if self.store.get(self.source.p.key('faa/' + claimed['name']))[0] is None:
                    verify_pages = not (page_upload and linear_seed_prep_enabled())
                    return prepare(
                        self.source, claimed['name'], budget,
                        signed=signed, verify_pages=verify_pages,
                    )[1]
        with self.store.request_deadline(deadline), self.store.request_cancellation(cancel):
            result = self.verify_state(signed, deadline=deadline)
            budget.check()
            return result

    def read_page(self, selection, *, deadline, cancel):
        """Serve one measured page. Complete numerical decoding stays at the consuming safe point."""
        from mesh.runtime.native_faa_pages import page_selection, selected_page
        r = self.source.r
        budget = ReadBudget(deadline, cancel)
        selector = page_selection(selection)
        name = selector['name']
        with self.store.request_deadline(deadline), self.store.request_cancellation(cancel):
            record, signed, current, revision = self.source.original(name, budget)
            require(S.binding_of(selector) == self.binding and all(record[k] == selector[k] for k in
                    ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')),
                    D.REFUSED_PREDECESSOR)
            def authenticate():
                r.trust.verify_native_faa_metadata(signed, elected_signer_kid=ids.kid(r.plan.control_service_pubkey),
                    expected={f.name:record[f.name] for f in S.FAA_STATE_METADATA.fields},
                    run_object_env=self.source.policy.signed, run_object_cid=r.plan.run_object_cid)
                budget.check()
            authenticate()
            raw = selected_page(record, self.run_object, self.read_blob, selection)
            authenticate()
            with budget.locked(self._floor_lock):
                current()
                term, version = self.floors.get(name, (0, 0))
                require(record['term'] >= term, D.REFUSED_TERM)
                require(record['version'] >= version, D.REFUSED_PREDECESSOR)
                self.floors[name] = record['term'], record['version']
            return dict(record=record, revision=revision, metadata=signed), raw
