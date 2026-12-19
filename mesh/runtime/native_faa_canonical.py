"""Physical native sources for N's elected, full-proof T25 writer."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

from mesh.control import schema as S, txn as T
from mesh.control.native_faa_paging import work_certificate_schema
from mesh.runtime import native_faa_assignment as A
from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_faa import PreparedFaaCommit
from mesh.runtime.indexer_faa_authority import FaaAuthority
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_first_proof import decision, proof_guard, source_keys
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

_EMPTY_CBOR = cbor.encode([])


@dataclass(frozen=True)
class NativeV1SeedGuard:
    """Canonical version-0 FAA seed guard for native_initialization v=1 without verification_policy."""
    source: object
    name: str
    parent: bytes
    source_rows: tuple

    @property
    def inputs(self):
        return SimpleNamespace(parent_bytes=self.parent, evidence_bytes=_EMPTY_CBOR, filtered_set_bytes=_EMPTY_CBOR)

    def read_keys(self):
        return tuple(k for k, _ in self.source_rows)

    def identity(self):
        return dict(
            v=1,
            kind='native-faa-seed-v1',
            name=self.name,
            parent=self.parent,
            sources=[
                dict(key=k, absent=True)
                if row is None
                else dict(key=k, value=row.value, revision=row.mod_revision, lease=row.lease, version=row.version)
                for k, row in self.source_rows
            ],
        )

    def conjoin(self, tx, reads, *, run_object, name, record, raw, verifier_digest):
        require(
            type(self.source) is NativeKernelSource
            and name == self.name
            and run_object.get('native_initialization', {}).get('v') == 1
            and 'verification_policy' not in run_object
            and S.RUN_OBJECTS.encode(run_object) == S.RUN_OBJECTS.encode(self.source.r.ro),
            D.REFUSED_POLICY,
        )
        require(record['version'] == 0 and record['term'] == 1 and verifier_digest is None, D.REFUSED_POLICY)
        for key, row in self.source_rows:
            require(reads.get(key) == row, D.REFUSED_PREDECESSOR, 'original native FAA seed source changed')
            tx.row(key, row)
        seed_row = reads.get('faa-seed/' + name)
        require(
            seed_row is not None
            and seed_row.value == self.parent
            and ids.cid(raw) == run_object['native_faa_seed']['states'][name]
            and ids.sha256(raw) == record['state_digest'],
            D.REFUSED_DIGEST,
            'native FAA seed differs from sealed genesis export',
        )
        return T.candidate_effect(
            tx,
            reads,
            run_object=run_object,
            candidate=dict(state_digest=ids.sha256(raw), rank_digests=[ids.sha256(raw)]),
            kind='faa',
            object_id=name,
            term=1,
            sequence=0,
            parent_key='faa-seed/' + name,
            verifier_key='verifier/faa/' + name,
        )


class NativeKernelSource:
    """All bytes used by the writer come from the original services partition or its CID store."""
    def __init__(self, issuer):
        self.issuer = issuer
        self.r, self.p, self.name = issuer.source.r, issuer.source.p, issuer.name

    def read(self, cid):
        raw = self.r._publication_blob(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    def put(self, raw):
        cid = ids.cid(raw)
        self.r.sink.put(cid, raw)
        require(self.read(cid) == raw, D.REFUSED_DIGEST)
        return cid

    def work(self, request):
        raw = self.read(request['work_cid'])
        require(ids.sha256(raw) == request['work_digest'], D.REFUSED_DIGEST)
        work = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(raw)
        require(work['name'] == request['name'] == self.name and S.binding_of(work) == S.binding_of(self.r.ro)
                and (work['participant_id'], work['incarnation']) ==
                (request['participant_id'], request['incarnation']), D.REFUSED_BINDING)
        return work

    def work_key(self, request):
        return S.rest('productive-work', self.work(request)['work_id'].hex())

    def base_key(self, request):
        require(request['name'] == self.name, D.REFUSED_BINDING)
        current = self.r.store.get(self.p.key('faa/'+self.name))[0]
        require(current is not None, D.REFUSED_PREDECESSOR)
        if S.FAA_RECORD_V2.decode(current.value)['version'] == request['base_version']:
            return 'faa/'+self.name
        return S.rest('faa', self.name, request['base_version'])

    def _certificate(self, request, reads):
        work = self.work(request)
        wid = work['work_id'].hex()
        key = 'native-faa-work-cert/'+wid
        cert = reads.decoded(key, work_certificate_schema(self.r.ro))
        require(cert is not None and S.binding_of(cert) == S.binding_of(self.r.ro) and
                cert['work_id'] == work['work_id'] and ids.participant_id(work['producer_pubkey']) ==
                work['participant_id'], D.REFUSED_RECEIPT)
        raw = envelope.verify('productive-work-evidence', cert['work'], work['producer_pubkey']).body_bytes
        packet = envelope.verify('faa-packet', cert['metadata'], work['producer_pubkey']).body_bytes
        require(raw == S.PRODUCTIVE_WORK_EVIDENCE_V2.encode(work) and
                S.FAA_SUBMIT.validate(dict(S.FAA_PACKET_METADATA.decode(packet), v=1)) == request,
                D.REFUSED_BINDING)
        return cert

    def signed_work(self, request):
        key = 'native-faa-work-cert/'+self.work(request)['work_id'].hex()
        return self._certificate(request, T.read(self.r.store, self.p, [key]))['work']

    def admission_keys(self, request):
        from mesh.control.native_training_source import key_for
        from mesh.runtime.native_faa_work_source import import_keys
        work = self.work(request)
        wid = work['work_id'].hex()
        imported = import_keys(wid)
        key = S.rest('receipt', 'faa-packet', wid, 0)
        copies = T.read(self.r.store, self.p, [key]).decoded(key, RECEIPT_SET)
        require(copies is not None, D.REFUSED_RECEIPT)
        training = key_for(work['participant_id'], work['incarnation'], work['capture_seq'])
        return [*imported, training, *(S.rest('relay-copy', peer) for peer in copies['replica_ids'])]

    def verify_packet_copies(self, reads, tx, request, raw):
        from mesh.runtime.cpu_faa_packets import verify_receipts
        work = self.work(request)
        require(ids.cid(raw) == work['payload_cid'], D.REFUSED_DIGEST)
        from mesh.control.native_training_source import key_for
        from mesh.runtime.native_faa_work_source import import_keys, original_import
        wid = work['work_id'].hex()
        wk, ck, key, cursor, operation = import_keys(wid)
        training = key_for(work['participant_id'], work['incarnation'], work['capture_seq'])
        physical = {k: reads.get(k) for k in (wk, ck, key, cursor, operation, training)}
        require(all(row is not None and row.lease == 0 for row in physical.values()), D.REFUSED_RECEIPT)
        effect = physical[operation]
        require(all(physical[k].create_revision == physical[k].mod_revision == effect.mod_revision
                    and physical[k].version == 1 for k in (wk, ck, key, cursor, operation)),
                D.REFUSED_RECEIPT)
        rows = {k: row.value for k, row in physical.items()}
        bound, metadata, descriptor = original_import(self.r.ro, rows, wid, self.read)
        require(bound == work and S.FAA_SUBMIT.validate(dict(metadata, v=1)) == request, D.REFUSED_BINDING)
        from mesh.runtime.native_faa_packet_pages import check_packet
        budget = ReadBudget(*self.r.store.request_context)
        check_packet(self.r.ro, descriptor, raw, boundary=budget.check)
        cert = work_certificate_schema(self.r.ro).decode(rows[ck])
        relays = verify_receipts(reads, rows[key], cert['work'], cert['metadata'],
                                 binding=S.binding_of(self.r.ro), fetch=self.read)
        for suffix in (key, 'native-faa-work-cert/'+work['work_id'].hex(), *relays):
            tx.row(suffix, reads.get(suffix))

    def pending(self, reads, successor):
        old = reads.decoded('faa-pending/'+self.name, S.FAA_PENDING_V2)
        require(all(type(k) is str and k.startswith('faa-admit/'+self.name+'/') for k in successor)
                and tuple(sorted(set(successor))) == successor, D.REFUSED_BINDING)
        entries = cbor.encode(list(successor))
        cid = self.put(entries)
        return S.FAA_PENDING_V2.encode(dict(v=2, **S.binding_of(self.r.ro), name=self.name,
            term=1 if old is None else old['term']+1, count=len(successor), entries_cid=cid,
            entries_digest=ids.sha256(entries), source_cid=cid, dependencies=self.put(cbor.encode([]))))

    def verify_state(self, signed, *, deadline):
        if S.FAA_STATE_METADATA.validate(envelope.open_envelope(signed)['_body'])['version'] > 0:
            from mesh.runtime.native_faa_round_replica import verify_preparation
            return verify_preparation(self.issuer.source, signed, budget=ReadBudget(deadline, self.r.store.request_context[1]))
        from mesh.runtime.native_faa_origin import prepare
        _, cancel = self.r.store.request_context
        return prepare(self.issuer.source, self.name, ReadBudget(deadline, cancel), signed=signed)[1]

    def prepare(self, authority):
        budget = ReadBudget(*self.r.store.request_context)
        budget.check()
        if self.r.store.get(self.p.key(authority.fk))[0] is not None:
            from mesh.runtime.native_faa_round_commit import prepare
            return prepare(self, authority, budget)
        if (self.r.ro.get('native_initialization', {}).get('v') == 1
                and 'verification_policy' not in self.r.ro):
            from mesh.runtime.native_faa_pages import assemble
            name = self.name
            bundle, _, _, _ = prepare_elected(self.issuer, budget)
            record = bundle['record']
            keys = ('lineage', 'policy', 'genesis', 'route', 'faa-seed/' + name, 'verifier/faa/' + name)
            reads = T.read(self.r.store, self.p, [*keys, f'receipt/faa/{name}/0', authority.fk, authority.ik])
            require(reads.get(authority.fk) is None and reads.get(authority.ik) is None, D.REFUSED_PREDECESSOR)
            require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] in ('OPENING', 'GENESIS'), D.REFUSED_STATE)
            seed_row = reads.get('faa-seed/' + name)
            require(seed_row is not None and seed_row.value == bundle['parent'], D.REFUSED_RECEIPT)
            require(reads.get(f'receipt/faa/{name}/0') is not None, D.REFUSED_RECEIPT)
            # Stage deterministic metadata blobs locally so the head publisher on this relay has them.
            for raw_blob in (bundle['parent'], bundle['proposal'], bundle['dependencies'], _EMPTY_CBOR):
                self.put(raw_blob)
            raw = assemble(record, self.r.ro, self.read, boundary=budget.check)
            outcome = {f.name: record[f.name] for f in S.FAA_OUTCOME_V2.fields if f.name in record}
            outcome.update(excluded_set_cid=ids.cid(_EMPTY_CBOR), excluded_set_digest=ids.sha256(_EMPTY_CBOR), excluded_count=0)
            source_rows = tuple((k, reads.get(k)) for k in keys)
            guard = NativeV1SeedGuard(self, name, bundle['parent'], source_rows)
            return PreparedFaaCommit(
                raw,
                S.FAA_RECORD_V2.encode(record),
                S.FAA_OUTCOME_V2.encode(outcome),
                self.pending(reads, ()),
                bundle['metadata'],
                (),
                (),
                tuple((k, reads.get(k)) for k in (authority.ik, authority.fk, 'genesis', 'route', 'policy')),
                guard,
                budget.deadline,
                verifier_digest=None,
            )
        initial = A.topology(self.issuer.source, budget)
        name = self.name
        key = A.keys(name)
        proof_q = T.q_key('native-faa-first-proof', name, initial.run_cid.hex())
        digest_key = 'native-faa-proof-digest/'+name
        retained = ('op/'+proof_q, digest_key)
        keys = source_keys(self.r.store, self.p, initial.run_cid, name)
        reads = T.read(self.r.store, self.p, [*keys, *retained, authority.fk, authority.ik])
        require(reads.get(authority.fk) is None and reads.get(authority.ik) is None, D.REFUSED_PREDECESSOR)
        original = reads.get(key.proof)
        digest = reads.get(digest_key)
        receipt = reads.decoded('op/'+proof_q, S.OPERATION_RECEIPT)
        require(original is not None and digest is not None and receipt is not None, D.REFUSED_RECEIPT)
        signed = original.value
        q, phash = decision(name, initial.run_cid, signed)
        cohort = (digest_key, key.proof, key.cut, key.evidence, key.consumed_vector, key.filtered_set)
        require(S.binding_of(receipt) == S.binding_of(self.r.ro) and
                (receipt['q'], receipt['payload_hash'], receipt['result']) == (q, phash, 'OK')
                and set(cohort) <= set(receipt['affected_keys']) and receipt['decision_digest'] ==
                T.payload_hash({k:receipt[k] for k in ('q','payload_hash','result','affected_keys')})
                and all(r is not None and r.version == 1 and r.lease == 0 and r.create_revision ==
                        r.mod_revision == original.create_revision for r in (reads.get(k) for k in (*cohort,'op/'+q))),
                D.REFUSED_RECEIPT)
        control = self.r.plan.control_service_pubkey
        proof, _ = proof_guard(initial, reads, name, control, signed, budget)
        proof = replace(proof, source_rows=proof.source_rows+tuple((k,reads.get(k)) for k in retained))
        # T25 receives the separate digest retained at the original verification effect.
        verified_digest = cbor.decode(digest.value)
        require(verified_digest == ids.sha256(signed), D.REFUSED_DIGEST)
        require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] in ('OPENING','GENESIS'), D.REFUSED_STATE)
        bundle, _, _, _ = prepare_elected(self.issuer, budget)
        record = bundle['record']
        require(S.FAA_INITIAL_PARENT.decode(proof.inputs.parent_bytes)['seed_cid'] == record['state_cid'],
                D.REFUSED_DIGEST)
        outcome = {f.name:record[f.name] for f in S.FAA_OUTCOME_V2.fields if f.name in record}
        empty = cbor.encode([])
        outcome.update(excluded_set_cid=ids.cid(empty), excluded_set_digest=ids.sha256(empty), excluded_count=0)
        return PreparedFaaCommit(proof.inputs.prepared.raw, S.FAA_RECORD_V2.encode(record),
            S.FAA_OUTCOME_V2.encode(outcome), self.pending(reads, ()), bundle['metadata'], (), (),
            tuple((k, reads.get(k)) for k in (authority.ik, authority.fk, 'genesis', 'route', 'policy')), proof, budget.deadline,
            verifier_digest=verified_digest)


def prepare_elected(issuer, budget):
    from mesh.runtime.native_faa_origin import prepare
    return prepare(issuer.source, issuer.name, budget, issuer=issuer.guard)


def writer(issuer, budget, *, committed=False):
    from mesh.data.work_proof import ProductiveWorkChecks
    from mesh.runtime.cpu_faa_work import measure_norm
    from mesh.runtime.native_faa_pages import assemble
    source = NativeKernelSource(issuer)
    if committed:
        from mesh.runtime.native_faa_origin import proposal
        r = source.r
        # A replacement leader in TRAINING cannot run the opening-only seed
        # issuer. Read original T57 and the signed seed pages for its kernel.
        record, _, current, _ = issuer.source.original(issuer.name, budget)
        reads = T.read(r.store, source.p, ['genesis'])
        bundle = proposal(r.ro, issuer.name, run_cid=ids.cid(issuer.source.policy.signed),
                          genesis=reads.decoded('genesis', S.GENESIS_INSTALL),
                          revision=reads.get('genesis').mod_revision)
        if record['version'] == 0:
            require(record == bundle['record'], D.REFUSED_PREDECESSOR)
        current()
    else:
        bundle, _, _, _ = prepare_elected(issuer, budget)
    seed = assemble(bundle['record'], source.r.ro, source.read, boundary=budget.check)
    checks = ProductiveWorkChecks(read_blob=source.read, work_key=source.work_key,
        measure_norm=measure_norm, signed_work=source.signed_work, clock_ms=source.r.clock)
    return FaaAuthority(source.r.store, source.p, S.binding_of(source.r.ro), source.r.ro, name=issuer.name,
        leader=issuer.guard, seed_state=seed, blobs=source, checks=checks, owner_policy=issuer.source.policy,
        canonical_source=source)
