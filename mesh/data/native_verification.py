"""G's separately certified native verification CAS.

Original source/Join/qualification/lease/fence and E(data) guards are retained.
The result is canonical numerical evidence, not productive G credit, T58,
probation, an E/F/FAA head or an installation permit. V1 remains initial-only;
V2 requires the exact prior G checkpoint, receipts and complete state closure.
"""
from dataclasses import asdict, dataclass
import hmac
from types import SimpleNamespace

from mesh.control import schema as S, txn as T
from mesh.control import native_replay_job as J
from mesh.control.native_numerical_policy import certification, validate
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


KIND = 'native-initial-canonical-work-v1'
CHAIN_KIND = 'native-checkpoint-canonical-work-v2'
ACCOUNTING = 'native-verification-accounting'
CONTEXT = {'job', 'join_certificate', 'worker_join_certificate'}


def request_bytes(run, original):
    from mesh.control.native_predecessor import enabled
    return cbor.encode(dict(v=2 if enabled(run) else 1,
        kind=CHAIN_KIND if enabled(run) else KIND, **{k:original[k] for k in CONTEXT}))


def genesis_rows(run):
    validate(run)
    return [(ACCOUNTING, S.VERIFICATION_ACCOUNTING.encode(dict(v=1, term=1,
        issued_grants=0, issued_tokens=0, completed_grants=0, completed_tokens=0)))]


def receipt_body(raw, q, binding, affected):
    value = S.OPERATION_RECEIPT.decode(raw)
    semantic = {k:value[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}
    require(S.binding_of(value) == S.binding_of(binding) and value['q'] == q and
        value['result'] == 'OK' and affected in value['affected_keys'] and
        value['decision_digest'] == ids.sha256(cbor.encode(semantic)), D.REFUSED_RECEIPT)
    return value


def receipt(row, q, payload, binding, affected):
    require(row is not None, D.REFUSED_RECEIPT)
    receipt_body(row.value, q, binding, affected)
    return T._receipt_outcome(row, T.payload_hash(payload), row.mod_revision)


@dataclass(frozen=True)
class NativeVerificationWork:
    request: bytes
    assignment: bytes
    authorization: bytes

    def encode(self):
        return cbor.encode(dict(request=self.request, assignment=self.assignment,
            authorization=self.authorization))

    def validate(self, run):
        from mesh.runtime.fleet_native_numerical import validate as numerical, SPARK, MLX
        body = NativeVerification._request(self.request)
        job = J.job(envelope.open_envelope(body['job'])['_body'], run)
        from mesh.control.native_work_codec import decode as decode_assignment
        a = decode_assignment(self.assignment, run)
        fields = {'v', *S.binding_of(run), 'work_class', 'request_digest', 'job_cid', 'source',
            'source_head_cid', 'certification_cid', 'participant_id', 'incarnation', 'verifier_pid',
            'verifier_inc', 'capacity_class', 'sequence', 'samples', 'before', 'batch_digest',
            'input_tokens', 'mask', 'original_expiry_unix_ms'}
        from mesh.control.native_predecessor import enabled
        chained = enabled(run)
        if 'native_training' in run:fields.add('training_commitment_cid')
        require(body == cbor.decode(request_bytes(run, body)), D.REFUSED_POLICY)
        require(type(a) is dict and set(a) == fields | ({'predecessor'} if chained else set()) and
            type(a['v']) is int and a['v'] == (2 if chained else 1) and
            S.binding_of(a) == S.binding_of(run) and a['work_class'] == 'verification' and
            a['request_digest'] == ids.sha256(self.request) and a['job_cid'] == ids.cid(body['job']) and
            a['certification_cid'] == run['recompute_policy']['certification_cid'] and
            ids.is_cid(a['source_head_cid']), D.REFUSED_BINDING)
        require(all(a[k] == job[k] for k in ('participant_id', 'incarnation', 'capacity_class', 'sequence', 'source')) and
            all(type(a[k]) is int and 0 < a[k] <= cbor.UINT64_MAX for k in
                ('incarnation', 'verifier_inc', 'sequence')) and
            (a['verifier_pid'], a['verifier_inc']) == (job['worker_pid'], job['worker_inc']) and
            cbor.encode(a['samples']) == cbor.encode(job['batch']['samples']) and
            a['batch_digest'] == job['batch']['batch_digest'] and
            type(a['input_tokens']) is int and a['input_tokens'] == job['batch']['rows']*4096 and
            type(a['mask']) is bytes and len(a['mask']) == a['input_tokens'] and set(a['mask']) <= {0, 1} and
            type(a['original_expiry_unix_ms']) is int and a['original_expiry_unix_ms'] == job['expiry_unix_ms'],
            D.REFUSED_BINDING)
        if 'native_training' in run:
            require(ids.is_cid(a['training_commitment_cid']),D.REFUSED_RECEIPT)
        numerical(a['before'])
        require(a['before']['format'] == (SPARK if a['capacity_class'] == 'spark-gb10-128' else MLX),
            D.REFUSED_PREDECESSOR)
        if chained:
            require(job['v'] == 3 and a['predecessor'] == job['predecessor'], D.REFUSED_PREDECESSOR)
        if not chained or a['sequence'] == 1:
            require(a['before']['steps'] == a['before']['productive_tokens'] == a['before']['microsteps'] == 0,
                D.REFUSED_PREDECESSOR)
        return a

    @classmethod
    def decode(cls, raw):
        require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        value = cbor.decode(raw)
        require(type(value) is dict and set(value) == {'request', 'assignment', 'authorization'} and
            all(type(x) is bytes and x for x in value.values()), D.REFUSED_BINDING)
        return cls(**value)


class NativeVerification:
    def __init__(self, authority):
        from mesh.control.services.native_execution import NativeGrantExecution
        require(type(authority.native_execution) is NativeGrantExecution, D.REFUSED_AUTH)
        self.a, self.execution, self.run = authority, authority.native_execution, authority.ro
        validate(self.run)

    @staticmethod
    def _request(raw):
        require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        body = cbor.decode(raw)
        require(type(body) is dict and set(body) == {'v', 'kind', *CONTEXT} and
            type(body['v']) is int and (body['v'],body['kind']) in ((1,KIND),(2,CHAIN_KIND)) and
            all(type(body[k]) is bytes and 0 < len(body[k]) <= S.CONTROL_BYTES for k in CONTEXT),
            D.REFUSED_BINDING)
        return body

    def _source(self, body, deadline, *, original_work=None):
        from mesh.runtime.native_replay_jobs import _qualify
        from mesh.runtime.fleet_native_registry import inventory
        from mesh.runtime.fleet_native_artifacts import validate_export, RECORD
        from mesh.runtime.fleet_formats.tensors import unpack
        from mesh.runtime.fleet_native_input import _operands
        budget = ReadBudget(deadline)
        budget.check()
        job = J.job(envelope.open_envelope(body['job'])['_body'], self.run)
        from mesh.control.native_predecessor import enabled, accepted
        chained = enabled(self.run)
        require(body == cbor.decode(request_bytes(self.run, body)), D.REFUSED_POLICY)
        if chained:
            require(job['v'] == 3, D.REFUSED_POLICY)
        else:
            require(job['v'] == 2 and job['sequence'] == job['batch']['batch_id'] == 1,
                D.REFUSED_PREDECESSOR, 'native WORK v1 requires its independently signed initial predecessor')
        require(self.a.clock() < job['expiry_unix_ms'] <= self.a.clock() +
            self.run['limits']['active_workflow_budget_ms'], D.REFUSED_DEADLINE)
        first = self.execution.reads._cut(binding=S.binding_of(self.run),
            participant_id=job['participant_id'], incarnation=job['incarnation'], deadline=deadline)
        second = CommittedReadCut(first.keeper, binding=first.binding,
            participant_id=job['worker_pid'], incarnation=job['worker_inc'],
            budget=budget, cache=first.cache, fetch=first._fetch)
        require(first.head_cid == second.head_cid and
            first._head['run_object_cid'] == job['run_object_cid'] == ids.cid(self.execution.owner_policy.signed) and
            all(S.RUN_OBJECTS.encode(c._run) == self.execution.raw for c in (first, second)),
            D.HEAD_BELOW_FLOOR)
        require(first.policy().raw == second.policy().raw and
            first.policy().value['run_status'] == 'TRAINING', D.REFUSED_POLICY)
        if original_work is None:
            from mesh.control.native_departure_policy import new_work
            new_work(self.run, first.policy().value, first.blob,
                ((job['participant_id'], job['incarnation']), (job['worker_pid'], job['worker_inc'])))
        mapping = cbor.decode(first.blob(self.run['cluster_map_cid']))
        require(all(r['cluster_id'] == self.a.store.cluster_id for r in mapping['routes']), D.RETRY_UNAVAILABLE)
        cert = certification(self.run, first.blob(self.run['recompute_policy']['certification_cid']))
        members, assessed, joins = [], [], []
        for cut, certificate in ((first, body['join_certificate']), (second, body['worker_join_certificate'])):
            member, row, assessment = _qualify(cut, certificate)
            require(member['status'] == 'live' and member['capacity_class'] == job['capacity_class'] ==
                cert['capacity_class'] and member['package_digest'] == job['package_digest'], D.REFUSED_PACKAGE)
            actual, home, records = self.execution._join(cut, self.a.store.revision())
            require(actual == certificate, D.REFUSED_RECEIPT)
            members.append(member); assessed.append((row, assessment)); joins.append((home, records))
        require(all(assessed[0][0].get(k) == assessed[1][0].get(k) for k in
            ('execution_recipe_id', 'microbatch_tokens', 'accumulation')), D.REFUSED_POLICY)
        require(envelope.verify(J.JOB, body['job'], members[0]['node_pubkey']).body == job,
            D.REFUSED_SIGNATURE)
        exports = inventory(first.blob(self.run['native_exports_cid']), self.run)['exports']
        from mesh.control.native_learner_roster import canonical_exports
        canonical = canonical_exports(self.run, exports, cert['capacity_class'])
        initial = cert['initial_states']
        require([{k:r[k] for k in ('participant_id', 'incarnation', 'source')} for r in initial] ==
            [dict(participant_id=e['participant_id'], incarnation=e['incarnation'], source=e['cid'])
                for e in canonical], D.REFUSED_POLICY,
            'canonical initial observations must exactly cover the signed initializer inventory')
        require(any((e['participant_id'], e['incarnation'], e['capacity_class'], e['cid']) ==
            (job['participant_id'], job['incarnation'], job['capacity_class'], job['source'])
            for e in exports) and dict(cid=job['source'], record=RECORD) in first._dependencies,
            D.REFUSED_RECEIPT)
        export = validate_export(unpack(first.blob(job['source'])), run=self.run,
            participant_id=job['participant_id'], incarnation=job['incarnation'], capacity_class=job['capacity_class'])
        require(export['descriptor'].get('kind') in
            (('spark-main-v1', 'spark-main-v2') if job['capacity_class'] == 'spark-gb10-128' else
             ('mlx-main-v1', 'mlx-main-v2')), D.REFUSED_POLICY,
            'numerical WORK cannot use a document-only source as a model initializer')
        secret = self.execution.selection_secret
        if callable(secret):secret = secret()
        require(type(secret) is bytes and len(secret) == 32 and
            ids.sha256(secret) == self.run['verification_policy']['selection_key_digest'], D.REFUSED_POLICY)
        # Select from signed identities BEFORE consulting their observed result.
        # Coordinates cannot be ground by changing seq, batch_id or a manifest.
        selection = cbor.encode(dict(binding=first.binding, participant_id=first.participant_id,
            incarnation=first.incarnation, source=job['source'], samples=job['batch']['samples']))
        eligible = [r for r in cert['workers'] if r['participant_id'] != job['participant_id']]
        require(bool(eligible), D.REFUSED_ROLE, 'canonical native replay needs a distinct trusted worker')
        index = int.from_bytes(hmac.digest(secret, selection, 'sha256'), 'big') % len(eligible)
        worker = eligible[index]
        require((job['worker_pid'], job['worker_inc'], job['package_digest']) ==
            (worker['participant_id'], worker['incarnation'], worker['package_digest']), D.REFUSED_ROLE)
        require(callable(self.execution.corpus_source), D.RETRY_UNAVAILABLE)
        def fetch(cid, count, *, deadline, cancel):
            return self.execution.corpus_source(cid, count, participant_id=first.participant_id,
                incarnation=first.incarnation, deadline=deadline, cancel=cancel)
        batch, documents, inputs = _operands(first, job['batch'],
            limits=SimpleNamespace(microbatch_tokens=assessed[0][0]['microbatch_tokens']),
            root=job['source'], export=export, fetch=fetch)
        require(callable(self.execution.replay_blob), D.RETRY_UNAVAILABLE)
        pieces = []
        for chunk in job['chunks']:
            budget.check()
            raw = self.execution.replay_blob(chunk['cid'])
            require(type(raw) is bytes and len(raw) == chunk['size'] and
                ids.cid(raw) == chunk['cid'], D.REFUSED_DIGEST)
            pieces.append(raw)
        manifest = J.manifest(b''.join(pieces), job)
        predecessor = accepted(first, job) if chained else None
        from mesh.runtime.fleet_native_recompute_factories import InputArtifacts
        from mesh.runtime.fleet_native_recompute_objects import original_parts
        # Authenticate the exact original constructor closure BEFORE issuing
        # work. This decoder reads metadata only and never imports a device.
        original_read = original_parts(manifest, export, first)
        if manifest['v'] == 3:
            from mesh.runtime.fleet_native_predecessor import accepted_parts
            original_read = accepted_parts(manifest, predecessor, first, original_read,
                                           physical=self.execution.replay_blob)
        if manifest.get('faa_updates'):
            from mesh.runtime.native_faa_replay_updates import accepted_parts as accepted_faa_parts
            accepted_faa_parts(manifest, first, fetch=self.execution.replay_blob, check_state=True)
        artifacts = InputArtifacts(manifest, original_read, budget.check)
        from mesh.runtime.fleet_native_recompute_source import assignment_for
        roster = assignment_for(first)
        if original_work is not None and 'native_departure' in self.run:
            from mesh.control.native_departure_policy import original_assignment
            require(assessed[0][1].owner_eligible is True, D.REFUSED_CAPACITY)
            original_assignment(self.a, original_work, request_bytes(self.run,body), manifest['assignment'], roster)
        else:
            require(assessed[0][1].owner_eligible is True and manifest['assignment'] == roster.to_bytes(),
                D.REFUSED_PREDECESSOR, 'canonical native replay must retain the original full owner assignment')
        owned = [first.ownership(block) for block in roster.blocks_for(first.participant_id, first.incarnation)]
        from mesh.runtime.fleet_formats.tensors import pack
        require(manifest['run'] == self.execution.raw and manifest['batch'] == pack(asdict(batch)) and
            manifest['documents'] == documents.to_bytes(), D.REFUSED_DIGEST)
        from mesh.control.native_replay_clock import verify
        for clock, rate in zip(manifest['clocks'], manifest['rates']):
            authenticated = verify(clock, first, participant_id=first.participant_id,
                incarnation=first.incarnation, source=job['source'], operation=job['sequence'],
                now_ms=self.a.clock())
            require(authenticated['clock'] == rate['clock'], D.REFUSED_DIGEST)
        from mesh.runtime import fleet_native_opening_numerical as opening
        first_head = None
        initial_row = next(r for r in initial if
                           (r['participant_id'], r['incarnation']) == (job['participant_id'], job['incarnation']))
        baseline = initial_row['observation']
        if predecessor is not None:
            from mesh.runtime.fleet_native_numerical import check_accumulation
            previous = predecessor['observed']
            check_accumulation(previous['before'], previous, artifacts.class_row)
            baseline = previous['after']
        anchors = ()
        from mesh.control.native_faa_paging import checkpoint_anchors
        if predecessor is not None and checkpoint_anchors(self.run):
            from mesh.runtime.native_faa_anchor_manifest import baseline as installed_basis
            baseline, anchors = installed_basis(first, predecessor, job, artifacts.predecessor[1])
        if predecessor is None and opening.enabled(self.run):
            first_head = opening.head(first, job['participant_id'], job['incarnation'])
            require(manifest['opening_head'] == first_head.raw, D.REFUSED_PREDECESSOR)
            baseline = opening.baseline(first, job, initial_row, first_head)
        source = SimpleNamespace(job=job, budget=budget, cuts=(first, second), assessed=assessed,
            joins=joins, batch=batch, inputs=inputs, members=members,
            owned=owned, predecessor=predecessor,
            baseline=baseline, opening_head=first_head, faa_anchors=anchors)
        from mesh.control.native_faa_paging import checkpoint_samples
        if checkpoint_samples(self.run):
            source.faa_operands = {field: manifest[field] for field in ('assignment', 'rates')}
        self._close(source)
        return source

    def _close(self, source):
        from mesh.runtime.native_replay_jobs import _close
        _close(source.budget, source.cuts, source.assessed)
        require(source.assessed[0][1].owner_eligible is True, D.REFUSED_CAPACITY)
        require(self.a.clock() < source.job['expiry_unix_ms'], D.REFUSED_DEADLINE)

    def _pin(self, tx, reads, source):
        from mesh.runtime.native_replay_jobs import _pin
        self.execution._head(tx, source.cuts[0], reads.revision)
        _pin(self.a.store, tx, reads.revision, source.cuts, source.assessed)
        from mesh.control.native_predecessor import pin
        pin(self.a, self.execution, tx, reads, source.predecessor)
        for record in source.faa_anchors:
            partition = S.Partition(self.run['run_id'], 'services')
            key = 'faa/'+record.value['name']
            physical, _ = self.a.store.get(partition.key(key), revision=reads.revision)
            require(physical is not None and physical.lease == 0 and physical.value == record.raw and
                    0 < physical.mod_revision <= record.proof.revision, D.REFUSED_PREDECESSOR)
            tx.compares.extend(T.Txn(partition).mod(key, physical.mod_revision).compares)
        if source.opening_head is not None:
            from mesh.runtime.fleet_native_opening_numerical import pin_head
            pin_head(self.a.store, tx, reads.revision, source.opening_head)
        for original in source.owned:
            home = S.Partition(self.run['run_id'], 'ownership', original.proof.partition)
            key = S.rest('own', original.value['block'])
            actual, _ = self.a.store.get(home.key(key), revision=reads.revision)
            require(actual is not None and actual.value == original.raw, D.REFUSED_PREDECESSOR)
            self.execution._pin(tx, {key:actual}, home)
        for cut, (home, joins) in zip(source.cuts, source.joins):
            current = self.a._auth(tx, reads, cut.participant_id, cut.incarnation)
            from mesh.control import native_member_projection
            native_member_projection.pin(self.a.store, tx, reads, cut, current, now_ms=self.a.clock())
            for key, expected in joins.items():
                actual, _ = self.a.store.get(home.key(key), revision=reads.revision)
                require(actual is not None and actual == expected, D.REFUSED_PREDECESSOR)
                self.execution._pin(tx, {key: actual}, home)
        first = source.cuts[0]
        # Pin the ORIGINAL physical issue/completion proof records, including
        # an archived receipt when the original native input reader used one.
        records = {}
        for sample in source.job['batch']['samples']:
            for record in first.terminal_work(sample['range_id'], [sample['part']]).records:
                matches = [(d, p, k) for (d, p, k), raw in first._rows.items()
                    if d == 'grants' and p == record.proof.partition and raw == record.raw]
                require(len(matches) == 1, D.REFUSED_RECEIPT)
                records[matches[0]] = record.raw
        for (domain, partition, key), raw in records.items():
            home = S.Partition(self.run['run_id'], domain, partition)
            actual, _ = self.a.store.get(home.key(key), revision=reads.revision)
            require(actual is not None and actual.value == raw, D.REFUSED_PREDECESSOR)
            self.execution._pin(tx, {key: actual}, home)
        if source.predecessor is not None and 'native_training' in self.run:
            # The two-grant chain adds both the predecessor and the productive
            # commitment. Recheck exact values at this CAS's original revision.
            # A positive MOD then guards those same bytes, including ABA.
            from mesh.runtime.native_training_reads import pin_checked_versions
            pin_checked_versions(self.a.store, tx, revision=reads.revision, budget=source.budget)

    def _keys(self, job):
        key = S.rest('native-verification-assignment', job['participant_id'], job['incarnation'], job['sequence'])
        return key, S.rest('native-verification-subject', job['participant_id'], job['incarnation']), \
            S.rest('native-verification-slot', job['worker_pid'], job['worker_inc'])

    def _external(self, tx, reads, source, body, *, completing):
        job = source.job
        home = S.Partition(self.run['run_id'], 'services')
        key = S.rest('native-replay-job', job['participant_id'], job['incarnation'], job['sequence'])
        result_key = S.rest('native-replay-observation', job['participant_id'], job['incarnation'], job['sequence'])
        q = T.q_key('native-replay-submit', job['participant_id'], job['incarnation'], job['sequence'])
        result_q = T.q_key('native-replay-result', job['participant_id'], job['incarnation'], job['sequence'])
        keys = [key, result_key, 'op/'+q] + (['op/'+result_q] if completing else [])
        # Read every physical guard at the SAME revision as G's transaction.
        records = T.Reads(home, reads.revision, {home.key(k):self.a.store.get(
            home.key(k), revision=reads.revision)[0] for k in keys})
        expected = cbor.encode({k:body[k] for k in CONTEXT})
        require(records.get(key) is not None and records.get(key).value == expected and
            records.get('op/'+q) is not None, D.REFUSED_RECEIPT)
        original = dict(kind='native-replay-submit', **{k:body[k] for k in CONTEXT})
        outcome = receipt(records.get('op/'+q), q, original, self.a.binding, key)
        require(outcome.ok, outcome.status)
        require(completing or records.get(result_key) is None, D.REFUSED_PREDECESSOR,
            'select canonical native work before observing its result')
        if completing:
            require(records.get(result_key) is not None, D.REFUSED_RECEIPT)
            original = dict(kind='native-replay-result', observation=records.get(result_key).value,
                **{k:body[k] for k in CONTEXT})
            outcome = receipt(records.get('op/'+result_q), result_q, original, self.a.binding, result_key)
            require(outcome.ok, outcome.status)
        self.execution._pin(tx, {k:records.get(k) for k in keys}, home)
        return records.get(result_key)

    def _work(self, request, key, outcome):
        require(outcome.ok, outcome.status, outcome.detail)
        row, _ = self.a.store.get(self.a.p.key(key))
        require(row is not None, D.UNKNOWN_COMMIT)
        value = cbor.decode(row.value)
        require(type(value) is dict and set(value) == {'request', 'assignment'} and
            value['request'] == request and type(value['assignment']) is bytes, D.PAYLOAD_FORK)
        return NativeVerificationWork(request, value['assignment'], S.OPERATION_RECEIPT.encode(outcome.receipt))

    def issue(self, request, *, deadline):
        body = self._request(request)
        job = J.job(envelope.open_envelope(body['job'])['_body'], self.run)
        key, subject, slot = self._keys(job)
        q = T.q_key('native-verification-issue', job['participant_id'], job['incarnation'], job['sequence'])
        payload = dict(request=request)
        # Original receipts remain readable after fencing/expiry. This path
        # creates no new work and cannot extend the retained original budget.
        saved, _ = self.a.store.get(self.a.p.key('op/'+q))
        if saved is not None:
            return self._work(request, key, receipt(saved, q, payload, self.a.binding, key))
        source = self._source(body, deadline)
        training = None
        if 'native_training' in self.run:
            from mesh.data.native_training import commitment_names,original_commitment
            ck,cq=commitment_names(job['participant_id'],job['incarnation'],job['sequence'])
            actual,_=self.a.store.get_many([self.a.p.key(k) for k in (ck,'op/'+cq)])
            training=original_commitment({k:actual[self.a.p.key(k)].value for k in (ck,'op/'+cq)
                if actual[self.a.p.key(k)] is not None},self.run,{k:body[k] for k in CONTEXT},source.members[0])
        from mesh.control.native_predecessor import enabled
        chained = enabled(self.run)
        from mesh.control.native_work_codec import encode as encode_assignment, enabled as compact_work
        assignment = encode_assignment(dict(v=2 if chained else 1, **S.binding_of(self.run), work_class='verification',
            **({'predecessor':job['predecessor']} if chained else {}),
            **({} if training is None else dict(training_commitment_cid=ids.cid(training['signed']))),
            request_digest=ids.sha256(request), job_cid=ids.cid(body['job']), source=job['source'],
            source_head_cid=source.cuts[0].head_cid, certification_cid=self.run['recompute_policy']['certification_cid'],
            participant_id=job['participant_id'], incarnation=job['incarnation'],
            verifier_pid=job['worker_pid'], verifier_inc=job['worker_inc'],
            capacity_class=job['capacity_class'], sequence=job['sequence'], samples=job['batch']['samples'],
            before=source.baseline,
            batch_digest=source.inputs['batch_digest'], input_tokens=source.inputs['input_tokens'],
            mask=source.inputs['mask'], original_expiry_unix_ms=job['expiry_unix_ms']), self.run)
        training_versions = {}
        def build(reads):
            tx = self.a._base(reads)
            self.execution.owner_policy.check(self.run, reads.get('policy'), source.cuts[0].blob)
            require(reads.get('policy').value == source.cuts[0].policy().raw, D.REFUSED_POLICY)
            self._pin(tx, reads, source)
            self._external(tx, reads, source, body, completing=False)
            if training is not None:
                for name,raw in training['rows'].items():
                    require(reads.get(name) is not None and reads.get(name).value==raw,D.REFUSED_RECEIPT)
                    version=reads.get(name).mod_revision
                    require(name not in training_versions or training_versions[name]==version,D.REFUSED_PREDECESSOR)
                    training_versions.setdefault(name,version)
                    tx.row(name,reads.get(name))
            require(all(reads.get(k) is None for k in (key, slot)), D.REFUSED_DUPLICATE)
            if source.predecessor is None:
                require(reads.get(subject) is None, D.REFUSED_DUPLICATE)
            else:
                expected = cbor.encode(dict(assignment_cid=ids.cid(source.predecessor['value']['assignment'])))
                require(reads.get(subject) is not None and reads.get(subject).value == expected,
                    D.REFUSED_PREDECESSOR)
            counts = reads.decoded(ACCOUNTING, S.VERIFICATION_ACCOUNTING)
            require(counts is not None, D.REFUSED_PREDECESSOR, 'native verification requires original genesis accounting')
            counts.update(term=counts['term']+1, issued_grants=counts['issued_grants']+1,
                issued_tokens=counts['issued_tokens']+source.inputs['input_tokens'])
            tx.row(ACCOUNTING, reads.get(ACCOUNTING)).put(ACCOUNTING, S.VERIFICATION_ACCOUNTING.encode(counts))
            for k in (key, slot):tx.absent(k)
            tx.row(subject, reads.get(subject))
            tx.put(key, cbor.encode(dict(request=request, assignment=assignment)))
            tx.put(subject, cbor.encode(dict(assignment_cid=ids.cid(assignment))))
            tx.put(slot, cbor.encode(dict(assignment_cid=ids.cid(assignment))))
            self.a._replay(tx, reads, job['participant_id'], job['incarnation'], slots=1)
            original_receipt = tx.receipt(q, T.payload_hash(payload), 'OK', self.a.binding)
            if compact_work(self.run):
                # Bound the actual complete reply BEFORE the original G CAS.
                # An oversized packet must not leave an unusable assignment,
                # recipient slot or charge behind. Old v1/v2 stay unchanged.
                packet = NativeVerificationWork(request, assignment, S.OPERATION_RECEIPT.encode(original_receipt))
                require(len(cbor.encode(dict(v=1, work=packet.encode()))) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
            self._close(source)
            # Identical predicates retain every original conjunct, without
            # charging duplicates of shared issuer/CRL/policy rows twice.
            tx.compares[:] = list(dict.fromkeys(tx.compares))
            return tx
        with self.a.deadline(deadline):
            outcome = self.a._commit(q, payload, [key, subject, slot, ACCOUNTING,
                *([] if training is None else training['rows']),
                *self.a._auth_keys(job['participant_id'], job['incarnation']),
                *self.a._auth_keys(job['worker_pid'], job['worker_inc']),
                S.rest('replay', 'index', self.a.scope(job['participant_id'], job['incarnation']))], build)
        return self._work(request, key, outcome)

    def lookup(self, request):
        """Read only the original G assignment; never issue on recipient demand."""
        body = self._request(request)
        job = J.job(envelope.open_envelope(body['job'])['_body'], self.run)
        key, _, _ = self._keys(job)
        q = T.q_key('native-verification-issue', job['participant_id'], job['incarnation'], job['sequence'])
        saved, _ = self.a.store.get(self.a.p.key('op/'+q))
        require(saved is not None, D.RETRY_UNAVAILABLE, 'original native G selection is not committed')
        return self._work(request, key, receipt(saved, q, dict(request=request), self.a.binding, key))

    def complete(self, work, result, *, deadline):
        require(type(work) is NativeVerificationWork and type(result) is bytes and
            0 < len(result) <= 4096, D.REFUSED_BINDING)
        body = self._request(work.request)
        job = J.job(envelope.open_envelope(body['job'])['_body'], self.run)
        key, subject, slot = self._keys(job)
        result_key = S.rest('native-verification-result', job['participant_id'], job['incarnation'], job['sequence'])
        q = T.q_key('native-verification-complete', job['participant_id'], job['incarnation'], job['sequence'])
        payload = dict(work=work.encode(), result=result)
        saved, _ = self.a.store.get(self.a.p.key('op/'+q))
        if saved is not None:return receipt(saved, q, payload, self.a.binding, result_key)
        recorded, _ = self.a.store.get(self.a.p.key(key))
        require(recorded is not None and recorded.value ==
            cbor.encode(dict(request=work.request, assignment=work.assignment)), D.REFUSED_RECEIPT)
        source = self._source(body, deadline, original_work=work)
        assignment = work.validate(self.run)
        require(assignment['request_digest'] == ids.sha256(work.request) and
            assignment['job_cid'] == ids.cid(body['job']) and
            assignment['before'] == source.baseline and
            assignment['mask'] == source.inputs['mask'] and
            assignment['batch_digest'] == source.inputs['batch_digest'], D.REFUSED_DIGEST)
        observed = envelope.verify(J.OBSERVATION, result, source.members[1]['node_pubkey']).body
        J.observation(observed, body['job'])
        require(observed['batch_digest'] == assignment['batch_digest'] and
            observed['actual_tokens'] == sum(assignment['mask']) and
            observed['before'] == source.baseline, D.REFUSED_DIGEST,
            'canonical native result differs from its independently accepted predecessor')
        from mesh.runtime.fleet_native_numerical import check_accumulation
        check_accumulation(source.baseline, observed, source.assessed[0][0])
        issue_q = T.q_key('native-verification-issue', job['participant_id'], job['incarnation'], job['sequence'])
        def build(reads):
            tx = self.a._base(reads)
            self.execution.owner_policy.check(self.run, reads.get('policy'), source.cuts[0].blob)
            require(reads.get('policy').value == source.cuts[0].policy().raw, D.REFUSED_POLICY)
            self._pin(tx, reads, source)
            original_result = self._external(tx, reads, source, body, completing=True)
            require(original_result is not None and original_result.value == result, D.REFUSED_RECEIPT)
            require(reads.get(key) is not None and reads.get(key).value ==
                cbor.encode(dict(request=work.request, assignment=work.assignment)) and
                reads.get('op/'+issue_q) is not None and
                reads.get('op/'+issue_q).value == work.authorization, D.REFUSED_RECEIPT)
            original = receipt(reads.get('op/'+issue_q), issue_q,
                dict(request=work.request), self.a.binding, key)
            require(original.ok, original.status)
            identity = cbor.encode(dict(assignment_cid=ids.cid(work.assignment)))
            require(reads.get(subject) is not None and reads.get(subject).value == identity and
                reads.get(slot) is not None and reads.get(slot).value == identity and
                reads.get(result_key) is None, D.REFUSED_PREDECESSOR)
            counts = reads.decoded(ACCOUNTING, S.VERIFICATION_ACCOUNTING)
            require(counts is not None, D.REFUSED_PREDECESSOR)
            counts.update(term=counts['term']+1, completed_grants=counts['completed_grants']+1,
                completed_tokens=counts['completed_tokens']+assignment['input_tokens'])
            for k in (key, subject, slot, result_key, 'op/'+issue_q, ACCOUNTING):tx.row(k, reads.get(k))
            tx.put(ACCOUNTING, S.VERIFICATION_ACCOUNTING.encode(counts))
            tx.put(result_key, cbor.encode(dict(v=1, **S.binding_of(self.run),
                assignment=work.assignment, authorization=work.authorization, observation=result)))
            tx.delete(slot).receipt(q, T.payload_hash(payload), 'OK', self.a.binding)
            self._close(source)
            tx.compares[:] = list(dict.fromkeys(tx.compares))
            return tx
        with self.a.deadline(deadline):
            return self.a._commit(q, payload, [key, subject, slot, result_key, 'op/'+issue_q, ACCOUNTING,
                *self.a._auth_keys(job['participant_id'], job['incarnation']),
                *self.a._auth_keys(job['worker_pid'], job['worker_inc'])], build)
