"""Explicit signed test execution, separate from hardware class qualification.

The containing RunObject's certified signer authorizes the exact node-signed
benchmark for this one tiny CPU/sim run. G still compares its live imported
member/session/floors/fence, policy, quota, reservations and original receipt in
the same CAS. No integer callback, hardware eligibility or new election is used.
"""
from mesh.control import members as M, schema as S
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_CAPACITY, detail='authenticated CPU test execution unavailable'):
    if not ok:
        raise DynError(status, detail)


class CpuExecution:
    def __init__(self, run_object, *, owner_policy, read_blob, manifest=None, member_table=None):
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        from mesh.runtime.fleet_cpu_state import seal
        from ops.fleet.artifacts.v2 import require_trainer_seal
        S.RUN_OBJECT_V2.validate(run_object)
        require('cpu_execution' in run_object)
        seal(run_object)
        recipe_raw = read_blob(run_object['model']['recipe_cid'])
        require(type(recipe_raw) is bytes and ids.cid(recipe_raw) == run_object['model']['recipe_cid'],
                D.REFUSED_DIGEST)
        recipe = S.validate_cpu_recipe(S.CPU_RECIPES.decode(recipe_raw), run_object=run_object)
        require_trainer_seal(recipe)
        self.raw = S.RUN_OBJECTS.encode(run_object)
        require(type(owner_policy) is OwnerPolicy and owner_policy.raw == self.raw, D.REFUSED_POLICY)
        self.owner_policy = owner_policy
        self.read_blob = read_blob
        self.recipe_raw = recipe_raw
        self.manifest, self.member_table = manifest, member_table
        if self.supports_work:
            from mesh.data.tiles import CorpusManifest, CorpusMemberTable
            require(type(manifest) is CorpusManifest and type(member_table) is CorpusMemberTable)
            control = envelope.open_envelope(owner_policy.signed)['signer_key_id']
            require(manifest.signer_key_id == member_table.signer_key_id == control
                and manifest.cid == run_object['corpus_manifest_cid'], D.REFUSED_SIGNATURE)
            member_table.bind(manifest, run_object, seq_len=8)
            # This explicitly versioned verifier supports the original tiny
            # one-document recipe. Other corpora require their own verifier;
            # never flatten their document boundaries into a seven-token mask.
            require(len(manifest.body['tiles']) == len(member_table.body['members']) == 1
                and manifest.body['tiles'][0]['token_count'] == 8
                and manifest.body['tiles'][0]['part_tokens'] == [8]
                and member_table.body['members'][0]['n_tokens'] == 8)

    @property
    def supports_work(self):
        p = S.RUN_OBJECTS.decode(self.raw)['cpu_execution']
        return p['v'] == 2 and p['work_verifier'] == 'bit-exact-cpu-replay-v1'

    @staticmethod
    def keys(pid, inc):
        return [S.rest('src', 'member', pid), S.rest('source', 'member', pid),
                S.rest('cpu-budget', pid, inc)]

    def resolve(self, tx, reads, run_object, pid, inc, *, now_ms, issuing=True):
        require(S.RUN_OBJECTS.encode(run_object) == self.raw, D.REFUSED_POLICY)
        policy = self.owner_policy.check(run_object, reads.get('policy'), self.read_blob)
        require(policy is not None and policy['v'] == 2
            and policy['run_object_digest'] == ids.sha256(self.raw)
            and policy.get('cpu_execution') == run_object['cpu_execution'], D.REFUSED_POLICY)
        row = next((row for row in run_object['cpu_execution']['subjects']
                    if row['participant_id'] == pid), None)
        require(row is not None, D.REFUSED_ROLE)
        measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify(
            'cpu-execution-measurement', row['measurement'], row['node_pubkey']).body_bytes)
        require(measurement['incarnation'] == inc, D.WRONG_INCARNATION)
        require(measurement['not_before_unix_ms'] <= now_ms < measurement['expiry_unix_ms'],
                D.REFUSED_DEADLINE)
        sk, ck, bk = self.keys(pid, inc)
        source = reads.decoded(sk, M.SOURCE_MEMBER)
        cursor = reads.decoded(ck, M.PROJECTION_CURSOR)
        pt = reads.decoded(S.rest('pterm', pid), M.PARTICIPANT_TERM)
        require(source is not None and cursor is not None and pt is not None, D.REFUSED_AUTH)
        require((source['participant_id'], source['incarnation'], source['status'], source['role'], source['effect_scope'])
            == (pid, inc, 'live', 'trainer', 'participant')
            and cursor['source_lineage'] == run_object['lineage_id']
            and cursor['source_partition'] == '0'
            and cursor['source_generation'] == source['source_generation']
            and source['source_generation'] == pt['source_generation'] >= cursor['floor_generation']
            and source['source_revision'] == pt['source_revision'] == cursor['source_revision']
            and source['source_digest'] == pt['source_digest'] == cursor['source_digest']
            and source['participant_term'] == pt['participant_term']
            and source['fresh_until'] > now_ms, D.REFUSED_AUTH)
        member_raw = self.read_blob(ids.CID_PREFIX + source['source_digest'])
        require(type(member_raw) is bytes and ids.sha256(member_raw) == source['source_digest'],
                D.REFUSED_DIGEST)
        member = M.PARTICIPANT_RECORD.decode(member_raw)
        require((member['participant_id'], member['node_pubkey'], member['incarnation'], member['term'],
                 member['status'], member['capacity_class'], member['package_digest'], member['owner_eligibility']) ==
                (pid, row['node_pubkey'], inc, source['participant_term'], 'live',
                 measurement['capacity_class'], measurement['package_digest'], False), D.REFUSED_BINDING)
        require(measurement['package_digest'] not in policy['packages_revoked']
            and any(p['digest'] == measurement['package_digest'] and p['valid_from_token'] == 0
                    for p in policy['packages']), D.REFUSED_PACKAGE)
        tx.row(sk, reads.get(sk)).row(ck, reads.get(ck))
        budget = reads.decoded(bk, S.CPU_EXECUTION_BUDGET)
        if budget is not None:
            require(S.binding_of(budget) == S.binding_of(run_object)
                and (budget['participant_id'], budget['incarnation'], budget['measurement_digest']) ==
                    (pid, inc, ids.sha256(row['measurement'])), D.REFUSED_BINDING)
        # Quota and existing participant/range indices reserve the outstanding
        # bytes/tokens. The signed lifetime cap includes abandoned reservations.
        used = 0 if budget is None else budget['issued_tokens']
        cap = S.cpu_lifetime_tokens(run_object)
        require(used < cap if issuing else budget is not None and 0 < used <= cap)
        tx.row(bk, reads.get(bk))
        rate = measurement['productive_tokens'] * 1_000_000_000 // measurement['elapsed_ns']
        require(rate > 0)
        return rate, min(row['grant_token_cap'], cap-used), (bk, budget, ids.sha256(row['measurement']))

    @staticmethod
    def work_keys(pid, inc, range_id):
        return [S.rest('cpu-progress', pid, inc), S.rest('cpu-work', range_id), S.rest('cpu-work-observation',range_id)]

    def work_report(self, run_object, pid, signed_report):
        subject = next((s for s in run_object['cpu_execution']['subjects'] if s['participant_id'] == pid), None)
        require(subject is not None, D.REFUSED_ROLE)
        return S.validate_cpu_work_report(run_object, S.CPU_WORK_REPORTS.decode(
            envelope.verify('cpu-work-report', signed_report, subject['node_pubkey']).body_bytes))

    def complete(self, tx, reads, run_object, pid, inc, grant, signed_report, *, clock):
        """Verify real work with the explicitly certified CPU canonical replay.

        Every tensor, AdamW moment/step, anchor, RNG and numerical counter is
        represented in the existing checkpoint encoding. Only elapsed wall
        time is excluded from this deterministic comparison. It remains in the
        received full-state installation format. No tolerance authorizes work.
        """
        import struct
        from mesh.data.fleet_stream import TokenBatch
        from mesh.data.grants import RANGE
        from mesh.participant.backends.cpu import CpuEmbedding
        require(self.supports_work)
        subject = next(s for s in run_object['cpu_execution']['subjects'] if s['participant_id'] == pid)
        report = self.work_report(run_object, pid, signed_report)
        require(S.binding_of(report) == S.binding_of(run_object)
            and (report['participant_id'], report['incarnation'], report['range_id'], report['part']) ==
                (pid, inc, grant['range_id'], 0)
            and report['recipe_cid'] == run_object['model']['recipe_cid'], D.REFUSED_BINDING)
        measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.open_envelope(subject['measurement'])['body'])
        require(report['package_digest'] == measurement['package_digest'], D.REFUSED_PACKAGE)
        require(clock() < report['original_deadline_unix_ms'] <= measurement['expiry_unix_ms'], D.REFUSED_DEADLINE)
        require((grant['participant_id'], grant['incarnation'], grant['token_count'], grant['part_count'],
                 grant['remaining_tokens']) == (pid, inc, 8, 1, 8), D.REFUSED_BINDING)
        parts = self.manifest.parts(grant['visit_interval'])
        require(len(parts) == 1 and parts[0]['tokens'] == 8 and parts[0]['tile_part'] == 0, D.REFUSED_BINDING)
        tile = self.manifest.tile(parts[0]['tile_index'])
        raw = self.read_blob(tile['cid'])
        require(type(raw) is bytes and len(raw) == 32 and ids.cid(raw) == tile['cid'], D.REFUSED_DIGEST)
        tokens = struct.unpack('<8I', raw)
        batch = TokenBatch(1, raw, struct.pack('<8I', *(tokens[1:]+(0,))), bytes([1]*7+[0]),
            1, 8, 8, 7, 8, ((grant['range_id'], 0, 8, 1),), 'o200k-d1', 201216)
        pk, wk, observation_key = self.work_keys(pid, inc, grant['range_id'])
        prior = reads.decoded(pk, S.CPU_WORK_PROGRESS)
        require(report['capture_seq'] == (1 if prior is None else prior['capture_seq']+1), D.REFUSED_PREDECESSOR)
        if prior is not None:
            require(S.binding_of(prior) == S.binding_of(run_object)
                and (prior['participant_id'], prior['incarnation'], prior['state_digest']) ==
                    (pid, inc, report['before_digest']), D.REFUSED_DIGEST)
        require(reads.get(wk) is None, D.REFUSED_DUPLICATE)
        canonical = CpuEmbedding(run_object, recipe_raw=self.recipe_raw)
        if report['v'] in (3, 4):
            from mesh.runtime import cpu_lifecycle as L,indexer_faa,router_faa
            from mesh.runtime.cpu_faa_capture import CpuFaaCapture
            states = {name:kernel.decode_state(L.faa_seed(run_object,name,self.read_blob))
                for name,kernel in (('indexer',indexer_faa),('router',router_faa))}
            canonical.faa_capture = CpuFaaCapture(canonical,states)
        for _ in range(report['capture_seq']):
            before = canonical.work_digest()
            measured = canonical.step(batch)
        after = canonical.work_digest()
        from mesh.wire import cbor
        require((before, after, cbor.f64be(measured.loss)) ==
                (report['before_digest'], report['after_digest'], report['loss']), D.REFUSED_DIGEST,
                'CPU full numerical state differs from canonical optimizer replay')
        if report['v'] in (3, 4):
            require(canonical.faa_capture.rows[-1] == report['faa_step'],D.REFUSED_DIGEST,
                'CPU auxiliary backward differs from original input/mask/base/codec replay')
        version = 3 if report['capture_seq'] == 4 else 2
        result = dict(v=version, **S.binding_of(run_object), participant_id=pid, incarnation=inc,
            range_id=grant['range_id'], capture_seq=report['capture_seq'], report=signed_report,
            report_digest=ids.sha256(signed_report), grant_bytes=RANGE.encode(grant),
            before_digest=before, after_digest=after, loss=report['loss'], input_tokens=8, productive_unmasked_tokens=7)
        progress = dict(v=version, **S.binding_of(run_object), participant_id=pid, incarnation=inc,
            term=report['capture_seq'], capture_seq=report['capture_seq'], range_id=grant['range_id'],
            state_digest=after, input_tokens=8*report['capture_seq'], productive_unmasked_tokens=7*report['capture_seq'])
        tx.row(pk, reads.get(pk)).absent(wk).put(wk, S.CPU_WORK_RESULT.encode(result))
        tx.put(pk, S.CPU_WORK_PROGRESS.encode(progress))
        # G observes its own actual completion time in this SAME Complete CAS.
        # A trainer deadline, a later head time, or elapsed probation cannot
        # assign earlier work to a post-probation window.
        source = reads.decoded(S.rest('src','member',pid),M.SOURCE_MEMBER)
        member_raw = self.read_blob(ids.CID_PREFIX+source['source_digest'])
        require(type(member_raw) is bytes and ids.sha256(member_raw) == source['source_digest'],D.REFUSED_DIGEST)
        member = M.PARTICIPANT_RECORD.decode(member_raw)
        require((member['participant_id'],member['incarnation'],member['term']) ==
            (pid,inc,source['participant_term']),D.REFUSED_BINDING)
        completed_ms = clock()
        require(completed_ms < report['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        observed = dict(v=version,**S.binding_of(run_object),participant_id=pid,incarnation=inc,
            participant_term=member['term'],range_id=grant['range_id'],capture_seq=report['capture_seq'],
            result_cid=ids.cid(S.CPU_WORK_RESULT.encode(result)),member=member_raw,
            admitted_unix_ms=member['admitted_unix_ms'],completed_unix_ms=completed_ms)
        tx.absent(observation_key).put(observation_key,S.CPU_WORK_OBSERVATION.encode(observed))

    @staticmethod
    def reserve(tx, run_object, pid, inc, reservation, tokens):
        key, old, digest = reservation
        used = 0 if old is None else old['issued_tokens']
        require(type(tokens) is int and tokens == 8 and used+tokens <= S.cpu_lifetime_tokens(run_object))
        value = dict(v=3 if used+tokens == 32 else 2, **S.binding_of(run_object), participant_id=pid, incarnation=inc,
            term=1 if old is None else M.successor(old['term']), issued_tokens=used+tokens,
            measurement_digest=digest)
        tx.put(key, S.CPU_EXECUTION_BUDGET.encode(value))
