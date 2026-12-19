"""Original elected G accepts complete bytes matching its canonical result.

This receipt retains numerical checkpoint evidence only. It is not two-copy
durability, a productive grant, E/F/FAA, next-work or installation authority.
"""
from mesh.control import schema as S, txn as T
from mesh.control import native_replay_job as J
from mesh.control.native_checkpoint_policy import validate
from mesh.data.native_verification import NativeVerification, NativeVerificationWork, receipt
from mesh.runtime.fleet_native_checkpoint import CheckpointPublication
from mesh.runtime.fleet_formats.tensors import unpacking_scope
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def identity(work, result, manifest_cid, run, *, manifest_locator=None):
    require(type(work) is NativeVerificationWork and type(result) is bytes and
        0 < len(result) <= 4096 and ids.is_cid(manifest_cid), D.REFUSED_BINDING)
    assignment = work.validate(run)
    pid, inc, seq = (assignment[k] for k in ('participant_id', 'incarnation', 'sequence'))
    payload = dict(work=work.encode(), result=result, manifest_cid=manifest_cid)
    from mesh.control.native_checkpoint_source import enabled, locator
    if enabled(run):
        require(locator(manifest_locator)['cid'] == manifest_cid, D.REFUSED_BINDING)
        payload['manifest_locator'] = manifest_locator
    else:
        require(manifest_locator is None, D.REFUSED_POLICY)
    return S.rest('native-canonical-checkpoint', pid, inc, seq), T.q_key('native-checkpoint', pid, inc, seq), payload


class NativeCanonicalCheckpoint:
    def __init__(self, authority):
        validate(authority.ro)
        self.verifier = NativeVerification(authority)
        self.a, self.run = authority, authority.ro

    @unpacking_scope()
    def publish(self, work, result, manifest_cid, read, *, deadline, manifest_locator=None):
        key, q, payload = identity(work, result, manifest_cid, self.run, manifest_locator=manifest_locator)
        saved, _ = self.a.store.get(self.a.p.key('op/'+q))
        if saved is not None:return receipt(saved, q, payload, self.a.binding, key)
        verifier = self.verifier
        body = verifier._request(work.request)
        # The already-issued G work pins the original manifest and roster.
        # A later accepted publication revision can carry those same 128
        # owner rows. Check publication eligibility on that same live cut.
        source = verifier._source(body, deadline, original_work=work)
        from mesh.control.native_departure_policy import new_work
        job = source.job
        new_work(self.run, source.cuts[0].policy().value, source.cuts[0].blob,
            ((job['participant_id'], job['incarnation']), (job['worker_pid'], job['worker_inc'])))
        assignment = work.validate(self.run)
        require(assignment['before'] == source.baseline and
            assignment['batch_digest'] == source.inputs['batch_digest'] and
            assignment['mask'] == source.inputs['mask'], D.REFUSED_DIGEST)
        observed = J.observation(envelope.verify(J.OBSERVATION, result,
            source.members[1]['node_pubkey']).body, body['job'])
        require(observed['before'] == assignment['before'] and
            observed['batch_digest'] == assignment['batch_digest'] and
            observed['actual_tokens'] == sum(assignment['mask']), D.REFUSED_DIGEST)
        from mesh.runtime.fleet_native_numerical import check_accumulation
        check_accumulation(assignment['before'], observed, source.assessed[0][0])
        source.budget.check()
        raw = read(manifest_cid)
        require(type(raw) is bytes and ids.cid(raw) == manifest_cid, D.REFUSED_DIGEST)
        if manifest_locator is not None:
            from mesh.control.native_checkpoint_source import verify_manifest
            verify_manifest(manifest_locator, raw)
        publication = CheckpointPublication(raw, self.run, read, boundary=source.budget.check)
        if publication.value['v'] == 2:
            from mesh.runtime.fleet_native_checkpoint import sample_source
            from mesh.runtime.fleet_native_faa_packet import update_coordinates
            from mesh.runtime.fleet_formats.tensors import pack
            expected = update_coordinates(source.faa_operands, job, observed, self.run)
            require(pack(publication.value['coordinates']) == pack(expected), D.REFUSED_DIGEST,
                    'FAA update coordinates differ from original G assignment or schedule')
            require(publication.value['samples'] == sample_source(job['batch']['batch_id'],
                    observed['actual_tokens'], observed['samples_cid']), D.REFUSED_DIGEST,
                    'FAA sample closure differs from the independently signed observation')
        reference = publication.validate(observed['after'])
        from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
        from mesh.runtime.fleet_formats.tensors import unpack
        view = CheckpointReadback(self.run, publication.read, boundary=source.budget.check)
        if assignment['capacity_class'] == 'spark-gb10-128':
            context = unpack(view.spark_bundle(reference, boundary=source.budget.check).manifest)['context']
            require(context['execution_recipe_id'] == source.assessed[0][0]['execution_recipe_id'], D.REFUSED_POLICY)
        else:
            from mesh.runtime.fleet_native_initial import payload as original_payload
            cut = source.cuts[0]
            export = unpack(cut.blob(source.job['source']))
            received = original_payload(export, export['descriptor']['export'], cut.blob)['descriptor']
            # Reuse the exact header from THIS complete checked closure. The
            # source comparison below is unchanged; re-decoding its entire
            # large record index would spend the original RPC budget twice.
            header = publication.mlx_header
            require(header['authority'] == received['authority'] and header['recipe'] == received['recipe'] and
                header['accumulation']['count'] == received['accumulation'], D.REFUSED_POLICY)
        pid, inc, seq = (assignment[k] for k in ('participant_id', 'incarnation', 'sequence'))
        issue = T.q_key('native-verification-issue', pid, inc, seq)
        completed = T.q_key('native-verification-complete', pid, inc, seq)
        assigned, _, _ = verifier._keys(source.job)
        result_key = S.rest('native-verification-result', pid, inc, seq)
        expected_result = cbor.encode(dict(v=1, **S.binding_of(self.run), assignment=work.assignment,
            authorization=work.authorization, observation=result))
        value = cbor.encode(dict(v=1, **S.binding_of(self.run), assignment=work.assignment,
            authorization=work.authorization, observation=result, manifest_cid=manifest_cid,
            checkpoint=reference))
        if manifest_locator is not None:
            value = cbor.encode(dict(cbor.decode(value), v=2, request=work.request,
                manifest_locator=manifest_locator))
            if 'native_training' in self.run:
                from mesh.control.native_training_policy import validate as training_policy
                training_policy(self.run)
                # G's original completion time, captured before this original
                # CAS; a later training attestation cannot move old work into
                # a new probation window.
                completed_ms = self.a.clock()
                require(completed_ms < source.job['expiry_unix_ms'], D.REFUSED_DEADLINE)
                value = cbor.encode(dict(cbor.decode(value), v=3, completed_unix_ms=completed_ms))
            from mesh.control.native_checkpoint_source import record
            record(value, self.run, participant_id=pid, incarnation=inc, sequence=seq)
        def build(reads):
            tx = self.a._base(reads)
            verifier.execution.owner_policy.check(self.run, reads.get('policy'), source.cuts[0].blob)
            require(reads.get('policy').value == source.cuts[0].policy().raw, D.REFUSED_POLICY)
            verifier._pin(tx, reads, source)
            external = verifier._external(tx, reads, source, body, completing=True)
            require(external is not None and external.value == result and
                reads.get(assigned) is not None and reads.get(assigned).value ==
                    cbor.encode(dict(request=work.request, assignment=work.assignment)) and
                reads.get('op/'+issue) is not None and reads.get('op/'+issue).value == work.authorization and
                reads.get(result_key) is not None and reads.get(result_key).value == expected_result,
                D.REFUSED_RECEIPT)
            issued = receipt(reads.get('op/'+issue), issue, dict(request=work.request), self.a.binding, assigned)
            finished = receipt(reads.get('op/'+completed), completed,
                dict(work=work.encode(), result=result), self.a.binding, result_key)
            require(issued.ok and finished.ok, D.REFUSED_RECEIPT)
            for name in (assigned, result_key, 'op/'+issue, 'op/'+completed):tx.row(name, reads.get(name))
            tx.absent(key).put(key, value).receipt(q, T.payload_hash(payload), 'OK', self.a.binding)
            verifier._close(source)
            tx.compares[:] = list(dict.fromkeys(tx.compares))
            return tx
        with self.a.deadline(deadline):
            return self.a._commit(q, payload, [key, assigned, result_key, 'op/'+issue, 'op/'+completed,
                *self.a._auth_keys(pid, inc),
                *self.a._auth_keys(assignment['verifier_pid'], assignment['verifier_inc'])], build)
