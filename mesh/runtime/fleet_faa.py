"""FAA consumers of reviewed work, full-state proof and async set bundles.

No numerical encoder, work issuer, election or writer lives here. Services
supplies authenticated source cuts; N invokes these conjuncts in its original
transaction. The trainer receives exact bytes through the sole shared Get.
"""
from dataclasses import dataclass
import logging
import time

from mesh.control import schema as S, txn as T
from mesh.control.client import Row
from mesh.identity.signing import AuthContext
from mesh.data.work_proof import ProductiveWorkChecks
from mesh.runtime.fleet_proofs import FaaSnapshot
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status, detail):
    if not ok:
        raise DynError(status, detail)


@dataclass(frozen=True)
class FaaOriginalOperation:
    """Supervisor journal value; callers persist before the first RPC send.

    Retrying a lost outcome cannot change version/cohort/proposal, re-sign,
    refresh the budget or fetch latest. Journal persistence belongs to the
    participant, which owns the signing key and restart lifecycle.
    """
    body: bytes
    signed_rpc_auth: bytes
    deadline: float

    def __post_init__(self):
        S.FAA_SUBMIT.decode(self.body)
        require(type(self.signed_rpc_auth) is bytes and bool(self.signed_rpc_auth)
                and type(self.deadline) in (int, float) and self.deadline < float('inf'),
                D.RECORD_REJECTED, 'original FAA authentication/budget required')

    def retry(self, *, body, signed_rpc_auth, deadline):
        require((body, signed_rpc_auth) == (self.body, self.signed_rpc_auth),
                D.PAYLOAD_FORK, 'FAA retry changed original identity or signature')
        require(deadline == self.deadline and time.monotonic() < self.deadline,
                D.REFUSED_DEADLINE, 'FAA retry changed or exhausted original deadline')
        return self


def admission_record(binding, request):
    """The immutable T24 admission whose digest the terminal aggregate retains."""
    return dict(v=2, **binding, term=1, name=request['name'],
            contributor_pid=request['participant_id'], contributor_inc=request['incarnation'],
            **{k: request[k] for k in ('seq', 'base_version', 'round', 'packet_cid', 'packet_digest',
                'actual_tokens', 'grant_context', 'rng_context', 'work_cid', 'work_digest')})


def conjoin_candidate(tx, reads, *, run_object, name, record, raw, accepted,
                      requests, work_checks, proof, verifier_digest, aggregation_key=None, screened=None):
    """N T-25 conjunct; every source is compared in the original transaction.

    record/raw/accepted are the original authority's actual proposed output,
    not values obtained from the proof. requests retain exact original T-24
    inputs for included admissions (including terminal zero-weight entries).
    Qualified execution authenticators bind screened arithmetic to these bytes.
    The CPU producer stages its full screened set in that same transaction.
    """
    from mesh.runtime.cpu_faa_seeds import CpuSeedGuard
    from mesh.runtime.cpu_faa_round import CpuFaaRoundGuard
    from mesh.runtime.native_faa_canonical import NativeV1SeedGuard
    cpu_seed = type(proof) in (CpuSeedGuard, NativeV1SeedGuard)
    cpu_round = type(proof) is CpuFaaRoundGuard
    require(type(proof) in (T.CandidateGuard,CpuSeedGuard,CpuFaaRoundGuard,NativeV1SeedGuard) and type(work_checks) is ProductiveWorkChecks,
            D.REFUSED_RECEIPT, 'full FAA proof and real productive G consumer required')
    record = S.FAA_RECORD_V2.validate(record)
    require(not cpu_round or (record['version'],record.get('base'),record['term']) == (1,0,2),
            D.REFUSED_PREDECESSOR, 'CPU round guard cannot authorize another version')
    require(not cpu_round or 'async_policy' in run_object,D.REFUSED_POLICY,
            'productive CPU FAA requires the sealed async admission policy')
    require(not cpu_seed or (record['version'],record['term']) == (0,1),
            D.REFUSED_PREDECESSOR, 'CPU seed guard cannot authorize productive work')
    require(S.binding_of(record) == S.binding_of(run_object) and record['name'] == name
            and record['settlement'] == 'canonical', D.REFUSED_BINDING, 'FAA proposed record differs')
    measured = FaaSnapshot(name, raw)
    require(measured.version == record['version'] and ids.cid(raw) == record['state_cid']
            and ids.sha256(raw) == record['state_digest'], D.REFUSED_DIGEST, 'FAA measured state differs')
    require(type(requests) is tuple and all(type(r) is bytes for r in requests),
            D.RECORD_REJECTED, 'original FAA requests required')
    originals = tuple(S.FAA_SUBMIT.decode(raw_request) for raw_request in requests)
    identities = [dict(participant_id=r['participant_id'], incarnation=r['incarnation'], seq=r['seq'],
                       packet_digest=r['packet_digest']) for r in originals]
    identities = cbor.sorted_iarray(identities, ('participant_id', 'incarnation', 'seq'))
    require(accepted == identities and len({(r['participant_id'], r['incarnation']) for r in originals}) == len(originals),
            D.REFUSED_BINDING, 'FAA accepted identities differ or duplicate a participant')
    accepted_raw = cbor.encode(accepted)
    require(ids.cid(accepted_raw) == record['accepted_set_cid']
            and ids.sha256(accepted_raw) == record['accepted_set_digest']
            and len(accepted) == record['accepted_count'], D.REFUSED_DIGEST, 'FAA accepted set differs')
    filtered = cbor.encode(sorted({r['packet_cid'] for r in originals}))
    require(proof.inputs.filtered_set_bytes == filtered, D.REFUSED_DIGEST, 'FAA full proof filtered set differs')
    for request in originals:
        require(request['name'] == name and S.binding_of(request) == S.binding_of(run_object),
                D.REFUSED_BINDING, 'FAA original request context differs')
        packet = work_checks.read_blob(request['packet_cid'])
        work_checks.evidence(reads, tx, request, packet)
        key = S.rest('faa-admit', name, request['participant_id'], request['incarnation'], request['seq'])
        require(tx.p.key(key) in reads.rows and reads.get(key) is not None,
                D.REFUSED_RECEIPT, 'FAA included admission absent')
        a = S.FAA_ADMISSION_V2.decode(reads.get(key).value)
        require(S.binding_of(a) == S.binding_of(request) and a['name'] == name
                and (a['contributor_pid'], a['contributor_inc']) == (request['participant_id'], request['incarnation'])
                and all(a[k] == request[k] for k in ('seq', 'base_version', 'round', 'packet_cid', 'packet_digest',
                    'actual_tokens', 'grant_context', 'rng_context', 'work_cid', 'work_digest')),
                D.REFUSED_BINDING, 'FAA admitted work differs from original identity')
        tx.row(key, reads.get(key))
    if record['version'] == 0:
        require(not originals and not accepted and screened is None and aggregation_key is None
                and proof.inputs.evidence_bytes == cbor.encode([]), D.REFUSED_BINDING,
                'initial FAA seed has no training, filter, or aggregation work')
        S.validate_faa_parent(cbor.decode(proof.inputs.parent_bytes), binding=run_object,
            name=name, version=0, term=record['term'])
    elif 'async_policy' in run_object:
        from mesh.runtime.async_canonical_faa import CanonicalAsyncSet
        require(type(screened) is CanonicalAsyncSet and type(aggregation_key) is str
                and tx.p.key(aggregation_key) in reads.rows, D.REFUSED_RECEIPT, 'FAA canonical async set missing')
        if cpu_round:
            aggregate=proof.conjoin(tx,reads,run_object=run_object,name=name,record=record,raw=raw,verifier_digest=verifier_digest)
        elif run_object.get('native_faa_paging', {}).get('v') in (3, 4, 5):
            from mesh.runtime import native_faa_round_staging as staging
            require(aggregation_key == staging.key(name, record['version']), D.REFUSED_RECEIPT, 'native aggregate requires its elected preparation')
            original = reads.decoded(aggregation_key, staging.STAGED)
            require(original is not None and original['record'] == S.FAA_RECORD_V2.encode(record), D.REFUSED_RECEIPT,
                    'native aggregate differs from its prepared record')
            aggregate = S.FAA_AGGREGATION_SET.decode(original['aggregation'])
        else:
            aggregate = reads.decoded(aggregation_key, S.AGGREGATION_SET)
        require(aggregate is not None and S.binding_of(aggregate) == S.binding_of(run_object)
                and aggregate['object_id'] == name and aggregate['round_id'] == record['round']
                and aggregate['term'] == record['term']
                and aggregate['policy_cid'] == ids.cid(reads.get('policy').value),
                D.REFUSED_POLICY, 'FAA aggregation cut differs')
        require(screened.accepted_entries == accepted_raw and
                screened.weights == tuple(e['weight'] for e in aggregate['entries']) and
                cbor.decode(screened.decisions) == aggregate['decisions'] and
                aggregate['accepted_set_cid'] == ids.cid(filtered)
                and aggregate['accepted_set_digest'] == ids.sha256(filtered),
                D.REFUSED_DIGEST, 'FAA one-floor weights/filtered set differ')
        from mesh.runtime.async_contrib import async_policy, sealed_staleness_weight, version_delta
        parent = S.validate_faa_parent(cbor.decode(proof.inputs.parent_bytes), binding=run_object,
            name=name, version=record["version"], term=record["term"])
        require(len(aggregate['entries']) == len(originals), D.REFUSED_BINDING, 'FAA weight inventory differs')
        by_identity = {(r['participant_id'], r['incarnation'], r['seq']): r for r in originals}
        for entry in aggregate['entries']:
            original = by_identity.get((entry['participant_id'], entry['incarnation'], entry['sequence']))
            require(original is not None and (entry['packet_digest'], entry['actual_tokens']) ==
                    (original['packet_digest'], original['actual_tokens']), D.REFUSED_BINDING,
                    'FAA weighted identity/work differs')
            age = version_delta(original['base_version'], parent['version'])
            require(S.rational_factor(entry['staleness']) == sealed_staleness_weight(age,
                    original['base_version'], parent['version'], async_policy(run_object)),
                    D.REFUSED_POLICY, 'FAA terminal staleness weight differs')
        require(aggregation_key in proof.source_keys, D.REFUSED_RECEIPT,
                'FAA execution proof does not authenticate the screened source')
        tx.row(aggregation_key, reads.get(aggregation_key))
    else:
        require(screened is None and aggregation_key is None, D.REFUSED_POLICY, 'async set supplied while disabled')
    if cpu_round:return None
    if cpu_seed:
        return proof.conjoin(tx,reads,run_object=run_object,name=name,record=record,raw=raw,
            verifier_digest=verifier_digest)
    return T.candidate_effect(tx, reads, run_object=run_object,
        candidate=dict(state_digest=ids.sha256(raw), rank_digests=[ids.sha256(raw)],
                       verifier_digest=verifier_digest),
        kind='faa', object_id=name, term=record['term'], sequence=record['version'],
        parent_key=('faa-seed/' if record['version'] == 0 else 'faa/') + name, proof=proof)


def submit(authority, ctx, request):
    """Actual v2 T-24 consumer over services-owned imported source rows."""
    a = authority
    request = S.FAA_SUBMIT.decode(S.FAA_SUBMIT.encode(request))
    require(request['name'] == a.name and S.binding_of(request) == a.binding,
            D.WRONG_RUN, 'FAA submit context differs')
    require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE, 'FAA original deadline elapsed')
    verified = getattr(ctx.auth, 'auth', ctx.auth)
    require(isinstance(verified, AuthContext) and verified.method == 'Submit'
            and (ctx.participant_id, ctx.incarnation) == (request['participant_id'], request['incarnation'])
            and ids.participant_id(ctx.signer_key) == request['participant_id']
            and S.binding_of(vars(verified)) == a.binding
            and verified.payload_digest == ids.sha256(S.FAA_SUBMIT.encode(request)),
            D.REFUSED_SIGNATURE, 'FAA Submit auth differs')
    key = S.rest('faa-admit', a.name, request['participant_id'], request['incarnation'], request['seq'])
    q = T.q_key('faa-admit', a.name, request['participant_id'], request['incarnation'], request['seq'])
    phash = T.payload_hash(request)
    from mesh.runtime.committed_reads import ReadBudget
    # Pending-cohort key discovery belongs to the same original serialized
    # effect as its CAS. Preserve the original request validation/error order
    # above, then wait inside that SAME original absolute request budget.
    budget=ReadBudget(ctx.deadline,getattr(ctx,'cancel',None))
    with budget.locked(a._effect_lock):
        while True:
            budget.check()
            out=_submit_at_effect(a,ctx,request,key=key,q=q,phash=phash)
            # T.commit distinguishes a failed conjunction only AFTER its
            # linearizable live/archive receipt lookup proved absence. A
            # concurrent authentic R1 projection can move these guarded rows
            # without invalidating this contribution. Rebuild ALL selectors
            # and predicates for the SAME request/q/auth/deadline. A genuine
            # predicate refusal or unknown effect is never retried here.
            cpu=a.ro.get('cpu_lifecycle',{}).get('v')==2
            conflict=(cpu and out.status==D.REFUSED_PREDECESSOR
                and out.detail=='compare failed' and out.receipt is None
                and a._pending_effect is None)
            if not conflict:
                if cpu and not out.ok:
                    logging.getLogger(__name__).warning('CPU FAA Submit %s refused %s: %s',
                        a.name,out.status.name,out.detail[:240])
                return out
            remaining=ctx.deadline-time.monotonic()
            delay=min(a.ro['limits']['cas_retry_min_ms']/1000,max(0,remaining))
            if getattr(ctx,'cancel',None) is None:time.sleep(delay)
            else:ctx.cancel.wait(delay)


def _submit_at_effect(a,ctx,request,*,key,q,phash):
    if a._pending_effect is not None:
        old=a._pending_effect
        resolved=a._resume_pending()
        if a._pending_effect is not None:
            return T.Outcome(D.UNKNOWN_COMMIT,detail='FAA still resolving '+old[0])
        if old[:2]==(q,phash):return resolved
    base_key = a.canonical_source.base_key(request)
    extra = tuple(a.canonical_source.admission_keys(request))
    require(type(base_key) is str and base_key and all(type(k) is str and k for k in extra),
            D.REFUSED_RECEIPT, 'FAA exact base/source keys unavailable')
    keys = [a.fk, a.ik, a.rk, a.replay_key, key, base_key, *extra, *a.checks.read_keys(request)]

    def build(reads):
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE, 'FAA original deadline elapsed')
        tx = a._base_tx(reads)
        head = reads.decoded(a.fk, S.FAA_RECORD_V2)
        base = reads.decoded(base_key, S.FAA_RECORD_V2)
        require(head is not None and base is not None and head['settlement'] == base['settlement'] == 'canonical'
                and S.binding_of(head) == S.binding_of(base) == a.binding, D.REFUSED_PREDECESSOR,
                'FAA exact canonical base/head unavailable')
        require(all(base[k] == request[k] for k in ('name', 'term', 'version', 'round',
                    'cohort_digest', 'proposal_cid', 'proposal_digest')), D.REFUSED_PREDECESSOR,
                'FAA requested original base/proposal unavailable')
        from mesh.runtime.async_contrib import async_policy, sealed_staleness_weight, version_delta
        age = version_delta(base['version'], head['version'])
        if 'async_policy' in a.ro:
            sealed_staleness_weight(age, base['version'], head['version'], async_policy(a.ro))
        else:
            require(age == 0, D.REFUSED_PREDECESSOR, 'FAA async disabled')
        from mesh.runtime.indexer_faa_authority import _blob, _state_blob
        packet_raw = _blob(a.blobs.read, request['packet_cid'], request['packet_digest'])
        state_raw = _state_blob(a.ro, base, a.blobs.read, ctx.deadline)
        state, packet = a.kernel.decode_state(state_raw), a.kernel.decode_packet(packet_raw)
        require((state['run_id'], state['generation'], state['version']) ==
                (a.binding['run_id'], a.binding['lineage_id'], base['version']), D.REFUSED_BINDING,
                'FAA numerical base differs')
        a.kernel.validate_packet(packet, state)
        a.checks.evidence(reads, tx, request, packet_raw)
        if 'cpu_lifecycle' in a.ro:
            require(callable(getattr(a.canonical_source,'admission_conjoin',None)),D.RETRY_UNAVAILABLE,
                'CPU admission must authenticate its sources in the original N CAS')
            a.canonical_source.admission_conjoin(tx,reads,request)
        require(reads.get(key) is None, D.REFUSED_DUPLICATE, 'FAA original admission already exists')
        if 'native_faa_seed' in a.ro:
            from mesh.runtime.native_faa_canonical import NativeKernelSource
            require(type(a.blobs) is NativeKernelSource and a.blobs is a.canonical_source,
                    D.REFUSED_RECEIPT, 'native packet requires the original services receipt source')
            a.blobs.verify_packet_copies(reads, tx, request, packet_raw)
        else:
            require(a.blobs.replicate_packet(request['packet_cid'], packet_raw) is True,
                    D.REFUSED_RECEIPT, 'FAA packet not durably replicated')
        queue = a._queue(reads)
        successor = tuple(sorted((*queue, key)))
        pending = a.canonical_source.pending(reads, successor)
        _pending(a, reads, pending, successor)
        admission = admission_record(a.binding, request)
        for source_key in dict.fromkeys((a.fk, a.ik, a.rk, base_key, *extra)):
            tx.row(source_key, reads.get(source_key))
        tx.absent(key).put(key, S.FAA_ADMISSION_V2.encode(admission)).put(a.ik, pending)
        a.contracts.account_replay(tx, reads, a.name, admission_delta=1, operation_slots=1,
                                  run_object=a.ro, binding=a.binding, queue_delta=1,
                                  queue_entries=(cbor.encode(queue), cbor.encode(list(successor))))
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE, 'FAA original deadline elapsed')
        tx.receipt(q, phash, 'OK', a.binding)
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        return tx
    return a._commit(q, phash, keys, build, [(request['participant_id'], request['incarnation'])])


def _pending(authority, reads, raw, expected):
    from mesh.runtime.indexer_faa_authority import _entries
    row = S.FAA_PENDING_V2.decode(raw)
    old = reads.decoded(authority.ik, S.FAA_PENDING_V2)
    require(S.binding_of(row) == authority.binding and row['name'] == authority.name
            and row['term'] == (1 if old is None else old['term'] + 1), D.REFUSED_PREDECESSOR,
            'FAA queue source context/term differs')
    require(_entries(authority.blobs.read, row['entries_cid'], row['entries_digest'], row['count']) == list(expected),
            D.REFUSED_DIGEST, 'FAA queue does not retain exact admitted identities')


@dataclass(frozen=True)
class PreparedFaaCommit:
    """Qualified producer's immutable proposal, never a commit authorization."""
    raw: bytes
    record: bytes
    outcome: bytes
    pending: bytes
    signed_metadata: bytes
    requests: tuple[bytes, ...]
    selected: tuple[str, ...]
    source_rows: tuple[tuple[str, Row | None], ...]
    proof: T.CandidateGuard
    deadline: float
    screened: object = None
    aggregation_key: str | None = None
    verifier_digest: bytes | None = None
    native_round: object = None


def commit_prepared(authority, proposal):
    """N's original T-25 writes/receipts/replay under its elected authority."""
    from mesh.runtime.indexer_faa_authority import _entries, _blob, _state_blob, _verify_receipts
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    a, p = authority, proposal
    from mesh.runtime.cpu_faa_seeds import CpuSeedGuard
    from mesh.runtime.cpu_faa_round import CpuFaaRoundGuard
    from mesh.runtime.native_faa_canonical import NativeV1SeedGuard
    cpu_seed = type(p) is PreparedFaaCommit and type(p.proof) in (CpuSeedGuard,CpuFaaRoundGuard,NativeV1SeedGuard)
    require(type(p) is PreparedFaaCommit and type(p.proof) in (T.CandidateGuard,CpuSeedGuard,CpuFaaRoundGuard,NativeV1SeedGuard),
            D.RETRY_UNAVAILABLE, 'FAA qualified full-state proposal unavailable')
    if cpu_seed:
        require(p.proof.source is a.canonical_source and p.verifier_digest is None,D.REFUSED_POLICY,
            'CPU seed proof must come from the original mounted numerical source')
    require(type(p.deadline) in (int, float) and time.monotonic() < p.deadline < float('inf'),
            D.REFUSED_DEADLINE, 'FAA proposal original deadline elapsed')
    require(all(type(v) is bytes for v in (p.raw, p.record, p.outcome, p.pending, p.signed_metadata)),
            D.RECORD_REJECTED, 'immutable FAA proposal bytes required')
    if not cpu_seed:S._check_scalar('verifier_digest', S.DIGEST, p.verifier_digest)
    record, outcome = S.FAA_RECORD_V2.decode(p.record), S.FAA_OUTCOME_V2.decode(p.outcome)
    require(record['name'] == outcome['name'] == a.name and S.binding_of(record) == S.binding_of(outcome) == a.binding
            and record['version'] == outcome['version'] and record['version'] >= 0,
            D.REFUSED_BINDING, 'FAA proposal predecessor/genesis unavailable')
    require(all(outcome[k] == record[k] for k in ('round', 'cohort_digest', 'proposal_cid', 'proposal_digest',
                'source_cid', 'dependencies', 'accepted_set_cid', 'accepted_set_digest', 'accepted_count', 'settlement')),
            D.REFUSED_DIGEST, 'FAA proposal/outcome identity differs')
    verified = a.canonical_source.verify_state(p.signed_metadata, deadline=p.deadline)
    require(isinstance(verified, envelope.Verified), D.REFUSED_SIGNATURE, 'certified FAA service state required')
    metadata = S.FAA_STATE_METADATA.validate(verified.body)
    require(all(metadata[k] == record[k] for k in metadata if k != 'v'),
            D.REFUSED_BINDING, 'FAA signed proposal differs from actual record')
    if 'native_faa_paging' in a.ro:
        from mesh.runtime.native_faa_pages import verify_logical
        verify_logical(metadata, p.raw, a.ro)
    else:
        S.validate_faa_blob(metadata, p.raw, kind='state', bulk_cap=S.BULK_BYTES)
    require(_state_blob(a.ro, record, a.blobs.read, p.deadline) == p.raw,
            D.REFUSED_DIGEST, 'FAA proposed bytes unavailable from storage')
    _blob(a.blobs.read, record['source_cid'])
    S.dependency_vector_bytes(cbor.decode(_blob(a.blobs.read, record['dependencies'])))
    accepted = _entries(a.blobs.read, record['accepted_set_cid'], record['accepted_set_digest'], record['accepted_count'])
    excluded = _entries(a.blobs.read, outcome['excluded_set_cid'], outcome['excluded_set_digest'], outcome['excluded_count'])
    require(record['cohort_digest'] == ids.sha256(cbor.encode(dict(accepted=accepted, excluded=excluded))),
            D.REFUSED_DIGEST, 'FAA exact cohort digest differs')
    require(type(p.source_rows) is tuple and bool(p.source_rows) and type(p.selected) is tuple
            and len(set(p.selected)) == len(p.selected) <= a.ro['limits']['faa_contributor_batch'],
            D.REFUSED_LIMIT, 'FAA source/cohort exceeds sealed cap')
    for key, row in p.source_rows:
        require(type(key) is str and key and (row is None or type(row) is Row and row.key == a.p.key(key)),
                D.REFUSED_RECEIPT, 'FAA original source snapshot invalid')
    rk, ok = S.rest('receipt', 'faa', a.name, record['version']), S.rest('faa-outcome', a.name, record['version'])
    receipt = T.read(a.store, a.p, [rk]).get(rk)
    require(receipt is not None, D.REFUSED_RECEIPT, 'FAA two-copy receipt absent')
    copies = [S.rest('relay-copy', peer) for peer in RECEIPT_SET.decode(receipt.value)['replica_ids']]
    keys = [a.fk, a.ik, a.rk, a.replay_key, ok, rk, *copies, *p.selected,
            *p.proof.read_keys(), *(key for key, _ in p.source_rows)]
    for raw in p.requests:
        keys += a.checks.read_keys(S.FAA_SUBMIT.decode(raw))
    if p.aggregation_key is not None:
        keys.append(p.aggregation_key)
    q = T.q_key('faa', a.name, record.get('base', 'none'), record['cohort_digest'])
    phash = T.payload_hash(dict(**a.binding, name=a.name, record=p.record, outcome=p.outcome,
        pending=p.pending, metadata=p.signed_metadata, selected=list(p.selected), requests=list(p.requests),
        sources=[dict(key=k, absent=True) if row is None else dict(key=k, value=row.value,
            revision=row.mod_revision, lease=row.lease, version=row.version) for k, row in p.source_rows],
        authorization=p.proof.identity(), **({} if cpu_seed else dict(verifier_digest=p.verifier_digest))))
    from mesh.control.native_faa_paging import accepted_work
    from mesh.runtime.native_faa_round_commit import NativeRound
    native = accepted_work(a.ro) and record['version'] > 0
    require((type(p.native_round) is NativeRound) if native else p.native_round is None, D.REFUSED_RECEIPT,
            'native productive settlement requires its original live source guards')
    accepted_keys = {S.rest('faa-admit', a.name, r['participant_id'], r['incarnation'], r['seq']) for r in accepted}

    def build(reads):
        require(time.monotonic() < p.deadline, D.REFUSED_DEADLINE, 'FAA original proposal deadline elapsed')
        tx = a._base_tx(reads)
        previous = reads.decoded(a.fk, S.FAA_RECORD_V2)
        if record['version'] == 0:
            parent = S.validate_faa_parent(cbor.decode(p.proof.inputs.parent_bytes), binding=a.binding,
                name=a.name, version=0, term=record['term'])
            require(previous is None and 'base' not in record and not p.selected and not p.requests
                    and not accepted and not excluded and p.raw == a.seed_state
                    and parent['seed_cid'] == record['state_cid']
                    and parent['seed_digest'] == record['state_digest']
                    and parent['run_object_cid'] == ids.cid(a.owner_policy.signed)
                    and record['source_cid'] == ids.cid(p.proof.inputs.parent_bytes),
                    D.REFUSED_PREDECESSOR, 'FAA initial seed/source differs')
        else:
            require(previous is not None and record['base'] == previous['version']
                    and record['term'] == previous['term'] + 1 and reads.get(a.fk).value == p.proof.inputs.parent_bytes,
                    D.REFUSED_PREDECESSOR, 'FAA original parent/term changed')
        for key, original in p.source_rows:
            require(a.p.key(key) in reads.rows, D.REFUSED_PREDECESSOR, 'FAA original source missing')
            if reads.get(key) != original:
                # T.commit reached this builder only after checking that
                # neither the live nor the archived operation receipt exists
                # at this revision. No transaction has been submitted here.
                if type(p.proof) is CpuFaaRoundGuard:
                    a.canonical_source.discard_unsubmitted_round(a, p)
                raise DynError(D.REFUSED_PREDECESSOR, 'FAA original source changed')
            tx.row(key, original)
        queue = a._queue(reads)
        require(tuple(queue[:len(p.selected)]) == p.selected and accepted_keys <= set(p.selected),
                D.REFUSED_PREDECESSOR, 'FAA original queue/cohort changed')
        selected_entries, selected_packets = [], []
        for key in p.selected:
            adm = reads.decoded(key, S.FAA_ADMISSION_V2)
            require(adm is not None, D.REFUSED_RECEIPT, 'FAA selected admission absent')
            _blob(a.blobs.read, adm['packet_cid'], adm['packet_digest'])
            selected_packets.append(adm['packet_cid'])
            selected_entries.append(dict(participant_id=adm['contributor_pid'], incarnation=adm['contributor_inc'],
                                         seq=adm['seq'], packet_digest=adm['packet_digest']))
            tx.row(key, reads.get(key))
        require(cbor.sorted_iarray(selected_entries, ('participant_id', 'incarnation', 'seq')) ==
                cbor.sorted_iarray([*accepted, *excluded], ('participant_id', 'incarnation', 'seq')),
                D.REFUSED_BINDING, 'FAA selected accepted/excluded coverage differs')
        require(p.proof.inputs.evidence_bytes == cbor.encode(sorted(set(selected_packets))),
                D.REFUSED_DIGEST, 'FAA full proof omits selected included/excluded packets')
        conjoin_candidate(tx, reads, run_object=a.ro, name=a.name, record=record, raw=p.raw, accepted=accepted,
            requests=p.requests, work_checks=a.checks, proof=p.proof,
            verifier_digest=p.verifier_digest, aggregation_key=p.aggregation_key, screened=p.screened)
        if native:
            p.native_round.conjoin(tx, reads, a, p)
        remaining = tuple(key for key in queue if key not in p.selected)
        _pending(a, reads, p.pending, remaining)
        for key in _verify_receipts(reads, name=a.name, version=record['version'], record=record,
                                   binding=a.binding, read_blob=a.blobs.read, raw=p.raw):
            tx.row(key, reads.get(key))
        root_old = reads.decoded(a.rk, S.RETENTION_ROOT)
        root_bytes = cbor.encode(dict(record=p.record, outcome=p.outcome, receipt_set=reads.get(rk).value,
                                     pending=p.pending, metadata=p.signed_metadata))
        root_cid = a._put(root_bytes)
        root = S.RETENTION_ROOT.encode(dict(v=1, term=1 if root_old is None else root_old['term'] + 1,
            object='faa/' + a.name, root_kind='faa', cid=root_cid, source_decision=phash,
            pin_generation=1 if root_old is None else root_old['pin_generation'] + 1))
        for key in (a.fk, a.ik, a.rk):
            tx.row(key, reads.get(key))
        tx.absent(ok).put(a.fk, p.record).put(ok, p.outcome).put(a.ik, p.pending).put(a.rk, root)
        for key in accepted_keys:
            tx.delete(key)
        a.contracts.account_replay(tx, reads, a.name, admission_delta=-len(accepted_keys), operation_slots=1,
                                  run_object=a.ro, binding=a.binding, queue_delta=-len(p.selected),
                                  queue_entries=(cbor.encode(queue), cbor.encode(list(remaining))))
        tx.compares = list(dict.fromkeys(tx.compares))
        require(time.monotonic() < p.deadline, D.REFUSED_DEADLINE, 'FAA original proposal deadline elapsed')
        tx.receipt(q, phash, 'OK', a.binding)
        if native:
            from mesh.runtime.committed_reads import ReadBudget
            from mesh.runtime.native_training_reads import pin_checked_versions
            pin_checked_versions(a.store, tx, revision=reads.revision,
                                 budget=ReadBudget(p.deadline, a.store.request_context[1]))
        return tx
    return a._commit(q, phash, keys, build, [(r['participant_id'], r['incarnation']) for r in accepted])
