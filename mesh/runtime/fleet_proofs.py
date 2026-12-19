"""FIN-PROOF-1: pure, precommit authorization; no store or ownership writer.

The schema-owned Signed<candidate-preimage> v1 commits immutable input bytes,
never the containing head CID or its verifier fields. A postcommit R3 digest
is an observation and is deliberately not accepted here.

Inputs are supplied by an authenticated, revision-coherent authority reader.
The reader must authenticate assignment/source, original contribution evidence,
filtered accepted set and execution qualification BEFORE constructing Inputs.
The two required authenticators below are that boundary, not optional defaults.
Consumers must compare every mutable source (including these exact proof,
assignment, parent and policy bytes) in their existing authority transaction.
This module neither replaces their home/term/fence/receipt/durability guards nor
installs a transaction mount. See tests/dyn/fin_proofs/README.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import time

from mesh.control import schema as S
from mesh.runtime.fleet_formats.consumer import PreparedInstall
from mesh.runtime.fleet_formats.identity import complete_state_identity
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, detail='candidate proof differs'):
    if not ok:
        raise DynError(status, detail)


def policy_mode(run_object):
    """Both policies present or both absent, using explicit version dispatch."""
    ro = S.RUN_OBJECTS.validate(run_object)
    standby, verify = 'standby_policy' in ro, 'verification_policy' in ro
    require(standby == verify, D.REFUSED_POLICY, 'R3/T3 require joint activation')
    return verify


@dataclass(frozen=True, init=False)
class FaaSnapshot:
    """Measured full FAA numerical bytes through the EXISTING N codec.

    A v2 node has one rank and the full replica, so its ordered rank identity
    is the digest of the complete original state, including optimizer/router
    bookkeeping. No expert-state wrapper or new tensor encoder is introduced.
    Construct on the qualified executor, never in a relay numerical RPC thread.
    This integrity snapshot still requires authenticated execution and accepted
    set binding in CandidateInputs, and grants no publication/install authority.
    """
    name: str
    raw: bytes
    run_id: str
    lineage_id: str
    version: int

    def __init__(self, name, raw):
        require(name in ('indexer', 'router') and type(raw) is bytes, D.RECORD_REJECTED)
        from mesh.runtime import indexer_faa, router_faa
        kernel = indexer_faa if name == 'indexer' else router_faa
        try:
            state = kernel.decode_state(raw)
            require(kernel.encode_state(state) == raw, D.RECORD_REJECTED, 'noncanonical full FAA state')
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise DynError(D.RECORD_REJECTED, 'invalid full FAA state') from exc
        for key, value in dict(name=name, raw=raw, run_id=state['run_id'],
                lineage_id=state['generation'], version=state['version']).items():
            object.__setattr__(self, key, value)

    @classmethod
    def from_record(cls, name, raw, record, *, run):
        S.FAA_RECORD_V2.validate(record)
        require(S.binding_of(record) == S.binding_of(run) and record['name'] == name and
                record['settlement'] == 'canonical', D.REFUSED_BINDING)
        require(type(raw) is bytes, D.REFUSED_DIGEST)
        digest = ids.sha256(raw)
        require((record['state_cid'], record['state_digest']) == (ids.CID_PREFIX + digest, digest),
                D.REFUSED_DIGEST)
        state = cls(name, raw)
        require((state.run_id, state.lineage_id, state.version) ==
                (record['run_id'], record['lineage_id'], record['version']), D.REFUSED_PREDECESSOR)
        return state


@dataclass(frozen=True)
class CandidateInputs:
    """Trusted reader snapshots, not dictionaries copied from a proof body.

    authenticate_assignment(assignment_bytes, source_bytes) authenticates the
    independent election's source, identity, operator/ASN and current class fit.
    authenticate_execution(inputs, preimage_bytes) authenticates original work,
    filtered-set decisions and deterministic computation qualification; mixed
    computed results additionally require the sealed canonical certificate.
    Both callbacks must be pure and must return exactly True. Their mutable
    source rows belong to the consumer's SAME-CAS read/compare set.

    prepared comes from formatfix.prepare_install with receiver-owned geometry,
    tensor identities, lineage and independent bookkeeping snapshot. Bitwise
    transfer reuses those bytes; no CUDA/Metal numerical comparison is made.
    """
    run_object_bytes: bytes
    kind: str
    object_id: str
    term: int
    sequence: int
    generation: int
    parent_bytes: bytes
    evidence_bytes: bytes
    consumed_vector_bytes: bytes
    filtered_set_bytes: bytes
    assignment_bytes: bytes
    assignment_source_bytes: bytes
    prepared: PreparedInstall | FaaSnapshot
    verifier_pubkey: bytes
    authenticate_assignment: Callable
    authenticate_execution: Callable


def _canonical(raw, *, nonempty=False):
    require(type(raw) is bytes and (not nonempty or bool(raw)), D.RECORD_REJECTED,
            'immutable canonical evidence bytes required')
    return cbor.decode(raw)


def _uint(value, minimum=0):
    return type(value) is int and minimum <= value <= cbor.UINT64_MAX


def candidate_preimage(inputs: CandidateInputs) -> bytes:
    """Recompute the closed preimage from independently authenticated inputs.

    cut_cid commits the v1 cut map below, including CID *and* SHA256 of evidence,
    parent, consumed vector and filtered accepted set. The source is a closed
    v1 assignment-cut record (proposed contract delta for proofguard).
    """
    require(type(inputs) is CandidateInputs, D.REFUSED_POLICY, 'full candidate inputs required')
    i = inputs
    ro = _canonical(i.run_object_bytes, nonempty=True)
    require(policy_mode(ro), D.REFUSED_POLICY, 'verification disabled')
    require(_uint(i.term, 1) and _uint(i.sequence) and _uint(i.generation, 1))
    require(i.generation == ro['standby_policy']['standby_generation'])
    if i.kind == 'faa':
        require(type(i.prepared) is FaaSnapshot and ro['rank_count'] == 1,
                D.REFUSED_DIGEST, 'measured complete one-rank FAA state required')
        # Revalidate the original codec bytes, not snapshot-supplied hashes.
        measured = FaaSnapshot(i.prepared.name, i.prepared.raw)
        require((measured.name, measured.run_id, measured.lineage_id, measured.version)
                == (i.object_id, ro['run_id'], ro['lineage_id'], i.sequence), D.REFUSED_BINDING)
        state_digest = ids.sha256(measured.raw)
        ranks = (state_digest,)
        geometry_digest = ids.sha256(cbor.encode(dict(v=1, name=measured.name, rank_count=1)))
        block = None
    else:
        require(type(i.prepared) is PreparedInstall, D.REFUSED_DIGEST, 'measured complete state required')
        identity = complete_state_identity(i.prepared)
        if getattr(i.prepared, '_verified_identity', None) is None:
            from mesh.runtime.fleet_native_pages import _matches_canonical_state_bytes
            from mesh.runtime.promotion_adoption import BlockInstallState
            measured = BlockInstallState(i.prepared.geometry, i.prepared.block, i.prepared.components)
            require(_matches_canonical_state_bytes(i.prepared.raw, measured.block, measured.components)
                    and measured.rank_digests() == identity.ranks,
                    D.REFUSED_DIGEST, 'forged full-state/rank identity')
        require(i.prepared.geometry.rank_count == len(identity.ranks) == ro['rank_count'],
                D.REFUSED_DIGEST, 'rank geometry differs from sealed run')
        state_digest, ranks, geometry_digest, block = (identity.owner_state, identity.ranks,
                                                       identity.geometry, i.prepared.block)
        # Recheck the immutable full-state intake against this candidate cut.
        from mesh.runtime.fleet_formats.adapters import COMPONENTS
        for name in ('consumed_sequences', 'evidence_watermarks'):
            rows = cbor.decode(i.prepared.components[COMPONENTS.index(name)])
            require(rows == [dict(data=i.consumed_vector_bytes)], D.REFUSED_DIGEST,
                    'full state intake differs from candidate cut')
    assignment = S.ASSIGNMENT_EVIDENCE.decode(i.assignment_bytes)
    source = _canonical(i.assignment_source_bytes, nonempty=True)
    fields = {'v', 'run_genesis_id', 'run_id', 'lineage_id', 'kind', 'object_id',
              'term', 'generation', 'sequence', 'role', 'owner_class', 'verifier_class'}
    require(type(source) is dict and set(source) == fields and type(source['v']) is int
            and source['v'] == 1, D.RECORD_REJECTED, 'closed assignment-cut v1 required')
    require(_uint(source['term'], 1) and _uint(source['generation'], 1) and _uint(source['sequence']),
            D.RECORD_REJECTED)
    require(S.binding_of(assignment) == S.binding_of(source) == S.binding_of(ro))
    require((source['kind'], source['object_id'], source['term'], source['generation'], source['sequence'])
            == (i.kind, i.object_id, i.term, i.generation, i.sequence))
    require((assignment['object_id'], assignment['term']) == (i.object_id, i.term))
    require(source['role'] == 'verifier', D.REFUSED_ROLE)
    require(assignment['source_cid'] == ids.cid(i.assignment_source_bytes))
    policy_cid = ids.cid(i.run_object_bytes)
    require(assignment['policy_cid'] == policy_cid, D.REFUSED_POLICY)
    require(type(i.verifier_pubkey) is bytes and len(i.verifier_pubkey) == 32
            and assignment['verifier_pid'] == ids.participant_id(i.verifier_pubkey), D.REFUSED_AUTH)
    require(callable(i.authenticate_assignment) and
            i.authenticate_assignment(i.assignment_bytes, i.assignment_source_bytes) is True,
            D.REFUSED_AUTH, 'authenticated independent assignment required')
    classes = (source['owner_class'], source['verifier_class'])
    require(all(c in S.PRODUCTION_CLASSES for c in classes), D.REFUSED_POLICY)
    # An allowlist is explicit even in the first trusted mixed topology. The
    # schema assignment additionally retains independent pid/operator/ASN.
    trusted = ro['verification_policy']['trusted_verifiers']
    require(assignment['verifier_pid'] in trusted, D.REFUSED_POLICY, 'verifier not allowlisted')
    rule = ro['recompute_policy']
    # TrustStore.verify_standby_candidate binds this field to the signer's
    # certified class. A received bit-preserving state need not have been
    # computed on that class; its original class stays in assignment source.
    capacity_class = classes[1]
    if classes[0] != classes[1] and i.kind in ('fold', 'faa'):
        require(rule['mode'] == 'canonical-recompute', D.REFUSED_POLICY,
                'cross-class computation requires certified canonical recomputation')
        require(assignment['owner_pid'] in trusted, D.REFUSED_POLICY,
                'mixed computed topology requires an explicit trusted owner')
        capacity_class = rule['canonical_class']
        require(classes[1] == capacity_class, D.REFUSED_POLICY, 'canonical verifier class differs')
    elif i.kind in ('fold', 'faa'):
        require(rule['mode'] == 'same-class' or classes[1] == rule['canonical_class'], D.REFUSED_POLICY)
    for raw in (i.parent_bytes, i.evidence_bytes, i.consumed_vector_bytes, i.filtered_set_bytes):
        _canonical(raw, nonempty=True)
    parent = _canonical(i.parent_bytes)
    require(type(parent) is dict and _uint(parent.get('term'), 1) and parent['term'] <= i.term,
            D.REFUSED_TERM, 'committed parent term differs')
    if i.kind == 'faa':
        if parent.get('v') == 2:
            S.validate_faa_parent(parent, binding=ro, name=i.object_id, version=i.sequence, term=i.term)
            if i.sequence == 0:
                require(parent['seed_cid'] == ids.cid(measured.raw)
                        and parent['seed_digest'] == ids.sha256(measured.raw), D.REFUSED_DIGEST,
                        'initial FAA proof differs from authenticated seed')
        else:
            # Retained v1 fixture parent; initial version zero needs the closed
            # authenticated seed descriptor allocated by schemaend.
            require(i.sequence > 0 and parent.get('name') == i.object_id and _uint(parent.get('version'))
                    and parent['version'] + 1 == i.sequence, D.REFUSED_PREDECESSOR)
    elif i.kind == 'fold' and parent.get('v') == 2 and 'frag' in parent:
        S.TRUNK_PARENT_V2.validate(parent)
        require(S.binding_of(parent) == S.binding_of(ro) and str(parent['frag']) == i.object_id
                and parent['version'] + 1 == i.sequence and parent['term'] <= i.term,
                D.REFUSED_PREDECESSOR)
    else:
        require(parent.get('block') == i.prepared.block and _uint(parent.get('fold_seq')),
                D.REFUSED_PREDECESSOR)
        sequence = parent['fold_seq'] + (1 if i.kind == 'fold' else 0)
        require(sequence == i.sequence, D.REFUSED_PREDECESSOR, 'candidate cut differs from committed parent')
    vector = _canonical(i.consumed_vector_bytes)
    from mesh.runtime.backbone.dyn_handlers.publication import vector as validate_vector
    validate_vector(vector)  # Existing CBOR projection order, bounds and stream grammar.
    filtered = _canonical(i.filtered_set_bytes)
    require(type(filtered) is list and all(type(x) is bytes for x in filtered)
            and filtered == sorted(set(filtered)), D.RECORD_REJECTED, 'canonical filtered accepted CIDs required')
    for cid in filtered:
        S.Schema('accepted-cid', (S.F('v', S.UINT), S.F('cid', S.CID))).validate(dict(v=1, cid=cid))
    # This is input evidence, not a partially constructed candidate head.
    # Closed candidate schema validation below also rejects circular fields.
    evidence = _canonical(i.evidence_bytes)
    require(type(evidence) is list and all(type(x) is bytes for x in evidence)
            and evidence == sorted(set(evidence)), D.RECORD_REJECTED,
            'immutable evidence CID list required; no head fields')
    for cid in evidence:
        S.Schema('evidence-cid', (S.F('v', S.UINT), S.F('cid', S.CID))).validate(dict(v=1, cid=cid))
    cut = dict(v=1, **S.binding_of(ro), kind=i.kind, object_id=i.object_id,
        term=i.term, sequence=i.sequence, generation=i.generation,
        assignment_cid=ids.cid(i.assignment_bytes), assignment_digest=ids.sha256(i.assignment_bytes),
        parent_cid=ids.cid(i.parent_bytes), parent_digest=ids.sha256(i.parent_bytes),
        evidence_cid=ids.cid(i.evidence_bytes), evidence_digest=ids.sha256(i.evidence_bytes),
        consumed_vector_cid=ids.cid(i.consumed_vector_bytes), consumed_vector_digest=ids.sha256(i.consumed_vector_bytes),
        filtered_set_cid=ids.cid(i.filtered_set_bytes), filtered_set_digest=ids.sha256(i.filtered_set_bytes),
        geometry_digest=geometry_digest)
    if block is not None:
        cut['block'] = block
    body = dict(v=1, **S.binding_of(ro), kind=i.kind, object_id=i.object_id,
        term=i.term, parent_cid=ids.cid(i.parent_bytes), cut_cid=ids.cid(cbor.encode(cut)),
        state_cid=ids.cid(i.prepared.raw), state_digest=state_digest,
        rank_digests=list(ranks), assignment_cid=ids.cid(i.assignment_bytes),
        policy_cid=policy_cid, capacity_class=capacity_class,
        recompute_policy_cid=ids.cid(cbor.encode(rule)))
    raw = S.CANDIDATE_PREIMAGE.encode(body)
    require(callable(i.authenticate_execution) and i.authenticate_execution(i, raw) is True,
            D.REFUSED_POLICY, 'authenticated deterministic/canonical execution required')
    require(len(raw) <= min(ro['limits']['max_value_bytes'], 65536), D.REFUSED_LIMIT)
    return raw


def verify_candidate_signature(candidate: bytes, signed_proof: bytes | None, *, inputs: CandidateInputs) -> bytes:
    """Producer signature validation, before a candidate has a verifier field."""
    expected = candidate_preimage(inputs)
    S.CANDIDATE_PREIMAGE.decode(candidate)
    require(candidate == expected, D.REFUSED_DIGEST, 'candidate projection differs from measured inputs')
    require(type(signed_proof) is bytes and bool(signed_proof), D.REFUSED_DIGEST, 'signed precommit proof required')
    ro = cbor.decode(inputs.run_object_bytes)
    verified = envelope.verify('candidate-preimage', signed_proof, inputs.verifier_pubkey,
        max_size=min(ro['limits']['max_value_bytes'], 65536))
    S.CANDIDATE_PREIMAGE.validate(verified.body)
    require(verified.body_bytes == expected, D.REFUSED_DIGEST, 'signed candidate differs')
    return signed_proof


def candidate_proof_conjunct(candidate: bytes, signed_proof: bytes | None, *,
                             inputs: CandidateInputs, verifier_digest: bytes | None) -> bytes:
    """Consumer conjunct: compare the independently supplied candidate field.

    E/I/A1/N must pass the actual candidate's verifier_digest, never a digest
    manufactured from the supplied proof to satisfy this comparison.
    """
    original = verify_candidate_signature(candidate, signed_proof, inputs=inputs)
    require(verifier_digest == ids.sha256(original), D.REFUSED_DIGEST, 'candidate proof field differs')
    return original


def disabled_conjunct(run_object, candidate, verifier_row):
    """Disabled means absence of both verifier row and every verifier field."""
    require(not policy_mode(run_object), D.REFUSED_POLICY)
    require(type(candidate) is dict, D.RECORD_REJECTED)
    require(verifier_row is None and not any(str(k).startswith('verifier') for k in candidate),
            D.REFUSED_RECEIPT, 'disabled verifier row/fields must be absent')


def standby_digest_conjunct(candidate, signed_proof, binding):
    """Compatibility signature for consumers; old hash-only bindings refuse."""
    require(type(binding) is dict and set(binding) == {'inputs', 'verifier_digest'},
            D.REFUSED_POLICY, 'full candidate inputs required; observation cannot authorize')
    if type(candidate) is dict:
        candidate = S.CANDIDATE_PREIMAGE.encode(candidate)
    return candidate_proof_conjunct(candidate, signed_proof, **binding)


class ReadyHooks:
    """LIVE-READY callbacks for liveness's sole DynSession.Ready multiplex.

    existing_session_ready is the existing opening/handoff authority; it keeps
    its schema/signature/attempt/receipt checks and receives the original bytes.
    resolve_inputs(ctx, original_wrapper) reads an authenticated current cut.
    persist(ctx, inputs, original_signature) performs CandidateProofStore.publish
    with same-CAS auth/role/assignment/term and durable replay checks.
    """
    def __init__(self, *, existing_session_ready, resolve_inputs, persist):
        require(all(callable(f) for f in (existing_session_ready, resolve_inputs, persist)),
                D.REFUSED_STATE, 'opening/handoff and standby authorities required')
        self.existing_session_ready = existing_session_ready
        self.resolve_inputs, self.persist = resolve_inputs, persist

    @staticmethod
    def _deadline(ctx):
        require(time.monotonic() < ctx.deadline, D.REFUSED_DEADLINE)

    def session_ready(self, ctx, original_signed_ready):
        self._deadline(ctx)
        require(type(original_signed_ready) is bytes, D.RECORD_REJECTED)
        return self.existing_session_ready(ctx, original_signed_ready)

    def signed_standby_ready(self, ctx, original_body):
        self._deadline(ctx)
        wrapper = _canonical(original_body, nonempty=True)
        require(type(wrapper) is dict and set(wrapper) == {'standby_digest'}
                and type(wrapper['standby_digest']) is bytes, D.RECORD_REJECTED)
        i = self.resolve_inputs(ctx, original_body)
        candidate = candidate_preimage(i)
        a = S.ASSIGNMENT_EVIDENCE.decode(i.assignment_bytes)
        require((ctx.participant_id, ctx.incarnation) == (a['verifier_pid'], a['verifier_inc']), D.REFUSED_AUTH)
        require(S.binding_of(cbor.decode(i.run_object_bytes)) == dict(
            run_genesis_id=ctx.binding.run_genesis_id, run_id=ctx.binding.run_id,
            lineage_id=ctx.binding.lineage_id), D.REFUSED_BINDING)
        raw = wrapper['standby_digest']
        verify_candidate_signature(candidate, raw, inputs=i)
        self._deadline(ctx)
        out = self.persist(ctx, i, raw)
        from mesh.control.txn import Outcome
        from mesh.runtime.backbone.dyn_service import HandlerResult
        require(type(out) is Outcome, D.REFUSED_STATE, 'durable proof outcome required')
        # HandlerResult has no detail slot in the existing wire framing. Keep
        # the complete local outcome for the lifecycle caller without inventing
        # a new RPC body or erasing an ambiguous/refused persistence result.
        result = HandlerResult(out.status)
        result.outcome = out
        result.detail = out.detail
        return result

    def install(self, context):
        require(getattr(context, 'session_ready', None) in (None, self.session_ready)
                or context.session_ready is self.existing_session_ready, D.REFUSED_STATE,
                'opening/handoff Ready callback already owned')
        require(getattr(context, 'signed_standby_ready', None) in (None, self.signed_standby_ready),
                D.REFUSED_STATE, 'standby Ready callback already owned')
        context.session_ready = self.session_ready
        context.signed_standby_ready = self.signed_standby_ready
