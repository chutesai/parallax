"""Bind an independently observed native fold to the original full W6 input.

This adapter neither selects a verifier nor certifies native fold execution.
The elected source must supply the original CandidateInputs, including BOTH
independent authenticators. Its accepted rows must still enter the original
CandidateGuard/SAME-CAS effect. No training WORK certificate, local observation
or input digest alone can authorize a candidate, publication or installation.
"""
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def preflight(source, candidate):
    """Require the full original W6 authorization before allocating device math."""
    from mesh.runtime.fleet_native_fold_source import RankNativeFoldSource
    from mesh.runtime.fleet_proofs import CandidateInputs, candidate_preimage
    from mesh.runtime.backbone.dyn_handlers import publication as E
    require(type(source) is RankNativeFoldSource and type(candidate) is CandidateInputs,
        D.REFUSED_BINDING)
    budget = source.budget
    require(type(budget) is ReadBudget, D.REFUSED_BINDING)
    budget.check()
    source.check()
    inputs, replay = source.inputs, source.replay
    run, assignment, _, _, packet = inputs.operands(budget.check)
    parent = E.HEAD.decode(inputs.parent)
    require(candidate.run_object_bytes == inputs.run == S.RUN_OBJECTS.encode(source.fleet.run) and
        candidate.kind == 'fold' and candidate.object_id == str(parent['block']) and
        (candidate.term, candidate.sequence) == (parent['term'], parent['fold_seq']+1) and
        candidate.parent_bytes == inputs.parent and
        candidate.filtered_set_bytes == cbor.encode([ids.cid(inputs.packet)]) and
        candidate.evidence_bytes == cbor.encode([ids.cid(inputs.packet)]) and
        candidate.consumed_vector_bytes == cbor.encode([dict(stream_id=packet['participant_id'],
            seq=packet['sequence'])]), D.REFUSED_BINDING)
    selected = S.ASSIGNMENT_EVIDENCE.decode(candidate.assignment_bytes)
    context = S.ASSIGNMENT_CUT.decode(candidate.assignment_source_bytes)
    recipient = source.fleet.client.context
    owner = assignment.own(parent['block'])
    require((selected['owner_pid'], selected['owner_inc']) == (owner['holder_pid'], owner['holder_inc']) and
        (selected['verifier_pid'], selected['verifier_inc']) ==
        (recipient['participant_id'], recipient['incarnation']) and
        context['owner_class'] == context['verifier_class'] == replay['capacity_class'],
        D.REFUSED_ROLE)
    # These are the original full-state, assignment, class/canonical policy
    # and independently authenticated execution checks. They intentionally
    # refuse until the elected native fold certification source is mounted.
    raw = candidate_preimage(candidate)
    source.check()
    require(time.time_ns()//1_000_000 < inputs.original_expiry_unix_ms, D.REFUSED_DEADLINE)
    budget.check()
    return raw


def compare(source, candidate, observation):
    """Return unchanged W6 preimage bytes only after exact full-result equality."""
    from mesh.runtime.fleet_native_fold_worker import NativeFoldObservation
    from mesh.runtime.fleet_native_recompute import RESULT_TYPES
    from mesh.runtime.promotion_adoption import BlockInstallState
    require(type(observation) is NativeFoldObservation and type(observation.training) in RESULT_TYPES and
        type(observation.state) is BlockInstallState, D.REFUSED_BINDING)
    raw = preflight(source, candidate)
    require(observation.input_digest == ids.sha256(source.manifest), D.REFUSED_DIGEST)
    result = observation.training.validate()
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    packet = CONTRIBUTION.decode(envelope.open_envelope(source.inputs.packet)['body'])
    require(result.optimizer_committed and result.after['digest'] == packet['rng_context'] and
        result.after['steps'] == source.inputs.source_step and result.actual_tokens == packet['actual_tokens'],
        D.REFUSED_DIGEST)
    state = observation.state
    require(state.block == candidate.prepared.block and state.geometry == candidate.prepared.geometry and
        state.to_bytes() == candidate.prepared.raw and
        state.rank_digests() == candidate.prepared.rank_digests, D.REFUSED_DIGEST,
        'complete native numerical fold differs from the independent full W6 candidate')
    # Reauthenticate after full byte/rank comparison; neither a late source
    # change nor cancellation can release the earlier preimage as success.
    require(preflight(source, candidate) == raw, D.PAYLOAD_FORK)
    return raw
