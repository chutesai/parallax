"""W6 inputs for the first trained native head from an independently signed fold observation."""
from dataclasses import dataclass

from mesh.control import native_replay_job as J, schema as S
from mesh.control.native_checkpoint_source import source as checkpoint_source
from mesh.control.services import native_trained_verifier as trained
from mesh.control.services.native_initial_verifier import selection
from mesh.runtime.backbone.dyn_handlers.publication import HEAD
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.fleet_native_fold_observation import MAX_RECORD, RECORD, verify
from mesh.runtime.fleet_native_initial import prepare_observed_state
from mesh.runtime.fleet_proofs import CandidateInputs
from mesh.runtime.join_control_pack import require
from mesh.runtime import native_fold_observation_store as store
from mesh.runtime.native_first_proof import IssuedAssignment
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class ObservedFold:
    """Exact readback values authenticated before the W6 state projection."""
    run: bytes
    parent: bytes
    assignment: bytes
    context: bytes
    evidence: bytes
    vector: bytes
    state_cid: bytes
    ranks: tuple

    def __call__(self, inputs, preimage):
        value = S.CANDIDATE_PREIMAGE.decode(preimage)
        return (inputs.run_object_bytes == self.run and inputs.parent_bytes == self.parent
                and inputs.assignment_bytes == self.assignment and inputs.assignment_source_bytes == self.context
                and inputs.evidence_bytes == inputs.filtered_set_bytes == self.evidence
                and inputs.consumed_vector_bytes == self.vector and value['state_cid'] == self.state_cid
                and value['state_digest'] == self.state_cid[len(ids.CID_PREFIX):]
                and tuple(value['rank_digests']) == self.ranks)


def inputs(initial, reads, block, *, grants, parent, state, owner_key, verifier_key):
    """Use the actual immutable cohort, including E's original input and G completion."""
    from mesh.runtime.fleet_native_handoff import geometry
    from mesh.runtime.native_fold_source import validate
    run = initial.run
    selected, assignment, context = selection(initial, block, sequence=2)
    require(ids.participant_id(owner_key) == initial.owners[block]['participant_id']
            and ids.participant_id(verifier_key) == selected['participant_id']
            and state.geometry == geometry(run) and state.block == block, D.REFUSED_BINDING)
    ak, ik, pk, _ = store.keys(initial.run_cid, block)
    a, i, p = (reads.get(k) for k in (ak,ik,pk))
    require(a is not None and i is not None and p is not None and p.value == parent, D.REFUSED_RECEIPT)
    query, _ = store.original(i.value)
    validate(query)
    require(query['block'] == block, D.REFUSED_BINDING)
    store.receipt(run, initial.run_cid, reads, block, query, a.value, parent)
    trained.receipt(reads, initial, block, parent, assignment, context)
    job = J.job(envelope.verify(J.JOB, query['original']['job'], owner_key).body, run)
    packet = CONTRIBUTION.decode(envelope.verify('trunk-contribution', query['packet'], owner_key).body_bytes)
    require(job['run_object_cid'] == initial.run_cid, D.REFUSED_POLICY)
    checkpoint, expected = checkpoint_source(grants, run, participant_id=job['participant_id'],
                                            incarnation=job['incarnation'], sequence=job['sequence'])
    require(envelope.verify(J.OBSERVATION, checkpoint['observation'], verifier_key).body_bytes == cbor.encode(expected),
            D.REFUSED_DIGEST)
    observation = envelope.verify(RECORD, a.value, verifier_key, max_size=MAX_RECORD).body
    require(type(observation) is dict and ids.is_cid(observation.get('source_head_cid'))
            and ids.is_cid(observation.get('input_root')), D.REFUSED_BINDING)
    measured = verify(a.value, verifier_key, run=run, query=query, head=observation['source_head_cid'],
                      parent=parent, assignment=assignment, checkpoint=checkpoint, expected=expected,
                      input_root=observation['input_root'], state=state)
    return _candidate(run, parent, query['packet'], packet, state, assignment, context, verifier_key, measured)


def _candidate(run, parent, signed_packet, packet, state, assignment, context, verifier_key, measured):
    """Build the receiver from bytes already verified against the qualified independent readback."""
    block = state.block
    head = HEAD.decode(parent)
    require((head['block'], head['term'], head['fold_seq'], head['consumed_vector']) == (block,1,1,[])
            and head['consumed_vector_cid'] == ids.cid(cbor.encode([])), D.REFUSED_PREDECESSOR)
    require(measured['state_cid'] == ids.cid(state.to_bytes()) and measured['rank_digests'] == list(state.rank_digests())
            and measured['parent_cid'] == ids.cid(parent) and measured['assignment_cid'] == ids.cid(assignment)
            and measured['packet_cid'] == ids.cid(signed_packet), D.REFUSED_DIGEST)
    vector = cbor.encode([dict(stream_id=packet['participant_id'], seq=packet['sequence'])])
    evidence = cbor.encode([ids.cid(signed_packet)])
    lineage = cbor.encode(dict(**S.binding_of(run), block=block, head_digest=ids.sha256(parent), term=1, fold_seq=1))
    prepared = prepare_observed_state(state, state, vector, lineage, ids.cid(vector))
    raw = S.RUN_OBJECTS.encode(run)
    execution = ObservedFold(raw, parent, assignment, context, evidence, vector, measured['state_cid'],
                             tuple(measured['rank_digests']))
    return CandidateInputs(raw, 'fold', str(block), 1, 2, run['standby_policy']['standby_generation'], parent,
                           evidence, vector, evidence, assignment, context, prepared, verifier_key,
                           IssuedAssignment(assignment,context), execution)
