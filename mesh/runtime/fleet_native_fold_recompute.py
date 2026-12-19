"""Independent native training replay followed by the original owner fold.

The input is prepared from E's original positive T2/T5 read, not a claimant's
fold output. Fixed installed factories restore and replay G's original native
inputs on private objects. Full numerical and owner readbacks must agree with
the original G source before any fold. The result is prospective state only.
This numerical leg does not authenticate a worker assignment, issue W6, sign,
publish, install or open TrainerMounts. A qualified isolated recipient must
retain the original source/assignment and effect checks around this call.
"""
from dataclasses import dataclass
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class NativeFoldInputs:
    run: bytes
    assignment: bytes
    parent: bytes
    trained: bytes
    packet: bytes
    payload: bytes
    aggregation: bytes
    evidence: tuple
    source_step: int
    activation_step: int
    update_id: str
    original_expiry_unix_ms: int

    def operands(self, boundary):
        """Decode input-only bytes; they grant no source or execution authority."""
        from mesh.control.native_training_policy import BLOCK_POLICY, validate
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
        from mesh.runtime.fleet_native_block_contribution import manifest
        from mesh.runtime.fleet_native_pages import state, policy
        from mesh.runtime.owner_assignment import BlockAssignment
        boundary()
        require(type(self.run) is bytes and 0 < len(self.run) <= S.CONTROL_BYTES,
            D.REFUSED_LIMIT)
        run = S.RUN_OBJECTS.decode(self.run)
        require(validate(run) == BLOCK_POLICY and type(self.assignment) is bytes and
            0 < len(self.assignment) <= S.BULK_BYTES and
            all(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES for raw in
                (self.parent, self.packet, self.payload, self.aggregation)) and
            type(self.trained) is bytes and 0 < len(self.trained) <= policy(run)['max_state_bytes'],
            D.REFUSED_LIMIT)
        require(type(self.source_step) is int and 0 <= self.source_step <= cbor.UINT64_MAX and
            type(self.activation_step) is int and self.source_step <= self.activation_step <= cbor.UINT64_MAX and
            type(self.update_id) is str and 0 < len(self.update_id) <= 256 and
            type(self.original_expiry_unix_ms) is int and
            time.time_ns()//1_000_000 < self.original_expiry_unix_ms <= cbor.UINT64_MAX,
            D.REFUSED_DEADLINE)
        assignment, head = BlockAssignment.from_bytes(self.assignment), E.HEAD.decode(self.parent)
        body = CONTRIBUTION.decode(envelope.open_envelope(self.packet)['body'])
        root, aggregation = manifest(self.payload, run), S.AGGREGATION_SET.decode(self.aggregation)
        if 'native_fold_round' in run:
            from mesh.control.native_fold_round import coordinates
            require((self.activation_step, self.update_id) == coordinates(run, parent=self.parent,
                aggregation=self.aggregation, packet=self.packet, source_step=self.source_step), D.REFUSED_DIGEST)
        subject = body['participant_id'], body['incarnation']
        require(S.binding_of(body) == S.binding_of(aggregation) == assignment.binding == S.binding_of(run) and
            assignment.blocks_for(*subject) == (head['block'],) and
            (head['term'], head['fold_seq']) == (1, 1) and
            (body['frag'], body['base_version'], body['version'], body['staleness']) ==
                (head['block'], 0, 1, 0) and type(body['rng_context']) is bytes and len(body['rng_context']) == 32 and
            body['actual_tokens'] > 0 and ids.cid(self.payload) == body['payload_cid'] and
            ids.sha256(self.payload) == body['payload_digest'] and
            (root['participant_id'], root['incarnation'], root['block'], root['sequence']) ==
                (*subject, head['block'], body['sequence']), D.REFUSED_BINDING)
        own = assignment.own(head['block'])
        require((own['holder_pid'], own['holder_inc'], own['term'], own['state']) == (*subject, 1, 'ACTIVE') and
            len(assignment.composer_map[subject]) == 1, D.REFUSED_TERM)
        from mesh.control.native_fold_round import first_trained_generation
        filtered = cbor.encode([ids.cid(self.packet)])
        require((aggregation['object_id'], aggregation['term'], aggregation['round_id']) ==
            (str(head['block']), first_trained_generation(run), 2) and aggregation['policy_cid'] == ids.cid(cbor.encode(run['aggregation_policy'])) and
            len(aggregation['entries']) == 1 and aggregation['accepted_set_cid'] == ids.cid(filtered) and
            aggregation['accepted_set_digest'] == ids.sha256(filtered), D.REFUSED_DIGEST)
        entry, = aggregation['entries']
        require(type(entry['weight']) is int and entry['weight'] > 0 and
            (entry['participant_id'], entry['incarnation'], entry['sequence'], entry['packet_digest'],
                entry['actual_tokens']) == (*subject, body['sequence'], ids.sha256(self.packet), body['actual_tokens']) and
            aggregation['decisions'] == [dict(packet_digest=ids.sha256(self.packet), participant_id=subject[0],
                incarnation=subject[1], status=int(D.OK), weight=entry['weight'])], D.REFUSED_CAPACITY)
        expected = [(r['layer'], r['expert']) for r in root['rows']]
        require(type(self.evidence) is tuple and len(self.evidence) == len(expected) and
            tuple(k for k, _ in self.evidence) == tuple(expected), D.REFUSED_BINDING)
        evidence = {}
        from mesh.runtime.fleet_native_contribution import MAX_PAYLOAD, MAX_RETAINED_BYTES
        total = 0
        for (key, raw), row in zip(self.evidence, root['rows'], strict=True):
            boundary()
            require(type(key) is tuple and len(key) == 2 and all(type(n) is int for n in key) and
                type(raw) is bytes and 0 < len(raw) <= MAX_PAYLOAD and
                len(raw) == row['size'] and ids.cid(raw) == row['cid'], D.REFUSED_DIGEST)
            total += len(raw)
            require(total <= MAX_RETAINED_BYTES, D.REFUSED_LIMIT)
            artifact = FederatedHeadEvidence.from_bytes(raw)
            m, composer = artifact.manifest, assignment.composer_map[subject][0]
            require((m.run_id, m.key.layer_index, m.key.expert_id, m.composer_id, m.snapshot_sequence,
                m.source_step) == (run['run_id'], *key, composer, body['sequence'], self.source_step), D.REFUSED_BINDING)
            evidence[key] = tuple(artifact if i == composer else None for i in range(128))
        original = state(self.trained, run, head['block'])
        from mesh.runtime.fleet_native_state import pin
        require(assignment.geometry == original.geometry and len(assignment.geometry.slots) == 2112 and
            assignment.geometry.rank_count == 1 and len(assignment.composer_map) == 128 and
            original.to_bytes() == pin(original, run, self.parent).to_bytes(), D.REFUSED_PREDECESSOR)
        boundary()
        return run, assignment, original, evidence, body


@dataclass(frozen=True)
class RecomputedNativeFold:
    training: object
    numerical: object
    state: object


def recompute(inputs, job, *, read, root, deadline, cancel=None, recheck):
    """Recipient numerical leg. No caller-supplied factory or result is used.

    ``recheck`` belongs to the recipient's original authenticated dispatch,
    under this same deadline. An observation is not that dispatch or W6.
    This first version requires the replay source and canonical worker class
    to match; a mixed source never silently runs the other class's recipe.
    """
    require(type(inputs) is NativeFoldInputs and callable(read) and callable(recheck) and
        type(inputs.original_expiry_unix_ms) is int, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    def boundary():
        budget.check()
        require(time.time_ns()//1_000_000 < inputs.original_expiry_unix_ms, D.REFUSED_DEADLINE)
        recheck()
        budget.check()
    run, assignment, original, evidence, body = inputs.operands(boundary)
    from mesh.runtime.fleet_native_recompute_factories import input_fields, spark, mlx
    require(S.RUN_OBJECTS.encode(input_fields(job)) == inputs.run and job['assignment'] == inputs.assignment and
        (job['participant_id'], job['incarnation']) == (body['participant_id'], body['incarnation']), D.REFUSED_BINDING)
    if 'opening_head' in job:
        require(job['opening_head'] == inputs.parent, D.REFUSED_PREDECESSOR)
    mode = run['recompute_policy']
    require(mode['mode'] == 'canonical-recompute' and mode['canonical_class'] == job['capacity_class'],
        D.REFUSED_POLICY, 'the independently signed canonical class must select the native factory')
    output = []
    def observed(native, training, accepted):
        from mesh.runtime.fleet_native_recompute import RESULT_TYPES
        require(not output and type(training) in RESULT_TYPES and
            training.after['digest'] == body['rng_context'] and training.after['steps'] == inputs.source_step and
            training.actual_tokens == body['actual_tokens'] and training.optimizer_committed,
            D.REFUSED_DIGEST, 'canonical native replay differs from the complete original G result')
        boundary()
        if job['capacity_class'] == 'spark-gb10-128':
            result = _spark(native, accepted, run, assignment, original, evidence, inputs, budget, boundary)
        else:
            result = _mlx(native, accepted, run, assignment, original, evidence, inputs, budget, boundary)
        from mesh.runtime.native_fold_intake import block_vectors
        from mesh.runtime.native_trained_intake import publication_state
        vectors = block_vectors(run, numerical=result, assignment=assignment, packet=inputs.packet,
            payload=inputs.payload, parent=inputs.parent, boundary=boundary)
        state = publication_state(run, numerical=result, assignment=assignment, packet=inputs.packet,
            payload=inputs.payload, evidence=evidence, aggregation=inputs.aggregation, parent=inputs.parent,
            original_vectors=vectors, boundary=boundary)
        boundary()
        output.append(RecomputedNativeFold(training, result, state))
    factory = spark if job['capacity_class'] == 'spark-gb10-128' else mlx
    training = factory(job, read=read, root=root, boundary=boundary, after_recompute=observed)
    boundary()
    require(len(output) == 1 and output[0].training == training, D.REFUSED_DIGEST)
    return output[0]


def _kwargs(inputs, evidence, assignment, body):
    subject = body['participant_id'], body['incarnation']
    return dict(block_evidence=evidence, source_step=inputs.source_step, activation_step=inputs.activation_step,
        update_id=inputs.update_id, min_participants=1, required_participants=set(assignment.composer_map[subject]))


def _spark(native, accepted, run, assignment, original, evidence, inputs, budget, boundary):
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.runtime.fleet_native_spark import AcceptedSpark
    from mesh.runtime.fleet_native_owner import NativeOwnerLedger, SparkBlockOwner
    from mesh.runtime.fleet_native_spark_owner_checkpoint import NAME, SparkOwnerCheckpoint
    from mesh.runtime.fleet_native_block_fold import prepare_spark
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    import torch
    require(type(native) is SparkAttachment and type(accepted) is AcceptedSpark and
        accepted.recipe.get('v') == 2 and accepted.artifacts.run == run, D.REFUSED_POLICY)
    b = native.backend
    objects, bridge = b.bindings.state_objects, b.bindings.numerics.bridge
    ledger = objects.get('owner_ledger')
    require(type(ledger) is NativeOwnerLedger and type(objects.get(NAME)) is SparkOwnerCheckpoint and
        objects[NAME].coordinator is bridge.coordinator and objects[NAME].bridge is bridge and
        objects[NAME].ledger is ledger and objects[NAME].run == run, D.REFUSED_BINDING)
    with b._safe_point():
        b._usable(); b.require_optimizer_boundary(); b.permission(); boundary()
        owner = SparkBlockOwner(bridge.coordinator, bridge=bridge, run=run, geometry=assignment.geometry,
            read_router=ledger.read_router, install_router=ledger.install_router,
            read_intake=ledger.read_intake, install_intake=ledger.install_intake,
            fold_policy=accepted.recipe['owner_fold'])
        require(owner.capture_block(original.block, head_bytes=inputs.parent).to_bytes() == original.to_bytes(),
            D.REFUSED_DIGEST, 'independently replayed full native owner differs from original G')
        device = bridge.coordinator.runtimes[0].state.device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        body = CONTRIBUTION.decode(envelope.open_envelope(inputs.packet)['body'])
        with torch.random.fork_rng(devices=devices):
            result = prepare_spark(owner, original, assignment, **_kwargs(inputs, evidence, assignment, body),
                boundary=boundary, deadline=budget.deadline)
        require(owner.capture_block(original.block, head_bytes=inputs.parent).to_bytes() == original.to_bytes(),
            D.REFUSED_DIGEST)
        boundary()
        return result


def _mlx(native, accepted, run, assignment, original, evidence, inputs, budget, boundary):
    from mesh.participant.backends.mlx_model import CanonicalExport
    from mesh.participant.backends.mlx_native.session import ResidentSession
    from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
    from mesh.runtime.fleet_native_block_fold import prepare_mlx
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    # The fixed MLX replay factory verifies this resident recipe against the
    # signed common/class projection immediately before invoking this callback.
    require(type(native) is ResidentSession and type(accepted) is CanonicalExport and
        type(native.owner) is MLXBlockOwner and native.owner.session is native and native.owner.run == run and
        accepted.recipe == native.recipe,
        D.REFUSED_BINDING)
    owner = native.owner
    require(owner.capture_block(original.block, head_bytes=inputs.parent).to_bytes() == original.to_bytes(),
        D.REFUSED_DIGEST, 'independently replayed full native owner differs from original G')
    body = CONTRIBUTION.decode(envelope.open_envelope(inputs.packet)['body'])
    result = prepare_mlx(owner, original, assignment, **_kwargs(inputs, evidence, assignment, body),
        boundary=boundary, deadline=budget.deadline)
    require(owner.capture_block(original.block, head_bytes=inputs.parent).to_bytes() == original.to_bytes(),
        D.REFUSED_DIGEST)
    boundary()
    return result
