"""Join a signed whole-block input to every actual native bridge ledger.

The v4 training packet has ONE participant stream covering all 16/17 FHE
rows. Per-slot publication keeps its original distinct-stream check. This
adapter is selected only by the separately signed whole-block policy, and
requires both independent external observations. It returns prospective
bytes, never a W6 proof, receipt, publication decision or install permission.
"""
import struct

from mesh.control import schema as S
from mesh.control.native_training_policy import BLOCK_POLICY, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def publication_state(run, *, numerical, assignment, packet, payload, evidence,
                      aggregation, parent, original_vectors, boundary):
    require(callable(boundary), D.REFUSED_BINDING)
    boundary()
    from mesh.runtime.fleet_formats import tensors as V
    with V.unpacking_scope(), cbor.decoding_scope():
        result = _publication_state(run, numerical=numerical, assignment=assignment, packet=packet,
            payload=payload, evidence=evidence, aggregation=aggregation, parent=parent,
            original_vectors=original_vectors, boundary=boundary)
    boundary()
    return result


def _publication_state(run, *, numerical, assignment, packet, payload, evidence,
                       aggregation, parent, original_vectors, boundary):
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD, vector
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from mesh.runtime.fleet_formats import adapters as A, tensors as V
    from mesh.runtime.fleet_native_block_contribution import manifest
    from mesh.runtime.fleet_native_block_fold import PreparedBlockFold
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState

    require(validate(run) == BLOCK_POLICY and type(numerical) is PreparedBlockFold and
        type(assignment) is BlockAssignment and type(evidence) is dict and
        type(packet) is bytes and 0 < len(packet) <= S.CONTROL_BYTES and
        type(payload) is bytes and 0 < len(payload) <= S.CONTROL_BYTES and
        type(parent) is bytes and type(aggregation) is bytes and
        type(original_vectors) is dict and set(original_vectors) ==
            {'consumed_sequences', 'evidence_watermarks'} and
        all(type(v) is bytes for v in original_vectors.values()), D.REFUSED_BINDING)
    numerical._combined()  # Complete, unique source-coherent real folds/artifacts.
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    source = numerical.source
    require(type(source) is BlockInstallState and source.geometry == assignment.geometry and
        assignment.binding == S.binding_of(run) and len(source.geometry.slots) == 2112 and
        source.geometry.rank_count == 1, D.REFUSED_BINDING)
    head, body, root, accepted = (HEAD.decode(parent),
        CONTRIBUTION.decode(envelope.open_envelope(packet)['body']), manifest(payload, run),
        S.AGGREGATION_SET.decode(aggregation))
    subject = body['participant_id'], body['incarnation']
    own = assignment.own(source.block)
    require(S.binding_of(body) == S.binding_of(accepted) == S.binding_of(run) and
        assignment.blocks_for(*subject) == (source.block,) and own['state'] == 'ACTIVE' and
        (own['holder_pid'], own['holder_inc'], own['term']) == (*subject, 1) and
        (head['block'], head['term'], head['fold_seq']) == (source.block, 1, 1) and
        (body['frag'], body['base_version'], body['version'], body['staleness']) ==
            (source.block, 0, 1, 0) and
        (root['participant_id'], root['incarnation'], root['block'], root['sequence']) ==
            (*subject, source.block, body['sequence']) and
        ids.cid(payload) == body['payload_cid'] and ids.sha256(payload) == body['payload_digest'],
        D.REFUSED_PREDECESSOR)
    composers = assignment.composer_map[subject]
    require(len(composers) == 1 and 0 <= composers[0] < 128, D.REFUSED_BINDING)
    from mesh.control.native_fold_round import first_trained_generation
    composer, = composers
    require((accepted['object_id'], accepted['term'], accepted['round_id']) ==
        (str(source.block), first_trained_generation(run), 2) and len(accepted['entries']) == 1 and
        accepted['policy_cid'] == ids.cid(cbor.encode(run['aggregation_policy'])), D.REFUSED_BINDING)
    entry, = accepted['entries']
    filtered = cbor.encode([ids.cid(packet)])
    require(type(entry['weight']) is int and entry['weight'] > 0 and
        (entry['participant_id'], entry['incarnation'], entry['sequence'], entry['packet_digest'],
            entry['actual_tokens']) == (*subject, body['sequence'], ids.sha256(packet), body['actual_tokens']) and
        accepted['accepted_set_cid'] == ids.cid(filtered) and
        accepted['accepted_set_digest'] == ids.sha256(filtered), D.REFUSED_DIGEST)
    require(accepted['decisions'] == [dict(packet_digest=ids.sha256(packet),
        participant_id=subject[0], incarnation=subject[1], status=int(D.OK), weight=entry['weight'])],
        D.REFUSED_DIGEST)

    previous = head['consumed_vector']
    prior = vector(previous)
    require(prior.get(subject[0], -1) < body['sequence'], D.REFUSED_REPLAY)
    prior[subject[0]] = body['sequence']
    external = cbor.encode(cbor.sorted_iarray([dict(stream_id=p, seq=s) for p, s in prior.items()],
        ('stream_id',)))
    vector(cbor.decode(external))
    require(original_vectors['consumed_sequences'] == original_vectors['evidence_watermarks'] == external,
        D.REFUSED_DIGEST, 'both original block intake observations are required')
    lineage = cbor.encode(dict(**S.binding_of(run), block=source.block,
        head_digest=ids.sha256(parent), term=1, fold_seq=1))
    def global_(state, name):
        rows = [(l, e, raw) for l, e, raw in state._rows(state.component(name)) if l is None]
        require(len(rows) == 1 and rows[0][:2] == (None, None), D.REFUSED_BINDING)
        return rows[0][2]
    require(global_(source, 'publication_lineage') == lineage and
        global_(source, 'consumed_sequences') == global_(source, 'evidence_watermarks') ==
            cbor.encode(previous), D.REFUSED_PREDECESSOR)

    expected = {(l, e) for b, l, e in source.geometry.slots if b == source.block}
    rows = {(r['layer'], r['expert']):r for r in root['rows']}
    require(set(rows) == set(evidence) == expected and len(expected) in (16, 17), D.REFUSED_BINDING)
    state = numerical.numerical_state()
    require(len({(f.round.source_step, f.round.activation_step, f.round.update_id)
        for f in numerical.folds}) == 1, D.REFUSED_BINDING)
    if 'native_fold_round' in run:
        from mesh.control.native_fold_round import coordinates
        first = numerical.folds[0].round
        require((first.activation_step, first.update_id) == coordinates(run, parent=parent,
            aggregation=aggregation, packet=packet, source_step=first.source_step), D.REFUSED_DIGEST)
    for fold in numerical.folds:
        boundary()
        key, = fold.rows
        incoming, row = evidence[key], rows[key]
        require(type(incoming) is tuple and len(incoming) == 128 and
            all(a is None for i, a in enumerate(incoming) if i != composer) and
            type(incoming[composer]) is FederatedHeadEvidence, D.REFUSED_BINDING)
        artifact = incoming[composer]
        raw, m = artifact.to_bytes(), artifact.manifest
        output = fold.artifact.manifest
        require((output.run_id, output.key.layer_index, output.key.expert_id, output.writer_term,
            output.source_step, output.activation_step, output.update_id) ==
            (run['run_id'], *key, 1, fold.round.source_step, fold.round.activation_step, fold.round.update_id),
            D.REFUSED_BINDING)
        require(ids.cid(raw) == row['cid'] and len(raw) == row['size'] and
            (m.run_id, m.key.layer_index, m.key.expert_id, m.composer_id, m.snapshot_sequence) ==
                (run['run_id'], *key, composer, body['sequence']) and
            m.source_step == fold.round.source_step and
            fold.round.evidence_digests == tuple(ids.sha256(raw) if i == composer else b'' for i in range(128)) and
            fold.round.sequences == tuple(body['sequence'] if i == composer else -1 for i in range(128)),
            D.REFUSED_DIGEST)
        before = A.slot_values(source, *key)['restart_book']['bridge']['_consumed_evidence_sequences']
        after = A.slot_values(state, *key)['restart_book']['bridge']['_consumed_evidence_sequences']
        require(before is None or type(before) is V.TensorBytes and before.dtype == 'int64' and
            before.shape == (128,), D.REFUSED_BINDING)
        require(type(after) is V.TensorBytes and after.dtype == 'int64' and after.shape == (128,),
            D.REFUSED_BINDING)
        old = [-1]*128 if before is None else list(struct.unpack('<128q', before.data))
        require(all(n >= -1 for n in old) and old[composer] < body['sequence'] and
            all(n == -1 for i, n in enumerate(old) if i != composer), D.REFUSED_REPLAY,
            'first native block intake cannot relabel other original composer streams')
        old[composer] = body['sequence']
        require(after.data == struct.pack('<128q', *old), D.REFUSED_REPLAY,
            'actual full bridge consumption differs from the original block packet')

    components = {name:{None if l is None else (l, e):raw
        for l, e, raw in state._rows(state.component(name))} for name in BLOCK_COMPONENTS}
    for name, raw in original_vectors.items():components[name][None] = raw
    result = BlockInstallState.create(state.geometry, state.block, components)
    result.check_consumed_vector(ids.cid(external))
    return result
