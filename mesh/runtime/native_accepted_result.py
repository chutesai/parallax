"""Read E's complete committed packet set at the learner's native safe point."""
from mesh.control import schema as S
from mesh.runtime import native_fold_observation_store as observations
from mesh.runtime.fleet_native_opening_numerical import enabled
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def read(cut, *, block, expected_head=None):
    """Authenticate the retained set, W6 result and participant at one accepted head."""
    from mesh.runtime.native_first_proof import rows as first_rows
    from mesh.runtime.native_trained_w6 import rows_for_run

    run = cut._run
    require(enabled(run) and 'native_fold_round' in run, D.REFUSED_POLICY)
    cut._participant_fences()
    own = cut.ownership(block)
    require((own.value['holder_pid'], own.value['holder_inc'], own.value['term'], own.value['state']) ==
            (cut.participant_id, cut.incarnation, 1, 'ACTIVE'), D.REFUSED_TERM)
    # This verifies the original candidate, signed frames and both replica receipts.
    head = cut.head(block)
    require(expected_head is None or expected_head == ids.cid(head.raw), D.HEAD_BELOW_FLOOR)
    seq = head.value['fold_seq']
    require(head.value['term'] == 1 and seq in (1, 2), D.REFUSED_PREDECESSOR)
    home = head.proof.partition
    def record(key, schema):
        return cut.record('ownership', key, schema, partition=home)

    aggregate = record(S.rest('aggregation', block, seq), S.AGGREGATION_SET)
    value = aggregate.value
    root = record(S.rest('root', 'aggregation', block), S.RETENTION_ROOT).value
    require(S.binding_of(value) == cut.binding and
            (value['object_id'], value['round_id'], value['term'], value['policy_cid']) ==
            (str(block), seq, seq, ids.cid(cbor.encode(run['aggregation_policy']))) and
            (root['object'], root['root_kind'], root['term'], root['pin_generation'], root['cid'],
             root['source_decision']) == (str(block), 'aggregation', seq, seq, ids.cid(aggregate.raw),
                                          ids.sha256(aggregate.raw)), D.REFUSED_RECEIPT)
    accepted = S.aggregation_accepted_bytes(value['entries'])
    label = 'aggregation-list' if value['entries'] else 'consumed-vector'
    require(dict(cid=root['cid'], record='aggregation-set') in cut._dependencies and
            dict(cid=value['accepted_set_cid'], record=label) in cut._dependencies, D.REFUSED_RECEIPT)
    require(cut.blob(root['cid']) == aggregate.raw and cut.blob(value['accepted_set_cid']) == accepted
            and ids.sha256(accepted) == value['accepted_set_digest'], D.REFUSED_DIGEST)
    packet = b''
    if seq == 1:
        keys = first_rows(block)
        require(value['entries'] == value['decisions'] == head.value['consumed_vector'] == [],
                D.REFUSED_RECEIPT)
    else:
        run_cid = cut._head['run_object_cid']
        keys = rows_for_run(run_cid, block)
        source = record(observations.keys(run_cid, block)[1], cbor)
        query, original = observations.original(source.raw)
        require(original is not None and query['block'] == block, D.REFUSED_RECEIPT)
        previous = S.AGGREGATION_SET.decode(original)
        require(value['source_revision'] >= previous['source_revision'] and
                S.AGGREGATION_SET.encode(dict(value, source_revision=previous['source_revision'])) == original,
                D.REFUSED_PREDECESSOR)
        packet = query['packet']
        require(accepted == cbor.encode([ids.cid(packet)]) and len(value['entries']) == 1,
                D.REFUSED_DIGEST)
        entry, = value['entries']
        require((entry['participant_id'], entry['incarnation']) == (cut.participant_id, cut.incarnation)
                and entry['weight'] > 0 and head.value['consumed_vector'] ==
                [dict(stream_id=cut.participant_id, seq=entry['sequence'])], D.REFUSED_BINDING)
        from mesh.runtime.fleet_native_training_receipt import accepted as training_receipt
        from mesh.runtime.native_fold_packet import original as checkpoint_original
        evidence = training_receipt(cut, entry['sequence'], 'ownership')
        require(evidence is not None and evidence['observed']['actual_tokens'] == entry['actual_tokens']
                and query['original'] == checkpoint_original(evidence['checkpoint']),
                D.REFUSED_RECEIPT)
    require(record(keys.filtered_set, cbor).raw == accepted and
            record(keys.consumed_vector, cbor).raw == cbor.encode(head.value['consumed_vector']), D.REFUSED_DIGEST)
    cut._participant_fences()
    cut._check_current()
    cut.budget.check()
    return dict(record=aggregate.raw, packet=packet, head_cid=ids.cid(head.raw), source_head_cid=cut.head_cid)


def owned_block(cut):
    blocks = [row['block'] for row in cut._run['native_initialization']['owners'] if
              (row['participant_id'], row['incarnation']) == (cut.participant_id, cut.incarnation)]
    require(len(blocks) == 1, D.REFUSED_ROLE)
    return blocks[0]
