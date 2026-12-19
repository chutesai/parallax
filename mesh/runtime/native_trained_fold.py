"""Native owner proposals through the installed MAC and original safe point.

The trainer sees only immutable bytes from its supervisor and E's original
authenticated whole-set query. No control store, transaction or relay source
object enters the rank. A proposal is not W6, an E receipt or an install permit.
"""
from dataclasses import dataclass
import math
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class NativeTrainedFold:
    head: bytes
    packet: bytes
    aggregation: bytes
    set_identity: bytes
    numerical: object
    run_bytes: bytes
    assignment_bytes: bytes
    payload: bytes
    evidence_bytes: tuple
    source_budget: object

    def captured_publication_state(self):
        """Use both actual staged intake observations, without caller vectors."""
        from mesh.runtime.native_fold_intake import block_vectors
        from mesh.runtime.owner_assignment import BlockAssignment
        require(type(self.source_budget) is ReadBudget, D.REFUSED_BINDING)
        run = S.RUN_OBJECTS.decode(self.run_bytes)
        vectors = block_vectors(run, numerical=self.numerical,
            assignment=BlockAssignment.from_bytes(self.assignment_bytes), packet=self.packet,
            payload=self.payload, parent=self.head, boundary=self.source_budget.check)
        return self.block_publication_state(original_vectors=vectors)

    def publication_state(self, *, stream_ids, original_vectors):
        # Actual independent bridge observations and original stream names
        # remain mandatory. An aggregation record cannot fabricate intake.
        return self.numerical.publication_state(stream_ids=stream_ids,
            original_vectors=original_vectors)

    def block_publication_state(self, *, original_vectors):
        """Signed whole-block stream grammar; still only prospective bytes."""
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
        from mesh.runtime.native_trained_intake import publication_state
        from mesh.runtime.owner_assignment import BlockAssignment
        require(type(self.source_budget) is ReadBudget, D.REFUSED_BINDING)
        self.source_budget.check()
        return publication_state(S.RUN_OBJECTS.decode(self.run_bytes), numerical=self.numerical,
            assignment=BlockAssignment.from_bytes(self.assignment_bytes), packet=self.packet,
            payload=self.payload, evidence={key:tuple(FederatedHeadEvidence.from_bytes(raw) if raw else None
                for raw in rows) for key, rows in self.evidence_bytes}, aggregation=self.aggregation,
            parent=self.head, original_vectors=original_vectors, boundary=self.source_budget.check)


def preview(fleet, packet, *, block, deadline, peer=None):
    """One original authenticated E query; retain unknown owner RPC identities."""
    from mesh.runtime.fleet_provider import RankFleetProvider
    from mesh.runtime.fleet_native_job_transport import send_original
    require(type(fleet) is RankFleetProvider and type(packet) is bytes and
        0 < len(packet) <= S.CONTROL_BYTES and type(block) is int and 0 <= block < 128,
        D.REFUSED_BINDING)
    budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
    budget.check()
    body = dict(kind='native-trained-set', block=block, packet=packet)
    raw = cbor.encode(body)
    retained = [p for p in fleet.pending() if
        (p['service'], p['method'], p['raw']) == ('DynPublication', 'Ack', raw)]
    require(len(retained) <= 1, D.UNKNOWN_COMMIT)
    if retained:
        pending, = retained
        require(cbor.from_f64be(pending['deadline']) <= deadline, D.PAYLOAD_FORK)
    else:
        pending = fleet.prepare('DynPublication', 'Ack', body, deadline=deadline)
    reply = send_original(fleet, pending, peer=peer)
    require(reply['status'] == int(D.OK), D(reply['status']))
    value = cbor.decode(reply['body'])
    require(type(value) is dict and set(value) == {'v','source_head_cid','set_identity','record'} and
        type(value['v']) is int and value['v'] == 1 and ids.is_cid(value['source_head_cid']) and
        type(value['set_identity']) is bytes and len(value['set_identity']) == 32 and
        type(value['record']) is bytes and len(value['record']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    record = S.AGGREGATION_SET.decode(value['record'])
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    original = CONTRIBUTION.decode(envelope.open_envelope(packet)['body'])
    subject = fleet.client.context['participant_id'], fleet.client.context['incarnation']
    require(S.binding_of(record) == S.binding_of(original) == S.binding_of(fleet.run) and
        record['object_id'] == str(block) and record['round_id'] == 2 and
        (original['participant_id'], original['incarnation'], original['frag']) == (*subject, block),
        D.REFUSED_BINDING)
    # Consume a DEFINITE successful pure query even when its genuine admission
    # result is zero. UNKNOWN and malformed responses above keep their handle.
    budget.check()
    fleet.retire(pending)
    entries = record['entries']
    require(len(entries) == 1 and entries[0]['weight'] > 0, D.REFUSED_CAPACITY,
        'original native admission is not positively weighted')
    entry, = entries
    require((entry['participant_id'], entry['incarnation'], entry['sequence'], entry['packet_digest'],
        entry['actual_tokens']) == (*subject, original['sequence'], ids.sha256(packet), original['actual_tokens'])
        and record['accepted_set_cid'] == ids.cid(cbor.encode([ids.cid(packet)])), D.REFUSED_DIGEST)
    return value


def _read(fleet, coordinates, rows, budget):
    """Read exact original FHE members with unchanged per-frame/bulk limits."""
    from mesh.runtime.fleet_native_block_contribution import READ, READ_FRAME_OVERHEAD, READ_PART_OVERHEAD
    from mesh.runtime.fleet_native_contribution import MAX_PAYLOAD, MAX_RETAINED_BYTES, PART_BYTES
    require(type(rows) is dict and 0 < len(rows) <= 17 and all(ids.is_cid(cid) and type(size) is int and
        0 < size <= MAX_PAYLOAD for cid, size in rows.items()) and
        sum(rows.values()) <= MAX_RETAINED_BYTES, D.REFUSED_LIMIT)
    requests = [(cid, offset) for cid, size in rows.items() for offset in range(0, size, PART_BYTES)]
    result = {cid: bytearray() for cid in rows}
    while requests:
        group, size = [], READ_FRAME_OVERHEAD
        while requests and len(group) < 32:
            cid, offset = requests[0]
            cost = min(PART_BYTES, rows[cid]-offset) + READ_PART_OVERHEAD
            if size+cost > S.BULK_BYTES:break
            requests.pop(0);group.append(dict(cid=cid, offset=offset));size += cost
        require(group, D.REFUSED_LIMIT)
        budget.check()
        value = fleet.client.request(READ, dict(coordinates, requests=group), deadline=budget.deadline)
        require(type(value) is dict and set(value) == {'v','parts'} and type(value['v']) is int and
            value['v'] == 1 and type(value['parts']) is list and len(value['parts']) == len(group) and
            len(cbor.encode(value)) <= S.BULK_BYTES, D.REFUSED_BINDING)
        for asked, part in zip(group, value['parts'], strict=True):
            cid, offset = asked['cid'], asked['offset']
            require(type(part) is dict and set(part) == {'cid','offset','size','raw'} and
                part['cid'] == cid and type(part['offset']) is int and part['offset'] == offset and
                type(part['size']) is int and part['size'] == rows[cid] and type(part['raw']) is bytes and
                len(part['raw']) == min(PART_BYTES, rows[cid]-offset) and len(result[cid]) == offset,
                D.REFUSED_DIGEST)
            result[cid].extend(part['raw'])
        budget.check()
    result = {cid: bytes(raw) for cid, raw in result.items()}
    require(all(len(raw) == rows[cid] and ids.cid(raw) == cid for cid, raw in result.items()), D.REFUSED_DIGEST)
    return result


def prepare(fleet, execution, *, block, sequence, activation_step=None, update_id=None, deadline, peer=None):
    """Propose a first native fold; original E/W6 must independently repeat it."""
    from mesh.runtime.fleet_provider import NativeExecution, RankFleetProvider
    from mesh.control.native_training_policy import BLOCK_POLICY, validate
    require(type(fleet) is RankFleetProvider and type(execution) is NativeExecution and
        execution.inputs.run_object == fleet.run and type(block) is int and 0 <= block < 128 and
        type(sequence) is int and 0 < sequence <= fleet.run['replay_window_keys'] and
        type(deadline) in (int,float) and math.isfinite(deadline) and
        validate(fleet.run) == BLOCK_POLICY, D.REFUSED_BINDING)
    if 'native_fold_round' in fleet.run:
        require(activation_step is None and update_id is None, D.REFUSED_BINDING)
    else:
        require(type(activation_step) is int and activation_step >= 0 and type(update_id) is str and
            0 < len(update_id) <= 256, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
    with budget.locked(execution._operations), budget.locked(execution._lock):
        execution._check()
        return _prepare(fleet, execution, block=block, sequence=sequence, activation_step=activation_step,
            update_id=update_id, budget=budget, peer=peer)


def _contribution(fleet, coordinates, model, before, checkpoint, budget):
    """Recover a signed original input without replacing its prepare deadline."""
    from mesh.runtime.fleet_native_block_contribution import PREPARE, PENDING
    budget.check()
    saved = fleet.client.request(PENDING, coordinates, deadline=budget.deadline)
    require(type(saved) is dict and set(saved) == {'pending'} and type(saved['pending']) is list and
        len(saved['pending']) <= 1, D.REFUSED_BINDING)
    body = dict(coordinates, model=model)
    if not saved['pending']:
        return fleet.client.request(PREPARE, body, deadline=budget.deadline)
    # Repeating PREPARE with a new QUERY allocation would fork its retained
    # original request. The existing pure capture reader instead compares
    # EVERY physical byte to original G again, without signing anything.
    from mesh.runtime.fleet_native_owner_capture import OPERATION
    actual = fleet.client.request(OPERATION, body, deadline=budget.deadline)
    require(type(actual) is dict and set(actual) == {'block','sequence','state_digest','rank_digests',
        'original_state_digest','checkpoint_cid','numerical_digest','source_head_cid'} and
        (actual['block'], actual['sequence']) == (coordinates['block'], coordinates['sequence']) and
        actual['state_digest'] == before.state_digest and actual['rank_digests'] == list(before.rank_digests()) and
        actual['checkpoint_cid'] == checkpoint.value['manifest_cid'] and
        actual['numerical_digest'] == checkpoint.observed['after']['digest'] and
        type(actual['original_state_digest']) is bytes and len(actual['original_state_digest']) == 32 and
        ids.is_cid(actual['source_head_cid']), D.REFUSED_DIGEST)
    budget.check()
    return saved['pending'][0]


def _fold_evidence(fleet, coordinates, packet, composer, budget):
    """Read the signed owner's whole contribution through the rank channel."""
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    from mesh.runtime.fleet_native_block_contribution import manifest
    root = _read(fleet, coordinates, {packet['payload_cid']: packet['size']}, budget)[packet['payload_cid']]
    signed = CONTRIBUTION.decode(envelope.open_envelope(packet['signed'])['body'])
    require((ids.cid(root), ids.sha256(root)) == (signed['payload_cid'], signed['payload_digest']),
        D.REFUSED_DIGEST)
    value = manifest(root, fleet.run)
    require((value['participant_id'], value['incarnation'], value['block'], value['sequence']) ==
        (fleet.client.context['participant_id'], fleet.client.context['incarnation'],
         coordinates['block'], coordinates['sequence']), D.REFUSED_BINDING)
    objects = _read(fleet, coordinates, {r['cid']: r['size'] for r in value['rows']}, budget)
    evidence, steps = {}, set()
    for row in value['rows']:
        budget.check()
        artifact = FederatedHeadEvidence.from_bytes(objects[row['cid']])
        m = artifact.manifest
        require((m.run_id, m.key.layer_index, m.key.expert_id, m.composer_id, m.snapshot_sequence) ==
            (fleet.run['run_id'], row['layer'], row['expert'], composer, coordinates['sequence']), D.REFUSED_BINDING)
        steps.add(m.source_step)
        evidence[row['layer'], row['expert']] = tuple(artifact if c == composer else None for c in range(128))
    require(len(steps) == 1, D.REFUSED_BINDING)
    source_step, = steps
    budget.check()
    return root, evidence, source_step


def _prepare(fleet, execution, *, block, sequence, activation_step, update_id, budget, peer):
    from mesh.runtime import fleet_state_pages as P
    from mesh.runtime.fleet_native_block_contribution import PENDING
    from mesh.runtime.fleet_native_block_fold import PreparedBlockFold
    from mesh.runtime.owner_assignment import BlockAssignment, OWN_ROW
    from mesh.runtime.promotion_adoption import HEAD_RECORD
    client, run = fleet.client, fleet.run
    # Authenticate the original G checkpoint BEFORE copying resident state or
    # allocating proposal pages. Its existing receipt source retains the
    # original numerical operation's expiry; a fresh preview cannot renew it.
    from mesh.runtime.fleet_native_checkpoint_source import RankCheckpointSource
    from mesh.data.native_verification import NativeVerificationWork
    checkpoint = RankCheckpointSource(client, run, sequence, deadline=budget.deadline)
    value = checkpoint.value
    issued = NativeVerificationWork(value['request'], value['assignment'], value['authorization']).validate(run)
    expiry = issued['original_expiry_unix_ms']
    budget = ReadBudget(min(budget.deadline,
        time.monotonic()+max(0, expiry-time.time_ns()//1_000_000)/1000), budget.cancel)
    checkpoint.budget = budget
    budget.check()
    bootstrap = execution._backend.bootstrap if execution.spark else execution._backend._bootstrap
    from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
    require(type(bootstrap) is NativeBootstrap and bootstrap.fleet is fleet and
        bootstrap.inputs is execution.inputs and bootstrap.snapshot is not None, D.REFUSED_BINDING)
    assignment = BlockAssignment.from_bytes(bootstrap.snapshot['assignment'])
    subject = client.context['participant_id'], client.context['incarnation']
    require(assignment.binding == S.binding_of(run) and assignment.blocks_for(*subject) == (block,) and
        len(assignment.composer_map) == 128 and assignment.geometry.rank_count == 1 and
        len(assignment.geometry.slots) == 2112, D.REFUSED_TERM)
    composer, = assignment.composer_map[subject]
    def observe():
        budget.check()
        value = client.request('NativeHandoffObserve', dict(block=block), deadline=budget.deadline)
        require(type(value) is dict and set(value) == {'own','head','xfer','source_head_cid'} and
            not value['xfer'] and ids.is_cid(value['source_head_cid']), D.REFUSED_ATTEMPT)
        own, head = OWN_ROW.decode(value['own']), HEAD_RECORD.decode(value['head'])
        require((own['block'], own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
            (block, *subject, 1, 'ACTIVE') and (head['block'], head['term'], head['fold_seq']) ==
            (block, 1, 1), D.REFUSED_PREDECESSOR)
        return value
    observed = observe()
    before = execution.capture_block(block, head_bytes=observed['head'])
    model, pages = P.prepare(before.to_bytes(), run_object=run, block=block, term=1, fold_seq=1)
    from mesh.runtime.fleet_native_pages import stage_fold_pages
    stage_fold_pages(fleet, model, pages, budget)
    coordinates = dict(block=block, sequence=sequence)
    # The supervisor independently compares EVERY actual owner byte to G and
    # retains this packet/sequence/deadline before signing. Reentry must reuse
    # those exact original bytes, never select a new snapshot or deadline.
    packet = _contribution(fleet, coordinates, model, before, checkpoint, budget)
    require(type(packet) is dict and set(packet) == {'signed','payload_cid','size','checkpoint_cid',
        'training_cid','state_digest','original_expiry_unix_ms'} and type(packet['signed']) is bytes and
        0 < len(packet['signed']) <= S.CONTROL_BYTES and type(packet['size']) is int and
        0 < packet['size'] <= S.CONTROL_BYTES and all(ids.is_cid(packet[k]) for k in
            ('payload_cid','checkpoint_cid','training_cid')) and
        packet['state_digest'] == before.state_digest and type(packet['original_expiry_unix_ms']) is int and
        packet['original_expiry_unix_ms'] == expiry and packet['checkpoint_cid'] == checkpoint.cid,
        D.REFUSED_DIGEST)
    first = preview(fleet, packet['signed'], block=block, deadline=budget.deadline, peer=peer)
    root, evidence, source_step = _fold_evidence(fleet, coordinates, packet, composer, budget)
    if 'native_fold_round' in run:
        from mesh.control.native_fold_round import coordinates as round_coordinates
        activation_step, update_id = round_coordinates(run, parent=observed['head'], aggregation=first['record'],
            packet=packet['signed'], source_step=source_step)
    require(activation_step >= source_step and source_step == checkpoint.observed['after']['steps'],
        D.REFUSED_BINDING)
    budget.check()
    numerical = execution.fold(block_evidence=evidence, source_step=source_step, activation_step=activation_step,
        update_id=update_id, min_participants=1, required_participants={composer}, source_budget=budget)
    budget.check()
    require(type(numerical) is PreparedBlockFold and numerical.source.to_bytes() == before.to_bytes() and
        execution.capture_block(block, head_bytes=observed['head']).to_bytes() == before.to_bytes(), D.REFUSED_DIGEST)
    require(observe() == observed and client.request(PENDING, coordinates, deadline=budget.deadline) ==
        dict(pending=[packet]), D.REFUSED_PREDECESSOR)
    last = preview(fleet, packet['signed'], block=block, deadline=budget.deadline, peer=peer)
    a, b = (cbor.decode(v['record']) for v in (first, last))
    # Exactly the original OwnerSetPlan identity ignores unrelated physical
    # read revisions; every actual source/CAS row and set decision remains.
    del a['source_revision'];del b['source_revision']
    require(first['source_head_cid'] == last['source_head_cid'] and first['set_identity'] == last['set_identity']
        and a == b, D.REFUSED_PREDECESSOR)
    checkpoint.recheck()
    numerical.numerical_state()  # Materialize all twelve actual warm components.
    execution._check();budget.check()
    return NativeTrainedFold(observed['head'], packet['signed'], first['record'], first['set_identity'], numerical,
        S.RUN_OBJECTS.encode(run), assignment.to_bytes(), root,
        tuple((key, tuple(a.to_bytes() if a is not None else b'' for a in cohort))
            for key, cohort in sorted(evidence.items())), budget)
