"""Installed sender uploads exact archived bytes under an original G result."""
from mesh.control import schema as S, txn as T
from mesh.data.native_checkpoint import identity
from mesh.runtime.fleet_native_checkpoint import prepare, PART_BYTES, CheckpointPublication
from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def publish(fleet, numerical, sequence, work, result, *, deadline, peer, manifest=None):
    """Public rank path; accepts only its original fully captured operation."""
    from mesh.runtime.fleet_provider import RankFleetProvider
    from mesh.runtime.committed_reads import ReadBudget
    require(type(fleet) is RankFleetProvider and type(numerical) is NativeNumericalJournal and
        numerical.client is fleet.client and numerical.archive is not None, D.REFUSED_BINDING)
    numerical._check()
    budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
    with budget.locked(numerical.journal.lock):
        rows = numerical._rows()
        require(type(sequence) is int and 0 < sequence <= len(rows), D.REFUSED_BINDING)
        seq, original_raw, phase, result_raw = rows[sequence-1]
        require(seq == sequence and phase == 'INPUT_VERIFIED', D.UNKNOWN_COMMIT)
        original, measured = cbor.decode(original_raw), cbor.decode(result_raw)
    assignment = work.validate(fleet.run)
    require((assignment['participant_id'], assignment['incarnation'], assignment['sequence']) ==
        (fleet.client.context['participant_id'], fleet.client.context['incarnation'], sequence) and
        assignment['before'] == original['before'] and assignment['batch_digest'] == measured['batch']['batch_digest'],
        D.REFUSED_DIGEST)
    # A caller's later deadline cannot renew the original numerical operation.
    budget = ReadBudget(min(deadline, cbor.from_f64be(original['deadline'])), fleet.client.endpoint.cancel)
    def boundary():
        budget.check(); numerical._check()
    from mesh.control.native_faa_paging import checkpoint_samples
    from mesh.runtime.fleet_native_checkpoint import sample_source
    samples = None
    coordinates = None
    if checkpoint_samples(fleet.run):
        from mesh.control import native_replay_job as J
        from mesh.runtime.fleet_native_faa_packet import update_coordinates
        from mesh.wire import envelope
        job = J.job(envelope.open_envelope(cbor.decode(work.request)['job'])['_body'], fleet.run)
        coordinates = update_coordinates(J.manifest(manifest, job), job, measured, fleet.run)
        samples = sample_source(measured['batch']['batch_id'], measured['actual_tokens'], measured['faa_samples'])
    raw, read = prepare(numerical.archive, measured['checkpoint'], measured['after'], fleet.run,
        boundary=boundary, samples=samples, coordinates=coordinates)
    return publish_bytes(fleet, work, result, raw, read, deadline=budget.deadline, peer=peer, boundary=boundary)


def publish_bytes(fleet, work, result, raw, read, *, deadline, peer, boundary):
    """Local composition helper. The elected G authenticates all byte claims."""
    from mesh.runtime.fleet_native_job_transport import exchange, send_original
    source = CheckpointPublication(raw, fleet.run, read, boundary=boundary)
    parts = [raw[i:i+PART_BYTES] for i in range(0, len(raw), PART_BYTES)]
    body = dict(work=work.encode(), result=result, manifest_cid=source.cid,
        manifest_parts=[dict(cid=ids.cid(part), size=len(part)) for part in parts])
    from mesh.control.native_checkpoint_source import enabled, from_parts
    locator = from_parts(source.cid, body['manifest_parts']) if enabled(fleet.run) else None
    _, q, payload = identity(work, result, source.cid, fleet.run, manifest_locator=locator)
    peers = [peer]
    shared = set()
    if source.value['v'] == 2:
        from mesh.runtime.fleet_native_initial_publish import publication_peers
        from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
        from mesh.runtime.fleet_native_faa_samples import read as read_samples
        peers = publication_peers(fleet.client.request('OwnerRelays', {}, deadline=deadline)['relays'])
        require(peer in peers, D.NOT_IN_RELAY_SET)
        sample = source.value['samples']
        if sample['actual_tokens']:
            view = CheckpointReadback(fleet.run, source.read, boundary=boundary)
            frame = read_samples(view, sample['cid'], batch_id=sample['batch_id'],
                                 actual_tokens=sample['actual_tokens'], boundary=boundary)
            logical = [sample['cid'], *(cid for group in frame['leaves'].values() for cid in group.values())]
            shared.update(part for cid in logical for part in source.value['objects'][cid]['parts'])

    def upload(extra, targets):
        from mesh.runtime.fleet_native_job_transport import _fragment_replies
        boundary()
        pending = fleet.prepare_upload(dict(body, **extra), deadline=deadline)
        replies = (_fragment_replies(fleet, pending, targets) if len(targets) > 1 else
                   [send_original(fleet, pending, peer=targets[0])])
        expected = (dict(cids=[part['cid'] for part in extra['parts']]) if 'parts' in extra else
                    dict(cid=ids.cid(extra['raw'])))
        for reply in replies:
            require(reply['status'] == int(D.OK), D(reply['status']))
            require(cbor.decode(reply['body']) == expected, D.REFUSED_RECEIPT)
        fleet.retire(pending)

    for index, part in enumerate(parts):
        upload(dict(kind='native-checkpoint-manifest', index=index, raw=part), peers)
    inventory = dict.fromkeys(cid for row in source.value['objects'].values() for cid in row['parts'])
    for copies, targets in ((False, [peer]), (True, peers)):
        batch = []
        for cid in inventory:
            if (cid in shared) != copies:
                continue
            boundary()
            part = dict(cid=cid, raw=read(cid))
            require(type(part['raw']) is bytes and 0 < len(part['raw']) <= PART_BYTES and
                    ids.cid(part['raw']) == cid, D.REFUSED_DIGEST)
            if batch and (len(batch) == 128 or
                          len(cbor.encode(dict(body, kind='native-checkpoint-parts', parts=[*batch, part]))) > S.BULK_BYTES):
                upload(dict(kind='native-checkpoint-parts', parts=batch), targets)
                batch = []
            batch.append(part)
        if batch:
            upload(dict(kind='native-checkpoint-parts', parts=batch), targets)
    boundary()
    answer = exchange(fleet, dict(body, kind='native-checkpoint-publish'), deadline=deadline, peer=peer)
    require(type(answer) is dict and set(answer) == {'v', 'receipt', 'revision'} and
        type(answer['v']) is int and answer['v'] == 1 and type(answer['revision']) is int and
        answer['revision'] > 0, D.REFUSED_RECEIPT)
    from mesh.data.native_verification import receipt_body
    key, _, _ = identity(work, result, source.cid, fleet.run, manifest_locator=locator)
    receipt = receipt_body(S.OPERATION_RECEIPT.encode(answer['receipt']), q, fleet.run, key)
    require(receipt['payload_hash'] == T.payload_hash(payload), D.REFUSED_RECEIPT)
    boundary()
    return answer
