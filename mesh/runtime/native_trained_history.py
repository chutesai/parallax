"""Historical time, published with the original trained E head and its two physical receipts."""
from mesh.control import schema as S
from mesh.control.services.native_initial_verifier import selection
from mesh.runtime import native_first_history as first, native_fold_observation_store as O
from mesh.runtime.fleet_native_fold_observation import RECORD, MAX_RECORD
from mesh.runtime.join_control_pack import require
from mesh.wire import envelope,ids
from mesh.wire.status import DynStatus as D


RECORD_NAME = 'native-trained-history-v1'


def time_key(block):
    return S.rest('native-trained-publication-time',block,1,2)


def key(block):
    return S.rest('native-trained-history',block,1,2)


def stage(proof, tx, reads, head, q, committed, now):
    from mesh.runtime.native_first_proof import PUBLICATION_TIME
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    initial = proof.initial
    block = head['block']
    selected,_,_ = selection(initial,block,sequence=2)
    initial.authorize(proof.service,tx,reads,block,checked_ms=now,committed=committed)
    verifier = initial.authorize(proof.service,tx,reads,selected['block'],checked_ms=now,committed=committed)
    observation = reads.get(O.keys(initial.run_cid,block)[0])
    require(observation is not None,D.REFUSED_RECEIPT)
    signed = envelope.verify(RECORD,observation.value,verifier['node_pubkey'],max_size=MAX_RECORD).body
    require(now < signed['expiry_unix_ms'],D.REFUSED_DEADLINE)
    check_clock(initial, reads, head, now)
    witness = first.capture(proof,reads,head,q=q)
    witness_key,stamp = key(block),time_key(block)
    tx.absent(witness_key).put(witness_key,witness)
    tx.absent(stamp).put(stamp,PUBLICATION_TIME.encode(dict(v=2,**S.binding_of(initial.run),block=block,
        run_object_cid=initial.run_cid,head_digest=ids.sha256(HEAD.encode(head)),witness_cid=ids.cid(witness),
        checked_unix_ms=now,served=committed['served'],q=q)))


def first_signature_key(block):
    return S.rest('native-original-verifier', block, 1, 1)


def prior_signature(run, records, block):
    """Authenticate the old singleton against its committed parent after E rotates it."""
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key as first_time
    mirror = S.rest('verifier', block)
    require(mirror in records, D.REFUSED_RECEIPT)
    signature = records[mirror]
    archived = first_signature_key(block)
    if time_key(block) not in records:
        require(archived not in records, D.REFUSED_RECEIPT)
        return signature
    require('native_fold_round' in run and archived in records and first_time(block) in records, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(records[first_time(block)])
    parent_key = O.keys(stamp['run_object_cid'], block)[2]
    require(parent_key in records and ids.sha256(records[parent_key]) == stamp['head_digest'], D.REFUSED_DIGEST)
    parent = HEAD.decode(records[parent_key])
    require((parent['block'], parent['term'], parent['fold_seq']) == (block, 1, 1) and
            parent['verifier_digest'] == ids.sha256(records[archived]), D.REFUSED_PREDECESSOR)
    return records[archived]


def check_clock(initial, reads, head, checked):
    """The signed worker job supplies the deadline for the trained checkpoint."""
    from mesh.control import native_replay_job as jobs
    block = head['block']
    observation_key, input_key, _, _ = O.keys(initial.run_cid, block)
    require(reads.get(input_key) is not None and reads.get(observation_key) is not None, D.REFUSED_RECEIPT)
    query, _ = O.original(reads.get(input_key).value)
    job = jobs.job(envelope.open_envelope(query['original']['job'])['_body'], initial.run)
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key as first_time
    parent_time = reads.decoded(first_time(block), PUBLICATION_TIME)
    require(parent_time is not None and parent_time['run_object_cid'] == initial.run_cid
            and parent_time['head_digest'] == head['previous_head_digest'], D.REFUSED_PREDECESSOR)
    require(parent_time['checked_unix_ms'] <= checked < job['expiry_unix_ms'], D.REFUSED_DEADLINE)


def receipt_key(block):
    return S.rest('native-trained-publication-receipt', block, 1, 2)


def publication_receipt(run, block, head, stamp, receipt):
    from mesh.control import txn as T
    from mesh.runtime.backbone.dyn_handlers import publication as E
    owner = run['native_initialization']['owners'][block]
    pid, inc = owner['participant_id'], owner['incarnation']
    q = stamp['q']
    parts = q.split('.')
    require(len(parts) == 7 and all(x.isascii() and x.isdigit() and len(x) <= 20 for x in (parts[3], parts[6]))
            and E.fold_q(pid, inc, int(parts[3]), int(parts[6])) == q, D.REFUSED_BINDING)
    affected = {key(block), time_key(block), first_signature_key(block), receipt_key(block), f'head/{block}',
                f'verifier/{block}', S.rest('aggregation', block, 2), S.rest('fold-batch', q)}
    require(stamp['v'] == 2 and S.binding_of(stamp) == S.binding_of(receipt) == S.binding_of(run)
            and (head['block'], head['term'], head['fold_seq'], stamp['block']) == (block, 1, 2, block)
            and stamp['head_digest'] == ids.sha256(E.HEAD.encode(head)) and receipt['q'] == q
            and receipt['result'] == 'OK' and receipt['payload_hash'] == T.payload_hash(dict(pid=pid, inc=inc,
            q=q, heads=[head])) and affected <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q', 'result', 'payload_hash', 'affected_keys')}), D.REFUSED_RECEIPT)


def accepted(initial, cut, block, record):
    """Verify both original signed frames, their W6 sources and their two-copy readbacks."""
    from mesh.control import txn as T
    from mesh.runtime import native_trained_w6 as W
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.fleet_native_initial_publish import CutRecords
    from mesh.runtime.native_first_proof import PUBLICATION_TIME
    from mesh.runtime.promotion_adoption import verify_committed_frames
    from mesh.wire import cbor

    head, run = record.value, initial.run
    require((head['term'], head['fold_seq'], head['block']) == (1, 2, block)
            and 'native_fold_round' in run, D.REFUSED_PREDECESSOR)
    original = CutRecords(cut, block)
    parent_key = O.keys(initial.run_cid, block)[2]
    parent = cut.record('ownership', parent_key, E.HEAD, partition=original.home)
    require(head['previous_head_digest'] == ids.sha256(parent.raw), D.REFUSED_PREDECESSOR)
    first.accepted(cut, block, parent)
    stamp = original.decoded(time_key(block), PUBLICATION_TIME)
    receipt = original.decoded(receipt_key(block), S.OPERATION_RECEIPT)
    require(stamp is not None and receipt is not None and stamp['run_object_cid'] == initial.run_cid
            and dict(cid=stamp.get('witness_cid'), record=RECORD_NAME) in cut._dependencies, D.REFUSED_RECEIPT)
    publication_receipt(run, block, head, stamp, receipt)
    witness = cut.blob(stamp['witness_cid'])
    require(ids.cid(witness) == stamp['witness_cid'], D.REFUSED_DIGEST)
    reads, blobs = first.document(witness, run, block=block)
    read, authority, proof = first.original_authority(initial, reads, blobs, cut.blob, cut.budget)
    q = stamp['q']
    replicas_key = S.rest('receipt', 'fold', q)
    replicas = reads.decoded(replicas_key, E.RECEIPT_SET)
    require(replicas is not None and len(replicas['replica_ids']) == 2, D.REFUSED_RECEIPT)
    expected = {*proof.read_keys(head), replicas_key, *(S.rest('relay-copy', pid) for pid in replicas['replica_ids'])}
    require(set(reads.rows) == {reads.partition.key(k) for k in expected} and
            reads.revision < record.proof.revision, D.REFUSED_RECEIPT)
    previous = reads.get(f'head/{block}')
    require(previous is not None and previous.value == parent.raw and previous.lease == 0 and previous.version == 1
            and previous.mod_revision == previous.create_revision, D.REFUSED_PREDECESSOR)
    E.candidate_binding(run, parent.value, reads.get(f'verifier/{block}'))
    archived, mirror = original.get(first_signature_key(block)), original.get(f'verifier/{block}')
    signed = reads.get(W.rows(initial, block).proof)
    require(archived is not None and mirror is not None and signed is not None and
            archived.value == reads.get(f'verifier/{block}').value and mirror.value == signed.value, D.REFUSED_BINDING)
    checked, committed = stamp['checked_unix_ms'], dict(served=stamp['served'])
    check_clock(initial, reads, head, checked)
    guard = W.guard(authority, initial, head, reads, checked_ms=checked, committed=committed, budget=cut.budget)
    tx = T.Txn(reads.partition)
    owner = initial.authorize(authority, tx, reads, block, checked_ms=checked, committed=committed)
    frames = [read(cid) for cid in head['frame_cids']]
    payloads = verify_committed_frames(record.raw, binding=cut.binding, pubkey=owner['node_pubkey'],
                                      block=block, fetch_blob=read)
    require(len(payloads) == 1 and E.decode_frame(frames[0], owner['node_pubkey'])[0]['prev_chain_hash'] ==
            parent.value['chain_hash'], D.REFUSED_PREDECESSOR)
    payload = E._payload(payloads[0])
    require(payload['model'] == reads.get(W.keys(initial, block)[-2]).value and
            payload['contribution_ids'] == payload['new_consumed_vector'] == head['consumed_vector'] and
            payload['prior_consumed_vector'] == parent.value['consumed_vector'] and
            cbor.encode(head['consumed_vector']) == guard.inputs.consumed_vector_bytes, D.REFUSED_DIGEST)
    T.candidate_effect(tx, reads, run_object=run, candidate=guard.effect_candidate(verifier_digest=head['verifier_digest']),
                       kind='fold', object_id=str(block), term=1, sequence=2, parent_key=f'head/{block}',
                       proof=guard, verifier_key=guard.rows.proof)
    E.validate_fold_receipts(reads.get(replicas_key).value, binding=cut.binding, partition='0', q=q,
        heads=[head], frames=frames, replica=lambda pid:E.relay_copy(reads.get(S.rest('relay-copy', pid)), pid,
                                                                     cut.binding, read))
    cut._participant_fences()
    cut._check_current()
    cut.budget.check()


def validate_source(element, run, combined):
    from mesh.runtime import native_trained_w6 as W
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    from mesh.runtime.native_first_proof import PUBLICATION_TIME
    parts = element['k'].split('/')
    require(run.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run
            and (element['domain'], element['partition']) == ('ownership', '0') and len(parts) >= 2
            and parts[1].isascii() and parts[1].isdigit() and len(parts[1]) <= 3
            and str(int(parts[1])) == parts[1] and int(parts[1]) < 128, D.REFUSED_POLICY)
    block = int(parts[1])
    records = {r['k']:r['row'] for r in combined if (r['domain'], r['partition']) == ('ownership', '0')}
    mirror, head_key = S.rest('verifier', block), S.rest('head', block)
    original, stamp_key, receipt_path = first_signature_key(block), time_key(block), receipt_key(block)
    require(element['k'] in (original, stamp_key, receipt_path, mirror)
            and records.get(element['k']) == element['row'] and
            all(k in records for k in (original, stamp_key, receipt_path, mirror, head_key)), D.REFUSED_RECEIPT)
    head = HEAD.decode(records[head_key])
    stamp = PUBLICATION_TIME.decode(records[stamp_key])
    publication_receipt(run, block, head, stamp, S.OPERATION_RECEIPT.decode(records[receipt_path]))
    signed_key = S.rest('proof-trained-w6-signature', block, 1, 2)
    require(signed_key in records and records[mirror] == records[signed_key]
            and ids.sha256(records[mirror]) == head['verifier_digest']
            and prior_signature(run, records, block) == records[original], D.REFUSED_DIGEST)
    W.validate_source(dict(domain='ownership', partition='0', k=signed_key, row=records[signed_key]), run, combined)


def retained_parent(element, run, combined):
    """Select only the first E head retained by the elected trained observation."""
    if element['domain'] != 'ownership' or not element['k'].startswith('proof-trained-parent/'):
        return False
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key as first_time
    require(element['partition'] == '0' and run.get('native_initialization', {}).get('v') == 3
            and 'native_fold_round' in run, D.REFUSED_POLICY)
    parent = HEAD.decode(element['row'])
    block = parent['block']
    require((parent['term'], parent['fold_seq']) == (1, 1) and block < 128, D.REFUSED_PREDECESSOR)
    records = {r['k']:r['row'] for r in combined if (r['domain'], r['partition']) == ('ownership', '0')}
    require(first_time(block) in records, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(records[first_time(block)])
    _, _, pk, _ = O.keys(stamp['run_object_cid'], block)
    require((pk, records.get(pk)) == (element['k'], element['row']) and stamp['v'] == 2
            and stamp['block'] == block and S.binding_of(stamp) == S.binding_of(run)
            and ids.sha256(element['row']) == stamp['head_digest'], D.REFUSED_DIGEST)
    O.validate_source(element, run, combined)
    return True
