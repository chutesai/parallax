"""Portable original first-E read set sealed by its physical head transaction."""
from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import Row
from mesh.control.projection import SOURCE_COPY
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


RECORD = 'native-first-history-v1'


def key(block):
    return S.rest('native-first-history', block)


def document(raw, run, *, block):
    require(type(run) is dict and run.get('native_initialization', {}).get('v') == 3 and type(raw) is bytes and
        0 < len(raw) <= min(run['limits']['max_value_bytes'], S.BULK_BYTES), D.REFUSED_POLICY)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v', 'binding', 'block', 'revision', 'rows', 'blobs'}
        and type(value['v']) is int and value['v'] == 1 and value['binding'] == S.binding_of(run)
        and type(value['block']) is int and value['block'] == block and 0 <= block < 128
        and type(value['revision']) is int and value['revision'] > 0
        and type(value['rows']) is dict and 0 < len(value['rows']) <= run['limits']['max_txn_ops']
        and type(value['blobs']) is list and len(value['blobs']) <= 4, D.REFUSED_BINDING)
    home = S.Partition(run['run_id'], 'ownership')
    physical = {}
    for suffix, fields in value['rows'].items():
        require(type(suffix) is str and 0 < len(suffix) <= 512, D.REFUSED_BINDING)
        name = home.key(suffix)
        row = None
        if fields != []:
            require(type(fields) is list and len(fields) == 5 and type(fields[0]) is bytes and
                all(type(n) is int for n in fields[1:]), D.REFUSED_BINDING)
            row = Row(name, *fields)
            require(0 < row.create_revision <= row.mod_revision <= value['revision']
                and row.version > 0 and row.lease >= 0, D.REFUSED_PREDECESSOR)
        physical[name] = row
    blobs = {}
    for entry in value['blobs']:
        require(type(entry) is dict and set(entry) == {'cid', 'raw'} and type(entry['raw']) is bytes and
            ids.cid(entry['raw']) == entry['cid'] and entry['cid'] not in blobs, D.REFUSED_DIGEST)
        blobs[entry['cid']] = entry['raw']
    return T.Reads(home, value['revision'], physical), blobs


def capture(proof, reads, head, *, q):
    """Serialize only E's original authority, two replicas and dependent members."""
    from mesh.runtime.backbone.dyn_handlers import publication as E
    block = head['block']
    run = proof.service.ro
    receipt_key = S.rest('receipt', 'fold', q)
    receipt = reads.decoded(receipt_key, E.RECEIPT_SET)
    require(receipt is not None and len(receipt['replica_ids']) == 2, D.REFUSED_RECEIPT)
    keys = set(proof.read_keys(head)) | {receipt_key, *(S.rest('relay-copy', p) for p in receipt['replica_ids'])}
    packed, blobs = {}, {}
    for suffix in sorted(keys):
        require(reads.partition.key(suffix) in reads.rows, D.REFUSED_RECEIPT)
        row = reads.get(suffix)
        packed[suffix] = [] if row is None else [row.value, row.mod_revision, row.create_revision, row.version, row.lease]
        if suffix.startswith('src/member/'):
            cid = ids.CID_PREFIX + M.SOURCE_MEMBER.decode(row.value)['source_digest']
        elif suffix.startswith('relay-copy/'):
            cid = SOURCE_COPY.decode(row.value)['payload_cid']
        else:
            continue
        blob = proof.service._cpu_source_blob(cid)
        require(type(blob) is bytes and ids.cid(blob) == cid, D.REFUSED_DIGEST)
        blobs[cid] = blob
    raw = cbor.encode(dict(v=1, binding=S.binding_of(run), block=block, revision=reads.revision, rows=packed,
        blobs=[dict(cid=c, raw=blobs[c]) for c in sorted(blobs)]))
    document(raw, run, block=block)
    return raw


def validate_closure(value, run, combined, *, trained=False):
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
    require(type(value) is dict and type(value.get('block')) is int and combined is not None, D.REFUSED_BINDING)
    if trained:
        from mesh.runtime.native_trained_history import time_key
        require('native_fold_round' in run, D.REFUSED_POLICY)
    raw = cbor.encode(value)
    block = value['block']
    document(raw, run, block=block)
    matches = [r['row'] for r in combined if (r['domain'], r['partition'], r['k']) ==
        ('ownership', '0', time_key(block))]
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(matches[0])
    require(stamp['v'] == 2 and S.binding_of(stamp) == S.binding_of(run) and
            stamp['block'] == block and stamp['witness_cid'] == ids.cid(raw), D.REFUSED_RECEIPT)


def original_authority(initial, reads, blobs, fetch, budget):
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.native_first_proof import NativeFirstProofSource
    run = initial.run
    def read(cid):
        budget.check()
        raw = blobs[cid] if cid in blobs else fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    # These readers share the E service's exact participant, package and
    # replica predicates. A rank receives no store, signer or write operation.
    class OriginalAuthority:
        ro, p, owner_policy = run, reads.partition, initial.policy
        binding = S.binding_of(run)
        auth_keys = staticmethod(E.PublicationService.auth_keys)
        authorize = staticmethod(E.PublicationService.authorize)
        _package = E.PublicationService._package
        _cpu_source_blob = staticmethod(read)

    class OriginalProof(NativeFirstProofSource):
        @property
        def initial(self):
            return initial

    authority = OriginalAuthority()
    proof = OriginalProof(authority)
    return read, authority, proof


def verify(initial, head_raw, stamp, witness, *, fetch, budget):
    """Run the physical W6 and r=2 validators against E's sealed original read set."""
    from mesh.runtime import fleet_state_pages as pages
    from mesh.runtime.backbone.dyn_handlers import publication as E
    from mesh.runtime.native_first_proof import rows
    from mesh.runtime.promotion_adoption import verify_committed_frames
    head = E.HEAD.decode(head_raw)
    block, run = head['block'], initial.run
    require((head['term'], head['fold_seq'], head['previous_head_digest'], head['consumed_vector']) ==
        (1, 1, bytes(32), []) and head['consumed_vector_cid'] == ids.cid(cbor.encode([])) and
        S.binding_of(stamp) == S.binding_of(run) and stamp['block'] == block and
        (stamp['run_object_cid'], stamp['head_digest'], stamp['witness_cid']) ==
        (initial.run_cid, ids.sha256(head_raw), ids.cid(witness)), D.REFUSED_BINDING)
    reads, blobs = document(witness, run, block=block)
    read, authority, proof = original_authority(initial, reads, blobs, fetch, budget)
    source = initial.check_source(reads, block)
    q = E.fold_q(source['holder_pid'], source['holder_inc'], 0, 0)
    checked = stamp['checked_unix_ms']
    require(stamp['q'] == q and source['assigned_unix_ms'] <= checked <
        source['assigned_unix_ms'] + run['timing']['T_ready'], D.REFUSED_RECEIPT)
    receipt_key = S.rest('receipt', 'fold', q)
    receipt = reads.decoded(receipt_key, E.RECEIPT_SET)
    require(receipt is not None and len(receipt['replica_ids']) == 2, D.REFUSED_RECEIPT)
    expected = {*proof.read_keys(head), receipt_key, *(S.rest('relay-copy', peer) for peer in receipt['replica_ids'])}
    require(set(reads.rows) == {reads.partition.key(k) for k in expected}, D.REFUSED_RECEIPT)
    guard = proof._resolve(head, reads, checked_ms=checked, committed=dict(served=stamp['served']))
    tx = T.Txn(reads.partition)
    member = initial.authorize(authority, tx, reads, block, checked_ms=checked,
        committed=dict(served=stamp['served']))
    frames = [read(cid) for cid in head['frame_cids']]
    payloads = verify_committed_frames(head_raw, binding=authority.binding, pubkey=member['node_pubkey'],
        block=block, fetch_blob=read)
    require(len(payloads) == 1, D.REFUSED_RECEIPT)
    payload = E._payload(payloads[0])
    require(payload['contribution_ids'] == payload['prior_consumed_vector'] == payload['new_consumed_vector'] == [],
        D.REFUSED_DIGEST)
    descriptor = pages.describe(payload['model'], run_object=run, block=block, term=1, fold_seq=1)
    require(descriptor is not None and descriptor['v'] == 5, D.REFUSED_POLICY)
    actual, _ = pages.read(descriptor, read, run_object=run, deadline=budget.deadline, cancel=budget.cancel, collect=True, retain_pages=False)
    require(actual == guard.inputs.prepared.raw, D.REFUSED_DIGEST)
    prepared = guard.inputs.prepared
    T.candidate_effect(tx, reads, run_object=run, candidate=dict(state_digest=ids.sha256(actual),
        rank_digests=list(prepared.rank_digests), verifier_digest=head['verifier_digest']),
        kind='fold', object_id=str(block), term=1, sequence=1, parent_key=rows(block).parent,
        proof=guard, verifier_key=rows(block).proof)
    def replica(peer):
        return E.relay_copy(reads.get(S.rest('relay-copy', peer)), peer, authority.binding, read)
    E.validate_fold_receipts(reads.get(receipt_key).value, binding=authority.binding, partition='0',
        q=q, heads=[head], frames=frames, replica=replica)
    budget.check()
    return reads.revision, source['assigned_unix_ms']


def accepted(cut, block, record):
    from mesh.control.services.native_initial_ownership import NativeInitialization, receipt
    from mesh.runtime.fleet_native_initial_publish import CutRecords
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
    require(record.value['term'] == 1 and record.value['fold_seq'] in (1, 2) and
        cut._run.get('native_initialization', {}).get('v') == 3, D.REFUSED_RECEIPT)
    anchors = getattr(cut.keeper, 'anchors', None)
    if anchors is not None:
        initial = NativeInitialization.from_anchors(cut, anchors)
    else:
        from mesh.control.services.native_execution import _NativeKeeper
        require(type(cut.keeper) is _NativeKeeper, D.REFUSED_AUTH)
        initial = NativeInitialization(cut._run, owner_policy=cut.keeper.runtime.composition.owner_policy, fetch=cut.blob)
    if record.value['fold_seq'] == 2:
        from mesh.runtime.native_trained_history import accepted as trained
        return trained(initial, cut, block, record)
    original = CutRecords(cut, block)
    stamp = original.decoded(time_key(block), PUBLICATION_TIME)
    assignment_key = S.rest('assignment', block, 1)
    assignment = original.decoded(assignment_key, S.OPENING_ASSIGNMENT)
    owner = initial.owners[block]
    require(stamp is not None and stamp['v'] == 2 and assignment is not None and S.binding_of(assignment) == cut.binding and
        assignment['run_object_cid'] == initial.run_cid and assignment['q'] == T.q_key('genesis-assignment', block, 1)
        and (assignment['block'], assignment['holder_pid'], assignment['holder_inc'], assignment['own_term']) ==
        (block, owner['participant_id'], owner['incarnation'], 1)
        and assignment['head_digest'] == stamp['head_digest'] == ids.sha256(record.raw), D.REFUSED_RECEIPT)
    receipt(original, assignment_key, assignment, affected=(f'head/{block}', f'own/{block}', time_key(block), key(block)))
    require(dict(cid=stamp['witness_cid'], record=RECORD) in cut._dependencies, D.REFUSED_RECEIPT)
    raw = cut.blob(stamp['witness_cid'])
    revision, assigned_ms = verify(initial, record.raw, stamp, raw, fetch=cut.blob, budget=cut.budget)
    require(revision < record.proof.revision and assigned_ms == assignment['assigned_unix_ms'],
        D.REFUSED_PREDECESSOR)
    cut._participant_fences()
    cut._check_current()
