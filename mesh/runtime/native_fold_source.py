"""Elected E input reads for the independently qualified native recipient.

This is a pure read, not a fold assignment or a W6 execution certificate.
Each request reconstructs the original positive T2/T5 plan and repeats both
subjects' current qualification. Neither a rank output nor staged model bytes
can select these operands. Payloads use the existing authenticated bulk Get.
"""
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.control import native_replay_job as J
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


FIELDS = frozenset(('v', 'kind', 'original', 'block', 'packet', 'activation_step', 'update_id'))
KIND = 'native-replay-manifest'


def validate(body, *, bulk=False):
    require(type(body) is dict and type(body.get('v')) is int and body['v'] in (2, 3), D.REFUSED_BINDING)
    fields = FIELDS
    if body['v'] == 3:
        fields = FIELDS - {'activation_step', 'update_id'}
    else:
        require(type(body.get('activation_step')) is int and 0 <= body['activation_step'] <= cbor.UINT64_MAX and
            type(body.get('update_id')) is str and 0 < len(body['update_id']) <= 256, D.REFUSED_BINDING)
    grouped = 'cids' in body
    layout = body.get('layout')
    if bulk and 'layout' in body:
        require(body['v'] == 3 and layout in ('manifest-prefix-v1','manifest-index-v1','manifest-part-v1', 'manifest-resident-v1', 'manifest-window-v1'),
                D.REFUSED_BINDING)
        selector = {'layout','index','cid'} if layout == 'manifest-part-v1' else {'layout'}
        if layout in ('manifest-resident-v1', 'manifest-window-v1'):
            selector = {'layout', 'cids', 'resident'}
    else:
        selector = {'cids'} if grouped else {'cid'}
    require(set(body) == fields |
        ({'source_head_cid', 'root'} | selector if bulk else set()) and
        body['kind'] == (KIND if bulk else 'native-trained-set') and
        type(body['block']) is int and 0 <= body['block'] < 128 and
        type(body['packet']) is bytes and 0 < len(body['packet']) <= S.CONTROL_BYTES and
        type(body['original']) is dict and set(body['original']) ==
        {'job', 'join_certificate', 'worker_join_certificate'} and
        all(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES
            for raw in body['original'].values()) and
        len(cbor.encode(body)) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    if bulk:
        require(all(ids.is_cid(body[k]) for k in ('source_head_cid', 'root')),
            D.REFUSED_BINDING)
        if layout == 'manifest-part-v1':
            from mesh.runtime.fleet_native_fold_transport import MAX_OBJECT, PART_BYTES
            require(type(body['index']) is int and 0 <= body['index'] < (MAX_OBJECT+PART_BYTES-1)//PART_BYTES
                    and ids.is_cid(body['cid']), D.REFUSED_BINDING)
        elif grouped:
            require(type(body['cids']) is list and 0 < len(body['cids']) <= 32 and
                all(ids.is_cid(cid) for cid in body['cids']) and
                len(set(body['cids'])) == len(body['cids']), D.REFUSED_BINDING)
            if layout in ('manifest-resident-v1', 'manifest-window-v1'):
                resident = body['resident']
                require(type(resident) is list and (resident or layout == 'manifest-window-v1') and len(resident) <= len(body['cids'])
                        and all(ids.is_cid(key) for key in resident)
                        and resident == [key for key in body['cids'] if key in resident], D.REFUSED_BINDING)
        elif layout is None:require(ids.is_cid(body['cid']), D.REFUSED_BINDING)


def _replay(service, cut, original, job, *, boundary):
    """Read exactly the already submitted, G-completed original input job."""
    from mesh.control.native_checkpoint_source import source
    from mesh.runtime.fleet_native_artifacts import accepted_source, source_slice, SLICE_BYTES
    from mesh.runtime.fleet_native_checkpoint_source import part_sizes, read_scope
    from mesh.control.native_checkpoint_source import read_manifest, PART_BYTES
    from mesh.runtime.fleet_native_predecessor import declared, predecessor
    pid, inc, sequence = (job[k] for k in ('participant_id', 'incarnation', 'sequence'))
    rows = {k:raw for (d, p, k), raw in cut._rows.items() if (d, p) == ('grants', '0')}
    checkpoint, _ = source(rows, cut._run, participant_id=pid, incarnation=inc, sequence=sequence)
    require(all(cbor.decode(checkpoint['request'])[k] == original[k] for k in original),
        D.REFUSED_RECEIPT, 'fold replay must name the exact completed G job')
    submitted = cut.record('services', S.rest('native-replay-job', pid, inc, sequence), cbor)
    require(submitted.raw == cbor.encode(original), D.REFUSED_RECEIPT)
    parts = []
    for spec in job['chunks']:
        boundary()
        raw = service.disk.dyn_read_blob(service.binding, spec['cid'], budget=cut.budget)
        require(type(raw) is bytes and len(raw) == spec['size'] and ids.cid(raw) == spec['cid'],
            D.REFUSED_DIGEST)
        parts.append(raw)
    raw = b''.join(parts)
    replay = J.manifest(raw, job)
    root, _, export = accepted_source(cut, run_object=cut._run, participant_id=pid, incarnation=inc)
    require(root == job['source'], D.REFUSED_RECEIPT)
    special = {root, cut._run['native_exports_cid'], cut._run['capability_limits']}
    locations = {}
    for cid, fragments in replay['values'].items():
        for index, part in enumerate(fragments):locations.setdefault(part, (cid, index*SLICE_BYTES))
    checkpoint_parts = declared(replay)
    # Later replay inputs can include only the original accepted predecessor
    # closure. Its typed reader still checks complete manifests and part sizes.
    sizes = {}
    if checkpoint_parts:
        locator = predecessor(replay, cut._run)['value']['manifest_locator']
        with read_scope():
            manifest = read_manifest(locator, cut.blob, boundary)
            sizes.update({cid:min(PART_BYTES, locator['size']-i*PART_BYTES)
                for i, cid in enumerate(locator['parts'])})
            # read_manifest above remeasures every original physical fragment.
            # Only the extent map over those exact bytes and policy can be shared.
            sizes.update(part_sizes(manifest, cut._run, cut.blob, boundary,
                                    shared=service.native_packed_inputs.predecessor_sizes))
        require(checkpoint_parts <= set(sizes), D.REFUSED_PREDECESSOR)
    from mesh.runtime.native_faa_replay_updates import accepted_parts
    faa_sizes, read_faa = accepted_parts(replay, cut, fetch=lambda cid:
        service.disk.dyn_read_blob(service.binding, cid, budget=cut.budget))
    for cid, size in faa_sizes.items():
        require(sizes.setdefault(cid, size) == size, D.REFUSED_DIGEST)
    require(set(replay['objects']) == set(locations) | checkpoint_parts | set(faa_sizes), D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_payloads import table
    indexed = table(export, cut.blob)
    logical_sizes = {}
    if export['v'] == 3:
        logical_sizes[export['payload_index']['cid']] = export['payload_index']['size']
    for cid, (logical, offset) in locations.items():
        if logical not in logical_sizes:
            if logical in special:
                logical_sizes[logical] = len(cut.blob(logical))
            else:
                require(logical in indexed, D.REFUSED_BINDING)
                row = indexed[logical]
                logical_sizes[logical] = row if export['v'] == 1 else row[0]
        size = min(SLICE_BYTES, logical_sizes[logical] - offset)
        require(0 < size <= SLICE_BYTES and sizes.setdefault(cid, size) == size, D.REFUSED_DIGEST)
    def read(cid):
        boundary()
        if cid in faa_sizes:
            value = read_faa(cid)
        elif cid in checkpoint_parts:
            value = cut.blob(cid)
            require(len(value) == sizes[cid], D.REFUSED_DIGEST)
        else:
            require(cid in locations, D.REFUSED_BINDING)
            logical, offset = locations[cid]
            if logical in special:
                value = cut.blob(logical)[offset:offset+SLICE_BYTES]
            else:
                value = source_slice(cut, export, dict(source=root, cid=logical, offset=offset))['raw']
        require(type(value) is bytes and 0 < len(value) <= SLICE_BYTES and ids.cid(value) == cid,
            D.REFUSED_DIGEST)
        boundary()
        return value
    boundary()
    return raw, read, sizes


def _pin_replay(store, tx, revision, cut, job):
    """Compare the physical versions behind the accepted G checkpoint and submitted job."""
    from mesh.control import txn as T
    from mesh.control.native_predecessor import names
    from mesh.runtime.native_training_reads import read_rows
    pid, inc, seq = (job[k] for k in ('participant_id', 'incarnation', 'sequence'))
    grants = names(pid, inc, seq)
    if seq > 1:
        grants.extend(names(pid, inc, seq-1))
    selected = {'grants': grants, 'services': [S.rest('native-replay-job', pid, inc, seq)]}
    for domain, keys in selected.items():
        home = S.Partition(cut.binding['run_id'], domain)
        through = cut._source(domain, home.partition)['revision']
        physical = read_rows(store, [home.key(k) for k in keys], revision=revision, budget=cut.budget)
        guard = T.Txn(home)
        for key in keys:
            row = physical[home.key(key)]
            require(row is not None and 0 < row.mod_revision <= through and row.lease == 0 and
                row.value == cut._rows.get((domain, home.partition, key)), D.REFUSED_PREDECESSOR)
            # Each original value was compared at this fixed revision. MOD
            # equality also rejects delete/recreate and same-byte replacement.
            guard.mod(key, row.mod_revision)
        tx.compares.extend(guard.compares)


def _at_accepted_head(service, cut, current, budget):
    """Use the head commit's actual MVCC cut for a reproducible input manifest."""
    from mesh.runtime.native_training_reads import read_rows
    home = S.Partition(cut.binding['run_id'], 'services')
    head_key = home.key('heads/'+str(cut._head['seq']))
    current_key = home.key('heads/current')
    rows = read_rows(service.store, [head_key, current_key], revision=current.revision, budget=budget)
    head, pointer = rows[head_key], rows[current_key]
    require(head is not None and pointer is not None and head.lease == pointer.lease == 0 and
        head.value == S.CONTROL_HEAD.encode(cut._head) and
        head.create_revision == head.mod_revision == pointer.mod_revision, D.HEAD_BELOW_FLOOR)
    marker = S.HEADS_CURRENT.decode(pointer.value)
    require((marker['lineage_id'], marker['seq'], marker['body_cid'], marker['body_digest']) ==
        (cut.binding['lineage_id'], cut._head['seq'], ids.cid(head.value), ids.sha256(head.value)), D.HEAD_BELOW_FLOOR)
    # A later unrelated write must not change AGGREGATION_SET.source_revision
    # or the worker's root. A replacement of any input must still refuse.
    return _original_rows(service.store, current, head, budget)


def _original_rows(store, current, head, budget):
    from mesh.control import txn as T
    from mesh.runtime.native_training_reads import read_rows
    # The latest MOD of a physically present row binds its value, lease and
    # creation history at every revision from MOD through the current read.
    # An absent row has no such witness. Read each absence at the head's
    # actual revision to catch an interior deletion, including lease expiry.
    revision = head.mod_revision
    require(0 < revision <= current.revision, D.REFUSED_PREDECESSOR)
    absent = []
    for key, row in current.rows.items():
        if row is None:
            absent.append(key)
        else:
            require(row.key == key and 0 < row.create_revision <= row.mod_revision <= revision,
                    D.REFUSED_PREDECESSOR)
    original = read_rows(store, [head.key, *absent], revision=revision, budget=budget)
    require(original[head.key] == head and all(original[key] is None for key in absent),
            D.REFUSED_PREDECESSOR)
    return T.Reads(current.partition, revision, current.rows.copy())


def _source(ctx, body, *, commit_trained=None, owner_publication=None):
    from mesh.runtime.native_replay_jobs import _sources, _close
    from mesh.runtime.native_trained_set import NativeTrainedSet
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    from mesh.control.native_training_policy import BLOCK_POLICY, validate as training
    original = body['original']
    job = envelope.open_envelope(original['job'])['_body']
    service, runtime, budget, cuts, members, assessed = _sources(ctx, original, job)
    require((body['v'] == 3) == ('native_fold_round' in runtime.ro), D.REFUSED_POLICY)
    worker = job['worker_pid'], job['worker_inc']
    subject = worker if owner_publication is None else (job['participant_id'], job['incarnation'])
    require(training(runtime.ro) == BLOCK_POLICY and job['v'] == 3 and
        runtime.ro['recompute_policy']['mode'] == 'canonical-recompute' and
        runtime.ro['recompute_policy']['canonical_class'] == job['capacity_class'] and
        (ctx.participant_id, ctx.incarnation) == subject, D.REFUSED_ROLE)
    if owner_publication is not None:
        require(commit_trained is None and runtime.ro.get('native_initialization', {}).get('v') == 3
                and body['v'] == 3, D.REFUSED_POLICY)
    if 'native_fold_replay' in runtime.ro:
        from mesh.control.native_fold_policy import recipient
        recipient(runtime.ro, cuts[1].blob, participant_id=worker[0], incarnation=worker[1],
            package_digest=members[1]['package_digest'], capacity_class=members[1]['capacity_class'])
        budget.check()
    packet = CONTRIBUTION.decode(envelope.verify('trunk-contribution', body['packet'],
        members[0]['node_pubkey']).body_bytes)
    require((packet['participant_id'], packet['incarnation'], packet['sequence'], packet['frag']) ==
        (job['participant_id'], job['incarnation'], job['sequence'], body['block']), D.REFUSED_BINDING)
    def boundary():
        _close(budget, cuts, assessed)
        require(runtime.clock() < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
    require(callable(getattr(service.clock, 'sample', None)), D.RETRY_UNAVAILABLE)
    native = NativeTrainedSet(runtime, service, cuts[0], block=body['block'])
    keys = tuple(dict.fromkeys((*service.auth_keys(*subject), *service.auth_keys(*worker),
        *native.read_keys((body['packet'],)))))
    elected = body['v'] == 3 and runtime.ro.get('native_initialization', {}).get('v') == 3
    if elected:
        from mesh.control.services import native_trained_verifier as trained
        from mesh.control.services.native_initial_verifier import selection
        from mesh.runtime.native_initial_fold import components
        initial = components(service, dict(block=body['block']))[1].initialization
        assignment_keys = trained.keys(initial.run_cid, body['block'])
        keys = (*keys, *assignment_keys)
    reads = service._read(service.p, keys)
    if body['v'] == 3:
        reads = _at_accepted_head(service, cuts[0], reads, budget)
    tx = service._base(reads, service.p)
    if elected:
        verifier, assignment, context = selection(initial, body['block'], sequence=2)
        require(worker == (verifier['participant_id'], verifier['incarnation']),
                D.REFUSED_ROLE)
        parent = native.source._head().raw
        trained.receipt(reads, initial, body['block'], parent, assignment, context)
        for key in assignment_keys:
            row = reads.get(key)
            require(row.value == cuts[0]._rows.get(('ownership', service.p.partition, key))
                    and row.mod_revision <= cuts[0]._source('ownership', service.p.partition)['revision'],
                    D.HEAD_BELOW_FLOOR)
            tx.mod(key, row.mod_revision)
    service.authorize(tx, reads, ctx.participant_id, ctx.incarnation)
    if owner_publication is not None:
        service.authorize(tx, reads, *worker)
        service._package(reads, members[1]['package_digest'])
    service._package(reads, ctx.package_digest)
    plan = native.plan((body['packet'],), tx=tx, reads=reads, now_ms=time.time_ns()//1_000_000)
    # This producer performs no device operation. Read the COMPLETE original
    # positive/unclipped T2/T5 and numerical source, then keep every original
    # live compare around immutable byte preparation/delivery below. A second
    # reconstruction of the same immutable tensors is not a source guard.
    accepted = native.numerical_inputs(plan, tx=tx, reads=reads)
    inputs = native.fold_inputs(plan, accepted, activation_step=body.get('activation_step'),
        update_id=body.get('update_id'))
    budget.check()
    from mesh.runtime.native_replay_jobs import _pin
    _pin(service.store, tx, reads.revision, cuts, assessed)
    if body['v'] == 3:
        _pin_replay(service.store, tx, reads.revision, cuts[0], job)
    if elected:
        from mesh.runtime.native_training_reads import pin_checked_versions
        pin_checked_versions(service.store, tx, revision=reads.revision, budget=budget)
    else:
        tx.compares[:] = list(dict.fromkeys(tx.compares))
    compares, effects = tuple(tx.compares), tuple(tx.success)
    require(not effects, D.REFUSED_AUTH)
    def current():
        native.check()
        budget.check()
        require(tuple(tx.success) == effects and tuple(tx.compares) == compares, D.REFUSED_BINDING)
        # This is a fresh, READ-ONLY comparison of EVERY original source,
        # lease, fence and E/T2/T5 MOD/value conjunct. Immutable numerical
        # preparation is not repeated at every 512 KiB hash boundary. No
        # verdict is retained across requests or substituted for a compare.
        tx.check_budget()
        require(service.store.txn(compares, []).succeeded, D.REFUSED_PREDECESSOR)
        now = time.time_ns()//1_000_000
        for cut in cuts:
            cut._participant_fences(); cut._check_current()
            session = cut.session(cut.participant_id, cut.incarnation).value
            require(session['training_entitled'] and session['fresh_until'] > now, D.REFUSED_AUTH)
        require(now < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
        native.check()
        budget.check()
    replay, read, sizes = _replay(service, cuts[0], original, job, boundary=boundary)
    from mesh.runtime.fleet_formats.tensors import unpack
    replay_job = unpack(replay)
    if 'opening_head' in replay_job:
        require(replay_job['opening_head'] == inputs.parent, D.REFUSED_PREDECESSOR)
    if replay_job['assignment'] != inputs.assignment:
        from mesh.runtime.fleet_native_original_assignment import retained
        from mesh.runtime.owner_assignment import BlockAssignment
        # Completion advances the source revision, never the ORIGINAL G
        # input roster. Authenticate its full issued-head/receipt proof and
        # every unchanged current owner before retaining those exact bytes.
        proved = retained(cuts[0], replay_job['assignment'], BlockAssignment.from_bytes(inputs.assignment),
            sequence=job['sequence'])
        inputs = replace(inputs, assignment=proved['assignment'])
    from mesh.runtime.fleet_native_fold_transport import NativeFoldInputSource
    source = NativeFoldInputSource(inputs, replay, read=read, recheck=current,
        deadline=budget.deadline, cancel=budget.cancel, packed=service.native_packed_inputs, external_sizes=sizes)
    require(not tx.success, D.REFUSED_AUTH)
    tx.check_budget()
    boundary()
    if owner_publication is not None:
        require(elected, D.REFUSED_POLICY)
        source.check()
        return owner_publication(source, native, plan, compares, boundary)
    if commit_trained is not None:
        require(elected, D.REFUSED_POLICY)
        source.check()
        return commit_trained(source, cuts[0], compares, assignment, boundary)
    return source, cuts[0].head_cid, boundary


@contextmanager
def scope(ctx, service):
    from mesh.runtime.fleet_native_decode import request_scope
    from mesh.runtime.native_training_reads import physical_reads
    with physical_reads(service.store), service.store.request_deadline(ctx.deadline), \
            service.store.request_cancellation(getattr(ctx, 'cancel', None)), \
            request_scope(SimpleNamespace(journal=service.disk), deadline=ctx.deadline,
                          cancel=getattr(ctx, 'cancel', None), owner_decode=service.native_owner_decode), cbor.decoding_scope():
        yield


def request(ctx, body, *, bulk=False):
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    validate(body, bulk=bulk)
    service = _service(ctx)
    if body['v'] == 3 and service.ro.get('native_initialization', {}).get('v') == 3:
        from mesh.runtime.native_initial_composition import local_verifier
        local_verifier(ctx.context.relay_runtime, service)
    with service.store.read_only_request(), scope(ctx, service):
        source, head, boundary = _source(ctx, body)
        root = ids.cid(source.manifest)
        if bulk:
            require((body['source_head_cid'], body['root']) == (head, root), D.HEAD_BELOW_FLOOR)
            if body.get('layout') == 'manifest-index-v1':
                from mesh.runtime.fleet_native_fold_transport import manifest_index
                raw = cbor.encode(manifest_index(source.manifest))
            elif body.get('layout') == 'manifest-part-v1':
                from mesh.runtime.fleet_native_fold_transport import manifest_part
                raw = manifest_part(source.manifest, body['index'], body['cid'])
            elif body.get('layout') in ('manifest-resident-v1', 'manifest-window-v1'):
                raw = cbor.encode(source.group(body['cids'], resident=body['resident'],
                                               fill=body['layout'] == 'manifest-window-v1'))
            elif 'layout' in body:
                from mesh.runtime.fleet_formats.tensors import unpack
                from mesh.runtime.fleet_native_fold_transport import transfer_order
                first = list(transfer_order(unpack(source.manifest))[:32])
                raw = cbor.encode(source.group(first, manifest=True))
            elif 'cids' in body:raw = cbor.encode(source.group(body['cids']))
            else:raw = source.manifest if body['cid'] == root else source.read(body['cid'])
        else:
            raw = cbor.encode(dict(v=1, root=root, size=len(source.manifest), source_head_cid=head))
            require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        source.check()
        boundary()
        return raw
