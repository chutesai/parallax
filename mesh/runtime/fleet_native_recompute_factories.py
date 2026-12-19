"""Fixed installed native replay factories; every initializer byte is received.

The parent must authenticate this input-only job and the worker's qualification.
The child has no control-store client, signing identity, rank channel, learner
result, G completion or publication callback. No received field selects imports.
"""
from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import unpack
from mesh.runtime.fleet_native_artifacts import validate_export, payload_size
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


FIELDS = frozenset(('v','capacity_class','run','participant_id','incarnation','source','values',
    'objects','assignment','batch','documents','rates'))


def input_fields(job):
    from mesh.runtime import fleet_native_opening_numerical as opening
    require(type(job) is dict and type(job.get('v')) is int and job['v'] in (1, 2, 3) and
            type(job.get('run')) is bytes, D.REFUSED_BINDING)
    from mesh.control.native_replay_policy import validate
    run = S.RUN_OBJECTS.decode(job['run'])
    from mesh.control.native_faa_paging import basis_required, basis_records
    from mesh.runtime import native_faa_replay_updates as updates
    basis = basis_required(run)
    first = opening.enabled(run) and job.get('sequence') == 1
    faa_fields = {'faa_bases'} if basis else set()
    if updates.enabled(run, job):
        faa_fields.add('faa_updates')
    require(set(job) == FIELDS | faa_fields | ({'opening_head'} if first else set()) |
            ({'clocks','sequence','predecessor','checkpoint_objects'} if job['v'] == 3 else
            {'clocks'} if job['v'] == 2 else set()), D.REFUSED_BINDING)
    if basis:
        basis_records(job['faa_bases'])
    if first:
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        require(type(job['opening_head']) is bytes and 0 < len(job['opening_head']) <= S.CONTROL_BYTES,
                D.REFUSED_BINDING)
        h = HEAD.decode(job['opening_head'])
        require((h['term'], h['fold_seq']) == (1, 1), D.REFUSED_PREDECESSOR)
    expected = validate(run)['v'] if 'native_replay_inputs' in run else 1
    from mesh.control.native_predecessor import enabled
    if enabled(run):
        from mesh.control.native_numerical_policy import validate as work_policy
        from mesh.control.native_numerical_policy import CHAIN_POLICY
        from mesh.control.native_work_codec import POLICY as COMPACT_POLICY
        require(work_policy(run) in (CHAIN_POLICY, COMPACT_POLICY, opening.POLICY) and expected == 2, D.REFUSED_POLICY)
        expected = 3
    require(job['v'] == expected, D.REFUSED_POLICY,
        'the signed replay policy selects the exact input grammar')
    if job['v'] in (2, 3):
        require(type(job['clocks']) is tuple and type(job['rates']) is tuple and
            len(job['clocks']) == len(job['rates']) <= 256 and
            all(type(raw) is bytes and 0 < len(raw) <= 4096 for raw in job['clocks']), D.REFUSED_BINDING)
        from mesh.runtime.fleet_native_recompute import ReplayRates
        # Validate the closed numerical operands before the parent creates a
        # worker directory. The child repeats this at its original factory.
        ReplayRates(job['rates'], boundary=lambda: None)
        from mesh.data.fleet_stream import TokenBatch
        batch = unpack(job['batch'])
        require(type(batch) is dict and set(batch) == set(TokenBatch.__dataclass_fields__) and
            type(batch['actual_tokens']) is int and batch['actual_tokens'] >= 0 and
            (batch['actual_tokens'] == 0 or bool(job['clocks'])), D.REFUSED_BINDING)
    if job['v'] == 3:
        from mesh.runtime.fleet_native_predecessor import predecessor
        updates.descriptors(job, run, predecessor(job, run))
        require(type(batch['batch_id']) is int and batch['batch_id'] == job['sequence'], D.REFUSED_PREDECESSOR)
    return run


class InputArtifacts:
    """Content-checked immutable input closure, with the original export grammar."""
    def __init__(self, job, read, boundary):
        from mesh.runtime.fleet_native_registry import inventory
        from mesh.runtime.fleet_native_payloads import decode
        require(callable(read) and callable(boundary), D.REFUSED_BINDING)
        self.run = input_fields(job)
        require(self.run['execution_profile'] == 'production', D.REFUSED_POLICY)
        self.read_object, self.boundary, self.values = read, boundary, job['values']
        require(type(self.values) is dict and len(self.values) <= 256_000 and all(ids.is_cid(cid) and
            type(parts) is tuple and 0 < len(parts) <= 32 and all(ids.is_cid(part) for part in parts)
            for cid,parts in self.values.items()), D.REFUSED_BINDING)
        require(type(job['objects']) is tuple and len(job['objects']) <= 300_000 and
            all(ids.is_cid(cid) for cid in job['objects']) and len(set(job['objects'])) == len(job['objects']),
            D.REFUSED_BINDING)
        declared = set(job['objects'])
        from mesh.runtime.fleet_native_predecessor import declared as checkpoint_parts
        from mesh.runtime.native_faa_replay_updates import part_ids
        require(declared == {part for parts in self.values.values() for part in parts} | checkpoint_parts(job) | part_ids(job), D.REFUSED_BINDING,
            'native child must not receive unreferenced observations or result blobs')
        registry = inventory(self._read(self.run['native_exports_cid']),self.run)
        entries = [e for e in registry['exports'] if (e['participant_id'],e['incarnation'],e['capacity_class']) ==
            (job['participant_id'],job['incarnation'],job['capacity_class'])]
        require(len(entries) == 1 and entries[0]['cid'] == job['source'], D.REFUSED_RECEIPT)
        self.cid = job['source']
        self.value = validate_export(unpack(self._read(self.cid)),run=self.run,
            participant_id=job['participant_id'],incarnation=job['incarnation'],
            capacity_class=job['capacity_class'])
        require(self.value['v'] in (2,3), D.REFUSED_POLICY)
        if self.value['v'] == 3:
            metadata = self.value['payload_index']
            self.value = dict(self.value,payloads=decode(self._read(metadata['cid']),metadata))
        require(set(self.values) == set(self.value['payloads']) |
            {self.cid,self.run['native_exports_cid'],self.run['capability_limits']} |
            ({self.value['payload_index']['cid']} if self.value['v'] == 3 else set()), D.REFUSED_BINDING,
            'native child must receive exactly its source closure, without result/state journals')
        from mesh.control.native_capability_policy import subject_row
        limits = S.validate_capability_limits(self.read(self.run['capability_limits']), self.run)
        self.class_row = subject_row(limits, job['capacity_class'], job['participant_id'], job['incarnation'])
        self.predecessor = None
        if job['v'] == 3:
            from mesh.runtime.fleet_native_predecessor import publication
            self.predecessor = publication(job, self.run, read, boundary)

    def restore_input(self, job, boundary):
        from mesh.runtime.native_faa_replay_updates import states
        from mesh.runtime.native_faa_anchor_manifest import restore_input
        prior, publication = self.predecessor
        return restore_input(self.run, prior, publication,
                             states(job, self.run, self.read_object, boundary), boundary)

    def _read(self, cid):
        require(cid in self.values,D.REFUSED_BINDING)
        parts, size = [], 0
        for part in self.values[cid]:
            self.boundary()
            raw = self.read_object(part)
            require(type(raw) is bytes and ids.cid(raw) == part, D.REFUSED_DIGEST)
            size += len(raw)
            from mesh.runtime.fleet_native_artifacts import PAYLOAD_BYTES_V2
            require(size <= PAYLOAD_BYTES_V2,D.REFUSED_LIMIT)
            parts.append(raw)
        raw = b''.join(parts)
        require(ids.cid(raw) == cid,D.REFUSED_DIGEST)
        self.boundary()
        return raw

    def read(self,cid):
        if cid == self.run['capability_limits'] and cid not in self.value['payloads']:
            raw = self._read(cid)
            require(len(raw) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
            return raw
        require(cid in self.value['payloads'],D.REFUSED_BINDING)
        raw = self._read(cid)
        require(len(raw) == payload_size(self.value,cid),D.REFUSED_DIGEST)
        return raw

    def read_value(self,cid):
        return unpack(self.read(cid))

    def read_many(self,cids):
        """One bounded decode group, using EVERY original object read/check.

        The fixed child receives immutable original operands only. Sharing
        their bytes within one decoder pass stores no authorization result;
        the parent still checks its original source around each object read.
        """
        from mesh.runtime.fleet_native_source_groups import MAX_VALUES,MAX_VALUE_BYTES
        self.boundary()
        require(type(cids) in (tuple,list) and len(cids) <= MAX_VALUES and
            all(ids.is_cid(cid) for cid in cids) and len(set(cids)) == len(cids) and
            all(cid in self.value['payloads'] for cid in cids),D.REFUSED_BINDING)
        require(sum(payload_size(self.value,cid) for cid in cids) <= MAX_VALUE_BYTES,D.REFUSED_LIMIT)
        result = {}
        for cid in cids:
            self.boundary()
            result[cid] = self.read(cid)
            self.boundary()
        self.boundary()
        return result


def operands(job, *, read, boundary, capacity_class):
    from mesh.data.fleet_stream import TokenBatch
    from mesh.participant.backends.mlx_native.batches import DocumentMetadata
    from mesh.runtime.fleet_native_recompute import ReplayRates, ReplayStream
    from mesh.runtime.owner_assignment import BlockAssignment
    require(job.get('capacity_class') == capacity_class,D.REFUSED_BINDING)
    artifacts = InputArtifacts(job,read,boundary)
    raw = unpack(job['batch'])
    require(type(raw) is dict and set(raw) == set(TokenBatch.__dataclass_fields__),D.REFUSED_BINDING)
    batch = TokenBatch(**raw)
    require(batch.slot_capacity == artifacts.class_row['microbatch_tokens'], D.REFUSED_POLICY,
            'replay batch capacity differs from the signed learner class')
    row = unpack(job['documents'])
    require(type(row) is dict and set(row) == {'version','batch_digest','lengths'} and
        type(row['version']) is int and row['version'] == 1,D.REFUSED_BINDING)
    documents = DocumentMetadata(row['batch_digest'],row['lengths'])
    ReplayStream(batch,documents,boundary=boundary)
    assignment = BlockAssignment.from_bytes(job['assignment'])
    from mesh.runtime.fleet_native_handoff import geometry
    require(assignment.binding == S.binding_of(artifacts.run) and assignment.geometry == geometry(artifacts.run),
        D.REFUSED_BINDING)
    blocks = assignment.blocks_for(job['participant_id'],job['incarnation'])
    require(len(blocks) == 1 and assignment.own(blocks[0])['state'] == 'ACTIVE',D.REFUSED_TERM)
    return artifacts,batch,documents,ReplayRates(job['rates'],boundary=boundary),assignment


def spark(job, *, read, boundary, root, after_checkpoint=None, after_recompute=None):
    from mesh.runtime.fleet_native_spark import spark_export
    from mesh.runtime.fleet_native_recompute import construct_spark
    from mesh.runtime.fleet_native_cuda import CudaResources
    from mesh.runtime.active_assignment import install_active_assignment
    from mesh.runtime.fleet_native_worker_files import resource_guard
    artifacts,batch,documents,rates,assignment = operands(job,read=read,boundary=boundary,
        capacity_class='spark-gb10-128')
    row = artifacts.class_row
    require(type(row.get('execution_recipe_id')) is str,D.REFUSED_POLICY,
        'native replay requires its explicit signed Spark execution recipe')
    accepted = spark_export(artifacts,artifacts.run,row['execution_recipe_id'])
    require(accepted.initializer['accumulation'] == row['accumulation'], D.REFUSED_POLICY,
            'replay initializer differs from the signed Spark accumulation')
    accepted.check_owner_assignment(assignment)
    install_active_assignment(assignment)
    boundary()
    with resource_guard(root):
        resources = CudaResources(root/'state',row['execution_recipe_id'],artifacts.run['timing']['T_coll'])
    try:
        def allowed():
            boundary()
            resources.check()
        rates.boundary = allowed
        # Authority was supplied independently by the signed source factory;
        # never derive it from a trainer's before/after readback digest.
        checkpoint, authority = accepted.checkpoint, accepted.authority
        if artifacts.predecessor is not None:
            from dataclasses import replace
            from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
            reference, _, read_checkpoint = artifacts.restore_input(job, allowed)
            checkpoint = CheckpointReadback(artifacts.run,read_checkpoint,
                boundary=allowed).spark_bundle(reference,boundary=allowed)
            row = unpack(checkpoint.manifest)
            require(row['context'] == unpack(accepted.checkpoint.manifest)['context'], D.REFUSED_POLICY)
            authority = replace(authority,digest=checkpoint.digest)
        return construct_spark(accepted,assignment,checkpoint,authority=authority,
            batch=batch,documents=documents,rates=rates,boundary=allowed,after_checkpoint=after_checkpoint,
            opening_head=job.get('opening_head'),
            after_recompute=None if after_recompute is None else
                lambda native, observed:after_recompute(native,observed,accepted))
    finally:
        with resource_guard(root):
            resources.close()


def mlx(job, *, read, boundary, root, after_checkpoint=None, after_recompute=None):
    from mesh.runtime.fleet_native_export import mlx_export
    from mesh.runtime.fleet_native_host import assigned_owner_block
    from mesh.runtime.fleet_native_mlx import owner_export
    from mesh.runtime.fleet_native_recompute import mlx_initialized as execute
    from mesh.runtime.fleet_native_schedule import NativeSchedule
    from mesh.runtime.fleet_native_bookkeeping import MLXPhysicalBookkeeping, KIND
    from mesh.participant.backends.mlx_limits import NativeMemoryGuard
    from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
    from mesh.participant.backends.mlx_state import stream_checkpoint
    artifacts,batch,documents,rates,assignment = operands(job,read=read,boundary=boundary,
        capacity_class='m5max-128')
    block = assigned_owner_block(assignment, run=artifacts.run, participant_id=job['participant_id'],
                                 incarnation=job['incarnation'])
    accepted = mlx_export(artifacts)
    require(accepted.accumulation == artifacts.class_row['accumulation'], D.REFUSED_POLICY,
            'replay initializer differs from the signed Mac accumulation')
    from mesh.runtime.fleet_native_recipe import check
    check(accepted.recipe,artifacts.run['model']['recipe_cid'],'m5max-128',artifacts.read_value)
    source = artifacts.read_value(artifacts.value['descriptor']['rates'])
    original_schedule = NativeSchedule(source,run=artifacts.run,capacity_class='m5max-128')
    original_schedule.bind_mlx_recipe(accepted.recipe)
    book = artifacts.read_value(artifacts.value['descriptor']['bookkeeping'])
    require(type(book) is dict and book.get('kind') == KIND,D.RETRY_UNAVAILABLE,
        'native replay requires the original physical MLX bookkeeping producer')
    producer = MLXPhysicalBookkeeping(book,run=artifacts.run,export=accepted)
    from mesh.runtime.fleet_native_quantizer import initialize_mlx
    initialize_mlx(accepted.recipe['sync'])
    boundary()
    limits = NativeMemoryGuard()
    def allowed():
        boundary()
        limits.check()
    # ReplayRates is a bounded local operand observer, not source authority.
    rates.boundary = allowed
    if artifacts.predecessor is None:
        original_owner = owner_export(artifacts, block)
        allowed()
        session = accepted.construct()
        session.owner = MLXBlockOwner(session,run=artifacts.run,original=original_owner)
        del original_owner
        session.schedule = original_schedule
    else:
        from mesh.runtime.fleet_native_mlx_restore import MLXCheckpointInitializer
        reference, observation, read_checkpoint = artifacts.restore_input(job, allowed)
        initializer = MLXCheckpointInitializer(accepted,run=artifacts.run,
            reference=reference,observation=observation,
            read=read_checkpoint,boundary=allowed)
        session = initializer.construct(original_owner=owner_export(artifacts,block))
    session.activate_rng()
    # The same physical checks used by the installed participant precede math.
    if artifacts.predecessor is None:
        producer.bind(session,None,session_source=lambda:session)
        if 'opening_head' in job:
            from mesh.runtime.fleet_native_opening_numerical import install
            from mesh.runtime.fleet_native_bookkeeping import physical
            install(session.owner, artifacts, block, job['opening_head'], allowed)
            session.warm.update(physical(session))
    else:
        # A trained predecessor has a different RNG/owner warm inventory.
        # Its original full restore above authenticates that inventory; repeat
        # physical equality to the received trained export, never the initial
        # source's zero-state bookkeeping digest.
        from mesh.runtime.fleet_native_bookkeeping import physical, FIELDS
        require(physical(session, include_window=True) ==
                {k:initializer.header['warm'][k] for k in FIELDS}, D.REFUSED_DIGEST)
    before = stream_checkpoint(session,lambda _:allowed())
    if artifacts.predecessor is not None:
        require(before.root == observation['digest'], D.REFUSED_DIGEST)
    def observed(native, result):
        # Authenticate the resident recipe again at the fold boundary using
        # the same original input reader as the pre-allocation check.
        allowed()
        check(native.recipe, artifacts.run['model']['recipe_cid'], 'm5max-128', artifacts.read_value)
        require(native.recipe == accepted.recipe, D.REFUSED_BINDING)
        after_recompute(native, result, accepted)
    return execute(session,expected_root=before.root,
        batch=batch,documents=documents,rates=rates,boundary=allowed,after_checkpoint=after_checkpoint,
        after_recompute=observed if after_recompute is not None else None,
        capture_backward='native_faa_backward' in artifacts.run,
        capture_samples=artifacts.run.get('native_faa_backward', {}).get('v') == 3)
