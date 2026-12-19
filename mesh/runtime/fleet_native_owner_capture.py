"""Native owner capture against the ORIGINAL G numerical checkpoint.

This is the read-side input to contribution preparation. It cannot issue
productive work, screen a contribution, publish E, install state or satisfy
TrainerMounts. G's verification accounting remains verification accounting.
Every physical owner byte must match the independently accepted checkpoint;
neither a local counter nor the checkpoint's presence supplies authority.
"""
from copy import deepcopy

from mesh.control import schema as S
from mesh.control.native_checkpoint_source import read_manifest, source
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_checkpoint import CheckpointPublication, CheckpointReadback
from mesh.runtime.fleet_native_mlx_restore import MLXCheckpointInitializer
from mesh.runtime.fleet_native_numerical import MLX
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeOwnerNumericalCapture'
# The original MLX owner stores unsupported exact dtypes as opaque uint8.
# This fixed grammar is only for reading bytes; the actual device installer
# still asks its own framework which dtypes it supports.
MLX_DTYPES = frozenset(('float32', 'float16', 'bfloat16', 'int8', 'int16', 'int32', 'int64', 'uint8'))


class MLXCheckpointOwner(MLXCheckpointInitializer):
    """Complete owner readback, with no model, optimizer or device allocation."""
    def __init__(self, publication, observation, *, original, authority, recipe, accumulation):
        require(type(publication) is CheckpointPublication and type(original) is BlockInstallState and
            type(authority) is bytes and bool(authority) and type(recipe) is dict and
            type(accumulation) is int and accumulation > 0, D.REFUSED_BINDING)
        self.run, self.boundary = publication.run, publication.boundary
        reference = publication.validate(observation)
        require(reference['format'] == MLX, D.REFUSED_POLICY)
        self.reference = deepcopy(reference)
        self.view = CheckpointReadback(self.run, publication.read, boundary=self.boundary)
        self.header = publication.mlx_header
        require(self.header is not None and self.header['authority'] == authority and
            self.header['recipe'] == recipe and self.header['accumulation']['count'] == accumulation,
            D.REFUSED_POLICY)
        from mesh.control.native_checkpoint_policy import owner_metadata
        owner_metadata(self.header.get('owner'), self.run)
        self.records = {}
        for name, cid in self.view.index(reference)['payload'][1:]:
            tensor, separator, offset = name.rpartition('@')
            require(separator and offset.isdecimal() and tensor in self.header['arrays'], D.REFUSED_BINDING)
            self.records.setdefault(tensor, []).append((int(offset), cid))
        self.original_owner = original

    def state(self):
        require(self.header['owner']['stopped'] is False, D.REFUSED_STATE,
            'stopped owner state cannot prepare a new contribution')
        return self.owner_state(self.original_owner, storage_dtype=lambda dtype:dtype in MLX_DTYPES)


def request(fleet, body, *, deadline, cancel):
    """Same-cut native qualification, original initializer/G and ALL bits.

    This numerical-only query deliberately does not read/authorize an E head.
    CommittedReadCut.head and NativeStateInstalled retain their original full
    candidate-proof gates. Contribution admission must subsequently prove its
    current E base, T2/T5 and original productive work in their own consumers.
    """
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_pages import state
    require(type(body) is dict and set(body) == {'block', 'model', 'sequence'} and
        type(body['block']) is int and 0 <= body['block'] < fleet.learner.run_object['geometry']['B'] and
        type(body['sequence']) is int and 0 < body['sequence'] <= fleet.learner.run_object['replay_window_keys'] and
        type(body['model']) is bytes, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    fleet.learner._check()
    cut = read_grant_cut(fleet, budget, qualify=True)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(fleet.learner.run_object), D.WRONG_RUN)
    from mesh.runtime.fleet_native_window import qualified_owner, reader_for
    require(qualified_owner(reader_for(fleet, cut)) is True, D.REFUSED_CAPACITY)
    own = cut.ownership(body['block']).value
    require(own['state'] == 'ACTIVE' and (own['holder_pid'], own['holder_inc']) ==
        (fleet.learner.pid, fleet.learner.inc), D.REFUSED_TERM)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    expected, base, original, value, observed, assignment = checkpoint_owner(cut,
        block=body['block'], sequence=body['sequence'])
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        pages = fleet.state_pages
    actual = state(pages.assemble(body['model'], block=body['block'], deadline=deadline, cancel=cancel),
        cut._run, body['block'])
    require(actual.to_bytes() == expected.to_bytes(), D.REFUSED_DIGEST,
        'physical owner differs from the original G-certified complete checkpoint')
    result = dict(block=body['block'], sequence=body['sequence'], state_digest=actual.state_digest,
        rank_digests=list(actual.rank_digests()), original_state_digest=base.state_digest,
        checkpoint_cid=value['manifest_cid'], numerical_digest=observed['after']['digest'],
        source_head_cid=cut.head_cid)
    cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
    return result


def checkpoint_owner(cut, *, block, sequence):
    """Decode complete original owner bits; this conveys no E/install authority."""
    from mesh.runtime.committed_reads import CommittedReadCut
    from mesh.runtime.fleet_native_artifacts import accepted_source
    require(type(cut) is CommittedReadCut and type(block) is int and
        0 <= block < cut._run['geometry']['B'] and type(sequence) is int and
        0 < sequence <= cut._run['replay_window_keys'], D.REFUSED_BINDING)
    cut.budget.check(); cut._check_current()
    rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
    value, observed = source(rows, cut._run, participant_id=cut.participant_id,
        incarnation=cut.incarnation, sequence=sequence)
    root, original_raw, original = accepted_source(cut, run_object=cut._run, participant_id=cut.participant_id, incarnation=cut.incarnation)
    from mesh.data.native_verification import NativeVerificationWork
    assignment = NativeVerificationWork(value['request'], value['assignment'], value['authorization']).validate(cut._run)
    require(assignment['source'] == root and assignment['capacity_class'] == original['capacity_class'] in
        S.PRODUCTION_CLASSES, D.REFUSED_POLICY)
    require(observed['after']['microsteps'] == 0 and observed['after']['steps'] > 0 and
        observed['actual_tokens'] > 0, D.REFUSED_PREDECESSOR)
    from mesh.runtime import fleet_native_owner_decode
    from mesh.wire import cbor
    # All source, assignment and signature checks above execute for every
    # reader. Only the deterministic transformation of these bytes is shared.
    identity = (S.RUN_OBJECTS.encode(cut._run), root, block, cbor.encode(value['manifest_locator']),
                cbor.encode(observed['after']))
    def decode(fetch):
        return _owner_components(cut._run, original, original_raw, block, value, observed, fetch, cut.budget.check)
    expected, base = fleet_native_owner_decode.read(identity, cut.blob, decode, run=cut._run, block=block)
    # Numerical G cannot change the original stream/intake authority. Those
    # prefixes advance only in the original accepted-set publication CAS.
    for name in ('consumed_sequences', 'evidence_watermarks'):
        require(expected.component(name) == base.component(name), D.REFUSED_REPLAY)
    def lineage(value):
        return [(l,e,raw) for l,e,raw in value._rows(value.component('publication_lineage')) if l is None]
    from mesh.runtime import fleet_native_opening_numerical as opening
    original_lineage = lineage(base)
    if opening.enabled(cut._run):
        from mesh.runtime.fleet_native_state import installed_lineage
        from mesh.runtime import native_first_history, native_trained_history, native_fold_observation_store
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        # After rotation the first head is retained under the trained fold's
        # immutable parent key. Recheck its own W6 and two original copies.
        home = cut._home(block)
        if ('ownership', home, native_trained_history.time_key(block)) in cut._rows:
            parent = native_fold_observation_store.keys(cut._head['run_object_cid'], block)[2]
            record = cut.record('ownership', parent, HEAD, partition=home)
            native_first_history.accepted(cut, block, record)
        else:
            record = opening.head(cut, cut.participant_id, cut.incarnation)
        require((record.value['block'], record.value['term'], record.value['fold_seq']) == (block, 1, 1),
                D.REFUSED_PREDECESSOR)
        original_lineage = [(None, None, installed_lineage(cut._run, block, record.raw))]
    require(lineage(expected) == original_lineage, D.REFUSED_PREDECESSOR,
        'numerical owner checkpoint changed its original publication lineage')
    cut._participant_fences(); cut._check_current(); cut.budget.check()
    return expected, base, original, value, observed, assignment


def _owner_components(run, original, original_raw, block, value, observed, fetch, boundary):
    from mesh.runtime.fleet_native_initial import payload, reference
    base = reference(run, original_raw, fetch, block)
    raw = read_manifest(value['manifest_locator'], fetch, boundary)
    publication = CheckpointPublication(raw, run, fetch, boundary=boundary)
    if original['capacity_class'] == 'm5max-128':
        export = payload(original, original['descriptor']['export'], fetch)['descriptor']
        expected = MLXCheckpointOwner(publication, observed['after'], original=base,
            **{k:export[k] for k in ('authority', 'recipe', 'accumulation')}).state()
    else:
        from mesh.runtime.fleet_native_spark_owner_checkpoint import NAME, read
        initializer = payload(original, original['descriptor']['initializer'], fetch)
        require(NAME in initializer['state_objects'], D.RETRY_UNAVAILABLE,
            'original signed Spark initializer has no complete owner readback object')
        expected = read(publication, observed['after'], original=base)
    return expected, base
