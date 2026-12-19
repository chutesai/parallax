"""Native numerical replay on separate resident objects, without fleet effects.

The caller authenticates the predecessor, inputs, qualification and original
deadline. This engine performs the actual backend restore/step/readback. Its
output is an observation, never a G result, contribution or install permit.
Production callers must run it in an isolated process: backend restore owns
process-global RNG and, on CUDA, the single-rank process group.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_numerical import MLX, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


class ReplayRates:
    """Offline original operands; recompute main's schedule, never trust a LR.

    Rows contain only clock/schedule operands, not the trainer's numerical
    result. Each original call is consumed once, in order, including cached
    calls on an accumulating optimizer step. Source authentication remains
    with the parent before dispatch and before releasing the child result.
    """
    def __init__(self, rows, *, boundary):
        require(type(rows) is tuple and len(rows) <= 256 and callable(boundary), D.REFUSED_BINDING)
        self.rows = deepcopy(rows)
        self.boundary, self.index, self.active = boundary, 0, None
        for row in self.rows:
            require(type(row) is dict and set(row) == {'step', 'clock', 'before', 'after', 'value'} and
                type(row['step']) is int and row['step'] >= 0 and type(row['clock']) is dict and
                all(type(row[k]) is bytes for k in ('before', 'after', 'value')), D.REFUSED_BINDING)
            for k in ('before', 'after'):
                state = unpack(row[k])
                require(type(state) is dict and set(state) == {'config', 'state'}, D.REFUSED_BINDING)

    def clock(self):
        self.boundary()
        require(self.index < len(self.rows), D.REFUSED_REPLAY)
        return deepcopy(self.rows[self.index]['clock'])

    def before_rate(self, schedule, step, clock):
        self.boundary()
        require(self.active is None and self.index < len(self.rows), D.UNKNOWN_COMMIT)
        row = self.rows[self.index]
        require(type(step) is int and step == row['step'] and pack(clock) == pack(row['clock']) and
            pack(schedule.state_dict()) == row['before'], D.REFUSED_PREDECESSOR)
        self.active = self.index
        return self.index

    def after_rate(self, token, schedule, value):
        self.boundary()
        require(type(token) is int and token == self.active == self.index, D.UNKNOWN_COMMIT)
        row = self.rows[self.index]
        require(pack(value) == row['value'] and pack(schedule.state_dict()) == row['after'], D.REFUSED_DIGEST)
        self.index, self.active = self.index + 1, None

    def finish(self):
        self.boundary()
        require(self.active is None and self.index == len(self.rows), D.UNKNOWN_COMMIT,
            'native recompute did not consume all original schedule calls')


def rate_operands(operation):
    """Copy exact installed operands, excluding the observed numerical result."""
    from mesh.runtime.fleet_native_replay_inputs import NativeReplayOperation
    from mesh.runtime.committed_reads import ReadBudget
    require(type(operation) is NativeReplayOperation, D.REFUSED_AUTH)
    budget = ReadBudget(operation.deadline, operation.numerical.client.endpoint.cancel)
    operation.recheck()
    rows = read_rate_operands(operation, budget)
    operation.recheck()
    return rows


def read_rate_operands(operation, budget):
    """Read the retained scheduler bytes inside the caller's verified operation."""
    archive, rows = operation.numerical.archive, []
    for _, original, result in operation.rates:
        original, result = unpack(original), unpack(result)
        rows.append(dict(step=original['step'], clock=original['source']['clock'],
            before=archive.read(original['schedule'], boundary=budget.check),
            after=archive.read(result['schedule'], boundary=budget.check), value=pack(result['value'])))
    return tuple(rows)


def schedule_from_checkpoint(state, *, run, capacity_class, rates):
    from mesh.runtime.fleet_native_schedule import NativeSchedule
    require(type(state) is dict and set(state) == {'config', 'state'} and type(rates) is ReplayRates,
        D.REFUSED_BINDING)
    schedule = NativeSchedule(dict(state['config'], state=state['state']),
        run=run, capacity_class=capacity_class)
    schedule.bind_replay(rates)
    return schedule


@dataclass(frozen=True)
class Recomputed:
    """Actual full-state readback, with no productive or publication authority."""
    before: dict
    after: dict
    batch_digest: bytes
    actual_tokens: int
    optimizer_committed: bool

    def validate(self):
        before, after = validate(self.before), validate(self.after)
        require(type(self.batch_digest) is bytes and len(self.batch_digest) == 32 and
            type(self.actual_tokens) is int and self.actual_tokens >= 0 and
            type(self.optimizer_committed) is bool and before['format'] == after['format'] and
            after['steps'] == before['steps'] + int(self.optimizer_committed) and
            after['productive_tokens'] == before['productive_tokens'] + self.actual_tokens, D.REFUSED_DIGEST)
        return self


@dataclass(frozen=True)
class RecomputedBackward(Recomputed):
    backward_cid: bytes

    def validate(self):
        super().validate()
        require(ids.is_cid(self.backward_cid) if self.optimizer_committed else (type(self.backward_cid) is bytes and self.backward_cid == b''),
                D.REFUSED_DIGEST)
        return self


@dataclass(frozen=True)
class RecomputedSamples(RecomputedBackward):
    samples_cid: bytes

    def validate(self):
        super().validate()
        require(ids.is_cid(self.samples_cid) if self.actual_tokens else (type(self.samples_cid) is bytes and self.samples_cid == b''), D.REFUSED_DIGEST)
        return self


RESULT_TYPES = (Recomputed, RecomputedBackward, RecomputedSamples)


def decode_result(value):
    require(type(value) is dict, D.REFUSED_STATE)
    cls = RecomputedSamples if 'samples_cid' in value else RecomputedBackward if 'backward_cid' in value else Recomputed
    require(value.keys() == cls.__dataclass_fields__.keys(), D.REFUSED_STATE)
    return cls(**value).validate()


def _measured(before, after, stream, committed, backward):
    fields = (before, after, stream.documents.batch_digest, stream.batch.actual_tokens, committed)
    if backward is None:
        return Recomputed(*fields).validate()
    # Signed replay fields have a fixed shape. Canonical CBOR has no null.
    cid = b'' if backward.cid is None else backward.cid
    if backward.faa_samples:
        samples = b'' if backward.samples_cid is None else backward.samples_cid
        return RecomputedSamples(*fields, cid, samples).validate()
    return RecomputedBackward(*fields, cid).validate()


class ReplayStream:
    """One immutable replay batch. No transport, G Complete or progress credit."""
    def __init__(self, batch, documents, *, boundary):
        from mesh.data.fleet_stream import TokenBatch, CorpusIdentity
        from mesh.participant.backends.mlx_native.batches import DocumentMetadata
        require(type(batch) is TokenBatch and type(documents) is DocumentMetadata and callable(boundary),
            D.REFUSED_BINDING)
        self.identity = CorpusIdentity.production()
        self.boundary, self.batch, self.documents = boundary, batch, documents
        # Repeat the original document/mask/corpus conversion before constructing
        # any device model, including the frozen 4096 sequence requirement.
        self.bound = documents.bind(batch, expected_digest=ids.sha256(documents.to_bytes()),
            identity=self.identity)
        self.pulled = self.accounted = False

    def pull(self):
        self.boundary()
        require(not self.pulled, D.REFUSED_REPLAY)
        self.pulled = True
        return self.batch

    def note_trained(self, batch):
        self.boundary()
        require(self.pulled and not self.accounted and batch is self.batch, D.REFUSED_REPLAY)
        self.accounted = True

    def retry_completions(self):
        self.boundary()
        require(self.accounted, D.REFUSED_STATE)

    def stop(self, *args, **kwargs):
        # An isolated computation cannot synthesize a committed fleet fence.
        require(False, D.REVOKED, 'native recompute stopped without fleet effects')


def spark(bindings, checkpoint, *, authority, batch, documents, rates, boundary, after_checkpoint=None,
          after_recompute=None, install_opening=None, capture_backward=False, capture_samples=False):
    """Restore/step/hash through Spark's ORIGINAL non-reentrant safe points.

    Bindings are newly constructed from an accepted source by the process's
    trusted factory. CheckpointAuthority must come from the independently
    accepted predecessor, never the trainer's observed-before digest.
    """
    from mesh.backends.spark_gb10 import CheckpointAuthority, LearnerBindings
    from mesh.participant.backends.spark import attach
    from mesh.runtime.fleet_native_numerical import capture
    require(type(bindings) is LearnerBindings and type(authority) is CheckpointAuthority and
        type(rates) is ReplayRates and rates.boundary is boundary and
        (after_recompute is None or callable(after_recompute)), D.REFUSED_BINDING)
    stream = ReplayStream(batch, documents, boundary=boundary)
    boundary()
    native = attach(bindings=bindings, checkpoint=checkpoint, authority=authority,
        stream=stream, identity=stream.identity, permission=boundary)
    try:
        boundary()
        if install_opening is not None:
            install_opening(native)
        before = capture(native, boundary=boundary)
        backward = None
        if capture_backward:
            from mesh.runtime.fleet_native_faa_backward import ReplayBackward
            backward = ReplayBackward(native.backend, batch.batch_id, before['steps'], boundary, samples=capture_samples)
            stream.replay_backward = backward
        result = native.step()
        require(stream.accounted and result.batch_id == batch.batch_id and
            result.actual_tokens == batch.actual_tokens and result.status == 'ready', D.REFUSED_STATE)
        rates.finish()
        after = capture(native, boundary=boundary, checkpoint=after_checkpoint)
        boundary()
        observed = _measured(before, after, stream, result.optimizer_applied, backward)
        if after_recompute is not None:
            after_recompute(native, observed)
            boundary()
            require(capture(native, boundary=boundary) == after, D.REFUSED_DIGEST,
                'native replay observer changed its independently computed source')
        return observed
    finally:
        native.discard()


def construct_spark(accepted, assignment, checkpoint, *, authority, batch, documents, rates, boundary,
                    after_checkpoint=None, after_recompute=None, opening_head=None):
    """The installed main CUDA constructor, not a second numerical backend."""
    from mesh.runtime.fleet_native_spark import AcceptedSpark
    require(type(accepted) is AcceptedSpark and type(rates) is ReplayRates, D.REFUSED_BINDING)
    row = unpack(checkpoint.manifest)
    state = row['state'].get('native_schedule')
    require(state is not None, D.RETRY_UNAVAILABLE, 'native replay needs the complete original scheduler')
    schedule = schedule_from_checkpoint(state, run=accepted.artifacts.run,
        capacity_class='spark-gb10-128', rates=rates)
    attached_step = row['steps']
    def prepare(original):
        require(original is batch, D.REFUSED_BINDING)
        if original.actual_tokens:
            schedule.rate(attached_step, rates.clock())
        # Match NativeDocumentStream.spark_documents, including original row
        # partitioning; a microbatch must not flatten document boundaries.
        from mesh.backends.spark_gb10.documents import DocumentLayout
        return DocumentLayout.from_lengths(original, documents.lengths)
    bindings = accepted.construct(learning_rate=lambda step, tokens:schedule.rate(step, rates.clock()),
        prepare_documents=prepare, permission=boundary, assignment=assignment, native_schedule=schedule)
    def install_opening(native):
        from mesh.runtime.fleet_native_opening_numerical import install
        artifacts = accepted.artifacts
        block, = assignment.blocks_for(artifacts.value['participant_id'], artifacts.value['incarnation'])
        accepted.mount_owner(native, assignment)
        install(native, artifacts, block, opening_head, boundary)
    return spark(bindings, checkpoint, authority=authority, batch=batch, documents=documents,
        rates=rates, boundary=boundary, after_checkpoint=after_checkpoint, after_recompute=after_recompute,
        install_opening=install_opening if opening_head is not None else None,
        capture_backward='native_faa_backward' in accepted.artifacts.run,
        capture_samples=accepted.artifacts.run.get('native_faa_backward', {}).get('v') == 3)


def _mlx_observation(session, boundary, *, checkpoint=None):
    from mesh.participant.backends.mlx_state import stream_checkpoint
    if checkpoint is not None:
        from mesh.runtime.fleet_native_replay_archive import _Capture
        require(type(checkpoint) is _Capture, D.REFUSED_BINDING)
    boundary()
    def record(value):
        boundary()
        if checkpoint is not None:checkpoint.mlx_record(value)
        boundary()
    receipt = stream_checkpoint(session, record)
    boundary()
    return validate(dict(v=1, format=MLX, digest=receipt.root, steps=session.counters['steps'],
        productive_tokens=session.counters['productive_tokens'], microsteps=session.window.microsteps))


def mlx(session, records, *, expected_root, batch, documents, rates, boundary, after_checkpoint=None,
        after_recompute=None, capture_backward=False, capture_samples=False):
    """Actual ResidentSession restore, optimizer/owner update and full readback.

    The candidate is newly constructed from its independently accepted export
    by the trusted child factory. Its whole warm/header/owner inventory remains
    subject to the ORIGINAL native restore validator. No install is published.
    """
    from mesh.participant.backends.mlx_native.session import ResidentSession
    from mesh.participant.backends.mlx_state import restore_checkpoint
    require(type(session) is ResidentSession and type(rates) is ReplayRates and
        rates.boundary is boundary and type(expected_root) is bytes and len(expected_root) == 32,
        D.REFUSED_BINDING)
    stream = ReplayStream(batch, documents, boundary=boundary)
    boundary()
    def checked_records():
        for record in records:
            boundary()
            yield record
        boundary()
    restore_checkpoint(session, checked_records(), expected_root=expected_root)
    return _mlx_step(session, stream, expected_root=expected_root, rates=rates, boundary=boundary,
        after_checkpoint=after_checkpoint, after_recompute=after_recompute, capture_backward=capture_backward,
        capture_samples=capture_samples)


def mlx_initialized(session, *, expected_root, batch, documents, rates, boundary, after_checkpoint=None,
                    after_recompute=None, capture_backward=False, capture_samples=False):
    """Compute after CanonicalExport's complete original initializer restore.

    The fixed child factory has already constructed/validated all received
    model, optimizer and owner bytes. Repeat full readback before math, without
    allocating another entire device replica to restore it into itself.
    Incoming warm records still use ``mlx`` and its original restore validator.
    """
    from mesh.participant.backends.mlx_native.session import ResidentSession
    require(type(session) is ResidentSession and type(rates) is ReplayRates and rates.boundary is boundary and
        type(expected_root) is bytes and len(expected_root) == 32,D.REFUSED_BINDING)
    stream = ReplayStream(batch,documents,boundary=boundary)
    return _mlx_step(session, stream, expected_root=expected_root, rates=rates, boundary=boundary,
        after_checkpoint=after_checkpoint, after_recompute=after_recompute, capture_backward=capture_backward,
        capture_samples=capture_samples)


def _mlx_step(session, stream, *, expected_root, rates, boundary, after_checkpoint=None, after_recompute=None,
              capture_backward=False, capture_samples=False):
    require(after_recompute is None or callable(after_recompute), D.REFUSED_BINDING)
    batch, documents = stream.batch, stream.documents
    before = _mlx_observation(session, boundary)
    require(before['digest'] == expected_root, D.REFUSED_DIGEST)
    schedule = getattr(session, 'schedule', None)
    from mesh.runtime.fleet_native_schedule import NativeSchedule
    require(type(schedule) is NativeSchedule, D.RETRY_UNAVAILABLE)
    schedule.bind_replay(rates)
    # The actual participant computes its rate immediately before calling the
    # original session. Keep that exact ordering on the isolated replica.
    step_rates = schedule(dict(session.counters), rates.clock()) if batch.actual_tokens else None
    @contextmanager
    def commit():
        boundary()
        yield
        boundary()
    backward = None
    if capture_backward:
        from mesh.runtime.fleet_native_faa_backward import ReplayBackward
        backward = ReplayBackward(session, batch.batch_id, before['steps'], boundary, samples=capture_samples)
    if batch.actual_tokens:
        measured = session.step(stream.bound, identity=stream.identity, rates=step_rates,
            boundary=lambda _:boundary(), commit_guard=commit, backward_journal=backward)
    else:
        # Match the production participant's all-masked branch exactly. A
        # zero-target replay must not call the optimizer or require a LR.
        with commit():
            session.counters['input_tokens'] += batch.input_tokens
        measured = dict(actual_tokens=0, optimizer_committed=False)
    require(measured['actual_tokens'] == batch.actual_tokens, D.REFUSED_DIGEST)
    if getattr(session, 'owner', None) is not None:
        from mesh.runtime.fleet_native_bookkeeping import physical
        session.warm.update(physical(session, include_window=True))
    else:
        # Preserve actual session RNG even for an owner-ineligible learner.
        from mesh.participant.backends.mlx_native.rng import capture as rng_capture
        session.warm['restart_book'] = dict(session.warm['restart_book'], rng=rng_capture(session._rng))
    rates.finish()
    after = _mlx_observation(session, boundary, checkpoint=after_checkpoint)
    observed = _measured(before, after, stream, measured['optimizer_committed'], backward)
    if after_recompute is not None:
        after_recompute(session, observed)
        boundary()
        require(_mlx_observation(session, boundary) == after, D.REFUSED_DIGEST,
            'native replay observer changed its independently computed source')
    return observed
