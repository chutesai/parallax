"""Original pre-clipping FAA matrices from the productive native optimizer window.

Leaves use the native archive's existing exact tensor codec and signed quota.
These are the physical inputs to the local optimizer. Packet normalization,
independent G verification and T24 admission each require additional evidence.
"""
from threading import get_ident

from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import TensorBytes, pack, unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def specs(shape_id=None):
    from mesh.participant.backends.mlx_native import frozen
    if shape_id is None or shape_id == frozen.SHAPE:
        pattern = frozen.PATTERN
        inventory = frozen.parameter_specs()
    else:
        cfg = frozen.config_for(shape_id)
        pattern = cfg['hybrid_override_pattern']
        inventory = frozen.parameter_specs(cfg)
    names = []
    for layer, kind in enumerate(pattern):
        if kind == 'E':
            names.append(f'layers.{layer}.router.gate.weight')
        elif kind == '*':
            names.extend(f'layers.{layer}.index_{part}.weight' for part in ('q_down', 'q_up', 'k_down', 'k_up'))
    expected = pattern.count('E') + 4 * pattern.count('*')
    require(len(names) == expected and all(key in inventory for key in names), D.REFUSED_BINDING)
    return {key: inventory[key] for key in names}


def observe(journal, backend, *, step, tokens, batch_id, gradients=None):
    """Called inside the real backend lock after backward and before clipping or update."""
    from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.participant.backends.mlx import MLXParticipant
    require(type(journal) is NativeNumericalJournal and journal.faa_backward, D.REFUSED_AUTH)
    journal._check()
    attempt = journal._active
    require(attempt is not None and attempt.thread == get_ident() and attempt.original is not None
            and attempt.backward is None and type(step) is int and step == attempt.steps
            and type(tokens) is int and tokens > 0 and type(batch_id) is int
            and batch_id == attempt.last_batch_id + 1, D.REFUSED_PREDECESSOR)
    budget = ReadBudget(attempt.deadline, journal.client.endpoint.cancel)
    original = cbor.decode(attempt.original)
    budget.check()
    require(original['before']['microsteps'] + 1 == original['class_source']['accumulation'],
            D.REFUSED_PREDECESSOR)
    if type(journal.backend) is SparkAttachment:
        require(backend is journal.backend.backend and gradients is None, D.REFUSED_BINDING)
    else:
        require(type(journal.backend) is MLXParticipant and backend is journal.backend._session
                and journal.backend._active, D.REFUSED_BINDING)
    leaves = _leaves(backend, gradients, budget.check,
                     lambda raw: journal.archive.put(raw, boundary=budget.check))
    frame = dict(v=1, original=ids.cid(attempt.original), batch_id=batch_id, window_tokens=tokens,
                 step=step, leaves=leaves)
    attempt.backward = journal.archive.put(cbor.encode(frame), boundary=budget.check)


def _leaves(backend, gradients, boundary, retain):
    """Read the precise FP32 optimizer inputs, identically on the learner and replay."""
    if gradients is None:
        from mesh.backends.spark_gb10.backend import SparkBackend
        from mesh.runtime.fleet_formats.torch_tensors import capture_tensor
        require(type(backend) is SparkBackend and backend._lock.locked()
                and backend._phase == 'before_optimizer', D.REFUSED_STATE)

        def read(name, spec):
            gradient = backend.bindings.model.get_parameter(name).grad
            require(gradient is not None, D.REFUSED_STATE, 'FAA parameter has no physical backward gradient')
            return capture_tensor(gradient.detach().contiguous(), source_spec=spec, expected_spec=spec)
    else:
        from mesh.participant.backends.mlx_native.native import from_device
        from mesh.participant.backends.mlx_native.session import ResidentSession
        require(type(backend) is ResidentSession and backend._active and type(gradients) is dict, D.REFUSED_STATE)

        def read(name, spec):
            require(name in gradients, D.REFUSED_STATE)
            return from_device(gradients[name], spec)

    leaves = {}
    for name, spec in specs().items():
        boundary()
        leaves[name] = retain(pack(read(name, spec)))
    boundary()
    return leaves


def measurement(value):
    """Exclude the learner-private PREPARED row, which contains a local monotonic deadline."""
    return ids.cid(cbor.encode({key: value[key] for key in ('v', 'batch_id', 'step', 'window_tokens', 'leaves')}))


class ReplayBackward:
    """A single measurement on the independent worker's own numerical resident."""
    def __init__(self, backend, batch_id, step, boundary, *, samples=False):
        self.backend, self.batch_id, self.step = backend, batch_id, step
        self.boundary = boundary
        self.cid = self.samples_cid = None
        self.faa_samples = samples

    def capture(self, backend, *, step, tokens, batch_id, gradients=None):
        require(self.cid is None and self.backend is backend and self.step == step
                and self.batch_id == batch_id and type(tokens) is int and tokens > 0, D.REFUSED_BINDING)
        leaves = _leaves(backend, gradients, self.boundary, ids.cid)
        self.cid = measurement(dict(v=1, step=step, batch_id=batch_id, window_tokens=tokens, leaves=leaves))


def frame(journal, root, original, *, batch_id, actual_tokens, boundary):
    require(ids.is_cid(root), D.REFUSED_DIGEST)
    raw = journal.archive.read(root, boundary=boundary)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v','original','batch_id','window_tokens','step','leaves'}
            and type(value['v']) is int and value['v'] == 1 and value['original'] == ids.cid(cbor.encode(original))
            and type(value['step']) is int and value['step'] == original['before']['steps']
            and type(value['batch_id']) is int and value['batch_id'] == batch_id
            and type(value['window_tokens']) is int and 0 < actual_tokens <= value['window_tokens']
            <= actual_tokens + original['before']['productive_tokens']
            and type(value['leaves']) is dict and value['leaves'].keys() == specs().keys()
            and all(ids.is_cid(cid) for cid in value['leaves'].values()), D.REFUSED_DIGEST)
    before = original['before']
    previous = 0
    if before['microsteps']:
        previous = journal.archive.window_tokens(original['checkpoint'], before,
            accumulation=original['class_source']['accumulation'], boundary=boundary)
    require(value['window_tokens'] == previous + actual_tokens, D.REFUSED_DIGEST)
    return value


def read_gradients(journal, sequence, *, deadline, expected_measurement=None):
    """Resolve the original G input and read every typed leaf from its physical archive."""
    journal._check()
    require(journal.faa_backward, D.REFUSED_POLICY)
    from mesh.runtime.fleet_native_replay_inputs import reconstruct
    operation = reconstruct(journal, sequence, deadline=deadline)
    original, result = cbor.decode(operation.before), cbor.decode(operation.after)
    require(result['optimizer_committed'], D.REFUSED_STATE)
    budget = ReadBudget(min(deadline, cbor.from_f64be(original['deadline'])), journal.client.endpoint.cancel)
    value = frame(journal, result['faa_backward'], original, batch_id=result['batch']['batch_id'],
                  actual_tokens=result['actual_tokens'], boundary=budget.check)
    if expected_measurement is not None:
        require(ids.is_cid(expected_measurement) and measurement(value) == expected_measurement,
                D.REFUSED_DIGEST)
    gradients = {name: _verified_leaf(journal.archive, value['leaves'][name], spec, budget.check)
                 for name, spec in specs().items()}
    journal._check()
    budget.check()
    return gradients


def _verified_leaf(archive, cid, spec, boundary):
    leaf = unpack(archive.read(cid, boundary=boundary))
    require(type(leaf) is TensorBytes and (leaf.dtype, leaf.shape) == (spec.dtype, spec.shape),
            D.REFUSED_DIGEST)
    return leaf


def job_evidence(producer, *, verify_retention=False):
    """Bind the original frame to the operation and verify physical retention for signing."""
    journal = producer.operation.numerical
    if not journal.faa_backward:
        return {}
    result = producer.result
    cid = b''
    if result['optimizer_committed']:
        value = frame(journal, result['faa_backward'], producer.original, batch_id=result['batch']['batch_id'],
                      actual_tokens=result['actual_tokens'], boundary=producer.budget.check)
        # The retained index can survive a missing or damaged physical leaf.
        # Rehash and type-check the original bytes before attesting retention.
        if verify_retention:
            for name, spec in specs().items():
                _verified_leaf(journal.archive, value['leaves'][name], spec, producer.budget.check)
            producer.budget.check()
        cid = measurement(value)
    else:
        require(result['faa_backward'] == b'', D.REFUSED_STATE)
    evidence = dict(backward_cid=cid)
    if journal.faa_samples:
        samples = result['faa_samples']
        if result['actual_tokens']:
            from mesh.runtime.fleet_native_faa_samples import read
            read(journal.archive, samples, batch_id=result['batch']['batch_id'], actual_tokens=result['actual_tokens'],
                 boundary=producer.budget.check, verify_leaves=verify_retention)
        else:
            require(samples == b'', D.REFUSED_DIGEST)
        evidence['samples_cid'] = samples
    return evidence
