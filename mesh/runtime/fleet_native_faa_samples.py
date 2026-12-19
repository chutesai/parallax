"""Original per-batch FAA evidence, recorded before the local optimizer changes its basis."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

from mesh.runtime.fleet_formats.tensors import TensorSpec, TensorBytes, pack, unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D

_active = ContextVar('native_faa_sample_batch', default=None)
INDEX = ('index_q_down', 'index_q_up', 'index_k_down', 'index_k_up')
GROUPS = ('gradient_sums', 'G_lm', 'F', 'C', 'Q')


def selected(run):
    return run.get('native_faa_backward', {}).get('v') == 3


def active():
    return _active.get()


def layouts():
    from mesh.runtime.fleet_native_faa_backward import specs
    result = {group: {} for group in GROUPS}
    for name, spec in specs().items():
        if name.endswith('.router.gate.weight'):
            result['G_lm'][name] = spec
            for group in ('F', 'C', 'Q'):
                size = 2 if group == 'Q' else spec.shape[0]
                dtype = 'int64' if group == 'C' else 'float32'
                result[group][name] = TensorSpec(name, dtype, (size,), ('statistic',))
        else:
            result['gradient_sums'][name] = spec
    return result


class BatchSamples:
    def __init__(self, batch, boundary):
        self.batch, self.boundary = batch, boundary
        self.values = {group: {} for group in GROUPS}
        self.counts, self.tokens = defaultdict(int), defaultdict(int)

    def add(self, group, name, value):
        dest = self.values[group]
        dest[name] = dest[name] + value if name in dest else value

    def index(self, name, gradient, count):
        require(type(count) is int and count > 0, D.REFUSED_BINDING)
        self.add('gradient_sums', name, gradient * count)
        self.counts[name] += count

    def route(self, name, count, mass, choices, quality):
        require(type(count) is int and count >= 0, D.REFUSED_BINDING)
        self.tokens[name] += count
        self.add('F', name, mass)
        self.add('C', name, choices)
        self.add('Q', name, quality)

    def retain(self, capture, put):
        expected = layouts()
        require(self.counts.keys() == expected['gradient_sums'].keys()
                and self.tokens.keys() == expected['G_lm'].keys()
                and all(t == self.batch.actual_tokens for t in self.tokens.values()), D.REFUSED_DIGEST)
        leaves = {}
        for group, specs in expected.items():
            values = self.values[group]
            require(values.keys() == specs.keys(), D.REFUSED_DIGEST)
            leaves[group] = {}
            for name, spec in specs.items():
                self.boundary()
                leaf = capture(values[name], spec)
                require(type(leaf) is TensorBytes and (leaf.dtype, leaf.shape) == (spec.dtype, spec.shape),
                        D.REFUSED_DIGEST)
                leaves[group][name] = put(pack(leaf))
        raw = cbor.encode(dict(v=1, batch_id=self.batch.batch_id, actual_tokens=self.batch.actual_tokens,
                               query_counts=dict(self.counts), T=dict(self.tokens), leaves=leaves))
        self.boundary()
        return put(raw)


@contextmanager
def recording(sink, backend, batch, capture, *, cancel=None):
    """The original journal and isolated worker each measure their own numerical call."""
    if not getattr(sink, 'faa_samples', False) or not batch.actual_tokens:
        yield None
        return
    from mesh.runtime.fleet_native_faa_backward import ReplayBackward
    from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
    from mesh.runtime.committed_reads import ReadBudget
    from threading import get_ident
    if type(sink) is ReplayBackward:
        require(sink.backend is backend and sink.batch_id == batch.batch_id and sink.samples_cid is None,
                D.REFUSED_BINDING)
        boundary, put = sink.boundary, ids.cid
    else:
        require(type(sink) is NativeNumericalJournal, D.REFUSED_AUTH)
        attempt = sink._active
        require(attempt is not None and attempt.thread == get_ident() and attempt.original is not None
                and attempt.last_batch_id + 1 == batch.batch_id and attempt.samples is None
                and backend is (sink.backend.backend if hasattr(sink.backend, 'backend') else sink.backend._session),
                D.REFUSED_BINDING)
        boundary = ReadBudget(attempt.deadline, sink.client.endpoint.cancel).check
        def put(raw):
            return sink.archive.put(raw, boundary=boundary)
    boundary()
    require(active() is None, D.REFUSED_STATE)
    observer = BatchSamples(batch, boundary)
    token = _active.set(observer)
    try:
        yield observer
        # Spark can acknowledge a fence and return from inside its row loop.
        # That interrupted objective has no sample or replay identity.
        if cancel is not None and cancel.is_set():
            return
        cid = observer.retain(capture, put)
        boundary()
        if type(sink) is ReplayBackward:
            sink.samples_cid = cid
        else:
            attempt.samples = cid
    finally:
        _active.reset(token)


def read(archive, cid, *, batch_id, actual_tokens, boundary, leaves=False, verify_leaves=False):
    require(ids.is_cid(cid) and actual_tokens > 0, D.REFUSED_DIGEST)
    frame = cbor.decode(archive.read(cid, boundary=boundary))
    expected = layouts()
    require(type(frame) is dict and set(frame) == {'v','batch_id','actual_tokens','query_counts','T','leaves'}
            and type(frame['v']) is int and frame['v'] == 1 and type(frame['batch_id']) is int
            and frame['batch_id'] == batch_id and type(frame['actual_tokens']) is int
            and frame['actual_tokens'] == actual_tokens and type(frame['query_counts']) is dict
            and frame['query_counts'].keys() == expected['gradient_sums'].keys()
            and all(type(n) is int and n > 0 for n in frame['query_counts'].values())
            and type(frame['T']) is dict and frame['T'].keys() == expected['G_lm'].keys()
            and all(type(n) is int and n == actual_tokens for n in frame['T'].values())
            and type(frame['leaves']) is dict and frame['leaves'].keys() == expected.keys(), D.REFUSED_DIGEST)
    for group, specs in expected.items():
        values = frame['leaves'][group]
        require(type(values) is dict and values.keys() == specs.keys(), D.REFUSED_DIGEST)
        for name, spec in specs.items():
            require(ids.is_cid(values[name]), D.REFUSED_DIGEST)
            if leaves or verify_leaves:
                value = unpack(archive.read(values[name], boundary=boundary))
                require(type(value) is TensorBytes and (value.dtype, value.shape) == (spec.dtype, spec.shape),
                        D.REFUSED_DIGEST)
                if leaves:
                    values[name] = value
    boundary()
    return frame


def sample_frame(publication, read_many):
    """Read only the certified sample root and its named leaves, bounded per RPC."""
    from mesh.control import schema as S
    from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
    from mesh.control.native_checkpoint_source import PART_BYTES
    from mesh.runtime.fleet_native_checkpoint_source import PREFETCH_PARTS
    sample = publication.value['samples']
    boundary = publication.boundary
    view = CheckpointReadback(publication.run, publication.read, boundary=boundary)
    args = dict(batch_id=sample['batch_id'], actual_tokens=sample['actual_tokens'], boundary=boundary)
    frame = read(view, sample['cid'], **args)
    objects = publication.value['objects']
    sizes = {}
    for group in frame['leaves'].values():
        for cid in group.values():
            require(cid in objects, D.REFUSED_DIGEST)
            row = objects[cid]
            for i, part in enumerate(row['parts']):
                size = min(PART_BYTES, row['size'] - i * PART_BYTES)
                require(sizes.setdefault(part, size) == size, D.REFUSED_DIGEST)
    # Keep at most one response in flight. Copy validated bytes into the
    # publication's existing bounded readback cache as the consumer advances.
    order = list(sizes)
    positions = {key: index for index, key in enumerate(order)}
    pending = {}
    def page(cid):
        boundary()
        if cid not in pending:
            batch, total = [], 256
            for part in order[positions[cid]:]:
                charge = sizes[part] + 64
                if len(batch) >= PREFETCH_PARTS or total + charge > S.BULK_BYTES:
                    break
                batch.append(part)
                total += charge
            values = read_many(batch)
            require(len(values) == len(batch), D.REFUSED_BINDING)
            pending.clear()
            for key, raw in zip(batch, values):
                require(type(raw) is bytes and len(raw) == sizes[key] and ids.cid(raw) == key, D.REFUSED_DIGEST)
                pending[key] = raw
        return pending[cid]
    original = publication.reader
    publication.reader = page
    try:
        return read(view, sample['cid'], leaves=True, **args)
    finally:
        publication.reader = original
