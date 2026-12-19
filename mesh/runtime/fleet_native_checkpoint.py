"""Complete native numerical checkpoints using the original archive grammar.

An immutable closure is a byte source only. The original G work/result and
new signed publication policy must authorize it before it becomes a committed
checkpoint. These readers never construct a device or authorize installation.
"""
import math
from collections import OrderedDict

from mesh.control import schema as S
from mesh.control.native_faa_paging import checkpoint_samples
from mesh.control.native_checkpoint_policy import validate as policy
from mesh.runtime.fleet_formats.tensors import TensorBytes, ITEMSIZE, pack, unpack, unpacking_scope
from mesh.runtime.fleet_native_numerical import SPARK, MLX
from mesh.runtime.fleet_native_replay_archive import NativeReplayArchive, MAX_OBJECT, MAX_RECORDS
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


PART_BYTES = 512 << 10
MAX_MANIFEST = 16 << 20


def spark_chunks(state):
    """Yield tensor chunk CIDs in the order used by the original restore."""
    from mesh.runtime.fleet_formats.torch_checkpoint import REF
    if type(state) is dict and set(state) == {REF}:
        item = state[REF]
        require(type(item) is tuple and len(item) == 3 and type(item[2]) is tuple, D.REFUSED_BINDING)
        for digest in item[2]:
            require(type(digest) is str and len(digest) == 64 and
                    all(c in '0123456789abcdef' for c in digest), D.REFUSED_BINDING)
            yield ids.CID_PREFIX + bytes.fromhex(digest)
    elif type(state) in (dict, tuple, list, set):
        for child in state.values() if type(state) is dict else state:
            yield from spark_chunks(child)


class CheckpointReadback(NativeReplayArchive):
    """Original archive decoder over a bounded, independently hashed source."""
    def __init__(self, run, read, *, boundary):
        policy(run)
        require(callable(read) and callable(boundary), D.REFUSED_BINDING)
        self.run, self.policy, self.reader, self.boundary = run, run['native_replay_inputs'], read, boundary
        self.mlx_header = None
        self._checked_index = None

    def index(self, reference, *, boundary=lambda:None):
        """One bounded immutable index in this original read scope only.

        Payload/observation bytes are not numerical authority. Every record
        and every closure/observation/current-source check still executes.
        """
        self.boundary(); boundary()
        key = pack(reference)
        if self._checked_index is None or self._checked_index[0] != key:
            value = super().index(reference, boundary=boundary)
            self._checked_index = key, dict(value, observation=dict(value['observation']))
        value = self._checked_index[1]
        self.boundary(); boundary()
        # Payload is bytes or tuples of str/bytes pairs; no mutable child is
        # shared with a caller of the ordinary original archive interface.
        return dict(value, observation=dict(value['observation']))

    def read(self, cid, *, boundary):
        self.boundary(); boundary()
        require(ids.is_cid(cid), D.REFUSED_BINDING)
        raw = self.reader(cid)
        require(type(raw) is bytes and 0 < len(raw) <= MAX_OBJECT and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        boundary(); self.boundary()
        return raw

    def closure(self, reference, observation):
        """Validate every actual byte, including all tensor refs and counters."""
        index = self.index(reference, boundary=self.boundary)
        require(index['observation'] == observation, D.REFUSED_DIGEST)
        cids, size = {reference['root']}, 0
        if index['format'] == SPARK:
            from mesh.runtime.fleet_formats.spark_checkpoint import BackendContext, validate_chunk_inventory
            from dataclasses import fields
            bundle = self.spark_bundle(reference, boundary=self.boundary)
            row = unpack(bundle.manifest)
            require(type(row['context']) is dict and set(row['context']) ==
                {field.name for field in fields(BackendContext)} and
                S.binding_of(row['context']) == S.binding_of(self.run) and
                row['context']['recipe_digest'] == self.run['model']['recipe_cid'][len(ids.CID_PREFIX):] and
                row['context']['execution_profile'] == 'cuda' and
                type(row['context']['execution_recipe_id']) is str and bool(row['context']['execution_recipe_id']) and
                type(row['state']) is dict and
                bool(row['state']) and type(row['rng']) is dict and
                set(row['rng']) == {'cpu', 'cuda'} and
                all(type(value) is TensorBytes and value.dtype == 'uint8' and len(value.shape) == 1
                    for value in row['rng'].values()), D.REFUSED_BINDING)
            BackendContext(**row['context'])
            cids.add(index['payload']); size = len(bundle.manifest)
            metadata = {}
            for cid in spark_chunks(row['state']):
                raw = self.read(cid, boundary=self.boundary)
                part = unpack(raw)
                require(type(part) is TensorBytes and len(part.shape) == 1, D.REFUSED_BINDING)
                metadata[cid[len(ids.CID_PREFIX):].hex()] = part.dtype, part.shape[0]
                cids.add(cid)
                size += len(raw)
                require(size <= self.policy['max_checkpoint_bytes'] and len(cids) <= MAX_RECORDS,
                        D.REFUSED_LIMIT)
            # Original Spark restore preflight, with already checked bounded
            # chunk metadata; this path does not import Torch.
            validate_chunk_inventory(row['state'], metadata)
        else:
            require(index['format'] == MLX, D.REFUSED_BINDING)
            header, offsets = None, {}
            for record in self.mlx_records(reference, boundary=self.boundary):
                size += len(record.payload)
                if header is None:
                    header = unpack(record.payload)
                    require(type(header) is dict and type(header.get('version')) is int and
                        header['version'] in (1, 2, 3) and set(header) ==
                        {'version', 'authority', 'recipe', 'config', 'counters', 'warm', 'arrays', 'scales',
                         'expert_metadata', 'accumulation'} |
                            ({'schedule'} if header['version'] == 3 else set()) |
                            ({'owner'} if 'owner' in header and header['version'] in (2, 3) else set()) and
                        type(header.get('arrays')) is dict and
                        bool(header['arrays']) and type(header.get('counters')) is dict,
                        D.REFUSED_BINDING)
                    require(header['version'] != 2 or 'owner' in header, D.REFUSED_BINDING)
                    from mesh.control.native_checkpoint_policy import CONTEXT_POLICY, SOURCE_POLICY, owner_metadata
                    if self.run.get('native_checkpoints') in (CONTEXT_POLICY, SOURCE_POLICY):
                        owner_metadata(header.get('owner'), self.run)
                    from mesh.runtime.fleet_formats.adapters import COMPONENTS
                    from mesh.participant.backends.mlx_native import frozen
                    expected_cfg = frozen.config(self.run['model']['shape_id'])
                    require(type(header['authority']) is bytes and bool(header['authority']) and
                        header['config'] == expected_cfg and type(header['warm']) is dict and
                        set(header['warm']) == set(COMPONENTS) and
                        type(header['accumulation']) is dict and
                        header['accumulation'].get('microsteps') == observation['microsteps'] and
                        set(header['counters']) == {'steps', 'productive_tokens', 'input_tokens'} and
                        all(type(n) is int and n >= 0 for n in header['counters'].values()) and
                        header['counters']['productive_tokens'] <= header['counters']['input_tokens'],
                        D.REFUSED_BINDING)
                    require(header['counters'].get('steps') == observation['steps'] and
                        header['counters'].get('productive_tokens') == observation['productive_tokens'],
                        D.REFUSED_DIGEST)
                    for name, spec in header['arrays'].items():
                        require(type(name) is str and type(spec) is tuple and len(spec) == 2 and
                            spec[0] in {*ITEMSIZE, 'uint32'} and type(spec[1]) is tuple and
                            all(type(n) is int and n >= 0 for n in spec[1]), D.REFUSED_BINDING)
                        offsets[name] = 0
                else:
                    name, separator, position = record.name.rpartition('@')
                    require(separator == '@' and name in offsets and position.isdecimal() and
                        str(int(position)) == position and int(position) == offsets[name], D.REFUSED_BINDING)
                    value = unpack(record.payload)
                    dtype, shape = header['arrays'][name]
                    require(type(value) is TensorBytes and value.dtype == ('int32' if dtype == 'uint32' else dtype)
                        and len(value.shape) == 1 and 0 < value.shape[0] <= 1 << 20 and
                        offsets[name]+value.shape[0] <= math.prod(shape), D.REFUSED_BINDING)
                    offsets[name] += value.shape[0]
            require(header is not None and all(offsets[n] == math.prod(s[1])
                for n, s in header['arrays'].items()), D.REFUSED_DIGEST)
            cids.update(cid for _, cid in index['payload'])
        require(size == index['bytes'], D.REFUSED_DIGEST)
        self.boundary()
        if index['format'] == MLX:self.mlx_header = header
        return frozenset(cids)


def sample_source(batch_id, actual_tokens, cid):
    require(type(batch_id) is int and batch_id > 0 and type(actual_tokens) is int and actual_tokens >= 0
            and type(cid) is bytes and (ids.is_cid(cid) if actual_tokens else cid == b''), D.REFUSED_DIGEST)
    return dict(batch_id=batch_id, actual_tokens=actual_tokens, cid=cid)


def _sample_objects(view, samples):
    if samples is None or not samples['actual_tokens']:
        return frozenset()
    from mesh.runtime.fleet_native_faa_samples import read
    cid = samples['cid']
    frame = read(view, cid, batch_id=samples['batch_id'], actual_tokens=samples['actual_tokens'],
                 boundary=view.boundary, verify_leaves=True)
    return {cid, *(leaf for group in frame['leaves'].values() for leaf in group.values())}


class CheckpointPublication:
    """Fragmented source whose exact complete closure is verified at commit."""
    def __init__(self, raw, run, read, *, boundary):
        policy(run)
        require(type(raw) is bytes and 0 < len(raw) <= MAX_MANIFEST, D.REFUSED_LIMIT)
        self.value = unpack(raw)
        samples = checkpoint_samples(run)
        if samples:
            from mesh.control.native_faa_paging import validate
            validate(run)
        fields = {'v', 'reference', 'objects'} | ({'samples', 'coordinates'} if samples else set())
        require(type(self.value) is dict and set(self.value) == fields and
            type(self.value['v']) is int and self.value['v'] == (2 if samples else 1) and
            type(self.value['objects']) is dict and 0 < len(self.value['objects']) <= MAX_RECORDS,
            D.REFUSED_BINDING)
        if samples:
            source = self.value['samples']
            require(type(source) is dict and set(source) == {'batch_id', 'actual_tokens', 'cid'}, D.REFUSED_BINDING)
            sample_source(**source)
            coordinates = self.value['coordinates']
            require(type(coordinates) is dict and (not coordinates or (
                    set(coordinates) == {'node', 'step', 'tokens', 'scale'}
                    and type(coordinates['node']) is int and 0 <= coordinates['node'] < 128
                    and type(coordinates['step']) is int and coordinates['step'] > 0
                    and type(coordinates['tokens']) is int and coordinates['tokens'] >= 0
                    and type(coordinates['scale']) is float and 0 <= coordinates['scale'] <= 4)), D.REFUSED_BINDING)
        self.run, self.reader, self.boundary, self.cid = run, read, boundary, ids.cid(raw)
        # One publication/read scope, immutable content-addressed bytes only.
        # MLX often references identical zero/moment chunks thousands of times.
        # Every reference still repeats its original size/CID/type checks.
        self._parts, self._part_bytes = OrderedDict(), 0
        self.mlx_header = None
        total = 0
        for cid, row in self.value['objects'].items():
            require(ids.is_cid(cid) and type(row) is dict and set(row) == {'size', 'parts'} and
                type(row['size']) is int and 0 < row['size'] <= MAX_OBJECT and
                type(row['parts']) is tuple and len(row['parts']) == (row['size']+PART_BYTES-1)//PART_BYTES and
                all(ids.is_cid(part) for part in row['parts']), D.REFUSED_BINDING)
            total += row['size']
        require(total+len(raw) <= run['native_replay_inputs']['checkpoint_quota_bytes'], D.REFUSED_LIMIT)

    def read(self, cid):
        require(ids.is_cid(cid) and cid in self.value['objects'], D.REFUSED_BINDING)
        row, parts = self.value['objects'][cid], []
        for i, part in enumerate(row['parts']):
            self.boundary()
            raw = self._parts.get(part)
            if raw is None:
                raw = self.reader(part)
            require(type(raw) is bytes and len(raw) == min(PART_BYTES, row['size']-i*PART_BYTES) and
                ids.cid(raw) == part, D.REFUSED_DIGEST)
            if part not in self._parts:
                while self._parts and (len(self._parts) >= 256 or self._part_bytes+len(raw) > 8 << 20):
                    _, previous = self._parts.popitem(last=False)
                    self._part_bytes -= len(previous)
                self._parts[part] = raw
                self._part_bytes += len(raw)
            self._parts.move_to_end(part)
            parts.append(raw)
        raw = b''.join(parts)
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    @unpacking_scope()
    def validate(self, observation):
        view = CheckpointReadback(self.run, self.read, boundary=self.boundary)
        expected = view.closure(self.value['reference'], observation)
        expected = expected | _sample_objects(view, self.value.get('samples'))
        require(expected == set(self.value['objects']), D.REFUSED_BINDING,
            'checkpoint publication must contain exactly the full numerical closure')
        self.mlx_header = view.mlx_header
        return self.value['reference']


def prepare(archive, reference, observation, run, *, boundary, samples=None, coordinates=None):
    """Prepare exact learner archive bytes; the independent G result decides."""
    view = CheckpointReadback(run, lambda cid:archive.read(cid, boundary=boundary), boundary=boundary)
    objects = {}
    require((coordinates is not None) == (samples is not None) == checkpoint_samples(run), D.REFUSED_POLICY)
    closure = view.closure(reference, observation) | _sample_objects(view, samples)
    for cid in sorted(closure):
        raw = view.read(cid, boundary=boundary)
        objects[cid] = dict(size=len(raw), parts=tuple(ids.cid(raw[i:i+PART_BYTES])
            for i in range(0, len(raw), PART_BYTES)))
    value = dict(v=1, reference=reference, objects=objects)
    if samples is not None:
        value.update(v=2, samples=samples, coordinates=coordinates)
    manifest = pack(value)
    locations = {part:(cid, i*PART_BYTES) for cid, row in objects.items()
        for i, part in enumerate(row['parts'])}
    def read(cid):
        boundary()
        require(cid in locations, D.REFUSED_BINDING)
        source, offset = locations[cid]
        raw = archive.read(source, boundary=boundary)[offset:offset+PART_BYTES]
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw
    CheckpointPublication(manifest, run, read, boundary=boundary).validate(observation)
    return manifest, read
