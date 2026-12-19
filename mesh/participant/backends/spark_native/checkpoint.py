"""Chunked local checkpoint composition using existing canonical tensor bytes.

Content-addressed chunks bound transient host copies; the small root manifest
is authenticated independently by CheckpointAuthority. This is a local storage
format, not a fleet wire record. No pickle, quantization or seed reconstruction.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from threading import Lock

from mesh.runtime.fleet_formats import tensors as F
from mesh.wire import ids
from mesh.wire.status import DynStatus as D
from .tensors import capture_tensor, materialize_tree, snapshot_tree

from mesh.runtime.fleet_formats.torch_checkpoint import CHUNK, REF


@dataclass(frozen=True)
class CheckpointBundle:
    directory: Path
    manifest: bytes

    @property
    def digest(self): return ids.sha256(self.manifest)

    @classmethod
    def open(cls, directory):
        directory = Path(directory)
        return cls(directory, (directory/'manifest.cbor').read_bytes())

    def get(self, digest):
        F.require(type(digest) is str and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'invalid chunk identity')
        raw = (self.directory/digest).read_bytes()
        F.require(hashlib.sha256(raw).hexdigest() == digest, 'checkpoint chunk digest differs', D.REFUSED_DIGEST)
        return raw


class RestoreReader:
    """Bounded immutable source snapshots, private to one restore attempt."""
    def __init__(self, bundle, capacity=64*1024*1024):
        self.bundle, self.capacity = bundle, capacity
        self.cache, self.bytes, self.lock = OrderedDict(), 0, Lock()

    def get(self, digest):
        with self.lock:
            if digest in self.cache:
                self.cache.move_to_end(digest)
                return self.cache[digest]
        raw = self.bundle.get(digest)
        with self.lock:
            if digest not in self.cache and len(raw) <= self.capacity:
                while self.bytes+len(raw) > self.capacity:
                    _, previous = self.cache.popitem(last=False)
                    self.bytes -= len(previous)
                self.cache[digest] = raw
                self.bytes += len(raw)
        return raw


def _tree(value, put, cache=None, *, pool=None):
    import torch
    if isinstance(value, torch.Tensor):
        key = None
        if cache is not None and value.is_cuda:
            key = (value.device, value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, value._version)
            if key in cache:
                return cache[key][1]
        flat = value.detach().contiguous().reshape(-1)
        per_chunk = max(1, CHUNK//value.element_size())
        dtype_name = str(value.dtype).removeprefix('torch.')
        starts = list(range(0, flat.numel(), per_chunk))
        chunks = []
        if pool is not None and len(starts) > 1:
            def _pack_and_hash(part_cpu, shape):
                spec = F.TensorSpec('chunk', dtype_name, shape, ('element',))
                raw = F.pack(capture_tensor(part_cpu, source_spec=spec, expected_spec=spec))
                digest = hashlib.sha256(raw).hexdigest()
                return digest, raw

            pending = []
            max_inflight = getattr(pool, '_max_workers', 4)
            for start in starts:
                part = flat[start:start+per_chunk]
                part_cpu = part.cpu() if part.is_cuda else part
                pending.append(pool.submit(_pack_and_hash, part_cpu, tuple(part.shape)))
                if len(pending) >= max_inflight:
                    digest, raw = pending.pop(0).result()
                    put(digest, raw)
                    chunks.append(digest)
            for fut in pending:
                digest, raw = fut.result()
                put(digest, raw)
                chunks.append(digest)
        else:
            for start in starts:
                part = flat[start:start+per_chunk]
                spec = F.TensorSpec('chunk', dtype_name, tuple(part.shape), ('element',))
                raw = F.pack(capture_tensor(part, source_spec=spec, expected_spec=spec))
                digest = hashlib.sha256(raw).hexdigest()
                put(digest, raw)
                chunks.append(digest)
        result = {REF: (dtype_name, tuple(value.shape), tuple(chunks))}
        if key is not None:
            cache[key] = (value, result)
        return result
    if isinstance(value, dict):
        F.require(REF not in value, 'reserved checkpoint marker collision')
        return {k: _tree(v, put, cache, pool=pool) for k, v in value.items()}
    if type(value) in (list, tuple): return type(value)(_tree(v, put, cache, pool=pool) for v in value)
    if type(value) is set: return {_tree(v, put, pool=pool) for v in value}
    return value


def _decode(value, bundle):
    import torch
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, hashes = value[REF]
        result = torch.empty(shape, dtype=getattr(torch, dtype))
        offset = 0
        if isinstance(bundle, RestoreReader) and len(hashes) > 1:
            with ThreadPoolExecutor(max_workers=2) as prefetch:
                next_fut = prefetch.submit(bundle.get, hashes[0])
                for idx in range(len(hashes)):
                    raw = next_fut.result()
                    if idx + 1 < len(hashes):
                        next_fut = prefetch.submit(bundle.get, hashes[idx + 1])
                    part = F.unpack(raw)
                    F.require(type(part) is F.TensorBytes and part.dtype == dtype and len(part.shape) == 1
                              and offset+part.shape[0] <= result.numel(), 'checkpoint chunk layout differs')
                    if part.shape[0]:
                        view = torch.frombuffer(bytearray(part.data), dtype=result.dtype)
                        result.reshape(-1)[offset:offset+part.shape[0]].copy_(view)
                    offset += part.shape[0]
        else:
            for digest in hashes:
                part = F.unpack(bundle.get(digest))
                F.require(type(part) is F.TensorBytes and part.dtype == dtype and len(part.shape) == 1
                          and offset+part.shape[0] <= result.numel(), 'checkpoint chunk layout differs')
                if part.shape[0]:
                    view = torch.frombuffer(bytearray(part.data), dtype=result.dtype)
                    result.reshape(-1)[offset:offset+part.shape[0]].copy_(view)
                offset += part.shape[0]
        F.require(offset == math.prod(shape), 'checkpoint tensor length differs')
        return result
    if type(value) is dict: return {k: _decode(v, bundle) for k, v in value.items()}
    if type(value) in (list, tuple): return type(value)(_decode(v, bundle) for v in value)
    if type(value) is set: return {_decode(v, bundle) for v in value}
    return value


def _validate(value, bundle, metadata=None):
    if metadata is None:
        def hashes(v):
            if type(v) is dict and set(v) == {REF}:
                yield from v[REF][2]
            elif type(v) is dict:
                for item in v.values(): yield from hashes(item)
            elif type(v) in (tuple, list, set):
                for item in v: yield from hashes(item)
        def inspect(digest):
            part = F.unpack(bundle.get(digest))
            F.require(type(part) is F.TensorBytes and len(part.shape) == 1, 'checkpoint chunk schema differs')
            return digest, (part.dtype, part.shape[0])
        import os
        with ThreadPoolExecutor(max_workers=min(8, max(4, os.cpu_count() or 4))) as pool:
            metadata = dict(pool.map(inspect, dict.fromkeys(hashes(value))))
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, chunks = value[REF]
        F.require(type(dtype) is str and dtype in F.ITEMSIZE and type(shape) is tuple
                  and all(type(n) is int and n >= 0 for n in shape), 'checkpoint tensor shape differs')
        count = 0
        for digest in chunks:
            part_dtype, elements = metadata[digest]
            F.require(part_dtype == dtype, 'checkpoint chunk schema differs')
            count += elements
        F.require(count == math.prod(shape), 'checkpoint chunk inventory differs')
    elif type(value) is dict:
        for item in value.values(): _validate(item, bundle, metadata)
    elif type(value) in (tuple, list, set):
        for item in value: _validate(item, bundle, metadata)


def save(bindings, *, context, directory, steps=0, tokens=0, elapsed_ns=0):
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    def put(digest, raw):
        path = directory/digest
        if not path.exists(): path.write_bytes(raw)
    cache = {}
    state = {name: _tree(obj.state_dict(), put, cache) for name, obj in bindings.state_objects.items()}
    del cache
    rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
    if bindings.device.startswith('cuda'): rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(bindings.device))
    from .backend import context_as_dict
    manifest = F.pack(dict(format='spark-local-chunks-v1', context=context_as_dict(context), state=state,
                           rng=rng, steps=steps, tokens=tokens, elapsed_ns=elapsed_ns))
    (directory/'manifest.cbor').write_bytes(manifest)
    return CheckpointBundle(directory, manifest)


def preflight_rng(rng, device):
    import torch
    expected = {'cpu', 'cuda'} if device.startswith('cuda') else {'cpu'}
    F.require(type(rng) is dict and set(rng) == expected, 'checkpoint RNG inventory differs')
    for name, value in rng.items():
        F.require(type(value) is F.TensorBytes and value.dtype == 'uint8' and len(value.shape) == 1,
                  'checkpoint RNG layout differs')
        generator = torch.Generator(device=device if name == 'cuda' else 'cpu')
        generator.set_state(materialize_tree(value))
        F.require(snapshot_tree(generator.get_state()) == value, 'independent RNG preflight differs')


def restore(backend, bundle, authority):
    import torch
    F.require(bundle.digest == authority.digest, 'checkpoint root differs from authority', D.REFUSED_DIGEST)
    row = F.unpack(bundle.manifest)
    F.require(set(row) == {'format', 'context', 'state', 'rng', 'steps', 'tokens', 'elapsed_ns'}
              and row['format'] == 'spark-local-chunks-v1', 'checkpoint root inventory differs')
    from .backend import context_record
    F.require(context_record(row['context']) == asdict(backend.context), 'checkpoint lineage/recipe differs', D.WRONG_RUN)
    F.require(set(row['state']) == set(backend.bindings.state_objects), 'checkpoint object inventory differs')
    F.require(all(type(row[k]) is int and row[k] >= 0 for k in ('steps', 'tokens', 'elapsed_ns')), 'checkpoint counters differ')
    expected_rng = {'cpu', 'cuda'} if backend.bindings.device.startswith('cuda') else {'cpu'}
    F.require(set(row['rng']) == expected_rng, 'checkpoint RNG inventory differs')
    preflight_rng(row['rng'], backend.bindings.device)
    reader = RestoreReader(bundle)
    # Verify every source byte and the model inventory before any loader runs.
    _validate(row['state'], reader)
    F.require(set(row['state']['model']) == set(backend.specs), 'checkpoint model inventory differs')
    for name, spec in backend.specs.items():
        value = row['state']['model'][name]
        F.require(set(value) == {REF} and value[REF][:2] == (spec.dtype, spec.shape), 'checkpoint model spec differs')
    backend._model_state_layout_only()
    backend._restore_started = True
    for name in backend.bindings.restore_order:
        obj = backend.bindings.state_objects[name]
        if hasattr(obj, 'load_checkpoint_state'):
            obj.load_checkpoint_state(row['state'][name], reader)
        else:
            obj.load_state_dict(_decode(row['state'][name], reader))
    # Hash chunks again from final resident state, including aliases changed by
    # later loaders. Comparison does not write checkpoint data during readback.
    import os
    cache = {}
    readback_workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=readback_workers, thread_name_prefix='ckpt-readback') as readback_pool:
        for name, obj in backend.bindings.state_objects.items():
            F.require(F.pack(_tree(obj.state_dict(), lambda *_: None, cache, pool=readback_pool)) == F.pack(row['state'][name]),
                      'final checkpoint readback differs: '+name, D.REFUSED_DIGEST)
    del cache
    torch.set_rng_state(materialize_tree(row['rng']['cpu']))
    F.require(snapshot_tree(torch.get_rng_state()) == row['rng']['cpu'], 'CPU RNG readback differs')
    if 'cuda' in row['rng']:
        torch.cuda.set_rng_state(materialize_tree(row['rng']['cuda']), backend.bindings.device)
        F.require(snapshot_tree(torch.cuda.get_rng_state(backend.bindings.device)) == row['rng']['cuda'], 'CUDA RNG readback differs')
    backend._steps, backend._tokens, backend._elapsed_ns = row['steps'], row['tokens'], row['elapsed_ns']


class LogicalBankCheckpoint:
    """Checkpoint every resident base, including inactive/non-owned experts."""
    def __init__(self, state): self.state = state

    def state_dict(self):
        s = self.state
        if s._packed_source_up is not None:
            return dict(encoding='main-ternary2', up=s._packed_source_up, down=s._packed_source_dn,
                        up_scales=s.a_up, down_scales=s.a_dn)
        if s._ternary2_cache_is_source and s._ternary2_cache is not None and s.t_gate is None:
            kmajor_up, kmajor_dn = s._ternary2_cache
            return dict(
                encoding='main-ternary2',
                up=kmajor_up.transpose(1, 2).contiguous().reshape(-1),
                down=kmajor_dn.transpose(1, 2).contiguous().reshape(-1),
                up_scales=s.a_up,
                down_scales=s.a_dn,
            )
        F.require(not s.has_compact_fp4_source, 'unsupported logical bank checkpoint encoding')
        return dict(encoding='int8', up=s.t_up, down=s.t_dn, up_scales=s.a_up, down_scales=s.a_dn)

    def load_state_dict(self, row):
        import torch
        s = self.state
        if s._packed_source_up is None and s._ternary2_cache_is_source and s._ternary2_cache is not None and s.t_gate is None:
            kmajor_up, kmajor_dn = s._ternary2_cache
            F.require(
                set(row) == {'encoding', 'up', 'down', 'up_scales', 'down_scales'}
                and row['encoding'] == 'main-ternary2',
                'logical bank encoding differs',
            )
            e_count, f_dim, z_dim = len(s.expert_ids), int(s.inter), int(s.d_in)
            F.require(
                row['up'].dtype == kmajor_up.dtype
                and row['up'].shape == (kmajor_up.numel(),)
                and row['down'].dtype == kmajor_dn.dtype
                and row['down'].shape == (kmajor_dn.numel(),)
                and row['up_scales'].dtype == s.a_up.dtype
                and row['up_scales'].shape == s.a_up.shape
                and row['down_scales'].dtype == s.a_dn.dtype
                and row['down_scales'].shape == s.a_dn.shape,
                'logical bank layout differs',
            )
            with torch.no_grad():
                kmajor_up.copy_(row['up'].to(kmajor_up.device).view(e_count, f_dim, z_dim // 4).transpose(1, 2))
                kmajor_dn.copy_(row['down'].to(kmajor_dn.device).view(e_count, z_dim, f_dim // 4).transpose(1, 2))
                s.a_up.copy_(row['up_scales'].to(s.a_up.device))
                s.a_dn.copy_(row['down_scales'].to(s.a_dn.device))
            return
        current = self.state_dict()
        F.require(set(row) == set(current) and row['encoding'] == current['encoding'], 'logical bank encoding differs')
        with torch.no_grad():
            for name in ('up', 'down', 'up_scales', 'down_scales'):
                F.require(row[name].dtype == current[name].dtype and row[name].shape == current[name].shape,
                          'logical bank layout differs')
                current[name].copy_(row[name].to(current[name].device))
