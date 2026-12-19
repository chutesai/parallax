"""Read-only UMA census; never call state_dict (which stages whole CPU banks)."""
import json
from pathlib import Path


def sample():
    import torch
    m = {k: int(v.split()[0])*1024 for k, v in
         (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
         if k in ('MemAvailable', 'MemFree', 'Cached', 'SwapTotal', 'SwapFree')}
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    m.update(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
             peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
             rss=int(status['VmRSS'].split()[0])*1024,
             process_swap=int(status['VmSwap'].split()[0])*1024)
    return m


def tensors(value, seen=None):
    import torch
    import types
    seen = set() if seen is None else seen
    if id(value) in seen: return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values(): yield from tensors(v, seen)
    elif isinstance(value, (list, tuple, set)):
        for v in value: yield from tensors(v, seen)
    elif hasattr(value, '__dict__') and not isinstance(value, (type, types.ModuleType, types.FunctionType, types.MethodType)):
        yield from tensors(vars(value), seen)


def storages(values):
    result = {}
    for t in values:
        if t.device.type == 'meta': continue
        s = t.untyped_storage()
        if s.nbytes(): result[(str(t.device), s.data_ptr())] = s.nbytes()
    return result


def census(model, coordinator, trunk):
    from .native import beta_wgrad
    rows, seen = {}, set()
    groups = {'parameters': list(model.parameters()),
              'gradients': [p.grad for p in model.parameters() if p.grad is not None],
              'adapter_anchors': [r.anchors for r in coordinator.runtimes],
              'adapter_moments': coordinator.optimizer.moments,
              'adapter_masters': coordinator.optimizer.adapter_masters,
              'trunk_optimizer': trunk.state,
              'logical_bases': [[getattr(r.state, n, None) for n in
                                ('_packed_source_up', '_packed_source_dn', '_packed_source_gate',
                                 '_ternary2_cache', 't_up', 't_dn', 't_gate', 'a_up', 'a_dn', 'a_gate')]
                                for r in coordinator.runtimes],
              'owner_masters': [[getattr(r.state, n, {}) for n in ('masters_up', 'masters_dn', 'masters_gate')]
                                 for r in coordinator.runtimes],
              'wire_reference_and_residual': [[getattr(r, n, None) for n in
                                      ('factor_wire_reference', 'factor_wire_residual')]
                                      for r in coordinator.runtimes],
              'native_bases_and_caches': [m.packed.backend for m in model.moes],
              'trunk_bf16_cast_cache': beta_wgrad._cast_cache334,
              'other_runtime': coordinator.runtimes,
              'other_coordinator': coordinator}
    for name, group in groups.items():
        stores = storages(tensors(group))
        fresh = {k: v for k, v in stores.items() if k not in seen}
        seen.update(stores)
        dtypes = {}
        for t in tensors(group):
            key = str(t.dtype)
            dtypes[key] = dtypes.get(key, 0) + t.numel()*t.element_size()
        pinned = {}
        for t in tensors(group):
            if t.device.type == 'cpu' and t.is_pinned():
                storage = t.untyped_storage()
                key = (str(t.device), storage.data_ptr())
                if key in fresh: pinned[key] = storage.nbytes()
        rows[name] = dict(unique_bytes=sum(fresh.values()), pinned_cpu_bytes=sum(pinned.values()),
                          cpu_bytes=sum(v for k, v in fresh.items() if k[0] == 'cpu'),
                          cuda_bytes=sum(v for k, v in fresh.items() if k[0].startswith('cuda')),
                          tensor_bytes_by_dtype=dtypes)
    return rows


def emit(phase, *, synchronize=True, **extra):
    import torch
    if synchronize: torch.cuda.synchronize()
    print(json.dumps(dict(event='memory', phase=phase, **sample(), **extra)), flush=True)


class _SavedTensor:
    # A module-level class is deliberate: a per-call class closes over the
    # original tensor, retaining its grad_fn even if its data field detaches.
    __slots__ = ('tensor', 'owner', 'key', 'tracked')
    def __init__(self, tensor, owner, key, tracked):
        self.tensor = tensor.detach()
        self.owner, self.key, self.tracked = owner, key, tracked

    def __del__(self):
        if self.tracked:
            size, count, layer = self.owner.live[self.key]
            if count == 1: del self.owner.live[self.key]
            else: self.owner.live[self.key] = (size, count-1, layer)


class ActivationCensus:
    """Deduplicate retained storage and attribute it to its saving layer."""
    def __init__(self, model):
        self.persistent = set(storages(tensors([list(model.parameters()), list(model.buffers())])))
        self.live, self.layer, self.handles = {}, 'outside', []
        for i, layer in enumerate(model.layers):
            label = str(i)+':'+type(layer).__name__
            self.handles.append(layer.register_forward_pre_hook(lambda *_, label=label: self.enter(label)))
            self.handles.append(layer.register_forward_hook(lambda *_, label=label: self.leave(label)))

    def enter(self, label): self.layer = label

    def leave(self, label):
        emit('forward:'+label, retained=self.summary())
        self.layer = 'outside'

    def summary(self):
        result = {}
        for _, (size, count, layer) in self.live.items():
            result[layer] = result.get(layer, 0)+size
        return result

    def pack(self, tensor):
        owner = self
        s = tensor.untyped_storage()
        key = (str(tensor.device), s.data_ptr())
        tracked = key not in self.persistent and s.nbytes() > 0
        if tracked:
            size, count, layer = self.live.get(key, (s.nbytes(), 0, self.layer))
            self.live[key] = (size, count+1, layer)
        return _SavedTensor(tensor, owner, key, tracked)

    @staticmethod
    def unpack(saved): return saved.tensor

    def close(self):
        for handle in self.handles: handle.remove()
