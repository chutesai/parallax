"""Defer nested main exports until the chunk writer reaches each object.

The resulting tree has exactly main's schema/bytes. Only evaluation lifetime
changes; no shared object or process-global torch behavior is patched.
"""
from copy import copy
from dataclasses import dataclass


@dataclass
class Deferred:
    read: object


def torch_uint8():
    import torch
    return torch.uint8


class ExportProxy:
    def __init__(self, source): self.source = source
    def __getattr__(self, name): return getattr(self.source, name)
    def state_dict(self):
        return Deferred(ResidentExport(self.source).checkpoint_state)


class CoordinatorCheckpoint:
    def __init__(self, coordinator): self.coordinator = coordinator
    def state_dict(self): return self.coordinator.state_dict()
    def load_state_dict(self, row):
        runtimes = list(self.coordinator.runtimes)
        pre_zero = bool(runtimes) and all(
            getattr(r, 'install_epochs', None) is not None and int(r.install_epochs.max().item()) == 0
            for r in runtimes
        )
        res = self.coordinator.load_state_dict(row)
        if pre_zero and all(
            int(r.base_versions.max().item()) == 0
            and int(r.scale_versions.max().item()) == 0
            and int(r.head_epochs.max().item()) == 0
            for r in runtimes
        ):
            for r in runtimes:
                r.install_epochs.zero_()
        return res
    def load_checkpoint_state(self, row, bundle):
        from .checkpoint import lazy_decode
        def device(path):
            # Keep main's complete all-row preflight before any bank install.
            # Packed temporary banks occupy the same UMA bytes on CUDA, but
            # main's integer unpack/validation/install now run on the GPU
            # instead of repeatedly expanding 60 GiB of codes on the CPU.
            if len(path) == 3 and path[0] == 'offnode_code_banks' and path[2] == 'codes':
                return self.coordinator.runtimes[int(path[1])].state.device
            return 'cpu'
        return self.load_state_dict(lazy_decode(row, bundle, tensor_device=device))

    def checkpoint_state(self, skip_banks=()):
        """``skip_banks``: runtime keys whose off-node bank the caller supplies itself (restore read-back only)."""
        skip_banks = frozenset(str(key) for key in skip_banks)
        c = copy(self.coordinator)
        c.runtimes = [ExportProxy(r) for r in self.coordinator.runtimes]
        c.optimizer = ExportProxy(self.coordinator.optimizer)
        # Main's top-level metadata, owner state and fencing remain authoritative.
        # Off-node banks are exported one runtime at a time, with main's own
        # row checksum and identity binding functions.
        def banks():
            from mesh.model.federated_relora import _FoldItem
            result = {}
            for i, runtime in enumerate(self.coordinator.runtimes):
                ids = [e for e in range(runtime.n_experts)
                       if self.coordinator._owner_local_src(self.coordinator._owner(_FoldItem(i, e))) is None]
                if ids and str(i) not in skip_banks:
                    result[str(i)] = Deferred(lambda i=i, ids=ids: self._bank(i, ids))
            return result
        c._export_offnode_code_banks = banks
        return c.state_dict()

    def offnode_ids(self, index):
        from mesh.model.federated_relora import _FoldItem
        c = self.coordinator
        return [e for e in range(c.runtimes[index].n_experts)
                if c._owner_local_src(c._owner(_FoldItem(index, e))) is None]

    def bank_fingerprint(self, index):
        """Everything a row binding of this runtime's off-node bank depends on, except the resident
        bank bytes and scales (those are the bank object's own checkpoint tree): the row identities,
        their base and scale versions, the scale layout and the carry rows.  None when the bank has
        a projection the bank object does not cover; the caller then derives the bank as usual.
        """
        import hashlib
        runtime = self.coordinator.runtimes[index]
        state = runtime.state
        ids = self.offnode_ids(index)
        names = tuple(runtime.projection_names)
        if (not ids or not set(names) <= {'up', 'down'} or getattr(state, 't_gate', None) is not None
                or getattr(state, 'a_gate', None) is not None):
            return None
        carry = runtime.pack_carry_rows(list(ids)).detach().to('cpu').contiguous()
        digest = hashlib.sha256(repr((str(carry.dtype), tuple(carry.shape))).encode())
        if carry.numel():
            digest.update(carry.reshape(-1).view(torch_uint8()).numpy().tobytes())
        return (tuple(int(e) for e in ids),
                tuple(int(runtime.base_versions[e]) for e in ids),
                tuple(int(runtime.scale_versions[e]) for e in ids),
                repr(getattr(runtime, 'scale_rows', None)), names, digest.hexdigest())

    def _bank(self, index, ids):
        import torch
        c = self.coordinator
        runtime = c.runtimes[index]
        codes, checksums = [], []
        # Eight rows bound decoded codes to 224 MiB, rather than 896 MiB.
        use_write_cache = bool(getattr(c, '_write_row_checksum_cache_enabled', lambda: False)())
        for start in range(0, len(ids), 8):
            selected = ids[start:start+8]
            packed, hashes = c._expert_state_checksum_rows(index, selected, use_cache=use_write_cache)
            codes.append(packed)
            checksums.extend(c._bank_row_binding(index, e, int(runtime.base_versions[e]), h)
                             for e, h in zip(selected, hashes, strict=True))
        return dict(expert_ids=ids, codes=torch.cat(codes, dim=0), row_checksums=checksums)


class TensorExport:
    """Only main's snapshot operations; transfer is deferred to each chunk."""
    def __init__(self, tensor): self.tensor = tensor
    def detach(self): return self
    def cpu(self): return self.tensor.detach()
    def clone(self): return self.tensor.detach()


def _views(value):
    import torch
    if isinstance(value, torch.Tensor): return TensorExport(value)
    if isinstance(value, dict): return {k: _views(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return type(value)(_views(v) for v in value)
    return value


class StateProxy:
    def __init__(self, source): self.source = source
    def __getattr__(self, name):
        value = getattr(self.source, name)
        # Optimizer parameter identities must remain actual runtime identities.
        if name == 'runtimes': return value
        return _views(value)


class ResidentExport:
    def __init__(self, source): self.source = source
    def state_dict(self): return self.source.state_dict()
    def load_state_dict(self, row): return self.source.load_state_dict(row)
    def load_checkpoint_state(self, row, bundle):
        from .checkpoint import lazy_decode
        return self.load_state_dict(lazy_decode(row, bundle))
    def checkpoint_state(self):
        return type(self.source).state_dict(StateProxy(self.source))
