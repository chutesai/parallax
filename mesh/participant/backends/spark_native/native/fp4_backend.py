"""Integration adapter for sibling grouped-forward / device-backward kernels.

Construction is an untimed, layer-at-a-time repack. Original base objects are
retained, but their forward A/E tensors become views of the new contiguous bank
so persistent expert weights are not duplicated. No production module changes.
"""
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent


def seed_for(step, expert, projection):
    return (0x13579BDF + step * 1000003 + expert * 1009 + projection * 17) & 0xffffffff


class PackedFP4Backend:
    def __init__(self, bases, first_expert_id=0, grouped_forward=True, staged_backward=True, original_module=None):
        from .packed_forward import SparseBatchedProjection
        from .device_backward import load_extension
        self.bases = list(bases)
        self.first_expert_id = first_expert_id
        self.grouped_forward = grouped_forward
        self.staged_backward = staged_backward
        self.original_module = original_module
        self.backward_ext = load_extension()
        self.projections = {}
        self.transposes = {}
        self.alphas = {}
        self.dims = {}
        for which in ('up', 'dn'):
            e = self.bases[0]
            outdim, indim = (e.W, e.Din) if which == 'up' else (e.Dout, e.W)
            alpha = float(getattr(e, 'alpha_' + which))
            if any(float(getattr(b, 'alpha_' + which)) != alpha for b in self.bases):
                raise ValueError('current grouped projection requires common expert alpha')
            a_name, e_name = which + '_A', which + '_E'
            shapes = {a_name: getattr(e, a_name).shape, e_name: getattr(e, e_name).shape}
            A = torch.stack([getattr(b, a_name).reshape(-1) for b in self.bases])
            # Release originals before allocating metadata bank.
            for i, base in enumerate(self.bases):
                setattr(base, a_name, A[i].reshape(shapes[a_name]))
            E = torch.stack([getattr(b, e_name).reshape(-1) for b in self.bases])
            for i, base in enumerate(self.bases):
                setattr(base, e_name, E[i].reshape(shapes[e_name]))
            self.projections[which] = SparseBatchedProjection(A, E, outdim, indim, alpha)
            self.transposes[which] = [getattr(b, which + 'T_packed') for b in self.bases]
            self.alphas[which] = alpha
            self.dims[which] = (outdim, indim)

    def forward(self, x, counts, which):
        if self.grouped_forward:
            return self.projections[which](x)
        if self.original_module is None:
            raise ValueError('serial control needs original_module')
        ext = self.original_module.load_extension()
        outdim, indim = self.dims[which]
        y = torch.zeros((*x.shape[:-1], outdim), dtype=torch.bfloat16, device=x.device)
        for i, (base, count) in enumerate(zip(self.bases, counts)):
            if not count:
                continue
            q, sf = ext.quantize_b(x[i, :count].contiguous(), outdim)
            y[i, :count] = ext.sparse_down(getattr(base, which + '_A'), getattr(base, which + '_E'),
                                          outdim, indim, q, sf, count, self.alphas[which])
        return y

    def backward(self, dy, counts, which, step):
        from .device_backward import dense_dgrad, dense_dgrad_batched
        outdim, indim = self.dims[which]
        seed0 = seed_for(step, self.first_expert_id, which == 'dn')
        if self.staged_backward:
            return dense_dgrad_batched(dy, self.transposes[which], indim, self.alphas[which], seed0)
        dx = torch.zeros((*dy.shape[:-1], indim), device=dy.device, dtype=torch.bfloat16)
        for i, count in enumerate(counts):
            if count:
                dx[i, :count] = dense_dgrad(dy[i, :count], self.transposes[which][i], indim,
                                            self.alphas[which], seed_for(step, self.first_expert_id+i, which == 'dn'))
        return dx
