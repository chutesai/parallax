"""Frozen ternary sparse FP4 projection, truly batched across experts.

Only the linear base: caller must add adapters BEFORE ReLU-squared.
The CUTLASS batch dimension shares M/N/K and alpha; ragged counts require
zero padded inputs and downstream masking. No host scalar reads in forward.
"""
import torch
from . import sparse_batched
# Shared across layers; no extra per-layer resident scale bank.
_SFA_CACHE={}

class SparseBatchedProjection:
    def __init__(self, compressed_weights, sparse_metadata, output_dim, input_dim, alpha):
        self.A=compressed_weights.contiguous()
        self.E=sparse_metadata.contiguous()
        self.output_dim=int(output_dim);self.input_dim=int(input_dim);self.alpha=float(alpha)
        self.ext=sparse_batched.load_extension()
        self.unit_scales=None
        if self.A.ndim!=2 or self.E.ndim!=2 or self.A.shape[0]!=self.E.shape[0]:
            raise ValueError('Compressed A/E banks must be contiguous [experts, bytes]')
    def __call__(self,x):
        if x.ndim!=3 or x.shape[0]!=self.A.shape[0] or x.shape[2]!=self.input_dim:
            raise ValueError('Expected BF16 [experts, capacity, input_dim]')
        if x.shape[1]==0:
            return x.new_empty((x.shape[0],0,self.output_dim))
        q,sf=self.ext.quantize_batched(x.contiguous(),self.output_dim)
        if hasattr(self.ext,"unit_sfa_batched"):
            if self.unit_scales is None:
                key=(self.A.device.index,self.output_dim,self.input_dim,x.shape[0])
                cached=_SFA_CACHE.get(key)
                if cached is None:
                    scales=self.ext.unit_sfa_batched(self.output_dim,x.shape[1],self.input_dim,x.shape[0],self.A)
                    ready=torch.cuda.Event();ready.record(torch.cuda.current_stream(self.A.device))
                    _SFA_CACHE[key]=(scales,ready)
                self.unit_scales,ready=_SFA_CACHE[key]
                torch.cuda.current_stream(self.A.device).wait_event(ready)
            return self.ext.sparse_batched(self.A,self.E,self.output_dim,self.input_dim,q,sf,x.shape[1],self.alpha,self.unit_scales)
        return self.ext.sparse_batched(self.A,self.E,self.output_dim,self.input_dim,q,sf,x.shape[1],self.alpha)
