"""Exact BF16 head wgrad tiles with a bounded temporary destination."""
import torch
import triton
from .cached_head import _cast_accumulate


def install(tile):
    """Explicit CUDA profile: preserve one BF16 GEMM rounding per element."""
    from . import cached_head
    from mesh.backends.spark_gb10.head import BoundedBF16Head
    original = cached_head._HeadChunk
    if tile not in (16384, 32768, 65536, 131072) or cached_head._dx384_on:
        raise ValueError('unsupported tiled head profile')
    class TiledHead(original):
        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            if not isinstance(ctx.owner, BoundedBF16Head) or not ctx.owner._fused:
                return original.backward(ctx, grad_output)
            xb, wb = ctx.saved_tensors
            with torch.autocast(device_type=grad_output.device.type, enabled=False):
                dy = grad_output.to(torch.bfloat16).reshape(-1, wb.shape[0])
                dx = None
                if ctx.needs_input_grad[0]:
                    dx = (dy @ wb).reshape(xb.shape).to(ctx.input_dtype)
                if ctx.needs_input_grad[1]:
                    if ctx.consumed:
                        raise RuntimeError('Head accumulator supports one backward per forward graph')
                    ctx.consumed = True
                    owner = ctx.owner
                    owner._validate(ctx.epoch)
                    first = owner.pending_grad is None
                    if first:
                        owner.pending_grad = torch.empty_like(owner.weight)
                    workspace = getattr(owner, '_tiled_dw_workspace', None)
                    if workspace is None:
                        workspace = torch.empty((tile, wb.shape[1]), device=wb.device,
                                                dtype=torch.bfloat16)
                        owner._tiled_dw_workspace = workspace
                    for lo in range(0, wb.shape[0], tile):
                        dw = workspace[:min(tile, wb.shape[0]-lo)]
                        torch.mm(dy[:, lo:lo+tile].T, xb.reshape(-1, wb.shape[1]), out=dw)
                        dest = owner.pending_grad[lo:lo+dw.shape[0]]
                        _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                            dw, dest, dw.numel(), first, 1024, enable_fp_fusion=False)
                        del dw
                    owner.chunks_accumulated += 1
            return dx, None, None, None, None
    cached_head._HeadChunk = TiledHead

