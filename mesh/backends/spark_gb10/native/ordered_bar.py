"""Layer-ordered BAR source gradients without materialized source partial planes.

The existing ordered query-token reduction is retained. The repaired BAR head
is unchanged. Selected only by the explicit performance profile.
"""
import torch
import triton
import triton.language as tl
from .ordered_join import _add_rn

class SerialBarLaunch:
    def __init__(self, original):
        self.original = original

    @property
    def overwrites_output(self):
        from mesh.backends.spark_gb10 import ordered
        return ordered.selected()

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            from mesh.backends.spark_gb10 import ordered, ordered_kernels
            if not ordered.selected():
                return self.original[grid](*args, **kwargs)
            args = list(args)
            layers, tokens = grid
            dest = args[6]
            part = torch.empty((tokens, *dest.shape), device=dest.device, dtype=torch.float32)
            args[6] = part
            _serial_layers[(tokens,)](*args, N_LAYERS=layers, **kwargs)
            ordered_kernels._reduce_fixed[(triton.cdiv(dest.numel(), 256),)](
                part, dest, dest.numel(), tokens, 256, enable_fp_fusion=False)
        return launch

@triton.jit
def _serial_layers(q_ptr, gamma_ptr, grad_weighted_ptr, grad_max_ptr, grad_denom_ptr, saved_max_ptr, grad_qeff_ptr, src0, src1, src2, src3, src4, src5, src6, src7, src8, src9, src10, src11, src12, src13, src14, src15, grad_src0, grad_src1, grad_src2, grad_src3, grad_src4, grad_src5, grad_src6, grad_src7, grad_src8, grad_src9, grad_src10, grad_src11, grad_src12, grad_src13, grad_src14, grad_src15, n_tokens: tl.constexpr, d_model: tl.constexpr, n_blocks: tl.constexpr, eps: tl.constexpr, BLOCK_D: tl.constexpr, MAX_BLOCK_COUNT: tl.constexpr, N_LAYERS: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_model
    sources = (src0, src1, src2, src3, src4, src5, src6, src7, src8, src9, src10, src11, src12, src13, src14, src15)
    destinations = (grad_src0, grad_src1, grad_src2, grad_src3, grad_src4, grad_src5, grad_src6, grad_src7, grad_src8, grad_src9, grad_src10, grad_src11, grad_src12, grad_src13, grad_src14, grad_src15)
    xs = ()
    inverses = ()
    accumulators = ()
    for b in tl.static_range(n_blocks):
        x = tl.load(sources[b] + token * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / d_model
        inv_rms = tl.rsqrt(mean_sq + eps)
        xs += (x,)
        inverses += (inv_rms,)
        accumulators += (tl.zeros((BLOCK_D,), tl.float32),)
    for layer_idx in range(N_LAYERS):
        q = tl.load(q_ptr + layer_idx * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(gamma_ptr + layer_idx * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        qeff = q * gamma
        grad_weighted = tl.load(grad_weighted_ptr + (layer_idx * n_tokens + token) * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        grad_max = tl.load(grad_max_ptr + layer_idx * n_tokens + token).to(tl.float32)
        grad_denom = tl.load(grad_denom_ptr + layer_idx * n_tokens + token).to(tl.float32)
        max_score = tl.load(saved_max_ptr + layer_idx * n_tokens + token).to(tl.float32)
        weighted_dot_sum = tl.full((), 0.0, tl.float32)
        max_count = tl.full((), 0.0, tl.float32)
        for b in tl.static_range(n_blocks):
            x = xs[b]
            inv_rms = inverses[b]
            score = tl.sum(x * qeff, axis=0) * inv_rms
            weight = tl.exp(score - max_score)
            direct = tl.sum(grad_weighted * x, axis=0) + grad_denom
            weighted_dot_sum += weight * direct
            max_count += tl.where(score == max_score, 1.0, 0.0)
        grad_qeff = tl.zeros((BLOCK_D,), tl.float32)
        next_accumulators = ()
        for b in tl.static_range(n_blocks):
            x = xs[b]
            inv_rms = inverses[b]
            score = tl.sum(x * qeff, axis=0) * inv_rms
            weight = tl.exp(score - max_score)
            direct = tl.sum(grad_weighted * x, axis=0) + grad_denom
            is_max = score == max_score
            max_share = tl.where(max_count > 0.0, 1.0 / max_count, 0.0)
            dscore = weight * direct + tl.where(is_max, (grad_max - weighted_dot_sum) * max_share, 0.0)
            dscore_dx = inv_rms * qeff - score * x * inv_rms * inv_rms / d_model
            grad_x = weight * grad_weighted + dscore * dscore_dx
            grad_qeff += dscore * inv_rms * x
            next_accumulators += (_add_rn(accumulators[b], grad_x),)
        accumulators = next_accumulators
        tl.store(grad_qeff_ptr + (token * N_LAYERS + layer_idx) * d_model + offs, grad_qeff, mask=mask)
    for b in tl.static_range(n_blocks):
        tl.store(destinations[b] + token * d_model + offs, accumulators[b], mask=mask)
