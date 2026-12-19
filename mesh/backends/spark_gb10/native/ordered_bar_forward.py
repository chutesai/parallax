"""Experimental BAR forward source reuse, with each layer's source order retained."""
import triton
import triton.language as tl


class SerialBarForwardLaunch:
    def __init__(self, original):
        self.original = original

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            from mesh.backends.spark_gb10 import ordered
            if not ordered.selected():
                return self.original[grid](*args, **kwargs)
            layers, tokens = grid
            _serial_forward[(tokens,)](*args, N_LAYERS=layers, **kwargs)
        return launch


@triton.jit
def _serial_forward(q_ptr, gamma_ptr, weighted_ptr, max_ptr, denom_ptr, src0, src1, src2, src3, src4, src5, src6, src7, src8, src9, src10, src11, src12, src13, src14, src15, n_tokens: tl.constexpr, d_model: tl.constexpr, n_blocks: tl.constexpr, eps: tl.constexpr, BLOCK_D: tl.constexpr, MAX_BLOCK_COUNT: tl.constexpr, N_LAYERS: tl.constexpr):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_model
    sources = (src0, src1, src2, src3, src4, src5, src6, src7, src8, src9, src10, src11, src12, src13, src14, src15)
    xs = ()
    inverses = ()
    for b in tl.static_range(n_blocks):
        x = tl.load(sources[b] + token * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / d_model
        inv_rms = tl.rsqrt(mean_sq + eps)
        xs += (x,)
        inverses += (inv_rms,)
    for layer_idx in range(N_LAYERS):
        q = tl.load(q_ptr + layer_idx * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(gamma_ptr + layer_idx * d_model + offs, mask=mask, other=0.0).to(tl.float32)
        qeff = q * gamma
        max_score = tl.full((), -3.4028234663852886e+38, tl.float32)
        for b in tl.static_range(n_blocks):
            score = tl.sum(xs[b] * qeff, axis=0) * inverses[b]
            max_score = tl.maximum(max_score, score)
        denom = tl.full((), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_D,), tl.float32)
        for b in tl.static_range(n_blocks):
            x = xs[b]
            score = tl.sum(x * qeff, axis=0) * inverses[b]
            weight = tl.exp(score - max_score)
            denom += weight
            acc += weight * x
        out_offset = (layer_idx * n_tokens + token) * d_model + offs
        tl.store(weighted_ptr + out_offset, acc, mask=mask)
        tl.store(max_ptr + layer_idx * n_tokens + token, max_score)
        tl.store(denom_ptr + layer_idx * n_tokens + token, denom)
