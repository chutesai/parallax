"""BF16-rounded MSA block maxima; unchanged PyTorch top-k/local selection.

Only the detached routing selector is replaced. The trainable auxiliary index
loss still uses the reference implementation and its original autograd path.
"""
import types
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["S", "NB"])
def _scores(Q, K, O, S, H: tl.constexpr, NB,
            SCALE: tl.constexpr, MINIMUM: tl.constexpr, BQ: tl.constexpr):
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    qi = tl.program_id(1) * BQ + tl.arange(0, BQ)
    ki = tl.program_id(2) * 128 + tl.arange(0, 128)
    d = tl.arange(0, 128)
    q = tl.load(Q + ((b * S + qi[:, None]) * H + h) * 128 + d[None, :],
                qi[:, None] < S, other=0)
    k = tl.load(K + (b * S + ki[:, None]) * 128 + d[None, :],
                ki[:, None] < S, other=0)
    # Reference einsum materializes BF16 dots, then its scalar multiply
    # materializes BF16 again before masked maximum. Preserve both boundaries.
    dot = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    scaled = (dot * SCALE).to(tl.bfloat16).to(tl.float32)
    valid = (ki[None, :] < S) & (ki[None, :] <= qi[:, None])
    maxima = tl.max(tl.where(valid, scaled, MINIMUM), axis=1)
    tl.store(O + (bh * S + qi) * NB + tl.program_id(2), maxima, qi < S)


def block_scores(q, k, *, block_q=16):
    if not (q.is_cuda and k.device == q.device and q.dtype == k.dtype == torch.bfloat16):
        raise ValueError('CUDA BF16 Q/K required')
    if q.ndim != 4 or q.shape[-1] != 128 or k.shape != (*q.shape[:2], 1, 128):
        raise ValueError('Expected Q[B,S,H,128], K[B,S,1,128]')
    b, s, h, _ = q.shape
    if s == 0:
        raise ValueError('Nonempty sequence required')
    nb = triton.cdiv(s, 128)
    out = torch.empty((b, h, s, nb), dtype=q.dtype, device=q.device)
    _scores[(b*h, triton.cdiv(s, block_q), nb)](
        q.detach().contiguous(), k.detach().contiguous(), out, s, h, nb,
        128**-.5, torch.finfo(q.dtype).min, block_q,
        num_warps=4, enable_fp_fusion=False)
    return out


@torch.no_grad()
def select(layer, q, k):
    b, s, h, _ = q.shape
    nb = triton.cdiv(s, 128)
    actual = min(layer.sparse_topk, nb)
    scores = block_scores(q, k)
    positions = torch.arange(s, device=q.device)
    top_idx = layer._select_topk_with_local(scores, positions, nb)
    out = torch.full((h, b*s, layer.sparse_topk), -1,
                     dtype=torch.int32, device=q.device)
    out[:, :, :actual] = top_idx.permute(1, 0, 2, 3).reshape(h, b*s, actual).to(torch.int32)
    key = torch.where(out < 0, torch.full_like(out, nb), out)
    return out.gather(-1, key.argsort(dim=-1)).contiguous()


def install(layer):
    if layer.head_dim != 128 or layer.block_size != 128:
        raise ValueError('Qualified selector requires head_dim=block_size=128')
    previous = layer._build_q2k_indices
    def forward(self, q, k):
        return select(self, q, k)
    layer._build_q2k_indices = types.MethodType(forward, layer)
    return previous
