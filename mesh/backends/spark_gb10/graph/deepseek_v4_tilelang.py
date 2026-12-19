"""Optional DeepSeek-V4 TileLang inference kernels.

This module intentionally imports TileLang lazily.  Local development and CPU
tests should not require TileLang, while CUDA inference can use the official
DeepSeek-V4 sparse-attention kernel shape when TileLang is installed.
"""

from __future__ import annotations

from functools import lru_cache

import torch


def _load_tilelang():
    import tilelang
    import tilelang.language as T

    tilelang.set_log_level("WARNING")
    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
    return tilelang, T, pass_configs


@lru_cache(maxsize=32)
def _sparse_attn_kernel(n_heads: int, head_dim: int, softmax_scale: float):
    tilelang, T, pass_configs = _load_tilelang()
    bf16 = "bfloat16"
    fp32 = "float32"
    int32 = "int32"
    block = 64
    threads = 256

    @tilelang.jit(pass_configs=pass_configs)
    def kernel_factory(h: int, d: int, scale: float):
        b = T.symbolic("b")
        m = T.symbolic("m")
        n = T.symbolic("n")
        topk = T.symbolic("topk")
        n_blocks = tilelang.cdiv(topk, block)

        @T.prim_func
        def sparse_attn_kernel_(
            q: T.Tensor[(b, m, h, d), bf16],
            kv: T.Tensor[(b, n, d), bf16],
            o: T.Tensor[(b, m, h, d), bf16],
            attn_sink: T.Tensor[(h,), fp32],
            topk_idxs: T.Tensor[(b, m, topk), int32],
        ):
            with T.Kernel(m, b, threads=threads) as (bx, by):
                q_shared = T.alloc_shared((h, d), bf16)
                kv_shared = T.alloc_shared((block, d), bf16)
                o_shared = T.alloc_shared((h, d), bf16)
                acc_s_cast = T.alloc_shared((h, block), bf16)
                idxs = T.alloc_fragment(block, int32)
                acc_s = T.alloc_fragment((h, block), fp32)
                acc_o = T.alloc_fragment((h, d), fp32)
                scores_max = T.alloc_fragment(h, fp32)
                scores_max_prev = T.alloc_fragment(h, fp32)
                scores_scale = T.alloc_fragment(h, fp32)
                scores_sum = T.alloc_fragment(h, fp32)
                sum_exp = T.alloc_fragment(h, fp32)

                T.clear(acc_o)
                T.clear(sum_exp)
                T.fill(scores_max, -T.infinity(fp32))
                T.copy(q[by, bx, :, :], q_shared)
                for t in T.Pipelined(n_blocks, num_stages=2):
                    for i in T.Parallel(block):
                        idxs[i] = T.if_then_else(
                            t * block + i < topk,
                            topk_idxs[by, bx, t * block + i],
                            -1,
                        )
                    for i, j in T.Parallel(block, d):
                        kv_shared[i, j] = T.if_then_else(
                            idxs[i] != -1,
                            kv[by, idxs[i], j],
                            0,
                        )
                    for i, j in T.Parallel(h, block):
                        acc_s[i, j] = T.if_then_else(
                            idxs[j] != -1,
                            0,
                            -T.infinity(fp32),
                        )
                    T.gemm(
                        q_shared,
                        kv_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for i, j in T.Parallel(h, block):
                        acc_s[i, j] *= scale
                    T.copy(scores_max, scores_max_prev)
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(h):
                        scores_scale[i] = T.exp(scores_max_prev[i] - scores_max[i])
                    for i, j in T.Parallel(h, block):
                        acc_s[i, j] = T.exp(acc_s[i, j] - scores_max[i])
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    for i in T.Parallel(h):
                        sum_exp[i] = sum_exp[i] * scores_scale[i] + scores_sum[i]
                    T.copy(acc_s, acc_s_cast)
                    for i, j in T.Parallel(h, d):
                        acc_o[i, j] *= scores_scale[i]
                    T.gemm(acc_s_cast, kv_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(h):
                    sum_exp[i] += T.exp(attn_sink[i] - scores_max[i])
                for i, j in T.Parallel(h, d):
                    acc_o[i, j] /= sum_exp[i]
                T.copy(acc_o, o_shared)
                T.copy(o_shared, o[by, bx, :, :])

        return sparse_attn_kernel_

    return kernel_factory(n_heads, head_dim, softmax_scale)


def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Forward-only DeepSeek-V4 sparse attention.

    Args mirror the official inference kernel: q is ``[B, T, H, D]``, kv is
    ``[B, N, D]``, and topk indices are ``[B, T, K]`` with ``-1`` padding.
    """
    from third_party.deepseek_v4_official.kernel import (
        sparse_attn as official_sparse_attn,
    )

    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise TypeError("DeepSeek TileLang sparse_attn requires BF16 q/kv tensors")
    if not q.is_cuda or not kv.is_cuda:
        raise RuntimeError("DeepSeek TileLang sparse_attn requires CUDA tensors")
    return official_sparse_attn(
        q.contiguous(),
        kv.contiguous(),
        attn_sink.float(),
        topk_idxs.int().contiguous(),
        float(softmax_scale),
    )
