"""Fused Metal Online-LSE + Softmax-Grad LM Head for Apple Silicon (MLX/Metal).

Replaces `head_configurable.value_and_grad` with a mathematically exact (FP32 LSE & loss,
BF16 logits/dlogits matmuls, FP32 dW accumulation) Metal-fused path that eliminates:
  1. 16x/update redundant FP32 -> BF16 cast of `[201216, 2048]` W (39.6 GB/update) via
     step-scoped caching keyed on `(id(head), shape)` (invalidated automatically when AdamW
     creates a new parameter array).
  2. Materialization of `[chunk, V]` FP32 logits AND `[chunk, V]` FP32 dlogits (3x less
     cross-entropy DRAM traffic: ~317 GB/upd -> ~105 GB/upd).
  3. 4-chunk intra-microbatch FP32 `total_dw` read-modify-write accumulation (saves ~264 GB/upd
     when `chunk_size=4096` or ~132 GB/upd at `chunk_size=2048`).
"""
from __future__ import annotations

import mlx.core as mx


_FUSED_CE_BF16_SRC = r"""
uint row = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
uint sg_id = simdgroup_index_in_threadgroup;
uint V = (uint)V_DIM;
uint V4 = V >> 2;

const device bfloat* row_b = logits + (ulong)row * V;
const device bfloat4* row_b4 = (const device bfloat4*)row_b;
device bfloat* out_b = dlogits + (ulong)row * V;
device bfloat4* out_b4 = (device bfloat4*)out_b;

// Pass 1: online safe max + sum_exp in FP32 with vectorized bfloat4 loads.
float m = -INFINITY;
float s = 0.0f;
bool nf = false;
for (uint j = tid; j < V4; j += 256) {
    bfloat4 v = row_b4[j];
    float x0 = (float)v.x;
    float x1 = (float)v.y;
    float x2 = (float)v.z;
    float x3 = (float)v.w;
    if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2) || !isfinite(x3)) nf = true;
    float mx4 = max(max(x0, x1), max(x2, x3));
    float nm = max(m, mx4);
    float corr = (s > 0.0f) ? exp(m - nm) : 0.0f;
    s = s * corr + exp(x0 - nm) + exp(x1 - nm) + exp(x2 - nm) + exp(x3 - nm);
    m = nm;
}
// Tail elements if V not divisible by 4
for (uint c = (V4 << 2) + tid; c < V; c += 256) {
    float x = (float)row_b[c];
    if (!isfinite(x)) nf = true;
    float nm = max(m, x);
    float corr = (s > 0.0f) ? exp(m - nm) : 0.0f;
    s = s * corr + exp(x - nm);
    m = nm;
}

// Simdgroup reduction
float sg_m = simd_max(m);
float sg_s = simd_sum((s > 0.0f) ? (s * exp(m - sg_m)) : 0.0f);
uint sg_nf = simd_any(nf) ? 1u : 0u;

threadgroup float tg_m[8];
threadgroup float tg_s[8];
threadgroup uint tg_nf[8];
threadgroup float tg_lse;
if (thread_index_in_simdgroup == 0) {
    tg_m[sg_id] = sg_m;
    tg_s[sg_id] = sg_s;
    tg_nf[sg_id] = sg_nf;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

int tgt = labels[row];
float inv_t = scale_buf[0];
if (tid == 0) {
    float rm = tg_m[0];
    uint any_nf = tg_nf[0];
    for (uint k = 1; k < 8; ++k) {
        rm = max(rm, tg_m[k]);
        any_nf |= tg_nf[k];
    }
    float rs = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        if (tg_s[k] > 0.0f) rs += tg_s[k] * exp(tg_m[k] - rm);
    }
    float lse = (any_nf != 0u) ? NAN : (rm + log(rs));
    tg_lse = lse;
    float tgt_logit = (tgt >= 0 && (uint)tgt < V) ? (float)row_b[tgt] : 0.0f;
    row_loss[row] = (any_nf != 0u) ? NAN : ((tgt >= 0 && (uint)tgt < V) ? (lse - tgt_logit) : 0.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float lse = tg_lse;
bool valid = (tgt >= 0 && (uint)tgt < V);
uint utgt = valid ? (uint)tgt : 0xFFFFFFFFu;
float row_scale = valid ? inv_t : 0.0f;

// Pass 2: compute dlogits = (softmax - one_hot(tgt)) * inv_t and store BF16 directly
for (uint j = tid; j < V4; j += 256) {
    bfloat4 v = row_b4[j];
    uint c0 = j << 2;
    float g0 = (exp((float)v.x - lse) - (c0     == utgt ? 1.0f : 0.0f)) * row_scale;
    float g1 = (exp((float)v.y - lse) - (c0 + 1 == utgt ? 1.0f : 0.0f)) * row_scale;
    float g2 = (exp((float)v.z - lse) - (c0 + 2 == utgt ? 1.0f : 0.0f)) * row_scale;
    float g3 = (exp((float)v.w - lse) - (c0 + 3 == utgt ? 1.0f : 0.0f)) * row_scale;
    out_b4[j] = bfloat4((bfloat)g0, (bfloat)g1, (bfloat)g2, (bfloat)g3);
}
for (uint c = (V4 << 2) + tid; c < V; c += 256) {
    float g = (exp((float)row_b[c] - lse) - (c == utgt ? 1.0f : 0.0f)) * row_scale;
    out_b[c] = (bfloat)g;
}
"""

_k_fused_ce_bf16 = mx.fast.metal_kernel(
    name="mesh_fused_ce_bf16",
    input_names=["logits", "labels", "scale_buf"],
    output_names=["dlogits", "row_loss"],
    source=_FUSED_CE_BF16_SRC,
)

# Step-scoped BF16 head weight cache: keyed on (id(head), shape). Automatically refreshes
# whenever AdamW creates a new params['embed.weight'] array on the next update!
_W_BF16_CACHE: list[tuple[int, tuple[int, int], mx.array, mx.array] | None] = [None]


def clear_head_cache():
    _W_BF16_CACHE[0] = None


def _get_cached_w_bf16(head: mx.array) -> mx.array:
    key_id = id(head)
    key_sh = (int(head.shape[0]), int(head.shape[1]))
    hit = _W_BF16_CACHE[0]
    if hit is not None and hit[0] == key_id and hit[1] == key_sh and hit[2] is head:
        return hit[3]
    w_bf = head.astype(mx.bfloat16)
    mx.eval(w_bf)
    _W_BF16_CACHE[0] = (key_id, key_sh, head, w_bf)
    return w_bf


@mx.compile
def _accumulate_dw(accumulator: mx.array, partial_bf16: mx.array) -> mx.array:
    return accumulator + partial_bf16.astype(mx.float32)


def value_and_grad(
    hidden: mx.array,
    labels: mx.array,
    head: mx.array,
    chunk_size: int = 2048,
) -> tuple[mx.array, mx.array, mx.array]:
    """Drop-in replacement for `head_configurable.value_and_grad` using fused Metal CE."""
    if hidden.ndim != 2 or labels.shape != (hidden.shape[0],) or not hidden.shape[0]:
        raise ValueError("Expected nonempty [tokens, width] and [tokens] labels")
    if head.ndim != 2 or head.shape[1] != hidden.shape[1]:
        raise ValueError("Expected [vocab, width] head")
    tokens, width = int(hidden.shape[0]), int(hidden.shape[1])
    vocab = int(head.shape[0])
    w_bf = _get_cached_w_bf16(head)
    h_bf = hidden if hidden.dtype == mx.bfloat16 else hidden.astype(mx.bfloat16)
    labels_i32 = labels if labels.dtype == mx.int32 else labels.astype(mx.int32)
    scale_buf = mx.array([1.0 / float(tokens)], dtype=mx.float32)
    mx.eval(h_bf, labels_i32, scale_buf)

    chunk = min(int(chunk_size), tokens)
    if chunk >= tokens:
        # Single-chunk path: ZERO intra-microbatch total_dw accumulation!
        logits = mx.matmul(h_bf, w_bf.T)
        dlogits, row_loss = _k_fused_ce_bf16(
            inputs=[logits, labels_i32, scale_buf],
            template=[("V_DIM", vocab)],
            grid=(256, tokens, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tokens, vocab), (tokens,)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        mx.eval(dlogits, row_loss)
        del logits
        dx = mx.matmul(dlogits, w_bf).astype(hidden.dtype)
        dw = mx.matmul(dlogits.T, h_bf).astype(mx.float32)
        loss = mx.sum(row_loss) / float(tokens)
        mx.eval(loss, dx, dw)
        del dlogits, row_loss
        return loss, dx, dw

    dx_parts = []
    loss_parts = []
    total_dw = None
    for j in range(0, tokens, chunk):
        j1 = min(j + chunk, tokens)
        c = j1 - j
        hc = h_bf[j:j1]
        yc = labels_i32[j:j1]
        logits = mx.matmul(hc, w_bf.T)
        dlogits, row_loss = _k_fused_ce_bf16(
            inputs=[logits, yc, scale_buf],
            template=[("V_DIM", vocab)],
            grid=(256, c, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(c, vocab), (c,)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        mx.eval(dlogits, row_loss)
        del logits
        dx_c = mx.matmul(dlogits, w_bf).astype(hidden.dtype)
        dw_c = mx.matmul(dlogits.T, hc)
        if total_dw is None:
            total_dw = dw_c.astype(mx.float32)
        else:
            total_dw = _accumulate_dw(total_dw, dw_c)
        mx.eval(dx_c, total_dw)
        dx_parts.append(dx_c)
        loss_parts.append(mx.sum(row_loss))
        del dlogits, row_loss, dw_c

    loss = sum(loss_parts) / float(tokens)
    dx = mx.concatenate(dx_parts, axis=0) if len(dx_parts) > 1 else dx_parts[0]
    mx.eval(loss, dx, total_dw)
    return loss, dx, total_dw
