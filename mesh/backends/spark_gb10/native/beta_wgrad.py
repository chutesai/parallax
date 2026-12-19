"""Fused widen-and-accumulate wgrad for autocast-BF16 trunk linears. [beta329]

Iteration 328 priced the micro-batch>=1 AccumulateGrad adds that every
mb0-only kernel table missed: backward mb1 - mb0 = +173 ms, of which the
fp32 elementwise add row is +128.8 ms (+650 calls). Under BF16 autocast
(cache_enabled=False) each nn.Linear weight gradient takes three passes
over the fp32 weight per extra micro-batch: the BF16 wgrad GEMM result is
widened to a fresh FP32 temporary (write), then AccumulateGrad reads that
temporary and .grad and writes .grad.

This module generalises the qualified head pattern
(tree/head_cache/cached_head.py) to plain trunk nn.Linear weights: a
custom autograd node replicates the autocast BF16 forward exactly, and in
backward widens the BF16 wgrad directly into the existing FP32 .grad with
one Triton cast-accumulate pass (the same kernel shape as the head's),
returning None for the weight so AccumulateGrad never re-reads it. The
first contribution (no .grad yet) assigns dw.float(), bit-identical to
the plain path. Per element the fused accumulation is the same
widen-then-FP32-add, in the same micro-batch order; only the FP32
temporary round trip (write + read) is deleted.

Eligibility is narrow and every other call falls through to the stock
F.linear: CUDA, BF16 autocast active, leaf FP32 rank-2 Parameter weight
(bias None or an FP32 Parameter), no backward/post-accumulate hooks on
the weight, and not in the caller-supplied exclusion set (the tied
embedding/head weight, whose accumulation the cached head owns).
Non-leaf weights (e.g. the EDA merged-projection cat) keep the plain
path, as do adapter factors (not F.linear leaves in packed mode).
"""
import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - Triton-less keeps plain path
    triton = None
    tl = None

if triton is not None:
    @triton.jit
    def _cast_accumulate329(SRC, DST, N: tl.constexpr, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(SRC + offset, offset < N, other=0).to(tl.float32)
        value = tl.load(DST + offset, offset < N, other=0) + value
        tl.store(DST + offset, value, offset < N)

_orig_linear = torch.nn.functional.linear
_orig_embedding = torch.nn.functional.embedding
_excluded_ids = frozenset()
_embed_ids = frozenset()
_installed = False
stats = {'patched_fwd': 0, 'assigned': 0, 'fused': 0, 'fallback': 0,
         'embed_fwd': 0, 'embed_assigned': 0, 'embed_direct': 0,
         'embed_fallback': 0, 'cast_hit': 0, 'cast_miss': 0,
         'xb_fp32': 0}

# [beta334] Step-scoped BF16 cast cache for the patched linears' weights
# and biases. beta329 replicated autocast cache_enabled=False and
# re-cast every FP32 master on every micro-batch (~0.77B elems x 6 B
# per mb). Weights are static within an optimizer step, so one cast
# serves all micro-batches. Validity needs no reliance on _version
# alone (custom optimizer kernels may not bump it): the harness calls
# zero_grad(set_to_none=True) at every step start, so at forward time
# param.grad is None only on the first micro-batch after an optimizer
# update -- exactly when the cached cast would be stale. Reuse
# therefore requires grad is not None AND _version/data_ptr unchanged;
# any doubt re-casts (identical values: same FP32->BF16 rounding,
# applied once). MESH_BETA334=0 restores per-call casts.
import os as _os334
_cache334_on = _os334.environ.get('MESH_BETA334', '1') == '1'
_cast_cache334 = {}


def _cached_bf16(param):
    if not _cache334_on:
        return param.detach().to(torch.bfloat16)
    hit = _cast_cache334.get(id(param))
    if (hit is not None and param.grad is not None
            and hit[0] == getattr(param, '_version', None)
            and hit[1] == param.data_ptr()):
        stats['cast_hit'] += 1
        return hit[2]
    cast = param.detach().to(torch.bfloat16)
    _cast_cache334[id(param)] = (getattr(param, '_version', None),
                                  param.data_ptr(), cast)
    stats['cast_miss'] += 1
    return cast


def _autocast_bf16():
    try:
        try:
            ac = torch.is_autocast_enabled('cuda')
        except TypeError:
            ac = torch.is_autocast_enabled()
        if not ac:
            return False
        get_dt = getattr(torch, 'get_autocast_dtype', None)
        dt = get_dt('cuda') if get_dt is not None else torch.get_autocast_gpu_dtype()
    except Exception:
        return False
    return dt == torch.bfloat16


class _BetaLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.weight_ref = weight
        ctx.input_dtype = x.dtype
        ctx.has_bias = bias is not None
        if x.dtype == torch.float32:
            stats['xb_fp32'] += 1
        xb = x.to(torch.bfloat16)
        wb = _cached_bf16(weight)
        bb = _cached_bf16(bias) if bias is not None else None
        ctx.save_for_backward(xb, wb)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return _orig_linear(xb, wb, bb)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        xb, wb = ctx.saved_tensors
        weight = ctx.weight_ref
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            dy = grad_output.to(torch.bfloat16)
            dx = None
            if ctx.needs_input_grad[0]:
                dx = torch.matmul(dy, wb).to(ctx.input_dtype)
            if ctx.needs_input_grad[1]:
                # Round the GEMM result to BF16 before its FP32 widening,
                # matching F.linear under BF16 autocast, cache_enabled=False.
                dw_bf16 = dy.reshape(-1, wb.shape[0]).t() @ xb.reshape(-1, wb.shape[1])
                if getattr(weight, '_native_objective_vjp', False):
                    # Only bias-free selector factors participate in the
                    # independent per-document VJP on this retained graph.
                    if ctx.has_bias:
                        raise ValueError('unexpected selector bias')
                    return dx, dw_bf16.float(), None
                grad = weight.grad
                if grad is None:
                    weight.grad = dw_bf16.float()
                    stats['assigned'] += 1
                elif (triton is not None and grad.dtype == torch.float32
                        and grad.is_contiguous() and grad.shape == dw_bf16.shape):
                    dw_c = dw_bf16 if dw_bf16.is_contiguous() else dw_bf16.contiguous()
                    _cast_accumulate329[(triton.cdiv(dw_c.numel(), 1024),)](
                        dw_c, grad, dw_c.numel(), 1024, enable_fp_fusion=False)
                    stats['fused'] += 1
                else:
                    grad.add_(dw_bf16.float())
                    stats['fallback'] += 1
            db = None
            if ctx.has_bias and ctx.needs_input_grad[2]:
                db = dy.reshape(-1, wb.shape[0]).sum(0).float()
        return dx, None, db


def _linear329(input, weight, bias=None):
    if (torch.is_grad_enabled()
            and isinstance(weight, torch.nn.Parameter)
            and weight.is_leaf and weight.requires_grad
            and weight.dtype == torch.float32 and weight.ndim == 2
            and weight.is_cuda and input.is_cuda
            and input.dtype in (torch.float32, torch.bfloat16)
            and id(weight) not in _excluded_ids
            and not getattr(weight, '_backward_hooks', None)
            and not getattr(weight, '_post_accumulate_grad_hooks', None)
            and (bias is None or (isinstance(bias, torch.nn.Parameter)
                                  and bias.dtype == torch.float32))
            and _autocast_bf16()):
        stats['patched_fwd'] += 1
        return _BetaLinear.apply(input, weight, bias)
    return _orig_linear(input, weight, bias)


class _DirectEmbedding(torch.autograd.Function):
    """Embedding lookup whose weight grad index-adds straight into .grad.

    The stock dense embedding backward materialises a full vocab x d
    zero tensor, index-adds the touched rows into it, and (at mb>=1)
    AccumulateGrad then adds that mostly-zero FP32 tensor into .grad:
    ~6.6 GB of traffic per micro-batch for the 201,216 x 2,048 tied
    weight to move ~33 MB of touched rows. Here the backward
    index-adds the touched rows directly into the existing .grad and
    returns None for the weight. When no .grad exists yet it assigns
    zeros+index_add, exactly the tensor AccumulateGrad would have
    assigned. Duplicate-index atomic order is nondeterministic in
    both paths (the stock CUDA embedding_dense_backward is too).
    """

    @staticmethod
    def forward(ctx, ids, weight):
        ctx.weight_ref = weight
        ctx.save_for_backward(ids)
        return _orig_embedding(ids, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (ids,) = ctx.saved_tensors
        weight = ctx.weight_ref
        if not ctx.needs_input_grad[1]:
            return None, None
        go = grad_output.reshape(-1, weight.shape[1])
        flat_ids = ids.reshape(-1)
        if go.dtype != weight.dtype:
            dense = torch.zeros_like(weight, dtype=go.dtype)
            dense.index_add_(0, flat_ids, go)
            stats['embed_fallback'] += 1
            return None, dense
        with torch.no_grad():
            grad = weight.grad
            if grad is None:
                grad = torch.zeros_like(weight)
                grad.index_add_(0, flat_ids, go)
                weight.grad = grad
                stats['embed_assigned'] += 1
            else:
                grad.index_add_(0, flat_ids, go)
                stats['embed_direct'] += 1
        return None, None


def _embedding330(input, weight, padding_idx=None, max_norm=None,
                  norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    if (torch.is_grad_enabled()
            and isinstance(weight, torch.nn.Parameter)
            and weight.is_leaf and weight.requires_grad
            and id(weight) in _embed_ids
            and weight.is_cuda and input.is_cuda
            and padding_idx is None and max_norm is None
            and not scale_grad_by_freq and not sparse
            and not getattr(weight, '_backward_hooks', None)
            and not getattr(weight, '_post_accumulate_grad_hooks', None)):
        stats['embed_fwd'] += 1
        return _DirectEmbedding.apply(input, weight)
    return _orig_embedding(input, weight, padding_idx, max_norm,
                             norm_type, scale_grad_by_freq, sparse)


def install(exclude=(), embed=()):
    """Patch F.linear/F.embedding for eligible weights. Idempotent."""
    global _excluded_ids, _embed_ids, _installed
    _excluded_ids = frozenset(id(p) for p in exclude)
    _embed_ids = frozenset(id(p) for p in embed)
    if not _installed:
        torch.nn.functional.linear = _linear329
        torch.nn.functional.embedding = _embedding330
        _installed = True
    return stats
