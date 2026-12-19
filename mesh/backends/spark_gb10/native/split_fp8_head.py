"""Algebraic-Split FP8 LM Head + Fused 1-Pass FP8 Owned Cross-Entropy for GB10 (SM 12.1).

Naive FP8 head dX fails because dLogits = (p - one_hot(y)) * scale has a 200,000:1 per-row
dynamic range at V=201216 (-1 at target vs ~5e-6 elsewhere), underflowing FP8 E4M3 subnormals.

Exact algebraic split + analytical row-max FP8 fusion eliminates BOTH the dynamic-range spike
AND the 2-pass FP8 quantization memory traffic:
  - Owned CE forward already saved `STATS[row] = (m_row, ld_row)` where `ld_row = log(sum(exp(z - m)))`.
  - Therefore `max_j(prob[row, j]) = exp((max(z) - m) - ld) = exp(-ld)` is KNOWN ANALYTICALLY
    BEFORE reading a single logit.
  - `_backward_prob_only_fp8` reads BF16 logits ONCE, sets `p_s[row] = exp(-ld) * scale / 447.5`,
    and writes FP8 `p_q [M, V]` directly.
  - Handoff is scoped per-forward via an explicit box attached ONLY to FP8-eligible logits produced
    by `SplitFP8TiledHead.forward` (no global slot). `_SplitOwnedCrossEntropySum.backward` returns
    a 2-byte broadcast NaN sentinel; any unexpected consumer fails closed with NaN and
    `SplitFP8TiledHead.backward` raises if the handoff is missing or the sentinel leaks.
  - If logits did not originate from an FP8-eligible `SplitFP8TiledHead.forward` (e.g. M < 256 or
    M % 16 != 0), `_SplitOwnedCrossEntropySum` transparently executes exact `_CrossEntropySum`
    backward so real gradients are always produced and logits are never consumed as a gradient.
"""
from __future__ import annotations

import logging
import warnings

import torch
import triton
import triton.language as tl

from mesh.backends.sr_seed import current_sr_seed

from .cached_head import _cast_accumulate
from .fp8_dense import quantize_colwise_fp8, quantize_rowwise_fp8
from .fused_ce import _CrossEntropySum

logger = logging.getLogger(__name__)
_WARNED_FALLBACK_SHAPES: set[tuple[int, int, int, bool]] = set()
_WARNED_UNATTACHED_CE = False


def _is_broadcast_sentinel(t: torch.Tensor) -> bool:
    return t.ndim >= 2 and all(s == 0 for s in t.stride())


@triton.jit
def _hash_u01_64(idx64, seed):
    idx32 = (idx64 ^ (idx64 >> 32)).to(tl.uint32)
    x = idx32 ^ (seed.to(tl.uint32) * 0x9E3779B9)
    x = x ^ (x >> 16)
    x = x * 0x7FEB352D
    x = x ^ (x >> 15)
    x = x * 0x846CA68B
    x = x ^ (x >> 16)
    return ((x >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)


@triton.jit
def _e4m3_sr_round(x_scaled, u):
    """Unbiased stochastic rounding of float32 x_scaled into float8_e4m3fn (handles both signs).

    Preserves E[P_q * P_s] == P * scale even deep in the subnormal tail (p ~ 1e-6 at V=201216)
    where deterministic round-to-nearest truncates tail probabilities to exact 0.0.
    """
    ax = tl.minimum(tl.abs(x_scaled), 448.0)
    log2_ax = tl.log2(tl.maximum(ax, 1.0 / 64.0))
    e = tl.floor(log2_ax)
    ulp = tl.exp2(e - 3.0)
    lo = tl.floor(ax / ulp) * ulp
    frac = (ax - lo) / ulp
    mag = tl.where(u < frac, tl.minimum(lo + ulp, 448.0), lo)
    signed = tl.where(x_scaled < 0.0, -mag, mag)
    return signed.to(tl.float8e4nv)


@triton.jit
def _backward_prob_only_fp8(
    X, Y, STATS, SCALE, PQ, PS, BAD_ROW,
    SR_SEED,
    V: tl.constexpr, SX: tl.constexpr, B: tl.constexpr,
    USE_SR: tl.constexpr,
):
    """Single-pass fused CE backward -> FP8 P_q + analytical scale p_s = exp(-ld) * |scale| / 447.5.

    Uses unbiased stochastic rounding on P_q (when USE_SR=True) so tail vocab probabilities
    do not systematically underflow to 0 once p_max > 0.3.
    Race-free NaN/Inf detection: any column block observing a non-finite logit (including -inf
    where stats stay finite) or non-finite stats/scale sets BAD_ROW[row] via atomic_or; the
    caller poisons PS[row] = NaN after the kernel completes so no write race on PS[row] exists.
    """
    row = tl.program_id(0)
    pid_c = tl.program_id(1)
    col = pid_c * B + tl.arange(0, B)
    mask = col < V
    m = tl.load(STATS + row * 2)
    ld = tl.load(STATS + row * 2 + 1)
    target = tl.load(Y + row)
    scale = tl.load(SCALE).to(tl.float32)
    valid = (target >= 0) & (target < V)
    stats_bad = (m != m) | (ld != ld) | (scale != scale) | (tl.abs(m) == float("inf")) | (tl.abs(ld) == float("inf")) | (tl.abs(scale) == float("inf"))
    # Analytical row maximum of |prob * scale| = exp(-ld) * |scale| (supports negative grad_loss)
    abs_max_p = tl.exp(-ld) * tl.abs(scale)
    finite_scale = tl.where(valid & (abs_max_p > 0.0), abs_max_p / 447.5, 1.0)
    if pid_c == 0:
        tl.store(PS + row, finite_scale)
    inv_row_scale = tl.where(stats_bad, float("nan"), 1.0 / finite_scale)
    z = tl.load(X + row.to(tl.int64) * SX + col, mask=mask, other=0.0).to(tl.float32)
    z_bad = tl.sum(tl.where(mask & ((z != z) | (tl.abs(z) == float("inf"))), 1, 0), axis=0) > 0
    if stats_bad | z_bad:
        tl.atomic_or(BAD_ROW + row, 1)
    prob = tl.exp((z - m) - ld)
    val = tl.where(valid, prob * scale * inv_row_scale, 0.0)
    if USE_SR:
        u = _hash_u01_64(row.to(tl.int64) * V + col.to(tl.int64), SR_SEED)
        q = _e4m3_sr_round(val, u)
    else:
        q = tl.clamp(val, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(PQ + row.to(tl.int64) * V + col, q, mask=mask)


@triton.jit
def _rescale_colwise_fp8_from_rowfp8_kernel(
    PQ, PS, PT_Q, PT_S,
    M, V_FULL, V_LO, V_TILE,
    SR_SEED,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_SR: tl.constexpr,
):
    """Read L2-resident 1-byte FP8 slice PQ[:, V_LO:V_LO+V_TILE] * PS[:, None] and emit colwise FP8 PT_Q [V_TILE, M]."""
    vtile = tl.program_id(0)
    voffs = vtile * BLOCK_V + tl.arange(0, BLOCK_V)
    vmask = voffs < V_TILE
    v_global = V_LO + voffs
    amax = tl.zeros((BLOCK_V,), dtype=tl.float32)
    any_bad = tl.zeros((BLOCK_V,), dtype=tl.int32)
    for m0 in range(0, M, BLOCK_M):
        moffs = m0 + tl.arange(0, BLOCK_M)
        mmask = moffs < M
        ps = tl.load(PS + moffs, mask=mmask, other=0.0)
        ps_bad = mmask & ((ps != ps) | (tl.abs(ps) == float("inf")))
        any_bad = any_bad | tl.where(tl.sum(ps_bad.to(tl.int32), axis=0) > 0, 1, 0)
        pq = tl.load(
            PQ + moffs[:, None].to(tl.int64) * V_FULL + v_global[None, :].to(tl.int64),
            mask=mmask[:, None] & vmask[None, :], other=0.0,
        ).to(tl.float32)
        vals = pq * ps[:, None]
        amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
    finite_scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
    scale = tl.where(any_bad != 0, float("nan"), finite_scale)
    inv_scale = 1.0 / finite_scale
    tl.store(PT_S + voffs, scale, mask=vmask)
    for m0 in range(0, M, BLOCK_M):
        moffs = m0 + tl.arange(0, BLOCK_M)
        mmask = moffs < M
        ps = tl.load(PS + moffs, mask=mmask, other=0.0)
        pq = tl.load(
            PQ + moffs[:, None].to(tl.int64) * V_FULL + v_global[None, :].to(tl.int64),
            mask=mmask[:, None] & vmask[None, :], other=0.0,
        ).to(tl.float32)
        scaled = (pq * ps[:, None]) * inv_scale[None, :]
        if USE_SR:
            u = _hash_u01_64(moffs[:, None].to(tl.int64) * V_FULL + v_global[None, :].to(tl.int64), SR_SEED)
            q = _e4m3_sr_round(scaled, u)
        else:
            q = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(
            PT_Q + voffs[:, None].to(tl.int64) * M + moffs[None, :].to(tl.int64),
            tl.trans(q), mask=vmask[:, None] & mmask[None, :],
        )


@triton.jit
def _dequant_tile_rowfp8_to_bf16_kernel(
    PQ, PS, OUT,
    M, V_FULL, V_LO, V_TILE,
    BLOCK_V: tl.constexpr,
):
    """Dequantize L2-resident 1-byte FP8 slice PQ[row, V_LO:V_LO+V_TILE] * PS[row] -> BF16 [M, V_TILE]."""
    row = tl.program_id(0)
    vblk = tl.program_id(1)
    voffs = vblk * BLOCK_V + tl.arange(0, BLOCK_V)
    vmask = voffs < V_TILE
    ps = tl.load(PS + row)
    pq = tl.load(PQ + row.to(tl.int64) * V_FULL + (V_LO + voffs), mask=vmask, other=0.0).to(tl.float32)
    tl.store(OUT + row.to(tl.int64) * V_TILE + voffs, (pq * ps).to(tl.bfloat16), mask=vmask)


@triton.jit
def _sub_target_rows_dx(DX, W, TARGETS, SCALE, V, K: tl.constexpr, BLOCK_K: tl.constexpr):
    """dX[row, :] -= scale * W[targets[row], :] for valid targets (exact FP32 accumulation)."""
    row = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = k < K
    t = tl.load(TARGETS + row)
    valid = (t >= 0) & (t < V)
    if valid:
        sc = tl.load(SCALE).to(tl.float32)
        dx = tl.load(DX + row.to(tl.int64) * K + k, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(W + t.to(tl.int64) * K + k, mask=mask, other=0.0).to(tl.float32)
        tl.store(DX + row.to(tl.int64) * K + k, (dx - sc * wv).to(tl.bfloat16), mask=mask)


@triton.jit
def _sub_target_rows_dw(DW_FP32, X, TARGETS, SCALE, V, K: tl.constexpr, BLOCK_K: tl.constexpr):
    """pending_grad[targets[row], :] -= scale * X[row, :] (exact FP32 atomicAdd)."""
    row = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = k < K
    t = tl.load(TARGETS + row)
    valid = (t >= 0) & (t < V)
    if valid:
        sc = tl.load(SCALE).to(tl.float32)
        xv = tl.load(X + row.to(tl.int64) * K + k, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(DW_FP32 + t.to(tl.int64) * K + k, -sc * xv, mask=mask)


class _SplitOwnedCrossEntropySum(_CrossEntropySum):
    @staticmethod
    def forward(ctx, logits, targets):
        global _WARNED_UNATTACHED_CE
        box = getattr(logits, "_split_fp8_handoff_box", None)
        if box is not None:
            if box.get("bound", False):
                raise RuntimeError("SplitFP8TiledHead logits handoff box already bound to another CE call")
            box["bound"] = True
            ctx.handoff_box = box
            ctx.use_split = True
        else:
            ctx.handoff_box = None
            ctx.use_split = False
            if not _WARNED_UNATTACHED_CE:
                _WARNED_UNATTACHED_CE = True
                warnings.warn(
                    "head_cross_entropy_sum_split received logits without SplitFP8TiledHead handoff "
                    "(e.g. FP8-ineligible shape or standard head); executing exact CE backward.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return _CrossEntropySum.forward(ctx, logits, targets)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss):
        if not getattr(ctx, "use_split", False):
            return _CrossEntropySum.backward(ctx, grad_loss)
        if getattr(ctx, "owned_consumed", False):
            raise RuntimeError("owned head logits support one backward per forward")
        ctx.owned_consumed = True
        box = ctx.handoff_box
        if box is None or box.get("payload") is not None or box.get("consumed", False):
            raise RuntimeError("split FP8 CE handoff box is in an invalid state")
        logits, targets, stats = ctx.saved_tensors
        rows, vocab = logits.shape
        # Emit FP8 p_q [rows, vocab] (0.82 GB) + p_s [rows, 1] directly in 1 pass (0 BF16 write!)
        p_q = torch.empty((rows, vocab), device=logits.device, dtype=torch.float8_e4m3fn)
        p_s = torch.empty((rows, 1), device=logits.device, dtype=torch.float32)
        bad_row = torch.zeros((rows,), device=logits.device, dtype=torch.int32)
        use_sr = bool(box.get("sr_prob", True))
        sr_seed = current_sr_seed(layer=int(box.get("chunk_idx", 0)), op_tag=41) if use_sr else 0
        _backward_prob_only_fp8[(rows, triton.cdiv(vocab, 2048))](
            logits, targets, stats, grad_loss, p_q, p_s, bad_row, sr_seed,
            vocab, logits.stride(0), 2048, USE_SR=use_sr,
        )
        # Race-free NaN poisoning: any row flagged by any column block gets PS[row] = NaN.
        p_s = torch.where(bad_row[:, None] != 0, torch.full_like(p_s, float("nan")), p_s)
        box["payload"] = (p_q, p_s, targets, grad_loss)
        # Return a 2-byte broadcast NaN sentinel (never the logits themselves!) so any unexpected
        # consumer fails closed with NaN rather than silently consuming logits as a gradient.
        sentinel = torch.full((1,), float("nan"), device=logits.device, dtype=logits.dtype).expand_as(logits)
        return sentinel, None


def head_cross_entropy_sum_split(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Owned FP32 CE emitting 1-pass FP8 (p_q, p_s) analytically via max(prob)=exp(-ld)."""
    return _SplitOwnedCrossEntropySum.apply(logits, targets)


_INSTALLED_ORIGINS: dict[str, object] = {}


def uninstall_split_fp8_head() -> None:
    """Restore cached_head._HeadChunk and BoundedBF16Head lifecycle methods to their pre-install originals."""
    if not _INSTALLED_ORIGINS:
        return
    from . import cached_head
    from mesh.backends.spark_gb10.head import BoundedBF16Head

    cached_head._HeadChunk = _INSTALLED_ORIGINS.pop("head_chunk")
    BoundedBF16Head.begin_step = _INSTALLED_ORIGINS.pop("begin_step")
    BoundedBF16Head.end_step = _INSTALLED_ORIGINS.pop("end_step")
    BoundedBF16Head.invalidate = _INSTALLED_ORIGINS.pop("invalidate")


def install_split_fp8_head(tile: int = 8192, *, split_dw: bool = False, sr_prob: bool = True):
    """Install Algebraic-Split FP8 LM Head (1-pass FP8 CE + FP8 fwd + Split FP8 dX + L2-tiled dW)."""
    from . import cached_head
    from mesh.backends.spark_gb10.head import BoundedBF16Head

    if not _INSTALLED_ORIGINS:
        _INSTALLED_ORIGINS["head_chunk"] = cached_head._HeadChunk
        _INSTALLED_ORIGINS["begin_step"] = BoundedBF16Head.begin_step
        _INSTALLED_ORIGINS["end_step"] = BoundedBF16Head.end_step
        _INSTALLED_ORIGINS["invalidate"] = BoundedBF16Head.invalidate
    original = _INSTALLED_ORIGINS["head_chunk"]
    orig_begin = _INSTALLED_ORIGINS["begin_step"]
    orig_end = _INSTALLED_ORIGINS["end_step"]
    orig_inv = _INSTALLED_ORIGINS["invalidate"]

    def _ensure_fp8_cache(owner: BoundedBF16Head, wb: torch.Tensor):
        cache = getattr(owner, "_split_fp8_head_cache", None)
        if cache is not None and cache[0] == owner.epoch:
            return cache[1], cache[2], cache[3], cache[4]
        w_q, w_s = quantize_rowwise_fp8(wb)
        w_col = w_q.t()
        w_s_row = w_s.t().contiguous()
        wt_q, wt_s = quantize_colwise_fp8(wb)
        wt_col = wt_q.t()
        wt_s_row = wt_s.t().contiguous()
        owner._split_fp8_head_cache = (owner.epoch, w_col, w_s_row, wt_col, wt_s_row)
        return w_col, w_s_row, wt_col, wt_s_row

    def _begin_step(self):
        self._split_fp8_chunk_idx = 0
        return orig_begin(self)

    def _end_step(self):
        self._split_fp8_head_cache = None
        self._split_fp8_chunk_idx = 0
        return orig_end(self)

    def _invalidate(self):
        self._split_fp8_head_cache = None
        self._split_fp8_chunk_idx = 0
        return orig_inv(self)

    BoundedBF16Head.begin_step = _begin_step
    BoundedBF16Head.end_step = _end_step
    BoundedBF16Head.invalidate = _invalidate

    # Use L2-friendly tile=4096 (4096*4096*1B = 16 MB < 24 MB GB10 L2!) for split_dw
    dw_tile = 4096 if split_dw else min(tile, 8192)

    class SplitFP8TiledHead(original):
        _sr_kernel_installed = bool(sr_prob)

        @staticmethod
        def forward(ctx, x, weight, cached_weight, owner, epoch):
            xb = x.to(torch.bfloat16)
            M = xb.numel() // cached_weight.shape[1]
            K = cached_weight.shape[1]
            V = cached_weight.shape[0]
            fused_owner = isinstance(owner, BoundedBF16Head) and bool(owner._fused)
            use_fp8 = (
                fused_owner
                and M % 16 == 0 and K % 16 == 0 and V % 16 == 0 and M >= 256
            )
            ctx.owner = owner
            ctx.epoch = epoch
            ctx.consumed = False
            ctx.input_dtype = x.dtype
            ctx.use_fp8 = use_fp8
            ctx.handoff_box = None
            ctx.save_for_backward(xb, cached_weight)
            if not use_fp8:
                sig = (M, K, V, fused_owner)
                if sig not in _WARNED_FALLBACK_SHAPES:
                    _WARNED_FALLBACK_SHAPES.add(sig)
                    warnings.warn(
                        f"SplitFP8TiledHead falling back to exact BF16 head for shape "
                        f"M={M}, K={K}, V={V}, fused_owner={fused_owner}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                with torch.autocast(device_type=x.device.type, enabled=False):
                    return torch.nn.functional.linear(xb, cached_weight)
            with torch.autocast(device_type=x.device.type, enabled=False):
                w_col, w_s_row, wt_col, wt_s_row = _ensure_fp8_cache(owner, cached_weight)
                x2d = xb.reshape(-1, K)
                xq, xs = quantize_rowwise_fp8(x2d)
                out = torch._scaled_mm(
                    xq, w_col, scale_a=xs, scale_b=w_s_row,
                    out_dtype=torch.bfloat16, use_fast_accum=False,
                ).reshape(*xb.shape[:-1], V)
                chunk_idx = int(getattr(owner, "_split_fp8_chunk_idx", 0))
                owner._split_fp8_chunk_idx = chunk_idx + 1
                box = {
                    "bound": False,
                    "payload": None,
                    "consumed": False,
                    "sr_prob": bool(sr_prob),
                    "chunk_idx": chunk_idx,
                }
                out._split_fp8_handoff_box = box
                ctx.handoff_box = box
                ctx.wt_cached = (wt_col, wt_s_row)
                return out

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            if not getattr(ctx, "use_fp8", False):
                if _is_broadcast_sentinel(grad_output):
                    raise RuntimeError(
                        "SplitFP8TiledHead fallback received a broadcast sentinel grad_output; refusing to consume it"
                    )
                return original.backward(ctx, grad_output)
            xb, wb = ctx.saved_tensors
            wt_col, wt_s_row = ctx.wt_cached
            box = getattr(ctx, "handoff_box", None)
            handoff = None
            if box is not None and box.get("bound", False):
                if box.get("consumed", False):
                    raise RuntimeError("SplitFP8TiledHead handoff box already consumed")
                if not _is_broadcast_sentinel(grad_output):
                    raise RuntimeError(
                        "SplitFP8TiledHead logits had an unexpected second autograd consumer while split CE handoff "
                        "was bound (grad_output is not the 2-byte broadcast sentinel); refusing to drop its gradient."
                    )
                handoff = box.get("payload")
                if handoff is None:
                    raise RuntimeError(
                        "SplitFP8TiledHead handoff box was bound to split CE, but payload is missing on backward"
                    )
                box["payload"] = None
                box["consumed"] = True
            elif _is_broadcast_sentinel(grad_output):
                raise RuntimeError(
                    "SplitFP8TiledHead received a broadcast sentinel grad_output without a bound handoff payload"
                )
            V, K = wb.shape
            with torch.autocast(device_type=grad_output.device.type, enabled=False):
                x2d = xb.reshape(-1, K)
                M = x2d.shape[0]
                dx = None
                if ctx.needs_input_grad[0]:
                    if handoff is not None:
                        p_q, p_s, targets, grad_loss = handoff
                        dx2d = torch._scaled_mm(
                            p_q, wt_col, scale_a=p_s, scale_b=wt_s_row,
                            out_dtype=torch.bfloat16, use_fast_accum=False,
                        )
                        _sub_target_rows_dx[(M, triton.cdiv(K, 512))](
                            dx2d, wb, targets, grad_loss, V, K, 512, num_warps=4
                        )
                    else:
                        dy = grad_output.to(torch.bfloat16).reshape(-1, V)
                        dx2d = torch.mm(dy, wb)
                    dx = dx2d.reshape(xb.shape).to(ctx.input_dtype)

                if ctx.needs_input_grad[1]:
                    if ctx.consumed:
                        raise RuntimeError("Head accumulator supports one backward per forward graph")
                    ctx.consumed = True
                    owner = ctx.owner
                    owner._validate(ctx.epoch)
                    first = owner.pending_grad is None
                    if first:
                        owner.pending_grad = torch.empty_like(owner.weight)
                    workspace = getattr(owner, "_tiled_dw_workspace", None)
                    if workspace is None or workspace.shape[0] < dw_tile:
                        workspace = torch.empty((dw_tile, K), device=wb.device, dtype=torch.bfloat16)
                        owner._tiled_dw_workspace = workspace

                    if handoff is not None:
                        p_q, p_s, targets, grad_loss = handoff
                        if split_dw and M % 16 == 0:
                            xt_q, xt_s = quantize_colwise_fp8(x2d)
                            x_col = xt_q.t()
                            x_s_row = xt_s.t().contiguous()
                            pt_q_buf = torch.empty((dw_tile, M), device=wb.device, dtype=torch.float8_e4m3fn)
                            pt_s_buf = torch.empty((dw_tile, 1), device=wb.device, dtype=torch.float32)
                            use_sr_dw = bool(box.get("sr_prob", True))
                            sr_seed_dw = current_sr_seed(layer=int(box.get("chunk_idx", 0)), op_tag=42) if use_sr_dw else 0
                            for lo in range(0, V, dw_tile):
                                tv = min(dw_tile, V - lo)
                                pt_q = pt_q_buf[:tv]
                                pt_s = pt_s_buf[:tv]
                                _rescale_colwise_fp8_from_rowfp8_kernel[(triton.cdiv(tv, 64),)](
                                    p_q, p_s, pt_q, pt_s, M, V, lo, tv, sr_seed_dw,
                                    BLOCK_M=64, BLOCK_V=64, USE_SR=use_sr_dw, num_warps=4,
                                )
                                dw = torch._scaled_mm(
                                    pt_q, x_col, scale_a=pt_s, scale_b=x_s_row,
                                    out_dtype=torch.bfloat16, use_fast_accum=False,
                                )
                                dest = owner.pending_grad[lo:lo + tv]
                                _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                                    dw, dest, dw.numel(), first, 1024, enable_fp_fusion=False
                                )
                                del dw
                            del pt_q_buf, pt_s_buf
                        else:
                            p_bf16_buf = torch.empty((M, dw_tile), device=wb.device, dtype=torch.bfloat16)
                            for lo in range(0, V, dw_tile):
                                tv = min(dw_tile, V - lo)
                                p_tile = (
                                    p_bf16_buf[:, :tv]
                                    if tv == dw_tile
                                    else torch.empty((M, tv), device=wb.device, dtype=torch.bfloat16)
                                )
                                _dequant_tile_rowfp8_to_bf16_kernel[(M, triton.cdiv(tv, 1024))](
                                    p_q, p_s, p_tile, M, V, lo, tv, BLOCK_V=1024, num_warps=4,
                                )
                                dw = workspace[:tv]
                                torch.mm(p_tile.T, x2d, out=dw)
                                dest = owner.pending_grad[lo:lo + tv]
                                _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                                    dw, dest, dw.numel(), first, 1024, enable_fp_fusion=False
                                )
                                del dw
                            del p_bf16_buf
                        _sub_target_rows_dw[(M, triton.cdiv(K, 512))](
                            owner.pending_grad, x2d, targets, grad_loss, V, K, 512, num_warps=4
                        )
                        del p_q, p_s
                    else:
                        dy = grad_output.to(torch.bfloat16).reshape(-1, V)
                        for lo in range(0, V, dw_tile):
                            tv = min(dw_tile, V - lo)
                            dw = workspace[:tv]
                            torch.mm(dy[:, lo:lo + tv].T, x2d, out=dw)
                            dest = owner.pending_grad[lo:lo + tv]
                            _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                                dw, dest, dw.numel(), first, 1024, enable_fp_fusion=False
                            )
                            del dw
                    owner.chunks_accumulated += 1
            return dx, None, None, None, None

    cached_head._HeadChunk = SplitFP8TiledHead
    return SplitFP8TiledHead
