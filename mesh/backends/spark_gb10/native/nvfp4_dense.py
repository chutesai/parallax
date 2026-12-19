"""Quality-Preserving NVFP4 (e2m1 x e2m1, vec16 UE4M3, SR on dX, optional RHT-16 & 2D 16x16 Weight Scaling) for GB10.

Uses CUTLASS 4.3.6 SM120 OpClassBlockScaledTensorOp (~250-320 TF/s raw, ~200-250 TF/s e2e vs ~87 TF/s BF16).
Supports NVIDIA's quality-preserving NVFP4 pretraining recipe:
  - `block2d=True`: 2D 16x16 weight block scaling so W and W^T share identical quantized values & scales.
  - `rht=True`: Fused in-register 16x16 Randomized Hadamard Transform (Q = diag(s) H_16) along the
    contraction axis of BOTH operands with zero extra memory traffic -> eliminates channel outliers!
  - Stochastic rounding (SR) on backward dY -> unbiased dX gradients.
  - Direct FP32 `.grad` accumulation for BF16 dW (zero temp copy) + activation NVFP4 cache.
"""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import warnings
import torch
from torch import nn
from torch.utils.cpp_extension import load as _load_ext
import triton
import triton.language as tl

from mesh.backends.sr_seed import current_sr_seed, derive_sr_seed, get_sr_context

from .toolchain import require_cuda_home

_EXT = None
_WEIGHT_CACHE: dict[tuple[int, bool, bool], tuple[int, tuple, tuple, int, int]] = {}
_ACT_CACHE: list[tuple[int, int, tuple[int, int], bool, int, torch.Tensor, torch.Tensor, tuple] | None] = [None]
_NVFP4_DW = False
_WARNED_NVFP4_FALLBACK: set[tuple[int, int, int]] = set()


def set_nvfp4_dw(enabled: bool):
    global _NVFP4_DW
    _NVFP4_DW = bool(enabled)


def clear_weight_cache():
    _WEIGHT_CACHE.clear()
    _ACT_CACHE[0] = None


@triton.jit
def _accum_bf16_to_fp32_nvfp4(SRC, DST, N, FIRST: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    v = tl.load(SRC + i, mask=m, other=0.0).to(tl.float32)
    if not FIRST:
        v = v + tl.load(DST + i, mask=m, other=0.0)
    tl.store(DST + i, v, mask=m)


def load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    require_cuda_home()
    cutlass_dir = Path(os.environ["MESH_CUTLASS_DIR"])
    src = Path(__file__).parent / "csrc" / "nvfp4_dense.cu"
    digest = sha256(src.read_bytes()).hexdigest()[:10]
    _EXT = _load_ext(
        name=f"sparknet_nvfp4_dense_{digest}",
        sources=[str(src)],
        extra_include_paths=[
            str(cutlass_dir / "include"),
            str(cutlass_dir / "tools" / "util" / "include"),
        ],
        extra_cuda_cflags=[
            "-O3", "-DNDEBUG", "-std=c++17", "--expt-relaxed-constexpr",
            "-DCUTLASS_VERSIONS_GENERATED", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
            "-gencode=arch=compute_121a,code=sm_121a",
        ],
        extra_ldflags=["-lcuda"],
        verbose=False,
    )
    return _EXT


def _get_cached_weight_nvfp4(w: torch.Tensor, *, rht: bool = False, block2d: bool = False, ordinal: int = 0):
    key = (id(w), bool(rht), bool(block2d))
    ver = getattr(w, "_version", -1)
    hit = _WEIGHT_CACHE.get(key)
    if hit is not None and hit[0] == ver:
        return hit[1], hit[2], hit[3], hit[4]
    ext = load_extension()
    w_bf = w.detach().to(torch.bfloat16).contiguous()
    # Deterministic restart-reproducible RHT seeds (fail closed if sr_seed_context is unset)
    run_seed, upd, _ = get_sr_context()
    rht_seed_fwd = derive_sr_seed(run_seed, upd, 0, -1, 0x101) & 0x7FFFFFFF
    rht_seed_bwd = derive_sr_seed(run_seed, upd, 0, ordinal, 0x102) & 0x7FFFFFFF
    if block2d and not rht:
        res = ext.quantize_nvfp4_2d_weight(w_bf)
        fwd_pack = (res[0], res[1], res[2])
        bwd_pack = (res[3], res[4], res[5])
    else:
        fwd_pack = tuple(ext.quantize_nvfp4(w_bf, True, False, 0, bool(rht), rht_seed_fwd))
        wt_bf = w_bf.t().contiguous()
        bwd_pack = tuple(ext.quantize_nvfp4(wt_bf, True, False, 0, bool(rht), rht_seed_bwd))
    _WEIGHT_CACHE[key] = (ver, fwd_pack, bwd_pack, rht_seed_fwd, rht_seed_bwd)
    return fwd_pack, bwd_pack, rht_seed_fwd, rht_seed_bwd


def _quantize_act_nvfp4_cached(x2d: torch.Tensor, rht: bool, rht_seed: int):
    ptr = x2d.data_ptr()
    ver = x2d._version
    sh = (int(x2d.shape[0]), int(x2d.shape[1]))
    hit = _ACT_CACHE[0]
    if hit is not None and hit[0] == ptr and hit[1] == ver and hit[2] == sh and hit[3] == rht and hit[4] == rht_seed:
        return hit[6], hit[7]
    ext = load_extension()
    x_bf = x2d.to(torch.bfloat16).contiguous()
    pack = tuple(ext.quantize_nvfp4(x_bf, False, False, 0, bool(rht), int(rht_seed)))
    _ACT_CACHE[0] = (ptr, ver, sh, rht, rht_seed, x2d, x_bf, pack)
    return x_bf, pack


class _NVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                rht: bool, block2d: bool, ordinal: int):
        orig_shape = x.shape
        N, K = weight.shape
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        if K % 64 != 0 or N % 64 != 0 or M < 512:
            sig = (M, N, K)
            if sig not in _WARNED_NVFP4_FALLBACK:
                _WARNED_NVFP4_FALLBACK.add(sig)
                warnings.warn(
                    f"NVFP4Linear falling back to exact BF16 for shape M={M}, N={N}, K={K}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            ctx.nvfp4 = False
            ctx.save_for_backward(x, weight, bias)
            out_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
            return torch.nn.functional.linear(
                x.to(torch.bfloat16), weight.to(torch.bfloat16),
                None if bias is None else bias.to(torch.bfloat16),
            ).to(out_dtype)
        ext = load_extension()
        ctx.nvfp4 = True
        ctx.rht = bool(rht)
        ctx.ordinal = int(ordinal)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.has_bias = bias is not None
        fwd_w, bwd_w, rht_seed_fwd, rht_seed_bwd = _get_cached_weight_nvfp4(
            weight, rht=rht, block2d=block2d, ordinal=int(ordinal)
        )
        x_bf, (xq, xsf, xsc) = _quantize_act_nvfp4_cached(x2d, rht, rht_seed_fwd)
        out = ext.nvfp4_gemm(fwd_w[0], fwd_w[1], fwd_w[2], xq, xsf, xsc, N, M, K)
        if bias is not None:
            out = out + bias.to(torch.bfloat16)
        ctx.save_for_backward(x_bf, weight)
        ctx.bwd_w = bwd_w
        ctx.rht_seed_bwd = rht_seed_bwd
        out_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
        return out.reshape(*orig_shape[:-1], N).to(out_dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.nvfp4:
            x, weight, bias = ctx.saved_tensors
            go = grad_out.to(torch.bfloat16)
            dx = (go @ weight.to(torch.bfloat16)).to(x.dtype) if ctx.needs_input_grad[0] else None
            dw = (go.reshape(-1, weight.shape[0]).t() @ x.reshape(-1, weight.shape[1]).to(torch.bfloat16)).to(weight.dtype) if ctx.needs_input_grad[1] else None
            db = go.reshape(-1, weight.shape[0]).sum(0).to(bias.dtype) if (bias is not None and ctx.needs_input_grad[2]) else None
            return dx, dw, db, None, None, None
        x_bf, weight = ctx.saved_tensors
        bwd_w = ctx.bwd_w
        N, K = weight.shape
        go_bf = grad_out.reshape(-1, N).to(torch.bfloat16).contiguous()
        M = go_bf.shape[0]

        dx = None
        if ctx.needs_input_grad[0]:
            ext = load_extension()
            seed = current_sr_seed(ctx.ordinal, op_tag=0x103)
            goq, gosf, gosc = ext.quantize_nvfp4(go_bf, False, True, seed, ctx.rht, ctx.rht_seed_bwd)
            dx2d = ext.nvfp4_gemm(bwd_w[0], bwd_w[1], bwd_w[2], goq, gosf, gosc, K, M, N)
            dx = dx2d.reshape(ctx.orig_shape).to(ctx.x_dtype)

        dw_ret = None
        if ctx.needs_input_grad[1]:
            if _NVFP4_DW and (M % 64 == 0) and (K % 16 == 0) and (N % 16 == 0):
                ext = load_extension()
                seed_dw = current_sr_seed(ctx.ordinal, op_tag=0x104)
                xt_q, xt_sf, xt_sc = ext.quantize_nvfp4_t(x_bf, True, False, 0)
                got_q, got_sf, got_sc = ext.quantize_nvfp4_t(go_bf, False, True, seed_dw)
                dw_bf16 = ext.nvfp4_gemm(xt_q, xt_sf, xt_sc, got_q, got_sf, got_sc, K, N, M)
            else:
                dw_bf16 = torch.mm(go_bf.t(), x_bf)
            if (isinstance(weight, nn.Parameter) and weight.is_leaf
                    and weight.dtype == torch.float32 and weight.is_contiguous()):
                first = weight.grad is None
                if first:
                    weight.grad = torch.zeros_like(weight)
                _accum_bf16_to_fp32_nvfp4[(triton.cdiv(dw_bf16.numel(), 1024),)](
                    dw_bf16, weight.grad, dw_bf16.numel(), first, 1024, num_warps=4
                )
            else:
                dw_ret = dw_bf16.to(weight.dtype)

        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = go_bf.float().sum(0)
        return dx, dw_ret, db, None, None, None


class NVFP4Linear(nn.Module):
    _sr_kernel_installed = True

    def __init__(self, linear: nn.Linear, *, rht: bool = False, block2d: bool = False, ordinal: int = 0):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.rht = bool(rht)
        self.block2d = bool(block2d)
        self.ordinal = int(ordinal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _NVFP4LinearFn.apply(x, self.weight, self.bias, self.rht, self.block2d, self.ordinal)


def install_nvfp4_dense(model: nn.Module, *, groups: str = "mlp",
                        rht: bool = False, block2d: bool = False) -> int:
    """Wrap qualifying dense nn.Linear modules with NVFP4Linear (supports RHT-16 and 2D 16x16 weight scaling)."""
    want = set(g.strip() for g in groups.replace(",", "+").split("+") if g.strip())
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            if child.in_features % 64 != 0 or child.out_features % 64 != 0:
                continue
            if child.in_features < 512 or child.out_features < 512:
                continue
            full = f"{name}.{child_name}" if name else child_name
            if any(ex in full for ex in ("router", "lm_head", "embed", "index_", "block_attn_res")):
                continue
            is_mlp = any(k in full for k in ("shared_experts", "latent_down", "latent_up"))
            is_eda = "_fast_impl" in full
            is_attn = (not is_mlp) and (not is_eda) and any(
                k in full for k in ("q_proj", "k_proj", "v_proj", "o_proj", "kv_down", "k_up", "v_up")
            )
            ok = ("all" in want) or ("mlp" in want and is_mlp) or ("attn" in want and is_attn) or ("eda" in want and is_eda)
            if ok:
                setattr(module, child_name, NVFP4Linear(child, rht=rht, block2d=block2d, ordinal=replaced))
                replaced += 1
    return replaced


def install_head(tile: int = 32768, *, rht: bool = False, block2d: bool = False):
    """Install NVFP4 fwd+dX (SR, optional RHT/2D) / tiled BF16 dW on BoundedBF16Head."""
    from . import cached_head
    from .cached_head import _cast_accumulate
    from mesh.backends.spark_gb10.head import BoundedBF16Head

    original = cached_head._HeadChunk

    def _ensure_nvfp4_cache(owner: BoundedBF16Head, wb: torch.Tensor):
        cache = getattr(owner, "_nvfp4_head_cache", None)
        if cache is not None and cache[0] == owner.epoch:
            return cache[1], cache[2], cache[3], cache[4]
        ext = load_extension()
        w_bf = wb.contiguous()
        run_seed, upd, _ = get_sr_context()
        rht_sf = derive_sr_seed(run_seed, upd, 0, -2, 0x105) & 0x7FFFFFFF
        rht_sb = derive_sr_seed(run_seed, upd, 0, -2, 0x106) & 0x7FFFFFFF
        if block2d and not rht:
            res = ext.quantize_nvfp4_2d_weight(w_bf)
            fwd_w = (res[0], res[1], res[2])
            bwd_w = (res[3], res[4], res[5])
        else:
            fwd_w = tuple(ext.quantize_nvfp4(w_bf, True, False, 0, bool(rht), rht_sf))
            wt_bf = w_bf.t().contiguous()
            bwd_w = tuple(ext.quantize_nvfp4(wt_bf, True, False, 0, bool(rht), rht_sb))
        owner._nvfp4_head_cache = (owner.epoch, fwd_w, bwd_w, rht_sf, rht_sb)
        return fwd_w, bwd_w, rht_sf, rht_sb

    orig_end = BoundedBF16Head.end_step
    orig_inv = BoundedBF16Head.invalidate

    def _end_step(self):
        self._nvfp4_head_cache = None
        return orig_end(self)

    def _invalidate(self):
        self._nvfp4_head_cache = None
        return orig_inv(self)

    BoundedBF16Head.end_step = _end_step
    BoundedBF16Head.invalidate = _invalidate

    class NVFP4TiledHead(original):
        _sr_kernel_installed = True

        @staticmethod
        def forward(ctx, x, weight, cached_weight, owner, epoch):
            xb = x.to(torch.bfloat16)
            K = cached_weight.shape[1]
            V = cached_weight.shape[0]
            M = xb.numel() // K
            use_nvfp4 = (
                isinstance(owner, BoundedBF16Head)
                and owner._fused
                and K % 64 == 0 and V % 64 == 0 and M >= 256
            )
            ctx.owner = owner
            ctx.epoch = epoch
            ctx.consumed = False
            ctx.input_dtype = x.dtype
            ctx.use_nvfp4 = use_nvfp4
            ctx.save_for_backward(xb, cached_weight)
            if not use_nvfp4:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    return torch.nn.functional.linear(xb, cached_weight)
            with torch.autocast(device_type=x.device.type, enabled=False):
                ext = load_extension()
                fwd_w, bwd_w, rht_sf, rht_sb = _ensure_nvfp4_cache(owner, cached_weight)
                x2d = xb.reshape(-1, K).contiguous()
                xq, xsf, xsc = ext.quantize_nvfp4(x2d, False, False, 0, bool(rht), rht_sf)
                out = ext.nvfp4_gemm(fwd_w[0], fwd_w[1], fwd_w[2], xq, xsf, xsc, V, M, K)
                ctx.bwd_w = bwd_w
                ctx.rht_sb = rht_sb
                return out.reshape(*xb.shape[:-1], V)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            if not getattr(ctx, "use_nvfp4", False):
                return original.backward(ctx, grad_output)
            xb, wb = ctx.saved_tensors
            bwd_w = ctx.bwd_w
            V, K = wb.shape
            with torch.autocast(device_type=grad_output.device.type, enabled=False):
                dy = grad_output.to(torch.bfloat16).reshape(-1, V).contiguous()
                M = dy.shape[0]
                dx = None
                if ctx.needs_input_grad[0]:
                    ext = load_extension()
                    seed = current_sr_seed(-2, op_tag=0x107)
                    dyq, dysf, dysc = ext.quantize_nvfp4(dy, False, True, seed, bool(rht), ctx.rht_sb)
                    dx2d = ext.nvfp4_gemm(bwd_w[0], bwd_w[1], bwd_w[2], dyq, dysf, dysc, K, M, V)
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
                    if workspace is None:
                        workspace = torch.empty((tile, K), device=wb.device, dtype=torch.bfloat16)
                        owner._tiled_dw_workspace = workspace
                    x2d = xb.reshape(-1, K)
                    for lo in range(0, V, tile):
                        dw = workspace[:min(tile, V - lo)]
                        torch.mm(dy[:, lo:lo + tile].T, x2d, out=dw)
                        dest = owner.pending_grad[lo:lo + dw.shape[0]]
                        _cast_accumulate[(triton.cdiv(dw.numel(), 1024),)](
                            dw, dest, dw.numel(), first, 1024, enable_fp_fusion=False
                        )
                        del dw
                    owner.chunks_accumulated += 1
            return dx, None, None, None, None

    cached_head._HeadChunk = NVFP4TiledHead
    return NVFP4TiledHead
