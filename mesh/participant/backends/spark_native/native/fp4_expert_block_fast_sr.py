"""SPARKNET sparse-NVFP4 expert block as a torch op (GB10 / sm_121a).

Wraps the CUTLASS chain verified in the kernel campaign (SPARKNET_PROGRESS.md,
rung 1 / session 2 U-arm: sparse-fp4 up-proj with relu^2 fused in the epilogue
-> vec32 K-major NVFP4 quantize -> sparse-fp4 down-proj -> bf16) so a trainer
arm can call it on real tensors:

    y = SparseFp4ExpertBlock.apply(x, expert)        # x: [T, Din] bf16 -> y: [T, Dout] bf16

Forward numerics are exactly the verified bench chain (unit weight scales, the
per-expert ternary alpha on the fp32 GEMM alpha, decode = code * SF).  Backward
is the honest "fat path" SPARKNET.md s10 allows for the 80B first bring-up:
straight-through the intermediate quantizer, dense bf16 matmuls against the
decompressed (alpha * ternary) weights, relu2'(pre) = 2*relu(pre) = 2*sqrt(h).
The fused recompute/activation-backward epilogue (rung 2) remains unbuilt; the
dense-consumable W^T form for 80B residency is the s1 F11 optimization.

Build law (ledger): CUDA_HOME must be cuda-13.0 on GB10 (13.3-built sparse
kernels fail module lazy-load on driver 610.43); sm_121a; CUTLASS 4.3.6.
"""
from __future__ import annotations

import functools
import os
import pathlib

import torch

_EXT = None


def _cutlass_dir() -> str:
    d = os.environ["MESH_CUTLASS_DIR"]
    if not os.path.isdir(os.path.join(d, "include", "cutlass")):
        raise RuntimeError(f"CUTLASS tree not found at {d} (set MESH_CUTLASS_DIR)")
    return d


def _pin_cuda_home() -> None:
    """GB10 build law: sparse kernels built by CUDA 13.3 fail module load on driver 610.43.
    torch.utils.cpp_extension resolves CUDA_HOME at IMPORT time, so this must run first."""
    from .toolchain import require_cuda_home
    require_cuda_home()


def load_extension(verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT
    _pin_cuda_home()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1a")
    from torch.utils import cpp_extension  # after CUDA_HOME is pinned (import-time discovery)

    root = _cutlass_dir()
    src = pathlib.Path(__file__).parent / "csrc" / "sparse_fp4_expert_block_fast_sr.cu"
    _EXT = cpp_extension.load(
        name="sparknet_fp4_expert_block_s8_fast_sr",
        sources=[str(src)],
        extra_include_paths=[f"{root}/include", f"{root}/tools/util/include"],
        extra_cflags=["-O3", "-std=c++17"],
        extra_ldflags=["-lcuda"],  # CUTLASS TMA descriptor path calls the driver API
        extra_cuda_cflags=[
            "-O3", "-DNDEBUG", "-std=c++17", "--expt-relaxed-constexpr",
            "-DCUTLASS_VERSIONS_GENERATED", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1", "-ftemplate-backtrace-limit=0",
            "-Xcompiler=-fno-strict-aliasing",
        ],
        verbose=verbose,
    )
    return _EXT


# ----------------------------------------------------------------- packing helpers
_E2M1_NIB = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def pack_e2m1(values: torch.Tensor) -> torch.Tensor:
    """[M, K] tensor of e2m1-representable values -> uint8 [M, K/2]; low nibble = lower k.
    Rejects non-representable values (NaN/inf/other magnitudes) instead of silently zeroing them."""
    assert values.dim() == 2 and values.shape[1] % 2 == 0
    v = values.float()
    mag = v.abs()
    ok = torch.zeros_like(v, dtype=torch.bool)
    for m in _E2M1_NIB:
        ok |= mag == m
    if not bool(ok.all()):
        raise ValueError("pack_e2m1: values must be e2m1-representable (0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6)")
    nib = torch.zeros_like(v, dtype=torch.uint8)
    for m, code in _E2M1_NIB.items():
        nib[mag == m] = code
    nib = nib | ((v < 0).to(torch.uint8) << 3)
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()


def unpack_e2m1(packed: torch.Tensor, K: int) -> torch.Tensor:
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                       dtype=torch.float32, device=packed.device)
    lo = (packed & 0xF).long()
    hi = (packed >> 4).long()
    out = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(packed.shape[0], K)
    return out


def random_sparse_ternary(M: int, K: int, *, pattern: str = "pair24", generator=None, device="cpu") -> torch.Tensor:
    """Random ternary {-1,0,+1} [M, K] with a structured-sparse pattern along K.

    pattern="pair24": per group of 4, exactly ONE nonzero pair ({0,1} or {2,3}) — the
    strictest reading of the sm120 e2m1 pairwise contract (2:4 in pairs).
    pattern="pair48": per group of 8, exactly TWO nonzero pairs of the four.
    """
    g = generator
    signs = torch.randint(0, 2, (M, K), generator=g, device=device).float() * 2 - 1
    if pattern == "pair24":
        which = torch.randint(0, 2, (M, K // 4), generator=g, device=device)  # 0 -> pair {0,1}, 1 -> pair {2,3}
        mask = torch.zeros(M, K // 4, 4, device=device)
        mask[..., 0] = (which == 0).float(); mask[..., 1] = (which == 0).float()
        mask[..., 2] = (which == 1).float(); mask[..., 3] = (which == 1).float()
        mask = mask.reshape(M, K)
    elif pattern == "pair48":
        # choose 2 of 4 pairs per group of 8
        r = torch.rand(M, K // 8, 4, generator=g, device=device)
        top = r.topk(2, dim=-1).indices
        pm = torch.zeros(M, K // 8, 4, device=device)
        pm.scatter_(-1, top, 1.0)
        mask = pm.repeat_interleave(2, dim=-1).reshape(M, K)
    else:
        raise ValueError(pattern)
    return signs * mask


_SR_SEED = [0]


def _next_sr_seed() -> int:
    _SR_SEED[0] = (_SR_SEED[0] + 2) & 0xFFFFFFFF
    return _SR_SEED[0]


def tensor_scale_pow2(amax: float, target: float = 6.0 * 224.0) -> float:
    """The recipe's FP32 tensor scale: a power of two s with amax*s <= 6*224, so the largest
    vec16 block scale (amax_block/6) lands in (112, 224] (ue4m3 max 448) and blocks keep
    NORMAL ue4m3 scales down to ~amax/7168 (subnormal grid below that).  amax == 0 -> 1.0;
    non-finite amax is an error (a NaN/Inf gradient must not be silently rescaled); the
    exponent is clamped so the scale and its reciprocal stay finite fp32."""
    import math
    if not math.isfinite(amax):
        raise ValueError(f"tensor_scale_pow2: non-finite amax {amax}")
    if not (math.isfinite(target) and target > 0.0):
        raise ValueError(f"tensor_scale_pow2: bad target {target}")
    if not (amax > 0.0):
        return 1.0
    e = math.floor(math.log2(target) - math.log2(amax))   # no target/amax overflow for tiny amax
    return 2.0 ** max(-126, min(126, e))                  # scale and 1/scale finite normal fp32


# ----------------------------------------------------------------- expert weights
class SparseFp4Expert:
    """One routed expert's frozen ternary bases in the compressed sparse-e2m1 form.

    up_codes [W, Din], dn_codes [Dout, W]: ternary {-1,0,+1} with a legal pairwise
    sparse pattern along K (the runtime's MESH_TERNARY_24 group-aware ternarizer);
    alpha_up / alpha_dn: the per-matrix fp32 scalars (exact in E2M1 as unit SF x alpha).
    Compression runs once per fold; the compressed blobs serve any token count T
    (verified at load: sparse_layout_depends_on_n() must be False).
    """

    def __init__(self, up_codes: torch.Tensor, alpha_up: float, dn_codes: torch.Tensor, alpha_dn: float,
                 dgrad: str = "f11", dgrad_sr: bool = True):
        ext = load_extension()
        if dgrad not in ("f11", "fat"):
            raise ValueError("dgrad must be 'f11' (dense-NVFP4 W^T) or 'fat' (dense bf16 bring-up path)")
        self.dgrad = dgrad
        self.dgrad_sr = bool(dgrad_sr)   # s1 recipe: stochastic rounding on gradient quantization
        self.W, self.Din = map(int, up_codes.shape)
        self.Dout, W2 = map(int, dn_codes.shape)
        assert W2 == self.W
        self.alpha_up, self.alpha_dn = float(alpha_up), float(alpha_dn)
        dev = up_codes.device
        assert not ext.sparse_layout_depends_on_n(self.W, self.Din), "A/E layout depends on N — blob reuse across T unsafe"
        for name, c in (("up_codes", up_codes), ("dn_codes", dn_codes)):
            if not bool(((c == 0) | (c.abs() == 1)).all()):
                raise ValueError(f"{name} must be ternary {{-1,0,+1}}")
        self.up_packed = pack_e2m1(up_codes.to(dev)).to(dev)
        self.dn_packed = pack_e2m1(dn_codes.to(dev)).to(dev)
        self.up_A, self.up_E, self.up_meta = ext.compress_sparse_weight(self.up_packed, self.W, self.Din, 1024)
        self.dn_A, self.dn_E, self.dn_meta = ext.compress_sparse_weight(self.dn_packed, self.Dout, self.W, 1024)
        # Backward operands are materialized LAZILY per mode (Review s7 review: the first cut kept
        # the fat-path bf16 copies resident in f11 mode — 2 B/weight, i.e. 4x the sparse blob).
        self._up_dense_bf16 = None
        self._dn_dense_bf16 = None
        self._upT_packed = None
        self._dnT_packed = None
        if dgrad == "f11":
            _ = self.upT_packed, self.dnT_packed   # build + verify now (fold time), not in backward

    # fat-path dgrad operands: EXACT ternary bf16 derived from the packed codes the forward
    # consumes (never from the caller's tensor), alpha applied as an fp32 scalar in backward
    # (a bf16 alpha*ternary copy would round non-power-of-two alphas).
    @property
    def up_dense_bf16(self):
        if self._up_dense_bf16 is None:
            self._up_dense_bf16 = unpack_e2m1(self.up_packed, self.Din).to(torch.bfloat16)
        return self._up_dense_bf16

    @property
    def dn_dense_bf16(self):
        if self._dn_dense_bf16 is None:
            self._dn_dense_bf16 = unpack_e2m1(self.dn_packed, self.W).to(torch.bfloat16)
        return self._dn_dense_bf16

    # F11 (session 7): dense-consumable W^T for the dgrad GEMMs.  Nibble-exact transposes of
    # the SAME packed codes the forward consumes (checked at construction), fed to the DENSE
    # NVFP4 mainloop as the A operand with unit SF and the fp32 alpha — the forward's convention.
    # Residency in f11 mode: sparse A/E + packed dense codes + packed dense W^T (0.5 B/weight
    # each for the two packed copies); the on-the-fly decompress-transpose from the compressed
    # A/E blob (the residency-optimal form) is not built.
    @property
    def dnT_packed(self):
        if self._dnT_packed is None:
            ext = load_extension()
            t = ext.transpose_packed_e2m1(self.dn_packed, self.Dout, self.W).view(self.W, self.Dout // 2)
            if not torch.equal(unpack_e2m1(t, self.Dout), unpack_e2m1(self.dn_packed, self.W).t()):
                raise RuntimeError("transpose_packed_e2m1(dn) is not the exact transpose of the forward codes")
            self._dnT_packed = t
        return self._dnT_packed

    @property
    def upT_packed(self):
        if self._upT_packed is None:
            ext = load_extension()
            t = ext.transpose_packed_e2m1(self.up_packed, self.W, self.Din).view(self.Din, self.W // 2)
            if not torch.equal(unpack_e2m1(t, self.W), unpack_e2m1(self.up_packed, self.Din).t()):
                raise RuntimeError("transpose_packed_e2m1(up) is not the exact transpose of the forward codes")
            self._upT_packed = t
        return self._upT_packed

    def dgrad_f11(self, dy: torch.Tensor, h: torch.Tensor, *, raster: int = 1, swizzle: int = 8,
                  sr: bool | None = None, sr_seed: int | None = None):
        """F11 dgrad through the dense NVFP4 mainloop (dY and dpre quantized vec16 K-major along
        their contraction dims — the dense nv_float4_t mainloop's SFVectorSize is 16, not the
        sparse chain's 32-in-original-K; W^T dense-consumable):
            dh   [T, W]   = alpha_dn/ts1 * (ts1*dY)_q[T, Dout] x (Wdn^T)[W, Dout]^T   (dense GEMM, K = Dout)
            dpre_q        = quant( (ts2*dh) * 2*sqrt(h) )                              (fused relu2' + quantize)
            dx   [T, Din] = alpha_up/ts2 * dpre_q[T, W] x (Wup^T)[Din, W]^T             (dense GEMM, K = W)
        ts1/ts2 are the recipe's FP32 tensor scales (powers of two placing the ue4m3 block
        scales in range: max block scale in (112, 224]); sr = stochastic rounding on both
        gradient quantizations (the s1 recipe's rule; default = self.dgrad_sr); sr_seed = the
        caller's stateless seed (step/layer/expert/rank-derived in a trainer) — the process
        counter fallback is bench-only (not checkpointed, rank-identical).
        Host syncs: two amax reductions (dY; the exact pointwise dpre = dh*2*sqrt(h) amax).
        Returns (dx bf16, parts) with parts = (dyq, dysf, dh, dpq, dpsf, ts1, ts2) for verification."""
        ext = load_extension()
        if sr is None:
            sr = self.dgrad_sr
        T = int(dy.shape[0])
        dyb = dy if (dy.dtype == torch.bfloat16 and dy.is_contiguous()) else dy.to(torch.bfloat16).contiguous()
        if dyb.data_ptr() % 16:   # contiguous view with a misaligned storage offset (TMA/float4 need 16 B)
            dyb = dyb.clone()
        # tensor amax via one-pass bf16 kernels (PART 6b: the torch expressions materialised
        # fp32 temporaries and cost more than the GEMMs); one host sync each
        ts1 = tensor_scale_pow2(float(ext.bf16_absmax(dyb)))
        seed = int(sr_seed) if sr_seed is not None else _next_sr_seed()
        seed &= 0xFFFFFFFF
        a1 = self.alpha_dn / ts1
        dyq, dysf = ext.quantize_b_dense(dyb, self.W, ts1, sr, seed)
        dh = ext.dense_gemm(self.dnT_packed, self.W, self.Dout, dyq, dysf, T, a1, raster, swizzle)
        # exact amax of dpre = dh * 2*sqrt(h) (fused, one pass; the analytic bound
        # amax(dh)*2*sqrt(amax(h)) can be arbitrarily loose and push blocks subnormal)
        ts2 = tensor_scale_pow2(float(ext.relu2bwd_absmax(dh, h)))
        a2 = self.alpha_up / ts2
        dpq, dpsf = ext.quantize_relu2bwd_dense(dh, h, self.Din, ts2, sr, (seed + 1) & 0xFFFFFFFF)
        dx = ext.dense_gemm(self.upT_packed, self.Din, self.W, dpq, dpsf, T, a2, raster, swizzle)
        return dx, (dyq, dysf, dh, dpq, dpsf, ts1, ts2)

    def dequant_dense(self, q, sf, T, K, M_out):
        return load_extension().dequantize_b_dense(q, sf, T, K, M_out)

    def forward_parts(self, x: torch.Tensor):
        """x [T, Din] bf16 -> (y [T, Dout] bf16, h [T, W] bf16, hq, hsf, xq, xsf)."""
        ext = load_extension()
        if x.dim() != 2 or int(x.shape[1]) != self.Din:
            raise ValueError(f"x must be [T, {self.Din}], got {tuple(x.shape)}")
        if x.device != self.up_A.device or x.dtype != torch.bfloat16:
            raise ValueError("x must be bf16 on the expert's device")
        T = int(x.shape[0])
        if T <= 0:
            raise ValueError("T must be positive")
        xq, xsf = ext.quantize_b(x.contiguous(), self.W)
        h = ext.sparse_up_relu2(self.up_A, self.up_E, self.W, self.Din, xq, xsf, T, self.alpha_up)
        hq, hsf = ext.quantize_b(h, self.Dout)
        y = ext.sparse_down(self.dn_A, self.dn_E, self.Dout, self.W, hq, hsf, T, self.alpha_dn)
        return y, h, hq, hsf, xq, xsf

    def dequant_x(self, xq, xsf, T):
        return load_extension().dequantize_b(xq, xsf, T, self.Din, self.W)

    def dequant_h(self, hq, hsf, T):
        return load_extension().dequantize_b(hq, hsf, T, self.W, self.Dout)


class SparseFp4ExpertBlock(torch.autograd.Function):
    """y = down(quant(relu2(up(quant(x))))) with the verified sparse-fp4 kernels; STE fat-path backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, expert: SparseFp4Expert):
        y, h, _, _, _, _ = expert.forward_parts(x)
        ctx.save_for_backward(h)
        ctx.expert = expert
        ctx.dgrad = expert.dgrad          # captured at forward time: a shared expert mutated
        ctx.dgrad_sr = expert.dgrad_sr    # between forward and backward must not switch paths
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (h,) = ctx.saved_tensors
        e = ctx.expert
        if ctx.dgrad == "f11":
            dx, _ = e.dgrad_f11(dy, h, sr=ctx.dgrad_sr)
            return dx, None
        # fat path (bring-up): dh = alpha_dn * dy @ Wdn_ternary; relu2'(pre) = 2*relu(pre) = 2*sqrt(h)
        dh = (dy.to(torch.bfloat16) @ e.dn_dense_bf16) * e.alpha_dn          # [T, W]
        dpre = dh * (2.0 * h.float().clamp_min(0).sqrt()).to(torch.bfloat16)
        dx = (dpre @ e.up_dense_bf16) * e.alpha_up                          # [T, Din]
        return dx, None


def expert_block(x: torch.Tensor, expert: SparseFp4Expert) -> torch.Tensor:
    return SparseFp4ExpertBlock.apply(x, expert)


# ----------------------------------------------------------------- fp64 references
@torch.no_grad()
def reference_chain_fp64(expert: SparseFp4Expert, x_deq: torch.Tensor, h_deq: torch.Tensor | None):
    """fp64 truth from the SAME quantized operands the kernels consumed.
    Returns (h_ref [T,W], y_ref_from_quantized_h [T,Dout] or None)."""
    wup = unpack_e2m1(expert.up_packed, expert.Din).double() * expert.alpha_up
    wdn = unpack_e2m1(expert.dn_packed, expert.W).double() * expert.alpha_dn
    pre = x_deq.double() @ wup.t()
    h_ref = pre.clamp_min(0).square()
    y_ref = (h_deq.double() @ wdn.t()) if h_deq is not None else None
    return h_ref, y_ref


def rel_stats(dev: torch.Tensor, ref: torch.Tensor, floor: float, bad_tol: float):
    d = dev.double(); r = ref.double()
    rel = (d - r).abs() / r.abs().clamp_min(floor)
    return float(rel.max()), int((rel > bad_tol).sum()), int(rel.numel())


def bf16_ulp_stats(dev: torch.Tensor, ref64: torch.Tensor):
    """How far a bf16 output is from the bf16 ROUNDING of the fp64 truth, in bf16 ulps:
    (fraction bit-identical, max ulp distance, fraction within 1 ulp).  A kernel that
    accumulates in fp32 and rounds once lands at 0 or 1 ulp everywhere."""
    assert dev.dtype == torch.bfloat16
    r16 = ref64.to(torch.bfloat16)
    if bool(dev.isnan().any()) or bool(r16.isnan().any()):
        raise ValueError("bf16_ulp_stats: NaN present (no ulp ordering); reject upstream")
    a = dev.view(torch.int16).to(torch.int32)
    b = r16.view(torch.int16).to(torch.int32)
    same = a == b   # raw bit identity (signed zeros differ here, as they should)
    # map the sign-magnitude int16 patterns to a monotone integer line
    a = torch.where(a < 0, -(a & 0x7FFF), a)
    b = torch.where(b < 0, -(b & 0x7FFF), b)
    ulp = (a - b).abs()
    return float(same.double().mean()), int(ulp.max()), float((ulp <= 1).double().mean())
