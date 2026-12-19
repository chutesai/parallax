// SPARKNET: verified sparse-NVFP4 expert block as a torch extension (GB10 / sm_121a).
//
// Wraps the chain proven in ~/sparknet_kernels/bench_fused.cu (SPARKNET_PROGRESS.md,
// rung 1 / session 2 "U-arm": VERIFY_U_CHAIN_D2 bad=0 vs fp64) with real tensors:
//
//   H[T,W]  = relu2( alpha_up * Wup[W,Din](4:8-pairwise sparse e2m1) x Xq[T,Din](e2m1, vec32 ue4m3) )
//             -- CUTLASS sm120 blockscaled SPARSE mainloop, relu2 fused in the epilogue, bf16 out
//   Hq,SFB  = quantize_kmajor_v2(H)     -- e2m1 + vec32 K-major ue4m3 scales in the swizzled SFB atom
//   Y[T,Do] = alpha_dn * Wdn[Do,W](sparse e2m1) x Hq[T,W]   -- bf16 out
//
// Load-bearing semantics carried over verbatim from the ledger (do not "fix"):
//   (a) scales are vec32-granular in original-K units for the B operand (SFVec=32);
//   (b) weight scales are UNIT (ue4m3 1.0) -- the per-expert ternary alpha rides the fp32 GEMM alpha;
//   (c) packed e2m1 = 2 per byte, LOW nibble = lower k index;
//   (d) CUTLASS Arguments are built inside a template (dependent) context on this gcc/nvcc/arm combo;
//   (e) tile-scheduler raster_order=AlongM, max_swizzle_size=8 on every launch (rung-4 L2 cliff);
//   (f) SFB byte offsets: closed-form affine fitted from the cute-truth map and exact-verified
//       before use (fit failure aborts the call).
// Build: CUDA 13.0 nvcc (13.3-built sparse kernels fail module load on driver 610.43), sm_121a.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/transform/kernel/sparse_gemm_compressor.hpp"
#include "cutlass/transform/device/transform_universal_adapter.hpp"

using namespace cute;

#define SPK_CUTLASS_CHECK(st, what)                                                   \
  TORCH_CHECK((st) == cutlass::Status::kSuccess, "sparknet: ", what, " failed: ",      \
              cutlassGetStatusString(st))
#define SPK_CUDA_CHECK(e) TORCH_CHECK((e) == cudaSuccess, "sparknet CUDA: ", cudaGetErrorString(e))

namespace sparknet {

// ---------------------------------------------------------------- relu^2 (verbatim)
template <class T>
struct ReLUSquared {
  static const bool kIsHeavy = false;
  CUTLASS_HOST_DEVICE T operator()(T const& value) const {
    T z = (value < T(0)) ? T(0) : value;
    return z * z;
  }
};
template <class T, int N>
struct ReLUSquared<cutlass::Array<T, N>> {
  static const bool kIsHeavy = false;
  CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(cutlass::Array<T, N> const& value) const {
    cutlass::Array<T, N> y; ReLUSquared<T> op;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) y[i] = op(value[i]);
    return y;
  }
};

// ------------------------------------------------------------ common types (verbatim)
using ElemA   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElemB   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElemCmp = float;
using ElemAcc = float;
using ElemBf16 = cutlass::bfloat16_t;
using SFType  = cutlass::float_ue4m3_t;
using ArchTag = cutlass::arch::Sm120;
using OpClass = cutlass::arch::OpClassBlockScaledSparseTensorOp;
using Sched   = cutlass::gemm::KernelSparseTmaWarpSpecializedNvf4Sm120;
using EpiSched = cutlass::epilogue::SparseTmaWarpSpecializedCooperativeSm120;
using TileShape = Shape<_128, _128, _256>;
using ClusterShape = Shape<_1, _1, _1>;
constexpr int SFVec = 32;

using EpiFusedU = cutlass::epilogue::fusion::LinCombEltAct<ReLUSquared, ElemBf16, ElemCmp, ElemBf16, ElemCmp>;
using EpiPlainBf = cutlass::epilogue::fusion::LinearCombination<ElemBf16, ElemCmp, ElemBf16, ElemCmp>;

template <class ElemD, int AlignD, class Fusion>
struct MakeGemm {
  using CollEpi = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OpClass, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElemAcc, ElemAcc,
      ElemBf16, cutlass::layout::ColumnMajor, 8,
      ElemD, cutlass::layout::ColumnMajor, AlignD,
      EpiSched, Fusion>::CollectiveOp;
  using CollMain = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OpClass,
      ElemA, cutlass::layout::RowMajor, 64,
      ElemB, cutlass::layout::ColumnMajor, 32,
      ElemAcc, TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollEpi::SharedStorage))>,
      Sched>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollMain, CollEpi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};
using GemmUp = MakeGemm<ElemBf16, 8, EpiFusedU>::Gemm;   // up-proj, relu2 fused, bf16 out
using GemmDn = MakeGemm<ElemBf16, 8, EpiPlainBf>::Gemm;  // down-proj, bf16 out

// ------------------------------------------------------------ DENSE NVFP4 (session 7)
// The s1-F11 dgrad path and the GDN2-projection measurement use the DENSE blockscaled
// mainloop (the 79a example's family: nvfp4 x nvfp4 -> bf16, 128x128x128, KernelScheduleAuto).
// Same operand convention as the sparse chain: A = [M, K] row-major packed e2m1 (unit SFA),
// B = [N, K] K-contiguous packed e2m1 with vec16 K-major SFB (nv_float4_t), D[M, N] column-major
// (= torch [N, M] row-major).  The tile scheduler gets raster/swizzle per launch (rung-4 law).
using OpClassDense = cutlass::arch::OpClassBlockScaledTensorOp;
using TileShapeDense = Shape<_128, _128, _128>;

template <class ElemD, int AlignD, class Fusion>
struct MakeGemmDense {
  using CollEpi = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OpClassDense, TileShapeDense, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElemAcc, ElemAcc,
      ElemBf16, cutlass::layout::ColumnMajor, 8,
      ElemD, cutlass::layout::ColumnMajor, AlignD,
      cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
  using CollMain = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OpClassDense,
      ElemA, cutlass::layout::RowMajor, 32,
      ElemB, cutlass::layout::ColumnMajor, 32,
      ElemAcc, TileShapeDense, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollEpi::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollMain, CollEpi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};
using GemmDense = MakeGemmDense<ElemBf16, 8, EpiPlainBf>::Gemm;  // dense nvfp4 -> bf16

// ------------------------------------------------------------------- e2m1 utils
__host__ __device__ inline float e2m1_decode(uint8_t nib) {
  const float lut[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  return lut[nib & 0xF];
}
__host__ __device__ inline uint8_t e2m1_encode(float x) {
  uint8_t s = (x < 0.f) ? 8 : 0;
  float a = fabsf(x);
  const float mags[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  int best = 0; float bd = 1e30f;
  for (int i = 0; i < 8; ++i) {
    float d = fabsf(a - mags[i]);
    if (d < bd - 1e-12f || (fabsf(d - bd) <= 1e-12f && (i % 2 == 0))) { bd = d; best = i; }
  }
  return s | (uint8_t)best;
}
__host__ __device__ inline float ue4m3_snap(float v) {
  if (v <= 0.f) return 0.f;
  int e; float m = frexpf(v, &e);
  return ldexpf(roundf(ldexpf(m, 4)), e - 4);
}
// Session-7 finding: snapping amax/6 to the NEAREST ue4m3 leaves the block's max element
// above 6*scale in ~half the blocks, where e2m1_encode clamps it (up to 6.25% shrink of the
// largest entries = a negative projection bias that SR cannot remove).  ue4m3_ceil returns
// the smallest ue4m3-REPRESENTABLE value >= v, computed on the real grid (round-to-nearest
// encode, then step the 7-bit storage up once if it landed below v — the ue4m3 storage
// order is monotone in value, subnormals included; 0x7E = 448 is the max finite code,
// values above it saturate).  The decoded value is returned so encoder (1/scale) and GEMM
// (stored byte) agree exactly.  Used by the dense (gradient) quantizer; the forward's v2
// kernel keeps its verified nearest-snap formula (note: that formula is off-grid in the
// ue4m3 subnormal range < 2^-6, a latent inconsistency for near-zero blocks — ledgered).
__host__ __device__ inline float ue4m3_ceil(float v) {
  if (!(v > 0.f)) return 0.f;
  if (v >= 448.f) return 448.f;
  cutlass::float_ue4m3_t s(v);
  float d = float(s);
  if (d < v) { s.storage = (uint8_t)(s.storage + 1); d = float(s); }
  if (!(d >= v)) d = 448.f;  // defensive: storage stepped into the NaN code
  return d;
}

// ------------------------------------------------ closed-form SF offsets (verbatim)
struct SfAffine { long c0, a1, a2, a3, b1, b2; };
__device__ __forceinline__ long sf_affine_off(SfAffine const& f, long x, long y) {
  return f.c0 + f.a1 * (x % 32) + f.a2 * ((x / 32) % 4) + f.a3 * (x / 128) + f.b1 * (y % 4) + f.b2 * (y / 4);
}
static bool fit_affine(std::vector<long> const& map, long X, long Y, SfAffine& f) {
  auto at = [&](long x, long y) -> long { return map[x * Y + y]; };
  f.c0 = at(0, 0);
  f.a1 = X > 1 ? at(1, 0) - f.c0 : 0;
  f.a2 = X > 32 ? at(32, 0) - f.c0 : 0;
  f.a3 = X > 128 ? at(128, 0) - f.c0 : 0;
  f.b1 = Y > 1 ? at(0, 1) - f.c0 : 0;
  f.b2 = Y > 4 ? at(0, 4) - f.c0 : 0;
  for (long x = 0; x < X; ++x)
    for (long y = 0; y < Y; ++y) {
      long pred = f.c0 + f.a1 * (x % 32) + f.a2 * ((x / 32) % 4) + f.a3 * (x / 128) + f.b1 * (y % 4) + f.b2 * (y / 4);
      if (pred != at(x, y)) return false;
    }
  return true;
}

// v2 quantize (verbatim): bf16 [T, W] row-major (W contiguous) -> e2m1 packed + vec32 K-major SFB
__global__ void quantize_kmajor_v2(const __nv_bfloat16* __restrict__ H, uint8_t* __restrict__ q,
                                   uint8_t* __restrict__ sf, SfAffine fB, int W, int T) {
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long grp = tid / 4; int sub = tid % 4;
  long ngrp = (long)(W / 32) * T;
  if (grp >= ngrp) return;
  int gw = grp % (W / 32); long tt = grp / (W / 32);
  long base = (long)tt * W + gw * 32 + sub * 8;
  float4 h4 = *reinterpret_cast<const float4*>(H + base);
  const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&h4);
  float v[8]; float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = __bfloat162float(hb[i]); amax = fmaxf(amax, fabsf(v[i])); }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  float scale = ue4m3_snap(amax / 6.f);
  float inv = scale > 0.f ? 1.f / scale : 0.f;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) packed |= (uint32_t)e2m1_encode(v[i] * inv) << (4 * i);
  *reinterpret_cast<uint32_t*>(q + base / 2) = packed;
  if (sub == 0) sf[sf_affine_off(fB, tt, gw)] = (uint8_t)cutlass::float_ue4m3_t(scale).storage;
}

// decode helper for verification: e2m1 packed + SFB (affine) -> fp32 [T, W]
__global__ void dequantize_kmajor(const uint8_t* __restrict__ q, const uint8_t* __restrict__ sf,
                                  float* __restrict__ out, SfAffine fB, int W, int T) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long n = (long)W * T;
  if (i >= n) return;
  long tt = i / W, w = i % W;
  uint8_t byte = q[i / 2];
  uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
  cutlass::float_ue4m3_t se; se.storage = sf[sf_affine_off(fB, tt, w / 32)];
  out[i] = e2m1_decode(nib) * float(se);
}

// ---------------------------------------------------- session-7 F11 glue kernels
// Generalized K-major quantizer for the DENSE family: SFV elements per scale (16 for the
// nv_float4_t dense mainloop), SFV/8 lanes per group, each lane 8 elements; optional fused
// relu2-backward (v = dh * 2*sqrt(max(h,0))).  Same encode/snap/pack as quantize_kmajor_v2
// (kept verbatim above for the sparse chain); the SF offset comes from the fitted affine.
// Stochastic-rounding e2m1 encode (the s1 recipe's "SR on gradients"): |x| in [0, 6] is
// rounded to one of its two bracketing e2m1 magnitudes with probability proportional to
// distance; u is a uniform in [0,1) from a per-element integer hash (deterministic per seed).
__device__ __forceinline__ float hash_uniform(uint64_t idx, uint32_t seed) {
  // 32-bit path (session 7 PART 6b): the 64-bit splitmix variant cost three emulated
  // 64-bit multiplies per element and ran the SR quantizer at ~26 Gelem/s.  The seed
  // enters through an odd-constant multiply (bijective on 32 bits) XORed with the
  // element index (and its high word, for tensors beyond 2^32 elements); lowbias32
  // (Wellons) finalizer.  Seed independence and lag correlations re-checked by the
  // numpy replica (scratchpad hashcheck32.py).
  // Two rounds with the seed injected BETWEEN them: a single pre-XOR of the seed makes
  // every seed's stream an exact re-indexing of seed 0's (seed = C^-1 swaps adjacent
  // indices — Review r3); with the seed folded in after the first nonlinear round the
  // cross-seed relation is an unstructured bijection.
  uint32_t x = (uint32_t)idx ^ ((uint32_t)(idx >> 32) * 0x85EBCA6Bu);
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  x += seed * 0x9E3779B9u + 0x7F4A7C15u;
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  return (float)(x >> 8) * (1.0f / 16777216.0f);  // top 24 bits
}
__device__ __forceinline__ uint8_t e2m1_encode_sr(float x, float u) {
  // [sr340] Bit-derived form of the same intervals/probabilities as the
  // seven-test table it replaces. For a in [1,6) the FP32 exponent (0,1,2)
  // and leading mantissa bit select the lower E2M1 code (2+2e+lead), and
  // clearing the remaining mantissa bits recovers that code's exact value
  // (1/1.5, 2/3, 4); widths .5/1/2 become exact reciprocal multiplies
  // 2/1/.5 (built as 2^(1-e) from its exponent field). Below 1 keep the
  // two half-unit intervals. Sign, clamp and strict u<p unchanged, so the
  // emitted code is identical for every input (verified by exhaustive
  // host replica over boundaries, dense sweeps and random bit patterns).
  uint8_t s = (x < 0.f) ? 8 : 0;
  float a = fminf(fabsf(x), 6.f);
  if (a >= 6.f) return s | 7;
  int lo;
  float lower, invw;
  if (a >= 1.f) {
    uint32_t bits = __float_as_uint(a);
    int e = (int)((bits >> 23) & 0xffu) - 127;
    int lead = (int)((bits >> 22) & 1u);
    lo = 2 + 2 * e + lead;
    lower = __uint_as_float(bits & ~0x003FFFFFu);
    invw = __uint_as_float((uint32_t)(128 - e) << 23);
  } else if (a >= .5f) { lo = 1; lower = .5f; invw = 2.f; }
  else { lo = 0; lower = 0.f; invw = 2.f; }
  float p = (a - lower) * invw;
  return s | (uint8_t)((u < p) ? lo + 1 : lo);
}

// tscale: the recipe's FP32 tensor scale — the input is multiplied by it before block
// scaling so the ue4m3 block scales land in range for tiny gradients; the caller folds
// 1/tscale into the GEMM alpha.  Power-of-two tscale keeps the bf16->fp32 product exact.
template <int SFV, bool RELU2BWD, bool SR>
__global__ void quantize_kmajor_t(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                                  uint8_t* __restrict__ q, uint8_t* __restrict__ sf, SfAffine fB, int W, int T,
                                  float tscale, uint32_t seed, const float* device_scale = nullptr, long sf_stride = 0, uint32_t seed_stride = 0) {
  const int e = blockIdx.y;
  A += long(e)*T*W;
  if (B) B += long(e)*T*W;
  q += long(e)*T*W/2; sf += long(e)*sf_stride;
  seed += uint32_t(e)*seed_stride;
  if (device_scale) tscale = device_scale[2*e];
  constexpr int TPG = SFV / 8;
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long grp = tid / TPG; int sub = tid % TPG;
  long ngrp = (long)(W / SFV) * T;
  if (grp >= ngrp) return;
  int gw = grp % (W / SFV); long tt = grp / (W / SFV);
  long base = (long)tt * W + gw * SFV + sub * 8;
  float4 a4 = *reinterpret_cast<const float4*>(A + base);
  const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&a4);
  float4 b4; const __nv_bfloat16* bb = nullptr;
  if (RELU2BWD) { b4 = *reinterpret_cast<const float4*>(B + base); bb = reinterpret_cast<const __nv_bfloat16*>(&b4); }
  float v[8]; float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a;
    if (RELU2BWD) {
      // inactive unit (h <= 0) -> derivative exactly 0 BEFORE any scaling: dh*tscale could
      // overflow to inf at an inactive position and inf*0 = NaN would SR-encode as +6.
      float hh = __bfloat162float(bb[i]);
      a = (hh > 0.f) ? __bfloat162float(ab[i]) * tscale * (2.f * sqrtf(hh)) : 0.f;
    } else {
      a = __bfloat162float(ab[i]) * tscale;
    }
    v[i] = a; amax = fmaxf(amax, fabsf(a));
  }
#pragma unroll
  for (int o = 1; o < TPG; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  float scale = ue4m3_ceil(amax / 6.f);   // representable, >= amax/6: no clamp of the block max
  float inv = scale > 0.f ? 1.f / scale : 0.f;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint8_t code = SR ? e2m1_encode_sr(v[i] * inv, hash_uniform((uint64_t)(base + i), seed))
                      : e2m1_encode(v[i] * inv);
    packed |= (uint32_t)code << (4 * i);
  }
  *reinterpret_cast<uint32_t*>(q + base / 2) = packed;
  if (sub == 0) sf[sf_affine_off(fB, tt, gw)] = (uint8_t)cutlass::float_ue4m3_t(scale).storage;
}

// One-pass abs-max over a bf16 tensor (or over dh*2*sqrt(max(h,0)) for the fused relu2'
// operand) — the recipe's tensor amax without fp32 temporaries.  n % 8 == 0; result in a
// zero-initialised fp32 device scalar via int-ordered atomicMax (values are >= 0).
template <bool RELU2BWD>
__global__ void absmax_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                              long n, float* __restrict__ out) {
  A += long(blockIdx.y)*n; if(B) B += long(blockIdx.y)*n; out += blockIdx.y;
  float m = 0.f;
  bool bad = false;  // any non-finite input -> publish +Inf so the caller's finite check trips
  long stride = (long)gridDim.x * blockDim.x * 8;
  for (long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 8; i < n; i += stride) {
    float4 a4 = *reinterpret_cast<const float4*>(A + i);
    const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&a4);
    float4 b4; const __nv_bfloat16* bb = nullptr;
    if (RELU2BWD) { b4 = *reinterpret_cast<const float4*>(B + i); bb = reinterpret_cast<const __nv_bfloat16*>(&b4); }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float a = __bfloat162float(ab[j]);
      bad |= !isfinite(a);
      if (RELU2BWD) { float hh = __bfloat162float(bb[j]); bad |= !isfinite(hh); a = (hh > 0.f) ? a * (2.f * sqrtf(hh)) : 0.f; }
      bad |= !isfinite(a);
      m = fmaxf(m, fabsf(a));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  bad = __any_sync(0xffffffffu, bad);
  if ((threadIdx.x & 31) == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(bad ? INFINITY : m));
}

template <int SFV>
__global__ void dequantize_kmajor_t(const uint8_t* __restrict__ q, const uint8_t* __restrict__ sf,
                                    float* __restrict__ out, SfAffine fB, int W, int T) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long n = (long)W * T;
  if (i >= n) return;
  long tt = i / W, w = i % W;
  uint8_t byte = q[i / 2];
  uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
  cutlass::float_ue4m3_t se; se.storage = sf[sf_affine_off(fB, tt, w / SFV)];
  out[i] = e2m1_decode(nib) * float(se);
}

// Nibble-exact transpose of packed e2m1: in [R, C/2] (C contiguous, low nibble = lower c)
// -> out [C, R/2] (R contiguous, low nibble = lower r).  Produces the dense-consumable
// W^T for the F11 dgrad GEMMs (an A operand needs its contraction dim contiguous).
__global__ void transpose_packed_e2m1_kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out,
                                             int R, int C) {
  __shared__ uint8_t tile[64][65];
  int c0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
  for (int r = threadIdx.y; r < 64; r += blockDim.y) {
    int rr = r0 + r; int cb = threadIdx.x; int cc = c0 + 2 * cb;
    uint8_t b = (rr < R && cc < C) ? in[(long)rr * (C / 2) + cc / 2] : 0;
    tile[r][2 * cb] = b & 0xF; tile[r][2 * cb + 1] = b >> 4;
  }
  __syncthreads();
  for (int c = threadIdx.y; c < 64; c += blockDim.y) {
    int cc = c0 + c; int rb = threadIdx.x; int rr = r0 + 2 * rb;
    if (cc < C && rr < R) out[(long)cc * (R / 2) + rr / 2] = (uint8_t)(tile[2 * rb][c] | (tile[2 * rb + 1][c] << 4));
  }
}

// ------------------------------------------------------------------ SF layouts
// Cache of (T, K) -> (affine fB, sfb bytes) for the B-operand scale surface.  The
// mainloop config is shared by GemmUp/GemmDn (same builder), so one family serves both.
using MainUp = typename GemmUp::GemmKernel::CollectiveMainloop;
using BlkCfg = typename MainUp::Sm1xxBlkScaledConfig;
using MainDense = typename GemmDense::GemmKernel::CollectiveMainloop;
using BlkCfgDense = typename MainDense::Sm1xxBlkScaledConfig;

struct SfbInfo { SfAffine f; long bytes; };
static std::mutex g_mu;

// One cache per block-scaled config (sparse chain vs dense F11/projection family): the
// affine fit is re-done and re-verified per (M, N, K) for each config independently.
// SFV = scale-factor vector size in ORIGINAL K units of the B operand: 32 for the sparse
// chain (ledger fact (a)); 16 for the dense nv_float4_t mainloop (NVFP4's standard block —
// nv_float4_t::SFVectorSize == 16; the session-7 vec32 attempt failed the fit at once).
template <class Cfg, int SFV>
static SfbInfo sfb_info_cfg(int M, int N, int K) {
  static std::map<std::tuple<int, int, int>, SfbInfo> cache;
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_tuple(M, N, K);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto lSFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  std::vector<long> map((size_t)N * (K / SFV));
  for (long n = 0; n < N; ++n)
    for (long c = 0; c < K / SFV; ++c)
      map[n * (K / SFV) + c] = (long)lSFB(make_coord((int)n, (int)(c * SFV), 0));
  SfbInfo info;
  TORCH_CHECK(fit_affine(map, N, K / SFV, info.f), "sparknet: SFB affine fit FAILED (SFV=", SFV, ") at M=", M, " N=", N, " K=", K);
  info.bytes = (long)size(filter_zeros(lSFB));
  cache[key] = info;
  return info;
}
constexpr int SFVecDense = 16;
static SfbInfo sfb_info(int M, int N, int K) { return sfb_info_cfg<BlkCfg, SFVec>(M, N, K); }
static SfbInfo sfb_info_dense(int M, int N, int K) { return sfb_info_cfg<BlkCfgDense, SFVecDense>(M, N, K); }

template <class Cfg>
static long sfa_bytes_cfg(int M, int N, int K) {
  auto lSFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  return (long)size(filter_zeros(lSFA));
}
static long sfa_bytes(int M, int N, int K) { return sfa_bytes_cfg<BlkCfg>(M, N, K); }

// diagnostics: the raw cute SFB offset map for a config (so a fit failure can be inspected)
template <class Cfg, int SFV>
static torch::Tensor sfb_offset_map_cfg(int64_t M, int64_t N, int64_t K) {
  auto lSFB = Cfg::tile_atom_to_shape_SFB(make_shape((int)M, (int)N, (int)K, 1));
  auto out = torch::empty({N, K / SFV}, torch::TensorOptions().dtype(torch::kLong));
  auto p = out.data_ptr<int64_t>();
  for (long n = 0; n < N; ++n)
    for (long c = 0; c < K / SFV; ++c)
      p[n * (K / SFV) + c] = (long)lSFB(make_coord((int)n, (int)(c * SFV), 0));
  return out;
}

// --------------------------------------------------------------- compressor
using SparseConfig = typename MainUp::SparseConfig;
using LayoutA = typename MainUp::LayoutA;
using LayoutE = typename MainUp::LayoutE;
using StrideA = typename GemmUp::GemmKernel::StrideA;

// Compress a dense packed-e2m1 [M, K] (K contiguous, legal 4:8-pairwise pattern) into (A, E).
// Returns (A bytes, E bytes) as uint8 tensors + physical sizes for bookkeeping.
static std::vector<torch::Tensor> compress_sparse_weight(torch::Tensor dense_packed, int64_t M, int64_t K, int64_t N_hint) {
  TORCH_CHECK(dense_packed.is_cuda() && dense_packed.dtype() == torch::kUInt8 && dense_packed.is_contiguous());
  TORCH_CHECK(dense_packed.numel() == M * K / 2, "dense_packed must be [M, K/2] uint8");
  TORCH_CHECK(K % 64 == 0 && M % 8 == 0, "M%8, K%64 required");
  const c10::cuda::CUDAGuard guard(dense_packed.device());
  auto workload = make_shape((int)M, (int)N_hint, (int)K, 1);
  auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, {(int)M, (int)K, 1});
  using Util = cutlass::transform::kernel::StructuredSparseCompressorUtility<
      cute::Shape<int, int, int, int>, cutlass::float_e2m1_t, cutlass::layout::RowMajor, SparseConfig>;
  using CompK = cutlass::transform::kernel::StructuredSparseCompressor<
      cute::Shape<int, int, int, int>, cutlass::float_e2m1_t, cutlass::layout::RowMajor, SparseConfig, cutlass::arch::Sm120>;
  using Comp = cutlass::transform::device::TransformUniversalAdapter<CompK>;
  Util util(workload, stride_A);
  long me = util.get_metadata_m_physical(), ke = util.get_metadata_k_physical();
  long ma = util.get_tensorA_m_physical(), ka = util.get_tensorA_k_physical();
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(dense_packed.device());
  auto A = torch::zeros({(ma * ka + 1) / 2}, opts);
  auto E = torch::zeros({me * ke}, opts);
  cutlass::KernelHardwareInfo hw{};
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dense_packed.device().index());
  typename Comp::Arguments args{{(int)M, (int)N_hint, (int)K, 1},
      {reinterpret_cast<cutlass::float_e2m1_t const*>(dense_packed.data_ptr<uint8_t>()), stride_A,
       reinterpret_cast<cutlass::float_e2m1_t*>(A.data_ptr<uint8_t>()), E.data_ptr<uint8_t>()}, {hw}};
  Comp op;
  size_t ws = Comp::get_workspace_size(args);
  auto wsbuf = torch::empty({(long)std::max<size_t>(ws, 1)}, opts);
  SPK_CUTLASS_CHECK(op.can_implement(args), "compressor can_implement");
  SPK_CUTLASS_CHECK(op.initialize(args, wsbuf.data_ptr<uint8_t>()), "compressor initialize");
  SPK_CUTLASS_CHECK(op.run(at::cuda::getCurrentCUDAStream()), "compressor run");
  auto meta = torch::tensor({(long)M, (long)K, ma, ka, me, ke}, torch::TensorOptions().dtype(torch::kLong));
  return {A, E, meta};
}

// Does the A/E layout depend on N?  (Self-check: the op reuses compressed blobs across token counts.)
static bool sparse_layout_depends_on_n(int64_t M, int64_t K) {
  auto la1 = SparseConfig::fill_layoutA(make_shape((int)M, 256, (int)K, 1));
  auto la2 = SparseConfig::fill_layoutA(make_shape((int)M, 4096, (int)K, 1));
  auto le1 = SparseConfig::fill_layoutE(make_shape((int)M, 256, (int)K, 1));
  auto le2 = SparseConfig::fill_layoutE(make_shape((int)M, 4096, (int)K, 1));
  std::ostringstream s1, s2, s3, s4;
  s1 << la1; s2 << la2; s3 << le1; s4 << le2;
  return !(s1.str() == s2.str() && s3.str() == s4.str());
}

// ------------------------------------------------------------------ GEMM launch
// Runs D[M,N] (ColumnMajor: M contiguous, i.e. torch [N, M] row-major) = alpha * A(sparse) x B.
template <class Gemm>
static void run_sparse_gemm_in_template(int M, int N, int K,
    uint8_t const* A, uint8_t const* E, uint8_t const* Bq, uint8_t const* sfa, uint8_t const* sfb,
    __nv_bfloat16* D, float alpha, cudaStream_t stream, torch::Device dev) {
  using Main = typename Gemm::GemmKernel::CollectiveMainloop;
  using Cfg = typename Main::Sm1xxBlkScaledConfig;
  auto workload = make_shape(M, N, K, 1);
  auto layout_A = Main::SparseConfig::fill_layoutA(workload);
  auto layout_E = Main::SparseConfig::fill_layoutE(workload);
  auto lSFA = Cfg::tile_atom_to_shape_SFA(workload);
  auto lSFB = Cfg::tile_atom_to_shape_SFB(workload);
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {N, K, 1});
  auto sD = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {M, N, 1});
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {M, N, 1});
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {reinterpret_cast<cutlass::float_e2m1_t const*>(A), layout_A,
       reinterpret_cast<cutlass::float_e2m1_t const*>(Bq), sB,
       E, layout_E,
       reinterpret_cast<SFType const*>(sfa), lSFA,
       reinterpret_cast<SFType const*>(sfb), lSFB},
      {{alpha, 0.0f}, nullptr, sC, reinterpret_cast<ElemBf16*>(D), sD}};
  // rung-4 law: raster along M, swizzle 8 on every launch
  args.scheduler.raster_order = decltype(args.scheduler.raster_order)::AlongM;
  args.scheduler.max_swizzle_size = 8;
  Gemm gemm;
  size_t ws = Gemm::get_workspace_size(args);
  auto wsbuf = torch::empty({(long)std::max<size_t>(ws, 1)}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  SPK_CUTLASS_CHECK(gemm.can_implement(args), "gemm can_implement");
  SPK_CUTLASS_CHECK(gemm.initialize(args, wsbuf.data_ptr<uint8_t>(), stream), "gemm initialize");
  SPK_CUTLASS_CHECK(gemm.run(stream), "gemm run");
}

static torch::Tensor unit_sfa(int M, int N, int K, torch::Device dev) {
  // ue4m3(1.0) = 0x38 everywhere; uniform fill is layout-invariant.
  return torch::full({sfa_bytes(M, N, K)}, 0x38, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
}

// quantize bf16 [T, K] (K contiguous) for use as the B operand of a GEMM with (M_out, N=T, K)
static std::vector<torch::Tensor> quantize_b(torch::Tensor x, int64_t M_out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2);
  int T = (int)x.size(0), K = (int)x.size(1);
  TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32");
  const c10::cuda::CUDAGuard guard(x.device());
  auto info = sfb_info((int)M_out, T, K);
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(x.device());
  auto q = torch::empty({(long)T * K / 2}, opts);
  auto sf = torch::zeros({info.bytes}, opts);
  long nthreads = (long)(K / 32) * T * 4;
  int thr = 256; long blk = (nthreads + thr - 1) / thr;
  quantize_kmajor_v2<<<(unsigned)blk, thr, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(),
      info.f, K, T);
  SPK_CUDA_CHECK(cudaGetLastError());
  return {q, sf};
}

static torch::Tensor dequantize_b(torch::Tensor q, torch::Tensor sf, int64_t T, int64_t K, int64_t M_out) {
  const c10::cuda::CUDAGuard guard(q.device());
  auto info = sfb_info((int)M_out, (int)T, (int)K);
  auto out = torch::empty({T, K}, torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
  long n = T * K; int thr = 256; long blk = (n + thr - 1) / thr;
  dequantize_kmajor<<<(unsigned)blk, thr, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), out.data_ptr<float>(), info.f, (int)K, (int)T);
  SPK_CUDA_CHECK(cudaGetLastError());
  return out;
}

// up-proj: H[T, W] = relu2(alpha * Wup[W,Din] x Xq[T,Din])
static torch::Tensor sparse_up_relu2(torch::Tensor A, torch::Tensor E, int64_t W, int64_t Din,
                                     torch::Tensor Xq, torch::Tensor Xsf, int64_t T, double alpha) {
  const c10::cuda::CUDAGuard guard(A.device());
  auto out = torch::empty({T, W}, torch::TensorOptions().dtype(torch::kBFloat16).device(A.device()));
  auto sfa = unit_sfa((int)W, (int)T, (int)Din, A.device());
  run_sparse_gemm_in_template<GemmUp>((int)W, (int)T, (int)Din, A.data_ptr<uint8_t>(), E.data_ptr<uint8_t>(),
      Xq.data_ptr<uint8_t>(), sfa.data_ptr<uint8_t>(), Xsf.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (float)alpha,
      at::cuda::getCurrentCUDAStream(), A.device());
  return out;
}

// down-proj: Y[T, Do] = alpha * Wdn[Do,W] x Hq[T,W]
static torch::Tensor sparse_down(torch::Tensor A, torch::Tensor E, int64_t Do, int64_t W,
                                 torch::Tensor Hq, torch::Tensor Hsf, int64_t T, double alpha) {
  const c10::cuda::CUDAGuard guard(A.device());
  auto out = torch::empty({T, Do}, torch::TensorOptions().dtype(torch::kBFloat16).device(A.device()));
  auto sfa = unit_sfa((int)Do, (int)T, (int)W, A.device());
  run_sparse_gemm_in_template<GemmDn>((int)Do, (int)T, (int)W, A.data_ptr<uint8_t>(), E.data_ptr<uint8_t>(),
      Hq.data_ptr<uint8_t>(), sfa.data_ptr<uint8_t>(), Hsf.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (float)alpha,
      at::cuda::getCurrentCUDAStream(), A.device());
  return out;
}

static int64_t sfb_bytes_for(int64_t M, int64_t N, int64_t K) { return sfb_info((int)M, (int)N, (int)K).bytes; }

// ============================================================ DENSE NVFP4 (session 7)
// D[M,N] (ColumnMajor = torch [N, M]) = alpha * A_dense[M,K](e2m1, unit SF) x B[N,K](e2m1, vec16 SFB)
template <class Gemm>
static void run_dense_gemm_in_template(int M, int N, int K,
    uint8_t const* Aq, uint8_t const* Bq, uint8_t const* sfa, uint8_t const* sfb,
    __nv_bfloat16* D, float alpha, int raster, int swizzle, cudaStream_t stream, torch::Device dev, const float* device_alpha = nullptr) {
  using Main = typename Gemm::GemmKernel::CollectiveMainloop;
  using Cfg = typename Main::Sm1xxBlkScaledConfig;
  auto workload = make_shape(M, N, K, 1);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {M, K, 1});
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {N, K, 1});
  auto sD = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {M, N, 1});
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {M, N, 1});
  auto lSFA = Cfg::tile_atom_to_shape_SFA(workload);
  auto lSFB = Cfg::tile_atom_to_shape_SFB(workload);
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {reinterpret_cast<cutlass::float_e2m1_t const*>(Aq), sA,
       reinterpret_cast<cutlass::float_e2m1_t const*>(Bq), sB,
       reinterpret_cast<SFType const*>(sfa), lSFA,
       reinterpret_cast<SFType const*>(sfb), lSFB},
      {{alpha, 0.0f}, nullptr, sC, reinterpret_cast<ElemBf16*>(D), sD}};
  args.epilogue.thread.alpha_ptr = device_alpha;
  using RO = decltype(args.scheduler.raster_order);
  TORCH_CHECK(raster >= 0 && raster <= 2 && swizzle >= 0, "raster must be 0 (heuristic), 1 (AlongM) or 2 (AlongN); swizzle >= 0");
  if (raster == 1) args.scheduler.raster_order = RO::AlongM;
  else if (raster == 2) args.scheduler.raster_order = RO::AlongN;
  if (swizzle > 0) args.scheduler.max_swizzle_size = swizzle;
  Gemm gemm;
  size_t ws = Gemm::get_workspace_size(args);
  auto wsbuf = torch::empty({(long)std::max<size_t>(ws, 1)}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  SPK_CUTLASS_CHECK(gemm.can_implement(args), "dense gemm can_implement");
  SPK_CUTLASS_CHECK(gemm.initialize(args, wsbuf.data_ptr<uint8_t>(), stream), "dense gemm initialize");
  SPK_CUTLASS_CHECK(gemm.run(stream), "dense gemm run");
}

static torch::Tensor unit_sfa_dense(int M, int N, int K, torch::Device dev) {
  return torch::full({sfa_bytes_cfg<BlkCfgDense>(M, N, K)}, 0x38, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
}

// quantize bf16 [T, K] (vec16 K-major) for use as the B operand of a DENSE GEMM with (M_out, N=T, K)
// operand hygiene shared by the dense entry points (Review s7 review item 4)
static inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }
static void check_dims_int(int64_t a, int64_t b, int64_t c) {
  TORCH_CHECK(a > 0 && b > 0 && c > 0, "dimensions must be positive");
  TORCH_CHECK(a <= INT32_MAX && b <= INT32_MAX && c <= INT32_MAX, "dimensions must fit int32");
  TORCH_CHECK(a * b < (int64_t(1) << 60) && a * c < (int64_t(1) << 60) && b * c < (int64_t(1) << 60), "dimension products overflow");
}

template <bool RELU2BWD>
static std::vector<torch::Tensor> quantize_dense_impl(torch::Tensor x, torch::Tensor h, int64_t M_out,
                                                      double tscale, bool sr, int64_t seed) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2 && aligned16(x.data_ptr()),
              "x must be a contiguous, 16B-aligned bf16 [T, K] CUDA tensor");
  if (RELU2BWD) TORCH_CHECK(h.is_cuda() && h.device() == x.device() && h.dtype() == torch::kBFloat16 && h.is_contiguous()
                            && h.sizes() == x.sizes() && aligned16(h.data_ptr()), "h must match x (device/shape), contiguous, 16B-aligned");
  check_dims_int(M_out, x.size(0), x.size(1));
  int T = (int)x.size(0), K = (int)x.size(1);
  TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
  TORCH_CHECK(tscale > 0.0 && std::isfinite(tscale) && std::isfinite((float)tscale) && (float)tscale > 0.f,
              "tscale must be a finite positive fp32 tensor scale");
  TORCH_CHECK(seed >= 0 && seed <= (int64_t)UINT32_MAX, "seed must fit uint32");
  const c10::cuda::CUDAGuard guard(x.device());
  auto info = sfb_info_dense((int)M_out, T, K);
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(x.device());
  auto q = torch::empty({(long)T * K / 2}, opts);
  auto sf = torch::zeros({info.bytes}, opts);
  long nthreads = (long)(K / SFVecDense) * T * (SFVecDense / 8);
  int thr = 256; long blk = (nthreads + thr - 1) / thr;
  auto A = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto Bp = RELU2BWD ? reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (sr)
    quantize_kmajor_t<SFVecDense, RELU2BWD, true><<<(unsigned)blk, thr, 0, stream>>>(
        A, Bp, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, K, T, (float)tscale, (uint32_t)seed);
  else
    quantize_kmajor_t<SFVecDense, RELU2BWD, false><<<(unsigned)blk, thr, 0, stream>>>(
        A, Bp, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, K, T, (float)tscale, (uint32_t)seed);
  SPK_CUDA_CHECK(cudaGetLastError());
  return {q, sf};
}
// quantize bf16 [T, K] (vec16 K-major, x * tscale) for the B operand of a DENSE GEMM with M_out rows
static std::vector<torch::Tensor> quantize_b_dense(torch::Tensor x, int64_t M_out, double tscale, bool sr, int64_t seed) {
  return quantize_dense_impl<false>(x, x, M_out, tscale, sr, seed);
}
// fused relu2-backward + quantize for the DENSE dgrad GEMM: dpre = (dh * tscale) * 2*sqrt(h), K = W
static std::vector<torch::Tensor> quantize_relu2bwd_dense(torch::Tensor dh, torch::Tensor h, int64_t M_out,
                                                          double tscale, bool sr, int64_t seed) {
  return quantize_dense_impl<true>(dh, h, M_out, tscale, sr, seed);
}

static torch::Tensor dequantize_b_dense(torch::Tensor q, torch::Tensor sf, int64_t T, int64_t K, int64_t M_out) {
  TORCH_CHECK(q.is_cuda() && sf.is_cuda() && q.device() == sf.device() && q.is_contiguous() && sf.is_contiguous());
  check_dims_int(M_out, T, K);
  TORCH_CHECK(K % 64 == 0 && q.numel() == T * K / 2, "q must be [T, K/2] with K % 64 == 0");
  const c10::cuda::CUDAGuard guard(q.device());
  auto info = sfb_info_dense((int)M_out, (int)T, (int)K);
  TORCH_CHECK(sf.numel() == info.bytes, "sf size does not match the dense SFB layout for (M_out, T, K)");
  auto out = torch::empty({T, K}, torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
  long n = T * K; int thr = 256; long blk = (n + thr - 1) / thr;
  dequantize_kmajor_t<SFVecDense><<<(unsigned)blk, thr, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), out.data_ptr<float>(), info.f, (int)K, (int)T);
  SPK_CUDA_CHECK(cudaGetLastError());
  return out;
}

// abs-max of a bf16 tensor / of dh*2*sqrt(h): 0-dim fp32 CUDA tensor (one pass, no temporaries)
template <bool RELU2BWD>
static torch::Tensor absmax_impl(torch::Tensor x, torch::Tensor h) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && aligned16(x.data_ptr()) && x.numel() % 8 == 0,
              "x must be a contiguous 16B-aligned bf16 CUDA tensor with numel % 8 == 0");
  if (RELU2BWD) TORCH_CHECK(h.is_cuda() && h.device() == x.device() && h.dtype() == torch::kBFloat16 && h.is_contiguous()
                            && h.sizes() == x.sizes() && aligned16(h.data_ptr()), "h must match x");
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
  long n = x.numel();
  int thr = 256; long blk = std::min<long>((n / 8 + thr - 1) / thr, 4096);
  absmax_kernel<RELU2BWD><<<(unsigned)std::max<long>(blk, 1), thr, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      RELU2BWD ? reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()) : nullptr,
      n, out.data_ptr<float>());
  SPK_CUDA_CHECK(cudaGetLastError());
  return out;
}
static torch::Tensor bf16_absmax(torch::Tensor x) { return absmax_impl<false>(x, x); }
static torch::Tensor relu2bwd_absmax(torch::Tensor dh, torch::Tensor h) { return absmax_impl<true>(dh, h); }

// packed e2m1 [R, C/2] -> [C, R/2]
static torch::Tensor transpose_packed_e2m1(torch::Tensor in, int64_t R, int64_t C) {
  TORCH_CHECK(in.is_cuda() && in.dtype() == torch::kUInt8 && in.is_contiguous());
  check_dims_int(R, C, 2);
  TORCH_CHECK(in.numel() == R * C / 2 && R % 2 == 0 && C % 2 == 0, "in must be [R, C/2] uint8, R,C even");
  const c10::cuda::CUDAGuard guard(in.device());
  auto out = torch::empty({(long)C * R / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(in.device()));
  dim3 blk(32, 8), grid((unsigned)((C + 63) / 64), (unsigned)((R + 63) / 64));
  transpose_packed_e2m1_kernel<<<grid, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
      in.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), (int)R, (int)C);
  SPK_CUDA_CHECK(cudaGetLastError());
  return out;
}

// D torch [N, M] bf16 = alpha * A[M,K] x B[N,K]^T ; Aq packed [M, K/2], (Bq, Bsf) from quantize_*_dense(., M)
static torch::Tensor dense_gemm(torch::Tensor Aq, int64_t M, int64_t K, torch::Tensor Bq, torch::Tensor Bsf,
                                int64_t N, double alpha, int64_t raster, int64_t swizzle) {
  check_dims_int(M, N, K);
  TORCH_CHECK(K % 64 == 0 && M % 8 == 0, "K % 64 and M % 8 required");
  TORCH_CHECK(Aq.is_cuda() && Aq.dtype() == torch::kUInt8 && Aq.is_contiguous() && Aq.numel() == M * K / 2 && aligned16(Aq.data_ptr()), "Aq must be [M, K/2], contiguous, 16B-aligned");
  TORCH_CHECK(Bq.is_cuda() && Bq.device() == Aq.device() && Bq.dtype() == torch::kUInt8 && Bq.is_contiguous() && Bq.numel() == N * K / 2 && aligned16(Bq.data_ptr()), "Bq must be [N, K/2] on Aq's device, contiguous, 16B-aligned");
  TORCH_CHECK(Bsf.is_cuda() && Bsf.device() == Aq.device() && Bsf.dtype() == torch::kUInt8 && Bsf.is_contiguous()
              && Bsf.numel() == sfb_info_dense((int)M, (int)N, (int)K).bytes && aligned16(Bsf.data_ptr()),
              "Bsf must be contiguous on Aq's device and sized for the dense SFB layout of (M,N,K)");
  TORCH_CHECK(std::isfinite(alpha) && std::isfinite((float)alpha), "alpha must be finite in fp32");
  TORCH_CHECK(raster >= 0 && raster <= 2 && swizzle >= 0 && swizzle <= INT32_MAX,
              "raster must be 0 (heuristic), 1 (AlongM) or 2 (AlongN); 0 <= swizzle <= INT32_MAX");
  const c10::cuda::CUDAGuard guard(Aq.device());
  auto out = torch::empty({N, M}, torch::TensorOptions().dtype(torch::kBFloat16).device(Aq.device()));
  auto sfa = unit_sfa_dense((int)M, (int)N, (int)K, Aq.device());
  run_dense_gemm_in_template<GemmDense>((int)M, (int)N, (int)K, Aq.data_ptr<uint8_t>(), Bq.data_ptr<uint8_t>(),
      sfa.data_ptr<uint8_t>(), Bsf.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (float)alpha, (int)raster, (int)swizzle,
      at::cuda::getCurrentCUDAStream(), Aq.device());
  return out;
}

// Scale computation and epilogue coefficient remain on the CUDA stream. The
// float64 expression intentionally matches Python tensor_scale_pow2 and alpha/scale.
__global__ void device_scale_kernel(const float* amax, float* scale_alpha, double alpha, int e_bias = 0) {
  const int expert = blockIdx.x;
  amax += expert; scale_alpha += 2*expert;
  const double m = double(amax[0]);
  CUDA_KERNEL_ASSERT(isfinite(m));
  const int e = m > 0.0 ? max(-126, min(126, int(floor(log2(1344.0) - log2(m))) - e_bias)) : 0;
  const float scale = ldexpf(1.0f, e);
  scale_alpha[0] = scale;
  scale_alpha[1] = float(alpha / double(scale));
}

static std::vector<torch::Tensor> quantize_b_dense_device(torch::Tensor x, int64_t M_out,
                                                        bool sr, int64_t seed, double alpha) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2 && aligned16(x.data_ptr()),
              "x must be contiguous aligned BF16 [T,K] CUDA");
  check_dims_int(M_out,x.size(0),x.size(1));
  TORCH_CHECK(x.size(1)%64 == 0 && seed >= 0 && seed <= UINT32_MAX, "K%64 and uint32 seed required");
  TORCH_CHECK(std::isfinite(alpha) && std::isfinite(float(alpha)), "alpha must be finite fp32");
  const c10::cuda::CUDAGuard guard(x.device());
  const int T=x.size(0), K=x.size(1);
  const auto stream=at::cuda::getCurrentCUDAStream();
  auto amax=bf16_absmax(x);
  auto scale_alpha=torch::empty({2},x.options().dtype(torch::kFloat32));
  device_scale_kernel<<<1,1,0,stream>>>(amax.data_ptr<float>(),scale_alpha.data_ptr<float>(),alpha);
  auto info=sfb_info_dense(int(M_out),T,K);
  auto q=torch::empty({long(T)*K/2},x.options().dtype(torch::kUInt8));
  auto sf=torch::zeros({info.bytes},x.options().dtype(torch::kUInt8));
  long nt=long(K/SFVecDense)*T*(SFVecDense/8);
  auto A=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  if(sr) quantize_kmajor_t<SFVecDense,false,true><<<(nt+255)/256,256,0,stream>>>(A,nullptr,q.data_ptr<uint8_t>(),sf.data_ptr<uint8_t>(),info.f,K,T,1.0f,uint32_t(seed),scale_alpha.data_ptr<float>());
  else quantize_kmajor_t<SFVecDense,false,false><<<(nt+255)/256,256,0,stream>>>(A,nullptr,q.data_ptr<uint8_t>(),sf.data_ptr<uint8_t>(),info.f,K,T,1.0f,uint32_t(seed),scale_alpha.data_ptr<float>());
  SPK_CUDA_CHECK(cudaGetLastError());
  return {q,sf,scale_alpha};
}
static torch::Tensor dense_gemm_device(torch::Tensor Aq, int64_t M, int64_t K, torch::Tensor Bq, torch::Tensor Bsf,
                                int64_t N, torch::Tensor scale_alpha, int64_t raster, int64_t swizzle) {
  check_dims_int(M, N, K);
  TORCH_CHECK(K % 64 == 0 && M % 8 == 0, "K % 64 and M % 8 required");
  TORCH_CHECK(Aq.is_cuda() && Aq.dtype() == torch::kUInt8 && Aq.is_contiguous() && Aq.numel() == M * K / 2 && aligned16(Aq.data_ptr()), "Aq must be [M, K/2], contiguous, 16B-aligned");
  TORCH_CHECK(Bq.is_cuda() && Bq.device() == Aq.device() && Bq.dtype() == torch::kUInt8 && Bq.is_contiguous() && Bq.numel() == N * K / 2 && aligned16(Bq.data_ptr()), "Bq must be [N, K/2] on Aq's device, contiguous, 16B-aligned");
  TORCH_CHECK(Bsf.is_cuda() && Bsf.device() == Aq.device() && Bsf.dtype() == torch::kUInt8 && Bsf.is_contiguous()
              && Bsf.numel() == sfb_info_dense((int)M, (int)N, (int)K).bytes && aligned16(Bsf.data_ptr()),
              "Bsf must be contiguous on Aq's device and sized for the dense SFB layout of (M,N,K)");
  TORCH_CHECK(scale_alpha.is_cuda() && scale_alpha.device()==Aq.device() && scale_alpha.dtype()==torch::kFloat32 && scale_alpha.is_contiguous() && scale_alpha.numel()==2, "scale_alpha must be two contiguous CUDA float32 values");
  TORCH_CHECK(raster >= 0 && raster <= 2 && swizzle >= 0 && swizzle <= INT32_MAX,
              "raster must be 0 (heuristic), 1 (AlongM) or 2 (AlongN); 0 <= swizzle <= INT32_MAX");
  const c10::cuda::CUDAGuard guard(Aq.device());
  auto out = torch::empty({N, M}, torch::TensorOptions().dtype(torch::kBFloat16).device(Aq.device()));
  auto sfa = unit_sfa_dense((int)M, (int)N, (int)K, Aq.device());
  run_dense_gemm_in_template<GemmDense>((int)M, (int)N, (int)K, Aq.data_ptr<uint8_t>(), Bq.data_ptr<uint8_t>(),
      sfa.data_ptr<uint8_t>(), Bsf.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), 1.0f, (int)raster, (int)swizzle,
      at::cuda::getCurrentCUDAStream(), Aq.device(), scale_alpha.data_ptr<float>()+1);
  return out;
}

// [tscale163] Tensor-scale cache for the batched dgrad quantizer, keyed by
// (weights storage, M_out, E, K, alpha).  The power-of-two tensor scale only
// positions the ue4m3 block scales in range: the quantizer multiplies by it
// before block scaling and the GEMM epilogue folds alpha/tscale back out, so
// decode is exact for any tscale whose block scales stay representable.
// First sight of a key runs the exact absmax path with the scale biased 4x
// down (e_bias=2: tscale*amax in [168,336] instead of [672,1344]); a later
// call whose true amax has grown up to 8x still keeps the largest block
// scale at or below the ue4m3 ceiling 448 (336*8/6), so ue4m3_ceil cannot
// saturate and no element clamps.  Later calls reuse the cached scale_alpha
// and skip the absmax pass's full read of dy (plus its scale kernel).
using TscaleKey163 = std::tuple<int64_t,int64_t,int64_t,int64_t,uint64_t>;
static std::map<TscaleKey163, torch::Tensor> g_tscale163_cache;
static std::mutex g_tscale163_mu;

static std::vector<torch::Tensor> quantize_b_dense_batched(torch::Tensor x, int64_t M_out,
                                                        bool sr, int64_t seed, double alpha, int64_t seed_stride,
                                                        int64_t cache_key = 0) {
  TORCH_CHECK(x.is_cuda() && x.dtype()==torch::kBFloat16 && x.dim()==3 && x.is_contiguous() && aligned16(x.data_ptr()), "x must be aligned contiguous BF16[E,T,K]");
  const int64_t E=x.size(0),T=x.size(1),K=x.size(2);
  check_dims_int(M_out,T,K);
  TORCH_CHECK(E>0 && E<=65535 && K%64==0 && seed>=0 && seed<=UINT32_MAX && seed_stride>=0 && seed_stride<=UINT32_MAX,"invalid expert count/K/seed");
  TORCH_CHECK(std::isfinite(alpha) && std::isfinite(float(alpha)), "alpha must be finite fp32");
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream=at::cuda::getCurrentCUDAStream();
  auto A=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  torch::Tensor sa;
  TscaleKey163 key163;
  if (cache_key != 0) {
    uint64_t abits; std::memcpy(&abits, &alpha, sizeof(abits));
    key163 = TscaleKey163{cache_key, M_out, E, K, abits};
    std::lock_guard<std::mutex> lk(g_tscale163_mu);
    auto it = g_tscale163_cache.find(key163);
    if (it != g_tscale163_cache.end()) { sa = it->second; }
  }
  if (!sa.defined()) {
    auto amax=torch::zeros({E},x.options().dtype(torch::kFloat32));
    sa=torch::empty({E,2},x.options().dtype(torch::kFloat32));
    long blocks=std::min<long>((T*K/8+255)/256,4096);
    absmax_kernel<false><<<dim3(blocks,E),256,0,stream>>>(A,nullptr,T*K,amax.data_ptr<float>());
    device_scale_kernel<<<E,1,0,stream>>>(amax.data_ptr<float>(),sa.data_ptr<float>(),alpha, cache_key != 0 ? 2 : 0);
    if (cache_key != 0) {
      std::lock_guard<std::mutex> lk(g_tscale163_mu);
      g_tscale163_cache[key163] = sa;
    }
  }
  auto info=sfb_info_dense(M_out,T,K);
  auto q=torch::empty({E,T*K/2},x.options().dtype(torch::kUInt8));
  auto sf=torch::zeros({E,info.bytes},x.options().dtype(torch::kUInt8));
  const long nt=(K/SFVecDense)*T*(SFVecDense/8);
  if(sr) quantize_kmajor_t<SFVecDense,false,true><<<dim3((nt+255)/256,E),256,0,stream>>>(A,nullptr,q.data_ptr<uint8_t>(),sf.data_ptr<uint8_t>(),info.f,K,T,1.0f,uint32_t(seed),sa.data_ptr<float>(),info.bytes,uint32_t(seed_stride));
  else quantize_kmajor_t<SFVecDense,false,false><<<dim3((nt+255)/256,E),256,0,stream>>>(A,nullptr,q.data_ptr<uint8_t>(),sf.data_ptr<uint8_t>(),info.f,K,T,1.0f,uint32_t(seed),sa.data_ptr<float>(),info.bytes,uint32_t(seed_stride));
  SPK_CUDA_CHECK(cudaGetLastError());
  return {q,sf,sa};
}

// Stage all quantizers together, then dispatch native CUTLASS GEMMs from C++.
// This is not a grouped GEMM; it removes Python and perexpert preprocessing launches.
static torch::Tensor dense_dgrad_batched(torch::Tensor x, std::vector<torch::Tensor> weights,
                                        int64_t M, double alpha, int64_t seed, int64_t seed_stride) {
  TORCH_CHECK(x.dim()==3 && weights.size()==size_t(x.size(0)),"one packed weight per expert required");
  TORCH_CHECK(M%8==0,"M%8 required");
  const int64_t E=x.size(0),T=x.size(1),K=x.size(2);
  for(const auto& w:weights) TORCH_CHECK(w.is_cuda() && w.device()==x.device() && w.dtype()==torch::kUInt8 && w.is_contiguous() && w.numel()==M*K/2 && aligned16(w.data_ptr()),"invalid packed transpose");
  auto buffers=quantize_b_dense_batched(x,M,true,seed,alpha,seed_stride);
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream=at::cuda::getCurrentCUDAStream();
  auto out=torch::empty({E,T,M},x.options());
  auto sfa=unit_sfa_dense(M,T,K,x.device());
  const long sf_stride=buffers[1].size(1);
  for(int e=0;e<E;++e) {
    run_dense_gemm_in_template<GemmDense>(M,T,K,weights[e].data_ptr<uint8_t>(),buffers[0].data_ptr<uint8_t>()+e*T*K/2,sfa.data_ptr<uint8_t>(),buffers[1].data_ptr<uint8_t>()+e*sf_stride,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())+e*T*M,1.0f,1,8,stream,x.device(),buffers[2].data_ptr<float>()+e*2+1);
  }
  return out;
}

template<class Gemm>
static void run_dense_batched_native(int M,int N,int K,int E,
    uint8_t const* Aq,uint8_t const* Bq,uint8_t const* sfa,uint8_t const* sfb,
    __nv_bfloat16* D,float const* scale_alpha,cudaStream_t stream,torch::Device dev, bool original_axes=false) {
#if SPARK_ORIGINAL_AXES_ONLY
  TORCH_CHECK(original_axes, "original-only consumer refuses compact operands");
#endif
  using Main=typename Gemm::GemmKernel::CollectiveMainloop;
  using Cfg=typename Main::Sm1xxBlkScaledConfig;
  auto shape=make_shape(M,N,K,E);
  auto sA=cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{},{M,K,E});
  auto sB=cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{},{N,K,E});
  auto sD=cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{},{M,N,E});
  auto sC=cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{},{M,N,E});
  auto lSFA=Cfg::tile_atom_to_shape_SFA(shape);
  auto lSFB=Cfg::tile_atom_to_shape_SFB(shape);
  // Every weight scale is exactly1: reuse the same physical SFA across experts.
  get<2,1>(lSFA.stride())=0;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kBatched,
    {M,N,K,E},
    {reinterpret_cast<cutlass::float_e2m1_t const*>(Aq),sA,
     reinterpret_cast<cutlass::float_e2m1_t const*>(Bq),sB,
     reinterpret_cast<SFType const*>(sfa),lSFA,
     reinterpret_cast<SFType const*>(sfb),lSFB},
    {{1.0f,0.0f},nullptr,sC,reinterpret_cast<ElemBf16*>(D),sD}};
  args.epilogue.thread.alpha_ptr=scale_alpha+1;
  args.mainloop.original_axes=original_axes;
  args.epilogue.thread.dAlpha={_0{},_0{},2};
  using RO=decltype(args.scheduler.raster_order);
  args.scheduler.raster_order=RO::AlongM;
  args.scheduler.max_swizzle_size=8;
  Gemm gemm;
  size_t ws=Gemm::get_workspace_size(args);
  auto workspace=torch::empty({long(std::max<size_t>(ws,1))},torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  SPK_CUTLASS_CHECK(gemm.can_implement(args),"dense batched can_implement");
  SPK_CUTLASS_CHECK(gemm.initialize(args,workspace.data_ptr<uint8_t>(),stream),"dense batched initialize");
  SPK_CUTLASS_CHECK(gemm.run(stream),"dense batched run");
}
static torch::Tensor dense_dgrad_native_batched(torch::Tensor x,torch::Tensor weights,
                                               int64_t M,double alpha,int64_t seed,int64_t seed_stride) {
  TORCH_CHECK(x.dim()==3 && M%8==0,"[E,T,K] input and M%8 required");
  const int64_t E=x.size(0),T=x.size(1),K=x.size(2);
  TORCH_CHECK(weights.is_cuda() && weights.device()==x.device() && weights.dtype()==torch::kUInt8 && weights.is_contiguous() && weights.numel()==E*M*K/4 && aligned16(weights.data_ptr()),"weights must be contiguous compact [E,M,K/4]");
  auto buffers=quantize_b_dense_batched(x,M,true,seed,alpha,seed_stride,
      reinterpret_cast<int64_t>(weights.data_ptr()));  // [tscale163] cache key
  const c10::cuda::CUDAGuard guard(x.device());
  auto out=torch::empty({E,T,M},x.options());
  auto sfa=unit_sfa_dense(M,T,K,x.device());
  run_dense_batched_native<GemmDense>(M,T,K,E,weights.data_ptr<uint8_t>(),buffers[0].data_ptr<uint8_t>(),sfa.data_ptr<uint8_t>(),buffers[1].data_ptr<uint8_t>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),buffers[2].data_ptr<float>(),at::cuda::getCurrentCUDAStream(),x.device());
  return out;
}

static torch::Tensor dense_dgrad_original_batched(torch::Tensor x,torch::Tensor weights,
    int64_t M,double alpha,int64_t seed,int64_t seed_stride,torch::Tensor cache_storage) {
  TORCH_CHECK(x.dim()==3 && M%128==0,"[E,T,K] input and complete M tiles required");
  const int64_t E=x.size(0),T=x.size(1),K=x.size(2);
  TORCH_CHECK(K%128==0 && weights.is_cuda() && weights.device()==x.device() && weights.dtype()==torch::kUInt8 && weights.is_contiguous() && weights.numel()==E*M*K/4 && aligned16(weights.data_ptr()),"original-axis packed [E,K,M/4] required");
  TORCH_CHECK(cache_storage.is_cuda() && cache_storage.device()==x.device() && cache_storage.dtype()==torch::kUInt8 && cache_storage.is_contiguous() && cache_storage.numel()==E*M*K/4,"original quantizer cache storage required");
  auto buffers=quantize_b_dense_batched(x,M,true,seed,alpha,seed_stride,
      reinterpret_cast<int64_t>(cache_storage.data_ptr()));
  const c10::cuda::CUDAGuard guard(x.device());
  auto out=torch::empty({E,T,M},x.options());
  auto sfa=unit_sfa_dense(M,T,K,x.device());
  run_dense_batched_native<GemmDense>(M,T,K,E,weights.data_ptr<uint8_t>(),buffers[0].data_ptr<uint8_t>(),sfa.data_ptr<uint8_t>(),buffers[1].data_ptr<uint8_t>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),buffers[2].data_ptr<float>(),at::cuda::getCurrentCUDAStream(),x.device(),true);
  return out;
}

}  // namespace sparknet

using namespace sparknet;

using CompactMain = typename GemmDense::GemmKernel::CollectiveMainloop;
__global__ void debug_compact_layout_kernel(uint8_t const* src,uint8_t* out,int ntile) {
  constexpr int stages=size<2>(typename CompactMain::SmemLayoutA{});
  __shared__ __align__(1024) uint8_t buf[8192*stages];
  int tile=blockIdx.x, tid=threadIdx.x, stage=tile%stages;
  auto a=cute::recast_ptr<typename CompactMain::SmemAllocTypeA>(buf);
  auto src16=reinterpret_cast<uint16_t const*>(src+tile*4096);
  auto dst16=reinterpret_cast<uint16_t*>(buf+stage*8192);
  for(int i=0;i<8;++i)dst16[tid+i*256]=src16[tid+i*256];
  __syncthreads();
  CompactMain::decode_compact_stage(a,stage,tid);
  auto words=reinterpret_cast<uint32_t const*>(buf);
  auto output=reinterpret_cast<uint32_t*>(out+tile*8192);
  for(int i=0;i<8;++i){int w=tid+i*256;int off=int(as_position_independent_swizzle_layout(typename CompactMain::SmemLayoutA{})(make_coord(w/16,(w%16)*8,stage)))/8;output[w]=words[off];}
}
static torch::Tensor debug_compact_layout(torch::Tensor packed) {
  TORCH_CHECK(packed.is_cuda() && packed.dtype()==torch::kUInt8 && packed.is_contiguous() && packed.dim()==2 && packed.size(1)==4096,"expected contiguous uint8[tiles,4096]");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out=torch::empty({packed.size(0),8192},packed.options());
  debug_compact_layout_kernel<<<packed.size(0),256,0,at::cuda::getCurrentCUDAStream()>>>(packed.data_ptr<uint8_t>(),out.data_ptr<uint8_t>(),packed.size(0));
  SPK_CUDA_CHECK(cudaGetLastError());return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if !SPARK_ORIGINAL_AXES_ONLY
  m.def("dense_dgrad_onchip_batched", &sparknet::dense_dgrad_native_batched);
#endif
  m.def("dense_dgrad_original_batched", &sparknet::dense_dgrad_original_batched);
#if !SPARK_ORIGINAL_AXES_ONLY
  m.def("debug_compact_layout", &debug_compact_layout);
#endif
}
