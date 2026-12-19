// Two-scaled-operand Dense NVFP4 (e2m1 x e2m1, vec16 ue4m3, optional SR) GEMM for GB10 (sm_121a).
// Zero host-device sync on the hot path: tensor scales (pow2) are computed on-device and multiplied
// in a tiny 1-thread epilogue-alpha kernel before CUTLASS GemmUniversalAdapter.
// Build: CUDA 13.0 nvcc, sm_121a, CUTLASS 4.3.6.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

#define NVFP4_CUTLASS_CHECK(st, what)                                                  \
  TORCH_CHECK((st) == cutlass::Status::kSuccess, "nvfp4_dense: ", what, " failed: ",  \
              cutlass::cutlassGetStatusString(st))
#define NVFP4_CUDA_CHECK(e) TORCH_CHECK((e) == cudaSuccess, "nvfp4_dense CUDA: ", cudaGetErrorString(e))

namespace nvfp4_dense {

using ElemA    = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElemB    = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElemCmp  = float;
using ElemAcc  = float;
using ElemBf16 = cutlass::bfloat16_t;
using SFType   = cutlass::float_ue4m3_t;
using ArchTag  = cutlass::arch::Sm120;
using OpClass  = cutlass::arch::OpClassBlockScaledTensorOp;
using ClusterShape = Shape<_1, _1, _1>;
using EpiPlainBf = cutlass::epilogue::fusion::LinearCombination<ElemBf16, ElemCmp, ElemBf16, ElemCmp>;
constexpr int SFVec = 16;

template <class TileShapeT>
struct MakeGemmDenseT {
  using CollEpi = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OpClass, TileShapeT, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElemAcc, ElemAcc,
      ElemBf16, cutlass::layout::ColumnMajor, 8,
      ElemBf16, cutlass::layout::ColumnMajor, 8,
      cutlass::epilogue::collective::EpilogueScheduleAuto, EpiPlainBf>::CollectiveOp;
  using CollMain = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OpClass,
      ElemA, cutlass::layout::RowMajor, 32,
      ElemB, cutlass::layout::ColumnMajor, 32,
      ElemAcc, TileShapeT, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollEpi::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollMain, CollEpi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

using Gemm128 = MakeGemmDenseT<Shape<_128, _128, _128>>::Gemm;
using Main128 = typename Gemm128::GemmKernel::CollectiveMainloop;
using BlkCfg  = typename Main128::Sm1xxBlkScaledConfig;

// e2m1 RN & SR encoders + ue4m3_ceil (matching dense_batched.cu semantics exactly)
__device__ __forceinline__ uint8_t e2m1_encode_rn(float x) {
  uint8_t s = (x < 0.f) ? 8 : 0;
  float a = fabsf(x);
  // Breakpoints (round-to-nearest-even): 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
  uint8_t code = 0;
  if (a > 0.25f) code = 1;
  if (a >= 0.75f) code = 2;
  if (a > 1.25f) code = 3;
  if (a >= 1.75f) code = 4;
  if (a > 2.5f) code = 5;
  if (a >= 3.5f) code = 6;
  if (a > 5.0f) code = 7;
  return s | code;
}

__device__ __forceinline__ float hash_uniform(uint64_t idx, uint32_t seed) {
  uint32_t x = (uint32_t)idx ^ ((uint32_t)(idx >> 32) * 0x85EBCA6Bu);
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  x += seed * 0x9E3779B9u + 0x7F4A7C15u;
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  return (float)(x >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint8_t e2m1_encode_sr(float x, float u) {
  uint8_t s = (x < 0.f) ? 8 : 0;
  float a = fminf(fabsf(x), 6.f);
  int lo = 0;
  float lower = 0.f, width = 0.5f;
  if (a >= 0.5f) { lo = 1; lower = 0.5f; }
  if (a >= 1.0f) { lo = 2; lower = 1.0f; }
  if (a >= 1.5f) { lo = 3; lower = 1.5f; }
  if (a >= 2.0f) { lo = 4; lower = 2.0f; width = 1.0f; }
  if (a >= 3.0f) { lo = 5; lower = 3.0f; }
  if (a >= 4.0f) { lo = 6; lower = 4.0f; width = 2.0f; }
  if (a >= 6.0f) return s | 7;
  float p = (a - lower) / width;
  return s | (uint8_t)((u < p) ? lo + 1 : lo);
}

__host__ __device__ inline float ue4m3_ceil(float v) {
  if (!(v > 0.f)) return 0.f;
  if (v >= 448.f) return 448.f;
  cutlass::float_ue4m3_t s(v);
  float d = float(s);
  if (d < v) { s.storage = (uint8_t)(s.storage + 1); d = float(s); }
  if (!(d >= v)) d = 448.f;
  return d;
}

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

struct SfInfo { SfAffine f; long bytes; };
static std::mutex g_sf_mu;

static SfInfo sf_info_for(bool is_a, int rows, int K) {
  static std::map<std::tuple<bool, int, int>, SfInfo> cache;
  std::lock_guard<std::mutex> lk(g_sf_mu);
  auto key = std::make_tuple(is_a, rows, K);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  // SFA layout depends only on (M, K); SFB layout depends only on (N, K).
  auto layout = is_a
      ? BlkCfg::tile_atom_to_shape_SFA(make_shape(rows, 128, K, 1))
      : BlkCfg::tile_atom_to_shape_SFB(make_shape(128, rows, K, 1));
  std::vector<long> map((size_t)rows * (K / SFVec));
  for (long r = 0; r < rows; ++r)
    for (long c = 0; c < K / SFVec; ++c)
      map[r * (K / SFVec) + c] = (long)layout(make_coord((int)r, (int)(c * SFVec), 0));
  SfInfo info;
  TORCH_CHECK(fit_affine(map, rows, K / SFVec, info.f),
              "nvfp4_dense: SF affine fit FAILED is_a=", is_a, " rows=", rows, " K=", K);
  info.bytes = (long)size(filter_zeros(layout));
  cache[key] = info;
  return info;
}

__global__ void absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, long n, float* __restrict__ out, int32_t* __restrict__ nf_flag
) {
  float m = 0.f;
  bool bad = false;
  long stride = (long)gridDim.x * blockDim.x * 8;
  for (long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 8; i < n; i += stride) {
    float4 x4 = *reinterpret_cast<const float4*>(X + i);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x4);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float fv = __bfloat162float(xb[j]);
      if (!isfinite(fv)) bad = true;
      else m = fmaxf(m, fabsf(fv));
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  bool warp_bad = __any_sync(0xffffffffu, bad);
  if ((threadIdx.x & 31) == 0) {
    atomicMax(reinterpret_cast<int*>(out), __float_as_int(m));
    if (warp_bad) atomicExch(nf_flag, 1);
  }
}

__global__ void make_pow2_tscale_kernel(
    const float* __restrict__ amax, const int32_t* __restrict__ nf_flag,
    float* __restrict__ scale_inv, float target_max
) {
  double m = double(amax[0]);
  if (nf_flag[0] != 0 || !isfinite(m)) {
    scale_inv[0] = NAN;
    scale_inv[1] = NAN;
    return;
  }
  int e = (m > 0.0) ? max(-126, min(126, int(floor(log2(double(target_max)) - log2(m))))) : 0;
  float sc = ldexpf(1.0f, e);
  scale_inv[0] = sc;
  scale_inv[1] = float(1.0 / double(sc));
}

__device__ __forceinline__ float rht_sign(int gk, int local_idx, uint32_t rht_seed) {
  uint32_t x = (uint32_t)(gk * 16 + local_idx) ^ (rht_seed * 0x9E3779B9u + 0x7F4A7C15u);
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void apply_rht16_pair(float v[8], int gk, int sub, uint32_t rht_seed) {
  // Deterministic diagonal sign flip (shared by A and B on same contraction-axis block gk)
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= rht_sign(gk, sub * 8 + i, rht_seed);
  // Stage 1: stride 1
  #pragma unroll
  for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
  // Stage 2: stride 2
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], b0 = v[i + 2]; v[i] = a0 + b0; v[i + 2] = a0 - b0;
    float a1 = v[i + 1], b1 = v[i + 3]; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
  }
  // Stage 3: stride 4
  #pragma unroll
  for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i + 4]; v[i] = a + b; v[i + 4] = a - b; }
  // Stage 4: stride 8 across the 2 threads holding this 16-element group, scaled by 1/sqrt(16)=0.25
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float peer = __shfl_xor_sync(0xffffffffu, v[i], 1);
    v[i] = ((sub == 0) ? (v[i] + peer) : (peer - v[i])) * 0.25f;
  }
}

__global__ void mul_two_alphas_kernel(const float* __restrict__ sa, const float* __restrict__ sb, float* __restrict__ out) {
  out[0] = sa[1] * sb[1];
}

template <bool SR, bool RHT>
__global__ void quantize_nvfp4_vec16_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ sf,
    SfAffine affine,
    int K, int R,
    const float* __restrict__ scale_inv,
    uint32_t seed,
    uint32_t rht_seed
) {
  float tscale = scale_inv[0];
  constexpr int TPG = SFVec / 8;  // 2 threads per 16-element group
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long grp = tid / TPG;
  int sub = tid % TPG;
  long ngrp = (long)(K / SFVec) * R;
  if (grp >= ngrp) return;
  int gk = grp % (K / SFVec);
  long r = grp / (K / SFVec);
  long base = r * K + gk * SFVec + sub * 8;
  float4 x4 = *reinterpret_cast<const float4*>(X + base);
  const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x4);
  float v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(xb[i]) * tscale;
  if constexpr (RHT) {
    apply_rht16_pair(v, gk, sub, rht_seed);
  }
  float amax = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  float scale = ue4m3_ceil(amax / 6.f);
  float inv = scale > 0.f ? 1.f / scale : 0.f;
  uint32_t packed = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint8_t code = SR ? e2m1_encode_sr(v[i] * inv, hash_uniform((uint64_t)(base + i), seed))
                      : e2m1_encode_rn(v[i] * inv);
    packed |= (uint32_t)code << (4 * i);
  }
  *reinterpret_cast<uint32_t*>(q + base / 2) = packed;
  if (sub == 0) sf[sf_affine_off(affine, r, gk)] = (uint8_t)cutlass::float_ue4m3_t(scale).storage;
}

// 2D 16x16 Weight Block Scaling: produces bit-identical quantized W (row-major) AND W^T (row-major)
// sharing ONE ue4m3 scale per 16x16 tile so forward and backward see the exact same quantized weights!
__global__ void quantize_nvfp4_2d_weight_kernel(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ q_fwd,
    uint8_t* __restrict__ sf_fwd,
    SfAffine aff_fwd,
    uint8_t* __restrict__ q_bwd,
    uint8_t* __restrict__ sf_bwd,
    SfAffine aff_bwd,
    int N, int K,
    const float* __restrict__ scale_inv
) {
  const int r0 = (int)blockIdx.x * 16;
  const int k0 = (int)blockIdx.y * 16;
  const int tid = (int)threadIdx.x;  // 0..255
  const int tr = tid >> 4;           // 0..15
  const int tc = tid & 15;           // 0..15
  const float tscale = scale_inv[0];

  __shared__ float sVal[16][16];
  __shared__ float sMax[8];
  __shared__ uint8_t sQ[16][16];

  float val = __bfloat162float(W[(long)(r0 + tr) * K + (k0 + tc)]) * tscale;
  sVal[tr][tc] = val;
  float m = fabsf(val);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((tid & 31) == 0) sMax[tid >> 5] = m;
  __syncthreads();
  float amax = sMax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) amax = fmaxf(amax, sMax[w]);
  float scale = ue4m3_ceil(amax / 6.f);
  float inv = scale > 0.f ? 1.f / scale : 0.f;
  uint8_t sbyte = (uint8_t)cutlass::float_ue4m3_t(scale).storage;
  sQ[tr][tc] = e2m1_encode_rn(val * inv);
  __syncthreads();

  // Pack fwd (128 threads: tr=0..15, kp=0..7) and bwd (128 threads: tc=0..15, rp=0..7)
  if (tid < 128) {
    int rr = tid >> 3;
    int kp = tid & 7;
    uint8_t lo = sQ[rr][2 * kp];
    uint8_t hi = sQ[rr][2 * kp + 1];
    q_fwd[((long)(r0 + rr) * K + k0) / 2 + kp] = (uint8_t)(lo | (hi << 4));
    if (kp == 0) sf_fwd[sf_affine_off(aff_fwd, r0 + rr, k0 / 16)] = sbyte;
  } else {
    int t2 = tid - 128;
    int cc = t2 >> 3;
    int rp = t2 & 7;
    uint8_t lo = sQ[2 * rp][cc];
    uint8_t hi = sQ[2 * rp + 1][cc];
    q_bwd[((long)(k0 + cc) * N + r0) / 2 + rp] = (uint8_t)(lo | (hi << 4));
    if (rp == 0) sf_bwd[sf_affine_off(aff_bwd, k0 + cc, r0 / 16)] = sbyte;
  }
}

static std::vector<torch::Tensor> quantize_nvfp4(
    torch::Tensor x, bool is_a, bool sr, int64_t seed, bool rht, int64_t rht_seed
) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "nvfp4_dense: x must be contiguous BF16 [R, K] CUDA");
  const int R = (int)x.size(0), K = (int)x.size(1);
  TORCH_CHECK(K % 64 == 0, "nvfp4_dense: K must be multiple of 64");
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto amax = torch::zeros({1}, x.options().dtype(torch::kFloat32));
  auto nf_flag = torch::zeros({1}, x.options().dtype(torch::kInt32));
  auto scale_inv = torch::empty({2}, x.options().dtype(torch::kFloat32));
  auto Xptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  long total = (long)R * K;
  long ablocks = std::min<long>((total / 8 + 255) / 256, 2048);
  absmax_bf16_kernel<<<ablocks, 256, 0, stream>>>(Xptr, total, amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>());
  // RHT can grow max amplitude by up to sqrt(16)=4x -> use target_max=336 so ue4m3 never clips!
  make_pow2_tscale_kernel<<<1, 1, 0, stream>>>(amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>(), scale_inv.data_ptr<float>(), rht ? 336.0f : 1344.0f);

  auto info = sf_info_for(is_a, R, K);
  auto q = torch::empty({(long)R * K / 2}, x.options().dtype(torch::kUInt8));
  auto sf = torch::zeros({info.bytes}, x.options().dtype(torch::kUInt8));
  long nt = (long)(K / SFVec) * R * (SFVec / 8);
  if (rht) {
    if (sr) quantize_nvfp4_vec16_kernel<true, true><<<(nt + 255) / 256, 256, 0, stream>>>(
        Xptr, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, K, R, scale_inv.data_ptr<float>(), (uint32_t)seed, (uint32_t)rht_seed);
    else quantize_nvfp4_vec16_kernel<false, true><<<(nt + 255) / 256, 256, 0, stream>>>(
        Xptr, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, K, R, scale_inv.data_ptr<float>(), (uint32_t)seed, (uint32_t)rht_seed);
  } else {
    if (sr) quantize_nvfp4_vec16_kernel<true, false><<<(nt + 255) / 256, 256, 0, stream>>>(
        Xptr, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, K, R, scale_inv.data_ptr<float>(), (uint32_t)seed, 0u);
    else quantize_nvfp4_vec16_kernel<false, false><<<(nt + 255) / 256, 256, 0, stream>>>(
        Xptr, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, K, R, scale_inv.data_ptr<float>(), (uint32_t)seed, 0u);
  }
  NVFP4_CUDA_CHECK(cudaGetLastError());
  return {q, sf, scale_inv};
}

static std::vector<torch::Tensor> quantize_nvfp4_2d_weight(torch::Tensor w) {
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kBFloat16 && w.dim() == 2 && w.is_contiguous(),
              "nvfp4_dense: w must be contiguous BF16 [N, K] CUDA");
  const int N = (int)w.size(0), K = (int)w.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 64 == 0, "nvfp4_dense 2D weight requires N%64 and K%64");
  const c10::cuda::CUDAGuard guard(w.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto amax = torch::zeros({1}, w.options().dtype(torch::kFloat32));
  auto nf_flag = torch::zeros({1}, w.options().dtype(torch::kInt32));
  auto scale_inv = torch::empty({2}, w.options().dtype(torch::kFloat32));
  auto Wptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
  long total = (long)N * K;
  long ablocks = std::min<long>((total / 8 + 255) / 256, 2048);
  absmax_bf16_kernel<<<ablocks, 256, 0, stream>>>(Wptr, total, amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>());
  make_pow2_tscale_kernel<<<1, 1, 0, stream>>>(amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>(), scale_inv.data_ptr<float>(), 1344.0f);

  auto info_fwd = sf_info_for(true, N, K);
  auto info_bwd = sf_info_for(true, K, N);
  auto q_fwd = torch::empty({(long)N * K / 2}, w.options().dtype(torch::kUInt8));
  auto sf_fwd = torch::zeros({info_fwd.bytes}, w.options().dtype(torch::kUInt8));
  auto q_bwd = torch::empty({(long)K * N / 2}, w.options().dtype(torch::kUInt8));
  auto sf_bwd = torch::zeros({info_bwd.bytes}, w.options().dtype(torch::kUInt8));
  dim3 grid(N / 16, K / 16);
  quantize_nvfp4_2d_weight_kernel<<<grid, 256, 0, stream>>>(
      Wptr, q_fwd.data_ptr<uint8_t>(), sf_fwd.data_ptr<uint8_t>(), info_fwd.f,
      q_bwd.data_ptr<uint8_t>(), sf_bwd.data_ptr<uint8_t>(), info_bwd.f,
      N, K, scale_inv.data_ptr<float>());
  NVFP4_CUDA_CHECK(cudaGetLastError());
  return {q_fwd, sf_fwd, scale_inv, q_bwd, sf_bwd, scale_inv};
}

// Coalesced fused transpose + vec16 NVFP4 quantization: X [R, C] bf16 -> q [C, R/2] uint8 + swizzled sf [C, R/16].
// Eliminates `.t().contiguous()` DRAM round-trip for NVFP4 dW = dY^T @ X!
template <bool SR>
__global__ void quantize_nvfp4_t_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ sf,
    SfAffine affine,
    int R, int C,
    const float* __restrict__ scale_inv,
    uint32_t seed
) {
  const int r0 = (int)blockIdx.x * 16;
  const int c0 = (int)blockIdx.y * 16;
  const int tid = (int)threadIdx.x;  // 0..255
  const int tr = tid >> 4;           // 0..15
  const int tc = tid & 15;           // 0..15
  const float tscale = scale_inv[0];

  __shared__ float sVal[16][17];
  sVal[tr][tc] = __bfloat162float(X[(long)(r0 + tr) * C + (c0 + tc)]) * tscale;
  __syncthreads();

  // Half-warp (16 consecutive lanes) owns one output row (c0 + col) and all 16 elements along R (r0 + 0..15)
  const int col = tid >> 4;
  const int row = tid & 15;
  const float val = sVal[row][col];
  float amax = fabsf(val);
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float scale = ue4m3_ceil(amax / 6.f);
  const float inv = scale > 0.f ? 1.f / scale : 0.f;
  const uint64_t gidx = (uint64_t)(c0 + col) * R + (r0 + row);
  const uint8_t code = SR ? e2m1_encode_sr(val * inv, hash_uniform(gidx, seed))
                          : e2m1_encode_rn(val * inv);
  uint32_t c0b = code;
  uint32_t c1b = __shfl_xor_sync(0xffffffffu, c0b, 1);
  uint32_t byte0 = c0b | (c1b << 4);
  uint32_t byte1 = __shfl_xor_sync(0xffffffffu, byte0, 2);
  uint32_t pair0 = byte0 | (byte1 << 8);
  uint32_t pair1 = __shfl_xor_sync(0xffffffffu, pair0, 4);
  if ((row & 7) == 0) {
    uint32_t word = pair0 | (pair1 << 16);
    *reinterpret_cast<uint32_t*>(q + ((long)(c0 + col) * R + (r0 + row)) / 2) = word;
  }
  if (row == 0) {
    sf[sf_affine_off(affine, c0 + col, r0 / 16)] = (uint8_t)cutlass::float_ue4m3_t(scale).storage;
  }
}

static std::vector<torch::Tensor> quantize_nvfp4_t(
    torch::Tensor x, bool is_a, bool sr, int64_t seed
) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "nvfp4_dense: x must be contiguous BF16 [R, C] CUDA");
  const int R = (int)x.size(0), C = (int)x.size(1);
  TORCH_CHECK(R % 64 == 0 && C % 16 == 0, "nvfp4_dense quantize_nvfp4_t requires R%64 and C%16");
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto amax = torch::zeros({1}, x.options().dtype(torch::kFloat32));
  auto nf_flag = torch::zeros({1}, x.options().dtype(torch::kInt32));
  auto scale_inv = torch::empty({2}, x.options().dtype(torch::kFloat32));
  auto Xptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  long total = (long)R * C;
  long ablocks = std::min<long>((total / 8 + 255) / 256, 2048);
  absmax_bf16_kernel<<<ablocks, 256, 0, stream>>>(Xptr, total, amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>());
  make_pow2_tscale_kernel<<<1, 1, 0, stream>>>(amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>(), scale_inv.data_ptr<float>(), 1344.0f);

  auto info = sf_info_for(is_a, C, R);
  auto q = torch::empty({(long)C * R / 2}, x.options().dtype(torch::kUInt8));
  auto sf = torch::zeros({info.bytes}, x.options().dtype(torch::kUInt8));
  dim3 grid(R / 16, C / 16);
  if (sr) {
    quantize_nvfp4_t_kernel<true><<<grid, 256, 0, stream>>>(
        Xptr, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, R, C, scale_inv.data_ptr<float>(), (uint32_t)seed);
  } else {
    quantize_nvfp4_t_kernel<false><<<grid, 256, 0, stream>>>(
        Xptr, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), info.f, R, C, scale_inv.data_ptr<float>(), 0u);
  }
  NVFP4_CUDA_CHECK(cudaGetLastError());
  return {q, sf, scale_inv};
}

template <class Gemm>
static void run_nvfp4_in_template(
    int m, int n, int k,
    uint8_t const* Aq, uint8_t const* Asf,
    uint8_t const* Bq, uint8_t const* Bsf,
    __nv_bfloat16* D, float const* alpha_dev,
    cudaStream_t stream, torch::Device dev
) {
  using Main = typename Gemm::GemmKernel::CollectiveMainloop;
  using Cfg  = typename Main::Sm1xxBlkScaledConfig;
  auto shape = make_shape(m, n, k, 1);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {m, k, 1});
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {n, k, 1});
  auto sD = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {m, n, 1});
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {m, n, 1});
  auto lSFA = Cfg::tile_atom_to_shape_SFA(shape);
  auto lSFB = Cfg::tile_atom_to_shape_SFB(shape);

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {reinterpret_cast<cutlass::float_e2m1_t const*>(Aq), sA,
       reinterpret_cast<cutlass::float_e2m1_t const*>(Bq), sB,
       reinterpret_cast<SFType const*>(Asf), lSFA,
       reinterpret_cast<SFType const*>(Bsf), lSFB},
      {{1.0f, 0.0f}, nullptr, sC, reinterpret_cast<ElemBf16*>(D), sD}
  };
  args.epilogue.thread.alpha_ptr = alpha_dev;
  using RO = decltype(args.scheduler.raster_order);
  args.scheduler.raster_order = RO::AlongM;
  args.scheduler.max_swizzle_size = 8;

  Gemm gemm;
  size_t ws = Gemm::get_workspace_size(args);
  torch::Tensor workspace;
  uint8_t* ws_ptr = nullptr;
  if (ws > 0) {
    workspace = torch::empty({(long)ws}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    ws_ptr = workspace.data_ptr<uint8_t>();
  }
  NVFP4_CUTLASS_CHECK(gemm.can_implement(args), "can_implement");
  NVFP4_CUTLASS_CHECK(gemm.initialize(args, ws_ptr, stream), "initialize");
  NVFP4_CUTLASS_CHECK(gemm.run(stream), "run");
}

// D torch [N, M] bf16 = (sa[1]*sb[1]) * (Bq * SFB) @ (Aq * SFA)^T
// Aq: [M, K/2] row-major (weight), Bq: [N, K/2] row-major (activations)
static torch::Tensor nvfp4_gemm(
    torch::Tensor Aq, torch::Tensor Asf, torch::Tensor Asc,
    torch::Tensor Bq, torch::Tensor Bsf, torch::Tensor Bsc,
    int64_t M, int64_t N, int64_t K
) {
  TORCH_CHECK(K % 64 == 0 && M % 8 == 0, "nvfp4_dense: K%64 and M%8 required");
  const c10::cuda::CUDAGuard guard(Aq.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty({N, M}, torch::TensorOptions().dtype(torch::kBFloat16).device(Aq.device()));
  auto alpha_dev = torch::empty({1}, torch::TensorOptions().dtype(torch::kFloat32).device(Aq.device()));
  mul_two_alphas_kernel<<<1, 1, 0, stream>>>(Asc.data_ptr<float>(), Bsc.data_ptr<float>(), alpha_dev.data_ptr<float>());
  run_nvfp4_in_template<Gemm128>(
      (int)M, (int)N, (int)K,
      Aq.data_ptr<uint8_t>(), Asf.data_ptr<uint8_t>(),
      Bq.data_ptr<uint8_t>(), Bsf.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      alpha_dev.data_ptr<float>(), stream, Aq.device());
  return out;
}

}  // namespace nvfp4_dense

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_nvfp4", &nvfp4_dense::quantize_nvfp4);
  m.def("quantize_nvfp4_2d_weight", &nvfp4_dense::quantize_nvfp4_2d_weight);
  m.def("quantize_nvfp4_t", &nvfp4_dense::quantize_nvfp4_t);
  m.def("nvfp4_gemm", &nvfp4_dense::nvfp4_gemm);
}
