// SM121 grouped NVFP4 (e2m1 x e2m1, vec16 ue4m3) x TERNARY-2BIT GEMM with weights expanded in registers.
// v2: zero-spill QOUT (per-i warp reduction), zero-spill fused dn_dgrad+join+SR-quantize,
//     optional FP8 saved h (1 B/elem), device-side dynamic pow2 tscale (zero host sync, no gradient underflow).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int BM = 64;
constexpr int BK = 128;
constexpr int STAGES = 3;  // 3 * 12.5 KB = 37.5 KB -> 2 CTAs/SM on SM121 100 KB smem!

constexpr int A_STAGE_BYTES = BM * (BK / 2);   // 4096 B
constexpr int S_STAGE_BYTES = BM * (BK / 16);  // 512 B
__host__ __device__ constexpr int b_stage_bytes(int nw) { return 32 * nw * 32; }
__host__ __device__ constexpr int stage_bytes(int nw) { return A_STAGE_BYTES + b_stage_bytes(nw) + S_STAGE_BYTES; }
__host__ __device__ constexpr int smem_bytes(int nw) {
  int pipe = STAGES * stage_bytes(nw);
  return pipe > 32768 ? pipe : 32768;
}
__host__ __device__ constexpr int join_smem_bytes(int r_dim, bool with_wgrad) {
  // sDnA (8*R*32*2) + sUpB (8*R*32*2) + sW16 (8*16*32*2 if wgrad) + red (4*16*R*4)
  // For R=32, wgrad=false: 16384 + 16384 + 8192 = 40960 B <= 48 KB (2 CTAs/SM!)
  // For R=32, wgrad=true:  16384 + 16384 + 8192 + 8192 = 49152 B = 48 KB!
  int epi = 2 * 8 * r_dim * 32 * 2 + (with_wgrad ? 8 * 16 * 32 * 2 : 0) + 4 * 16 * r_dim * 4;
  int pipe = STAGES * stage_bytes(8);
  return epi > pipe ? epi : pipe;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_nvfp4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1,
                                          uint32_t sfa) {
  const uint32_t sfb = 0x38383838u;  // four ue4m3 1.0f bytes
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

__device__ __forceinline__ void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t codes8_to_e2m1(uint32_t c16) {
  uint32_t x = (c16 & 0x00FFu) | ((c16 & 0xFF00u) << 8);
  x = (x & 0x000F000Fu) | ((x & 0x00F000F0u) << 4);
  x = (x & 0x03030303u) | ((x & 0x0C0C0C0Cu) << 2);
  uint32_t b0 = x & 0x11111111u;
  uint32_t b1 = (x >> 1) & 0x11111111u;
  return ((b0 | b1) << 1) | (b1 << 3);
}

__device__ __forceinline__ void expand_fwd_e2m1(uint32_t wa, uint32_t wb, uint32_t* out) {
  uint32_t p02 = __byte_perm(wa, wb, 0x6240u);
  uint32_t p13 = __byte_perm(wa, wb, 0x7351u);
  out[0] = codes8_to_e2m1(p02 & 0xFFFFu);
  out[2] = codes8_to_e2m1(p02 >> 16);
  out[1] = codes8_to_e2m1(p13 & 0xFFFFu);
  out[3] = codes8_to_e2m1(p13 >> 16);
}

__device__ __forceinline__ void expand_t_e2m1(uint32_t wx, uint32_t wy, uint32_t* out) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a = (wx >> (2 * j)) & 0x03030303u;
    a = (a | (a >> 4)) & 0x00330033u;
    a = (a | (a >> 8)) & 0x00003333u;
    uint32_t b = (wy >> (2 * j)) & 0x03030303u;
    b = (b | (b >> 4)) & 0x00330033u;
    b = (b | (b >> 8)) & 0x00003333u;
    uint32_t x = a | (b << 16);
    uint32_t b0 = x & 0x11111111u;
    uint32_t b1 = (x >> 1) & 0x11111111u;
    out[j] = ((b0 | b1) << 1) | (b1 << 3);
  }
}

__device__ __forceinline__ void record_telemetry_warp(
    unsigned long long* stats, bool scale_sat, int code_sat_elems, bool nonfinite, bool m_sat
) {
  if (stats == nullptr) return;
  unsigned int m_ss = __ballot_sync(0xffffffffu, scale_sat);
  unsigned int m_nf = __ballot_sync(0xffffffffu, nonfinite);
  unsigned int m_ms = __ballot_sync(0xffffffffu, m_sat);
  int cs = code_sat_elems;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
  if ((threadIdx.x & 31) == 0) {
    if (m_ss) atomicAdd(&stats[0], static_cast<unsigned long long>(__popc(m_ss)));
    if (cs > 0) atomicAdd(&stats[1], static_cast<unsigned long long>(cs));
    if (m_nf) atomicAdd(&stats[2], static_cast<unsigned long long>(__popc(m_nf)));
    if (m_ms) atomicAdd(&stats[3], static_cast<unsigned long long>(__popc(m_ms)));
  }
}

__device__ __forceinline__ uint8_t ue4m3_encode_ceil(float v, float& decoded, bool& scale_sat) {
  if (!isfinite(v)) { decoded = 0.f; return 0; }
  if (!(v > 0.f)) { decoded = 0.f; return 0; }
  if (v > 448.f) { scale_sat = true; decoded = 448.f; return 0x7Eu; }
  if (v == 448.f) { decoded = 448.f; return 0x7Eu; }
  __nv_fp8_e4m3 s = __nv_fp8_e4m3(v);
  float d = float(s);
  uint8_t st = s.__x;
  if (d < v && st < 0x7Eu) {
    st += 1;
    __nv_fp8_e4m3 s2;
    s2.__x = st;
    d = float(s2);
  }
  if (!(d >= v)) { scale_sat = true; st = 0x7Eu; d = 448.f; }
  decoded = d;
  return st;
}

__device__ __forceinline__ uint8_t e2m1_encode_rn(float x, int& code_sat_elems) {
  uint8_t s = (x < 0.f) ? 8u : 0u;
  float a = fabsf(x);
  if (a > 6.0f) code_sat_elems += 1;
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
  uint32_t x = static_cast<uint32_t>(idx) ^ (static_cast<uint32_t>(idx >> 32) * 0x85EBCA6Bu);
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  x += seed * 0x9E3779B9u + 0x7F4A7C15u;
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint8_t e2m1_encode_sr(float x, float u, int& code_sat_elems) {
  uint8_t s = (x < 0.f) ? 8u : 0u;
  float ax = fabsf(x);
  if (ax > 6.0f) code_sat_elems += 1;
  float a = fminf(ax, 6.f);
  int lo = 0;
  float lower = 0.f, width = 0.5f;
  if (a >= 0.5f) { lo = 1; lower = 0.5f; }
  if (a >= 1.0f) { lo = 2; lower = 1.0f; }
  if (a >= 1.5f) { lo = 3; lower = 1.5f; }
  if (a >= 2.0f) { lo = 4; lower = 2.0f; width = 1.0f; }
  if (a >= 3.0f) { lo = 5; lower = 3.0f; }
  if (a >= 4.0f) { lo = 6; lower = 4.0f; width = 2.0f; }
  if (a >= 6.0f) return s | 7u;
  float p = (a - lower) / width;
  return s | static_cast<uint8_t>((u < p) ? (lo + 1) : lo);
}

// ---- Device-side pow2 tscale (zero host-device sync, NaN/Inf-propagating) ----
__global__ void absmax_bf16_tscale_kernel(
    const __nv_bfloat16* __restrict__ X, int64_t n,
    float* __restrict__ out, int32_t* __restrict__ nf_flag
) {
  float m = 0.f;
  bool bad = false;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 8;
  for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8; i < n; i += stride) {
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

__global__ void make_pow2_tscale_pair_kernel(
    const float* __restrict__ amax, const int32_t* __restrict__ nf_flag,
    float* __restrict__ scale_inv, unsigned long long* __restrict__ stats
) {
  double m = static_cast<double>(amax[0]);
  if (nf_flag[0] != 0 || !isfinite(m)) {
    scale_inv[0] = NAN;
    scale_inv[1] = NAN;
    if (stats != nullptr) atomicAdd(&stats[2], 1ULL);
    return;
  }
  // Aim amax*tscale <= 1344 (half of 6*448=2688, safely inside ue4m3 normal range [2^-6, 448]).
  int e = (m > 0.0) ? max(-126, min(126, static_cast<int>(floor(log2(1344.0) - log2(m))))) : 0;
  float sc = ldexpf(1.0f, e);
  scale_inv[0] = sc;
  scale_inv[1] = static_cast<float>(1.0 / static_cast<double>(sc));
}

__device__ __forceinline__ uint8_t ue8m0_encode_ceil(float x, float& out_scale, float& out_inv, bool& m_sat) {
  if (!isfinite(x) || !(x > 0.f)) { out_scale = 0.f; out_inv = 0.f; return 0u; }
  uint32_t bits = __float_as_uint(x);
  uint32_t ceil_bits = (bits + 0x007FFFFFu) & 0x7F800000u;
  int exp_b = static_cast<int>(ceil_bits >> 23);
  if (exp_b < 1) exp_b = 1;
  if (exp_b > 254) { m_sat = true; exp_b = 254; }
  out_scale = __uint_as_float(static_cast<uint32_t>(exp_b) << 23);
  out_inv = __uint_as_float(static_cast<uint32_t>(254 - exp_b) << 23);
  return static_cast<uint8_t>(exp_b);
}

__device__ __forceinline__ float ue8m0_decode(uint8_t b) {
  return (b == 0u) ? 0.f : __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// ---- Standalone linear NVFP4 quantizer (bf16 [rows_in, K] -> q [rows_out, K/2] + sf [rows_out, K/16]) ----
// Optional rows_tok [rows_out] int32 gathers directly from X[rows_tok[r], :] (eliminates dispatch buffer!).
template <bool SR>
__global__ void quantize_nvfp4_linear_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ rows_tok,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ sf,
    int64_t rows, int K,
    float* __restrict__ tscale_pair,
    float fixed_tscale,
    uint32_t seed,
    unsigned long long* __restrict__ stats
) {
  const float tscale = (tscale_pair != nullptr) ? tscale_pair[0] : fixed_tscale;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t grp = tid >> 1;
  const int sub = static_cast<int>(tid & 1);
  const int groups_per_row = K >> 4;
  const int64_t total_groups = rows * groups_per_row;
  bool scale_sat = false, nonfinite = false;
  int code_sat_elems = 0;
  if (grp < total_groups) {
    const int64_t r = grp / groups_per_row;
    const int gk = static_cast<int>(grp - r * groups_per_row);
    const int64_t src_r = (rows_tok != nullptr) ? static_cast<int64_t>(rows_tok[r]) : r;
    const int64_t src_base = src_r * K + gk * 16 + sub * 8;
    const int64_t dst_base = r * K + gk * 16 + sub * 8;

    const float4 x4 = *reinterpret_cast<const float4*>(X + src_base);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x4);
    float v[8];
    float amax = 0.f;
    if (!isfinite(tscale)) nonfinite = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float raw = __bfloat162float(xb[i]);
      float a = raw * tscale;
      v[i] = a;
      if (!isfinite(raw) || !isfinite(a)) nonfinite = true;
      else amax = fmaxf(amax, fabsf(a));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float scale;
    uint8_t sbyte = ue4m3_encode_ceil(amax * (1.0f / 6.0f), scale, scale_sat);
    if (sub != 0) scale_sat = false;  // count once per 16-elem scale block
    float inv = (scale > 0.f) ? (1.0f / scale) : 0.f;
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint8_t code = SR ? e2m1_encode_sr(v[i] * inv, hash_uniform(static_cast<uint64_t>(dst_base + i), seed), code_sat_elems)
                        : e2m1_encode_rn(v[i] * inv, code_sat_elems);
      packed |= static_cast<uint32_t>(code) << (4 * i);
    }
    *reinterpret_cast<uint32_t*>(q + (dst_base >> 1)) = packed;
    if (sub == 0) sf[grp] = sbyte;
  }
  bool warp_nf = __any_sync(0xffffffffu, nonfinite);
  if (warp_nf && (threadIdx.x & 31) == 0 && tscale_pair != nullptr) {
    tscale_pair[1] = NAN;
  }
  record_telemetry_warp(stats, scale_sat, code_sat_elems, nonfinite, false);
}

struct Params {
  const uint8_t* xq;
  const uint8_t* xs;
  const uint8_t* wt;
  const int64_t* active;
  const int64_t* offsets;
  const int64_t* counts;
  const int64_t* tile_ends;
  const float* alpha;
  const float* tscale_pair;  // optional device [2] = {tscale, 1/tscale}; multiplies alpha by tscale_pair[1]
  float scalar_alpha;
  const __nv_bfloat16* u;
  const __nv_bfloat16* b;
  float lora_scale;
  __nv_bfloat16* y;
  int64_t rows_total;
  int N, K, A;
  int bank_ns;
  int64_t bank_expert_bytes;
  uint8_t* hq;
  uint8_t* hs;
  uint8_t* mq;
  uint8_t* ms;
  const __nv_bfloat16* fa;
  float* coord_part;
  int write_h;       // 0=none, 1=bf16 h to p.y, 2=fp8 m_pos to (p.mq, p.ms)
  int coord_atomic;  // 0=write [ntile, rows, R], 1=L2 atomicAdd into [rows, R]
  // Fused backward join params
  const __nv_bfloat16* h_saved;
  const uint8_t* m_saved_q;
  const uint8_t* m_saved_s;
  const __nv_bfloat16* dzd;
  const __nv_bfloat16* dn_A;
  const __nv_bfloat16* zu;
  const __nv_bfloat16* up_B;
  float* dc_grad;
  float* db_grad;
  float dp_tscale;
  uint32_t sr_seed;
  unsigned long long* stats;
  float* out_tscale_pair;  // optional device [2]; index 1 poisoned with NAN on any nonfinite
};

template <bool LORA, bool TRANS, bool QOUT, int R_DIM, int NW>
__global__ void __launch_bounds__(NW * 32, 2) t2_nvfp4_grouped_kernel(Params p) {
  constexpr int WARPS = NW;
  constexpr int THREADS = NW * 32;
  constexpr int BN = NW * 32;
  constexpr int B_STAGE_BYTES = b_stage_bytes(NW);
  constexpr int STAGE_BYTES = stage_bytes(NW);
  constexpr int R_CHUNKS = R_DIM / 16;
  static_assert(!QOUT || NW == 8, "QOUT requires NW == 8");

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane & 3;
  const int nf = lane >> 2;

  const int n_ntiles = p.N / BN;
  const int ntile = static_cast<int>(blockIdx.x % n_ntiles);
  const int gtile = static_cast<int>(blockIdx.x / n_ntiles);

  const int total_tiles = static_cast<int>(p.tile_ends[p.A - 1]);
  if (gtile >= total_tiles) return;
  int lo = 0, hi = p.A;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (gtile < p.tile_ends[mid]) hi = mid; else lo = mid + 1;
  }
  const int a = lo;
  const int prev_end = a > 0 ? static_cast<int>(p.tile_ends[a - 1]) : 0;
  const int mt = gtile - prev_end;
  const int64_t e = p.active[a];
  const int64_t off = p.offsets[a];
  const int cnt = static_cast<int>(p.counts[a]);
  const int row0 = mt * BM;
  const int kstages = p.K / BK;
  const int k_bytes = p.K >> 1;
  const int k_sfs = p.K >> 4;

  auto load_stage = [&](int st, int slot) {
    uint8_t* sA = smem + slot * STAGE_BYTES;
    uint8_t* sB = sA + A_STAGE_BYTES;
    uint8_t* sS = sB + B_STAGE_BYTES;
#pragma unroll
    for (int idx = tid; idx < 256; idx += THREADS) {
      const int r = idx >> 2;
      const int c = idx & 3;
      int64_t grow = off + row0 + r;
      if (grow >= p.rows_total) grow = p.rows_total - 1;
      cp_async16(sA + r * 64 + ((c ^ (r & 3)) * 16), p.xq + grow * k_bytes + st * 64 + c * 16);
    }
    const uint8_t* bank = p.wt + e * p.bank_expert_bytes;
#pragma unroll
    for (int idx = tid; idx < B_STAGE_BYTES / 16; idx += THREADS) {
      if constexpr (!TRANS) {
        constexpr int CPR = BN / 16;
        const int r = idx / CPR;
        const int c = idx % CPR;
        const uint8_t* src = bank + static_cast<int64_t>(st * 32 + r) * p.bank_ns + ntile * BN + c * 16;
        cp_async16(sB + r * BN + ((c ^ ((r & 3) << 1)) * 16), src);
      } else {
        const int r = idx >> 3;
        const int c = idx & 7;
        const uint8_t* src = bank + static_cast<int64_t>(ntile * (BN / 4) + r) * p.bank_ns + st * BK + c * 16;
        cp_async16(sB + r * 128 + ((c ^ (r & 7)) * 16), src);
      }
    }
    if (tid < BM) {
      int64_t grow = off + row0 + tid;
      if (grow >= p.rows_total) grow = p.rows_total - 1;
      cp_async8(sS + tid * 8, p.xs + grow * k_sfs + st * 8);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < kstages) load_stage(s, s);
    cp_async_commit();
  }

  for (int st = 0; st < kstages; ++st) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nxt = st + STAGES - 1;
      if (nxt < kstages) load_stage(nxt, nxt % STAGES);
      cp_async_commit();
    }
    const int slot = st % STAGES;
    const uint8_t* sA = smem + slot * STAGE_BYTES;
    const uint8_t* sB = sA + A_STAGE_BYTES;
    const uint32_t* sS = reinterpret_cast<const uint32_t*>(sB + B_STAGE_BYTES);

    uint32_t sfa[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int srow = i * 16 + (lane & 1) * 8 + nf;
      sfa[i][0] = sS[srow * 2 + 0];
      sfa[i][1] = sS[srow * 2 + 1];
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t bf[4][2];
      if constexpr (!TRANS) {
        const int word = warp * 8 + nf;
        const int r0 = ks * 16 + 2 * q;
        const int r1 = r0 + 8;
        const uint32_t w0a = *reinterpret_cast<const uint32_t*>(
            sB + r0 * BN + ((((word >> 2) ^ ((r0 & 3) << 1))) * 16) + (word & 3) * 4);
        const uint32_t w0b = *reinterpret_cast<const uint32_t*>(
            sB + (r0 + 1) * BN + ((((word >> 2) ^ (((r0 + 1) & 3) << 1))) * 16) + (word & 3) * 4);
        const uint32_t w1a = *reinterpret_cast<const uint32_t*>(
            sB + r1 * BN + ((((word >> 2) ^ ((r1 & 3) << 1))) * 16) + (word & 3) * 4);
        const uint32_t w1b = *reinterpret_cast<const uint32_t*>(
            sB + (r1 + 1) * BN + ((((word >> 2) ^ (((r1 + 1) & 3) << 1))) * 16) + (word & 3) * 4);
        uint32_t t0[4], t1[4];
        expand_fwd_e2m1(w0a, w0b, t0);
        expand_fwd_e2m1(w1a, w1b, t1);
#pragma unroll
        for (int j = 0; j < 4; ++j) { bf[j][0] = t0[j]; bf[j][1] = t1[j]; }
      } else {
        const int r = warp * 8 + nf;
        const int c0 = ks * 4 + (q >> 1);
        const int c1 = c0 + 2;
        const int sub = (q & 1) * 8;
        const uint2 w0 = *reinterpret_cast<const uint2*>(sB + r * 128 + ((c0 ^ (r & 7)) * 16) + sub);
        const uint2 w1 = *reinterpret_cast<const uint2*>(sB + r * 128 + ((c1 ^ (r & 7)) * 16) + sub);
        uint32_t t0[4], t1[4];
        expand_t_e2m1(w0.x, w0.y, t0);
        expand_t_e2m1(w1.x, w1.y, t1);
#pragma unroll
        for (int j = 0; j < 4; ++j) { bf[j][0] = t0[j]; bf[j][1] = t1[j]; }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t af[4];
        const int r = i * 16 + (lane & 15);
        const int chunk = ks * 2 + (lane >> 4);
        ldmatrix_x4(af[0], af[1], af[2], af[3], sA + r * 64 + ((chunk ^ (r & 3)) * 16));
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_nvfp4(acc[i][j], af, bf[j][0], bf[j][1], sfa[i][ks]);
      }
    }
  }
  cp_async_wait<0>();

  // ---- Zero-spill Epilogue ----
  // Load LoRA B AFTER mainloop so mainloop uses zero extra registers!
  const int cg = ntile * WARPS + warp;
  const int colbase = cg * 32 + 8 * q;
  const float ts_inv = (p.tscale_pair != nullptr) ? p.tscale_pair[1] : 1.0f;
  const float al = (p.alpha != nullptr ? p.alpha[e] : 1.f) * p.scalar_alpha * ts_inv;

  uint32_t bl[R_CHUNKS][4][2];
  if constexpr (LORA) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t col = static_cast<int64_t>(cg) * 32 + 4 * nf + j;
      const uint32_t* bp = reinterpret_cast<const uint32_t*>(p.b + (e * p.N + col) * R_DIM);
#pragma unroll
      for (int rc = 0; rc < R_CHUNKS; ++rc) {
        bl[rc][j][0] = bp[rc * 8 + q];
        bl[rc][j][1] = bp[rc * 8 + q + 4];
      }
    }
  }

  // For QOUT: preload fa [E, R, N] into smem (pipeline buffers are free!) to avoid holding 16 regs across i!
  // Layout: sFA[warp][R_DIM][32] bf16? Wait: 8*32*32*2 = 16 KB, leaving 34 KB for red[4][16][32] (8 KB)!
  __nv_bfloat16* sFA = reinterpret_cast<__nv_bfloat16*>(smem);
  float* red = reinterpret_cast<float*>(smem + 8 * R_DIM * 32 * 2);  // offset 16 KB (for R=32), 4*16*32*4 = 8 KB!
  if constexpr (QOUT) {
    __syncthreads();
    const int wcol0 = cg * 32;
    for (int r = 0; r < R_DIM; ++r) {
      sFA[(warp * R_DIM + r) * 32 + lane] = p.fa[(e * R_DIM + r) * p.N + wcol0 + lane];
    }
    __syncwarp();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float lora[4][4];
    if constexpr (LORA) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) lora[j][v] = 0.f;
      int64_t r0 = off + row0 + i * 16 + nf;
      int64_t r1 = r0 + 8;
      if (r0 >= p.rows_total) r0 = p.rows_total - 1;
      if (r1 >= p.rows_total) r1 = p.rows_total - 1;
      const uint32_t* u0 = reinterpret_cast<const uint32_t*>(p.u + r0 * R_DIM);
      const uint32_t* u1 = reinterpret_cast<const uint32_t*>(p.u + r1 * R_DIM);
#pragma unroll
      for (int rc = 0; rc < R_CHUNKS; ++rc) {
        const uint32_t l0 = u0[rc * 8 + q], l1 = u1[rc * 8 + q];
        const uint32_t l2 = u0[rc * 8 + q + 4], l3 = u1[rc * 8 + q + 4];
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(lora[j], l0, l1, l2, l3, bl[rc][j][0], bl[rc][j][1]);
      }
    }

    float hv[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int lr = row0 + i * 16 + nf + h * 8;
      const bool valid = lr < cnt;
      float v[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = acc[i][j][2 * h] * al;
        v[4 + j] = acc[i][j][2 * h + 1] * al;
        if constexpr (LORA) {
          v[j] = fmaf(p.lora_scale, lora[j][2 * h], v[j]);
          v[4 + j] = fmaf(p.lora_scale, lora[j][2 * h + 1], v[4 + j]);
        }
      }
      __align__(16) __nv_bfloat162 o[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) o[t] = __floats2bfloat162_rn(v[2 * t], v[2 * t + 1]);

      if constexpr (!QOUT) {
        if (valid) *reinterpret_cast<uint4*>(p.y + (off + lr) * p.N + colbase) = *reinterpret_cast<uint4*>(o);
      } else {
        __align__(16) __nv_bfloat162 ho[4];
        float mv[8];
        float amax_m = 0.f;
        bool nf_local = false;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float2 f = __bfloat1622float2(o[t]);
          const bool bad0 = !isfinite(f.x);
          const bool bad1 = !isfinite(f.y);
          if (bad0 || bad1) nf_local = true;
          const float a0 = bad0 ? NAN : fmaxf(f.x, 0.f);
          const float a1 = bad1 ? NAN : fmaxf(f.y, 0.f);
          mv[2 * t] = a0;
          mv[2 * t + 1] = a1;
          if (!bad0) amax_m = fmaxf(amax_m, a0);
          if (!bad1) amax_m = fmaxf(amax_m, a1);
          const float h0 = a0 * a0;
          const float h1 = a1 * a1;
          if (!isfinite(h0) || !isfinite(h1)) nf_local = true;
          ho[t] = __floats2bfloat162_rn(h0, h1);
          const float2 hf = __bfloat1622float2(ho[t]);
          if (!isfinite(hf.x) || !isfinite(hf.y)) nf_local = true;
          hv[h][2 * t] = hf.x;
          hv[h][2 * t + 1] = hf.y;
        }
        if (!valid) nf_local = false;
        amax_m = fmaxf(amax_m, __shfl_xor_sync(0xffffffffu, amax_m, 1));
        bool m_sat = false;
        if (p.write_h == 1) {
          if (valid) *reinterpret_cast<uint4*>(p.y + (off + lr) * p.N + colbase) = *reinterpret_cast<uint4*>(ho);
        } else if (p.write_h == 2) {
          float ms_sc, ms_inv;
          uint8_t ms_byte = ue8m0_encode_ceil(amax_m * (1.0f / 448.0f), ms_sc, ms_inv, m_sat);
          if (!valid || (q & 1) != 0) m_sat = false;
          __align__(8) uint8_t mb[8];
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            mb[t] = __nv_cvt_float_to_fp8(mv[t] * ms_inv, __NV_SATFINITE, __NV_E4M3);
          }
          if (valid) {
            *reinterpret_cast<uint2*>(p.mq + (off + lr) * p.N + colbase) = *reinterpret_cast<const uint2*>(mb);
            if ((q & 1) == 0) p.ms[(off + lr) * (p.N >> 4) + cg * 2 + (q >> 1)] = ms_byte;
          }
        }
        float amax_h = 0.f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (isfinite(hv[h][t])) amax_h = fmaxf(amax_h, fabsf(hv[h][t]));
        }
        amax_h = fmaxf(amax_h, __shfl_xor_sync(0xffffffffu, amax_h, 1));
        float scale;
        bool scale_sat = false;
        int code_sat_elems = 0;
        uint8_t sbyte = ue4m3_encode_ceil(amax_h * (1.0f / 6.0f), scale, scale_sat);
        if (!valid || (q & 1) != 0) scale_sat = false;
        float inv = (scale > 0.f) ? (1.0f / scale) : 0.f;
        uint32_t packed = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          packed |= static_cast<uint32_t>(e2m1_encode_rn(hv[h][t] * inv, code_sat_elems)) << (4 * t);
        }
        if (!valid) code_sat_elems = 0;
        if (valid) {
          *reinterpret_cast<uint32_t*>(p.hq + (off + lr) * (p.N >> 1) + (colbase >> 1)) = packed;
          if ((q & 1) == 0) p.hs[(off + lr) * (p.N >> 4) + cg * 2 + (q >> 1)] = sbyte;
        }
        bool warp_nf = __any_sync(0xffffffffu, nf_local);
        if (warp_nf && (threadIdx.x & 31) == 0 && p.out_tscale_pair != nullptr) {
          p.out_tscale_pair[1] = NAN;
        }
        record_telemetry_warp(p.stats, scale_sat, code_sat_elems, nf_local, m_sat);
      }
    }

    if constexpr (QOUT) {
      // Per-i cacc [R_CHUNKS*2][4] = ONLY 16 floats -> ZERO register spills!
      float cacc[R_CHUNKS * 2][4];
#pragma unroll
      for (int rt = 0; rt < R_CHUNKS * 2; ++rt)
#pragma unroll
        for (int v = 0; v < 4; ++v) cacc[rt][v] = 0.f;

      auto pack = [](float lo_v, float hi_v) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(lo_v, hi_v);
        return *reinterpret_cast<uint32_t*>(&b2);
      };
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2) {
        const int j0 = 2 * s2, j1 = 2 * s2 + 1;
        const uint32_t a0 = pack(hv[0][j0], hv[0][4 + j0]);
        const uint32_t a1 = pack(hv[1][j0], hv[1][4 + j0]);
        const uint32_t a2 = pack(hv[0][j1], hv[0][4 + j1]);
        const uint32_t a3 = pack(hv[1][j1], hv[1][4 + j1]);
#pragma unroll
        for (int rt = 0; rt < R_CHUNKS * 2; ++rt) {
          const __nv_bfloat16* src = sFA + (warp * R_DIM + rt * 8 + nf) * 32 + 8 * q;
          __nv_bfloat162 b0 = __halves2bfloat162(src[j0], src[4 + j0]);
          __nv_bfloat162 b1 = __halves2bfloat162(src[j1], src[4 + j1]);
          mma_bf16(cacc[rt], a0, a1, a2, a3, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
        }
      }
      // 8-warp reduction for this 16-row tile (4 slots * 16 * R_DIM floats = 8 KB)
      const int tile_elems = 16 * R_DIM;
      __syncthreads();
      for (int pass = 0; pass < 2; ++pass) {
        if ((warp >> 2) == pass) {
          float* slot = red + (warp & 3) * tile_elems;
#pragma unroll
          for (int rt = 0; rt < R_CHUNKS * 2; ++rt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int r = nf + hh * 8;
              const int c = rt * 8 + 2 * q;
              float* dst = slot + r * R_DIM + c;
              if (pass == 0) { dst[0] = cacc[rt][2 * hh]; dst[1] = cacc[rt][2 * hh + 1]; }
              else           { dst[0] += cacc[rt][2 * hh]; dst[1] += cacc[rt][2 * hh + 1]; }
            }
        }
        __syncthreads();
      }
      for (int idx = tid; idx < tile_elems; idx += THREADS) {
        const int r = idx / R_DIM;
        if (row0 + i * 16 + r >= cnt) continue;
        const int c = idx % R_DIM;
        const float total = ((red[idx] + red[tile_elems + idx]) + red[2 * tile_elems + idx]) + red[3 * tile_elems + idx];
        if (p.coord_atomic) {
          atomicAdd(&p.coord_part[(off + row0 + i * 16 + r) * R_DIM + c], total);
        } else {
          p.coord_part[(static_cast<int64_t>(ntile) * p.rows_total + off + row0 + i * 16 + r) * R_DIM + c] = total;
        }
      }
    }
  }
}

__global__ void t2_reduce_coords_r_kernel(
    const float* __restrict__ part, __nv_bfloat16* __restrict__ out,
    int64_t rows, int ntiles, int R
) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * R;
  if (idx >= total) return;
  float acc = 0.f;
  for (int t = 0; t < ntiles; ++t) acc += part[t * total + idx];
  out[idx] = __float2bfloat16_rn(acc);
}

// ---- Zero-Spill Fused Backward dn_dgrad + join + SR-NVFP4(dp) (+ optional fused dc/db wgrad) ----
// WITH_WGRAD=false: 128 regs, 2 CTAs/SM, 0 spills!
// WITH_WGRAD=true:  __launch_bounds__(256, 1) -> 255 regs/thread, 0 spills!
template <int R_DIM, bool WITH_WGRAD, bool M_FP8>
__global__ void __launch_bounds__(256, WITH_WGRAD ? 1 : 2) t2_nvfp4_dn_dgrad_join_kernel(Params p) {
  constexpr int WARPS = 8;
  constexpr int THREADS = 256;
  constexpr int BN = 256;
  constexpr int B_STAGE_BYTES = b_stage_bytes(8);
  constexpr int STAGE_BYTES = stage_bytes(8);
  constexpr int R_CHUNKS = R_DIM / 16;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane & 3;
  const int nf = lane >> 2;

  const int n_ntiles = p.N / BN;
  const int ntile = static_cast<int>(blockIdx.x % n_ntiles);
  const int gtile = static_cast<int>(blockIdx.x / n_ntiles);
  const int total_tiles = static_cast<int>(p.tile_ends[p.A - 1]);
  if (gtile >= total_tiles) return;
  int lo = 0, hi = p.A;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (gtile < p.tile_ends[mid]) hi = mid; else lo = mid + 1;
  }
  const int a = lo;
  const int prev_end = a > 0 ? static_cast<int>(p.tile_ends[a - 1]) : 0;
  const int mt = gtile - prev_end;
  const int64_t e = p.active[a];
  const int64_t off = p.offsets[a];
  const int cnt = static_cast<int>(p.counts[a]);
  const int row0 = mt * BM;
  const int kstages = p.K / BK;
  const int k_bytes = p.K >> 1;
  const int k_sfs = p.K >> 4;

  auto load_stage = [&](int st, int slot) {
    uint8_t* sA = smem + slot * STAGE_BYTES;
    uint8_t* sB = sA + A_STAGE_BYTES;
    uint8_t* sS = sB + B_STAGE_BYTES;
    for (int idx = tid; idx < 256; idx += THREADS) {
      const int r = idx >> 2;
      const int c = idx & 3;
      int64_t grow = off + row0 + r;
      if (grow >= p.rows_total) grow = p.rows_total - 1;
      cp_async16(sA + r * 64 + ((c ^ (r & 3)) * 16), p.xq + grow * k_bytes + st * 64 + c * 16);
    }
    const uint8_t* bank = p.wt + e * p.bank_expert_bytes;
    for (int idx = tid; idx < B_STAGE_BYTES / 16; idx += THREADS) {
      const int r = idx >> 3;
      const int c = idx & 7;
      const uint8_t* src = bank + static_cast<int64_t>(ntile * (BN / 4) + r) * p.bank_ns + st * BK + c * 16;
      cp_async16(sB + r * 128 + ((c ^ (r & 7)) * 16), src);
    }
    if (tid < BM) {
      int64_t grow = off + row0 + tid;
      if (grow >= p.rows_total) grow = p.rows_total - 1;
      cp_async8(sS + tid * 8, p.xs + grow * k_sfs + st * 8);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < kstages) load_stage(s, s);
    cp_async_commit();
  }

  for (int st = 0; st < kstages; ++st) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nxt = st + STAGES - 1;
      if (nxt < kstages) load_stage(nxt, nxt % STAGES);
      cp_async_commit();
    }
    const int slot = st % STAGES;
    const uint8_t* sA = smem + slot * STAGE_BYTES;
    const uint8_t* sB = sA + A_STAGE_BYTES;
    const uint32_t* sS = reinterpret_cast<const uint32_t*>(sB + B_STAGE_BYTES);

    uint32_t sfa[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int srow = i * 16 + (lane & 1) * 8 + nf;
      sfa[i][0] = sS[srow * 2 + 0];
      sfa[i][1] = sS[srow * 2 + 1];
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int r = warp * 8 + nf;
      const int c0 = ks * 4 + (q >> 1);
      const int c1 = c0 + 2;
      const int sub = (q & 1) * 8;
      const uint2 w0 = *reinterpret_cast<const uint2*>(sB + r * 128 + ((c0 ^ (r & 7)) * 16) + sub);
      const uint2 w1 = *reinterpret_cast<const uint2*>(sB + r * 128 + ((c1 ^ (r & 7)) * 16) + sub);
      uint32_t t0[4], t1[4];
      expand_t_e2m1(w0.x, w0.y, t0);
      expand_t_e2m1(w1.x, w1.y, t1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t af[4];
        const int ar = i * 16 + (lane & 15);
        const int chunk = ks * 2 + (lane >> 4);
        ldmatrix_x4(af[0], af[1], af[2], af[3], sA + ar * 64 + ((chunk ^ (ar & 3)) * 16));
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_nvfp4(acc[i][j], af, t0[j], t1[j], sfa[i][ks]);
      }
    }
  }
  cp_async_wait<0>();

  // ---- Zero-Spill Fused Join + SR-NVFP4 Epilogue ----
  // smem available = 50 KB (STAGES=4):
  //   sDnA:  [8][R_DIM][32] bf16 = 16 KB (for R=32)
  //   sUpB:  [8][R_DIM][32] bf16 = 16 KB (for R=32)
  //   sW16:  [8][16][32] bf16    = 8 KB (used sequentially for H then DP if WITH_WGRAD, else unused!)
  //   red:   [4][16][R_DIM] fp32 = 8 KB (total = 48 KB <= 50 KB!)
  const int cg = ntile * WARPS + warp;
  const int wcol0 = cg * 32;
  const int colbase = wcol0 + 8 * q;
  const float ts_inv = (p.tscale_pair != nullptr) ? p.tscale_pair[1] : 1.0f;
  const float al = (p.alpha != nullptr ? p.alpha[e] : 1.f) * p.scalar_alpha * ts_inv;
  // Negative dp_tscale sentinel: scale dp dynamically by (-dp_tscale) * tscale_pair[0] (zero host sync, zero underflow!)
  const float dp_ts = (p.dp_tscale < 0.f && p.tscale_pair != nullptr) ? ((-p.dp_tscale) * p.tscale_pair[0]) : p.dp_tscale;

  __syncthreads();
  __nv_bfloat16* sDnA = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* sUpB = sDnA + 8 * R_DIM * 32;
  __nv_bfloat16* sW16 = sUpB + 8 * R_DIM * 32;
  float* red = reinterpret_cast<float*>(sW16 + (WITH_WGRAD ? 8 * 16 * 32 : 0));

  // Coalesced vectorized load of dn_A [E, R, N] and up_B [E, N, R] into smem!
  // Each warp loads 32 cols x R_DIM:
  //   dn_A: row r has 32 consecutive bf16 = 64 B -> 8 threads load 8 B (uint2) each, or 4 threads load uint4!
  {
    const int wcol0_l = wcol0;
    for (int r = 0; r < R_DIM; ++r) {
      sDnA[(warp * R_DIM + r) * 32 + lane] = p.dn_A[(e * R_DIM + r) * p.N + wcol0_l + lane];
    }
    // up_B [E, N, R] has R consecutive bf16 per col -> 1 coalesced row per col!
    // Each lane reads 1 col's 8 bf16? Better: iterate c=0..31, lane<R_DIM reads consecutive addresses!
    // Actually lane=0..R_DIM-1 reads consecutive bf16 addresses -> ALREADY 100% coalesced!
    // Even faster: 4 lanes read 4 cols at once with uint4 (8 bf16 = 16 B) -> only 8 iterations instead of 32!
    if constexpr (R_DIM == 32) {
      const int c_grp = lane >> 2;  // 0..7 (8 cols per iter, 4 iters total!)
      const int r_blk = (lane & 3) * 8;
      for (int ci = 0; ci < 32; ci += 8) {
        const int col = ci + c_grp;
        uint4 v = *reinterpret_cast<const uint4*>(p.up_B + (e * p.N + wcol0_l + col) * 32 + r_blk);
        const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) sUpB[(warp * 32 + r_blk + k) * 32 + col] = bv[k];
      }
    } else {
      for (int c = 0; c < 32; ++c) {
        if (lane < R_DIM) sUpB[(warp * R_DIM + lane) * 32 + c] = p.up_B[(e * p.N + wcol0_l + c) * R_DIM + lane];
      }
    }
  }
  __syncwarp();

  float dc_acc[WITH_WGRAD ? R_CHUNKS : 1][WITH_WGRAD ? 4 : 1][4];
  float db_acc[WITH_WGRAD ? R_CHUNKS : 1][WITH_WGRAD ? 4 : 1][4];
  if constexpr (WITH_WGRAD) {
#pragma unroll
    for (int rc = 0; rc < R_CHUNKS; ++rc)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) { dc_acc[rc][j][v] = 0.f; db_acc[rc][j][v] = 0.f; }
  }

  __nv_bfloat16* wS16 = sW16 + warp * 512;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // 1) dh_adapt = dzd[i] @ dn_A (load cd_b from sDnA on the fly -> saves 16 regs!)
    float dh_ad[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) dh_ad[j][v] = 0.f;
    const int64_t r0 = off + row0 + i * 16 + nf;
    const int64_t r1 = r0 + 8;
    const bool v0_row = (row0 + i * 16 + nf) < cnt;
    const bool v1_row = (row0 + i * 16 + nf + 8) < cnt;
    const uint32_t* z0 = reinterpret_cast<const uint32_t*>(p.dzd + (v0_row ? r0 : (p.rows_total - 1)) * R_DIM);
    const uint32_t* z1 = reinterpret_cast<const uint32_t*>(p.dzd + (v1_row ? r1 : (p.rows_total - 1)) * R_DIM);
#pragma unroll
    for (int rc = 0; rc < R_CHUNKS; ++rc) {
      const uint32_t l0 = v0_row ? z0[rc * 8 + q] : 0u;
      const uint32_t l1 = v1_row ? z1[rc * 8 + q] : 0u;
      const uint32_t l2 = v0_row ? z0[rc * 8 + q + 4] : 0u;
      const uint32_t l3 = v1_row ? z1[rc * 8 + q + 4] : 0u;
      const int k0 = rc * 16 + 2 * q;
      const int k1 = k0 + 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 4 * nf + j;
        __nv_bfloat162 v0 = __halves2bfloat162(sDnA[(warp * R_DIM + k0) * 32 + c], sDnA[(warp * R_DIM + k0 + 1) * 32 + c]);
        __nv_bfloat162 v1 = __halves2bfloat162(sDnA[(warp * R_DIM + k1) * 32 + c], sDnA[(warp * R_DIM + k1 + 1) * 32 + c]);
        mma_bf16(dh_ad[j], l0, l1, l2, l3, *reinterpret_cast<uint32_t*>(&v0), *reinterpret_cast<uint32_t*>(&v1));
      }
    }

    float dpv[2][8];
    // Load either BF16 h_saved (16 B/thread) or FP8 m_pos (8 B/thread, zero sqrtf!)
    __align__(16) __nv_bfloat162 h_rows[2][4];
    __align__(8) uint8_t m_rows[2][8];
    float m_sc2[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int lr = row0 + i * 16 + nf + h * 8;
      const bool valid = lr < cnt;
      if constexpr (M_FP8) {
        if (valid) {
          *reinterpret_cast<uint2*>(m_rows[h]) = *reinterpret_cast<const uint2*>(p.m_saved_q + (off + lr) * p.N + colbase);
          m_sc2[h] = 2.0f * ue8m0_decode(p.m_saved_s[(off + lr) * (p.N >> 4) + cg * 2 + (q >> 1)]);
        } else {
          *reinterpret_cast<uint2*>(m_rows[h]) = make_uint2(0, 0);
          m_sc2[h] = 0.f;
        }
      } else {
        if (valid) *reinterpret_cast<uint4*>(h_rows[h]) = *reinterpret_cast<const uint4*>(p.h_saved + (off + lr) * p.N + colbase);
        else       *reinterpret_cast<uint4*>(h_rows[h]) = make_uint4(0, 0, 0, 0);
        if constexpr (WITH_WGRAD) {
          *reinterpret_cast<uint4*>(wS16 + (nf + h * 8) * 32 + 8 * q) = *reinterpret_cast<uint4*>(h_rows[h]);
        }
      }
    }

    if constexpr (WITH_WGRAD) {
      __syncwarp();
      const int k0_r = 2 * q, k1_r = k0_r + 8;
      const bool vk0a = (row0 + i * 16 + k0_r) < cnt, vk0b = (row0 + i * 16 + k0_r + 1) < cnt;
      const bool vk1a = (row0 + i * 16 + k1_r) < cnt, vk1b = (row0 + i * 16 + k1_r + 1) < cnt;
      const int64_t gr0a = vk0a ? (off + row0 + i * 16 + k0_r) : (p.rows_total - 1);
      const int64_t gr0b = vk0b ? (off + row0 + i * 16 + k0_r + 1) : (p.rows_total - 1);
      const int64_t gr1a = vk1a ? (off + row0 + i * 16 + k1_r) : (p.rows_total - 1);
      const int64_t gr1b = vk1b ? (off + row0 + i * 16 + k1_r + 1) : (p.rows_total - 1);
      uint32_t bh[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = j * 8 + nf;
        __nv_bfloat162 b0 = __halves2bfloat162(wS16[k0_r * 32 + c], wS16[(k0_r + 1) * 32 + c]);
        __nv_bfloat162 b1 = __halves2bfloat162(wS16[k1_r * 32 + c], wS16[(k1_r + 1) * 32 + c]);
        bh[j][0] = *reinterpret_cast<uint32_t*>(&b0);
        bh[j][1] = *reinterpret_cast<uint32_t*>(&b1);
      }
      auto h2 = [](bool va, __nv_bfloat16 a, bool vb, __nv_bfloat16 b) {
        __nv_bfloat162 v = __halves2bfloat162(va ? a : __float2bfloat16(0.f), vb ? b : __float2bfloat16(0.f));
        return *reinterpret_cast<uint32_t*>(&v);
      };
#pragma unroll
      for (int rc = 0; rc < R_CHUNKS; ++rc) {
        const int r_lo = rc * 16 + nf, r_hi = r_lo + 8;
        uint32_t a0 = h2(vk0a, p.dzd[gr0a * R_DIM + r_lo], vk0b, p.dzd[gr0b * R_DIM + r_lo]);
        uint32_t a1 = h2(vk0a, p.dzd[gr0a * R_DIM + r_hi], vk0b, p.dzd[gr0b * R_DIM + r_hi]);
        uint32_t a2 = h2(vk1a, p.dzd[gr1a * R_DIM + r_lo], vk1b, p.dzd[gr1b * R_DIM + r_lo]);
        uint32_t a3 = h2(vk1a, p.dzd[gr1a * R_DIM + r_hi], vk1b, p.dzd[gr1b * R_DIM + r_hi]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(dc_acc[rc][j], a0, a1, a2, a3, bh[j][0], bh[j][1]);
      }
      __syncwarp();
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int lr_local = nf + h * 8;
      const int lr = row0 + i * 16 + lr_local;
      const bool valid = lr < cnt;
      __align__(16) __nv_bfloat162 dpo[4];
      float amax = 0.f;
      bool nf_local = !isfinite(dp_ts) || !isfinite(al);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int ca = 2 * t, cb = 2 * t + 1;
        const float base_a = (ca < 4 ? acc[i][ca][2 * h] : acc[i][ca - 4][2 * h + 1]) * al;
        const float base_b = (cb < 4 ? acc[i][cb][2 * h] : acc[i][cb - 4][2 * h + 1]) * al;
        const float ad_a = __bfloat162float(__float2bfloat16_rn(ca < 4 ? dh_ad[ca][2 * h] : dh_ad[ca - 4][2 * h + 1]));
        const float ad_b = __bfloat162float(__float2bfloat16_rn(cb < 4 ? dh_ad[cb][2 * h] : dh_ad[cb - 4][2 * h + 1]));
        const float dy_a = __bfloat162float(__float2bfloat16_rn(base_a + ad_a));
        const float dy_b = __bfloat162float(__float2bfloat16_rn(base_b + ad_b));
        if constexpr (M_FP8) {
          __nv_fp8_e4m3 fa, fb;
          fa.__x = m_rows[h][2 * t];
          fb.__x = m_rows[h][2 * t + 1];
          dpo[t] = __floats2bfloat162_rn(dy_a * (float(fa) * m_sc2[h]),
                                         dy_b * (float(fb) * m_sc2[h]));
        } else {
          const float2 hf = __bfloat1622float2(h_rows[h][t]);
          const float pa = __bfloat162float(__float2bfloat16_rn(sqrtf(hf.x)));
          const float pb = __bfloat162float(__float2bfloat16_rn(sqrtf(hf.y)));
          dpo[t] = __floats2bfloat162_rn((!isfinite(dy_a) || !isfinite(pa)) ? NAN : ((pa > 0.f) ? (dy_a * (2.f * pa)) : 0.f),
                                         (!isfinite(dy_b) || !isfinite(pb)) ? NAN : ((pb > 0.f) ? (dy_b * (2.f * pb)) : 0.f));
        }
        const float2 dpf = __bfloat1622float2(dpo[t]);
        dpv[h][2 * t] = dpf.x;
        dpv[h][2 * t + 1] = dpf.y;
        const float sa = dpf.x * dp_ts;
        const float sb = dpf.y * dp_ts;
        if (!isfinite(dpf.x) || !isfinite(dpf.y) || !isfinite(sa) || !isfinite(sb)) nf_local = true;
        else amax = fmaxf(amax, fmaxf(fabsf(sa), fabsf(sb)));
      }
      if (!valid) nf_local = false;
      if constexpr (WITH_WGRAD) {
        *reinterpret_cast<uint4*>(wS16 + lr_local * 32 + 8 * q) = *reinterpret_cast<uint4*>(dpo);
      }
      // On-the-fly SR-NVFP4 quantize of dp (scaled by dp_ts so tiny gradients never underflow ue4m3!)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      float scale;
      bool scale_sat = false;
      int code_sat_elems = 0;
      uint8_t sbyte = ue4m3_encode_ceil(amax * (1.0f / 6.0f), scale, scale_sat);
      if (!valid || (q & 1) != 0) scale_sat = false;
      float inv = (scale > 0.f) ? (dp_ts / scale) : 0.f;
      const uint64_t row_base = static_cast<uint64_t>(off + lr) * p.N + colbase;
      uint32_t packed = 0;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        packed |= static_cast<uint32_t>(e2m1_encode_sr(
            dpv[h][t] * inv, hash_uniform(row_base + t, p.sr_seed), code_sat_elems)) << (4 * t);
      }
      if (!valid) code_sat_elems = 0;
      if (valid) {
        *reinterpret_cast<uint32_t*>(p.hq + (off + lr) * (p.N >> 1) + (colbase >> 1)) = packed;
        if ((q & 1) == 0) p.hs[(off + lr) * (p.N >> 4) + cg * 2 + (q >> 1)] = sbyte;
      }
      bool warp_nf = __any_sync(0xffffffffu, nf_local);
      if (warp_nf && (threadIdx.x & 31) == 0 && p.out_tscale_pair != nullptr) {
        p.out_tscale_pair[1] = NAN;
      }
      record_telemetry_warp(p.stats, scale_sat, code_sat_elems, nf_local, false);
    }

    if constexpr (WITH_WGRAD) {
      __syncwarp();
      const int k0_r = 2 * q, k1_r = k0_r + 8;
      const bool vk0a = (row0 + i * 16 + k0_r) < cnt, vk0b = (row0 + i * 16 + k0_r + 1) < cnt;
      const bool vk1a = (row0 + i * 16 + k1_r) < cnt, vk1b = (row0 + i * 16 + k1_r + 1) < cnt;
      const int64_t gr0a = vk0a ? (off + row0 + i * 16 + k0_r) : (p.rows_total - 1);
      const int64_t gr0b = vk0b ? (off + row0 + i * 16 + k0_r + 1) : (p.rows_total - 1);
      const int64_t gr1a = vk1a ? (off + row0 + i * 16 + k1_r) : (p.rows_total - 1);
      const int64_t gr1b = vk1b ? (off + row0 + i * 16 + k1_r + 1) : (p.rows_total - 1);
      uint32_t bdp[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = j * 8 + nf;
        __nv_bfloat162 b0 = __halves2bfloat162(wS16[k0_r * 32 + c], wS16[(k0_r + 1) * 32 + c]);
        __nv_bfloat162 b1 = __halves2bfloat162(wS16[k1_r * 32 + c], wS16[(k1_r + 1) * 32 + c]);
        bdp[j][0] = *reinterpret_cast<uint32_t*>(&b0);
        bdp[j][1] = *reinterpret_cast<uint32_t*>(&b1);
      }
      auto h2 = [](bool va, __nv_bfloat16 a, bool vb, __nv_bfloat16 b) {
        __nv_bfloat162 v = __halves2bfloat162(va ? a : __float2bfloat16(0.f), vb ? b : __float2bfloat16(0.f));
        return *reinterpret_cast<uint32_t*>(&v);
      };
#pragma unroll
      for (int rc = 0; rc < R_CHUNKS; ++rc) {
        const int r_lo = rc * 16 + nf, r_hi = r_lo + 8;
        uint32_t a0 = h2(vk0a, p.zu[gr0a * R_DIM + r_lo], vk0b, p.zu[gr0b * R_DIM + r_lo]);
        uint32_t a1 = h2(vk0a, p.zu[gr0a * R_DIM + r_hi], vk0b, p.zu[gr0b * R_DIM + r_hi]);
        uint32_t a2 = h2(vk1a, p.zu[gr1a * R_DIM + r_lo], vk1b, p.zu[gr1b * R_DIM + r_lo]);
        uint32_t a3 = h2(vk1a, p.zu[gr1a * R_DIM + r_hi], vk1b, p.zu[gr1b * R_DIM + r_hi]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(db_acc[rc][j], a0, a1, a2, a3, bdp[j][0], bdp[j][1]);
      }
    }

    // Per-i dzu_acc [R_CHUNKS*2][4] = ONLY 16 floats!
    float dzu_acc[R_CHUNKS * 2][4];
#pragma unroll
    for (int rt = 0; rt < R_CHUNKS * 2; ++rt)
#pragma unroll
      for (int v = 0; v < 4; ++v) dzu_acc[rt][v] = 0.f;

    auto pack = [](float lo_v, float hi_v) {
      __nv_bfloat162 b2 = __floats2bfloat162_rn(lo_v, hi_v);
      return *reinterpret_cast<uint32_t*>(&b2);
    };
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const int j0 = 2 * s2, j1 = 2 * s2 + 1;
      const uint32_t a0 = pack(dpv[0][j0], dpv[0][4 + j0]);
      const uint32_t a1 = pack(dpv[1][j0], dpv[1][4 + j0]);
      const uint32_t a2 = pack(dpv[0][j1], dpv[0][4 + j1]);
      const uint32_t a3 = pack(dpv[1][j1], dpv[1][4 + j1]);
#pragma unroll
      for (int rt = 0; rt < R_CHUNKS * 2; ++rt) {
        const __nv_bfloat16* src = sUpB + (warp * R_DIM + rt * 8 + nf) * 32 + 8 * q;
        __nv_bfloat162 b0 = __halves2bfloat162(src[j0], src[4 + j0]);
        __nv_bfloat162 b1 = __halves2bfloat162(src[j1], src[4 + j1]);
        mma_bf16(dzu_acc[rt], a0, a1, a2, a3, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
      }
    }
    const int tile_elems = 16 * R_DIM;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
      if ((warp >> 2) == pass) {
        float* slot = red + (warp & 3) * tile_elems;
#pragma unroll
        for (int rt = 0; rt < R_CHUNKS * 2; ++rt)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int r = nf + hh * 8;
            const int c = rt * 8 + 2 * q;
            float* dst = slot + r * R_DIM + c;
            if (pass == 0) { dst[0] = dzu_acc[rt][2 * hh]; dst[1] = dzu_acc[rt][2 * hh + 1]; }
            else           { dst[0] += dzu_acc[rt][2 * hh]; dst[1] += dzu_acc[rt][2 * hh + 1]; }
          }
      }
      __syncthreads();
    }
    for (int idx = tid; idx < tile_elems; idx += THREADS) {
      const int r = idx / R_DIM;
      if (row0 + i * 16 + r >= cnt) continue;
      const int c = idx % R_DIM;
      const float total = ((red[idx] + red[tile_elems + idx]) + red[2 * tile_elems + idx]) + red[3 * tile_elems + idx];
      if (p.coord_atomic) {
        atomicAdd(&p.coord_part[(off + row0 + i * 16 + r) * R_DIM + c], total);
      } else {
        p.coord_part[(static_cast<int64_t>(ntile) * p.rows_total + off + row0 + i * 16 + r) * R_DIM + c] = total;
      }
    }
  }

  if constexpr (WITH_WGRAD) {
    if (p.dc_grad != nullptr) {
#pragma unroll
      for (int rc = 0; rc < R_CHUNKS; ++rc)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col0 = wcol0 + j * 8 + 2 * q;
          const int r0 = rc * 16 + nf, r1 = r0 + 8;
          atomicAdd(&p.dc_grad[(e * R_DIM + r0) * p.N + col0 + 0], dc_acc[rc][j][0]);
          atomicAdd(&p.dc_grad[(e * R_DIM + r0) * p.N + col0 + 1], dc_acc[rc][j][1]);
          atomicAdd(&p.dc_grad[(e * R_DIM + r1) * p.N + col0 + 0], dc_acc[rc][j][2]);
          atomicAdd(&p.dc_grad[(e * R_DIM + r1) * p.N + col0 + 1], dc_acc[rc][j][3]);
        }
    }
    if (p.db_grad != nullptr) {
#pragma unroll
      for (int rc = 0; rc < R_CHUNKS; ++rc)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col0 = wcol0 + j * 8 + 2 * q;
          const int r0 = rc * 16 + nf, r1 = r0 + 8;
          atomicAdd(&p.db_grad[(e * p.N + col0 + 0) * R_DIM + r0], db_acc[rc][j][0]);
          atomicAdd(&p.db_grad[(e * p.N + col0 + 1) * R_DIM + r0], db_acc[rc][j][1]);
          atomicAdd(&p.db_grad[(e * p.N + col0 + 0) * R_DIM + r1], db_acc[rc][j][2]);
          atomicAdd(&p.db_grad[(e * p.N + col0 + 1) * R_DIM + r1], db_acc[rc][j][3]);
        }
    }
  }
}

}  // namespace

std::vector<torch::Tensor> quantize_nvfp4_linear(
    torch::Tensor x, bool sr, int64_t seed, double tscale, bool auto_tscale,
    c10::optional<torch::Tensor> rows_tok,
    c10::optional<torch::Tensor> stats
) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "x must be contiguous cuda bf16 [rows, K]");
  const int64_t rows = rows_tok.has_value() ? rows_tok->size(0) : x.size(0);
  const int K = static_cast<int>(x.size(1));
  TORCH_CHECK(K % 128 == 0, "K must be multiple of 128");
  const int32_t* rtok_ptr = rows_tok.has_value() ? rows_tok->data_ptr<int32_t>() : nullptr;
  unsigned long long* stats_ptr = stats.has_value()
      ? reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>()) : nullptr;
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto q = torch::empty({rows, K / 2}, x.options().dtype(torch::kUInt8));
  auto sf = torch::empty({rows, K / 16}, x.options().dtype(torch::kUInt8));
  torch::Tensor tpair = torch::empty({2}, x.options().dtype(torch::kFloat32));
  if (auto_tscale && rows > 0) {
    auto amax = torch::zeros({1}, x.options().dtype(torch::kFloat32));
    auto nf_flag = torch::zeros({1}, x.options().dtype(torch::kInt32));
    int64_t total = x.size(0) * K;
    int64_t ablocks = std::min<int64_t>((total / 8 + 255) / 256, 2048);
    absmax_bf16_tscale_kernel<<<static_cast<unsigned>(ablocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), total,
        amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>());
    make_pow2_tscale_pair_kernel<<<1, 1, 0, stream>>>(
        amax.data_ptr<float>(), nf_flag.data_ptr<int32_t>(),
        tpair.data_ptr<float>(), stats_ptr);
  } else {
    float ts_val = static_cast<float>(tscale);
    float inv_val = (ts_val != 0.0f) ? static_cast<float>(1.0 / tscale) : 0.0f;
    tpair.index_put_({0}, ts_val);
    tpair.index_put_({1}, inv_val);
  }
  if (rows > 0) {
    const int64_t nt = rows * (K / 16) * 2;
    if (sr) {
      quantize_nvfp4_linear_kernel<true><<<static_cast<unsigned>((nt + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), rtok_ptr,
          q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(),
          rows, K, tpair.data_ptr<float>(), static_cast<float>(tscale),
          static_cast<uint32_t>(seed), stats_ptr);
    } else {
      quantize_nvfp4_linear_kernel<false><<<static_cast<unsigned>((nt + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), rtok_ptr,
          q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(),
          rows, K, tpair.data_ptr<float>(), static_cast<float>(tscale),
          static_cast<uint32_t>(seed), stats_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q, sf, tpair};
}

torch::Tensor t2_nvfp4_grouped_gemm(
    torch::Tensor xq, torch::Tensor xs, torch::Tensor bank, bool transposed,
    torch::Tensor active, torch::Tensor offsets, torch::Tensor counts, torch::Tensor tile_ends,
    int64_t max_tiles, int64_t N,
    c10::optional<torch::Tensor> alpha, c10::optional<torch::Tensor> tscale_pair, double scalar_alpha,
    c10::optional<torch::Tensor> u, c10::optional<torch::Tensor> b, double lora_scale,
    c10::optional<torch::Tensor> out,
    c10::optional<torch::Tensor> hq, c10::optional<torch::Tensor> hs,
    c10::optional<torch::Tensor> fa, c10::optional<torch::Tensor> coord_part,
    int64_t write_h,
    c10::optional<torch::Tensor> mq, c10::optional<torch::Tensor> ms,
    bool coord_atomic,
    c10::optional<torch::Tensor> stats,
    c10::optional<torch::Tensor> out_tscale_pair
) {
  const int64_t rows = xq.size(0);
  const int K = static_cast<int>(xq.size(1) * 2);
  TORCH_CHECK(K % BK == 0 && N % 128 == 0 && xs.size(0) == rows && xs.size(1) == K / 16);
  const int nw = (N % 256 == 0) ? 8 : 4;
  const int BN = nw * 32;
  const c10::cuda::CUDAGuard guard(xq.device());
  torch::Tensor y = out.has_value()
      ? *out
      : ((write_h == 1 || !hq.has_value())
            ? torch::empty({rows, N}, xq.options().dtype(torch::kBFloat16))
            : torch::empty({0}, xq.options().dtype(torch::kBFloat16)));

  Params p{};
  p.xq = xq.data_ptr<uint8_t>();
  p.xs = xs.data_ptr<uint8_t>();
  p.wt = bank.data_ptr<uint8_t>();
  p.bank_ns = static_cast<int>(bank.size(2));
  p.bank_expert_bytes = bank.size(1) * bank.size(2);
  p.active = active.data_ptr<int64_t>();
  p.offsets = offsets.data_ptr<int64_t>();
  p.counts = counts.data_ptr<int64_t>();
  p.tile_ends = tile_ends.data_ptr<int64_t>();
  p.alpha = alpha.has_value() ? alpha->data_ptr<float>() : nullptr;
  p.tscale_pair = tscale_pair.has_value() ? tscale_pair->data_ptr<float>() : nullptr;
  p.scalar_alpha = static_cast<float>(scalar_alpha);
  p.lora_scale = static_cast<float>(lora_scale);
  p.y = (y.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr;
  p.rows_total = rows;
  p.N = static_cast<int>(N);
  p.K = K;
  p.A = static_cast<int>(active.numel());
  p.write_h = static_cast<int>(write_h);
  p.coord_atomic = coord_atomic ? 1 : 0;
  p.mq = mq.has_value() ? mq->data_ptr<uint8_t>() : nullptr;
  p.ms = ms.has_value() ? ms->data_ptr<uint8_t>() : nullptr;
  p.stats = stats.has_value()
      ? reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>()) : nullptr;
  p.out_tscale_pair = out_tscale_pair.has_value() ? out_tscale_pair->data_ptr<float>() : nullptr;

  const bool lora = u.has_value();
  int R = 32;
  if (lora) {
    R = static_cast<int>(u->size(1));
    TORCH_CHECK(R == 16 || R == 32);
    p.u = reinterpret_cast<const __nv_bfloat16*>(u->data_ptr());
    p.b = reinterpret_cast<const __nv_bfloat16*>(b->data_ptr());
  }
  const bool qout = hq.has_value();
  if (qout) {
    TORCH_CHECK(!transposed && lora && nw == 8);
    p.hq = hq->data_ptr<uint8_t>();
    p.hs = hs->data_ptr<uint8_t>();
    p.fa = reinterpret_cast<const __nv_bfloat16*>(fa->data_ptr());
    p.coord_part = coord_part->data_ptr<float>();
  }
  if (rows == 0 || p.A == 0 || max_tiles <= 0) return y;

  dim3 grid(static_cast<unsigned>(max_tiles * (N / BN)));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto kernel, int w) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes(w));
    kernel<<<grid, w * 32, smem_bytes(w), stream>>>(p);
  };

  if (qout) {
    if (R == 16) launch(t2_nvfp4_grouped_kernel<true, false, true, 16, 8>, 8);
    else         launch(t2_nvfp4_grouped_kernel<true, false, true, 32, 8>, 8);
  } else if (nw == 8) {
    if (lora) {
      if (R == 16) {
        if (transposed) launch(t2_nvfp4_grouped_kernel<true, true, false, 16, 8>, 8);
        else            launch(t2_nvfp4_grouped_kernel<true, false, false, 16, 8>, 8);
      } else {
        if (transposed) launch(t2_nvfp4_grouped_kernel<true, true, false, 32, 8>, 8);
        else            launch(t2_nvfp4_grouped_kernel<true, false, false, 32, 8>, 8);
      }
    } else {
      if (transposed) launch(t2_nvfp4_grouped_kernel<false, true, false, 32, 8>, 8);
      else            launch(t2_nvfp4_grouped_kernel<false, false, false, 32, 8>, 8);
    }
  } else {
    if (lora) {
      if (R == 16) {
        if (transposed) launch(t2_nvfp4_grouped_kernel<true, true, false, 16, 4>, 4);
        else            launch(t2_nvfp4_grouped_kernel<true, false, false, 16, 4>, 4);
      } else {
        if (transposed) launch(t2_nvfp4_grouped_kernel<true, true, false, 32, 4>, 4);
        else            launch(t2_nvfp4_grouped_kernel<true, false, false, 32, 4>, 4);
      }
    } else {
      if (transposed) launch(t2_nvfp4_grouped_kernel<false, true, false, 32, 4>, 4);
      else            launch(t2_nvfp4_grouped_kernel<false, false, false, 32, 4>, 4);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

std::vector<torch::Tensor> t2_nvfp4_dn_dgrad_join(
    torch::Tensor dyq, torch::Tensor dys, torch::Tensor bank_dn,
    torch::Tensor active, torch::Tensor offsets, torch::Tensor counts, torch::Tensor tile_ends,
    int64_t max_tiles, int64_t N,
    c10::optional<torch::Tensor> alpha, c10::optional<torch::Tensor> tscale_pair, double scalar_alpha,
    c10::optional<torch::Tensor> h_saved, torch::Tensor dzd, torch::Tensor dn_A,
    torch::Tensor zu, torch::Tensor up_B,
    c10::optional<torch::Tensor> dc_grad, c10::optional<torch::Tensor> db_grad,
    double dp_tscale, int64_t sr_seed, bool with_wgrad,
    c10::optional<torch::Tensor> m_saved_q, c10::optional<torch::Tensor> m_saved_s,
    bool coord_atomic,
    c10::optional<torch::Tensor> stats,
    c10::optional<torch::Tensor> out_tscale_pair
) {
  const int64_t rows = dyq.size(0);
  const int K = static_cast<int>(dyq.size(1) * 2);
  const int R = static_cast<int>(dzd.size(1));
  const bool m_fp8 = m_saved_q.has_value();
  TORCH_CHECK(N % 256 == 0 && K % 128 == 0 && (R == 16 || R == 32));
  TORCH_CHECK(m_fp8 ? m_saved_s.has_value() : h_saved.has_value(), "provide h_saved or (m_saved_q, m_saved_s)");
  const c10::cuda::CUDAGuard guard(dyq.device());
  auto dp_q = torch::empty({rows, N / 2}, dyq.options().dtype(torch::kUInt8));
  auto dp_s = torch::empty({rows, N / 16}, dyq.options().dtype(torch::kUInt8));
  if (rows == 0 || active.numel() == 0 || max_tiles <= 0) {
    return {dp_q, dp_s, torch::zeros({rows, R}, dyq.options().dtype(torch::kBFloat16))};
  }
  torch::Tensor dzu_part = coord_atomic
      ? torch::zeros({rows, R}, dyq.options().dtype(torch::kFloat32))
      : torch::empty({N / 256, rows, R}, dyq.options().dtype(torch::kFloat32));
  Params p{};
  p.xq = dyq.data_ptr<uint8_t>();
  p.xs = dys.data_ptr<uint8_t>();
  p.wt = bank_dn.data_ptr<uint8_t>();
  p.bank_ns = static_cast<int>(bank_dn.size(2));
  p.bank_expert_bytes = bank_dn.size(1) * bank_dn.size(2);
  p.active = active.data_ptr<int64_t>();
  p.offsets = offsets.data_ptr<int64_t>();
  p.counts = counts.data_ptr<int64_t>();
  p.tile_ends = tile_ends.data_ptr<int64_t>();
  p.alpha = alpha.has_value() ? alpha->data_ptr<float>() : nullptr;
  p.tscale_pair = tscale_pair.has_value() ? tscale_pair->data_ptr<float>() : nullptr;
  p.scalar_alpha = static_cast<float>(scalar_alpha);
  p.rows_total = rows;
  p.N = static_cast<int>(N);
  p.K = K;
  p.A = static_cast<int>(active.numel());
  p.hq = dp_q.data_ptr<uint8_t>();
  p.hs = dp_s.data_ptr<uint8_t>();
  p.coord_part = dzu_part.data_ptr<float>();
  p.coord_atomic = coord_atomic ? 1 : 0;
  p.h_saved = h_saved.has_value() ? reinterpret_cast<const __nv_bfloat16*>(h_saved->data_ptr()) : nullptr;
  p.m_saved_q = m_fp8 ? m_saved_q->data_ptr<uint8_t>() : nullptr;
  p.m_saved_s = m_fp8 ? m_saved_s->data_ptr<uint8_t>() : nullptr;
  p.dzd = reinterpret_cast<const __nv_bfloat16*>(dzd.data_ptr());
  p.dn_A = reinterpret_cast<const __nv_bfloat16*>(dn_A.data_ptr());
  p.zu = reinterpret_cast<const __nv_bfloat16*>(zu.data_ptr());
  p.up_B = reinterpret_cast<const __nv_bfloat16*>(up_B.data_ptr());
  p.dc_grad = dc_grad.has_value() ? dc_grad->data_ptr<float>() : nullptr;
  p.db_grad = db_grad.has_value() ? db_grad->data_ptr<float>() : nullptr;
  p.dp_tscale = static_cast<float>(dp_tscale);
  p.sr_seed = static_cast<uint32_t>(sr_seed);
  p.stats = stats.has_value()
      ? reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>()) : nullptr;
  p.out_tscale_pair = out_tscale_pair.has_value()
      ? out_tscale_pair->data_ptr<float>()
      : (tscale_pair.has_value() ? tscale_pair->data_ptr<float>() : nullptr);

  dim3 grid(static_cast<unsigned>(max_tiles * (N / 256)));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto kernel, int r_dim, bool wg) {
    int sb = join_smem_bytes(r_dim, wg);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sb);
    kernel<<<grid, 256, sb, stream>>>(p);
  };
  if (m_fp8) {
    if (R == 16) launch(t2_nvfp4_dn_dgrad_join_kernel<16, false, true>, 16, false);
    else         launch(t2_nvfp4_dn_dgrad_join_kernel<32, false, true>, 32, false);
  } else if (with_wgrad) {
    if (R == 16) launch(t2_nvfp4_dn_dgrad_join_kernel<16, true, false>, 16, true);
    else         launch(t2_nvfp4_dn_dgrad_join_kernel<32, true, false>, 32, true);
  } else {
    if (R == 16) launch(t2_nvfp4_dn_dgrad_join_kernel<16, false, false>, 16, false);
    else         launch(t2_nvfp4_dn_dgrad_join_kernel<32, false, false>, 32, false);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  torch::Tensor dzu;
  if (coord_atomic) {
    dzu = dzu_part.to(torch::kBFloat16);
  } else {
    dzu = torch::empty({rows, R}, dyq.options().dtype(torch::kBFloat16));
    const int64_t total = rows * R;
    t2_reduce_coords_r_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        dzu_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dzu.data_ptr()),
        rows, static_cast<int>(N / 256), R);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dp_q, dp_s, dzu};
}

torch::Tensor t2_reduce_coords_r(torch::Tensor coord_part) {
  const c10::cuda::CUDAGuard guard(coord_part.device());
  const int ntiles = static_cast<int>(coord_part.size(0));
  const int64_t rows = coord_part.size(1);
  const int R = static_cast<int>(coord_part.size(2));
  auto out = torch::empty({rows, R}, coord_part.options().dtype(torch::kBFloat16));
  if (rows > 0) {
    const int64_t total = rows * R;
    t2_reduce_coords_r_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        coord_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, ntiles, R);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

namespace {

__device__ __forceinline__ float e2m1_decode_dev(uint8_t nib) {
  static constexpr float lut[16] = {
      0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
      -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  return lut[nib & 0xFu];
}

template <typename T>
__device__ __forceinline__ void store_or_add_grad(T* ptr, float v, int accum) {
  if (accum) *ptr += v;
  else       *ptr = v;
}
template <>
__device__ __forceinline__ void store_or_add_grad<__nv_bfloat16>(__nv_bfloat16* ptr, float v, int accum) {
  if (accum) *ptr = __float2bfloat16_rn(__bfloat162float(*ptr) + v);
  else       *ptr = __float2bfloat16_rn(v);
}

// Zero-atomic, zero-spill 1-launch grouped wgrad kernel:
//   dc_grad[e, R, N] += dzd[off:off+cnt, R]^T @ h_saved[off:off+cnt, N]
//   db_grad[e, N, R] += (zu[off:off+cnt, R]^T @ dequant_nvfp4(dp_q, dp_s)[off:off+cnt, N])^T
// Grid: (N / 64, A), Block: 128 threads (4 warps x 16 cols each).
template <int R_DIM, typename GradT, bool M_FP8>
__global__ void __launch_bounds__(128, 4) t2_nvfp4_grouped_wgrad_dc_db_kernel(
    const __nv_bfloat16* __restrict__ h_saved,
    const uint8_t* __restrict__ m_saved_q,
    const uint8_t* __restrict__ m_saved_s,
    const uint8_t* __restrict__ dp_q,
    const uint8_t* __restrict__ dp_s,
    const __nv_bfloat16* __restrict__ dzd,
    const __nv_bfloat16* __restrict__ zu,
    const int64_t* __restrict__ active,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ counts,
    GradT* __restrict__ dc_grad,
    GradT* __restrict__ db_grad,
    int N, float inv_dp_tscale, const float* __restrict__ tscale_pair, int accum_dc, int accum_db
) {
  const float inv_ts_eff = (inv_dp_tscale < 0.f && tscale_pair != nullptr) ? (tscale_pair[1] * (-inv_dp_tscale)) : inv_dp_tscale;
  constexpr int R_CHUNKS = R_DIM / 16;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int a = static_cast<int>(blockIdx.y);
  const int64_t e = active[a];
  const int64_t off = offsets[a];
  const int cnt = static_cast<int>(counts[a]);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane & 3;
  const int nf = lane >> 2;

  if (cnt <= 0) {
    if ((dc_grad != nullptr && !accum_dc) || (db_grad != nullptr && !accum_db)) {
      for (int idx = tid; idx < R_DIM * 64; idx += 128) {
        const int r = idx >> 6, c = idx & 63;
        if (dc_grad != nullptr && !accum_dc) store_or_add_grad(&dc_grad[(e * R_DIM + r) * N + n0 + c], 0.f, 0);
        if (db_grad != nullptr && !accum_db) store_or_add_grad(&db_grad[(e * N + n0 + c) * R_DIM + r], 0.f, 0);
      }
    }
    return;
  }

  __shared__ __align__(128) __nv_bfloat16 sH[16][64];
  __shared__ __align__(128) __nv_bfloat16 sDP[16][64];
  __shared__ __align__(128) __nv_bfloat16 sDZD[16][R_DIM];
  __shared__ __align__(128) __nv_bfloat16 sZU[16][R_DIM];

  float dc_acc[R_CHUNKS][2][4];
  float db_acc[R_CHUNKS][2][4];
#pragma unroll
  for (int rc = 0; rc < R_CHUNKS; ++rc)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) { dc_acc[rc][j][v] = 0.f; db_acc[rc][j][v] = 0.f; }

  const int n_bytes = N >> 1;
  const int n_sfs = N >> 4;
  const int n0_bytes = n0 >> 1;
  const int n0_sfs = n0 >> 4;

  for (int r0 = 0; r0 < cnt; r0 += 16) {
    // 1) Load sH[16][64] bf16 (either direct BF16 16B/thr OR FP8 m_pos 8B/thr -> square in register!)
    {
      const int lr = tid >> 3;         // 0..15
      const int c8 = (tid & 7) * 8;    // 0,8,16,..,56
      if (r0 + lr < cnt) {
        if constexpr (M_FP8) {
          const int64_t gr = off + r0 + lr;
          __align__(8) uint8_t mb[8];
          *reinterpret_cast<uint2*>(mb) = *reinterpret_cast<const uint2*>(m_saved_q + gr * N + n0 + c8);
          const float ms = ue8m0_decode(m_saved_s[gr * n_sfs + n0_sfs + (c8 >> 4)]);
          __align__(16) __nv_bfloat162 hv2[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = mb[2 * t]; f1.__x = mb[2 * t + 1];
            float m0 = float(f0) * ms, m1 = float(f1) * ms;
            hv2[t] = __floats2bfloat162_rn(m0 * m0, m1 * m1);
          }
          *reinterpret_cast<uint4*>(&sH[lr][c8]) = *reinterpret_cast<uint4*>(hv2);
        } else {
          *reinterpret_cast<uint4*>(&sH[lr][c8]) =
              *reinterpret_cast<const uint4*>(h_saved + (off + r0 + lr) * N + n0 + c8);
        }
      } else {
        *reinterpret_cast<uint4*>(&sH[lr][c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    // 2) Load dp_q[16][32 B] + dp_s[16][4 B] -> dequantize on the fly to sDP[16][64] bf16!
    {
      const int lr = tid >> 3;         // 0..15
      const int c8 = (tid & 7) * 8;    // 0,8,..,56
      if (r0 + lr < cnt) {
        const int64_t gr = off + r0 + lr;
        uint32_t pk = *reinterpret_cast<const uint32_t*>(dp_q + gr * n_bytes + n0_bytes + (c8 >> 1));
        __nv_fp8_e4m3 sf;
        sf.__x = dp_s[gr * n_sfs + n0_sfs + (c8 >> 4)];
        const float sc = float(sf) * inv_ts_eff;
        __align__(16) __nv_bfloat162 dv[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float f0 = e2m1_decode_dev(static_cast<uint8_t>((pk >> (8 * t)) & 0xFu)) * sc;
          float f1 = e2m1_decode_dev(static_cast<uint8_t>((pk >> (8 * t + 4)) & 0xFu)) * sc;
          dv[t] = __floats2bfloat162_rn(f0, f1);
        }
        *reinterpret_cast<uint4*>(&sDP[lr][c8]) = *reinterpret_cast<uint4*>(dv);
      } else {
        *reinterpret_cast<uint4*>(&sDP[lr][c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    // 3) Load sDZD[16][R_DIM] and sZU[16][R_DIM]
    {
      const int chunks = (16 * R_DIM) / 8;  // 64 for R=32, 32 for R=16
      if (tid < chunks) {
        const int lr = (tid * 8) / R_DIM;
        const int rc8 = (tid * 8) % R_DIM;
        if (r0 + lr < cnt) {
          *reinterpret_cast<uint4*>(&sDZD[lr][rc8]) =
              *reinterpret_cast<const uint4*>(dzd + (off + r0 + lr) * R_DIM + rc8);
          *reinterpret_cast<uint4*>(&sZU[lr][rc8]) =
              *reinterpret_cast<const uint4*>(zu + (off + r0 + lr) * R_DIM + rc8);
        } else {
          *reinterpret_cast<uint4*>(&sDZD[lr][rc8]) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sZU[lr][rc8]) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    __syncthreads();

    // 4) Warp-level m16n8k16 BF16 MMAs: each warp handles 2 n8 tiles (cols warp*16 .. warp*16+15)
    const int k0 = 2 * q, k1 = k0 + 8;
    uint32_t bh[2][2], bdp[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = warp * 16 + j * 8 + nf;
      __nv_bfloat162 h0 = __halves2bfloat162(sH[k0][c], sH[k0 + 1][c]);
      __nv_bfloat162 h1 = __halves2bfloat162(sH[k1][c], sH[k1 + 1][c]);
      bh[j][0] = *reinterpret_cast<uint32_t*>(&h0);
      bh[j][1] = *reinterpret_cast<uint32_t*>(&h1);
      __nv_bfloat162 p0 = __halves2bfloat162(sDP[k0][c], sDP[k0 + 1][c]);
      __nv_bfloat162 p1 = __halves2bfloat162(sDP[k1][c], sDP[k1 + 1][c]);
      bdp[j][0] = *reinterpret_cast<uint32_t*>(&p0);
      bdp[j][1] = *reinterpret_cast<uint32_t*>(&p1);
    }
#pragma unroll
    for (int rc = 0; rc < R_CHUNKS; ++rc) {
      const int rl = rc * 16 + nf, rh = rl + 8;
      auto pack2 = [](__nv_bfloat16 a, __nv_bfloat16 b) {
        __nv_bfloat162 v = __halves2bfloat162(a, b);
        return *reinterpret_cast<uint32_t*>(&v);
      };
      uint32_t za0 = pack2(sDZD[k0][rl], sDZD[k0 + 1][rl]);
      uint32_t za1 = pack2(sDZD[k0][rh], sDZD[k0 + 1][rh]);
      uint32_t za2 = pack2(sDZD[k1][rl], sDZD[k1 + 1][rl]);
      uint32_t za3 = pack2(sDZD[k1][rh], sDZD[k1 + 1][rh]);
      uint32_t ua0 = pack2(sZU[k0][rl], sZU[k0 + 1][rl]);
      uint32_t ua1 = pack2(sZU[k0][rh], sZU[k0 + 1][rh]);
      uint32_t ua2 = pack2(sZU[k1][rl], sZU[k1 + 1][rl]);
      uint32_t ua3 = pack2(sZU[k1][rh], sZU[k1 + 1][rh]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        mma_bf16(dc_acc[rc][j], za0, za1, za2, za3, bh[j][0], bh[j][1]);
        mma_bf16(db_acc[rc][j], ua0, ua1, ua2, ua3, bdp[j][0], bdp[j][1]);
      }
    }
    __syncthreads();
  }

  // Direct zero-atomic write / accumulate into .grad (FP32 or BF16)!
  if (dc_grad != nullptr) {
#pragma unroll
    for (int rc = 0; rc < R_CHUNKS; ++rc)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col0 = n0 + warp * 16 + j * 8 + 2 * q;
        const int r0 = rc * 16 + nf, r1 = r0 + 8;
        GradT* d0 = &dc_grad[(e * R_DIM + r0) * N + col0];
        GradT* d1 = &dc_grad[(e * R_DIM + r1) * N + col0];
        store_or_add_grad(d0 + 0, dc_acc[rc][j][0], accum_dc);
        store_or_add_grad(d0 + 1, dc_acc[rc][j][1], accum_dc);
        store_or_add_grad(d1 + 0, dc_acc[rc][j][2], accum_dc);
        store_or_add_grad(d1 + 1, dc_acc[rc][j][3], accum_dc);
      }
  }
  if (db_grad != nullptr) {
#pragma unroll
    for (int rc = 0; rc < R_CHUNKS; ++rc)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col0 = n0 + warp * 16 + j * 8 + 2 * q;
        const int r0 = rc * 16 + nf, r1 = r0 + 8;
        store_or_add_grad(&db_grad[(e * N + col0 + 0) * R_DIM + r0], db_acc[rc][j][0], accum_db);
        store_or_add_grad(&db_grad[(e * N + col0 + 1) * R_DIM + r0], db_acc[rc][j][1], accum_db);
        store_or_add_grad(&db_grad[(e * N + col0 + 0) * R_DIM + r1], db_acc[rc][j][2], accum_db);
        store_or_add_grad(&db_grad[(e * N + col0 + 1) * R_DIM + r1], db_acc[rc][j][3], accum_db);
      }
  }
}

}  // namespace

void t2_nvfp4_grouped_wgrad_dc_db(
    c10::optional<torch::Tensor> h_saved, torch::Tensor dp_q, torch::Tensor dp_s,
    torch::Tensor dzd, torch::Tensor zu,
    torch::Tensor active, torch::Tensor offsets, torch::Tensor counts,
    c10::optional<torch::Tensor> dc_grad, c10::optional<torch::Tensor> db_grad,
    double dp_tscale, bool accum_dc, bool accum_db,
    c10::optional<torch::Tensor> m_saved_q, c10::optional<torch::Tensor> m_saved_s,
    c10::optional<torch::Tensor> tscale_pair
) {
  const bool m_fp8 = m_saved_q.has_value();
  TORCH_CHECK(m_fp8 ? m_saved_s.has_value() : h_saved.has_value(), "provide h_saved or (m_saved_q, m_saved_s)");
  const int N = static_cast<int>(m_fp8 ? m_saved_q->size(1) : h_saved->size(1));
  const int R = static_cast<int>(dzd.size(1));
  const int A = static_cast<int>(active.numel());
  TORCH_CHECK(N % 64 == 0 && (R == 16 || R == 32));
  if (!dc_grad.has_value() && !db_grad.has_value()) return;
  auto grad_dtype = dc_grad.has_value() ? dc_grad->dtype() : db_grad->dtype();
  if (dc_grad.has_value() && db_grad.has_value()) {
    TORCH_CHECK(dc_grad->dtype() == db_grad->dtype(), "dc_grad and db_grad must have same dtype");
  }
  if (A == 0) {
    if (dc_grad.has_value() && !accum_dc) dc_grad->zero_();
    if (db_grad.has_value() && !accum_db) db_grad->zero_();
    return;
  }
  const c10::cuda::CUDAGuard guard(dp_q.device());
  dim3 grid(static_cast<unsigned>(N / 64), static_cast<unsigned>(A));
  auto stream = at::cuda::getCurrentCUDAStream();
  float inv_ts = static_cast<float>(1.0 / dp_tscale);
  const float* tsp = tscale_pair.has_value() ? tscale_pair->data_ptr<float>() : nullptr;
  const __nv_bfloat16* hp = h_saved.has_value() ? reinterpret_cast<const __nv_bfloat16*>(h_saved->data_ptr()) : nullptr;
  const uint8_t* mqp = m_fp8 ? m_saved_q->data_ptr<uint8_t>() : nullptr;
  const uint8_t* msp = m_fp8 ? m_saved_s->data_ptr<uint8_t>() : nullptr;
  auto launch_f32 = [&](auto k) {
    k<<<grid, 128, 0, stream>>>(
        hp, mqp, msp, dp_q.data_ptr<uint8_t>(), dp_s.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(dzd.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(zu.data_ptr()),
        active.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), counts.data_ptr<int64_t>(),
        dc_grad.has_value() ? dc_grad->data_ptr<float>() : nullptr,
        db_grad.has_value() ? db_grad->data_ptr<float>() : nullptr,
        N, inv_ts, tsp, accum_dc ? 1 : 0, accum_db ? 1 : 0);
  };
  auto launch_bf16 = [&](auto k) {
    k<<<grid, 128, 0, stream>>>(
        hp, mqp, msp, dp_q.data_ptr<uint8_t>(), dp_s.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(dzd.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(zu.data_ptr()),
        active.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), counts.data_ptr<int64_t>(),
        dc_grad.has_value() ? reinterpret_cast<__nv_bfloat16*>(dc_grad->data_ptr()) : nullptr,
        db_grad.has_value() ? reinterpret_cast<__nv_bfloat16*>(db_grad->data_ptr()) : nullptr,
        N, inv_ts, tsp, accum_dc ? 1 : 0, accum_db ? 1 : 0);
  };
  if (grad_dtype == torch::kFloat32) {
    if (m_fp8) {
      if (R == 16) launch_f32(t2_nvfp4_grouped_wgrad_dc_db_kernel<16, float, true>);
      else         launch_f32(t2_nvfp4_grouped_wgrad_dc_db_kernel<32, float, true>);
    } else {
      if (R == 16) launch_f32(t2_nvfp4_grouped_wgrad_dc_db_kernel<16, float, false>);
      else         launch_f32(t2_nvfp4_grouped_wgrad_dc_db_kernel<32, float, false>);
    }
  } else {
    TORCH_CHECK(grad_dtype == torch::kBFloat16);
    if (m_fp8) {
      if (R == 16) launch_bf16(t2_nvfp4_grouped_wgrad_dc_db_kernel<16, __nv_bfloat16, true>);
      else         launch_bf16(t2_nvfp4_grouped_wgrad_dc_db_kernel<32, __nv_bfloat16, true>);
    } else {
      if (R == 16) launch_bf16(t2_nvfp4_grouped_wgrad_dc_db_kernel<16, __nv_bfloat16, false>);
      else         launch_bf16(t2_nvfp4_grouped_wgrad_dc_db_kernel<32, __nv_bfloat16, false>);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_nvfp4_linear", &quantize_nvfp4_linear, "linear vec16 NVFP4 quantizer (RN/SR + auto pow2 tscale)");
  m.def("t2_nvfp4_grouped_gemm", &t2_nvfp4_grouped_gemm, "SM121 grouped NVFP4 x 2-bit ternary GEMM (+LoRA+QOUT)");
  m.def("t2_nvfp4_dn_dgrad_join", &t2_nvfp4_dn_dgrad_join, "SM121 zero-spill fused dn_dgrad + join + SR-NVFP4");
  m.def("t2_nvfp4_grouped_wgrad_dc_db", &t2_nvfp4_grouped_wgrad_dc_db, "SM121 zero-atomic grouped dc/db wgrad from h + NVFP4 dp");
  m.def("t2_reduce_coords_r", &t2_reduce_coords_r, "fixed-order reduction of rank-R coordinate partials");
}
