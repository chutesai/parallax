// [dxlt384] cuBLASLt bf16 GEMM with explicit heuristic-algo selection
// for the LM-head input gradient dx = dy @ wb.
//
// D[M,N] (bf16, row-major) = A[M,K] @ B[K,N], A/B bf16 row-major,
// CUBLAS_COMPUTE_32F (fp32 accumulation, bf16 out) -- the same
// arithmetic class as the stock torch bf16 mm; only the kernel (and
// hence the K-reduction order) may differ. The stock pick for this
// K-dominant orientation ([4096,201216] @ [201216,2048]) runs at
// ~44 TF/s vs ~107 TF/s for the same-FLOP dw orientation (iter304
// KP); iter312 (transposed torch.mm) and iter343 (Triton) both lost.
// This extension exposes heuristic algo indices 0..15 with a 256 MiB
// workspace preference (wider than torch's default, which can
// exclude split-K candidates) so the Python race gate can enumerate
// the menu cuBLASLt actually has for this shape. No custom kernels.
//
// Row-major via the transpose identity: D^T = B^T @ A^T, where B's
// memory read col-major is B^T [N,K] ld N and A's memory read
// col-major is A^T [K,M] ld K; both operands op N, D [N,M] ld N.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <map>
#include <tuple>

#define LT_CHECK(x)                                                         \
  TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "dxlt384 cublasLt error ",     \
              static_cast<int>(x), " at ", __FILE__, ":", __LINE__)

namespace {

cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t handle = nullptr;
  if (handle == nullptr) {
    LT_CHECK(cublasLtCreate(&handle));
  }
  return handle;
}

struct AlgoEntry {
  cublasLtMatmulAlgo_t algo;
  size_t workspace;
};

std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, AlgoEntry>&
algo_cache() {
  static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, AlgoEntry>
      cache;
  return cache;
}

constexpr size_t kMaxWorkspaceBytes = 256u << 20;
constexpr int kMaxHeuristicResults = 16;

}  // namespace

void gemm_bf16_idx(torch::Tensor A, torch::Tensor B, torch::Tensor D,
                   int64_t algo_idx) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && D.is_cuda(),
              "dxlt384: CUDA tensors required");
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 &&
                  B.scalar_type() == at::kBFloat16 &&
                  D.scalar_type() == at::kBFloat16,
              "dxlt384: bf16 tensors required");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && D.dim() == 2,
              "dxlt384: rank-2 tensors required");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && D.is_contiguous(),
              "dxlt384: contiguous tensors required");
  TORCH_CHECK(algo_idx >= 0 && algo_idx < kMaxHeuristicResults,
              "dxlt384: algo_idx out of range");
  const int64_t M = A.size(0);
  const int64_t K = A.size(1);
  const int64_t N = B.size(1);
  TORCH_CHECK(B.size(0) == K && D.size(0) == M && D.size(1) == N,
              "dxlt384: shape mismatch");

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr;
  LT_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t op_n = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(
      desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(
      desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
  // Column-major view (see file header): operand A = B memory [N,K]
  // ld N; operand B = A memory [K,M] ld K; C/D [N,M] ld N.
  LT_CHECK(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF,
                                      static_cast<uint64_t>(N),
                                      static_cast<uint64_t>(K), N));
  LT_CHECK(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF,
                                      static_cast<uint64_t>(K),
                                      static_cast<uint64_t>(M), K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16BF,
                                      static_cast<uint64_t>(N),
                                      static_cast<uint64_t>(M), N));

  const auto key = std::make_tuple(M, N, K, algo_idx);
  auto& cache = algo_cache();
  auto it = cache.find(key);
  if (it == cache.end()) {
    cublasLtMatmulPreference_t pref = nullptr;
    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t max_ws = kMaxWorkspaceBytes;
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
        sizeof(max_ws)));
    cublasLtMatmulHeuristicResult_t results[kMaxHeuristicResults];
    int returned = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt_handle(), desc, Ad, Bd, Cd, Cd, pref, kMaxHeuristicResults,
        results, &returned));
    LT_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    TORCH_CHECK(algo_idx < returned &&
                    results[algo_idx].state == CUBLAS_STATUS_SUCCESS,
                "dxlt384: no cuBLASLt algorithm at idx ", algo_idx,
                " (returned ", returned, ")");
    it = cache
             .emplace(key, AlgoEntry{results[algo_idx].algo,
                                     results[algo_idx].workspaceSize})
             .first;
  }

  torch::Tensor workspace;
  void* ws_ptr = nullptr;
  if (it->second.workspace > 0) {
    workspace = at::empty({static_cast<int64_t>(it->second.workspace)},
                          at::TensorOptions()
                              .dtype(at::kByte)
                              .device(A.device()));
    ws_ptr = workspace.data_ptr();
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  void* d_ptr = D.data_ptr();
  LT_CHECK(cublasLtMatmul(lt_handle(), desc, &alpha, B.data_ptr(), Ad,
                           A.data_ptr(), Bd, &beta, d_ptr, Cd, d_ptr, Cd,
                           &it->second.algo, ws_ptr, it->second.workspace,
                           at::cuda::getCurrentCUDAStream().stream()));

  LT_CHECK(cublasLtMatrixLayoutDestroy(Ad));
  LT_CHECK(cublasLtMatrixLayoutDestroy(Bd));
  LT_CHECK(cublasLtMatrixLayoutDestroy(Cd));
  LT_CHECK(cublasLtMatmulDescDestroy(desc));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_bf16_idx", &gemm_bf16_idx,
        "D = A @ B (bf16 in/out, fp32 accum, cuBLASLt heuristic idx)");
}
