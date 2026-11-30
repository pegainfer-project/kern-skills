// Practical Tensor Core GEMM ceiling microbenchmark via cuBLASLt.
// Measures achievable TFLOPS across M shapes (e.g., M=16..8192) for BF16, FP16,
// and (on SM89+) FP8 E4M3 with cold L2 flush before every timed launch.
// Also provides --burn-ms for realistic Tensor Core sustained TDP clock sampling.
//
// Build: nvcc -O3 -arch=sm_XX gemm_bench.cu -lcublasLt -o gemm_bench

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
              cudaGetErrorString(err__));                                     \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

#define LT_CHECK(call)                                                        \
  do {                                                                        \
    cublasStatus_t st__ = (call);                                             \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                      \
      fprintf(stderr, "cuBLASLt error at %s:%d: %d\n", __FILE__, __LINE__,    \
              (int)st__);                                                     \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

__global__ void k_flush_l2(uint4* __restrict__ buf, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint4 v = make_uint4(0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u);
  for (size_t i = idx; i < n; i += stride) buf[i] = v;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct GemmSpec {
  const char* name;
  cudaDataType_t ta;
  cudaDataType_t tb;
  cudaDataType_t tc;
  cublasComputeType_t compute;
  size_t elem_a;
  size_t elem_b;
  size_t elem_c;
  bool needs_fp8_scales;
  int min_cc;  // major * 10 + minor
};

struct GemmResult {
  int m;
  int n;
  int k;
  double tflops;
  double p50_ms;
  bool ok;
};

static GemmResult run_gemm_shape(cublasLtHandle_t lt, const GemmSpec& sp,
                                 int m, int n, int k, void* dA, void* dB,
                                 void* dC, void* dWs, size_t ws_bytes,
                                 float* dScale, uint4* dFlush,
                                 size_t flush_elems, int flush_grid,
                                 int warmup, int iters, int burn_ms) {
  GemmResult res{m, n, k, 0.0, 0.0, false};

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  if (cublasLtMatmulDescCreate(&desc, sp.compute, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return res;
  }

  // Compute C_col(N, M) = B_col(N, K) * A_col(K, M) => TN layout (standard FP8/BF16 fast path).
  cublasOperation_t op_t = CUBLAS_OP_T;
  cublasOperation_t op_n = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
  if (sp.needs_fp8_scales) {
    LT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScale, sizeof(dScale)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScale, sizeof(dScale)));
  }

  // A_lt is (K, N) col-major transposed -> (N, K); B_lt is (K, M) col-major -> (K, M); C_lt is (N, M) col-major.
  LT_CHECK(cublasLtMatrixLayoutCreate(&layA, sp.tb, k, n, k));
  LT_CHECK(cublasLtMatrixLayoutCreate(&layB, sp.ta, k, m, k));
  LT_CHECK(cublasLtMatrixLayoutCreate(&layC, sp.tc, n, m, n));

  cublasLtMatmulPreference_t pref = nullptr;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

  const int kMaxAlgos = 8;
  cublasLtMatmulHeuristicResult_t algos[kMaxAlgos];
  int found = 0;
  cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
      lt, desc, layA, layB, layC, layC, pref, kMaxAlgos, algos, &found);
  if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    return res;
  }

  float alpha = 1.0f, beta = 0.0f;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // Pick fastest heuristic algo on 2 quick timed runs.
  int best_idx = -1;
  float best_ms = 1e30f;
  for (int a = 0; a < found; ++a) {
    cublasStatus_t st = cublasLtMatmul(
        lt, desc, &alpha, dB, layA, dA, layB, &beta, dC, layC, dC, layC,
        &algos[a].algo, dWs, ws_bytes, 0);
    if (st != CUBLAS_STATUS_SUCCESS) continue;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int r = 0; r < 2; ++r) {
      cublasLtMatmul(lt, desc, &alpha, dB, layA, dA, layB, &beta, dC, layC, dC, layC,
                     &algos[a].algo, dWs, ws_bytes, 0);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (ms < best_ms) {
      best_ms = ms;
      best_idx = a;
    }
  }

  if (best_idx >= 0) {
    if (burn_ms > 0) {
      CUDA_CHECK(cudaEventRecord(ev0));
      float elapsed = 0.0f;
      while (elapsed < (float)burn_ms) {
        LT_CHECK(cublasLtMatmul(
            lt, desc, &alpha, dB, layA, dA, layB, &beta, dC, layC, dC, layC,
            &algos[best_idx].algo, dWs, ws_bytes, 0));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, ev0, ev1));
      }
      res.p50_ms = (double)elapsed;
      res.ok = true;
    } else {
      std::vector<double> samples;
      samples.reserve(iters);
      for (int i = 0; i < warmup + iters; ++i) {
        k_flush_l2<<<flush_grid, 256>>>(dFlush, flush_elems);
        CUDA_CHECK(cudaEventRecord(ev0));
        LT_CHECK(cublasLtMatmul(
            lt, desc, &alpha, dB, layA, dA, layB, &beta, dC, layC, dC, layC,
            &algos[best_idx].algo, dWs, ws_bytes, 0));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        if (i >= warmup) {
          float ms = 0.0f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
          samples.push_back((double)ms);
        }
      }
      double p50 = median(samples);
      double flops = 2.0 * (double)m * (double)n * (double)k;
      res.p50_ms = p50;
      res.tflops = (flops / (p50 * 1e-3)) / 1e12;
      res.ok = true;
    }
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(layA);
  cublasLtMatrixLayoutDestroy(layB);
  cublasLtMatrixLayoutDestroy(layC);
  cublasLtMatmulDescDestroy(desc);
  return res;
}

static std::vector<int> parse_ints(const char* s) {
  std::vector<int> out;
  const char* p = s;
  while (*p) {
    char* end = nullptr;
    long v = strtol(p, &end, 10);
    if (end == p) break;
    if (v > 0) out.push_back((int)v);
    p = (*end == ',') ? end + 1 : end;
  }
  return out;
}

int main(int argc, char** argv) {
  int device = 0;
  int n = 4096, k = 4096;
  int warmup = 4, iters = 12;
  int burn_ms = 0;
  std::vector<int> m_list = {16, 32, 64, 128, 256, 512, 2048, 8192};

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) device = atoi(argv[++i]);
    else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
    else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    else if (strcmp(argv[i], "--burn-ms") == 0 && i + 1 < argc) burn_ms = atoi(argv[++i]);
    else if (strcmp(argv[i], "--m-list") == 0 && i + 1 < argc) m_list = parse_ints(argv[++i]);
  }

  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int cc = prop.major * 10 + prop.minor;

  size_t l2_bytes = (size_t)prop.l2CacheSize;
  size_t free_mem = 0, total_mem = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

  int max_m = 4096;
  for (int m : m_list) max_m = std::max(max_m, m);
  size_t flush_bytes = std::min<size_t>(std::max<size_t>(256ULL << 20, l2_bytes * 8), free_mem / 5);
  size_t ws_bytes = 32ULL << 20;
  size_t max_a = (size_t)max_m * (size_t)k * 2;
  size_t max_b = (size_t)n * (size_t)k * 2;
  size_t max_c = (size_t)max_m * (size_t)n * 2;

  void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dWs = nullptr;
  uint4* dFlush = nullptr;
  float* dScale = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, max_a));
  CUDA_CHECK(cudaMalloc(&dB, max_b));
  CUDA_CHECK(cudaMalloc(&dC, max_c));
  CUDA_CHECK(cudaMalloc(&dWs, ws_bytes));
  CUDA_CHECK(cudaMalloc(&dFlush, flush_bytes));
  CUDA_CHECK(cudaMalloc(&dScale, sizeof(float)));
  // Non-zero benign bit pattern (0x3c -> ~small finite float/bf16/fp8, avoids NaN/Inf).
  CUDA_CHECK(cudaMemset(dA, 0x3c, max_a));
  CUDA_CHECK(cudaMemset(dB, 0x3c, max_b));
  CUDA_CHECK(cudaMemset(dC, 0x00, max_c));
  float one = 1.0f;
  CUDA_CHECK(cudaMemcpy(dScale, &one, sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());

  cublasLtHandle_t lt = nullptr;
  LT_CHECK(cublasLtCreate(&lt));

  int flush_grid = prop.multiProcessorCount * 16;
  size_t flush_elems = flush_bytes / sizeof(uint4);

  const GemmSpec specs[] = {
      {"bf16", CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, 2, 2, 2, false, 80},
      {"fp16", CUDA_R_16F,  CUDA_R_16F,  CUDA_R_16F,  CUBLAS_COMPUTE_32F, 2, 2, 2, false, 70},
      {"fp8",  CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F, 1, 1, 2, true, 89},
  };

  // Tensor Core TDP burn mode (prefers FP8 on SM89+, else BF16 on SM80+, else FP16).
  if (burn_ms > 0) {
    const GemmSpec& bsp = (cc >= 89) ? specs[2] : (cc >= 80 ? specs[0] : specs[1]);
    GemmResult r = run_gemm_shape(lt, bsp, 4096, n, k, dA, dB, dC, dWs, ws_bytes,
                                  dScale, dFlush, flush_elems, flush_grid, 0, 0, burn_ms);
    printf("{\"burn_dtype\": \"%s\", \"burn_elapsed_ms\": %.1f, \"ok\": %s}\n",
           bsp.name, r.p50_ms, r.ok ? "true" : "false");
  } else {
    printf("{\n  \"source\": \"cublasLt\",\n  \"gemm_sol_tflops\": {\n");
    bool first_dt = true;
    for (const auto& sp : specs) {
      if (cc < sp.min_cc) continue;
      std::vector<GemmResult> ok_rows;
      for (int m : m_list) {
        GemmResult r = run_gemm_shape(lt, sp, m, n, k, dA, dB, dC, dWs, ws_bytes,
                                      dScale, dFlush, flush_elems, flush_grid, warmup, iters, 0);
        if (r.ok) ok_rows.push_back(r);
      }
      if (ok_rows.empty()) continue;
      if (!first_dt) printf(",\n");
      first_dt = false;
      printf("    \"%s\": {\n      \"gemm\": [\n", sp.name);
      for (size_t i = 0; i < ok_rows.size(); ++i) {
        const auto& r = ok_rows[i];
        printf("        {\"m\": %d, \"n\": %d, \"k\": %d, \"tflops\": %.2f, \"p50_ms\": %.4f, \"source\": \"cublasLt\"}%s\n",
               r.m, r.n, r.k, r.tflops, r.p50_ms, (i + 1 < ok_rows.size()) ? "," : "");
      }
      printf("      ]\n    }");
    }
    printf("\n  }\n}\n");
  }

  cublasLtDestroy(lt);
  CUDA_CHECK(cudaFree(dScale));
  CUDA_CHECK(cudaFree(dFlush));
  CUDA_CHECK(cudaFree(dWs));
  CUDA_CHECK(cudaFree(dC));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dA));
  return 0;
}
