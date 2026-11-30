// Non-roofline microarchitectural floor microbenchmark:
//   1. Standalone empty launch and CUDA Graph node overhead (us)
//   2. Indirect gather MIO/LSU issue ceiling (L2-warm) and HBM-cold gather bandwidth
//   3. Optional sustained compute burn (--burn-ms) for TDP clock sampling
//
// Build: nvcc -O3 -arch=sm_XX microarch_bench.cu -o microarch_bench

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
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

__global__ void k_empty() {}

__global__ void k_flush_l2(uint4* __restrict__ buf, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint4 v = make_uint4(0x13579bdfu, 0x2468ace0u, 0x55aa55aau, 0xaa55aa55u);
  for (size_t i = idx; i < n; i += stride) {
    buf[i] = v;
  }
}

// Each thread issues `iters` indirect scalar 32-bit gathers using a linear-congruential
// index progression masked to `mask` (power-of-two table size - 1).
__global__ void k_gather(const uint32_t* __restrict__ table, uint32_t mask,
                         int iters, uint32_t* __restrict__ sink) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t idx = (tid * 2654435761u) & mask;
  uint32_t acc = 0;
#pragma unroll 4
  for (int i = 0; i < iters; ++i) {
    uint32_t v = __ldg(table + idx);
    acc ^= v;
    idx = (idx * 1664525u + 1013904223u) & mask;
  }
  if (acc == 0xdeadbeefu && threadIdx.x == 0) {
    sink[blockIdx.x] = acc;
  }
}

// Heavy FP32 FMA burn kernel to push GPU into sustained TDP clock state.
__global__ void k_tdp_burn(float* __restrict__ sink, int loops) {
  float a = 1.0001f + (float)threadIdx.x * 1e-4f;
  float b = 0.9999f;
  float c = 0.5f;
  float d = 1.5f;
  for (int i = 0; i < loops; ++i) {
    a = fmaf(a, b, c);
    b = fmaf(b, c, d);
    c = fmaf(c, d, a);
    d = fmaf(d, a, b);
  }
  if (a == 123456.789f && threadIdx.x == 0) {
    sink[blockIdx.x] = a + b + c + d;
  }
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  int device = 0;
  int burn_ms = 0;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) {
      device = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--burn-ms") == 0 && i + 1 < argc) {
      burn_ms = atoi(argv[++i]);
    }
  }

  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  // Optional standalone burn mode for external TDP clock sampling.
  if (burn_ms > 0) {
    float* d_sink = nullptr;
    int grid = prop.multiProcessorCount * 8;
    CUDA_CHECK(cudaMalloc(&d_sink, (size_t)grid * sizeof(float)));
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    float elapsed = 0.0f;
    while (elapsed < (float)burn_ms) {
      k_tdp_burn<<<grid, 256>>>(d_sink, 40000);
      CUDA_CHECK(cudaEventRecord(t1));
      CUDA_CHECK(cudaEventSynchronize(t1));
      CUDA_CHECK(cudaEventElapsedTime(&elapsed, t0, t1));
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_sink));
    printf("{\"burn_elapsed_ms\": %.1f}\n", elapsed);
    return 0;
  }

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // 1. Standalone launch overhead (batch of 256 empty kernels).
  const int kBatch = 256;
  std::vector<double> launch_us;
  for (int rep = 0; rep < 25; ++rep) {
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int k = 0; k < kBatch; ++k) k_empty<<<1, 1>>>();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 5) launch_us.push_back((ms * 1000.0) / kBatch);
  }

  // 2. CUDA Graph per-node overhead (256 empty nodes captured into a graph).
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int k = 0; k < kBatch; ++k) k_empty<<<1, 1, 0, stream>>>();
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  std::vector<double> graph_us;
  for (int rep = 0; rep < 25; ++rep) {
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 5) graph_us.push_back((ms * 1000.0) / kBatch);
  }
  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));

  // 3. Indirect gather: L2-resident (MIO/LSU bound) vs HBM-cold.
  size_t l2_bytes = (size_t)prop.l2CacheSize;
  size_t warm_bytes = 1ULL << 20;  // 1 MiB fits comfortably in L2
  while (warm_bytes * 4 < l2_bytes && warm_bytes < (16ULL << 20)) {
    warm_bytes <<= 1;
  }
  size_t cold_bytes = 256ULL << 20;  // 256 MiB exceeds L2
  while (cold_bytes < l2_bytes * 4 && cold_bytes < (1024ULL << 20)) {
    cold_bytes <<= 1;
  }
  size_t free_mem = 0, total_mem = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
  if (cold_bytes > free_mem / 3) cold_bytes = 128ULL << 20;

  uint32_t* d_table = nullptr;
  uint32_t* d_sink = nullptr;
  uint4* d_flush = nullptr;
  size_t flush_bytes = std::min<size_t>(std::max<size_t>(256ULL << 20, l2_bytes * 8), free_mem / 4);
  int grid = prop.multiProcessorCount * 16;
  int block = 256;
  int gather_iters = 512;

  CUDA_CHECK(cudaMalloc(&d_table, cold_bytes));
  CUDA_CHECK(cudaMalloc(&d_sink, (size_t)grid * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
  CUDA_CHECK(cudaMemset(d_table, 0x11, cold_bytes));
  CUDA_CHECK(cudaDeviceSynchronize());

  double total_gathers = (double)grid * block * gather_iters;
  uint32_t warm_mask = (uint32_t)((warm_bytes / sizeof(uint32_t)) - 1);
  uint32_t cold_mask = (uint32_t)((cold_bytes / sizeof(uint32_t)) - 1);

  std::vector<double> warm_ms;
  for (int rep = 0; rep < 15; ++rep) {
    CUDA_CHECK(cudaEventRecord(ev0));
    k_gather<<<grid, block>>>(d_table, warm_mask, gather_iters, d_sink);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 3) warm_ms.push_back((double)ms);
  }

  std::vector<double> cold_ms;
  size_t flush_elems = flush_bytes / sizeof(uint4);
  for (int rep = 0; rep < 12; ++rep) {
    k_flush_l2<<<grid, 256>>>(d_flush, flush_elems);
    CUDA_CHECK(cudaEventRecord(ev0));
    k_gather<<<grid, block>>>(d_table, cold_mask, gather_iters / 4, d_sink);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (rep >= 2) cold_ms.push_back((double)ms);
  }

  double p50_warm_ms = median(warm_ms);
  double p50_cold_ms = median(cold_ms);
  double warm_gops = (total_gathers / (p50_warm_ms * 1e-3)) / 1e9;
  double cold_gops = ((total_gathers / 4.0) / (p50_cold_ms * 1e-3)) / 1e9;

  printf("{\n");
  printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
  printf("  \"launch_overhead_us\": %.3f,\n", median(launch_us));
  printf("  \"graph_node_overhead_us\": %.3f,\n", median(graph_us));
  printf("  \"gather_l2_gops\": %.2f,\n", warm_gops);
  printf("  \"gather_l2_table_mib\": %.1f,\n", (double)warm_bytes / (1024.0 * 1024.0));
  printf("  \"gather_hbm_gops\": %.2f,\n", cold_gops);
  printf("  \"gather_hbm_table_mib\": %.1f,\n", (double)cold_bytes / (1024.0 * 1024.0));
  printf("  \"gather_hbm_effective_gbps\": %.2f\n", cold_gops * 4.0);
  printf("}\n");

  CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_table));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  return 0;
}
