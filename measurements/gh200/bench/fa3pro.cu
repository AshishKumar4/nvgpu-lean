// FlashAttention-3's forward prologue in miniature: 132 CTAs (one an SM) of 384 threads, a producer warpgroup and
// two consumer warpgroups. The producer's elected thread prefetches its three tensor maps, initializes the Q, K and V
// mbarriers, and issues Q (128 rows of a 128-column bf16 tensor, two 64-column boxes, 32 KB), then K and V (32 KB
// each); the consumers wait for Q. Per CTA: cycles from thread 0's start to the producer's first TMA issue, to Q's
// arrival as the consumers see it, and to K's and V's; quantiles over the CTAs, median of 5. After an L2 flush (cold)
// or the launch run once before (l2).
#include "common.cuh"
#include <algorithm>
#include <cuda.h>

__device__ __forceinline__ void tma2d(unsigned dst, const CUtensorMap* m, int c0, int c1, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void pf(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];" :: "l"(m) : "memory"); }
__device__ __forceinline__ unsigned mbar_try(unsigned bar, unsigned parity) {
  unsigned ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}

__global__ void __launch_bounds__(384, 1) k(const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap kk,
                                         const __grid_constant__ CUtensorMap v, u64* r) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bars[3];
  __shared__ u64 t0s;
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  const u64 t0 = clk();
  if (tid == 0) t0s = t0;
  const unsigned base = smem_addr(smem);
  if (tid == 0) {
    pf(&q); pf(&kk); pf(&v);
    for (int i = 0; i < 3; ++i) mbar_init(smem_addr(&bars[i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int row = blockIdx.x * 128;
  if (wg == 0) {
    if (tid == 0) {
      const u64 ti = clk();
      const unsigned b0 = smem_addr(&bars[0]), b1 = smem_addr(&bars[1]), b2 = smem_addr(&bars[2]);
      mbar_expect_tx(b0, 32768); tma2d(base, &q, 0, row, b0); tma2d(base + 16384, &q, 64, row, b0);
      mbar_expect_tx(b1, 32768); tma2d(base + 32768, &kk, 0, row, b1); tma2d(base + 49152, &kk, 64, row, b1);
      mbar_expect_tx(b2, 32768); tma2d(base + 65536, &v, 0, row, b2); tma2d(base + 81920, &v, 64, row, b2);
      r[8 * blockIdx.x + 1] = ti;
    }
  } else {
    const unsigned b0 = smem_addr(&bars[0]);
    while (!mbar_try(b0, 0)) {}
    const u64 tq = clk();
    if (tid == 128) {
      r[8 * blockIdx.x + 2] = tq;
      while (!mbar_try(smem_addr(&bars[1]), 0)) {}
      r[8 * blockIdx.x + 3] = clk();
      while (!mbar_try(smem_addr(&bars[2]), 0)) {}
      r[8 * blockIdx.x + 4] = clk();
    }
  }
  if (tid == 0) r[8 * blockIdx.x] = t0s;
}

typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static const double qs[7] = {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1};
static void quant(const char* tag, std::vector<std::vector<double>>& runs) {
  printf("%s", tag);
  const char* nm[7] = {"min", "p10", "p25", "p50", "p75", "p90", "max"};
  for (int qi = 0; qi < 7; ++qi) {
    std::vector<double> v;
    for (auto& x : runs) { std::sort(x.begin(), x.end()); v.push_back(x[(size_t)(qs[qi] * (x.size() - 1) + 0.5)]); }
    printf(" %s=%.0f", nm[qi], median(v));
  }
  printf("\n");
}
int main() {
#ifndef NOFLUSH
  Flusher flush;
#else
  auto flush = [] {};
#endif
  const int ctas = 132;
  const size_t rows = (size_t)ctas * 128;
  void* t[3]; for (int i = 0; i < 3; ++i) { CK(cudaMalloc(&t[i], rows * 256)); CK(cudaMemset(t[i], 1, rows * 256)); }
  u64* r; CK(cudaMalloc(&r, 8 * 8 * ctas));
  void* fn = nullptr; cudaDriverEntryPointQueryResult qr;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &qr);
  if (!fn) { printf("no cuTensorMapEncodeTiled\n"); return 1; }
  CUtensorMap m[3];
  cuuint64_t dims[2] = {128, rows}, strides[1] = {256};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  for (int i = 0; i < 3; ++i) {
    CUresult e = ((Encode)fn)(&m[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t[i], dims, strides, box, es,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (e) { printf("encode %d\n", (int)e); return 1; }
  }
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 + 1024));
  std::vector<u64> h(8 * ctas);
  for (int warm = 0; warm < 2; ++warm) {
    auto f = k;
    std::vector<std::vector<double>> iss, qa, ka, va;
    for (int rep = 0; rep < 5; ++rep) {
      if (warm) { f<<<ctas, 384, 98304 + 1024>>>(m[0], m[1], m[2], r); CK(cudaDeviceSynchronize()); }
      else flush();
      f<<<ctas, 384, 98304 + 1024>>>(m[0], m[1], m[2], r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * 8 * ctas, cudaMemcpyDeviceToHost));
      std::vector<double> a, b, c, d;
      for (int x = 0; x < ctas; ++x) {
        const u64* w = &h[8 * x];
        a.push_back(w[1] - w[0]); b.push_back(w[2] - w[0]); c.push_back(w[3] - w[0]); d.push_back(w[4] - w[0]);
      }
      iss.push_back(a); qa.push_back(b); ka.push_back(c); va.push_back(d);
    }
    char tag[96];
    const char* md = warm ? "l2" : "cold";
    snprintf(tag, sizeof tag, "fa3pro mode=%s issue", md); quant(tag, iss);
    snprintf(tag, sizeof tag, "fa3pro mode=%s q", md); quant(tag, qa);
    snprintf(tag, sizeof tag, "fa3pro mode=%s k", md); quant(tag, ka);
    snprintf(tag, sizeof tag, "fa3pro mode=%s v", md); quant(tag, va);
  }
  return 0;
}
