// Why fa3pro.cu's producer issues its first TMA 1900 cycles after thread 0 starts where fa3pro2.cu's same prologue
// takes 570: by the CTA's dynamic shared memory (33, 98, 164, 225 KB). 132 CTAs of 384 threads; each warp's lane 0
// stamps the clock first thing; thread 0 prefetches three tensor maps, initializes three mbarriers, then
// __syncthreads, a stamp, Q's TMA (32 KB), and thread 128 stamps Q's arrival. Per size, the median over CTAs of: the
// last warp's start after the first's, thread 0's stamp after __syncthreads, and Q's arrival (cycles from the first
// warp's start); median of 5 launches each after an L2 flush.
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
  const u64 t0 = clk();
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  u64* o = r + 16 * blockIdx.x;
  if (tid % 32 == 0) o[tid / 32] = t0;
  const unsigned base = smem_addr(smem);
  if (tid == 0) {
    pf(&q); pf(&kk); pf(&v);
    for (int i = 0; i < 3; ++i) mbar_init(smem_addr(&bars[i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      o[12] = clk();
      const unsigned b0 = smem_addr(&bars[0]);
      mbar_expect_tx(b0, 32768); tma2d(base, &q, 0, blockIdx.x * 128, b0); tma2d(base + 16384, &q, 64, blockIdx.x * 128, b0);
    }
  } else if (tid == 128) {
    while (!mbar_try(smem_addr(&bars[0]), 0)) {}
    o[13] = clk();
  }
}

typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
int main() {
#ifndef NOFLUSH
  Flusher flush;
#else
  auto flush = [] {};
#endif
  const int ctas = 132;
  const size_t rows = (size_t)ctas * 128;
  void* t[3]; for (int i = 0; i < 3; ++i) { CK(cudaMalloc(&t[i], rows * 256)); CK(cudaMemset(t[i], 1, rows * 256)); }
  u64* r; CK(cudaMalloc(&r, 8 * 16 * ctas));
  void* fn = nullptr; cudaDriverEntryPointQueryResult qr;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &qr);
  if (!fn) { printf("no cuTensorMapEncodeTiled\n"); return 1; }
  CUtensorMap m[3];
  cuuint64_t dims[2] = {128, rows}, strides[1] = {256};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  for (int i = 0; i < 3; ++i)
    if (((Encode)fn)(&m[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t[i], dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) return 1;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 225 * 1024));
  std::vector<u64> h(16 * ctas);
  for (int kb : {33, 98, 164, 225}) {
    std::vector<double> spread, sync, qa;
    for (int rep = 0; rep < 5; ++rep) {
      flush();
      k<<<ctas, 384, kb * 1024>>>(m[0], m[1], m[2], r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * 16 * ctas, cudaMemcpyDeviceToHost));
      std::vector<double> a, b, c;
      for (int x = 0; x < ctas; ++x) {
        const u64* w = &h[16 * x];
        u64 lo = w[0], hi = w[0];
        for (int j = 1; j < 12; ++j) { lo = std::min(lo, w[j]); hi = std::max(hi, w[j]); }
        a.push_back(hi - lo); b.push_back(w[12] - lo); c.push_back(w[13] - lo);
      }
      spread.push_back(median(a)); sync.push_back(median(b)); qa.push_back(median(c));
    }
    printf("fa3pro3 smem_kb=%d warp_spread=%.0f after_sync=%.0f q=%.0f\n", kb, median(spread), median(sync), median(qa));
  }
  return 0;
}
