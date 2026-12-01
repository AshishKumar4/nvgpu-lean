// What fa3pro.cu's prologue spends before its first TMA issue (1900 cycles on a GH200): 132 CTAs of 384 threads;
// thread 0 reads the clock at its start (t0), after prefetching PF of the three tensor maps (prefetch.tensormap;
// PF 0, 1 or 3), after fence.proxy.async (FENCE=1) or none, after initializing three mbarriers and
// fence.mbarrier_init.release.cluster (INIT=1) or a plain shared store (INIT=0), after __syncthreads, and as it issues
// Q's first box; the consumers wait for Q. Prints per variant the median over CTAs of each stamp from t0 (median of 5),
// after an L2 flush (cold) and with the launch run before (l2).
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

template <int PF, int FENCE, int INIT>
__global__ void __launch_bounds__(384, 1) k(const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap kk,
                                         const __grid_constant__ CUtensorMap v, u64* r) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bars[3];
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0);
  u64* o = r + 8 * blockIdx.x;
  const unsigned base = smem_addr(smem);
  if (tid == 0) {
    const u64 t0 = clk();
    if (PF >= 1) pf(&q);
    if (PF >= 3) { pf(&kk); pf(&v); }
    const u64 t1 = clk();
    if (FENCE) asm volatile("fence.proxy.async;" ::: "memory");
    const u64 t2 = clk();
    if (INIT) {
      for (int i = 0; i < 3; ++i) mbar_init(smem_addr(&bars[i]), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    } else {
      for (int i = 0; i < 3; ++i) mbar_init(smem_addr(&bars[i]), 1);
    }
    const u64 t3 = clk();
    o[0] = t0; o[1] = t1 - t0; o[2] = t2 - t0; o[3] = t3 - t0;
  }
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      const u64 t4 = clk();
      const unsigned b0 = smem_addr(&bars[0]);
      mbar_expect_tx(b0, 32768); tma2d(base, &q, 0, blockIdx.x * 128, b0); tma2d(base + 16384, &q, 64, blockIdx.x * 128, b0);
      const u64 t5 = clk();
      o[4] = t4 - o[0]; o[5] = t5 - o[0];
    }
  } else if (tid == 128) {
    while (!mbar_try(smem_addr(&bars[0]), 0)) {}
    o[6] = clk() - o[0];
  }
}

typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
template <int PF, int FENCE, int INIT>
static void run(const CUtensorMap* m, u64* r, int warm, void (*flush)()) {
  auto f = k<PF, FENCE, INIT>;
  CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768 + 1024));
  const int ctas = 132;
  std::vector<double> v[6];
  std::vector<u64> h(8 * ctas);
  for (int rep = 0; rep < 5; ++rep) {
    if (warm) { f<<<ctas, 384, 32768 + 1024>>>(m[0], m[1], m[2], r); CK(cudaDeviceSynchronize()); }
    else flush();
    f<<<ctas, 384, 32768 + 1024>>>(m[0], m[1], m[2], r); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), r, 8 * 8 * ctas, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 6; ++j) {
      std::vector<double> x; for (int c = 0; c < ctas; ++c) x.push_back((double)h[8 * c + 1 + j]);
      v[j].push_back(median(x));
    }
  }
  printf("fa3pro2 pf=%d fence=%d init=%d mode=%s after_pf=%.0f after_fence=%.0f after_init=%.0f after_sync=%.0f after_issue=%.0f q=%.0f\n",
         PF, FENCE, INIT, warm ? "l2" : "cold", median(v[0]), median(v[1]), median(v[2]), median(v[3]), median(v[4]), median(v[5]));
}
#ifndef NOFLUSH
static Flusher* gflush;
static void doflush() { (*gflush)(); }
#else
static void doflush() {}
#endif
int main() {
#ifndef NOFLUSH
  Flusher fl; gflush = &fl;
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
  for (int i = 0; i < 3; ++i)
    if (((Encode)fn)(&m[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t[i], dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) return 1;
  for (int warm = 0; warm < 2; ++warm) {
    run<3, 1, 1>(m, r, warm, doflush);
    run<0, 1, 1>(m, r, warm, doflush);
    run<1, 1, 1>(m, r, warm, doflush);
    run<3, 0, 1>(m, r, warm, doflush);
    run<3, 1, 0>(m, r, warm, doflush);
    run<0, 0, 0>(m, r, warm, doflush);
  }
  return 0;
}
