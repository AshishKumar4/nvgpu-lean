// TMA tensor loads in FlashAttention-3's shape: a 2D bf16 tensor 128 columns wide, tiles of 128 rows
// loaded as two 64-column boxes (128-byte swizzle, 16 KB each) into shared memory, one thread of each
// CTA issuing, an mbarrier per stage. Serial: each tile waited for before the next (latency);
// staged: S stages kept in flight, a tile waited for S tiles after its issue (throughput). One CTA
// and 132 (one an SM, each its own rows), after an L2 flush (cold) and again (warm, the same rows
// read by the previous launch). Prints the median over CTAs of cycles per tile, median of 5 runs.
#include "common.cuh"
#include <cuda.h>
#include <algorithm>

__device__ __forceinline__ void tma2d(unsigned dst, const CUtensorMap* m, int c0, int c1, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

template <int BULK>
__global__ void k(const __grid_constant__ CUtensorMap map, int tiles, int stages, u64* r, const char* src) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bars[4];
  if (threadIdx.x) return;
  const unsigned base = smem_addr(smem);
  for (int s = 0; s < stages; ++s) mbar_init(smem_addr(&bars[s]), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const int row0 = blockIdx.x * tiles * 128;
  unsigned phase[4] = {0, 0, 0, 0};
  auto issue = [&](int t) {
    const int s = t % stages; const unsigned b = smem_addr(&bars[s]); const unsigned dst = base + s * 32768;
    mbar_expect_tx(b, 32768);
    if (BULK) {
      // The same 32 KB as two bulk copies of contiguous rows (no swizzle, no tensor map).
      const char* g = src + (size_t)(row0 + 128 * t) * 256;
      bulk_g2s(dst, g, 16384, b);
      bulk_g2s(dst + 16384, g + 16384, 16384, b);
    } else {
      tma2d(dst, &map, 0, row0 + 128 * t, b);
      tma2d(dst + 16384, &map, 64, row0 + 128 * t, b);
    }
  };
  const u64 t0 = clk();
  for (int t = 0; t < stages && t < tiles; ++t) issue(t);
  for (int t = 0; t < tiles; ++t) {
    const int s = t % stages;
    mbar_wait(smem_addr(&bars[s]), phase[s]); phase[s] ^= 1;
    if (t + stages < tiles) issue(t + stages);
  }
  r[blockIdx.x] = clk() - t0;
}

typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

int main() {
#ifndef NOFLUSH
  Flusher flush;
#endif
#ifndef TILES
#define TILES 16
#endif
  const int tiles = TILES, ctas = 132;
  const size_t rows = (size_t)ctas * tiles * 128;
  void* t; CK(cudaMalloc(&t, rows * 256)); CK(cudaMemset(t, 1, rows * 256));
  u64* r; CK(cudaMalloc(&r, 8 * ctas));
  void* fn = nullptr; cudaDriverEntryPointQueryResult q;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
  if (!fn) { printf("no cuTensorMapEncodeTiled\n"); return 1; }
  CUtensorMap map;
  cuuint64_t dims[2] = {128, rows}, strides[1] = {256};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  CUresult e = ((Encode)fn)(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t, dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e) { printf("encode %d\n", (int)e); return 1; }
  CK(cudaFuncSetAttribute(k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 32768));
  CK(cudaFuncSetAttribute(k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 32768));
  std::vector<u64> h(ctas);
  for (int bulk = 0; bulk < 2; ++bulk) for (int grid : {1, ctas}) for (int stages : {1, 2, 4}) for (int warm = 0; warm < 2; ++warm) {
    auto f = bulk ? k<1> : k<0>;
    std::vector<double> v;
    for (int rep = 0; rep < 5; ++rep) {
#ifndef NOFLUSH
      flush();
#endif
      if (warm) { f<<<grid, 32, stages * 32768>>>(map, tiles, stages, r, (const char*)t); CK(cudaDeviceSynchronize()); }
      f<<<grid, 32, stages * 32768>>>(map, tiles, stages, r, (const char*)t); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * grid, cudaMemcpyDeviceToHost));
      std::vector<double> c(h.begin(), h.begin() + grid); v.push_back(median(c) / tiles);
    }
    printf("tmald %s ctas=%d stages=%d mode=%s cycles_per_tile=%.1f\n", bulk ? "bulk" : "tensor", grid, stages, warm ? "warm" : "cold", median(v));
  }
  return 0;
}
