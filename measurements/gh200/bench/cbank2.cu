// What a kernel's first prefetch.tensormap costs apart from the constant load before it: thread 0 of each CTA (32
// threads; 1 CTA, or 132, one an SM) reads the clock, then takes the generic address of its __grid_constant__
// tensor-map parameters (ULDC of c[0x0][0x198], a line below the parameters) and stores it to shared memory (the
// store waits for it), then prefetches the first map (UTMACCTL.PF), the second, the third, and reads a parameter
// word past the maps and a __constant__ word (bank 3), each used before the next clock read. Cycles of each step, the
// median over CTAs; median of 7 launches, each after the one before.
#include "common.cuh"
#include <algorithm>
#include <cuda.h>
__constant__ unsigned cdata[64];
__device__ __forceinline__ void pf(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];" :: "l"(m) : "memory"); }
__shared__ volatile unsigned long long sink;
__device__ __forceinline__ void use64(unsigned long long v) { asm volatile("st.volatile.shared.u64 [%0], %1;" :: "r"(smem_addr((const void*)&sink)), "l"(v) : "memory"); }
__global__ void k(const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap kk,
                  const __grid_constant__ CUtensorMap v, u64* r, unsigned idx) {
  if (threadIdx.x) return;
  const u64 t0 = clk();
  use64((unsigned long long)&q);
  const u64 t1 = clk();
  pf(&q);
  const u64 t2 = clk();
  pf(&kk);
  const u64 t3 = clk();
  pf(&v);
  const u64 t4 = clk();
  use64(idx);
  const u64 t5 = clk();
  use64(cdata[idx & 63]);
  const u64 t6 = clk();
  u64* o = r + 8 * blockIdx.x;
  o[0] = t1 - t0; o[1] = t2 - t1; o[2] = t3 - t2; o[3] = t4 - t3; o[4] = t5 - t4; o[5] = t6 - t5;
}
typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
int main() {
  const size_t rows = 132 * 128;
  void* t[3]; for (int i = 0; i < 3; ++i) { CK(cudaMalloc(&t[i], rows * 256)); CK(cudaMemset(t[i], 1, rows * 256)); }
  u64* r; CK(cudaMalloc(&r, 8 * 8 * 132));
  unsigned h0[64] = {0}; CK(cudaMemcpyToSymbol(cdata, h0, sizeof h0));
  void* fn = nullptr; cudaDriverEntryPointQueryResult qr;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &qr);
  if (!fn) { printf("no cuTensorMapEncodeTiled\n"); return 1; }
  CUtensorMap m[3];
  cuuint64_t dims[2] = {128, rows}, strides[1] = {256};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  for (int i = 0; i < 3; ++i)
    if (((Encode)fn)(&m[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t[i], dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) return 1;
  std::vector<u64> h(8 * 132);
  for (int grid : {1, 132}) {
    std::vector<double> v[6];
    for (int rep = 0; rep < 9; ++rep) {
      k<<<grid, 32>>>(m[0], m[1], m[2], r, 0u); CK(cudaDeviceSynchronize());
      if (rep < 2) continue;
      CK(cudaMemcpy(h.data(), r, 8 * 8 * grid, cudaMemcpyDeviceToHost));
      for (int j = 0; j < 6; ++j) { std::vector<double> x; for (int c = 0; c < grid; ++c) x.push_back((double)h[8 * c + j]); v[j].push_back(median(x)); }
    }
    printf("cbank2 grid=%d param_base=%.0f pf1=%.0f pf2=%.0f pf3=%.0f param_word=%.0f const_bank3=%.0f\n", grid,
           median(v[0]), median(v[1]), median(v[2]), median(v[3]), median(v[4]), median(v[5]));
  }
  return 0;
}
