// Every SM loading 32 KB from DRAM at once with bulk copies (one stage, one mbarrier), by how the
// SMs' bytes interleave: CTA c (of 132, one an SM) copies chunks of C bytes at
// k * 132 * C + c * C for k < 32768 / C, C from 32 KB (each CTA one contiguous block) down to 512 B;
// after an L2 flush. Prints per C the median over CTAs of the cycles from the first copy's issue to
// the mbarrier's completion, and their maximum; median of 5 launches.
#include "common.cuh"
#include <algorithm>

__global__ void k(const char* src, int chunk, u64* r) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bar;
  if (threadIdx.x) return;
  const unsigned b = smem_addr(&bar), dst = smem_addr(smem);
  mbar_init(b, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const int n = 32768 / chunk;
  const u64 t0 = clk();
  mbar_expect_tx(b, 32768);
  for (int j = 0; j < n; ++j)
    bulk_g2s(dst + j * chunk, src + ((size_t)j * gridDim.x + blockIdx.x) * chunk, chunk, b);
  mbar_wait(b, 0);
  r[blockIdx.x] = clk() - t0;
}

int main() {
  Flusher flush;
  const int ctas = 132;
  char* src; CK(cudaMalloc(&src, (size_t)ctas * 32768)); CK(cudaMemset(src, 1, (size_t)ctas * 32768));
  u64* r; CK(cudaMalloc(&r, 8 * ctas));
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
  std::vector<u64> h(ctas);
  for (int chunk : {32768, 8192, 2048, 512}) {
    std::vector<double> med, mx;
    for (int rep = 0; rep < 5; ++rep) {
      flush();
      k<<<ctas, 32, 32768>>>(src, chunk, r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * ctas, cudaMemcpyDeviceToHost));
      std::vector<double> c(h.begin(), h.end());
      med.push_back(median(c)); mx.push_back(*std::max_element(c.begin(), c.end()));
    }
    printf("dramload chunk=%d median_cycles=%.0f max_cycles=%.0f\n", chunk, median(med), median(mx));
  }
  return 0;
}
