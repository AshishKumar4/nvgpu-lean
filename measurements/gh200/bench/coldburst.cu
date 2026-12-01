// A kernel's first loads, as FlashAttention-3's forward makes them: every one of 132 CTAs (one per
// SM) copies `bytes` into shared memory with bulk copies at its start and times issue to completion
// (cycles), over CTAs the median and the largest. What the CTAs share: nothing (own), the FA3 shape
// (fa3: a 3/7 share its own, the rest one of 16 regions each eight CTAs read), or everything (all).
// After an L2 flush (cold) and again from L2 (l2).
#include "common.cuh"
#include <algorithm>

__global__ void burst(const char* own, const char* shared, unsigned bytes, int share, u64* r) {
  extern __shared__ __align__(128) char buf[];
  __shared__ __align__(8) u64 bar;
  const unsigned b = smem_addr(&bar);
  if (threadIdx.x) return;
  mbar_init(b, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const u64 t0 = clk();
  mbar_expect_tx(b, bytes);
  if (share == 0) {
    bulk_g2s(smem_addr(buf), own + (size_t)blockIdx.x * bytes, bytes, b);
  } else if (share == 1) {
    const unsigned mine = bytes / 7 * 3 / 128 * 128, rest = bytes - mine;
    bulk_g2s(smem_addr(buf), own + (size_t)blockIdx.x * mine, mine, b);
    bulk_g2s(smem_addr(buf) + mine, shared + (size_t)(blockIdx.x % 16) * rest, rest, b);
  } else {
    bulk_g2s(smem_addr(buf), shared, bytes, b);
  }
  mbar_wait(b, 0);
  r[blockIdx.x] = clk() - t0;
}

int main() {
  Flusher flush;
  const int ctas = 132;
  const size_t region = 32u << 20, total = 1ull << 30;
  char* src; u64* r;
  CK(cudaMalloc(&src, total)); CK(cudaMemset(src, 1, total)); CK(cudaMalloc(&r, ctas * 8));
  CK(cudaFuncSetAttribute(burst, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
  std::vector<u64> h(ctas);
  const char* shares[3] = {"own", "fa3", "all"};
  int slot = 0;
  for (unsigned bytes : {16384u, 57344u, 131072u})
    for (int share = 0; share < 3; ++share)
      for (int l2 = 0; l2 < 2; ++l2) {
        std::vector<double> med, mx;
        for (int rep = 0; rep < 9; ++rep, ++slot) {
          char* own = src + (size_t)(slot % 14) * 2 * region;
          char* shared = own + region;
          if (l2) { burst<<<ctas, 32, bytes>>>(own, shared, bytes, share, r); CK(cudaDeviceSynchronize()); }
          else flush();
          burst<<<ctas, 32, bytes>>>(own, shared, bytes, share, r); CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(h.data(), r, ctas * 8, cudaMemcpyDeviceToHost));
          std::vector<double> c(h.begin(), h.end());
          std::sort(c.begin(), c.end());
          med.push_back(c[ctas / 2]); mx.push_back(c.back());
        }
        printf("coldburst bytes=%u share=%s mode=%s median_cycles=%.0f max_cycles=%.0f\n", bytes, shares[share],
               l2 ? "l2" : "cold", median(med), median(mx));
      }
  return 0;
}
