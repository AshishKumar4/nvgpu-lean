// TMA bulk copies global -> shared. (1) One copy alone, cold (after an L2 flush) and L2-hot:
// issue -> mbarrier completion. (2) Every SM streams its contiguous share of 2 GB through a ring of
// K slots of S bytes, re-issuing each slot as soon as it completes: achieved bandwidth and the mean
// issue -> completion latency as a function of the bytes in flight per SM (Little's law).
#include "common.cuh"

constexpr int MAXSLOTS = 8;

__global__ void one_copy(const char* src, unsigned bytes, u64* r) {
  extern __shared__ __align__(128) char buf[];
  __shared__ __align__(8) u64 bar;
  const unsigned b = smem_addr(&bar);
  if (threadIdx.x) return;
  mbar_init(b, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  for (int p = 0; p < 2; ++p) {  // pass 0 from HBM, pass 1 from L2
    const u64 t0 = clk();
    mbar_expect_tx(b, bytes);
    bulk_g2s(smem_addr(buf), src, bytes, b);
    mbar_wait(b, p);
    r[p] = clk() - t0;
  }
}

__global__ void stream(const char* src, size_t perCta, unsigned slot, int slots, u64* r) {
  extern __shared__ __align__(128) char ring[];
  __shared__ __align__(8) u64 bars[MAXSLOTS];
  __shared__ u64 issued[MAXSLOTS];
  if (threadIdx.x) return;
  for (int k = 0; k < slots; ++k) mbar_init(smem_addr(&bars[k]), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const char* base = src + blockIdx.x * perCta;
  const size_t chunks = perCta / slot;
  u64 latency = 0;
  const u64 start = gtime();
  for (size_t c = 0; c < chunks + slots; ++c) {
    const int k = c % slots;
    const unsigned bar = smem_addr(&bars[k]);
    if (c >= (size_t)slots) {  // retire chunk c - slots before reusing its slot
      mbar_wait(bar, ((c - slots) / slots) & 1);
      latency += clk() - issued[k];
    }
    if (c < chunks) {
      issued[k] = clk();
      mbar_expect_tx(bar, slot);
      bulk_g2s(smem_addr(ring + (size_t)k * slot), base + c * slot, slot, bar);
    }
  }
  const u64 end = gtime();
  r[2 * blockIdx.x] = end - start;
  r[2 * blockIdx.x + 1] = latency / chunks;
}

int main() {
  Flusher flush;
  const size_t total = 2ull << 30;
  char* src; u64* r;
  CK(cudaMalloc(&src, total)); CK(cudaMemset(src, 1, total)); CK(cudaMalloc(&r, 2 * 264 * sizeof(u64)));
  CK(cudaFuncSetAttribute(one_copy, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  CK(cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  u64 h[2 * 264];
  for (unsigned bytes : {1024u, 4096u, 16384u, 36864u, 65536u}) {
    std::vector<double> cold, hot;
    for (int rep = 0; rep < 5; ++rep) {
      flush();
      one_copy<<<1, 32, bytes>>>(src, bytes, r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h, r, 16, cudaMemcpyDeviceToHost));
      cold.push_back((double)h[0]); hot.push_back((double)h[1]);
    }
    printf("tma one_copy bytes=%u cold=%.0f l2=%.0f\n", bytes, median(cold), median(hot));
  }
  for (int ctas : {132, 264})
    for (unsigned slot : {8192u, 16384u, 36864u})
      for (int slots : {1, 2, 3, 4, 6, 8}) {
        if ((size_t)slot * slots * (ctas / 132) > (200u << 10)) continue;
        const size_t perCta = (total / ctas) / slot * slot;
        flush();
        stream<<<ctas, 32, slot * slots>>>(src, perCta, slot, slots, r); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, r, 2 * ctas * sizeof(u64), cudaMemcpyDeviceToHost));
        std::vector<double> ns, lat;
        for (int c = 0; c < ctas; ++c) { ns.push_back((double)h[2 * c]); lat.push_back((double)h[2 * c + 1]); }
        const double slowest = *std::max_element(ns.begin(), ns.end());
        printf("tma stream ctas=%d slot=%u slots=%d inflight_per_sm_kb=%.0f tbps=%.3f lat_cycles=%.0f\n", ctas, slot,
               slots, slot * slots * (ctas / 132.0) / 1024.0, perCta * ctas / slowest / 1e3, median(lat));
      }
  return 0;
}
