// How 132 SMs' DRAM requests are served when all start at once: per CTA (one an SM, 32 threads, thread 0
// working) the start and end of its loads on the global timer (ns, shared by all SMs) and in its own clock.
// Part 1, one 32 KB bulk copy a CTA of its own bytes, after an L2 flush: (cold) as the kernel's first
// global access; (ldfar) after a lone load from another allocation; (ldnear) after a lone load 1 MB past
// its bytes, in the same allocation; (l2) the launch run once before, no flush. Part 2, tmald2.cu's bulk
// kernel (4 tiles of 32 KB, two 16 KB copies a tile) with 1 and 2 stages after a flush: per tile its
// completion in clock cycles from the CTA's first issue. Prints quantiles over the 132 CTAs (median of 5
// launches of each quantile).
#include "common.cuh"
#include <algorithm>

__global__ void burst(const char* src, const unsigned* other, int mode, u64* r) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bar;
  if (threadIdx.x) return;
  const unsigned b = smem_addr(&bar);
  mbar_init(b, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const char* mine = src + (size_t)blockIdx.x * 32768;
  unsigned v = 0;
  if (mode == 1) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(other) : "memory");
  if (mode == 2) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(mine + (1 << 20) + 132 * 32768) : "memory");
  const u64 g0 = gtime(), t0 = clk();
  mbar_expect_tx(b, 32768);
  bulk_g2s(smem_addr(smem), mine + (v == 12345), 32768, b);
  mbar_wait(b, 0);
  const u64 t1 = clk(), g1 = gtime();
  r[4 * blockIdx.x] = g0; r[4 * blockIdx.x + 1] = g1; r[4 * blockIdx.x + 2] = t1 - t0;
}

__global__ void tiles(int stages, u64* r, const char* src) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) u64 bars[4];
  if (threadIdx.x) return;
  const unsigned base = smem_addr(smem);
  for (int s = 0; s < stages; ++s) mbar_init(smem_addr(&bars[s]), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const int row0 = blockIdx.x * 4 * 128;
  unsigned phase[4] = {0, 0, 0, 0};
  auto issue = [&](int t) {
    const int s = t % stages; const unsigned b = smem_addr(&bars[s]); const unsigned dst = base + s * 32768;
    mbar_expect_tx(b, 32768);
    const char* g = src + (size_t)(row0 + 128 * t) * 256;
    bulk_g2s(dst, g, 16384, b);
    bulk_g2s(dst + 16384, g + 16384, 16384, b);
  };
  const u64 t0 = clk();
  for (int t = 0; t < stages && t < 4; ++t) issue(t);
  for (int t = 0; t < 4; ++t) {
    const int s = t % stages;
    mbar_wait(smem_addr(&bars[s]), phase[s]); phase[s] ^= 1;
    r[8 * blockIdx.x + t] = clk() - t0;
    if (t + stages < 4) issue(t + stages);
  }
}

static const double qs[7] = {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1};
static void quant(const char* tag, std::vector<std::vector<double>>& runs) {
  // runs: per launch, the 132 values; print per quantile the median over launches.
  printf("%s", tag);
  const char* nm[7] = {"min", "p10", "p25", "p50", "p75", "p90", "max"};
  for (int q = 0; q < 7; ++q) {
    std::vector<double> v;
    for (auto& x : runs) { std::sort(x.begin(), x.end()); v.push_back(x[(size_t)(qs[q] * (x.size() - 1) + 0.5)]); }
    printf(" %s=%.0f", nm[q], median(v));
  }
  printf("\n");
}

int main() {
  Flusher flush;
  const int ctas = 132;
  const size_t total = 64ull << 20;
  char* src; unsigned* other; u64* r;
  CK(cudaMalloc(&src, total)); CK(cudaMemset(src, 1, total));
  CK(cudaMalloc(&other, 4096)); CK(cudaMemset(other, 0, 4096));
  CK(cudaMalloc(&r, 8 * 8 * ctas));
  CK(cudaFuncSetAttribute(burst, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
  CK(cudaFuncSetAttribute(tiles, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
  std::vector<u64> h(8 * ctas);
  const char* modes[4] = {"cold", "ldfar", "ldnear", "l2"};
  for (int mode = 0; mode < 4; ++mode) {
    std::vector<std::vector<double>> dur, end, start;
    for (int rep = 0; rep < 5; ++rep) {
      if (mode == 3) { burst<<<ctas, 32, 32768>>>(src, other, 0, r); CK(cudaDeviceSynchronize()); }
      else flush();
      burst<<<ctas, 32, 32768>>>(src, other, mode == 3 ? 0 : mode, r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * 4 * ctas, cudaMemcpyDeviceToHost));
      u64 g = ~0ull; for (int c = 0; c < ctas; ++c) g = std::min(g, h[4 * c]);
      std::vector<double> d, e, s;
      for (int c = 0; c < ctas; ++c) { d.push_back(h[4 * c + 2]); e.push_back(h[4 * c + 1] - g); s.push_back(h[4 * c] - g); }
      dur.push_back(d); end.push_back(e); start.push_back(s);
    }
    char tag[96];
    snprintf(tag, sizeof tag, "dramq burst mode=%s cycles", modes[mode]); quant(tag, dur);
    snprintf(tag, sizeof tag, "dramq burst mode=%s start_ns", modes[mode]); quant(tag, start);
    snprintf(tag, sizeof tag, "dramq burst mode=%s end_ns", modes[mode]); quant(tag, end);
  }
  for (int stages = 1; stages <= 2; ++stages) {
    std::vector<std::vector<double>> tl[4];
    for (int rep = 0; rep < 5; ++rep) {
      flush();
      tiles<<<ctas, 32, stages * 32768>>>(stages, r, src); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * 8 * ctas, cudaMemcpyDeviceToHost));
      for (int t = 0; t < 4; ++t) { std::vector<double> v; for (int c = 0; c < ctas; ++c) v.push_back(h[8 * c + t]); tl[t].push_back(v); }
    }
    for (int t = 0; t < 4; ++t) {
      char tag[96]; snprintf(tag, sizeof tag, "dramq tiles stages=%d tile=%d done", stages, t); quant(tag, tl[t]);
    }
  }
  return 0;
}
