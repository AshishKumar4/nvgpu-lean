// What a kernel's first constant loads cost: a chain of 32 dependent loads from the kernel's
// parameters (a 2 KB __grid_constant__ struct), each from a different 64-byte line, timed at the
// kernel's start (cold: the lines' first use on the SM) and again over the same lines (warm).
// One CTA alone (ctas=1), and one CTA on every SM at once (ctas=132). Cycles a load, the median
// over the CTAs of each, then the median of 9 launches; the SASS of the chain is printed.
#include "common.cuh"
#include <algorithm>

struct P { unsigned a[512]; };

__global__ void chain(const __grid_constant__ P p, u64* r) {
  if (threadIdx.x) return;
  unsigned i = 0;
  const u64 t0 = clk();
#pragma unroll 1
  for (int k = 0; k < 32; ++k) i = p.a[i];
  const u64 t1 = clk();
  unsigned j = 0;
#pragma unroll 1
  for (int k = 0; k < 32; ++k) j = p.a[j];
  const u64 t2 = clk();
  r[3 * blockIdx.x] = t1 - t0;
  r[3 * blockIdx.x + 1] = t2 - t1;
  r[3 * blockIdx.x + 2] = i + j;
}

int main() {
  P p = {};
  for (int k = 0; k < 32; ++k) p.a[16 * k] = 16 * (k + 1);  // line k points at line k + 1
  u64* r;
  CK(cudaMalloc(&r, 3 * 132 * 8));
  std::vector<u64> h(3 * 132);
  for (int ctas : {1, 132}) {
    std::vector<double> cold, warm;
    for (int rep = 0; rep < 9; ++rep) {
      p.a[511] = rep;  // a fresh parameter block each launch
      chain<<<ctas, 32>>>(p, r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 3 * ctas * 8, cudaMemcpyDeviceToHost));
      std::vector<double> c, w;
      for (int b = 0; b < ctas; ++b) { c.push_back(h[3 * b] / 32.0); w.push_back(h[3 * b + 1] / 32.0); }
      std::sort(c.begin(), c.end()); std::sort(w.begin(), w.end());
      cold.push_back(c[ctas / 2]); warm.push_back(w[ctas / 2]);
    }
    printf("constcold ctas=%d cold_cycles=%.1f warm_cycles=%.1f\n", ctas, median(cold), median(warm));
  }
  return 0;
}
