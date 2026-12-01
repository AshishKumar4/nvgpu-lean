// A kernel's first constant lines, from its first instruction: thread 0 of each CTA (32 threads; 1 CTA, or 132, one an
// SM) reads the clock, optionally spins SPIN cycles, then uses (stores to shared memory, which waits for it) in turn:
// blockDim.x (c[0x0][0x0], the line the kernel's first instruction loads c[0x0][0x28] from), its first parameter word
// (c[0x0][0x210]), the parameters' generic address (c[0x0][0x198]), a parameter word 256 bytes on (c[0x0][0x310]),
// and a __constant__ word (bank 3). Cycles of each step, the median over CTAs; median of 7 launches, each after the
// one before.
#include "common.cuh"
#include <algorithm>
struct P { unsigned w[96]; };
__constant__ unsigned cdata[64];
__shared__ volatile unsigned long long sink;
__device__ __forceinline__ void use64(unsigned long long v) { asm volatile("st.volatile.shared.u64 [%0], %1;" :: "r"(smem_addr((const void*)&sink)), "l"(v) : "memory"); }
template <int SPIN>
__global__ void k(const __grid_constant__ P p, u64* r) {
  const u64 t0 = clk();
  if (SPIN) { while (clk() - t0 < SPIN) {} }
  const u64 ts = clk();
  if (threadIdx.x) return;
  use64(blockDim.x);
  const u64 t1 = clk();
  use64(p.w[0]);
  const u64 t2 = clk();
  use64((unsigned long long)&p);
  const u64 t3 = clk();
  use64(p.w[64]);
  const u64 t4 = clk();
  use64(cdata[p.w[0] & 63]);
  const u64 t5 = clk();
  u64* o = r + 8 * blockIdx.x;
  o[0] = t1 - ts; o[1] = t2 - t1; o[2] = t3 - t2; o[3] = t4 - t3; o[4] = t5 - t4;
}
template <int SPIN>
static void run(const P& p, u64* r) {
  std::vector<u64> h(8 * 132);
  for (int grid : {1, 132}) {
    std::vector<double> v[5];
    for (int rep = 0; rep < 9; ++rep) {
      k<SPIN><<<grid, 32>>>(p, r); CK(cudaDeviceSynchronize());
      if (rep < 2) continue;
      CK(cudaMemcpy(h.data(), r, 8 * 8 * grid, cudaMemcpyDeviceToHost));
      for (int j = 0; j < 5; ++j) { std::vector<double> x; for (int c = 0; c < grid; ++c) x.push_back((double)h[8 * c + j]); v[j].push_back(median(x)); }
    }
    printf("cbank3 spin=%d grid=%d blockdim=%.0f param0=%.0f param_base=%.0f param256=%.0f const_bank3=%.0f\n", SPIN, grid,
           median(v[0]), median(v[1]), median(v[2]), median(v[3]), median(v[4]));
  }
}
int main() {
  u64* r; CK(cudaMalloc(&r, 8 * 8 * 132));
  P p; for (int i = 0; i < 96; ++i) p.w[i] = 0;
  unsigned h0[64] = {0}; CK(cudaMemcpyToSymbol(cdata, h0, sizeof h0));
  run<0>(p, r); run<3000>(p, r);
  return 0;
}
