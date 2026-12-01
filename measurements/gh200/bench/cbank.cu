// A kernel's first constant-bank loads at its start: thread 0 of each CTA reads the clock first thing, then a
// word of the kernel's parameters through an index the compiler cannot fold (LDC c[0x0][R]), its value used before
// the next clock read; then a second parameter word in the same 64-byte line, one in another line, and a __constant__
// word (bank 3), each indexed by the last word read (all zero). Cycles from the first clock to each read's use; median over CTAs (1 or 132; one an SM),
// median of 7 launches, each after another kernel ran (the previous launch of this one).
#include "common.cuh"
#include <algorithm>
struct P { unsigned w[64]; };
__constant__ unsigned cdata[64];
__shared__ volatile unsigned sink;
// A shared store of v before the next clock read: the store issues once v has arrived.
__device__ __forceinline__ void use(unsigned& acc, unsigned v) { acc += v; asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(smem_addr((const void*)&sink)), "r"(v) : "memory"); }
__global__ void k(const __grid_constant__ P p, u64* r) {
  if (threadIdx.x) return;
  unsigned acc = 0;
  const u64 t0 = clk();
  const unsigned z = (unsigned)(t0 >> 62);  // 0, unknown to the compiler
  const unsigned a = p.w[z];                // w[0] = 0: each index depends on the last word read
  use(acc, a);
  const u64 t1 = clk();
  const unsigned b = p.w[a + 4];
  use(acc, b);
  const u64 t2 = clk();
  const unsigned c = p.w[b + 40];
  use(acc, c);
  const u64 t3 = clk();
  const unsigned d = cdata[c + 3];
  use(acc, d);
  const u64 t4 = clk();
  u64* o = r + 8 * blockIdx.x;
  o[0] = t1 - t0; o[1] = t2 - t1; o[2] = t3 - t2; o[3] = t4 - t3; o[4] = acc;
}
int main() {
  u64* r; CK(cudaMalloc(&r, 8 * 8 * 132));
  P p; for (int i = 0; i < 64; ++i) p.w[i] = 0;
  unsigned h0[64]; for (int i = 0; i < 64; ++i) h0[i] = 0; CK(cudaMemcpyToSymbol(cdata, h0, sizeof h0));
  std::vector<u64> h(8 * 132);
  for (int grid : {1, 132}) {
    std::vector<double> v[4];
    for (int rep = 0; rep < 9; ++rep) {
      k<<<grid, 32>>>(p, r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 8 * 8 * grid, cudaMemcpyDeviceToHost));
      if (rep < 2) continue;
      for (int j = 0; j < 4; ++j) { std::vector<double> x; for (int c = 0; c < grid; ++c) x.push_back((double)h[8 * c + j]); v[j].push_back(median(x)); }
    }
    printf("cbank grid=%d param_first=%.0f param_same_line=%.0f param_other_line=%.0f const_bank3=%.0f\n", grid,
           median(v[0]), median(v[1]), median(v[2]), median(v[3]));
  }
  return 0;
}
