// How a kernel's first constant lines are fetched: thread 0 of one CTA (32 threads; or 132 CTAs, one an SM) uses
// eight parameter words in turn (each stored to shared memory before the next clock read) from a 4 KB
// __grid_constant__ struct starting at c[0x0][0x210]: MODE 0 by immediate offset, 64 bytes apart (sequential lines);
// MODE 1 by immediate offset, 512 bytes apart; MODE 2 through an index register, 512 bytes apart; MODE 3 by
// immediate offset, 64 bytes apart going down from the struct's end. Cycles of each use, the median over CTAs;
// median of 7 launches, each after the one before.
#include "common.cuh"
#include <algorithm>
struct P { unsigned w[1024]; };
__shared__ volatile unsigned sink;
__device__ __forceinline__ void use(unsigned v) { asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(smem_addr((const void*)&sink)), "r"(v) : "memory"); }
#define STEP(k, expr) { use(expr); const u64 t = clk(); o[k] = t - last; last = t; }
template <int MODE>
__global__ void k(const __grid_constant__ P p, u64* r) {
  if (threadIdx.x) return;
  u64* o = r + 8 * blockIdx.x;
  u64 last = clk();
  if (MODE == 0) { STEP(0, p.w[0]) STEP(1, p.w[16]) STEP(2, p.w[32]) STEP(3, p.w[48]) STEP(4, p.w[64]) STEP(5, p.w[80]) STEP(6, p.w[96]) STEP(7, p.w[112]) }
  if (MODE == 1) { STEP(0, p.w[0]) STEP(1, p.w[128]) STEP(2, p.w[256]) STEP(3, p.w[384]) STEP(4, p.w[512]) STEP(5, p.w[640]) STEP(6, p.w[768]) STEP(7, p.w[896]) }
  if (MODE == 2) {
    unsigned v = p.w[1023];  // 0, but unknown to the compiler: each index depends on the last word
    STEP(0, v) STEP(1, v = p.w[v + 128]) STEP(2, v = p.w[v + 256]) STEP(3, v = p.w[v + 384]) STEP(4, v = p.w[v + 512])
    STEP(5, v = p.w[v + 640]) STEP(6, v = p.w[v + 768]) STEP(7, v = p.w[v + 896])
  }
  if (MODE == 3) { STEP(0, p.w[1008]) STEP(1, p.w[992]) STEP(2, p.w[976]) STEP(3, p.w[960]) STEP(4, p.w[944]) STEP(5, p.w[928]) STEP(6, p.w[912]) STEP(7, p.w[896]) }
}
template <int MODE>
static void run(const P& p, u64* r) {
  std::vector<u64> h(8 * 132);
  for (int grid : {1, 132}) {
    std::vector<double> v[8];
    for (int rep = 0; rep < 9; ++rep) {
      k<MODE><<<grid, 32>>>(p, r); CK(cudaDeviceSynchronize());
      if (rep < 2) continue;
      CK(cudaMemcpy(h.data(), r, 8 * 8 * grid, cudaMemcpyDeviceToHost));
      for (int j = 0; j < 8; ++j) { std::vector<double> x; for (int c = 0; c < grid; ++c) x.push_back((double)h[8 * c + j]); v[j].push_back(median(x)); }
    }
    printf("cbank4 mode=%d grid=%d", MODE, grid);
    for (int j = 0; j < 8; ++j) printf(" s%d=%.0f", j, median(v[j]));
    printf("\n");
  }
}
int main() {
  u64* r; CK(cudaMalloc(&r, 8 * 8 * 132));
  P p; for (int i = 0; i < 1024; ++i) p.w[i] = 0;
  run<0>(p, r); run<1>(p, r); run<2>(p, r); run<3>(p, r);
  return 0;
}
