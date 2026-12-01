// constcold.cu's chain again, stamped per load: thread 0 of one CTA (or 132) follows a chain of 32 dependent parameter
// loads (i = p.a[i], an index register: ULDC c[0x0][UR+0x210]) at the kernel's start, the clock after each kept in
// shared memory. Kinds: 0 the 2 KB struct, 64 bytes a step (constcold's); 1 a 4 KB struct, 64 bytes a step; 2 the
// 4 KB struct, 128 bytes a step (16 loads); 3 the 4 KB struct, 256 bytes a step (16 loads). Prints the cycles of
// loads 1-8 and the mean of all, the median over CTAs; median of 7 launches (each after the one before). The stamps
// keep the chain in the vector datapath (LDC c[0x0][R+0x210]); kinds 4 (constcold's kernel exactly) and 5 (the same on
// the 4 KB struct, 256 bytes a step) have none, so the chain is uniform (ULDC), and print the mean alone.
#include "common.cuh"
#include <algorithm>
template <int WORDS>
struct P { unsigned a[WORDS]; };
template <int WORDS, int STEP, int N>
__global__ void chain(const __grid_constant__ P<WORDS> p, u64* r) {
  __shared__ u64 ts[33];
  if (threadIdx.x) return;
  unsigned i = 0;
  u64 t = clk();
  ts[0] = t;
#pragma unroll 1
  for (int k = 0; k < N; ++k) { i = p.a[i]; ts[k + 1] = clk() + (i & 0); }
  u64* o = r + 16 * blockIdx.x;
  for (int k = 0; k < 8; ++k) o[k] = ts[k + 1] - ts[k];
  o[8] = (ts[N] - ts[0]) / N;
  o[9] = i;
}
// constcold.cu's own kernel (no stamps: the chain stays in the uniform datapath, ULDC c[0x0][UR+0x210]).
template <int WORDS, int N>
__global__ void plain(const __grid_constant__ P<WORDS> p, u64* r) {
  if (threadIdx.x) return;
  unsigned i = 0;
  const u64 t0 = clk();
#pragma unroll 1
  for (int k = 0; k < N; ++k) i = p.a[i];
  const u64 t1 = clk();
  r[16 * blockIdx.x + 8] = (t1 - t0) / N;
  r[16 * blockIdx.x + 9] = i;
}
template <int WORDS, int STEP, int N, bool PLAIN = false>
static void run(int kind, u64* r) {
  P<WORDS> p = {};
  for (int k = 0; k < N; ++k) p.a[STEP * k] = STEP * (k + 1);
  std::vector<u64> h(16 * 132);
  for (int grid : {1, 132}) {
    std::vector<double> v[9];
    for (int rep = 0; rep < 9; ++rep) {
      p.a[WORDS - 1] = rep;
      if (PLAIN) plain<WORDS, N><<<grid, 32>>>(p, r); else chain<WORDS, STEP, N><<<grid, 32>>>(p, r);
      CK(cudaDeviceSynchronize());
      if (rep < 2) continue;
      CK(cudaMemcpy(h.data(), r, 8 * 16 * grid, cudaMemcpyDeviceToHost));
      for (int j = 0; j < 9; ++j) { std::vector<double> x; for (int c = 0; c < grid; ++c) x.push_back((double)h[16 * c + j]); v[j].push_back(median(x)); }
    }
    printf("cbank5 kind=%d grid=%d", kind, grid);
    for (int j = 0; j < 8; ++j) printf(" l%d=%.0f", j + 1, median(v[j]));
    printf(" mean=%.0f\n", median(v[8]));
  }
}
int main() {
  u64* r; CK(cudaMalloc(&r, 8 * 16 * 132));
  run<512, 16, 32>(0, r); run<1024, 16, 32>(1, r); run<1024, 32, 16>(2, r); run<1024, 64, 16>(3, r);
  run<512, 16, 32, true>(4, r); run<1024, 64, 16, true>(5, r);
  return 0;
}
