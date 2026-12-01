// What a fence costs at a kernel's start: thread 0 of each CTA (32 threads; 1 CTA, or 132, one an SM) reads the clock,
// optionally does one thing first (PRE: 0 none, 1 a global store, 2 a global load whose value it uses), then four
// fences of one kind back to back, the clock after each. Kinds: 0 fence.acq_rel.gpu, 1 fence.proxy.async,
// 2 fence.acq_rel.cta, 3 fence.sc.gpu. Prints per kind, PRE and grid the median over CTAs of the cycles before the
// first fence (pre) and of each fence (f1..f4), median of 7 launches (each after the one before).
#include "common.cuh"
#include <algorithm>
template <int KIND>
__device__ __forceinline__ void fence() {
  if (KIND == 0) asm volatile("fence.acq_rel.gpu;" ::: "memory");
  if (KIND == 1) asm volatile("fence.proxy.async;" ::: "memory");
  if (KIND == 2) asm volatile("fence.acq_rel.cta;" ::: "memory");
  if (KIND == 3) asm volatile("fence.sc.gpu;" ::: "memory");
}
template <int KIND, int PRE>
__global__ void k(u64* r, unsigned* buf) {
  if (threadIdx.x) return;
  u64* o = r + 8 * blockIdx.x;
  const u64 t0 = clk();
  if (PRE == 1) asm volatile("st.global.u32 [%0], %1;" :: "l"(buf + 64 * blockIdx.x), "r"(1u) : "memory");
  if (PRE == 2) {
    unsigned v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(buf + 64 * blockIdx.x) : "memory");
    asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(0u), "r"(v) : "memory");
  }
  const u64 t1 = clk();
  fence<KIND>(); const u64 t2 = clk();
  fence<KIND>(); const u64 t3 = clk();
  fence<KIND>(); const u64 t4 = clk();
  fence<KIND>(); const u64 t5 = clk();
  o[0] = t1 - t0; o[1] = t2 - t1; o[2] = t3 - t2; o[3] = t4 - t3; o[4] = t5 - t4;
}
template <int KIND, int PRE>
static void run(u64* r, unsigned* buf) {
  std::vector<u64> h(8 * 132);
  for (int grid : {1, 132}) {
    std::vector<double> v[5];
    for (int rep = 0; rep < 9; ++rep) {
      k<KIND, PRE><<<grid, 32, 64>>>(r, buf); CK(cudaDeviceSynchronize());
      if (rep < 2) continue;
      CK(cudaMemcpy(h.data(), r, 8 * 8 * grid, cudaMemcpyDeviceToHost));
      for (int j = 0; j < 5; ++j) { std::vector<double> x; for (int c = 0; c < grid; ++c) x.push_back((double)h[8 * c + j]); v[j].push_back(median(x)); }
    }
    printf("fencestart kind=%d pre=%d grid=%d pre_cycles=%.0f f1=%.0f f2=%.0f f3=%.0f f4=%.0f\n", KIND, PRE, grid,
           median(v[0]), median(v[1]), median(v[2]), median(v[3]), median(v[4]));
  }
}
int main() {
  u64* r; unsigned* buf; CK(cudaMalloc(&r, 8 * 8 * 132)); CK(cudaMalloc(&buf, 4 * 64 * 132)); CK(cudaMemset(buf, 0, 4 * 64 * 132));
  run<0, 0>(r, buf); run<1, 0>(r, buf); run<2, 0>(r, buf); run<3, 0>(r, buf);
  run<0, 1>(r, buf); run<0, 2>(r, buf); run<1, 1>(r, buf); run<1, 2>(r, buf);
  return 0;
}
