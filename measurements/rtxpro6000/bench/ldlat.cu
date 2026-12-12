// One thread's chain of global loads of one word, each address from the last load's value (the
// word holds 0, so the address stays put), by cache operator and memory semantics: ld.global
// (weak, L1 cached), .cg (L2), .cv, .relaxed.gpu, .relaxed.sys, .acquire.gpu, .volatile; and an
// atomic add relaxed.gpu and a red.add then a dependent .cg load for comparison. Cycles a load,
// median of 5 launches of 1024; a kernel a kind (no switch in the loop).
#include "common.cuh"

#ifndef ITERS
#define ITERS 1024
#endif
#ifndef REPS
#define REPS 7
#endif

template <int KIND>
__global__ void k(u64* r, const unsigned* g) {
  unsigned v = 0;
  const u64 t0 = clk();
#pragma unroll 1
  for (int i = 0; i < ITERS; ++i) {
    const unsigned* a = g + v;
    if (KIND == 0) asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 1) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 2) asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 3) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 4) asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 5) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 6) asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    if (KIND == 7) asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 0;" : "=r"(v) : "l"(a) : "memory");
  }
  r[0] = (clk() - t0) / ITERS;
  if (v == 7u) r[1] = v;
}

template <int KIND>
static void run(u64* r, const unsigned* g, const char* name) {
  std::vector<double> v;
  for (int rep = 0; rep < REPS; ++rep) {
    k<KIND><<<1, 1>>>(r, g); CK(cudaDeviceSynchronize());
    u64 h; CK(cudaMemcpy(&h, r, 8, cudaMemcpyDeviceToHost));
    if (rep >= REPS - 5 || REPS < 5) v.push_back((double)h);
  }
  printf("ldlat kind=%s cycles_per_load=%.0f\n", name, median(v));
}

int main() {
  u64* r; unsigned* g;
  CK(cudaMalloc(&r, 64)); CK(cudaMalloc(&g, 4096)); CK(cudaMemset(g, 0, 4096));
  run<0>(r, g, "ld"); run<1>(r, g, "ld_cg"); run<2>(r, g, "ld_cv"); run<3>(r, g, "ld_relaxed_gpu");
  run<4>(r, g, "ld_relaxed_sys"); run<5>(r, g, "ld_acquire_gpu"); run<6>(r, g, "ld_volatile"); run<7>(r, g, "atom_add0");
  return 0;
}
