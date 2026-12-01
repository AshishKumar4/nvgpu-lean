// What a global atomic's and load's memory-ordering semantics cost a lone warp: a chain of
// operations, each one's address depending on the last one's result, one per iteration (sync.cu's
// op_cost). Atomic add: relaxed, release, acquire, acq_rel; relaxed after a fence.acq_rel.gpu;
// relaxed followed by one; load: relaxed, acquire, relaxed followed by a fence.acq_rel.gpu; a fence
// alone between relaxed atomics' issues every 1 (fence.acq_rel.gpu then atom.relaxed is kind 4).
// One thread; cycles an iteration, median of 5 launches.
#include "common.cuh"

#ifndef ITERS
#define ITERS 1024
#endif
#ifndef REPS
#define REPS 7
#endif

__global__ void k(u64* r, int kind, int* g) {
  int v = 0;
  const u64 t0 = clk();
#pragma unroll 1
  for (int i = 0; i < ITERS; ++i) {
    int* a = g + (v & 0);
    switch (kind) {
      case 0: asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(a) : "memory"); break;
      case 1: asm volatile("atom.release.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(a) : "memory"); break;
      case 2: asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(a) : "memory"); break;
      case 3: asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(a) : "memory"); break;
      case 4: asm volatile("fence.acq_rel.gpu;\n atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(a) : "memory"); break;
      case 5: asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;\n fence.acq_rel.gpu;" : "=r"(v) : "l"(a) : "memory"); break;
      case 6: asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); break;
      case 7: asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); break;
      case 8: asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n fence.acq_rel.gpu;" : "=r"(v) : "l"(a) : "memory"); break;
      case 9: asm volatile("fence.acq_rel.gpu;" ::: "memory"); break;
    }
  }
  r[0] = (clk() - t0) / ITERS;
  if (v == -7) g[1] = v;
}

int main() {
  u64* r; int* g;
  CK(cudaMalloc(&r, 64)); CK(cudaMalloc(&g, 4096)); CK(cudaMemset(g, 0, 4096));
  const char* names[10] = {"atom_relaxed", "atom_release", "atom_acquire", "atom_acq_rel", "fence_then_atom",
                           "atom_then_fence", "ld_relaxed", "ld_acquire", "ld_then_fence", "fence"};
  for (int kind = 0; kind < 10; ++kind) {
    std::vector<double> v;
    for (int rep = 0; rep < REPS; ++rep) {
      k<<<1, 1>>>(r, kind, g); CK(cudaDeviceSynchronize());
      u64 h; CK(cudaMemcpy(&h, r, 8, cudaMemcpyDeviceToHost));
      if (rep >= REPS - 5 || REPS < 5) v.push_back((double)h);
    }
    printf("order kind=%s cycles_per_iter=%.0f\n", names[kind], median(v));
  }
  return 0;
}
