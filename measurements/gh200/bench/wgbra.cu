// What a taken branch costs a warp that has its sub-partition to itself: four warps (one a sub-partition) each time
// 2048 steps of a dependent FFMA chain, every step behind a uniform branch around a 16-FFMA block the warp never runs:
// kind 0, no branch (the chain alone, 4 FFMAs a step); 1, the branch forward and taken every step; 2, every 4th
// step; 3, a backward branch every step (a 4-FFMA loop body, no unrolling). Reports cycles a step, the slowest
// warp's, and the SASS shape is checked by hand (wgbra.sass).
#include "common.cuh"

constexpr int STEPS = 2048;

#define FMA4(x) asm volatile("fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;" : "+f"(x))
// A forward branch over 16 FFMAs on y, taken when `skip` (uniform) holds.
#define SKIP16(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n" \
  " fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n" \
  " fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n" \
  " fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n" \
  " fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n" \
  " SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))

__global__ void k(u64* r, int kind, unsigned skip, float seed) {
  float x = seed + threadIdx.x, y = seed;
  u64 t0 = 0, t1 = 0;
  if (kind == 0) {
    t0 = clk();
#pragma unroll 64
    for (int i = 0; i < STEPS; ++i) FMA4(x);
    t1 = clk();
  } else if (kind == 1) {
    t0 = clk();
#pragma unroll 64
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP16(x, y, skip); }
    t1 = clk();
  } else if (kind == 2) {
    t0 = clk();
#pragma unroll 16
    for (int i = 0; i < STEPS / 4; ++i) { FMA4(x); FMA4(x); FMA4(x); FMA4(x); SKIP16(x, y, skip); }
    t1 = clk();
  } else {
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < STEPS; ++i) FMA4(x);
    t1 = clk();
  }
  if (threadIdx.x % 32 == 0) { r[threadIdx.x / 32] = t1 - t0; r[8 + threadIdx.x / 32] = (u64)(x + y); }
}

int main() {
  u64* r;
  CK(cudaMalloc(&r, 32 * sizeof(u64)));
  const char* kinds[4] = {"no_branch", "taken_every_step", "taken_every_4th", "backward_every_step"};
  for (int kind = 0; kind < 4; ++kind) {
    std::vector<double> per;
    for (int rep = 0; rep < 5; ++rep) {
      u64 h[32];
      CK(cudaMemset(r, 0, 32 * sizeof(u64)));
      k<<<1, 128>>>(r, kind, 1u, 1.0f + rep);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h, r, sizeof(h), cudaMemcpyDeviceToHost));
      u64 worst = 0;
      for (int w = 0; w < 4; ++w) worst = std::max(worst, h[w]);
      per.push_back((double)worst / STEPS);
    }
    printf("wgbra kind=%s cycles_per_step=%.3f\n", kinds[kind], median(per));
  }
  return 0;
}
