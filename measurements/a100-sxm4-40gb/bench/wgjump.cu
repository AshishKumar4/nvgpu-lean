// How a taken branch's cost to a lone warp depends on how far it jumps: four warps (one a sub-partition) each time 2048
// steps of a 4-FFMA dependent chain, every step behind a uniform forward branch, always taken, over N instructions it
// never runs (kinds 0-6: N = 1, 2, 4, 8, 16, 32, 64); and loops whose body is B dependent FFMAs (kinds 7-10: B = 4, 16,
// 64, 256; a backward branch every B/4 steps). Reports cycles a step, the slowest warp's; the SASS is checked by hand.
#include "common.cuh"

constexpr int STEPS = 2048;

#define FMA4(x) asm volatile("fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;" : "+f"(x))
#define SKIP1(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
#define SKIP2(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
#define SKIP4(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
#define SKIP8(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
#define SKIP16(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
#define SKIP32(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
#define SKIP64(x, y, skip) asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %2, 0;\n @p bra.uni SK%=;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n fma.rn.f32 %1, %1, %1, %0;\n SK%=:\n}" : "+f"(x), "+f"(y) : "r"(skip))
__global__ void k(u64* r, int kind, unsigned skip, float seed) {
  float x = seed + threadIdx.x, y = seed;
  u64 t0 = 0, t1 = 0;
  switch (kind) {
  case 0:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP1(x, y, skip); }
    t1 = clk();
    break;
  case 1:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP2(x, y, skip); }
    t1 = clk();
    break;
  case 2:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP4(x, y, skip); }
    t1 = clk();
    break;
  case 3:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP8(x, y, skip); }
    t1 = clk();
    break;
  case 4:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP16(x, y, skip); }
    t1 = clk();
    break;
  case 5:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP32(x, y, skip); }
    t1 = clk();
    break;
  case 6:
    t0 = clk();
#pragma unroll 32
    for (int i = 0; i < STEPS; ++i) { FMA4(x); SKIP64(x, y, skip); }
    t1 = clk();
    break;
  case 7:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < STEPS / 1; ++i) { FMA4(x); }
    t1 = clk();
    break;
  case 8:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < STEPS / 4; ++i) { FMA4(x); FMA4(x); FMA4(x); FMA4(x); }
    t1 = clk();
    break;
  case 9:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < STEPS / 16; ++i) { FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); }
    t1 = clk();
    break;
  case 10:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < STEPS / 64; ++i) { FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); FMA4(x); }
    t1 = clk();
    break;
  }
  if (threadIdx.x % 32 == 0) { r[threadIdx.x / 32] = t1 - t0; r[8 + threadIdx.x / 32] = (u64)(x + y); }
}

int main() {
  u64* r;
  CK(cudaMalloc(&r, 32 * sizeof(u64)));
  const char* kinds[11] = {"fwd_skip1", "fwd_skip2", "fwd_skip4", "fwd_skip8", "fwd_skip16", "fwd_skip32", "fwd_skip64",
                           "loop_body4", "loop_body16", "loop_body64", "loop_body256"};
  for (int kind = 0; kind < 11; ++kind) {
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
    printf("wgjump kind=%s cycles_per_step=%.3f\n", kinds[kind], median(per));
  }
  return 0;
}
