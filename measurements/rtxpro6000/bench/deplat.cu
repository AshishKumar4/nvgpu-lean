// What a dependent chain of fixed-latency instructions costs a lone warp, the G4's pipes.cu chains
// (4.57 cycles an FFMA, FADD, IMAD, IADD, LOP3, SHF or PRMT against the 4 its stall count encodes)
// taken apart. Each kernel: one warp, 512 operations straight-line between two clock reads, cycles an
// operation. `same`: every source the chain's register (pipes.cu's form: three reads of one bank);
// `one`: the chain's register and two others; `two`: two chains interleaved, each op depending on the
// one two before it; `four`: four chains. A register-read cost shows as `same` over `one`; a cost of
// the dependence itself as `one` over 4; a fetch or issue cost as `four` over 1.
#include "common.cuh"

constexpr int REPS = 256;

#define FMA_SAME(x) asm volatile("fma.rn.f32 %0, %0, %0, %0;" : "+f"(x))
#define FMA_ONE(x) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(b))
#define MAD_ONE(x) asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x) : "r"(u), "r"(v))

template <int MODE>
__global__ void k_fma(u64* r, float seed, float a, float b) {
  float x0 = seed, x1 = seed + 1.f, x2 = seed + 2.f, x3 = seed + 3.f;
  __syncthreads();
  const u64 t0 = clk();
  for (int i = 0; i < (MODE == 4 ? REPS / 2 : REPS); ++i) {
    if (MODE == 0) { FMA_SAME(x0); FMA_SAME(x0); }
    if (MODE == 1) { FMA_ONE(x0); FMA_ONE(x0); }
    if (MODE == 2) { FMA_ONE(x0); FMA_ONE(x1); }
    if (MODE == 4) { FMA_ONE(x0); FMA_ONE(x1); FMA_ONE(x2); FMA_ONE(x3); }
  }
  const u64 t1 = clk();
  if (threadIdx.x == 0) { r[0] = t0; r[1] = t1; }
  if (x0 + x1 + x2 + x3 == 7.f) r[127] = 1;
}

__global__ void k_mad(u64* r, unsigned seed, unsigned u, unsigned v) {
  unsigned x0 = seed;
  __syncthreads();
  const u64 t0 = clk();
  for (int i = 0; i < REPS; ++i) { MAD_ONE(x0); MAD_ONE(x0); }
  const u64 t1 = clk();
  if (threadIdx.x == 0) { r[0] = t0; r[1] = t1; }
  if (x0 == 7) r[127] = 1;
}

u64 hbuf[2];

int main() {
  u64* r; CK(cudaMalloc(&r, 128 * sizeof(u64)));
  auto run = [&](const char* name, auto launch) {
    launch(); CK(cudaDeviceSynchronize());  // warm: the code in the caches, the clocks up
    launch(); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hbuf, r, 16, cudaMemcpyDeviceToHost));
    printf("deplat op=%s cycles_per_op=%.3f\n", name, (double)(hbuf[1] - hbuf[0]) / (2.0 * REPS));
  };
  run("ffma_same", [&] { k_fma<0><<<1, 32>>>(r, 1.0001f, 0.999f, 0.001f); });
  run("ffma_one", [&] { k_fma<1><<<1, 32>>>(r, 1.0001f, 0.999f, 0.001f); });
  run("ffma_two", [&] { k_fma<2><<<1, 32>>>(r, 1.0001f, 0.999f, 0.001f); });
  run("ffma_four", [&] { k_fma<4><<<1, 32>>>(r, 1.0001f, 0.999f, 0.001f); });
  run("imad_one", [&] { k_mad<<<1, 32>>>(r, 3, 5, 7); });
  return 0;
}
