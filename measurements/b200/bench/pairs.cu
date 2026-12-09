// The paired binary32 instructions of sm_100a (FFMA2, FADD2, FMUL2: PTX fma/add/mul.rn.f32x2 on a register pair),
// latency and issue rate as pipes.cu measures its opcodes: latency, one warp, one dependent chain; rate, W warps per
// SM, each with 8 independent chains, warp-instructions per cycle per SM (4: one per SMSP a cycle). The model takes
// them as FFMA's pipe, one a cycle, latency 4 (inferred), which is twice the SM's documented 128 binary32 results a
// clock if both halves of each count; Dew's recurrences on the B200 and B300 issue FADD2 throughout.
#include "common.cuh"

constexpr int REPS = 256;

#define OP_FFMA2(x) asm volatile("fma.rn.f32x2 %0, %0, %0, %0;" : "+l"(x))
#define OP_FADD2(x) asm volatile("add.rn.f32x2 %0, %0, %0;" : "+l"(x))
#define OP_FMUL2(x) asm volatile("mul.rn.f32x2 %0, %0, %0;" : "+l"(x))

// x0..x7 are independent chains of register pairs.
#define CHAINS(T, OP)                                                                                \
  template <int CH> __global__ void k_##OP(u64* r, T seed) {                                         \
    T x0 = seed, x1 = seed, x2 = seed, x3 = seed, x4 = seed, x5 = seed, x6 = seed, x7 = seed;        \
    __syncthreads();                                                                                 \
    const u64 t0 = clk();                                                                            \
    for (int i = 0; i < REPS; ++i) {                                                                 \
      OP(x0); if (CH > 1) { OP(x1); OP(x2); OP(x3); OP(x4); OP(x5); OP(x6); OP(x7); }                \
      OP(x0); if (CH > 1) { OP(x1); OP(x2); OP(x3); OP(x4); OP(x5); OP(x6); OP(x7); }                \
    }                                                                                                \
    const u64 t1 = clk();                                                                            \
    if (threadIdx.x % 32 == 0) { r[2 * (threadIdx.x / 32)] = t0; r[2 * (threadIdx.x / 32) + 1] = t1; } \
    if ((x0 == x1) && (x2 == x3) && (x4 == x5) && (x6 == x7) && x0 == seed) r[127] = 1;               \
  }

CHAINS(u64, OP_FFMA2) CHAINS(u64, OP_FADD2) CHAINS(u64, OP_FMUL2)

u64 hbuf[128];

int main() {
  u64* r; CK(cudaMalloc(&r, 128 * sizeof(u64)));
  auto both = [&](const char* name, auto lat, int latOps, auto rate, int rateOps) {
    lat(); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hbuf, r, 16, cudaMemcpyDeviceToHost));
    const double latency = (double)(hbuf[1] - hbuf[0]) / ((double)latOps * REPS);
    for (int warps : {4, 8, 16}) {
      rate(warps); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(hbuf, r, 2 * warps * sizeof(u64), cudaMemcpyDeviceToHost));
      u64 lo = ~0ull, hi = 0;
      for (int w = 0; w < warps; ++w) { lo = std::min(lo, hbuf[2 * w]); hi = std::max(hi, hbuf[2 * w + 1]); }
      printf("pipes op=%s latency=%.2f warps=%d rate_per_sm=%.3f\n", name, latency, warps,
             (double)warps * rateOps * REPS / (double)(hi - lo));
    }
  };
#define OPBENCH(OP, NAME) both(NAME, [&] { k_##OP<1><<<1, 32>>>(r, 0x3f8003473f800347ull); }, 2, \
    [&](int w) { k_##OP<8><<<1, 32 * w>>>(r, 0x3f8003473f800347ull); }, 16)
  OPBENCH(OP_FFMA2, "ffma2");
  OPBENCH(OP_FADD2, "fadd2");
  OPBENCH(OP_FMUL2, "fmul2");
  return 0;
}
