// Per-opcode latency and issue rate on a GH200, for more of the opcodes whose Hopper timing was inferred (pipes2.cu's method)
// (pipes.cu's method): latency, one warp with one dependent chain; rate, W warps an SM each with 8
// independent chains, as warp-instructions per cycle per SM. Each op keeps its value in a 32-bit
// register; a conversion's other type is a reinterpretation (no instruction).
#include "common.cuh"

constexpr int REPS = 256;

#define OP_I2F16(x) asm volatile("{ .reg .f32 t; .reg .b16 h; cvt.u16.u32 h, %0; cvt.rn.f32.u16 t, h; mov.b32 %0, t; }" : "+r"(x))
#define OP_HSET2(x) asm volatile("set.lt.u32.f16x2 %0, %0, %0;" : "+r"(x))
#define OP_VIADDMNMX(x) asm volatile("{ .reg .b32 t; add.s32 t, %0, 77; min.s32 %0, t, 0x7000; }" : "+r"(x))
#define OP_VIMNMX3(x) asm volatile("{ .reg .b32 t; min.s32 t, %0, 0x7000; min.s32 %0, t, %0; }" : "+r"(x))
#define OP_IABS(x) asm volatile("{ .reg .b32 t; abs.s32 t, %0; add.s32 %0, t, -7; }" : "+r"(x))
#define OP_I2IP(x) asm volatile("cvt.pack.sat.s8.s32.b32 %0, %0, %0, %0;" : "+r"(x))
#define OP_F2IP(x) asm volatile("{ .reg .f32 t; mov.b32 t, %0; cvt.rni.sat.s8.f32 %0, t; }" : "+r"(x))

// x0..x7 are independent chains; T is float or unsigned.
#define CHAINS(T, OP)                                                                                \
  template <int CH> __global__ void k_##OP(u64* r, T seed) {                                         \
    const T t = (T)(threadIdx.x % 2);  /* chains distinct and per thread: no CSE, no uniform datapath */ \
    T x0 = seed + t, x1 = x0 + (T)1, x2 = x0 + (T)2, x3 = x0 + (T)3, x4 = x0 + (T)4, x5 = x0 + (T)5,  \
      x6 = x0 + (T)6, x7 = x0 + (T)7;                                                               \
    __syncthreads();                                                                                 \
    const u64 t0 = clk();                                                                            \
    _Pragma("unroll 16")                                                                             \
    for (int i = 0; i < REPS; ++i) {                                                                 \
      OP(x0); if (CH > 1) { OP(x1); OP(x2); OP(x3); OP(x4); OP(x5); OP(x6); OP(x7); }                \
      OP(x0); if (CH > 1) { OP(x1); OP(x2); OP(x3); OP(x4); OP(x5); OP(x6); OP(x7); }                \
    }                                                                                                \
    const u64 t1 = clk();                                                                            \
    if (threadIdx.x % 32 == 0) { r[2 * (threadIdx.x / 32)] = t0; r[2 * (threadIdx.x / 32) + 1] = t1; } \
    if (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 == seed) r[127] = 1;  /* every chain live */          \
  }

CHAINS(unsigned, OP_I2F16) CHAINS(unsigned, OP_HSET2) CHAINS(unsigned, OP_VIADDMNMX)
CHAINS(unsigned, OP_VIMNMX3) CHAINS(unsigned, OP_IABS) CHAINS(unsigned, OP_I2IP) CHAINS(unsigned, OP_F2IP)

u64 hbuf[128];
int main() {
  u64* r; CK(cudaMalloc(&r, 128 * sizeof(u64)));
  // lat(): one warp, one chain, latOps dependent ops per loop iteration;
  // rate(w): w warps, rateOps independent ops per warp per loop iteration.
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
#define OPBENCH(OP, T, SEED, NAME) both(NAME, [&] { k_##OP<1><<<1, 32>>>(r, (T)(SEED)); }, 2, \
    [&](int w) { k_##OP<8><<<1, 32 * w>>>(r, (T)(SEED)); }, 16)
  OPBENCH(OP_I2F16, unsigned, 3, "i2f_u16");
  OPBENCH(OP_HSET2, unsigned, 0x3c003c00u, "hset2");
  OPBENCH(OP_VIADDMNMX, unsigned, 5, "viaddmnmx");
  OPBENCH(OP_VIMNMX3, unsigned, 5, "vimnmx3");
  OPBENCH(OP_IABS, unsigned, 5, "iabs_iadd");
  OPBENCH(OP_I2IP, unsigned, 5, "i2ip");
  OPBENCH(OP_F2IP, unsigned, 0x3fc00000u, "f2i_s8");
  return 0;
}
