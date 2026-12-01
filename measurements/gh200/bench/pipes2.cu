// Per-opcode latency and issue rate on a GH200, for the opcodes whose Hopper timing was inferred
// (pipes.cu's method): latency, one warp with one dependent chain; rate, W warps an SM each with 8
// independent chains, as warp-instructions per cycle per SM. Each op keeps its value in a 32-bit
// register; a conversion's other type is a reinterpretation (no instruction).
#include "common.cuh"

constexpr int REPS = 256;

#define OP_F2I(x) asm volatile("{ .reg .f32 t; mov.b32 t, %0; cvt.rzi.s32.f32 %0, t; }" : "+r"(x))
#define OP_I2F(x) asm volatile("{ .reg .f32 t; cvt.rn.f32.s32 t, %0; mov.b32 %0, t; }" : "+r"(x))
#define OP_FRND(x) asm volatile("cvt.rni.f32.f32 %0, %0;" : "+f"(x))
#define OP_F2F(x) asm volatile("{ .reg .f32 t; .reg .b16 h; mov.b32 t, %0; cvt.rn.f16.f32 h, t; cvt.u32.u16 %0, h; }" : "+r"(x))
#define OP_I2I(x) asm volatile("cvt.sat.s8.s32 %0, %0;" : "+r"(x))
#define OP_HMNMX2(x) asm volatile("min.f16x2 %0, %0, %0;" : "+r"(x))
#define OP_IDP(x) asm volatile("dp4a.s32.s32 %0, %0, %0, %0;" : "+r"(x))
#define OP_BMSK(x) asm volatile("bmsk.clamp.b32 %0, %0, %0;" : "+r"(x))
#define OP_SGXT(x) asm volatile("szext.clamp.s32 %0, %0, %0;" : "+r"(x))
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

CHAINS(unsigned, OP_F2I) CHAINS(unsigned, OP_I2F) CHAINS(float, OP_FRND) CHAINS(unsigned, OP_F2F)
CHAINS(unsigned, OP_I2I) CHAINS(unsigned, OP_HMNMX2) CHAINS(unsigned, OP_IDP)
CHAINS(unsigned, OP_BMSK) CHAINS(unsigned, OP_SGXT)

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
  OPBENCH(OP_F2I, unsigned, 0x3fc00000u, "f2i");
  OPBENCH(OP_I2F, unsigned, 3, "i2f");
  OPBENCH(OP_FRND, float, 1.5f, "frnd");
  OPBENCH(OP_F2F, unsigned, 0x3fc00000u, "f2f_f16");
  OPBENCH(OP_I2I, unsigned, 300, "i2i_s8_sat");
  OPBENCH(OP_HMNMX2, unsigned, 0x3c003c00u, "hmnmx2");
  OPBENCH(OP_IDP, unsigned, 0x01020304u, "idp4a");
  OPBENCH(OP_BMSK, unsigned, 5, "bmsk");
  OPBENCH(OP_SGXT, unsigned, 5, "sgxt");
  return 0;
}
