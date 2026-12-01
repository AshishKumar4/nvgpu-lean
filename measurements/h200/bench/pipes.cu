// Per-opcode latency and issue rate. Latency: one warp, one dependent chain. Rate: W warps per
// SM, each with 8 independent chains; reported as warp-instructions per cycle per SM, so 4 means one
// per SMSP per cycle. `mix` interleaves two opcodes to test whether different pipes co-issue.
#include "common.cuh"

constexpr int REPS = 256;

#define OP_FFMA(x) asm volatile("fma.rn.f32 %0, %0, %0, %0;" : "+f"(x))
#define OP_FADD(x) asm volatile("add.rn.f32 %0, %0, %0;" : "+f"(x))
#define OP_IMAD(x) asm volatile("mad.lo.u32 %0, %0, %0, %0;" : "+r"(x))
#define OP_IADD(x) asm volatile("add.u32 %0, %0, %0;" : "+r"(x))
#define OP_LOP3(x) asm volatile("lop3.b32 %0, %0, %0, %0, 0x96;" : "+r"(x))
#define OP_SHF(x) asm volatile("shf.l.wrap.b32 %0, %0, %0, %0;" : "+r"(x))
#define OP_PRMT(x) asm volatile("prmt.b32 %0, %0, %0, %0;" : "+r"(x))
#define OP_HFMA2(x) asm volatile("fma.rn.f16x2 %0, %0, %0, %0;" : "+r"(x))
#define OP_BMUL2(x) asm volatile("mul.rn.bf16x2 %0, %0, %0;" : "+r"(x))
#define OP_BFMA2(x) asm volatile("fma.rn.bf16x2 %0, %0, %0, %0;" : "+r"(x))
#define OP_EX2(x) asm volatile("ex2.approx.f32 %0, %0;" : "+f"(x))
#define OP_EX2H(x) asm volatile("ex2.approx.f16x2 %0, %0;" : "+r"(x))
#define OP_RCP(x) asm volatile("rcp.approx.f32 %0, %0;" : "+f"(x))
#define OP_CVT(x) asm volatile("{ .reg .b32 t; cvt.rn.bf16x2.f32 t, %0, %0; mov.b32 %0, t; }" : "+r"(x))

// x0..x7 are independent chains; T is float or unsigned.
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

CHAINS(float, OP_FFMA) CHAINS(float, OP_FADD) CHAINS(unsigned, OP_IMAD) CHAINS(unsigned, OP_IADD)
CHAINS(unsigned, OP_LOP3) CHAINS(unsigned, OP_SHF) CHAINS(unsigned, OP_PRMT) CHAINS(unsigned, OP_HFMA2)
CHAINS(unsigned, OP_BMUL2) CHAINS(unsigned, OP_BFMA2) CHAINS(float, OP_EX2) CHAINS(unsigned, OP_EX2H)
CHAINS(float, OP_RCP) CHAINS(unsigned, OP_CVT)

// LOP3 (ALU pipe) interleaved with FFMA (FMA pipe), 4 chains each.
__global__ void k_mix(u64* r, unsigned seed) {
  unsigned a0 = seed, a1 = seed + 1, a2 = seed + 2, a3 = seed + 3;
  float f0 = seed, f1 = seed + 1.f, f2 = seed + 2.f, f3 = seed + 3.f;
  __syncthreads();
  const u64 t0 = clk();
  for (int i = 0; i < REPS; ++i) {
    OP_LOP3(a0); OP_FFMA(f0); OP_LOP3(a1); OP_FFMA(f1); OP_LOP3(a2); OP_FFMA(f2); OP_LOP3(a3); OP_FFMA(f3);
    OP_LOP3(a0); OP_FFMA(f0); OP_LOP3(a1); OP_FFMA(f1); OP_LOP3(a2); OP_FFMA(f2); OP_LOP3(a3); OP_FFMA(f3);
  }
  const u64 t1 = clk();
  if (threadIdx.x % 32 == 0) { r[2 * (threadIdx.x / 32)] = t0; r[2 * (threadIdx.x / 32) + 1] = t1; }
  if (a0 + a1 + a2 + a3 == 7 && f0 + f1 + f2 + f3 == 7.f) r[127] = 1;
}

// mma.sync m16n8k16 BF16 with FP32 accumulate: latency (one chain) and rate (4 chains a warp).
template <int CH>
__global__ void k_hmma(u64* r) {
  unsigned a0 = 0x3f803f80u, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0;
  float c[4][4] = {};
  __syncthreads();
  const u64 t0 = clk();
  for (int i = 0; i < REPS; ++i)
#pragma unroll
    for (int k = 0; k < CH; ++k)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  const u64 t1 = clk();
  if (threadIdx.x % 32 == 0) { r[2 * (threadIdx.x / 32)] = t0; r[2 * (threadIdx.x / 32) + 1] = t1; }
  if (c[0][0] + c[CH - 1][3] == 7.f) r[127] = 1;
}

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
  OPBENCH(OP_FFMA, float, 1.0001f, "ffma");
  OPBENCH(OP_FADD, float, 1.0001f, "fadd");
  OPBENCH(OP_IMAD, unsigned, 3, "imad");
  OPBENCH(OP_IADD, unsigned, 3, "iadd");
  OPBENCH(OP_LOP3, unsigned, 0x12345678u, "lop3");
  OPBENCH(OP_SHF, unsigned, 0x12345678u, "shf");
  OPBENCH(OP_PRMT, unsigned, 0x12345678u, "prmt");
  OPBENCH(OP_HFMA2, unsigned, 0x3c003c00u, "hfma2");
  OPBENCH(OP_BMUL2, unsigned, 0x3f803f80u, "hmul2_bf16");
  OPBENCH(OP_BFMA2, unsigned, 0x3f803f80u, "hfma2_bf16");
  OPBENCH(OP_EX2, float, 0.5f, "mufu_ex2");
  OPBENCH(OP_EX2H, unsigned, 0x38003800u, "mufu_ex2_f16x2");
  OPBENCH(OP_RCP, float, 1.5f, "mufu_rcp");
  OPBENCH(OP_CVT, unsigned, 0x3f800000u, "f2fp_bf16");
  // The mix's latency column repeats its rate kernel at one warp: one op of each pipe per step.
  both("lop3+ffma", [&] { k_mix<<<1, 32>>>(r, 3); }, 16, [&](int w) { k_mix<<<1, 32 * w>>>(r, 3); }, 16);
  both("hmma_m16n8k16_bf16", [&] { k_hmma<1><<<1, 32>>>(r); }, 1, [&](int w) { k_hmma<4><<<1, 32 * w>>>(r); }, 4);
  return 0;
}
