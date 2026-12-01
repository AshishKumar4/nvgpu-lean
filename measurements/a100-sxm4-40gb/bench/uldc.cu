// An indexed uniform constant load's cost to a lone warp (ULDC c[bank][UR]): one warp runs 2048
// iterations of a 4-FFMA dependent chain and, by kind, nothing more (0); a uniform load of a
// __constant__ table entry at a launch-fixed index, added into an integer accumulator (1); at the
// iteration's index (2); at an index the previous load gave (3, a dependent chain of loads); kind 1
// brx.idx over 16 targets at the launch-fixed index (4, ULDC c[0x2][UR] and BRXU); kinds 1 and 4
// together (5). Cycles an
// iteration; the SASS is printed beside.
#include "common.cuh"

constexpr int ITERS = 2048;
__constant__ unsigned tab[16] = {3, 7, 1, 12, 5, 9, 14, 0, 11, 2, 15, 6, 8, 13, 4, 10};

#define FMA4(x) asm volatile("fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;" : "+f"(x))
#define T16(p) p "0, " p "1, " p "2, " p "3, " p "4, " p "5, " p "6, " p "7, " p "8, " p "9, " p "10, " p "11, " p "12, " p "13, " p "14, " p "15"
#define L(p, n) p #n ": add.f32 %0, %0, " #n ".0; bra.uni D%=;\n"
#define BRX16(x, idx) asm volatile("{\n TS%=: .branchtargets " T16("L%=_") ";\n brx.idx %1, TS%=;\n" \
  L("L%=_", 0) L("L%=_", 1) L("L%=_", 2) L("L%=_", 3) L("L%=_", 4) L("L%=_", 5) L("L%=_", 6) L("L%=_", 7) \
  L("L%=_", 8) L("L%=_", 9) L("L%=_", 10) L("L%=_", 11) L("L%=_", 12) L("L%=_", 13) L("L%=_", 14) L("L%=_", 15) \
  " D%=:\n}" : "+f"(x) : "r"(idx))
#define LDT(v, i) asm volatile("ld.const.u32 %0, [%1];" : "=r"(v) : "l"(tab + (i)))

__global__ void k(u64* r, int kind, int fixed, float seed) {
  float x = seed + threadIdx.x;
  unsigned acc = 0, idx = (unsigned)fixed & 15u;
  u64 t0 = 0, t1 = 0;
  switch (kind) {
  case 0:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { FMA4(x); }
    t1 = clk();
    break;
  case 1:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { unsigned v; FMA4(x); LDT(v, idx); acc += v; }
    t1 = clk();
    break;
  case 2:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { unsigned v; FMA4(x); LDT(v, i & 15); acc += v; }
    t1 = clk();
    break;
  case 3:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { unsigned v; FMA4(x); LDT(v, idx); idx = v & 15u; acc += v; }
    t1 = clk();
    break;
  case 4:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { FMA4(x); BRX16(x, idx); }
    t1 = clk();
    break;
  case 5:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { unsigned v; FMA4(x); LDT(v, idx); acc += v; BRX16(x, idx); }
    t1 = clk();
    break;
  }
  if (threadIdx.x == 0) r[0] = t1 - t0;
  if (x == 1234.5f || acc == 7) r[1] = acc;
}

int main() {
  u64* r; CK(cudaMalloc(&r, 64));
  const char* names[6] = {"loop", "uldc_fixed", "uldc_iter", "uldc_chain", "brx_fixed", "uldc_brx_fixed"};
  for (int kind = 0; kind < 6; ++kind) {
    std::vector<double> v;
    for (int rep = 0; rep < 7; ++rep) {
      k<<<1, 32>>>(r, kind, 5, 1.0f); CK(cudaDeviceSynchronize());
      u64 h; CK(cudaMemcpy(&h, r, 8, cudaMemcpyDeviceToHost));
      if (rep >= 2) v.push_back((double)h / ITERS);
    }
    printf("uldc kind=%s cycles_per_iter=%.3f\n", names[kind], median(v));
  }
  return 0;
}
