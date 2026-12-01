// An indirect branch's and an indexed constant load's cost to a lone warp: one warp runs 2048
// iterations of a loop whose body is a 4-FFMA dependent chain and, by kind, nothing more (0); a
// constant-table load indexed by the iteration, added into the chain (1); a switch over 16 cases
// on the iteration (2, a jump table: an indexed constant load and a BRX); the same switch on a
// value fixed for the launch (3; nvcc makes both switches branch trees); an indirect branch
// (PTX brx.idx, SASS BRX) over 16 targets on the iteration (4) and on a fixed value (5). Cycles an
// iteration; the SASS is printed beside.
#include "common.cuh"

constexpr int ITERS = 2048;
__constant__ unsigned tab[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

#define FMA4(x) asm volatile("fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;\n fma.rn.f32 %0, %0, %0, %0;" : "+f"(x))
#define T16(p) p "0, " p "1, " p "2, " p "3, " p "4, " p "5, " p "6, " p "7, " p "8, " p "9, " p "10, " p "11, " p "12, " p "13, " p "14, " p "15"
#define L(p, n) p #n ": add.f32 %0, %0, " #n ".0; bra.uni D%=;\n"
#define BRX16(x, idx) asm volatile("{\n TS%=: .branchtargets " T16("L%=_") ";\n brx.idx %1, TS%=;\n" \
  L("L%=_", 0) L("L%=_", 1) L("L%=_", 2) L("L%=_", 3) L("L%=_", 4) L("L%=_", 5) L("L%=_", 6) L("L%=_", 7) \
  L("L%=_", 8) L("L%=_", 9) L("L%=_", 10) L("L%=_", 11) L("L%=_", 12) L("L%=_", 13) L("L%=_", 14) L("L%=_", 15) \
  " D%=:\n}" : "+f"(x) : "r"(idx))
#define CASE(n) case n: asm volatile("add.f32 %0, %0, " #n ".0;" : "+f"(x)); break;

__global__ void k(u64* r, int kind, int fixed, float seed) {
  float x = seed + threadIdx.x;
  unsigned acc = 0;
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
    for (int i = 0; i < ITERS; ++i) { FMA4(x); acc += tab[(i + __float_as_uint(x)) & 15]; x = __uint_as_float(__float_as_uint(x) ^ (acc & 1)); }
    t1 = clk();
    break;
  case 2:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) {
      FMA4(x);
      switch ((i + __float_as_uint(x)) & 15) { CASE(0) CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7)
        CASE(8) CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) }
    }
    t1 = clk();
    break;
  case 3:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) {
      FMA4(x);
      switch (fixed & 15) { CASE(0) CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7)
        CASE(8) CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) }
    }
    t1 = clk();
    break;
  case 4:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { FMA4(x); BRX16(x, (unsigned)(i + __float_as_uint(x)) & 15u); }
    t1 = clk();
    break;
  case 5:
    t0 = clk();
#pragma unroll 1
    for (int i = 0; i < ITERS; ++i) { FMA4(x); BRX16(x, (unsigned)fixed & 15u); }
    t1 = clk();
    break;
  }
  if (threadIdx.x == 0) r[0] = t1 - t0;
  if (x == 1234.5f || acc == 7) r[1] = acc;
}

int main() {
  u64* r; CK(cudaMalloc(&r, 64));
  const char* names[6] = {"loop", "ldc_indexed", "switch_varying", "switch_fixed", "brx_varying", "brx_fixed"};
  u64 h;
  for (int kind = 0; kind < 6; ++kind) {
    std::vector<double> v;
    for (int rep = 0; rep < 5; ++rep) {
      k<<<1, 32>>>(r, kind, 5, 1.0f); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(&h, r, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h);
    }
    printf("brx kind=%s cycles_per_iter=%.3f\n", names[kind], median(v) / ITERS);
  }
  return 0;
}
