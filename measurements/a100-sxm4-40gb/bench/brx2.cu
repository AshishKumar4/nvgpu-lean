// An indirect branch's cost to a lone warp by how its target is loaded: one warp runs 2048
// iterations of a 4-FFMA dependent chain plus a brx.idx over 16 targets at a launch-fixed index
// that is uniform (ULDC c[0x2][UR], BRXU: 0), or per thread as far as the compiler knows (LDC
// c[0x2][R], BRX: 1); the same with the index varying by iteration (2, 3); and a per-thread
// launch-fixed index loaded from a __constant__ table and added into the chain, no branch (4).
// Cycles an iteration; a kernel a kind.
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

template <int KIND>
__global__ void k(u64* r, int fixed, float seed) {
  float x = seed + threadIdx.x;
  // Zero for every thread of a launch of up to 1024 threads, which the compiler cannot know.
  const unsigned lane0 = threadIdx.x >> 10;
  unsigned acc = 0;
  const u64 t0 = clk();
#pragma unroll 1
  for (int i = 0; i < ITERS; ++i) {
    FMA4(x);
    if (KIND == 0) BRX16(x, (unsigned)fixed & 15u);
    if (KIND == 1) BRX16(x, ((unsigned)fixed + lane0) & 15u);
    if (KIND == 2) BRX16(x, ((unsigned)fixed + i) & 15u);
    if (KIND == 3) BRX16(x, ((unsigned)fixed + i + lane0) & 15u);
    if (KIND == 4) acc += tab[((unsigned)fixed + lane0) & 15u];
  }
  const u64 t1 = clk();
  if (threadIdx.x == 0) r[0] = t1 - t0;
  if (x == 1234.5f || acc == 7) r[1] = acc;
}

template <int KIND>
static void run(u64* r, const char* name) {
  std::vector<double> v;
  for (int rep = 0; rep < 7; ++rep) {
    k<KIND><<<1, 32>>>(r, 5, 1.0f); CK(cudaDeviceSynchronize());
    u64 h; CK(cudaMemcpy(&h, r, 8, cudaMemcpyDeviceToHost));
    if (rep >= 2) v.push_back((double)h / ITERS);
  }
  printf("brx2 kind=%s cycles_per_iter=%.3f\n", name, median(v));
}

int main() {
  u64* r; CK(cudaMalloc(&r, 64));
  run<0>(r, "fixed_uniform"); run<1>(r, "fixed_per_thread"); run<2>(r, "iter_uniform"); run<3>(r, "iter_per_thread");
  run<4>(r, "ldc_fixed_per_thread");
  return 0;
}
