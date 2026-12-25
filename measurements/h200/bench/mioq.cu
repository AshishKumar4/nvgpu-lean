// The memory-input path a sub-partition takes memory accesses through: a warp issues N independent accesses of one
// kind back to back between two clock reads, no load's result used until after the second (ptxas may still make the
// second read wait for one load: its scoreboards are its own). Run alone, on four sub-partitions at once (one warp
// each) and four warps on one sub-partition (warps 0, 4, 8 and 12 of 16), where the warps' accesses meet in the
// sub-partition's path and its rate shows. Each line: the kind (LDS.32, LDS.64, LDS.128, STS.32, STS.64, and
// LDG.E.32 hitting in the L1, its lines loaded once before), the case, N, and the median over warps and 9 launches
// of the cycles from the first clock read to the second.
#include "common.cuh"

template <int N, int K>
__global__ void mioq(u64* r, int active, const unsigned* g) {
  __shared__ __align__(16) unsigned table[4096];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  for (int i = tid; i < 4096; i += blockDim.x) table[i] = i;
  __syncthreads();
  if (!((active >> warp) & 1)) return;
  unsigned warm = 0;
  if constexpr (K == 5)
    for (int i = 0; i < 32; ++i) warm += __ldca(g + i * 32 + lane);
  constexpr int bytes = K == 1 || K == 4 ? 8 : K == 2 ? 16 : 4;
  // Each access a contiguous span of the warp's lanes, at its own place (N * 32 * bytes fits the table for N <= 32
  // at 16 bytes).
  const unsigned base = smem_addr(table) + lane * bytes;
  unsigned v[N];
  u64 t0, t1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const unsigned a = base + i * 32 * bytes;
    if constexpr (K == 0) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v[i]) : "r"(a) : "memory");
    if constexpr (K == 1) {
      unsigned x, y;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "r"(a) : "memory");
      v[i] = x ^ y;
    }
    if constexpr (K == 2) {
      unsigned x, y, z, w;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a) : "memory");
      v[i] = x ^ y ^ z ^ w;
    }
    if constexpr (K == 3) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(a) : "memory"); v[i] = 0; }
    if constexpr (K == 5)
      asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v[i]) : "l"(g + i * 32 + lane) : "memory");
    if constexpr (K == 4) { asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(a), "r"(a), "r"(lane) : "memory"); v[i] = 0; }
  }
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) :: "memory");
  unsigned s = warm;
#pragma unroll
  for (int i = 0; i < N; ++i) s += v[i];
  if (lane == 0) { r[2 * warp] = t1 - t0; r[2 * warp + 1] = s; }
}

template <int N, int K>
void run(const char* kind, const char* name, int threads, int active, u64* d, const unsigned* g) {
  std::vector<double> all;
  for (int rep = 0; rep < 9; ++rep) {
    CK(cudaMemset(d, 0, 64 * sizeof(u64)));
    mioq<N, K><<<1, threads>>>(d, active, g);
    CK(cudaDeviceSynchronize());
    u64 h[64];
    CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    for (int w = 0; w < threads / 32; ++w)
      if ((active >> w) & 1) all.push_back((double)h[2 * w]);
  }
  std::sort(all.begin(), all.end());
  printf("mioq kind=%s case=%s n=%d cycles=%.0f\n", kind, name, N, all[all.size() / 2]);
}

template <int N, int K>
void cases(const char* kind, u64* d, const unsigned* g) {
  run<N, K>(kind, "alone", 32, 0x1, d, g);
  run<N, K>(kind, "four_partitions", 128, 0xf, d, g);
  run<N, K>(kind, "one_partition", 512, 0x1111, d, g);
}

template <int K>
void sweep(const char* kind, u64* d, const unsigned* g) {
  cases<1, K>(kind, d, g); cases<2, K>(kind, d, g); cases<4, K>(kind, d, g); cases<8, K>(kind, d, g);
  cases<16, K>(kind, d, g); cases<32, K>(kind, d, g);
}

int main() {
  u64* d;
  CK(cudaMalloc(&d, 64 * sizeof(u64)));
  unsigned* g;
  CK(cudaMalloc(&g, 4096));
  CK(cudaMemset(g, 0, 4096));
  sweep<0>("lds32", d, g); sweep<1>("lds64", d, g); sweep<2>("lds128", d, g); sweep<3>("sts32", d, g);
  sweep<4>("sts64", d, g); sweep<5>("ldg32", d, g);
  return 0;
}
