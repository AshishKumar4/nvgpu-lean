// The memory-input queue a sub-partition holds shared loads in: a warp issues N independent LDS.32 back to back
// between two clock reads, none of their results used until after the second, so the second read issues once the
// last load is accepted. Up to the queue's depth the loads issue a cycle or two apart; past it each waits for one to
// leave (the sub-partition's address unit, the SM's shared pipe). Run alone, on four sub-partitions at once (one warp
// each) and four warps on one sub-partition (warps 0, 4, 8 and 12 of 16). Each line: the case, N, and the median over
// warps and 9 launches of the cycles from the first clock read to the second.
#include "common.cuh"

template <int N>
__global__ void mioq(u64* r, int active) {
  __shared__ unsigned table[1024];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  for (int i = tid; i < 1024; i += blockDim.x) table[i] = i;
  __syncthreads();
  if (!((active >> warp) & 1)) return;
  const unsigned base = smem_addr(table) + lane * 4;
  unsigned v[N];
  u64 t0, t1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v[i]) : "r"(base + (i % 8) * 128) : "memory");
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) :: "memory");
  unsigned s = 0;
#pragma unroll
  for (int i = 0; i < N; ++i) s += v[i];
  if (lane == 0) { r[2 * warp] = t1 - t0; r[2 * warp + 1] = s; }
}

template <int N>
void run(const char* name, int threads, int active, u64* d) {
  std::vector<double> all;
  for (int rep = 0; rep < 9; ++rep) {
    CK(cudaMemset(d, 0, 64 * sizeof(u64)));
    mioq<N><<<1, threads>>>(d, active);
    CK(cudaDeviceSynchronize());
    u64 h[64];
    CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    for (int w = 0; w < threads / 32; ++w)
      if ((active >> w) & 1) all.push_back((double)h[2 * w]);
  }
  std::sort(all.begin(), all.end());
  printf("mioq case=%s n=%d cycles=%.0f\n", name, N, all[all.size() / 2]);
}

template <int N>
void cases(u64* d) {
  run<N>("alone", 32, 0x1, d);
  run<N>("four_partitions", 128, 0xf, d);
  run<N>("one_partition", 512, 0x1111, d);
}

int main() {
  u64* d;
  CK(cudaMalloc(&d, 64 * sizeof(u64)));
  cases<1>(d); cases<2>(d); cases<3>(d); cases<4>(d); cases<5>(d); cases<6>(d); cases<8>(d); cases<10>(d);
  cases<12>(d); cases<16>(d); cases<24>(d); cases<32>(d);
  return 0;
}
