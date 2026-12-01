// Load-to-use latency by level: dependent chases through shared memory, a cluster peer's shared
// memory (DSMEM), L1, L2 and HBM. Global chases walk a random permutation of 128-byte lines; the
// per-step samples of the L2 chase expose the near/far partition split.
#include "common.cuh"
#include <random>

constexpr int STEPS = 512;

template <bool CG>
__global__ void chase_global(const unsigned* next, u64* r, unsigned* samples) {
  unsigned idx = 0;
  for (int p = 0; p < 2; ++p) {  // pass 0 cold, pass 1 warm
    const u64 t0 = clk();
    for (int s = 0; s < STEPS; ++s) {
      const u64 a = clk();
      unsigned v;
      if (CG) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(next + idx) : "memory");
      else asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(next + idx) : "memory");
      idx = v;
      if (p == 1) samples[s] = (unsigned)(clk() - a);
    }
    r[p] = (clk() - t0) / STEPS;
  }
  if (idx == 0xffffffffu) r[2] = idx;
}

__global__ void __cluster_dims__(2, 1, 1) chase_shared(u64* r) {
  __shared__ unsigned next[1024];
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) next[i] = (i * 97 + 31) % 1024;
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (rank == 0 && threadIdx.x == 0) {
    const unsigned base = smem_addr(next);
    unsigned peer; asm volatile("mapa.shared::cluster.u32 %0, %1, 1;" : "=r"(peer) : "r"(base));
    unsigned idx = 0;
    u64 t0 = clk();
    for (int s = 0; s < STEPS; ++s) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(idx) : "r"(base + 4 * idx) : "memory");
    r[0] = (clk() - t0) / STEPS;
    t0 = clk();
    for (int s = 0; s < STEPS; ++s) asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(idx) : "r"(peer + 4 * idx) : "memory");
    r[1] = (clk() - t0) / STEPS;
    if (idx == 0xffffffffu) r[2] = idx;
  }
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

int main() {
  Flusher flush;
  u64* r; unsigned* samples;
  CK(cudaMalloc(&r, 32)); CK(cudaMalloc(&samples, STEPS * 4));
  u64 h[2];
  chase_shared<<<2, 32>>>(r); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, r, 16, cudaMemcpyDeviceToHost));
  printf("mem level=shared cycles=%llu\nmem level=dsmem cycles=%llu\n", h[0], h[1]);
  std::mt19937 rng(7);
  for (size_t bytes : {size_t(16) << 10, size_t(256) << 10, size_t(4) << 20, size_t(32) << 20, size_t(1) << 30}) {
    const size_t lines = bytes / 128;
    std::vector<unsigned> perm(lines);
    for (size_t i = 0; i < lines; ++i) perm[i] = (unsigned)i;
    std::shuffle(perm.begin() + 1, perm.end(), rng);
    std::vector<unsigned> next(bytes / 4, 0);
    for (size_t i = 0; i < lines; ++i) next[perm[i] * 32] = perm[(i + 1) % lines] * 32;
    unsigned* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemcpy(d, next.data(), bytes, cudaMemcpyHostToDevice));
    for (int cg = 0; cg < 2; ++cg) {
      flush();
      if (cg) chase_global<true><<<1, 1>>>(d, r, samples); else chase_global<false><<<1, 1>>>(d, r, samples);
      CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, r, 16, cudaMemcpyDeviceToHost));
      std::vector<unsigned> s(STEPS); CK(cudaMemcpy(s.data(), samples, STEPS * 4, cudaMemcpyDeviceToHost));
      std::sort(s.begin(), s.end());
      printf("mem level=global footprint_kb=%zu path=%s cold=%llu warm=%llu warm_p10=%u warm_p50=%u warm_p90=%u\n",
             bytes >> 10, cg ? "cg" : "ca", h[0], h[1], s[STEPS / 10], s[STEPS / 2], s[9 * STEPS / 10]);
    }
    CK(cudaFree(d));
  }
  return 0;
}
