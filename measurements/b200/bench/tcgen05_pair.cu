// tcgen05 across a CTA pair on the B200 (sm_100a): a cluster of two CTAs, rank 0 issuing
// tcgen05.mma.cta_group::2.kind::f16 (M 256: each CTA's 128 rows of A and of D in its own shared
// and tensor memory, B's N columns split between them), each result one line, "name value".
// pair_lat_N: cycles from one MMA (K 16, f16 into f32) to its commit's mbarrier completing on rank 0,
//   one at a time (median of 64).
// pair_rate_N: cycles per MMA of 64 back to back, one commit after them (multicast to both CTAs).
// The first B200 run (calibration-e83e389072c9) never returned from its first launch. Every wait now gives up
// after 2^30 cycles, and each rank's thread 0 posts its stage and iteration to mapped host memory. A launch not
// done in 30 s prints `pair_hang_N` with both ranks' stage and iteration and ends the process, so the benches
// after it still run. Each launch's `pair_status_N` line (its waits given up) follows the six result lines.
// The B200 (calibration-472713f0b792) ran N 128 at 95 cycles an MMA, against 67 for one CTA's M 128 N 128 and 53
// and 133 for the pair at N 64 and 256. Lines 10-18 repeat the three in the 128-byte swizzle Mosaic's and
// CUTLASS's tiles take (`pair_lat_sw128_N`, `pair_rate_sw128_N`, then their status lines), to tell a layout's
// cost from the pair's own.
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <thread>
#include <unistd.h>
#include <cuda_fp16.h>

__device__ __forceinline__ uint64_t clk() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ unsigned long long sdesc(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | (unsigned long long)(128 >> 4) << 16 |
         (unsigned long long)(256 >> 4) << 32 | 1ull << 46;
}
// The 128-byte swizzle, K-major (tcgen05.cu's sdesc128): stride between eight-row groups 1024, layout 2.
__device__ __forceinline__ unsigned long long sdesc128(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | 1ull << 16 | (unsigned long long)(1024 >> 4) << 32 |
         1ull << 46 | 2ull << 61;
}
// Whether the phase completed within 2^30 cycles.
__device__ __forceinline__ bool waitbar(unsigned bar, unsigned phase) {
  const uint64_t s = clk();
  unsigned done = 0;
  while (!done && clk() - s < (1ull << 30))
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
  return done;
}
// Thread 0 of rank r posts what it reached: prog[r] its stage, prog[2 + r] its iteration, prog[4 + r] its waits given up.
__device__ __forceinline__ void post(volatile unsigned* prog, unsigned at, unsigned v) { prog[at] = v; __threadfence_system(); }
__device__ __forceinline__ unsigned rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void mmaPair(unsigned d, unsigned long long da, unsigned long long db, unsigned idesc) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
}
__device__ __forceinline__ void commitPair(unsigned bar) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(bar), "h"((unsigned short)3) : "memory");
}

template <int N, int SW>
__global__ void __cluster_dims__(2, 1, 1) pair(uint64_t* out, volatile unsigned* prog) {
  __shared__ alignas(1024) unsigned char a[128 * 128];  // 128 rows of 128 bytes: the swizzle's tile, K 64
  __shared__ alignas(1024) unsigned char b[128 * 128];
  __shared__ alignas(8) unsigned long long bar;
  __shared__ unsigned taddr;
  const int t = threadIdx.x, warp = t / 32;
  const unsigned r = rank();
  for (int e = t; e < 128 * 64; e += blockDim.x) { ((__half*)a)[e] = __float2half(0.0f); ((__half*)b)[e] = __float2half(0.0f); }
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar);
  if (t == 0) post(prog, r, 1);
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (t == 0) post(prog, r, 2);
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barA) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (t == 0) post(prog, r, 3);
  const unsigned d = taddr;
  const unsigned sa = (unsigned)__cvta_generic_to_shared(a), sb = (unsigned)__cvta_generic_to_shared(b);
  const unsigned long long da = SW ? sdesc128(sa) : sdesc(sa);
  const unsigned long long db = SW ? sdesc128(sb) : sdesc(sb);
  const unsigned idesc = 1u << 4 | (N >> 3) << 17 | (256 >> 4) << 24;
  if (t == 0) {
    unsigned phase = 0, missed = 0;
    uint64_t lat[64];
    for (int i = 0; i < 64; ++i) {
      if (r == 0) {
        uint64_t s = clk();
        mmaPair(d, da, db, idesc);
        commitPair(barA);
        missed += !waitbar(barA, phase);
        lat[i] = clk() - s;
      } else {
        missed += !waitbar(barA, phase);
      }
      phase ^= 1;
      post(prog, 2 + r, i + 1);
    }
    post(prog, r, 4);
    if (r == 0) {
      for (int i = 1; i < 64; ++i) for (int j = i; j > 0 && lat[j - 1] > lat[j]; --j) { uint64_t x = lat[j]; lat[j] = lat[j - 1]; lat[j - 1] = x; }
      out[0] = lat[32];
    }
    // The rate: 64 back to back, one commit, which rank 1 waits for too.
    if (r == 0) {
      uint64_t s = clk();
      for (int i = 0; i < 64; ++i) mmaPair(d, da, db, idesc);
      commitPair(barA);
      missed += !waitbar(barA, phase);
      out[1] = (clk() - s) / 64;
    } else {
      missed += !waitbar(barA, phase);
    }
    post(prog, 4 + r, missed);
    post(prog, r, 5);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  if (t == 0) post(prog, r, 6);
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(d) : "memory");
  }
  if (t == 0) post(prog, r, 7);
}

volatile unsigned* prog;  // mapped host memory, six words (`post`)
char status[6][112];

// One launch: its two results, or, if it is not done in 30 s, where each rank stopped, and the process ends.
template <int N, int SW> void run(int i) {
  const char* sw = SW ? "sw128_" : "";
  uint64_t* o; cudaMalloc(&o, 16); cudaMemset(o, 0, 16);
  for (int k = 0; k < 6; ++k) prog[k] = 0;
  pair<N, SW><<<2, 128>>>(o, prog);
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (cudaStreamQuery(0) == cudaErrorNotReady) {
    if (std::chrono::steady_clock::now() > until) {
      printf("pair_hang_%s%d rank0_stage=%u rank1_stage=%u rank0_iter=%u rank1_iter=%u\n", sw, N, prog[0], prog[1],
             prog[2], prog[3]);
      fflush(stdout);
      _exit(3);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  uint64_t h[2]; cudaMemcpy(h, o, 16, cudaMemcpyDeviceToHost);
  printf("pair_lat_%s%d %llu\npair_rate_%s%d %llu\n", sw, N, (unsigned long long)h[0], sw, N, (unsigned long long)h[1]);
  fflush(stdout);
  snprintf(status[i], sizeof status[i], "pair_status_%s%d rank0_missed=%u rank1_missed=%u rank0_stage=%u rank1_stage=%u",
           sw, N, prog[4], prog[5], prog[0], prog[1]);
  cudaFree(o);
}

int main() {
  unsigned* p;
  if (cudaHostAlloc(&p, 6 * sizeof(unsigned), cudaHostAllocMapped) != cudaSuccess) { printf("error hostalloc\n"); return 1; }
  prog = p;
  run<64, 0>(0); run<128, 0>(1); run<256, 0>(2);
  for (int i = 0; i < 3; ++i) printf("%s\n", status[i]);
  run<64, 1>(3); run<128, 1>(4); run<256, 1>(5);
  for (int i = 3; i < 6; ++i) printf("%s\n", status[i]);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { printf("error %s\n", cudaGetErrorString(e)); return 1; }
  return 0;
}
