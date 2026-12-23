// tcgen05's 8-bit MMAs on Blackwell (sm_100a, sm_103a): each result one line, "name value".
// f8_rate_N: cycles per tcgen05.mma.cta_group::1.kind::f8f6f4 (M 128, N, K 32, E4M3 into F32) of 64 back to
//   back, one commit after them; the second of two such passes (as tcgen05.cu's mma_rate_N).
// mx_rate_N: the same of .kind::mxf8f6f4.block_scale.scale_vec::1X, its UE8M0 scale factors in tensor memory:
//   what a block-scaled (MXFP8) GEMM's main loop issues.
// f8_lat_N / mx_lat_N: cycles from one such MMA to its commit's mbarrier completing (median of 64).
// pf8_rate_N / pmx_rate_N (lines 13-16): the same across a CTA pair (a cluster of two, rank 0 issuing
//   .cta_group::2, M 256, each CTA's half of A and D its own), the operands in the 128-byte swizzle Mosaic's
//   tiles take: an MXFP8 grouped GEMM's main loop (Dew's dew_gmm). Every wait gives up after 2^30 cycles;
//   `pair_missed` (line 17) counts the waits given up over the four.
// cp_rate / pcp_rate (lines 18, 19): cycles per tcgen05.cp.32x128b.warpx4 (a scale-factor block, shared to
//   tensor memory) of 64 back to back, one CTA and a pair (cta_group::2). mxg_rate / pmxg_rate (lines 20,
//   21): cycles per group of three such copies then four block-scaled MMAs of 16 groups back to back, one
//   CTA (M 128, N 128: B's 128 rows of the swizzle's tile) and a pair (M 256, N 256): an MXFP8 GEMM's main-loop step, whose copies feed its MMAs'
//   scale factors (Dew's dew_gmm). `cp_missed` (line 22) counts the pair's waits given up.
#include <cstdio>
#include <cstdint>

__device__ __forceinline__ uint64_t clk() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
// K-major, interleaved: 16-byte core matrices, the leading offset 128 bytes, the stride between eight-row groups
// 256 bytes, version 1 (as tcgen05.cu's).
__device__ __forceinline__ unsigned long long sdesc(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | (unsigned long long)(128 >> 4) << 16 |
         (unsigned long long)(256 >> 4) << 32 | 1ull << 46;
}
__device__ __forceinline__ void waitbar(unsigned bar, unsigned phase) {
  unsigned done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
}

// MX 1: block-scaled, its instruction descriptor Table 52's (N at bit 17, UE8M0 scales at bit 23, M / 128 at
// bit 27, both scale-factor IDs 0); else Table 51's (F32 D at bit 4, N at 17, M / 16 at 24). E4M3 both.
template <int N, int MX>
__device__ __forceinline__ void issue(unsigned d, unsigned long long da, unsigned long long db, unsigned sfa, unsigned sfb) {
  if (MX) {
    const unsigned idesc = (N >> 3) << 17 | 1u << 23 | 1u << 27;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n"
                 " tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(d), "l"(da), "l"(db), "r"(idesc), "r"(sfa), "r"(sfb) : "memory");
  } else {
    const unsigned idesc = 1u << 4 | (N >> 3) << 17 | (128 >> 4) << 24;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
  }
}

template <int N, int MX>
__global__ void mma8(uint64_t* out) {
  __shared__ alignas(1024) unsigned char a[128 * 32];
  __shared__ alignas(1024) unsigned char b[256 * 32];
  __shared__ alignas(8) unsigned long long bar;
  __shared__ unsigned taddr;
  const int t = threadIdx.x, warp = t / 32;
  for (int e = t; e < 128 * 32; e += blockDim.x) a[e] = 0;
  for (int e = t; e < 256 * 32; e += blockDim.x) b[e] = 0;
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar);
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barA) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // D in columns 0-255, A's scale factors in column 256, B's in 288 (one UE8M0 byte a row).
  const unsigned d = taddr, sfa = taddr + 256, sfb = taddr + 288;
  if (t == 0) {
    const unsigned long long da = sdesc((unsigned)__cvta_generic_to_shared(a));
    const unsigned long long db = sdesc((unsigned)__cvta_generic_to_shared(b));
    unsigned phase = 0;
    uint64_t lat[64];
    for (int i = 0; i < 64; ++i) {
      uint64_t s = clk();
      issue<N, MX>(d, da, db, sfa, sfb);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(barA) : "memory");
      waitbar(barA, phase); phase ^= 1;
      lat[i] = clk() - s;
    }
#pragma unroll 1
    for (int i = 1; i < 64; ++i)
#pragma unroll 1
      for (int j = i; j > 0 && lat[j - 1] > lat[j]; --j) { uint64_t x = lat[j]; lat[j] = lat[j - 1]; lat[j - 1] = x; }
    out[0] = lat[32];
    uint64_t s = 0;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      s = clk();
      for (int i = 0; i < 64; ++i) issue<N, MX>(d, da, db, sfa, sfb);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(barA) : "memory");
      waitbar(barA, phase); phase ^= 1;
    }
    out[1] = (clk() - s) / 64;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(d) : "memory");
  }
}

// The 128-byte swizzle, K-major (tcgen05.cu's sdesc128).
__device__ __forceinline__ unsigned long long sdesc128(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | 1ull << 16 | (unsigned long long)(1024 >> 4) << 32 |
         1ull << 46 | 2ull << 61;
}
__device__ __forceinline__ unsigned rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// Whether the phase completed within 2^30 cycles.
__device__ __forceinline__ bool waitbarFor(unsigned bar, unsigned phase) {
  const uint64_t s = clk();
  unsigned done = 0;
  while (!done && clk() - s < (1ull << 30))
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
  return done;
}
template <int N, int MX>
__device__ __forceinline__ void issuePair(unsigned d, unsigned long long da, unsigned long long db, unsigned sfa, unsigned sfb) {
  if (MX) {
    const unsigned idesc = (N >> 3) << 17 | 1u << 23 | 2u << 27;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n"
                 " tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(d), "l"(da), "l"(db), "r"(idesc), "r"(sfa), "r"(sfb) : "memory");
  } else {
    const unsigned idesc = 1u << 4 | (N >> 3) << 17 | (256 >> 4) << 24;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
  }
}

template <int N, int MX>
__global__ void __cluster_dims__(2, 1, 1) pair8(uint64_t* out) {
  __shared__ alignas(1024) unsigned char a[128 * 128];
  __shared__ alignas(1024) unsigned char b[128 * 128];
  __shared__ alignas(8) unsigned long long bar;
  __shared__ unsigned taddr;
  const int t = threadIdx.x, warp = t / 32;
  const unsigned r = rank();
  for (int e = t; e < 128 * 128; e += blockDim.x) { a[e] = 0; b[e] = 0; }
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar);
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barA) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned d = taddr, sfa = taddr + 256, sfb = taddr + 288;
  const unsigned long long da = sdesc128((unsigned)__cvta_generic_to_shared(a));
  const unsigned long long db = sdesc128((unsigned)__cvta_generic_to_shared(b));
  if (t == 0) {
    unsigned phase = 0, missed = 0;
    uint64_t s = 0;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      if (r == 0) {
        s = clk();
        for (int i = 0; i < 64; ++i) issuePair<N, MX>(d, da, db, sfa, sfb);
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                     :: "r"(barA), "h"((unsigned short)3) : "memory");
      }
      missed += !waitbarFor(barA, phase);
      phase ^= 1;
    }
    if (r == 0) out[0] = (clk() - s) / 64;
    out[1 + r] = missed;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(d) : "memory");
  }
}

// Copies (KIND 0: 64 of them), groups (KIND 1: 16 of three copies and four MMAs), commits (KIND 2: 64 of them, to
// three barriers in turn, nothing waiting on them) or groups each ending in three such commits (KIND 3: a GEMM's
// stage releases), on one CTA (PAIR 0) or a cluster pair, rank 0 issuing; the cycles per copy, group or commit of
// the second of two passes.
// tcgen05.commit of the issuer's tcgen05 operations to `bar`: a pair's multicast to both CTAs' barriers.
template <int PAIR> __device__ __forceinline__ void commitTo(unsigned bar) {
  if (PAIR)
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                 :: "r"(bar), "h"((unsigned short)3) : "memory");
  else
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(bar) : "memory");
}

template <int PAIR, int KIND>
__global__ void __cluster_dims__(PAIR ? 2 : 1, 1, 1) cpmx(uint64_t* out) {
  __shared__ alignas(1024) unsigned char a[128 * 128];
  __shared__ alignas(1024) unsigned char b[128 * 128];
  __shared__ alignas(1024) unsigned char sf[3 * 1024];  // 32 rows a block, 256 bytes between eight-row groups
  __shared__ alignas(8) unsigned long long bar;
  __shared__ alignas(8) unsigned long long cbar[3];
  __shared__ unsigned taddr;
  const int t = threadIdx.x, warp = t / 32;
  const unsigned r = PAIR ? rank() : 0;
  for (int e = t; e < 128 * 128; e += blockDim.x) { a[e] = 0; b[e] = 0; }
  for (int e = t; e < 3 * 1024; e += blockDim.x) sf[e] = 127;
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar);
  const unsigned barC = (unsigned)__cvta_generic_to_shared(&cbar[0]);
  if (warp == 0) {
    if (PAIR) {
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    } else {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
  }
  if (t == 0)
    for (int k = 0; k < 4; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(k == 0 ? barA : barC + 8 * (k - 1)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (PAIR) clusterSync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // D in columns 0-255, the three scale-factor blocks at columns 256, 276 and 280 (the kernel's 0x14 and 0x18 past).
  const unsigned d = taddr, s0 = taddr + 256, s1 = taddr + 276, s2 = taddr + 280;
  const unsigned long long da = sdesc128((unsigned)__cvta_generic_to_shared(a));
  const unsigned long long db = sdesc128((unsigned)__cvta_generic_to_shared(b));
  const unsigned sfs = (unsigned)__cvta_generic_to_shared(sf);
  const unsigned long long c0 = sdesc(sfs), c1 = sdesc(sfs + 1024), c2 = sdesc(sfs + 2048);
  if (t == 0) {
    unsigned phase = 0, missed = 0;
    uint64_t s = 0;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      if (r == 0) {
        s = clk();
        if (KIND == 0) {
          for (int i = 0; i < 64; ++i) {
            if (PAIR) asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(s0), "l"(c0) : "memory");
            else asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(s0), "l"(c0) : "memory");
          }
        } else if (KIND == 2) {
          for (int i = 0; i < 64; ++i) commitTo<PAIR>(barC + 8 * (i % 3));
        } else {
          for (int i = 0; i < 16; ++i) {
            if (PAIR) {
              asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(s0), "l"(c0) : "memory");
              asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(s1), "l"(c1) : "memory");
              asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(s2), "l"(c2) : "memory");
              for (int k = 0; k < 4; ++k) issuePair<256, 1>(d, da, db, s1, s0);
            } else {
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(s0), "l"(c0) : "memory");
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(s1), "l"(c1) : "memory");
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(s2), "l"(c2) : "memory");
              for (int k = 0; k < 4; ++k) issue<128, 1>(d, da, db, s1, s0);
            }
            if (KIND == 3)
              for (int k = 0; k < 3; ++k) commitTo<PAIR>(barC + 8 * k);
          }
        }
        if (PAIR)
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                       :: "r"(barA), "h"((unsigned short)3) : "memory");
        else
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(barA) : "memory");
      }
      missed += !waitbarFor(barA, phase);
      phase ^= 1;
    }
    if (r == 0) out[0] = (clk() - s) / (KIND == 0 || KIND == 2 ? 64 : 16);
    out[1 + r] = missed;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (PAIR) clusterSync();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (PAIR) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(d) : "memory");
    else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(d) : "memory");
  }
}

unsigned long long pairMissed, cpMissed;

template <int PAIR, int KIND> void runCp(const char* name) {
  uint64_t* o; cudaMalloc(&o, 24); cudaMemset(o, 0, 24);
  cpmx<PAIR, KIND><<<PAIR ? 2 : 1, 128>>>(o); cudaDeviceSynchronize();
  uint64_t h[3]; cudaMemcpy(h, o, 24, cudaMemcpyDeviceToHost);
  printf("%s %llu\n", name, (unsigned long long)h[0]);
  cpMissed += h[1] + h[2];
  cudaFree(o);
}


template <int N, int MX> void runPair() {
  uint64_t* o; cudaMalloc(&o, 24); cudaMemset(o, 0, 24);
  pair8<N, MX><<<2, 128>>>(o); cudaDeviceSynchronize();
  uint64_t h[3]; cudaMemcpy(h, o, 24, cudaMemcpyDeviceToHost);
  printf("p%s_rate_%d %llu\n", MX ? "mx" : "f8", N, (unsigned long long)h[0]);
  pairMissed += h[1] + h[2];
  cudaFree(o);
}

template <int N, int MX> void run() {
  uint64_t* o; cudaMalloc(&o, 16);
  mma8<N, MX><<<1, 128>>>(o); cudaDeviceSynchronize();
  uint64_t h[2]; cudaMemcpy(h, o, 16, cudaMemcpyDeviceToHost);
  const char* k = MX ? "mx" : "f8";
  printf("%s_lat_%d %llu\n%s_rate_%d %llu\n", k, N, (unsigned long long)h[0], k, N, (unsigned long long)h[1]);
  cudaFree(o);
}

int main() {
  run<64, 0>(); run<128, 0>(); run<256, 0>();
  run<64, 1>(); run<128, 1>(); run<256, 1>();
  runPair<128, 0>(); runPair<256, 0>(); runPair<128, 1>(); runPair<256, 1>();
  printf("pair_missed %llu\n", pairMissed);
  runCp<0, 0>("cp_rate"); runCp<1, 0>("pcp_rate"); runCp<0, 1>("mxg_rate"); runCp<1, 1>("pmxg_rate");
  printf("cp_missed %llu\n", cpMissed);
  cpMissed = 0;
  runCp<0, 2>("cmt_rate"); runCp<1, 2>("pcmt_rate"); runCp<0, 3>("mxc_rate"); runCp<1, 3>("pmxc_rate");
  printf("cmt_missed %llu\n", cpMissed);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { printf("error %s\n", cudaGetErrorString(e)); return 1; }
  return 0;
}
