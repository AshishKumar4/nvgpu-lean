// tcgen05 and tensor memory on the B200 (sm_100a): each result one line, "name value".
// mma_lat_N: cycles from a tcgen05.mma.cta_group::1.kind::f16 (M 128, N, K 16, f16 into f32) to its
//   commit's mbarrier completing, one at a time (median of 64).
// mma_rate_N: cycles per MMA of 64 back to back, one commit after them; the second of two such passes, its
//   code warm (the sort is kept a loop: unrolled, it made the kernel 1.36 MB of SASS and the first pass a
//   measure of code fetch from L2, receipt nvgpu-a10-trace-mma64-r1).
// ld_lat_xR / st_lat_xR: cycles of tcgen05.ld.32x32b.xR then tcgen05.wait::ld (st likewise).
// ld_chain_x1: cycles a tcgen05.ld.32x32b.x1 in a chain, each one's column from the value the one before loaded.
// alloc / dealloc: cycles of tcgen05.alloc/dealloc of 128 columns by one warp.
// group_lat_M_N / group_rate_M_N: 16 MMAs of M x N x 16, commit, wait, tcgen05.ld 16x256b.x4 (see `group`).
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>

__device__ __forceinline__ uint64_t clk() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ unsigned long long sdesc(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | (unsigned long long)(128 >> 4) << 16 |
         (unsigned long long)(256 >> 4) << 32 | 1ull << 46;
}
// The 128-byte swizzle, K-major (PTX ISA, tcgen05 shared memory descriptor): the leading offset unused (1), the
// stride between eight-row groups 1024 bytes, version 1, layout 2 (SWIZZLE_128B); the tile 1024-aligned.
__device__ __forceinline__ unsigned long long sdesc128(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | 1ull << 16 | (unsigned long long)(1024 >> 4) << 32 |
         1ull << 46 | 2ull << 61;
}
__device__ __forceinline__ void waitbar(unsigned bar, unsigned phase) {
  unsigned done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
}

template <int N>
__global__ void mma(uint64_t* out) {
  __shared__ alignas(1024) unsigned char a[128 * 16 * 2];
  __shared__ alignas(1024) unsigned char b[256 * 16 * 2];
  __shared__ alignas(8) unsigned long long bar;
  __shared__ unsigned taddr;
  const int t = threadIdx.x, warp = t / 32;
  for (int e = t; e < 128 * 16; e += blockDim.x) ((__half*)a)[e] = __float2half(0.0f);
  for (int e = t; e < 256 * 16; e += blockDim.x) ((__half*)b)[e] = __float2half(0.0f);
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar);
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barA) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned d = taddr;
  if (t == 0) {
    const unsigned long long da = sdesc((unsigned)__cvta_generic_to_shared(a));
    const unsigned long long db = sdesc((unsigned)__cvta_generic_to_shared(b));
    const unsigned idesc = 1u << 4 | (N >> 3) << 17 | (128 >> 4) << 24;
    unsigned phase = 0;
    uint64_t lat[64];
    for (int i = 0; i < 64; ++i) {
      uint64_t s = clk();
      asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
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
      for (int i = 0; i < 64; ++i)
        asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(barA) : "memory");
      waitbar(barA, phase); phase ^= 1;
    }
    out[1] = (clk() - s) / 64;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(d) : "memory");
  }
}

__global__ void moves(uint64_t* out, uint32_t* sink) {
  __shared__ unsigned taddr;
  const int t = threadIdx.x;
  uint64_t s = clk();
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
  uint64_t alloc = clk() - s;
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  __syncwarp();
  const unsigned d = taddr;
  uint32_t r0 = 0, acc = 0;
  uint64_t ld1 = ~0ull, ld8 = ~0ull, st1 = ~0ull, st8 = ~0ull;
  for (int i = 0; i < 16; ++i) {
    uint32_t v[8];
    s = clk();
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(d), "r"(r0 + i) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    st1 = min(st1, clk() - s);
    s = clk();
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1};" :: "r"(d), "r"(r0 + i) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    st8 = min(st8, clk() - s);
    s = clk();
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v[0]) : "r"(d) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    acc += v[0];
    ld1 = min(ld1, clk() - s);
    s = clk();
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "r"(d) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    for (int j = 0; j < 8; ++j) acc += v[j];
    ld8 = min(ld8, clk() - s);
  }
  // ld_chain_x1: cycles a tcgen05.ld.x1 whose column comes from the previous one's value, 64 in a chain (every
  // column holds 15 from the last x8 store, so the address stays d): the load's latency to its use, which
  // ld_lat_x1 (a load and its wait between two clock reads, 3 cycles) does not show.
  uint32_t a = d;
  s = clk();
#pragma unroll 1
  for (int i = 0; i < 64; ++i) {
    uint32_t v;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(a) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    a = d + (v - (r0 + 15));
  }
  const uint64_t chain = (clk() - s) / 64;
  acc += a;
  s = clk();
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" :: "r"(d) : "memory");
  uint64_t dealloc = clk() - s;
  sink[t] = acc;
  if (t == 0) { out[0] = alloc; out[1] = dealloc; out[2] = ld1; out[3] = ld8; out[4] = st1; out[5] = st8; out[6] = chain; }
}

// group_lat_M_N: cycles from the first of 16 back-to-back kind::f16 MMAs (M x N x 16) to the warp holding the
// result in registers: the commit's mbarrier completing, then tcgen05.ld.16x256b.x4 and its wait (median of 16).
// The chain a GDN recurrence program runs between its products and its arithmetic (Dew's recurrence_solved:
// 16 MMAs, a commit, the wait, a 16x256b.x4 load). group_rate_M_N: cycles per MMA of 64 back to back, the
// second of two passes (as mma_rate_N), at that shape. SW: the operands' layout, 0 the interleaved one the
// other cases read (sdesc), 1 the 128-byte swizzle Mosaic's and CUTLASS's tiles take (K-major, rows of 128
// bytes, eight-row groups 1024 apart: sdesc128), printed group_lat_sw128_M_N / group_rate_sw128_M_N.
template <int M, int N, int SW>
__global__ void group(uint64_t* out, uint32_t* sink) {
  __shared__ alignas(1024) unsigned char a[128 * 128];
  __shared__ alignas(1024) unsigned char b[128 * 128];
  __shared__ alignas(8) unsigned long long bar;
  __shared__ unsigned taddr;
  const int t = threadIdx.x, warp = t / 32;
  for (int e = t; e < 128 * 64; e += blockDim.x) ((__half*)a)[e] = __float2half(0.0f);
  for (int e = t; e < 128 * 64; e += blockDim.x) ((__half*)b)[e] = __float2half(0.0f);
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar);
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barA) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned d = taddr;
  if (warp == 0) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(a), sb = (unsigned)__cvta_generic_to_shared(b);
    const unsigned long long da = SW ? sdesc128(sa) : sdesc(sa);
    const unsigned long long db = SW ? sdesc128(sb) : sdesc(sb);
    const unsigned idesc = 1u << 4 | (N >> 3) << 17 | (M >> 4) << 24;
    unsigned phase = 0;
    uint32_t acc = 0;
    uint64_t lat[16];
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      __syncwarp();
      const uint64_t s = clk();
      if (t == 0) {
        for (int j = 0; j < 16; ++j)
          asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(barA) : "memory");
      }
      __syncwarp();
      waitbar(barA, phase); phase ^= 1;
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      uint32_t v[16];
      asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
                     "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
                   : "r"(d) : "memory");
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      for (int k = 0; k < 16; ++k) acc += v[k];
      lat[i] = clk() - s;
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    if (t == 0) {
#pragma unroll 1
      for (int i = 1; i < 16; ++i)
#pragma unroll 1
        for (int j = i; j > 0 && lat[j - 1] > lat[j]; --j) { uint64_t x = lat[j]; lat[j] = lat[j - 1]; lat[j - 1] = x; }
      out[0] = lat[8];
      uint64_t s = 0;
#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        s = clk();
        for (int i = 0; i < 64; ++i)
          asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(da), "l"(db), "r"(idesc) : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(barA) : "memory");
        waitbar(barA, phase); phase ^= 1;
      }
      out[1] = (clk() - s) / 64;
    }
    sink[t] = acc;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(d) : "memory");
  }
}

template <int M, int N, int SW> void runGroup() {
  uint64_t* o; uint32_t* sink; cudaMalloc(&o, 16); cudaMalloc(&sink, 128);
  group<M, N, SW><<<1, 128>>>(o, sink); cudaDeviceSynchronize();
  uint64_t h[2]; cudaMemcpy(h, o, 16, cudaMemcpyDeviceToHost);
  const char* sw = SW ? "sw128_" : "";
  printf("group_lat_%s%d_%d %llu\ngroup_rate_%s%d_%d %llu\n", sw, M, N, (unsigned long long)h[0], sw, M, N,
         (unsigned long long)h[1]);
  cudaFree(o); cudaFree(sink);
}

template <int N> void runMma() {
  uint64_t* o; cudaMalloc(&o, 16);
  mma<N><<<1, 128>>>(o); cudaDeviceSynchronize();
  uint64_t h[2]; cudaMemcpy(h, o, 16, cudaMemcpyDeviceToHost);
  printf("mma_lat_%d %llu\nmma_rate_%d %llu\n", N, (unsigned long long)h[0], N, (unsigned long long)h[1]);
  cudaFree(o);
}

int main() {
  runMma<64>(); runMma<128>(); runMma<256>();
  uint64_t* o; uint32_t* sink; cudaMalloc(&o, 64); cudaMalloc(&sink, 128);
  moves<<<1, 32>>>(o, sink); cudaDeviceSynchronize();
  uint64_t h[7]; cudaMemcpy(h, o, 56, cudaMemcpyDeviceToHost);
  printf("alloc %llu\ndealloc %llu\nld_lat_x1 %llu\nld_lat_x8 %llu\nst_lat_x1 %llu\nst_lat_x8 %llu\nld_chain_x1 %llu\n",
         (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2], (unsigned long long)h[3],
         (unsigned long long)h[4], (unsigned long long)h[5], (unsigned long long)h[6]);
  // After the lines above, so their places (calibration's line numbers) do not move.
  runGroup<64, 64, 0>(); runGroup<128, 64, 0>(); runGroup<128, 128, 0>();
  runGroup<64, 64, 1>(); runGroup<128, 64, 1>(); runGroup<128, 128, 1>();
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { printf("error %s\n", cudaGetErrorString(e)); return 1; }
  return 0;
}
