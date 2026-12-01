// Synchronization costs on an idle GPU: clocks, mbarrier and named-barrier hand-offs, fences,
// atomics and a cross-SM flag hop. Ping-pongs report the one-way latency (round trip / 2).
#include "common.cuh"

constexpr int ITERS = 2000;

__global__ void clocks(u64* r) {
  u64 g0 = gtime(), best = ~0ull;
  for (int i = 0; i < 1000; ++i) { u64 g = gtime(); if (g != g0) { best = min(best, g - g0); g0 = g; } }
  const u64 c0 = clk(), t0 = gtime();
  while (gtime() - t0 < 2000000) {}
  r[0] = best; r[1] = clk() - c0; r[2] = gtime() - t0;
}

#ifndef NO_SM90
// Two warps on different SMSPs pass a token through two mbarriers.
__global__ void mbar_pingpong(u64* r) {
  __shared__ __align__(8) u64 bars[2];
  const unsigned a = smem_addr(&bars[0]), b = smem_addr(&bars[1]);
  if (threadIdx.x == 0) { mbar_init(a, 1); mbar_init(b, 1); }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const int warp = threadIdx.x / 32;
  if (threadIdx.x % 32) return;
  const u64 t0 = clk();
  for (int i = 0; i < ITERS; ++i) {
    if (warp == 0) { mbar_arrive(a); mbar_wait(b, i & 1); }
    else { mbar_wait(a, i & 1); mbar_arrive(b); }
  }
  if (warp == 0) r[0] = (clk() - t0) / (2 * ITERS);
}

// A waiter's wake-up after a late arrival: warp 1 starts waiting, warp 0 spins `delay` cycles, records
// the clock and arrives; warp 1 records the clock once its wait returns. The mean of (resume - arrive)
// over 64 rounds (signed: the two warps read the clock on different sub-partitions), for the three
// waits attention kernels use: try_wait with no hint (a spin of
// suspensions at the system's limit), try_wait with the 10 ms hint CUTLASS and Mosaic GPU pass (which
// ptxas lowers to TRYWAIT, then NANOSLEEP.SYNCS 0x989680 and a PHASECHK loop), and a named barrier.
template <int KIND>
__global__ void wake_after(u64* r, unsigned delay) {
  __shared__ __align__(8) u64 bar;
  __shared__ u64 arrived;
  const unsigned a = smem_addr(&bar);
  if (threadIdx.x == 0) mbar_init(a, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const int warp = threadIdx.x / 32;
  long long sum = 0;
  for (int i = 0; i < 64; ++i) {
    if (warp == 0) {
      const u64 t = clk();
      while (clk() - t < delay) {}
      if (threadIdx.x == 0) arrived = clk();
      if (KIND == 2) asm volatile("bar.arrive 1, 64;" ::: "memory");
      else if (threadIdx.x == 0) mbar_arrive(a);
    } else {
      if (KIND == 0)
        mbar_wait(a, i & 1);
      else if (KIND == 1)
        asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, %2;\n @!p bra W;\n}"
                     :: "r"(a), "r"(i & 1), "r"(10000000) : "memory");
      else
        asm volatile("bar.sync 1, 64;" ::: "memory");
      const u64 t = clk();
      __syncwarp();
      if (threadIdx.x == 32) sum += (long long)(t - *(volatile u64*)&arrived);
    }
    __syncthreads();
  }
  if (threadIdx.x == 32) r[0] = (u64)(sum / 64);
}

// The same across the two CTAs of a cluster: each arrives on the other's barrier (DSMEM).
__global__ void __cluster_dims__(2, 1, 1) mbar_cluster(u64* r) {
  __shared__ __align__(8) u64 bar;
  const unsigned mine = smem_addr(&bar);
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == 0) mbar_init(mine, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x != 0) return;
  unsigned other;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(other) : "r"(mine), "r"(rank ^ 1));
  const u64 t0 = clk();
  for (int i = 0; i < ITERS; ++i) {
    if (rank == 0) {
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(other) : "memory");
      asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
                   :: "r"(mine), "r"(i & 1) : "memory");
    } else {
      asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
                   :: "r"(mine), "r"(i & 1) : "memory");
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(other) : "memory");
    }
  }
  if (rank == 0) r[0] = (clk() - t0) / (2 * ITERS);
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
#endif

// Named barriers: warp 0 arrives on 1 and syncs on 2, warp 1 the reverse.
__global__ void named_pingpong(u64* r) {
  const int warp = threadIdx.x / 32;
  const u64 t0 = clk();
  for (int i = 0; i < ITERS; ++i) {
    if (warp == 0) { asm volatile("bar.arrive 1, 64;\n bar.sync 2, 64;" ::: "memory"); }
    else { asm volatile("bar.sync 1, 64;\n bar.arrive 2, 64;" ::: "memory"); }
  }
  if (threadIdx.x == 0) r[0] = (clk() - t0) / (2 * ITERS);
}

// A CTA-wide bar.sync with every thread of a blockDim-thread CTA.
__global__ void cta_sync(u64* r) {
  __syncthreads();
  const u64 t0 = clk();
  for (int i = 0; i < ITERS; ++i) asm volatile("bar.sync 0;" ::: "memory");
  if (threadIdx.x == 0) r[0] = (clk() - t0) / ITERS;
}

#ifndef NO_SM90
// mbarrier.try_wait on a phase that never completes: it returns false after the system's
// suspension limit (PTX ISA §9.7.13.15.16, "a system-dependent time limit"), or after the hint's.
// Cycles per try_wait, without a hint and with 1 µs and 10 µs hints.
__global__ void trywait_limit(u64* r) {
  __shared__ __align__(8) u64 bar;
  const unsigned a = smem_addr(&bar);
  mbar_init(a, 2);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  unsigned ok = 0, p;
  u64 t0 = clk();
  for (int i = 0; i < 16; ++i) {
    asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0; selp.u32 %0, 1, 0, q; }"
                 : "=r"(p) : "r"(a) : "memory");
    ok |= p;
  }
  r[0] = (clk() - t0) / 16;
  t0 = clk();
  for (int i = 0; i < 16; ++i) {
    asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0, 1000; selp.u32 %0, 1, 0, q; }"
                 : "=r"(p) : "r"(a) : "memory");
    ok |= p;
  }
  r[1] = (clk() - t0) / 16;
  t0 = clk();
  for (int i = 0; i < 4; ++i) {
    asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0, 10000; selp.u32 %0, 1, 0, q; }"
                 : "=r"(p) : "r"(a) : "memory");
    ok |= p;
  }
  r[2] = (clk() - t0) / 4;
  r[3] = ok;
}
#endif

// Per-iteration cost of one operation in a loop; kind 0 is the empty loop.
__global__ void op_cost(u64* r, int kind, int* g) {
  __shared__ int s[32];
  const unsigned sa = smem_addr(&s[threadIdx.x % 32]);
  int v = 0;
  const u64 t0 = clk();
  for (int i = 0; i < ITERS; ++i) {
    switch (kind) {
      case 0: asm volatile("st.shared.u32 [%0], %1;" :: "r"(sa), "r"(i) : "memory"); break;
#ifndef NO_SM90
      case 1: asm volatile("st.shared.u32 [%0], %1;\n fence.proxy.async.shared::cta;" :: "r"(sa), "r"(i) : "memory"); break;
#endif
      case 2: asm volatile("st.shared.u32 [%0], %1;\n fence.acq_rel.cta;" :: "r"(sa), "r"(i) : "memory"); break;
      case 3: asm volatile("st.shared.u32 [%0], %1;\n fence.acq_rel.gpu;" :: "r"(sa), "r"(i) : "memory"); break;
      case 4: asm volatile("st.shared.u32 [%0], %1;\n fence.sc.gpu;" :: "r"(sa), "r"(i) : "memory"); break;
      case 5: asm volatile("st.shared.u32 [%0], %1;\n fence.acq_rel.sys;" :: "r"(sa), "r"(i) : "memory"); break;
      case 6: asm volatile("st.shared.u32 [%0], %1;\n red.release.gpu.global.add.s32 [%2], 1;" :: "r"(sa), "r"(i), "l"(g) : "memory"); break;
      case 7: asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(g + (v & 0)) : "memory"); break;
      case 8: asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(g + (v & 0)) : "memory"); break;
      case 9: asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(g + (v & 0)) : "memory"); break;
    }
  }
  r[kind] = (clk() - t0) / ITERS;
  if (v == -7) g[1] = v;
}

// Two CTAs on two SMs pass a token through global flags with release stores and acquire loads.
__global__ void flag_pingpong(u64* r, int* flags) {
  if (threadIdx.x) return;
  int* mine = flags + 32 * blockIdx.x;
  int* other = flags + 32 * (blockIdx.x ^ 1);
  const u64 t0 = gtime();
  for (int i = 1; i <= ITERS; ++i) {
    if (blockIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(mine), "r"(i) : "memory");
    int v;
    do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(other) : "memory"); while (v < i);
    if (blockIdx.x == 1) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(mine), "r"(i) : "memory");
  }
  if (blockIdx.x == 0) r[0] = (gtime() - t0) / (2 * ITERS);
}

int main() {
  u64* r; int* g;
  CK(cudaMalloc(&r, 64 * sizeof(u64))); CK(cudaMalloc(&g, 4096));
  u64 h[16];
  auto get = [&](int n) { CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, r, n * sizeof(u64), cudaMemcpyDeviceToHost)); };
  clocks<<<1, 1>>>(r); get(3);
  printf("sync globaltimer_resolution_ns=%llu sm_clock_mhz=%.1f\n", h[0], (double)h[1] / (double)h[2] * 1e3);
#ifndef NO_SM90
  mbar_pingpong<<<1, 64>>>(r); get(1);
  printf("sync mbarrier_cta_oneway=%llu\n", h[0]);
  mbar_cluster<<<2, 32>>>(r); get(1);
  printf("sync mbarrier_cluster_oneway=%llu\n", h[0]);
#endif
  named_pingpong<<<1, 64>>>(r); get(1);
  printf("sync named_barrier_oneway=%llu\n", h[0]);
#ifndef NO_SM90
  trywait_limit<<<1, 32>>>(r); get(4);
  printf("sync trywait_limit cycles=%llu hint1us=%llu hint10us=%llu completed=%llu\n", h[0], h[1], h[2], h[3]);
  for (unsigned d : {0u, 500u, 2000u, 8000u, 20000u}) {
    u64 w[3];
    wake_after<0><<<1, 64>>>(r, d); get(1); w[0] = h[0];
    wake_after<1><<<1, 64>>>(r, d); get(1); w[1] = h[0];
    wake_after<2><<<1, 64>>>(r, d); get(1); w[2] = h[0];
    printf("sync wake_after delay=%u try_wait=%lld try_wait_hint10ms=%lld named_barrier=%lld\n", d, (long long)w[0], (long long)w[1], (long long)w[2]);
  }
#endif
  for (int n : {64, 128, 256, 512, 1024}) { cta_sync<<<1, n>>>(r); get(1); printf("sync bar_sync threads=%d cycles=%llu\n", n, h[0]); }
  const char* ops[10] = {"st_shared", "fence_proxy_async", "fence_acq_rel_cta", "fence_acq_rel_gpu", "fence_sc_gpu",
                         "fence_acq_rel_sys", "red_release_gpu", "atom_acq_rel_gpu", "atom_relaxed_gpu", "ld_acquire_gpu"};
  for (int k = 0; k < 10; ++k) { op_cost<<<1, 1>>>(r, k, g); CK(cudaDeviceSynchronize()); }
  get(10);
  for (int k = 0; k < 10; ++k) printf("sync op=%s per_iter=%llu\n", ops[k], h[k]);
  CK(cudaMemset(g, 0, 4096));
  flag_pingpong<<<2, 32>>>(r, g); get(1);
  printf("sync flag_hop_oneway_ns=%llu\n", h[0]);
  return 0;
}
