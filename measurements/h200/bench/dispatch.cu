// CTA dispatch, taken branches and named-barrier pairing: three costs no isolated source of ours
// or in the literature pins for Hopper. Proposed measurements (not yet run).
//
// dispatch: grids of `waves` × (one CTA per SM slot) CTAs, each recording the SM it ran on and
//   its entry and exit (%globaltimer, ns; %clock64, cycles). From these: the time from a CTA's exit
//   to the next CTA's entry on the same SM slot (per-SM dispatch latency), and how entries of the
//   first wave spread in time (any GPU-wide dispatch rate). CTAs are sized so `occ` fit per SM.
// branch: one warp; a loop of 64 independent IADD3s ending in a taken backward branch, with the
//   loop condition computed `dist` instructions before the branch; and the same body with a taken
//   forward branch over one instruction in the middle. Cycles per iteration against the body alone.
// named: bar.arrive / bar.sync pairs between two groups of `w` warps each, both directions.
#include "common.cuh"

constexpr int ITERS = 1024;

__global__ void dispatch_stamp(u64* rec, int spin) {
  const u64 t0 = gtime(), c0 = clk();
  // A fixed amount of work, so CTAs of one wave end together and the next wave's start is visible.
  if (threadIdx.x == 0) {
    u64 x = c0;
    for (int i = 0; i < spin; ++i) x = x * 6364136223846793005ull + 1442695040888963407ull;
    if (x == 1) rec[0] = x;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    u64* r = rec + 4 * (blockIdx.x + 1);
    r[0] = smid(); r[1] = t0; r[2] = gtime(); r[3] = c0;
  }
}

// Loop condition `dist` instructions before the back edge (dist 0: right before it).
template <int DIST>
__global__ void branch_back(u64* r, int n) {
  int a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
  const u64 t0 = clk();
  int i = 0;
  #pragma unroll 1
  for (;;) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (k == 16 - 1 - DIST) ++i;
      a0 += 3; a1 += 5; a2 += 7; a3 += 11;
    }
    if (i >= n) break;
  }
  const u64 t1 = clk();
  if (threadIdx.x == 0) { r[0] = (t1 - t0) / n; r[1] = a0 + a1 + a2 + a3; }
}

// The same body unrolled n times (no loop branch): the baseline.
__global__ void branch_none(u64* r) {
  int a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
  const u64 t0 = clk();
  #pragma unroll
  for (int k = 0; k < ITERS / 16; ++k) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) { a0 += 3; a1 += 5; a2 += 7; a3 += 11; }
  }
  const u64 t1 = clk();
  if (threadIdx.x == 0) { r[0] = (t1 - t0) / (ITERS / 16); r[1] = a0 + a1 + a2 + a3; }
}

// A taken forward branch over one instruction, inside straight-line code.
__global__ void branch_forward(u64* r, int skip) {
  int a0 = threadIdx.x, a1 = a0 + 1;
  const u64 t0 = clk();
  #pragma unroll
  for (int k = 0; k < 64; ++k) {
    a0 += 3;
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %1, 0;\n @p bra.uni L%=;\n add.s32 %0, %0, 1;\n L%=:\n}"
                 : "+r"(a1) : "r"(skip));
  }
  const u64 t1 = clk();
  if (threadIdx.x == 0) { r[0] = (t1 - t0) / 64; r[1] = a0 + a1; }
}

// Group 0 (warps [0, w)) arrives on 1 and syncs on 2; group 1 (warps [w, 2w)) the reverse.
__global__ void named_groups(u64* r) {
  const int warp = threadIdx.x / 32, w = blockDim.x / 64;
  const u64 t0 = clk();
  for (int i = 0; i < ITERS; ++i) {
    if (warp < w) asm volatile("bar.arrive 1, %0;\n bar.sync 2, %0;" :: "r"(blockDim.x) : "memory");
    else asm volatile("bar.sync 1, %0;\n bar.arrive 2, %0;" :: "r"(blockDim.x) : "memory");
  }
  if (threadIdx.x == 0) r[0] = (clk() - t0) / (2 * ITERS);
}

int main() {
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  u64* r; CK(cudaMalloc(&r, 8 * sizeof(u64)));
  u64 h[8];
  auto get = [&](int n) { CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, r, n * sizeof(u64), cudaMemcpyDeviceToHost)); };

  // dispatch: 128-thread CTAs; occupancy `occ` per SM set by dynamic shared memory (the SM's, 1 KB
  // reserved per CTA), checked with the occupancy API.
  int smemPerSm; CK(cudaDeviceGetAttribute(&smemPerSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
  int smemOptin; CK(cudaDeviceGetAttribute(&smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  CK(cudaFuncSetAttribute(dispatch_stamp, cudaFuncAttributeMaxDynamicSharedMemorySize, smemOptin));
  const int threads = 128;
  for (int occ : {1, 2, 4, 8}) {
    const int smem = smemPerSm / occ - 1024 - 64;
    int fit; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, dispatch_stamp, threads, smem));
    for (int waves : {1, 2, 4, 8}) {
      const int ctas = sms * occ * waves;
      u64* rec; CK(cudaMalloc(&rec, 4 * (ctas + 1) * sizeof(u64)));
      dispatch_stamp<<<ctas, threads, smem>>>(rec, 2000);  // warm-up
      dispatch_stamp<<<ctas, threads, smem>>>(rec, 2000);
      CK(cudaDeviceSynchronize());
      std::vector<u64> v(4 * (ctas + 1));
      CK(cudaMemcpy(v.data(), rec, v.size() * sizeof(u64), cudaMemcpyDeviceToHost));
      for (int c = 0; c < ctas; ++c) {
        const u64* x = &v[4 * (c + 1)];
        printf("dispatch occ=%d fit=%d waves=%d cta=%d sm=%llu start_ns=%llu end_ns=%llu start_clk=%llu\n",
               occ, fit, waves, c, x[0], x[1], x[2], x[3]);
      }
      CK(cudaFree(rec));
    }
  }

  branch_none<<<1, 32>>>(r); get(1); printf("branch none_per16=%llu\n", h[0]);
  branch_back<0><<<1, 32>>>(r, ITERS / 16); get(1); printf("branch back_dist0_per16=%llu\n", h[0]);
  branch_back<4><<<1, 32>>>(r, ITERS / 16); get(1); printf("branch back_dist4_per16=%llu\n", h[0]);
  branch_back<12><<<1, 32>>>(r, ITERS / 16); get(1); printf("branch back_dist12_per16=%llu\n", h[0]);
  branch_forward<<<1, 32>>>(r, 1); get(1); printf("branch forward_taken_per=%llu\n", h[0]);
  branch_forward<<<1, 32>>>(r, 0); get(1); printf("branch forward_not_taken_per=%llu\n", h[0]);

  for (int w : {1, 2, 4, 8, 16}) {
    named_groups<<<1, 64 * w>>>(r); get(1);
    printf("named warps_per_group=%d oneway=%llu\n", w, h[0]);
  }
  return 0;
}
