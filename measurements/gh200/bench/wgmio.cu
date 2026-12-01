// Whether a stream of shared-memory stores holds back other warps' global loads on the same sub-partitions: warpgroup 1
// streams STS.128 (8 a round, 4096 a warp) or sleeps, while warpgroup 0 times a dependent chain of 4096 steps of
// kind 0: LDG.E.32 through an L2-resident 64 KB table (ld.global.cg); 1: LDS.32 through a 4 KB shared table;
// 2: a chain of FFMA (control). Reports warpgroup 0's cycles a step and warpgroup 1's cycles a store.
#include "common.cuh"

constexpr int STEPS = 4096;

__global__ void k(u64* r, const unsigned* table, int kind, int stream) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ volatile int stop;
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid / 128, 0), lane = tid % 32;
  const unsigned base = smem_addr(smem);
  if (tid == 0) stop = 0;
  for (unsigned i = tid; i < 1024; i += blockDim.x) ((unsigned*)smem)[i] = ((i * 33 + 1) % 1024) * 4;
  __syncthreads();
  // Warm the table into the L2.
  unsigned w = 0;
  for (unsigned i = tid; i < 16384; i += blockDim.x) w += __ldcg(table + i);
  __syncthreads();
  if (wg == 0) {
    unsigned p = (lane * 4 + (tid / 32) * 512) % 16384;
    float f = 1.0f + lane;
    const u64 t0 = clk();
    for (int i = 0; i < STEPS; ++i) {
      if (kind == 0) p = __ldcg(table + p);
      else if (kind == 1) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(p) : "r"(base + (p & 4092)));
      else asm volatile("fma.rn.f32 %0, %0, %0, %0;" : "+f"(f));
    }
    const u64 t1 = clk();
    if (lane == 0) { r[tid / 32] = t1 - t0; r[16 + tid / 32] = p + (unsigned)f + w; }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) stop = 1;
  } else {
    u64 n = 0;
    const u64 t0 = clk();
    if (stream) {
      while (!stop) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(base + 4096 + ((lane * 16 + 512 * i) & 16383)), "r"((unsigned)n + i) : "memory");
        n += 8;
      }
    } else {
      while (!stop) __nanosleep(1000);
    }
    const u64 t1 = clk();
    if (lane == 0) { r[8 + (tid - 128) / 32] = n ? (t1 - t0) / n : 0; }
  }
}

int main() {
  u64* r; unsigned* table;
  CK(cudaMalloc(&r, 32 * sizeof(u64)));
  CK(cudaMalloc(&table, 16384 * 4));
  std::vector<unsigned> h(16384);
  for (unsigned i = 0; i < 16384; ++i) h[i] = (i * 4099 + 17) % 16384;
  CK(cudaMemcpy(table, h.data(), 16384 * 4, cudaMemcpyHostToDevice));
  const int bytes = 4096 + 16384;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  const char* kinds[3] = {"ldg_chain", "lds_chain", "ffma_chain"};
  for (int kind = 0; kind < 3; ++kind)
    for (int stream = 0; stream < 2; ++stream) {
      std::vector<double> per, st;
      for (int rep = 0; rep < 5; ++rep) {
        u64 hr[32];
        CK(cudaMemset(r, 0, 32 * sizeof(u64)));
        k<<<1, 256, bytes>>>(r, table, kind, stream);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hr, r, sizeof(hr), cudaMemcpyDeviceToHost));
        u64 worst = 0;
        for (int w = 0; w < 4; ++w) worst = std::max(worst, hr[w]);
        per.push_back((double)worst / STEPS);
        if (stream) st.push_back((double)hr[8]);
      }
      printf("wgmio kind=%s beside=%s cycles_per_step=%.2f cycles_per_store=%.2f\n", kinds[kind],
             stream ? "sts128_stream" : "sleeping", median(per), stream ? median(st) : 0.0);
    }
  return 0;
}
