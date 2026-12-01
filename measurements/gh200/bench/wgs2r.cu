// What a special-register read and a shared load cost a lone warp: four warps (one a sub-partition) each time 2048
// steps: kind 0, %smid read then used (S2R SR_VIRTUALSMID; the next read issues after the add consuming this one);
// 1, a dependent LDS chain (LDS, the address masked, the next LDS); 2, the same chain with a %smid read feeding each
// address (S2R, then the LDS waits for it). Reports cycles a step, the slowest warp's; the SASS is checked by hand.
#include "common.cuh"

constexpr int STEPS = 2048;

__global__ void k(u64* r, int kind) {
  __shared__ unsigned buf[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) buf[i] = (i * 33 + 1) % 1024 * 4;
  __syncthreads();
  const unsigned base = (unsigned)__cvta_generic_to_shared(buf);
  unsigned x = threadIdx.x, v = 0, p = (threadIdx.x % 32) * 4;
  u64 t0 = 0, t1 = 0;
  if (kind == 0) {
    t0 = clk();
#pragma unroll 16
    for (int i = 0; i < STEPS; ++i) { asm volatile("mov.u32 %0, %%smid;" : "=r"(v)); x += v * 3 + x; }
    t1 = clk();
  } else if (kind == 1) {
    t0 = clk();
#pragma unroll 16
    for (int i = 0; i < STEPS; ++i) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(p) : "r"(base + (p & 4092)));
    t1 = clk();
  } else {
    t0 = clk();
#pragma unroll 16
    for (int i = 0; i < STEPS; ++i) {
      asm volatile("mov.u32 %0, %%smid;" : "=r"(v));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(p) : "r"(base + ((p + (v >> 30)) & 4092)));
    }
    t1 = clk();
  }
  if (threadIdx.x % 32 == 0) { r[threadIdx.x / 32] = t1 - t0; r[8 + threadIdx.x / 32] = x + p; }
}

int main() {
  u64* r;
  CK(cudaMalloc(&r, 32 * sizeof(u64)));
  const char* kinds[3] = {"s2r_smid", "lds_chain", "s2r_then_lds_chain"};
  for (int kind = 0; kind < 3; ++kind) {
    std::vector<double> per;
    for (int rep = 0; rep < 5; ++rep) {
      u64 h[32];
      CK(cudaMemset(r, 0, 32 * sizeof(u64)));
      k<<<1, 128>>>(r, kind);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h, r, sizeof(h), cudaMemcpyDeviceToHost));
      u64 worst = 0;
      for (int w = 0; w < 4; ++w) worst = std::max(worst, h[w]);
      per.push_back((double)worst / STEPS);
    }
    printf("wgs2r kind=%s cycles_per_step=%.3f\n", kinds[kind], median(per));
  }
  return 0;
}
