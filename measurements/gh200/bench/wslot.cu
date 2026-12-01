// Where an SM places its CTAs' warps: each warp's %warpid (its physical slot; sub-partition =
// slot % 4) and %smid, for CTAs of W warps launched 4 or 8 per SM. Per W: the slots of SM 0's CTAs'
// warps, in CTA order, and the sub-partition of warp 0 of each CTA on SM 0.
#include <cstdio>
#include <vector>
#include <algorithm>

__global__ void where(unsigned* out, int spin) {
  unsigned w, sm;
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(w));
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  long long t0 = clock64();
  while (clock64() - t0 < spin) {}  // stay resident so the SM's CTAs overlap
  if (threadIdx.x % 32 == 0) {
    int g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    out[2 * g] = sm; out[2 * g + 1] = w;
  }
}

int main() {
  int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
  unsigned* d; cudaMalloc(&d, 8 * 4096 * 32);
  for (int W : {4, 6, 8, 12, 16, 24, 32}) {
    int per = 64 / W < 4 ? 64 / W : 4;
    int ctas = nsm * per;
    where<<<ctas, 32 * W>>>(d, 200000);
    std::vector<unsigned> h(2 * ctas * W);
    cudaMemcpy(h.data(), d, 4 * h.size(), cudaMemcpyDeviceToHost);
    for (int smi : {0, 1}) {
      printf("W=%d SM %d:", W, smi);
      std::vector<std::pair<int, std::vector<int>>> cs;
      for (int c = 0; c < ctas; ++c)
        if ((int)h[2 * c * W] == smi) {
          std::vector<int> slots;
          for (int k = 0; k < W && k < 8; ++k) slots.push_back(h[2 * (c * W + k) + 1]);
          cs.push_back({c, slots});
        }
      for (auto& [c, s] : cs) {
        printf(" [CTA %d:", c);
        for (int x : s) printf(" %d", x);
        printf("]");
      }
      printf("\n");
    }
  }
  return 0;
}
