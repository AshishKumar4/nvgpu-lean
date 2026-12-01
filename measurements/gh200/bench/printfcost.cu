// What a device printf costs its thread: one thread (or one thread in each of C CTAs, or all 32
// lanes of a warp) prints K times; each printing thread times each call by %globaltimer. Per case:
// the first call's time and the later calls' median, and the kernel's time (events). Run twice in a
// row, so a launch's first printf and a process's first are told apart.
#include <cstdio>
#include <vector>
#include <algorithm>

__device__ __forceinline__ unsigned long long now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void p(int k, int lanes, unsigned long long* t) {
  if (threadIdx.x >= lanes) return;
  for (int i = 0; i < k; ++i) {
    unsigned long long t0 = now();
    printf("x %d %d %d\n", blockIdx.x, threadIdx.x, i);
    unsigned long long t1 = now();
    t[(blockIdx.x * 32 + threadIdx.x) * 8 + i] = t1 - t0;
  }
}

int main() {
  unsigned long long* t; cudaMalloc(&t, 8 * 8 * 32 * 132);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  freopen("/dev/null", "w", stdout);  // the device output; results go to stderr
  struct Case { int ctas, lanes, k; } cases[] = {{1, 1, 1}, {1, 1, 1}, {1, 1, 8}, {1, 32, 1}, {1, 32, 4}, {132, 1, 1}, {132, 1, 4}};
  fprintf(stderr, "ctas lanes calls  kernel_us  first_call_us(median over printers)  later_calls_us(median)\n");
  for (auto c : cases) {
    std::vector<unsigned long long> h(8 * 32 * 132, 0);
    cudaMemset(t, 0, 8 * h.size());
    cudaEventRecord(a);
    p<<<c.ctas, 32>>>(c.k, c.lanes, t);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cudaMemcpy(h.data(), t, 8 * h.size(), cudaMemcpyDeviceToHost);
    std::vector<double> first, later;
    for (int cta = 0; cta < c.ctas; ++cta)
      for (int l = 0; l < c.lanes; ++l)
        for (int i = 0; i < c.k; ++i) (i ? later : first).push_back(h[(cta * 32 + l) * 8 + i] / 1e3);
    std::sort(first.begin(), first.end()); std::sort(later.begin(), later.end());
    fprintf(stderr, "%4d %5d %5d  %9.2f  %9.2f  %9.2f\n", c.ctas, c.lanes, c.k, ms * 1e3, first[first.size() / 2],
            later.empty() ? 0.0 : later[later.size() / 2]);
  }
  return 0;
}
