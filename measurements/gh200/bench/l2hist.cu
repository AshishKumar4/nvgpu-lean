// A lone L2 hit's latency by line, near and far: one thread chases a pointer chain through N
// 128-byte lines of a 4 MB buffer (a random cyclic order, L2-resident after a first pass) with
// .cg loads, timing each load alone (clock64 around it, the address from the last load). Prints a
// histogram of the per-load cycles (8-cycle buckets) over the second pass, and the median.
#include "common.cuh"
#include <algorithm>
#include <random>

constexpr int LINES = 32768;   // 4 MB
constexpr int STEPS = 4096;

__global__ void chase(const unsigned* buf, unsigned* lat, unsigned start) {
  __shared__ volatile unsigned sink[32];
  unsigned i = start;
  for (int s = 0; s < STEPS; ++s) { unsigned n; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(n) : "l"(buf + i) : "memory"); i = n; }
  for (int s = 0; s < STEPS; ++s) {
    unsigned n;
    const u64 t0 = clk();
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(n) : "l"(buf + i) : "memory");
    sink[s % 32] = n;  // a shared store of the result: in-order issue holds the clock read behind it
    const u64 t1 = clk();
    lat[s] = (unsigned)(t1 - t0);
    i = n;
  }
}

int main() {
  std::vector<unsigned> order(LINES);
  for (int k = 0; k < LINES; ++k) order[k] = k;
  std::mt19937 rng(7);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<unsigned> h(LINES * 32, 0);
  for (int k = 0; k < LINES; ++k) h[order[k] * 32] = order[(k + 1) % LINES] * 32;  // word index of the next line
  unsigned *buf, *lat;
  CK(cudaMalloc(&buf, LINES * 128)); CK(cudaMalloc(&lat, STEPS * 4));
  CK(cudaMemcpy(buf, h.data(), LINES * 128, cudaMemcpyHostToDevice));
  std::vector<unsigned> l(STEPS);
  for (int rep = 0; rep < 3; ++rep) { chase<<<1, 1>>>(buf, lat, order[0] * 32); CK(cudaDeviceSynchronize()); }
  CK(cudaMemcpy(l.data(), lat, STEPS * 4, cudaMemcpyDeviceToHost));
  std::vector<unsigned> s = l; std::sort(s.begin(), s.end());
  printf("l2hist median=%u p10=%u p90=%u min=%u max=%u\n", s[STEPS / 2], s[STEPS / 10], s[STEPS * 9 / 10], s[0], s[STEPS - 1]);
  std::vector<int> b(128, 0);
  for (unsigned v : l) b[std::min(127u, v / 8)]++;
  for (int k = 0; k < 128; ++k) if (b[k]) printf("l2hist bucket=%d count=%d\n", k * 8, b[k]);
  return 0;
}
