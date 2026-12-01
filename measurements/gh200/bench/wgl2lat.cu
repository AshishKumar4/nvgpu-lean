// The L2 hit latency a lone thread sees, line by line: one thread chases a dependent chain of ld.global.cg loads
// through a table of LINES lines (one 4-byte word used a line, the chain visiting every line in a random order),
// after a warm pass, timing each load with clock64 around it. Footprints: 64 KB, 1 MB, 16 MB (L2-resident; the
// GH200's L2 is 50 MB). Prints each footprint's latency percentiles (p5, p25, p50, p75, p95) and a 20-cycle histogram,
// so near- and far-partition hits show as separate modes.
#include "common.cuh"
#include <map>

__global__ void k(const unsigned* table, unsigned* lat, int n, int lines) {
  __shared__ volatile unsigned sink[64];
  unsigned p = 0;
  for (int i = 0; i < lines; ++i) p = __ldcg(table + p);  // warm
  for (int i = 0; i < n; ++i) {
    long long t0, t1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
    p = __ldcg(table + p);
    // The clock read issues after a shared store that waits for the load's result.
    sink[i & 63] = p;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) :: "memory");
    lat[i] = (unsigned)(t1 - t0);
  }
  if (p == 0xffffffffu) lat[0] = 0;
}

int main() {
  const int n = 8192;
  unsigned *lat, *table;
  CK(cudaMalloc(&lat, n * 4));
  const int sizes[3] = {64 << 10, 1 << 20, 16 << 20};
  CK(cudaMalloc(&table, 16 << 20));
  for (int s = 0; s < 3; ++s) {
    const int lines = sizes[s] / 128;
    // A random cyclic order of the lines; each line's first word holds the next line's word index.
    std::vector<unsigned> order(lines), h(sizes[s] / 4, 0);
    for (int i = 0; i < lines; ++i) order[i] = i;
    unsigned x = 12345;
    for (int i = lines - 1; i > 0; --i) { x = x * 1664525u + 1013904223u; std::swap(order[i], order[x % (i + 1)]); }
    for (int i = 0; i < lines; ++i) h[order[i] * 32] = order[(i + 1) % lines] * 32;
    CK(cudaMemcpy(table, h.data(), sizes[s], cudaMemcpyHostToDevice));
    k<<<1, 1>>>(table, lat, n, lines);
    CK(cudaDeviceSynchronize());
    std::vector<unsigned> l(n);
    CK(cudaMemcpy(l.data(), lat, n * 4, cudaMemcpyDeviceToHost));
    std::sort(l.begin(), l.end());
    printf("wgl2lat footprint_kb=%d p5=%u p25=%u p50=%u p75=%u p95=%u\n", sizes[s] >> 10, l[n / 20], l[n / 4], l[n / 2],
           l[3 * n / 4], l[19 * n / 20]);
    std::map<unsigned, int> hist;
    for (unsigned v : l) hist[v / 20 * 20]++;
    printf("wgl2lat footprint_kb=%d hist", sizes[s] >> 10);
    for (auto& [b, c] : hist) if (c >= n / 200) printf(" %u:%d", b, c);
    printf("\n");
  }
  return 0;
}
