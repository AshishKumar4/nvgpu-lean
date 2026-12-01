// Whether SMs of one GPC share a link to the L2: (1) which SMs share a GPC, from a launch of 16-CTA
// clusters (a cluster's CTAs are on one GPC); (2) one CTA per SM, those whose SM a mask selects
// each copying `bytes` of their own from L2 (warmed by the same launch before) into shared memory
// with bulk copies, issue to completion; the rest exit. Masks: every SM; the SMs of the GPCs in turn
// (k = a GPC's SM count); k SMs spread one or two per GPC; half the SMs of every GPC.
#include "common.cuh"
#include <algorithm>
#include <map>
#include <set>

__global__ void __cluster_dims__(16, 1, 1) where(unsigned* out) {
  if (threadIdx.x == 0) {
    unsigned c; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(c));
    out[2 * blockIdx.x] = smid(); out[2 * blockIdx.x + 1] = c;
  }
}

__global__ void burst(const char* src, unsigned bytes, const unsigned char* mask, u64* r) {
  extern __shared__ __align__(128) char buf[];
  __shared__ __align__(8) u64 bar;
  const unsigned b = smem_addr(&bar), s = smid();
  if (threadIdx.x) return;
  r[2 * blockIdx.x + 1] = s;
  if (!mask[s]) { r[2 * blockIdx.x] = 0; return; }
  mbar_init(b, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const u64 t0 = clk();
  mbar_expect_tx(b, bytes);
  for (unsigned o = 0; o < bytes; o += 16384)
    bulk_g2s(smem_addr(buf) + o, src + (size_t)s * bytes + o, 16384, b);
  mbar_wait(b, 0);
  r[2 * blockIdx.x] = clk() - t0;
}

int main() {
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  // (1) GPCs: CTAs of one 16-CTA cluster share a GPC; SMs seen together are joined.
  unsigned* dw; CK(cudaMalloc(&dw, 8 * 4096));
  CK(cudaFuncSetAttribute(where, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  std::vector<int> parent(sms); for (int i = 0; i < sms; ++i) parent[i] = i;
  auto find = [&](int x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
  for (int rep = 0; rep < 20; ++rep) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(16 * 64); cfg.blockDim = dim3(32); cfg.dynamicSmemBytes = 0;
    CK(cudaLaunchKernelEx(&cfg, where, dw)); CK(cudaDeviceSynchronize());
    std::vector<unsigned> h(2 * 16 * 64); CK(cudaMemcpy(h.data(), dw, h.size() * 4, cudaMemcpyDeviceToHost));
    std::map<unsigned, int> first;
    for (int i = 0; i < 16 * 64; ++i) {
      auto it = first.find(h[2 * i + 1]);
      if (it == first.end()) first[h[2 * i + 1]] = h[2 * i]; else parent[find(h[2 * i])] = find(it->second);
    }
  }
  std::map<int, std::vector<int>> gpc;
  for (int i = 0; i < sms; ++i) gpc[find(i)].push_back(i);
  std::vector<std::vector<int>> g; for (auto& kv : gpc) g.push_back(kv.second);
  printf("gpcs %zu:", g.size()); for (auto& v : g) { printf(" ["); for (int s : v) printf(" %d", s); printf(" ]"); } printf("\n");
  // (2) The bursts.
  char* src; u64* r; unsigned char* dm;
  CK(cudaMalloc(&src, 256u << 20)); CK(cudaMemset(src, 1, 256u << 20)); CK(cudaMalloc(&r, 16 * sms)); CK(cudaMalloc(&dm, 256));
  CK(cudaFuncSetAttribute(burst, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  auto run = [&](const char* name, std::vector<unsigned char> mask, unsigned bytes) {
    CK(cudaMemcpy(dm, mask.data(), 256, cudaMemcpyHostToDevice));
    std::vector<double> med, mx;
    for (int rep = 0; rep < 7; ++rep) {
      for (int w = 0; w < 2; ++w) { burst<<<sms, 32, 200 << 10>>>(src, bytes, dm, r); CK(cudaDeviceSynchronize()); }
      std::vector<u64> h(2 * sms); CK(cudaMemcpy(h.data(), r, 16 * sms, cudaMemcpyDeviceToHost));
      std::vector<double> c; for (int i = 0; i < sms; ++i) if (h[2 * i]) c.push_back(h[2 * i]);
      std::sort(c.begin(), c.end()); med.push_back(c[c.size() / 2]); mx.push_back(c.back());
    }
    int n = 0; for (auto m : mask) n += m;
    printf("gpcburst %s sms=%d bytes=%u median_cycles=%.0f max_cycles=%.0f\n", name, n, bytes, median(med), median(mx));
  };
  for (unsigned bytes : {16384u, 65536u}) {
    std::vector<unsigned char> all(256, 0); for (int i = 0; i < sms; ++i) all[i] = 1;
    run("all", all, bytes);
    std::vector<unsigned char> one(256, 0); one[0] = 1; run("one", one, bytes);
    for (size_t k = 0; k < g.size(); ++k) {
      std::vector<unsigned char> m(256, 0); for (int s : g[k]) m[s] = 1;
      char name[32]; snprintf(name, sizeof name, "gpc%zu", k); run(name, m, bytes);
      // As many SMs spread over every GPC, round robin.
      std::vector<unsigned char> sp(256, 0); size_t want = g[k].size(), got = 0;
      for (size_t j = 0; got < want; ++j) for (auto& v : g) if (j < v.size() && got < want) { sp[v[j]] = 1; ++got; }
      snprintf(name, sizeof name, "spread%zu", k); run(name, sp, bytes);
    }
    std::vector<unsigned char> half(256, 0); for (auto& v : g) for (size_t j = 0; j < v.size() / 2; ++j) half[v[j]] = 1;
    run("half", half, bytes);
  }
  return 0;
}
