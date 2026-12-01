// What a bulk copy from a flushed machine pays beyond DRAM's latency: one CTA copies `bytes` at
// `src` into shared memory (issue to mbarrier completion) after an L2 flush, with nothing else
// touched first (cold), after a lone load of a word 256 KB past `src` (`ldtouch`: same page, other
// lines, its own DRAM miss), after a 128-byte bulk copy from there (`tmatouch`), and again from L2.
// A lone ld.global.cg of `src` after the flush, alone and after the same touches, for comparison.
#include "common.cuh"

__global__ void copy(const char* src, unsigned bytes, int touch, u64* r) {
  extern __shared__ __align__(128) char buf[];
  __shared__ __align__(8) u64 bar;
  const unsigned b = smem_addr(&bar);
  if (threadIdx.x) return;
  mbar_init(b, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  unsigned phase = 0;
  if (touch == 1) {
    unsigned v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(src + (256 << 10)) : "memory");
    if (v == 12345) r[3] = v;
  } else if (touch == 2) {
    mbar_expect_tx(b, 128); bulk_g2s(smem_addr(buf), src + (256 << 10), 128, b); mbar_wait(b, phase); phase ^= 1;
  }
  const u64 t0 = clk();
  mbar_expect_tx(b, bytes);
  bulk_g2s(smem_addr(buf), src, bytes, b);
  mbar_wait(b, phase);
  r[0] = clk() - t0;
}

__global__ void load(const unsigned* src, int touch, u64* r) {
  if (threadIdx.x) return;
  unsigned v = 0;
  if (touch == 1) { asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"((const char*)src + (256 << 10)) : "memory"); }
  const u64 t0 = clk();
  unsigned w; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w) : "l"(src + (v >> 31)) : "memory");
  const u64 t1 = clk();
  r[0] = t1 - t0; if (w == 12345) r[3] = w;
}

int main() {
  Flusher flush;
  const size_t total = 1ull << 30;
  char* src; u64* r;
  CK(cudaMalloc(&src, total)); CK(cudaMemset(src, 1, total)); CK(cudaMalloc(&r, 64));
  CK(cudaFuncSetAttribute(copy, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  u64 h[4];
  const char* names[3] = {"cold", "ldtouch", "tmatouch"};
  for (unsigned bytes : {1024u, 16384u, 65536u}) {
    for (int touch = 0; touch < 4; ++touch) {
      std::vector<double> v;
      for (int rep = 0; rep < 9; ++rep) {
        char* s = src + (size_t)(rep + 1) * (64u << 20);  // a fresh region each rep
        if (touch == 3) { copy<<<1, 32, bytes>>>(s, bytes, 0, r); CK(cudaDeviceSynchronize()); }
        else flush();
        copy<<<1, 32, bytes>>>(s, bytes, touch == 3 ? 0 : touch, r); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, r, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h[0]);
      }
      printf("tlbtma copy bytes=%u mode=%s cycles=%.0f\n", bytes, touch == 3 ? "l2" : names[touch], median(v));
    }
  }
  for (int touch = 0; touch < 2; ++touch) {
    std::vector<double> v;
    for (int rep = 0; rep < 9; ++rep) {
      char* s = src + (size_t)(rep + 1) * (64u << 20);
      flush();
      load<<<1, 32>>>((const unsigned*)s, touch, r); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h, r, 8, cudaMemcpyDeviceToHost)); v.push_back((double)h[0]);
    }
    printf("tlbtma load mode=%s cycles=%.0f\n", names[touch], median(v));
  }
  return 0;
}
