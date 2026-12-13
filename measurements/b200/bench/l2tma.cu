// The L2's bandwidth to the SMs through the TMA, the path a tcgen05 GEMM's operands take: every CTA
// streams `total` bytes (2 MB) out of its own `window`-byte slice of an L2-resident buffer (the slices of all
// CTAs together far under the L2), through a ring of `slots` bulk copies of `slot` bytes, one thread
// issuing (window, slot and slots powers of two). One line a configuration: GB/s over all CTAs and per SM, from the first CTA's start to the
// last one's end (the global timer: SMs' cycle counters are not one clock). CTAs of one per SM up to two per SM, so the GPC links' share shows as
// the per-SM rate falling from a lone CTA to a full chip (B200 and B300: eight GPCs of 18 or 20 SMs).
#include "../../h200/bench/common.cuh"

constexpr int MAXSLOTS = 8;

__global__ void l2stream(const char* src, size_t window, size_t total, unsigned slot, int slots, u64* r) {
  extern __shared__ __align__(128) char ring[];
  __shared__ __align__(8) u64 bars[MAXSLOTS];
  if (threadIdx.x) return;
  for (int k = 0; k < slots; ++k) mbar_init(smem_addr(&bars[k]), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const char* base = src + blockIdx.x * window;
  // 32-bit counters and power-of-two masks: a 64-bit division in the loop (hundreds of cycles of
  // software) would pace the copies instead of the L2.
  const unsigned chunks = (unsigned)(total / slot), windowMask = (unsigned)(window / slot) - 1;
  const unsigned slotMask = (unsigned)slots - 1, slotShift = __ffs(slots) - 1;
  const u64 start = gtime();
  for (unsigned c = 0; c < chunks + slots; ++c) {
    const unsigned k = c & slotMask;
    const unsigned bar = smem_addr(&bars[k]);
    if (c >= (unsigned)slots) mbar_wait(bar, ((c - slots) >> slotShift) & 1);
    if (c < chunks) {
      mbar_expect_tx(bar, slot);
      bulk_g2s(smem_addr(ring + k * slot), base + (size_t)(c & windowMask) * slot, slot, bar);
    }
  }
  r[2 * blockIdx.x] = start;
  r[2 * blockIdx.x + 1] = gtime();
}

int main() {
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const size_t window = 256 << 10, total = 2 << 20;
  char* src;
  CK(cudaMalloc(&src, window * 2 * sms));
  CK(cudaMemset(src, 1, window * 2 * sms));
  u64* r;
  CK(cudaMalloc(&r, 2 * 2 * sms * sizeof(u64)));
  std::vector<u64> h(4 * sms);
  CK(cudaFuncSetAttribute(l2stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 << 10));
  for (int ctas : {1, 19, sms, 2 * sms})
    for (int slots : {4, 8}) {
      const unsigned slot = 16384;
      l2stream<<<ctas, 32, slot * slots>>>(src, window, total, slot, slots, r);  // warm: the windows into L2
      l2stream<<<ctas, 32, slot * slots>>>(src, window, total, slot, slots, r);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), r, 2 * ctas * sizeof(u64), cudaMemcpyDeviceToHost));
      u64 lo = ~0ull, hi = 0;
      for (int c = 0; c < ctas; ++c) { lo = std::min(lo, h[2 * c]); hi = std::max(hi, h[2 * c + 1]); }
      const double gbps = (double)ctas * total / (double)(hi - lo);
      printf("l2tma ctas=%d slot=%u slots=%d gbps=%.1f per_sm=%.2f\n", ctas, slot, slots, gbps,
             gbps / std::min(ctas, sms));
    }
  return 0;
}
