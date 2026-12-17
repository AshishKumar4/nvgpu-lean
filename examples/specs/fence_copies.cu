// A GPU-scope fence after a CTA's bulk copies (B200, sm_100a): thread 0 starts a 32 KB cp.async.bulk and,
// on another barrier, a TMA load of a 64 x 128 tile (32 KB), then a fence.acq_rel.gpu, then asks each barrier
// once (mbarrier.test_wait, which does not wait) whether its copy has landed. The model holds a GPU-scope
// fence until the CTA's bulk copies and TMA transfers issued before it are done (the B200's: a
// release.cluster arrive's round trip with four 32 KB copies in flight took 3273 cycles against 801 alone),
// so both answer 1: out[0] the bulk copy's, out[1] the TMA load's.
#include <cuda.h>

extern "C" __global__ void fence_copies(const __grid_constant__ CUtensorMap tm, const unsigned char* src, unsigned* out) {
  __shared__ alignas(1024) unsigned char a[32768];
  __shared__ alignas(1024) unsigned char b[32768];
  __shared__ alignas(8) unsigned long long ba, bb;
  if (threadIdx.x) return;
  const unsigned pa = (unsigned)__cvta_generic_to_shared(&ba), pb = (unsigned)__cvta_generic_to_shared(&bb);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pa) : "memory");
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pb) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(pa) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 32768, [%2];"
               :: "r"((unsigned)__cvta_generic_to_shared(a)), "l"(src), "r"(pa) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(pb) : "memory");
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"((unsigned)__cvta_generic_to_shared(b)), "l"(&tm), "r"(0), "r"(0), "r"(pb) : "memory");
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  unsigned da, db;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
               : "=r"(da) : "r"(pa) : "memory");
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
               : "=r"(db) : "r"(pb) : "memory");
  out[0] = da;
  out[1] = db;
  // Both landed before the CTA exits.
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W%=; }" :: "r"(pa) : "memory");
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W%=; }" :: "r"(pb) : "memory");
}
