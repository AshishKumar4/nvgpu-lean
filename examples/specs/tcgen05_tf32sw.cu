// 128-byte swizzling with 32-byte atomicity, the layout of MN-major TF32 operands (B200, sm_100a): A
// (128 x 8) and B (64 x 8) of small integers, stored K-line by K-line (MN contiguous) in global memory,
// loaded by TMA with CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B in boxes of 32 of MN by 8 of K, and read by one
// tcgen05.mma.cta_group::1.kind::tf32 of M = 128, N = 64, K = 8 through descriptors of the same mode
// (bits 61-63 = 1; LBO 1024 bytes, the next 32 of MN; SBO 512, the next 4 of K). D against a product
// on the CUDA cores, exact on these values: out[0] counts the elements that differ (0 expected).
#include <cuda.h>

constexpr int M = 128, N = 64, K = 8;

__device__ unsigned long long sdesc(unsigned addr) {
  return (unsigned long long)((addr >> 4) & 0x3FFF) | (unsigned long long)(1024 >> 4) << 16 |
         (unsigned long long)(512 >> 4) << 32 | 1ull << 46 | 1ull << 61;
}

extern "C" __global__ void tcgen05_tf32sw(const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb,
                                          float* a, float* b, unsigned* out) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
  __shared__ alignas(1024) unsigned char sa[M * K * 4];
  __shared__ alignas(1024) unsigned char sb[N * K * 4];
  __shared__ alignas(8) unsigned long long bar, done;
  __shared__ unsigned taddr, bad;
  const int t = threadIdx.x, warp = t / 32;
  for (int e = t; e < M * K; e += blockDim.x) a[e] = (float)((e % M + 3 * (e / M)) % 7 - 3);
  for (int e = t; e < N * K; e += blockDim.x) b[e] = (float)((2 * (e % N) + e / N) % 5 - 2);
  // The generic writes made visible to the bulk copies that read them.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  if (t == 0) bad = 0;
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;"
                 :: "r"((unsigned)__cvta_generic_to_shared(&taddr)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  const unsigned barA = (unsigned)__cvta_generic_to_shared(&bar), doneA = (unsigned)__cvta_generic_to_shared(&done);
  if (t == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barA) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(doneA) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const unsigned d = taddr;
  if (t == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(barA), "r"((M + N) * K * 4) : "memory");
    for (int j = 0; j < M / 32; ++j)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   :: "r"((unsigned)__cvta_generic_to_shared(sa) + 1024 * j), "l"(&ta), "r"(32 * j), "r"(0), "r"(barA) : "memory");
    for (int j = 0; j < N / 32; ++j)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   :: "r"((unsigned)__cvta_generic_to_shared(sb) + 1024 * j), "l"(&tb), "r"(32 * j), "r"(0), "r"(barA) : "memory");
    asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W%=; }" :: "r"(barA) : "memory");
    // TF32 inputs, F32 D (bit 4), A and B MN-major (bits 15, 16), N / 8 and M / 16.
    const unsigned idesc = 1u << 4 | 2u << 7 | 2u << 10 | 1u << 15 | 1u << 16 | (N >> 3) << 17 | (M >> 4) << 24;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 0, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(sdesc((unsigned)__cvta_generic_to_shared(sa))),
                    "l"(sdesc((unsigned)__cvta_generic_to_shared(sb))), "r"(idesc) : "memory");
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(doneA) : "memory");
  }
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W%=; }" :: "r"(doneA) : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  unsigned r[64];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%64];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
                 "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
                 "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
                 "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
                 "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
               : "r"(d + ((unsigned)(32 * warp) << 16)) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  unsigned wrong = 0;
  for (int n = 0; n < N; ++n) {
    float ref = 0.f;
    for (int k = 0; k < K; ++k) ref += a[k * M + t] * b[k * N + n];
    wrong += __uint_as_float(r[n]) != ref;
  }
  atomicAdd(&bad, wrong);
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (t == 0) out[0] = bad;
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;" :: "r"(d) : "memory");
  }
#endif
}
