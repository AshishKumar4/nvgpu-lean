// SGXT and SGXT.U32 (`bfe.s32`/`bfe.u32` from bit 0, the widths 0 to 33) and SYNCS.CCTL.IV
// (`mbarrier.inval`), forms XLA's Triton GEMM candidates take on the B200: each thread's field of its
// word both ways, and the barrier's word after its invalidation, which keeps the word (B200, sm_100a).
// The expected output is an A10's (sm_86, natively: bfe and mbarrier.inval there), its 256 fields equal
// to bfe's definition computed on the host: out[0..255] the fields, out[256..257] the barrier's word,
// initialised for 3 arrivals, read after its invalidation.
extern "C" __global__ void sgxt_inval(unsigned* out, const unsigned* in) {
  __shared__ alignas(8) unsigned long long bar;
  const unsigned t = threadIdx.x, x = in[t], n = t % 34;
  unsigned s, u;
  asm("bfe.s32 %0, %1, 0, %2;" : "=r"(s) : "r"(x), "r"(n));
  asm("bfe.u32 %0, %1, 0, %2;" : "=r"(u) : "r"(x), "r"(n));
  out[2 * t] = s;
  out[2 * t + 1] = u;
  const unsigned b = (unsigned)__cvta_generic_to_shared(&bar);
  if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 3;" :: "r"(b) : "memory");
  __syncthreads();
  if (t == 0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(b) : "memory");
  __syncthreads();
  if (t == 0) { out[2 * blockDim.x] = (unsigned)bar; out[2 * blockDim.x + 1] = (unsigned)(bar >> 32); }
}
