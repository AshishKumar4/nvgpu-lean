// Warp-synchronous operations whose results name other lanes' values, after lanes broke out of a loop
// (a convergence barrier with BREAK) and on two halves of the warp apart: the whole warp's vote, ballot
// and shuffle once every lane has left the loop, and each half's own shuffle and sum. The simulator's warp
// meets at the loop's end with every lane (`NV.SASS.Sem`); the lifted kernel matches it (tools/lift).
extern "C" __global__ void convbar(const unsigned* in, unsigned* out) {
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31u;
  unsigned v = in[t & 4095u];
  int i = 0;
  for (; i < 48; ++i) {
    v = v * 1664525u + 1013904223u;
    if ((v >> 26) == lane) break;
  }
  const unsigned all = __all_sync(0xffffffffu, i < 48);
  const unsigned b = __ballot_sync(0xffffffffu, i & 1);
  unsigned w = __shfl_sync(0xffffffffu, v, (lane + 5u) & 31u);
  if (lane & 1u) w += __shfl_xor_sync(0xaaaaaaaau, w, 2);
  else w ^= __reduce_add_sync(0x55555555u, w);
  out[t] = w ^ b ^ (all << 31) ^ (unsigned)i;
}
