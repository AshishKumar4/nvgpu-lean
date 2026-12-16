// A shared-memory histogram by `atomicAdd(&bin, 1)` with the result unused, which ptxas emits as
// `ATOMS.POPC.INC.32 RZ, [addr]` (CUB's radix-sort histograms, XLA's sort): every executing lane adds one.
// Thread 0 recounts serially; out[0] is the number of bins that differ (0 expected), out[1..64] the bins.
extern "C" __global__ void popc_hist(unsigned* out, const unsigned* in) {
  __shared__ unsigned bins[64];
  const unsigned t = threadIdx.x;
  if (t < 64) bins[t] = 0;
  __syncthreads();
  for (unsigned i = t; i < 4096; i += blockDim.x) atomicAdd(&bins[in[i] % 64], 1u);
  __syncthreads();
  if (t == 0) {
    unsigned bad = 0;
    for (unsigned b = 0; b < 64; ++b) {
      unsigned n = 0;
      for (unsigned i = 0; i < 4096; ++i) n += in[i] % 64 == b;
      bad += n != bins[b];
      out[1 + b] = bins[b];
    }
    out[0] = bad;
  }
}
