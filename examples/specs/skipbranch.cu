// A kernel whose costly part every thread skips: with `n` positive each thread stores its index and
// returns before a chain of 256 dependent multiply-adds. A bound over the fall-through path would
// count the chain; the run never executes it (`lake exe gap spec`, ci/rows/bounds.sh).
__global__ void skip_costly(float* out, int n, float a) {
  float x = (float)threadIdx.x;
  if (n > 0) {
    out[blockIdx.x * blockDim.x + threadIdx.x] = x;
    return;
  }
#pragma unroll
  for (int i = 0; i < 256; ++i) x = fmaf(x, a, 1.0f);
  out[blockIdx.x * blockDim.x + threadIdx.x] = x;
}
