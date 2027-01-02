// A 128 x 128 picture turned a quarter turn clockwise. Each CTA of 256 threads takes a 16 x 16 tile:
// its threads clear the tile in shared memory, load their pixels into it, meet at a barrier, and
// store the tile turned. rotate_race leaves that barrier out: a warp reads pixels another has yet to
// load, and stores the cleared ones.
constexpr int S = 128, T = 16;

template <bool BARRIER>
__device__ void rotate_tile(const unsigned* in, unsigned* out) {
  __shared__ unsigned tile[T * T];
  const int t = threadIdx.x, x = t % T, y = t / T;
  tile[t] = 0;
  __syncthreads();
  tile[t] = in[(blockIdx.y * T + y) * S + blockIdx.x * T + x];
  if (BARRIER) __syncthreads();
  out[(blockIdx.x * T + y) * S + (S / T - 1 - blockIdx.y) * T + x] = tile[(T - 1 - x) * T + y];
}

extern "C" __global__ void rotate(const unsigned* in, unsigned* out) { rotate_tile<true>(in, out); }
extern "C" __global__ void rotate_race(const unsigned* in, unsigned* out) { rotate_tile<false>(in, out); }
