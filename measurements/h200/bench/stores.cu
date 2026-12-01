// Store issue rate from one warp: back-to-back global stores with nothing to wait on, one active
// lane and all 32, 4 and 8 bytes per lane, each to its own consecutive address (a loop of 16
// independent stores). Cycles per store, after a warm-up pass over the same lines.
#include "common.cuh"

template <typename T, int LANES>
__global__ void store_rate(T* a, int n, u64* r) {
  if (threadIdx.x >= LANES) return;
  for (int i = threadIdx.x; i < n; i += LANES) a[i] = (T)i;
  __syncwarp();
  u64 t0 = clk();
  #pragma unroll 16
  for (int i = threadIdx.x; i < n; i += LANES) a[i] = (T)(i + 1);
  __syncwarp();
  u64 t1 = clk();
  if (threadIdx.x == 0) r[0] = (t1 - t0) * LANES / n;
}

int main() {
  const int n = 8192;
  void* a; CK(cudaMalloc(&a, n * 8 * 32));
  u64* r; CK(cudaMalloc(&r, 64)); u64 h;
  auto get = [&] { CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h, r, 8, cudaMemcpyDeviceToHost)); return h; };
  store_rate<unsigned long long, 1><<<1, 32>>>((unsigned long long*)a, n, r);
  printf("stores lane1_b8 cycles_per_store=%llu\n", get());
  store_rate<unsigned, 1><<<1, 32>>>((unsigned*)a, n, r);
  printf("stores lane1_b4 cycles_per_store=%llu\n", get());
  store_rate<unsigned long long, 32><<<1, 32>>>((unsigned long long*)a, n * 32, r);
  printf("stores lane32_b8 cycles_per_store=%llu\n", get());
  store_rate<unsigned, 32><<<1, 32>>>((unsigned*)a, n * 32, r);
  printf("stores lane32_b4 cycles_per_store=%llu\n", get());
  return 0;
}
