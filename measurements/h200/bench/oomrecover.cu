// A program going on after its device memory outgrew the host's GPU (a check of the accelerated mode, not a
// timing): a small buffer written, a buffer larger than the host GPU has room for touched by a launch, which
// may fail as an allocation can, then that buffer freed and the small one read back and written again. Under
// the emulated device's accelerated mode the harness that keeps device memory resident must outlive the
// refusal, the small buffer's bytes with it. Prints each step's error and whether the small buffer held.
#include "common.cuh"

__global__ void fill(unsigned* p, unsigned n, unsigned v) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v + i;
}

__global__ void touch(unsigned* p, size_t words) {
  if (threadIdx.x == 0 && blockIdx.x == 0) p[words - 1] = 1;
}

int main(int argc, char** argv) {
  const unsigned n = 1u << 18;
  const size_t big = (argc > 1 ? strtoull(argv[1], nullptr, 10) : 40ull) << 30;
  unsigned* a;
  CK(cudaMalloc(&a, n * 4));
  fill<<<n / 256, 256>>>(a, n, 7);
  CK(cudaDeviceSynchronize());
  unsigned* b = nullptr;
  cudaError_t e = cudaMalloc(&b, big);
  printf("oomrecover big_alloc=%s\n", cudaGetErrorName(e));
  if (e == cudaSuccess) {
    touch<<<1, 32>>>(b, big / 4);
    printf("oomrecover big_launch=%s\n", cudaGetErrorName(cudaGetLastError()));
    printf("oomrecover big_sync=%s\n", cudaGetErrorName(cudaDeviceSynchronize()));
    printf("oomrecover big_free=%s\n", cudaGetErrorName(cudaFree(b)));
  }
  std::vector<unsigned> h(n);
  e = cudaMemcpy(h.data(), a, n * 4, cudaMemcpyDeviceToHost);
  int held = e == cudaSuccess;
  for (unsigned i = 0; held && i < n; i++) held = h[i] == 7 + i;
  printf("oomrecover read=%s held=%d\n", cudaGetErrorName(e), held);
  fill<<<n / 256, 256>>>(a, n, 9);
  e = cudaDeviceSynchronize();
  cudaError_t r = cudaMemcpy(h.data(), a, n * 4, cudaMemcpyDeviceToHost);
  int again = e == cudaSuccess && r == cudaSuccess;
  for (unsigned i = 0; again && i < n; i++) again = h[i] == 9 + i;
  printf("oomrecover after=%s,%s rewritten=%d\n", cudaGetErrorName(e), cudaGetErrorName(r), again);
  return held && again ? 0 : 1;
}
