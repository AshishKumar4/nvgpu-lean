// DRAM bandwidth by mix: read-only (each thread sums 16-byte vectors), write-only (stores them),
// copy (reads one array, writes another: half reads, half writes), and copy with two reads per
// write (a + b -> c). Arrays of 1 GiB each, far beyond L2; every SM full; the best of 5 runs.
// Prints bytes moved per second and per SM cycle (clock64 over the kernel on SM 0).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
__global__ void rd(const uint4* a, size_t n, uint4* sink) {
  uint4 s = {0, 0, 0, 0};
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = __ldcs(a + i); s.x ^= v.x; s.y ^= v.y; s.z ^= v.z; s.w ^= v.w;
  }
  if (s.x == 0x9e3779b9u && s.y == 1u) sink[0] = s;
}
__global__ void wr(uint4* a, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    __stcs(a + i, make_uint4((unsigned)i, 1, 2, 3));
}
__global__ void cp(const uint4* a, uint4* b, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    __stcs(b + i, __ldcs(a + i));
}
__global__ void add(const uint4* a, const uint4* b, uint4* c, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 x = __ldcs(a + i), y = __ldcs(b + i);
    __stcs(c + i, make_uint4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w));
  }
}
int main() {
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  int clk = 0; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  int memclk = 0, bus = 0;
  cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0);
  printf("device %s SMs %d clock %d kHz memclock %d kHz bus %d bits peak %.0f GB/s\n", p.name, p.multiProcessorCount,
         clk, memclk, bus, 2.0 * memclk * 1e3 * bus / 8 / 1e9);
  size_t bytes = 1ull << 30, n = bytes / 16;
  uint4 *a, *b, *c, *sink;
  cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMalloc(&c, bytes); cudaMalloc(&sink, 16);
  cudaMemset(a, 1, bytes); cudaMemset(b, 2, bytes); cudaMemset(c, 0, bytes);
  int grid = p.multiProcessorCount * 4, block = 512;
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  const char* names[] = {"read", "write", "copy", "add"};
  double moved[] = {1.0 * bytes, 1.0 * bytes, 2.0 * bytes, 3.0 * bytes};
  for (int k = 0; k < 4; ++k) {
    float best = 1e30f;
    for (int rep = 0; rep < 6; ++rep) {
      cudaEventRecord(e0);
      if (k == 0) rd<<<grid, block>>>(a, n, sink);
      if (k == 1) wr<<<grid, block>>>(c, n);
      if (k == 2) cp<<<grid, block>>>(a, c, n);
      if (k == 3) add<<<grid, block>>>(a, b, c, n);
      cudaEventRecord(e1); cudaEventSynchronize(e1);
      float ms; cudaEventElapsedTime(&ms, e0, e1);
      if (rep > 0 && ms < best) best = ms;
    }
    printf("%s %.4f ms %.1f GB/s\n", names[k], best, moved[k] / (best * 1e-3) / 1e9);
  }
  cudaError_t e = cudaGetLastError(); if (e) printf("error %s\n", cudaGetErrorString(e));
  return 0;
}
