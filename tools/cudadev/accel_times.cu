// The accelerated mode's kept launch times (accel.h's `accelTimeOf`), on this machine's GPU: one kernel
// at one grid, launched with a short loop, again on another buffer with the same loop, then with a loop
// sixteen times as long. The second takes the first's simulated time (the buffer's address is not part
// of the shape); the third, whose scalar differs, is simulated and takes longer. accel_times.sh runs it
// under NVGPU_LEAN_ACCEL, NVGPU_LEAN_TIMED and NVGPU_LEAN_VERBOSE and reads the launch lines.
#include <cstdio>

__global__ void spin(unsigned *out, unsigned n) {
  unsigned x = threadIdx.x;
  for (unsigned i = 0; i < n; i++) x = x * 1664525u + 1013904223u;
  out[blockIdx.x * blockDim.x + threadIdx.x] = x;
}

int main() {
  unsigned *a, *b;
  if (cudaMalloc(&a, 4096) != cudaSuccess || cudaMalloc(&b, 4096) != cudaSuccess) return 1;
  const unsigned loops[3] = {64, 64, 1024};
  unsigned *bufs[3] = {a, b, a};
  for (int i = 0; i < 3; i++) {
    spin<<<4, 128>>>(bufs[i], loops[i]);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
  }
  unsigned h[4];
  cudaMemcpy(h, a, sizeof h, cudaMemcpyDeviceToHost);
  printf("accel_times: %u %u %u %u\n", h[0], h[1], h[2], h[3]);
  return 0;
}
