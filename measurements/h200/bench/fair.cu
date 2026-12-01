// Issue fairness among the warps of one CTA (up to 1024 threads, 8 warps a sub-partition): each warp
// runs the same ALU-bound loop (independent IADD3/LOP3 chains, no memory) and records its SM
// clock when it starts and when it ends, before any barrier. Equal end times mean the scheduler
// shares issue fairly; ends staggered by warp mean a priority order (greedy then youngest/oldest).
#include <cstdio>
#include <cstdint>
__global__ void fair(unsigned long long* out, int iters, unsigned seed) {
  unsigned a = threadIdx.x ^ seed, b = a * 3u, c = a * 5u, d = a * 7u, e = a * 11u, f = a * 13u;
  __syncthreads();
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
#pragma unroll 16
    for (int j = 0; j < 16; ++j) {
      a = (a + b) ^ c; b = (b + c) | d; c = (c ^ d) + e; d = (d + e) & f; e = (e | f) + a; f = (f ^ a) + b;
    }
  }
  unsigned long long t1 = clock64();
  if (threadIdx.x % 32 == 0) {
    out[2 * (threadIdx.x / 32)] = t0;
    out[2 * (threadIdx.x / 32) + 1] = t1;
  }
  if (a + b + c + d + e + f == 0x12345678u) out[64] = a;
}
// One run of `threads` threads: per-warp start and end clocks relative to the earliest start.
void run(unsigned long long* d, int threads, int iters, unsigned seed) {
  fair<<<1, threads>>>(d, iters, seed); cudaDeviceSynchronize();
  unsigned long long h[64]; cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int warps = threads / 32;
  unsigned long long s0 = ~0ull, e0 = ~0ull, e1 = 0;
  for (int w = 0; w < warps; ++w) { s0 = h[2*w] < s0 ? h[2*w] : s0;
    e0 = h[2*w+1] < e0 ? h[2*w+1] : e0; e1 = h[2*w+1] > e1 ? h[2*w+1] : e1; }
  printf("threads %d iters %d: total %llu end spread %llu; cycles per instruction per warp %.2f\n", threads, iters,
         e1 - s0, e1 - e0, (double)(e1 - s0) / (iters * 16.0 * 12.0));
  printf("ends by warp:");
  for (int w = 0; w < warps; ++w) printf(" %llu", h[2*w+1] - s0);
  printf("\n");
}
int main() {
  unsigned long long* d; cudaMalloc(&d, 65 * 8);
  run(d, 1024, 64, 1);
  for (int threads : {32, 128, 256, 512, 1024}) run(d, threads, 512, 7);
  cudaError_t e = cudaGetLastError(); if (e) printf("error %s\n", cudaGetErrorString(e));
  return 0;
}
