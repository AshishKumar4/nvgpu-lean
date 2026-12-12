// How a sub-partition's scheduler shares issue between two warps: warps 0 and 4 of a 256-thread CTA (both on
// sub-partition 0; warps 1-3 and 5-7 exit at once) each run 4096 instructions of a kind: S, a stream of FMUL
// over 16 independent registers (ready nearly every cycle); C, one dependent FFMA chain (ready every 4 cycles).
// Per mode the kinds of warp 0 / warp 4 (- = exits): SS, CS, SC, CC, S-, C-. Prints per warp its cycles from
// the first warp's start to its own start, to each quarter of its instructions done, and to its end (median of 9).
#include "common.cuh"
#include <algorithm>
#define N 4096
template <int KIND>
__device__ __forceinline__ void run(float* out, float seed, u64* q) {
  if (KIND == 0) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = seed + i;
    for (int part = 0; part < 4; ++part) {
      for (int it = 0; it < N / 4 / 64; ++it) {
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = v[i] * 0.999f;
      }
      q[part] = clk();
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) s += v[i];
    *out = s;
  } else {
    float x = seed;
    for (int part = 0; part < 4; ++part) {
      for (int it = 0; it < N / 4 / 64; ++it) {
#pragma unroll
        for (int u = 0; u < 64; ++u) x = fmaf(x, 0.999f, 0.001f);
      }
      q[part] = clk();
    }
    *out = x;
  }
}
// mode: kinds of warp 0 and warp 4 (0 stream, 1 chain, 2 exit)
__global__ void k(int k0, int k4, float seed, u64* r, float* sink) {
  const int w = threadIdx.x / 32;
  if (w != 0 && w != 4) return;
  const int kind = w == 0 ? k0 : k4;
  if (kind == 2) return;
  __shared__ volatile int dummy;
  u64 q[4];
  const u64 t0 = clk();
  if (kind == 0) run<0>(sink + threadIdx.x, seed, q); else run<1>(sink + threadIdx.x, seed, q);
  if (threadIdx.x % 32 == 0) {
    const int s = w == 0 ? 0 : 1;
    r[8 * s] = t0; for (int p = 0; p < 4; ++p) r[8 * s + 1 + p] = q[p];
  }
  (void)dummy;
}
int main() {
  u64* r; float* sink; CK(cudaMalloc(&r, 8 * 16)); CK(cudaMalloc(&sink, 4 * 256));
  const char* nm = "SC-";
  int modes[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}};
  for (auto& m : modes) {
    std::vector<double> v[2][5];
    for (int rep = 0; rep < 11; ++rep) {
      CK(cudaMemset(r, 0, 8 * 16));
      k<<<1, 256>>>(m[0], m[1], 1.0f, r, sink); CK(cudaDeviceSynchronize());
      if (rep < 2) continue;
      u64 h[16]; CK(cudaMemcpy(h, r, 8 * 16, cudaMemcpyDeviceToHost));
      u64 base = m[1] == 2 ? h[0] : std::min(h[0], h[8]);
      for (int s = 0; s < 2; ++s) {
        if (s == 1 && m[1] == 2) continue;
        v[s][0].push_back(h[8 * s] - base);
        for (int p = 0; p < 4; ++p) v[s][1 + p].push_back(h[8 * s + 1 + p] - base);
      }
    }
    printf("sched mode=%c%c", nm[m[0]], nm[m[1]]);
    for (int s = 0; s < 2; ++s) {
      if (s == 1 && m[1] == 2) continue;
      printf(" w%d=%.0f/%.0f/%.0f/%.0f/%.0f", s ? 4 : 0, median(v[s][0]), median(v[s][1]), median(v[s][2]), median(v[s][3]), median(v[s][4]));
    }
    // Each warp's end alone, the value the calibration cases read (`schedCases`).
    for (int s = 0; s < 2; ++s)
      if (!(s == 1 && m[1] == 2)) printf(" w%d_end=%.0f", s ? 4 : 0, median(v[s][4]));
    printf("\n");
  }
  return 0;
}
