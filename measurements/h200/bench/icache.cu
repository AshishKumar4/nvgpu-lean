// Instruction delivery: straight-line code of S KB run twice at one address by one warp.
// Pass 1 is cold (code from HBM after an L2 flush, or from L2 after only the SM caches are
// displaced); pass 2 is warm. Sweeping S exposes the per-SMSP L0 and SM-level instruction cache
// capacities (warm time per KB rises past each) and the cold delivery rate. `peer` runs pass 1 on
// SMSP 0 and pass 2 on SMSP 1, so a warm pass 2 means the warmed level is shared by the SMSPs.
// `loaded` repeats the cold pass while the other 131 SMs stream HBM.
#include "common.cuh"

// One step is 4 FFMA with immediates: 64 bytes of SASS. Halving recursion keeps the body
// straight-line where a large `#pragma unroll` would leave a loop.
struct X4 { float x0, x1, x2, x3; };

template <int N, int SALT>
__device__ __forceinline__ X4 steps(X4 x, float b) {
  if constexpr (N <= 16) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      x.x0 = fmaf(x.x0, b, (float)(i + SALT) * 1.0001f);
      x.x1 = fmaf(x.x1, b, (float)(i + SALT) * -0.9999f);
      x.x2 = fmaf(x.x2, b, (float)(i + SALT) * 0.5001f);
      x.x3 = fmaf(x.x3, b, (float)(i + SALT) * -0.4999f);
    }
    return x;
  } else {
    return steps<N / 2, SALT + N / 2>(steps<N / 2, SALT>(x, b), b);
  }
}

template <int N, int SALT>
__device__ __forceinline__ float body(float a, float b) {
  const X4 x = steps<N, SALT>({a, a + 1.f, a + 2.f, a + 3.f}, b);
  return x.x0 + x.x1 + x.x2 + x.x3;
}

enum Mode { SOLO = 0, PEER = 1, LOADED = 2 };

template <int N, int SALT>
__global__ void run(float* out, u64* t, float a, float b, int mode, const float4* stream, size_t n) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (blockIdx.x > 0) {  // LOADED: the other SMs stream HBM while CTA 0 measures
    float acc = 0.f;
    for (size_t i = (blockIdx.x - 1) * blockDim.x + threadIdx.x; i < n; i += (size_t)(gridDim.x - 1) * blockDim.x) {
      float4 v = __ldcs(stream + i); acc += v.x;
    }
    if (acc == 1.f) out[1] = acc;
    return;
  }
  float x = a + lane;
  // PEER: warp 0 runs pass 1 alone, then warp 1 (the next SMSP) runs pass 2. Not unrolled: both
  // passes run the same code at the same addresses.
#pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    const int runner = (mode == PEER) ? p : 0;
    if (mode == PEER) __syncthreads();
    if (warp == runner) {
      __syncwarp();
      const u64 t0 = clk();
      x = body<N, SALT>(x, b);
      __syncwarp();
      const u64 t1 = clk();
      if (lane == 0) t[p] = t1 - t0;
    }
  }
  if (x == 1234.5f) out[0] = x;
}

template <int N>
void sweep(Flusher& flush, float* out, u64* t, const float4* stream, size_t n) {
  u64 h[2];
  const char* names[3] = {"solo", "peer", "loaded"};
  for (int mode = 0; mode < 3; ++mode) {
    for (int src = 0; src < 2; ++src) {  // src 0: code from HBM; src 1: code in L2, SM caches displaced
      std::vector<double> c1, c2;
      for (int rep = 0; rep < 5; ++rep) {
        run<N, 1><<<1, 64>>>(out, t, 1.f, 0.999f, SOLO, stream, 0);  // load the code into L2
        CK(cudaDeviceSynchronize());
        if (src == 0) flush();
        run<4096, 7><<<132, 32>>>(out, t + 4, 1.f, 0.999f, SOLO, stream, 0);  // displace SM caches
        CK(cudaDeviceSynchronize());
        if (src == 0) flush();
        const int grid = mode == LOADED ? 132 : 1;
        run<N, 1><<<grid, 64>>>(out, t, 1.f, 0.999f, mode, stream, n);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, t, sizeof h, cudaMemcpyDeviceToHost));
        c1.push_back((double)h[0]); c2.push_back((double)h[1]);
      }
      printf("icache kb=%d mode=%s src=%s cold=%.0f warm=%.0f\n", N * 64 / 1024, names[mode],
             src == 0 ? "hbm" : "l2", median(c1), median(c2));
    }
  }
}

int main() {
  Flusher flush;
  float* out; u64* t; float4* stream;
  const size_t n = (1ull << 30) / sizeof(float4);
  CK(cudaMalloc(&out, 16)); CK(cudaMalloc(&t, 64)); CK(cudaMalloc(&stream, n * sizeof(float4)));
  CK(cudaMemset(stream, 0, n * sizeof(float4)));
  sweep<16>(flush, out, t, stream, n);
  sweep<32>(flush, out, t, stream, n);
  sweep<64>(flush, out, t, stream, n);
  sweep<128>(flush, out, t, stream, n);
  sweep<256>(flush, out, t, stream, n);
  sweep<512>(flush, out, t, stream, n);
  sweep<1024>(flush, out, t, stream, n);
  sweep<2048>(flush, out, t, stream, n);
  sweep<4096>(flush, out, t, stream, n);
  return 0;
}
