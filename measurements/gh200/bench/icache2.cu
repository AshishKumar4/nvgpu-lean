// Where the fast part of a cold instruction stream comes from. A kernel skips LEAD KB of
// straight-line code it never runs, then one warp runs N KB of straight-line code twice (cold,
// then warm). The code is first loaded into L2 and the SM caches displaced (as in icache.cu).
// If the fast first 64 KB of a cold stream is code fetched at the launch from the kernel's start,
// the cold pass slows as LEAD grows past it; if it is the stream's own first 64 KB, it does not.
// Sweeping N at LEAD 0 finds the warm capacity between 64 and 256 KB.
#include "common.cuh"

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
    return steps<N - N / 2, SALT + N / 2>(steps<N / 2, SALT>(x, b), b);
  }
}

template <int N, int SALT>
__device__ __forceinline__ float body(float a, float b) {
  if constexpr (N == 0) {
    return a;
  } else {
    const X4 x = steps<N, SALT>({a, a + 1.f, a + 2.f, a + 3.f}, b);
    return x.x0 + x.x1 + x.x2 + x.x3;
  }
}

// LEAD and N in KB; a step is 64 bytes of SASS.
template <int LEAD, int N>
__global__ void run(float* out, u64* t, float a, float b, int skip) {
  const int lane = threadIdx.x % 32;
  float x = a + lane;
  if (skip == 0) x = body<LEAD * 16, 3>(x, b);
#pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    __syncwarp();
    const u64 t0 = clk();
    x = body<N * 16, 1>(x, b);
    __syncwarp();
    const u64 t1 = clk();
    if (lane == 0) t[p] = t1 - t0;
  }
  if (x == 1234.5f) out[0] = x;
}

template <int N, int SALT>
__global__ void displace(float* out, float a, float b) {
  const float x = body<N, SALT>(a + threadIdx.x, b);
  if (x == 1234.5f) out[0] = x;
}

template <int LEAD, int N>
void one(Flusher& flush, float* out, u64* t) {
  u64 h[2];
  for (int src = 0; src < 2; ++src) {  // src 0: code from HBM; src 1: code in L2, SM caches displaced
    std::vector<double> c1, c2;
    for (int rep = 0; rep < 7; ++rep) {
      run<LEAD, N><<<1, 32>>>(out, t, 1.f, 0.999f, 1);  // load the code into L2
      CK(cudaDeviceSynchronize());
      if (src == 0) flush();
      displace<4096, 7><<<132, 32>>>(out, 1.f, 0.999f);  // 256 KB of other code on every SM
      CK(cudaDeviceSynchronize());
      if (src == 0) flush();
      run<LEAD, N><<<1, 32>>>(out, t, 1.f, 0.999f, 1);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h, t, sizeof h, cudaMemcpyDeviceToHost));
      c1.push_back((double)h[0]); c2.push_back((double)h[1]);
    }
    printf("icache2 lead_kb=%d kb=%d src=%s cold=%.0f warm=%.0f cold_per_inst=%.2f warm_per_inst=%.2f\n",
           LEAD, N, src == 0 ? "hbm" : "l2", median(c1), median(c2), median(c1) / (N * 64.0),
           median(c2) / (N * 64.0));
  }
}

int main() {
  Flusher flush;
  float* out; u64* t;
  CK(cudaMalloc(&out, 16)); CK(cudaMalloc(&t, 64));
  one<0, 64>(flush, out, t);
  one<16, 64>(flush, out, t);
  one<32, 64>(flush, out, t);
  one<48, 64>(flush, out, t);
  one<64, 64>(flush, out, t);
  one<96, 64>(flush, out, t);
  one<128, 64>(flush, out, t);
  one<0, 32>(flush, out, t);
  one<0, 48>(flush, out, t);
  one<0, 80>(flush, out, t);
  one<0, 96>(flush, out, t);
  one<0, 112>(flush, out, t);
  one<0, 128>(flush, out, t);
  one<0, 160>(flush, out, t);
  one<0, 192>(flush, out, t);
  one<0, 256>(flush, out, t);
  return 0;
}
