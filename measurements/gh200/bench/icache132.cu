// A cold instruction stream when every SM starts at once: as icache2.cu (lead_kb=0 and 16; the code
// first loaded into L2 then every SM's caches displaced, or the L2 flushed too: src=hbm), one warp
// per CTA runs N KB of straight-line code twice, on one CTA and on 132 (one per SM) launched
// together. Cycles of the cold and warm passes, the median and the largest over the CTAs.
#include "common.cuh"
#include <algorithm>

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
    if (lane == 0) t[2 * blockIdx.x + p] = t1 - t0;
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
  std::vector<u64> h(2 * 132);
  for (int ctas : {1, 132})
    for (int src = 0; src < 2; ++src) {
      std::vector<double> cm, cx, wm;
      for (int rep = 0; rep < 7; ++rep) {
        run<LEAD, N><<<1, 32>>>(out, t, 1.f, 0.999f, 1);
        CK(cudaDeviceSynchronize());
        if (src == 0) flush();
        displace<4096, 7><<<132, 32>>>(out, 1.f, 0.999f);
        CK(cudaDeviceSynchronize());
        if (src == 0) flush();
        run<LEAD, N><<<ctas, 32>>>(out, t, 1.f, 0.999f, 1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h.data(), t, 2 * ctas * 8, cudaMemcpyDeviceToHost));
        std::vector<double> c, w;
        for (int b = 0; b < ctas; ++b) { c.push_back((double)h[2 * b]); w.push_back((double)h[2 * b + 1]); }
        std::sort(c.begin(), c.end()); std::sort(w.begin(), w.end());
        cm.push_back(c[ctas / 2]); cx.push_back(c.back()); wm.push_back(w[ctas / 2]);
      }
      printf("icache132 lead_kb=%d kb=%d ctas=%d src=%s cold=%.0f cold_max=%.0f warm=%.0f\n", LEAD, N, ctas,
             src == 0 ? "hbm" : "l2", median(cm), median(cx), median(wm));
    }
}

int main() {
  Flusher flush;
  float* out; u64* t;
  CK(cudaMalloc(&out, 16)); CK(cudaMalloc(&t, 2 * 132 * 8));
  one<0, 32>(flush, out, t);
  one<0, 48>(flush, out, t);
  one<16, 32>(flush, out, t);
  return 0;
}
