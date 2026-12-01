// L2 reduction throughput: 128 CTAs × 1024 threads issue fire-and-forget red.global.add of one width
// into a 4 MB fp32 buffer, round robin over it (no two lanes of a warp hit one word), alone and
// co-resident with 128 CTAs streaming HBM through TMA rings (3 × 36 KB per SM). Reports reduction
// bytes per second and the stream's bandwidth with and without the reductions. Run: sh run.sh red.
#include "common.cuh"

constexpr size_t YWORDS = (4u << 20) / 4;
constexpr int SLOT = 36864, SLOTS = 3;

enum Kind { F32 = 0, V2 = 1, V4 = 2, BF16X2 = 3 };

__device__ __forceinline__ void red(float* p, Kind k, float v) {
  switch (k) {
    case F32: asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); break;
    case V2: asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %1};" :: "l"(p), "f"(v) : "memory"); break;
    case V4: asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %1, %1, %1};" :: "l"(p), "f"(v) : "memory"); break;
    case BF16X2: asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p), "r"(0x3f803f80u) : "memory"); break;
  }
}

__device__ __forceinline__ int bytesOf(Kind k) { return k == V2 ? 8 : k == V4 ? 16 : 4; }

// CTAs [0, redCtas) reduce `iters` times per thread; CTAs [redCtas, grid) stream `perCta` bytes with one
// thread (the rest of their block exits).
__global__ void run(float* y, Kind k, int iters, int redCtas, const char* src, size_t perCta, u64* r) {
  extern __shared__ __align__(128) char ring[];
  __shared__ __align__(8) u64 bars[SLOTS];
  if ((int)blockIdx.x < redCtas) {
    const int step = bytesOf(k) / 4;
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * step;
    const size_t stride = (size_t)redCtas * blockDim.x * step;
    __syncthreads();
    const u64 t0 = gtime();
    for (int it = 0; it < iters; ++it) {
      red(y + (i % YWORDS), k, 1.f);
      i += stride;
    }
    __syncthreads();
    if (threadIdx.x == 0) { r[2 * blockIdx.x] = t0; r[2 * blockIdx.x + 1] = gtime(); }
    return;
  }
  if (threadIdx.x) return;
  for (int s = 0; s < SLOTS; ++s) mbar_init(smem_addr(&bars[s]), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  const char* base = src + (blockIdx.x - redCtas) * perCta;
  const size_t chunks = perCta / SLOT;
  const u64 t0 = gtime();
  for (size_t c = 0; c < chunks + SLOTS; ++c) {
    const int s = c % SLOTS;
    const unsigned bar = smem_addr(&bars[s]);
    if (c >= SLOTS) mbar_wait(bar, ((c - SLOTS) / SLOTS) & 1);
    if (c < chunks) { mbar_expect_tx(bar, SLOT); bulk_g2s(smem_addr(ring + s * SLOT), base + c * SLOT, SLOT, bar); }
  }
  r[2 * blockIdx.x] = t0; r[2 * blockIdx.x + 1] = gtime();
}

int main() {
  const size_t total = 2ull << 30;
  float* y; char* src; u64* r;
  CK(cudaMalloc(&y, YWORDS * 4)); CK(cudaMemset(y, 0, YWORDS * 4));
  CK(cudaMalloc(&src, total)); CK(cudaMemset(src, 1, total));
  CK(cudaMalloc(&r, 2 * 264 * sizeof(u64)));
  CK(cudaFuncSetAttribute(run, cudaFuncAttributeMaxDynamicSharedMemorySize, SLOT * SLOTS));
  u64 h[2 * 264];
  const char* names[4] = {"f32", "v2.f32", "v4.f32", "bf16x2"};
  auto span = [&](int lo, int hi) {
    u64 a = ~0ull, b = 0;
    for (int c = lo; c < hi; ++c) { a = std::min(a, h[2 * c]); b = std::max(b, h[2 * c + 1]); }
    return (double)(b - a);
  };
  // Streaming alone on 128 SMs.
  const size_t perCta = (total / 128) / SLOT * SLOT;
  run<<<128, 32, SLOT * SLOTS>>>(y, F32, 0, 0, src, perCta, r); CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h, r, 2 * 128 * sizeof(u64), cudaMemcpyDeviceToHost));
  printf("red stream_alone ctas=128 tbps=%.3f\n", perCta * 128 / span(0, 128) / 1e3);
  // 128 reducing CTAs of 1024 threads, alone and co-resident with 128 streaming CTAs (two CTAs per SM).
  const int iters = 256;
  for (int k = 0; k < 4; ++k) {
    const double bytes = 128.0 * 1024 * iters * (k == V2 ? 8 : k == V4 ? 16 : 4);
    run<<<128, 1024, SLOT * SLOTS>>>(y, (Kind)k, iters, 128, src, 0, r); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, r, 2 * 128 * sizeof(u64), cudaMemcpyDeviceToHost));
    printf("red kind=%s alone gbps=%.1f\n", names[k], bytes / span(0, 128));
    run<<<256, 1024, SLOT * SLOTS>>>(y, (Kind)k, iters, 128, src, perCta, r); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, r, 2 * 256 * sizeof(u64), cudaMemcpyDeviceToHost));
    printf("red kind=%s with_stream gbps=%.1f red_us=%.1f stream_tbps=%.3f stream_us=%.1f\n", names[k],
           bytes / span(0, 128), span(0, 128) / 1e3, perCta * 128 / span(128, 256) / 1e3, span(128, 256) / 1e3);
  }
  return 0;
}
