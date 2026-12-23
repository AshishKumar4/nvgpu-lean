// A DRAM load's latency under load on Blackwell: two CTAs an SM of 256 threads; in each, warp 0's lane 0 a chain
// of 32 dependent 16-byte loads (each address from the load before, every one a line of its own across 1 GiB, past
// the L2) while warps 1..W stream 64 independent 512-byte warp loads (16 bytes a lane, four whole lines) each across
// the same GiB, scattered (W 0, 3, 7: no load,
// about half and all of what the chip's warps sustain). Each line: the streamers, the probe's cycles a load (the
// median over the CTAs), and the streams' bytes a cycle over the chip (from the first streamer's start to the
// last's end on the global timer, at the SM clock): the loaded latency a row-at-a-time reduction (Dew's RMS norm
// backward, two dependent DRAM trips a row) waits on, against the idle chase of mem.cu. Each run walks its own blocks
// (`base`): the L2 holds a run's lines for the next, which then timed hits.
#include "../../h200/bench/common.cuh"

constexpr int CHAIN = 32, ITER = 64;
constexpr size_t SPAN = 1ull << 30;  // bytes

// The i-th 512-byte block of a scattered walk over the GiB.
__device__ __forceinline__ size_t blockOf(size_t i) { return (i * 40503ull) % (SPAN / 512); }

template <int W>
__global__ void loaded(const uint4* buf, u64* out, uint4* sink, size_t base) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t cta = blockIdx.x;
  if (warp == 0) {
    if (lane) return;
    unsigned v = 0;
    size_t at = blockOf(base + 131072 + cta * 977 + 1);
    const u64 t0 = clk();
#pragma unroll 1
    for (int k = 0; k < CHAIN; ++k) {
      const uint4 x = __ldcg(buf + at * 32 + (v & 1));
      v = x.x;
      at = blockOf(at + 7919 + (v & 1));
    }
    const u64 t1 = clk();
    out[4 * cta] = (t1 - t0) / CHAIN;
    if (v == 0x9e3779b9u) sink[0] = make_uint4(v, 0, 0, 0);
    return;
  }
  if (warp > W) return;
  const u64 g0 = gtime();
  uint4 s = {0, 0, 0, 0};
  const size_t first = base + (cta * W + (warp - 1)) * ITER;
#pragma unroll 8
  for (int it = 0; it < ITER; ++it) {
    const uint4 x = __ldcg(buf + blockOf(first + it) * 32 + lane);
    s.x ^= x.x; s.y ^= x.y;
  }
  const u64 g1 = gtime();
  if (s.x == 0x9e3779b9u) sink[1] = s;
  if (lane == 0) {
    atomicMin(&out[4 * cta + 1], g0);
    atomicMax(&out[4 * cta + 2], g1);
  }
}

template <int W> void run(const uint4* buf, int grid, int mhz) {
  u64* o; uint4* sink;
  CK(cudaMalloc(&o, 32ull * grid)); CK(cudaMalloc(&sink, 32));
  std::vector<u64> h(4ull * grid);
  for (int i = 0; i < grid; ++i) { h[4 * i] = 0; h[4 * i + 1] = ~0ull; h[4 * i + 2] = 0; h[4 * i + 3] = 0; }
  CK(cudaMemcpy(o, h.data(), 32ull * grid, cudaMemcpyHostToDevice));
  loaded<W><<<grid, 256>>>(buf, o, sink, (size_t)W << 18);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h.data(), o, 32ull * grid, cudaMemcpyDeviceToHost));
  std::vector<u64> lat(grid);
  u64 lo = ~0ull, hi = 0;
  for (int i = 0; i < grid; ++i) { lat[i] = h[4 * i]; lo = std::min(lo, h[4 * i + 1]); hi = std::max(hi, h[4 * i + 2]); }
  std::sort(lat.begin(), lat.end());
  const double bytes = (double)grid * W * 32 * ITER * 16;
  const double cycles = W ? (double)(hi - lo) * mhz / 1000.0 : 0;
  printf("loadlat streamers=%d probe_cycles=%llu bytes_per_cycle=%.1f\n", W, lat[grid / 2], W ? bytes / cycles : 0.0);
  CK(cudaFree(o)); CK(cudaFree(sink));
}

int main() {
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  int mhz = 0; CK(cudaDeviceGetAttribute(&mhz, cudaDevAttrClockRate, 0)); mhz /= 1000;
  uint4* buf; CK(cudaMalloc(&buf, SPAN)); CK(cudaMemset(buf, 0, SPAN));
  const int grid = 2 * prop.multiProcessorCount;
  run<0>(buf, grid, mhz); run<3>(buf, grid, mhz); run<7>(buf, grid, mhz);
  CK(cudaFree(buf));
  return 0;
}
