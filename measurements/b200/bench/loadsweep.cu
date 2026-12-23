// DRAM loads under load, swept: two CTAs an SM of 256 threads; in each, warps 1..W each stream ROUNDS rounds of 8
// independent 512-byte warp loads (16 bytes a lane, four whole lines), waiting for each round before the next,
// over 1 GiB past the L2: random blocks (pattern 0, every block a row of its own), or each warp's own 8 KB run of
// 16 consecutive blocks a round (pattern 1, a row-at-a-time reduction's two streams: Dew's RMS norm backward).
// Warp 0's lane 0 chases 32 dependent 16-byte loads, as loadlat.cu's probe. Each line: the pattern and W, the
// streams' bytes a cycle over the chip (first streamer's start to last's end, global timer at the SM clock), the
// median and 90th percentile of a round's cycles over every streaming warp's rounds after its first, and the
// probe's median cycles a load. Each run walks blocks no earlier run touched, so every load misses the L2.
#include "../../h200/bench/common.cuh"

constexpr int ROUNDS = 16, CHAIN = 32, PER = 8;
constexpr size_t SPAN = 1ull << 30;
constexpr size_t BLOCKS = SPAN / 512;

__device__ __forceinline__ size_t scatter(size_t i) { return (i * 40503ull) % BLOCKS; }

__global__ void sweep(const uint4* buf, u64* times, u64* probe, u64* span, int w, int pattern, size_t base) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t cta = blockIdx.x;
  if (warp == 0) {
    if (lane) return;
    unsigned v = 0;
    size_t at = scatter(base + (BLOCKS / 2) + cta * 977 + 1);
    const u64 t0 = clk();
#pragma unroll 1
    for (int k = 0; k < CHAIN; ++k) {
      const uint4 x = __ldcg(buf + at * 32 + (v & 1));
      v = x.x;
      at = scatter(at + 7919 + (v & 1));
    }
    probe[cta] = (clk() - t0) / CHAIN;
    if (v == 0x9e3779b9u) span[0] = v;
    return;
  }
  if (warp > w) return;
  const size_t me = cta * w + (warp - 1);
  const u64 g0 = gtime();
  uint4 s = {0, 0, 0, 0};
#pragma unroll 1
  for (int r = 0; r < ROUNDS; ++r) {
    const u64 t0 = clk();
    uint4 x[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t k = (me * ROUNDS + r) * PER + j;
      const size_t blk = pattern == 0 ? scatter(base + k) : (base + k) % BLOCKS;
      x[j] = __ldcg(buf + blk * 32 + lane);
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) { s.x ^= x[j].x; s.y ^= x[j].y; s.z ^= x[j].z; s.w ^= x[j].w; }
    // The round ends when its data are in: a dependence on every load.
    if (s.x == 0x9e3779b9u && s.y == 1u) span[1] = s.x;
    const u64 t1 = clk();
    if (lane == 0) times[me * ROUNDS + r] = t1 - t0;
  }
  const u64 g1 = gtime();
  if (lane == 0) {
    atomicMin(&span[2 + 2 * cta], g0);
    atomicMax(&span[3 + 2 * cta], g1);
  }
}

int main() {
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  int mhz = 0; CK(cudaDeviceGetAttribute(&mhz, cudaDevAttrClockRate, 0)); mhz /= 1000;
  const int grid = 2 * prop.multiProcessorCount;
  uint4* buf; CK(cudaMalloc(&buf, SPAN)); CK(cudaMemset(buf, 0, SPAN));
  u64 *times, *probe, *span;
  CK(cudaMalloc(&times, sizeof(u64) * grid * 8 * ROUNDS));
  CK(cudaMalloc(&probe, sizeof(u64) * grid));
  CK(cudaMalloc(&span, sizeof(u64) * (2 + 2 * grid)));
  size_t base = 0;
  for (int pattern = 0; pattern < 2; ++pattern)
    for (int w : {1, 2, 3, 4, 6, 7}) {
      std::vector<u64> s(2 + 2 * grid);
      for (int i = 0; i < grid; ++i) { s[2 + 2 * i] = ~0ull; s[3 + 2 * i] = 0; }
      CK(cudaMemcpy(span, s.data(), sizeof(u64) * s.size(), cudaMemcpyHostToDevice));
      sweep<<<grid, 256>>>(buf, times, probe, span, w, pattern, base);
      CK(cudaDeviceSynchronize());
      base += (size_t)grid * w * ROUNDS * PER + BLOCKS / 4;
      std::vector<u64> t((size_t)grid * w * ROUNDS), p(grid);
      CK(cudaMemcpy(t.data(), times, sizeof(u64) * t.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(p.data(), probe, sizeof(u64) * grid, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(s.data(), span, sizeof(u64) * s.size(), cudaMemcpyDeviceToHost));
      u64 lo = ~0ull, hi = 0;
      for (int i = 0; i < grid; ++i) { lo = std::min(lo, s[2 + 2 * i]); hi = std::max(hi, s[3 + 2 * i]); }
      std::vector<u64> rounds;
      for (size_t m = 0; m < (size_t)grid * w; ++m)
        for (int r = 1; r < ROUNDS; ++r) rounds.push_back(t[m * ROUNDS + r]);
      std::sort(rounds.begin(), rounds.end());
      std::sort(p.begin(), p.end());
      const double bytes = (double)grid * w * ROUNDS * PER * 512;
      const double cycles = (double)(hi - lo) * mhz / 1000.0;
      printf("loadsweep pattern=%d streamers=%d bytes_per_cycle=%.1f round_p50=%llu round_p90=%llu probe_cycles=%llu\n",
             pattern, w, bytes / cycles, rounds[rounds.size() / 2], rounds[rounds.size() * 9 / 10], p[grid / 2]);
    }
  return 0;
}
