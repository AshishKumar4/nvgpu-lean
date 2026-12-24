// DRAM reads beside DRAM writes: two CTAs an SM of 256 threads; in each, warps 1..W each stream ROUNDS rounds of
// two 2 KB runs of its own (four consecutive 512-byte warp loads from each of two streams, 16 bytes a lane), waiting
// for each round's eight loads before the next; with writes on, each round then stores its warp's 2 KB run of a third
// stream (four 512-byte warp stores, the round's loads folded in), as a row-at-a-time reduction's backward pass reads
// two tensors and writes one. Every stream lies past the L2 (1 GiB each), and each run walks blocks no earlier run
// touched, so every load misses the L2 and the stores' lines leave it for DRAM once the L2 is full of them; the L2 is
// flushed clean (read through twice its size) before each run, so no run starts with an earlier one's dirty lines.
// Warp 0's lane 0 chases 32 dependent 16-byte loads over the first stream, as loadlat.cu's probe.
// Each line: writes off or on and W; the DRAM bytes a nanosecond (loads and stores) over the second half of the
// rounds (the first start of a streamer's round ROUNDS/2 to the last end, global timer), by when the stores have
// filled the L2 and its evictions reach DRAM; the median of a round's cycles over every streamer's second half of
// rounds; and the probe's median cycles a load.
#include "../../h200/bench/common.cuh"

constexpr int ROUNDS = 16, CHAIN = 32, RUN = 4;
constexpr size_t SPAN = 1ull << 30;
constexpr size_t BLOCKS = SPAN / 512;

__device__ __forceinline__ size_t scatter(size_t i) { return (i * 40503ull) % BLOCKS; }

__global__ void rw(const uint4* a, const uint4* b, uint4* c, u64* times, u64* probe, u64* span, int w, int writes,
                   size_t base) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t cta = blockIdx.x;
  if (warp == 0) {
    if (lane) return;
    unsigned v = 0;
    size_t at = scatter(base + (BLOCKS / 2) + cta * 977 + 1);
    const u64 t0 = clk();
#pragma unroll 1
    for (int k = 0; k < CHAIN; ++k) {
      const uint4 x = __ldcg(a + at * 32 + (v & 1));
      v = x.x;
      at = scatter(at + 7919 + (v & 1));
    }
    probe[cta] = (clk() - t0) / CHAIN;
    if (v == 0x9e3779b9u) span[0] = v;
    return;
  }
  if (warp > w) return;
  const size_t me = cta * w + (warp - 1);
  uint4 s = {0, 0, 0, 0};
  u64 g0 = 0;
#pragma unroll 1
  for (int r = 0; r < ROUNDS; ++r) {
    if (r == ROUNDS / 2) g0 = gtime();
    const u64 t0 = clk();
    const size_t blk0 = (base + (me * ROUNDS + r) * RUN) % BLOCKS;
    uint4 x[2 * RUN];
#pragma unroll
    for (int j = 0; j < RUN; ++j) {
      x[j] = __ldcg(a + (blk0 + j) * 32 + lane);
      x[RUN + j] = __ldcg(b + (blk0 + j) * 32 + lane);
    }
#pragma unroll
    for (int j = 0; j < 2 * RUN; ++j) { s.x ^= x[j].x; s.y ^= x[j].y; s.z ^= x[j].z; s.w ^= x[j].w; }
    if (writes) {
#pragma unroll
      for (int j = 0; j < RUN; ++j) __stcg(c + (blk0 + j) * 32 + lane, make_uint4(s.x + j, s.y, s.z, s.w));
    } else if (s.x == 0x9e3779b9u && s.y == 1u) {
      span[1] = s.x;
    }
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
  const int grid = 2 * prop.multiProcessorCount;
  uint4 *a, *b, *c; CK(cudaMalloc(&a, SPAN)); CK(cudaMalloc(&b, SPAN)); CK(cudaMalloc(&c, SPAN));
  CK(cudaMemset(a, 0, SPAN)); CK(cudaMemset(b, 0, SPAN)); CK(cudaMemset(c, 0, SPAN));
  u64 *times, *probe, *span;
  CK(cudaMalloc(&times, sizeof(u64) * grid * 8 * ROUNDS));
  CK(cudaMalloc(&probe, sizeof(u64) * grid));
  CK(cudaMalloc(&span, sizeof(u64) * (2 + 2 * grid)));
  Flusher flush;
  size_t base = 0;
  for (int writes = 0; writes < 2; ++writes)
    for (int w : {2, 4, 7}) {
      std::vector<u64> s(2 + 2 * grid, 0);
      for (int i = 0; i < grid; ++i) s[2 + 2 * i] = ~0ull;
      CK(cudaMemcpy(span, s.data(), sizeof(u64) * s.size(), cudaMemcpyHostToDevice));
      flush();
      rw<<<grid, 256>>>(a, b, c, times, probe, span, w, writes, base);
      CK(cudaDeviceSynchronize());
      base += (size_t)grid * w * ROUNDS * RUN + BLOCKS / 8;
      std::vector<u64> t((size_t)grid * w * ROUNDS), p(grid);
      CK(cudaMemcpy(t.data(), times, sizeof(u64) * t.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(p.data(), probe, sizeof(u64) * grid, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(s.data(), span, sizeof(u64) * s.size(), cudaMemcpyDeviceToHost));
      u64 lo = ~0ull, hi = 0;
      for (int i = 0; i < grid; ++i) { lo = std::min(lo, s[2 + 2 * i]); hi = std::max(hi, s[3 + 2 * i]); }
      std::vector<u64> rounds;
      for (size_t m = 0; m < (size_t)grid * w; ++m)
        for (int r = ROUNDS / 2; r < ROUNDS; ++r) rounds.push_back(t[m * ROUNDS + r]);
      std::sort(rounds.begin(), rounds.end());
      std::sort(p.begin(), p.end());
      const double bytes = (double)grid * w * (ROUNDS - ROUNDS / 2) * RUN * 512 * (writes ? 3 : 2);
      printf("rwsweep writes=%d streamers=%d bytes_per_ns=%.1f round_p50=%llu probe_cycles=%llu\n", writes, w,
             bytes / (double)(hi - lo), rounds[rounds.size() / 2], p[grid / 2]);
    }
  return 0;
}
