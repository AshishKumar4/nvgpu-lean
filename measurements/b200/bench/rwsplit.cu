// Where rwsweep.cu's write rounds spend their time: the same streamers (two CTAs an SM of 256 threads, warps 1..W each
// running ROUNDS rounds of eight 512-byte warp loads over two streams, waiting for them, then with writes on four
// 512-byte warp stores), each round's clock read three times: before its loads, once its loads' data is in (their
// XOR folded), and once its stores have issued. Writes 0: none; 1: to a third stream past the L2, as rwsweep.cu's
// (every line new: the L2 fills with dirty lines that later leave for DRAM); 2: to a 2 KB run of the warp's own that
// every round writes again (its lines stay in the L2: stores without DRAM). Each line: the writes, W, and over every
// streamer's second half of rounds the medians of the round, its load phase (first to second read) and its store
// phase (second to third), in cycles; and the DRAM bytes a nanosecond the loads and stores asked for (global timer).
#include "../../h200/bench/common.cuh"

constexpr int ROUNDS = 16, RUN = 4;
constexpr size_t SPAN = 1ull << 30;
constexpr size_t BLOCKS = SPAN / 512;

__global__ void rw(const uint4* a, const uint4* b, uint4* c, uint4* hot, u64* times, u64* span, int w, int writes,
                   size_t base) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t cta = blockIdx.x;
  if (warp == 0 || warp > w) return;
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
    // The loads' data is in once the XOR has it: the clock read waits on it.
    u64 t1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) : "r"(s.x ^ s.y ^ s.z ^ s.w) : "memory");
    if (writes == 1) {
#pragma unroll
      for (int j = 0; j < RUN; ++j) __stcg(c + (blk0 + j) * 32 + lane, make_uint4(s.x + j, s.y, s.z, s.w));
    } else if (writes == 2) {
#pragma unroll
      for (int j = 0; j < RUN; ++j) __stcg(hot + (me * RUN + j) * 32 + lane, make_uint4(s.x + j, s.y, s.z, s.w));
    } else if (s.x == 0x9e3779b9u && s.y == 1u) {
      span[1] = s.x;
    }
    const u64 t2 = clk();
    if (lane == 0) {
      times[3 * (me * ROUNDS + r)] = t2 - t0;
      times[3 * (me * ROUNDS + r) + 1] = t1 - t0;
      times[3 * (me * ROUNDS + r) + 2] = t2 - t1;
    }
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
  uint4 *a, *b, *c, *hot; CK(cudaMalloc(&a, SPAN)); CK(cudaMalloc(&b, SPAN)); CK(cudaMalloc(&c, SPAN));
  CK(cudaMalloc(&hot, (size_t)grid * 7 * RUN * 512));
  CK(cudaMemset(a, 0, SPAN)); CK(cudaMemset(b, 0, SPAN)); CK(cudaMemset(c, 0, SPAN));
  u64 *times, *span;
  CK(cudaMalloc(&times, sizeof(u64) * 3 * grid * 8 * ROUNDS));
  CK(cudaMalloc(&span, sizeof(u64) * (2 + 2 * grid)));
  Flusher flush;
  size_t base = 0;
  for (int writes = 0; writes < 3; ++writes)
    for (int w : {2, 4, 7}) {
      std::vector<u64> s(2 + 2 * grid, 0);
      for (int i = 0; i < grid; ++i) s[2 + 2 * i] = ~0ull;
      CK(cudaMemcpy(span, s.data(), sizeof(u64) * s.size(), cudaMemcpyHostToDevice));
      flush();
      rw<<<grid, 256>>>(a, b, c, hot, times, span, w, writes, base);
      CK(cudaDeviceSynchronize());
      base += (size_t)grid * w * ROUNDS * RUN + BLOCKS / 8;
      std::vector<u64> t((size_t)3 * grid * w * ROUNDS);
      CK(cudaMemcpy(t.data(), times, sizeof(u64) * t.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(s.data(), span, sizeof(u64) * s.size(), cudaMemcpyDeviceToHost));
      u64 lo = ~0ull, hi = 0;
      for (int i = 0; i < grid; ++i) { lo = std::min(lo, s[2 + 2 * i]); hi = std::max(hi, s[3 + 2 * i]); }
      std::vector<u64> part[3];
      for (size_t m = 0; m < (size_t)grid * w; ++m)
        for (int r = ROUNDS / 2; r < ROUNDS; ++r)
          for (int k = 0; k < 3; ++k) part[k].push_back(t[3 * (m * ROUNDS + r) + k]);
      for (auto& v : part) std::sort(v.begin(), v.end());
      const double bytes = (double)grid * w * (ROUNDS - ROUNDS / 2) * RUN * 512 * (writes ? 3 : 2);
      printf("rwsplit writes=%d streamers=%d bytes_per_ns=%.1f round_p50=%llu load_p50=%llu store_p50=%llu\n", writes,
             w, bytes / (double)(hi - lo), part[0][part[0].size() / 2], part[1][part[1].size() / 2],
             part[2][part[2].size() / 2]);
    }
  return 0;
}
