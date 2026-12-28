// The accelerated mode's device runtime: what a lifted kernel (tools/lift/lift.py) calls, each a
// transcription of the simulator's definition so the results are the simulator's bit for bit.
//
// - The tensor cores' datapath on words (NV.Num.TensorModel's `Datapath`, NV/Num/Tensor.lean) and
//   warpgroup MMAs on it (NV.Async.Wgmma: descriptors, swizzle, the accumulator fragment; the
//   Hopper bf16/f16 → f32 model), in tiles of 16 output rows (the work pool, below).
// - TMA tiled copies (NV.Async.Tma: `TensorMap.tile`); tensor maps in the simulator's encoding
//   (NV.Async.TensorMap.encode), from the parameter block or global memory.
// - The work pool: one instruction's work (an MMA's output tiles, a copy's rows) spread over the
//   issuing warp and helper CTAs, which run on the SMs the launch leaves idle.
// - mbarriers in the simulator's word (NV.Async.MBarrierWord), by atomic read-modify-writes.
// - A CTA's shared memory is a window of device global memory (`Ctx`), so a Hopper CTA's 227 KB
//   fit on any GPU and cluster peers' windows are plain addresses.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// The launch's threads per CTA: lift.py --threads, from the launch the kernel is lifted for.
#ifndef LIFT_THREADS
#error "LIFT_THREADS: the launch's threads per CTA (lift.py --threads)"
#endif
// The jobs the kernel publishes (lift.py from the forms it lifted), and so the tasks the helper CTAs'
// `serve` and an issuer's `runJob` compile: LIFT_JOBS_MMA 1 for wgmma's dense tasks, 2 for tcgen05's
// too (sparse, block-scaled, sub-byte); LIFT_JOBS_COPY for TMA and bulk copies. Unset: all of them.
// The task bodies are two thirds of a kernel's code otherwise, and of ptxas's time.
#ifndef LIFT_JOBS_MMA
#define LIFT_JOBS_MMA 2
#endif
#ifndef LIFT_JOBS_COPY
#define LIFT_JOBS_COPY 1
#endif
#define LIFT_WARPS ((LIFT_THREADS + 31) / 32)

namespace lift {

constexpr uint32_t TRACE_WORDS = 3;

struct Ctx {
  uint8_t* sharedAll;      // every CTA's shared window, `sharedBytes` apart
  uint8_t* shared;         // this CTA's
  uint64_t sharedBytes;
  const uint8_t* const0;   // constant bank 0 (device copy)
  int64_t globalDelta;     // device address = simulator address + globalDelta
  uint64_t hiBase;         // from here on (the emulated device's module data), + hiDelta instead
  int64_t hiDelta;
  uint32_t paramBase, paramBytes;
  // The parameter block's address in device memory (`Core.paramAddrOf`), and the bytes from it that
  // read the block: its own and the 128 past it, zero (`Core.stageGlobal`). A kernel that takes a
  // `__grid_constant__` parameter's address (a tensor map's) reads the parameter there.
  uint64_t paramAddr, paramSpan;
  uint32_t clusterRank, clusterBase;  // this CTA's rank, and the linear index of rank 0
  uint32_t clusterSize;
  uint32_t cx, cy, cz;     // the cluster's shape
  uint32_t gx, gy;         // the grid's x and y, for a peer's linear index
  unsigned long long* clusterBars;  // per cluster: `ClusterBar` (main.cu sets each to its live warps)
  uint8_t* tmemAll;        // every CTA's tensor memory (`NV.Async.Tcgen05`), TMEM_BYTES apart
  uint8_t* tmem;           // this CTA's
  uint32_t* fault;         // set nonzero on behaviour the model faults on
  // The work pool (`Pool`): the launch's CTAs, then its helper CTAs; this CTA's index in the grid.
  uint32_t ctas, helpers, cta;
  // The launch's first block's place in the grid's order (`ctaOf`): main.cu runs a clustered grid the GPU
  // cannot hold at once as launches of whole clusters, one after another (0: the grid in one launch).
  uint32_t ctaBase;
  // The first CTA whose shared window (and tensor memory) is the first of `sharedAll` (`tmemAll`): main.cu runs a grid
  // whose windows pass its budget as launches that share them, each launch's CTAs from here (0: every CTA its own).
  uint32_t windowBase;
  struct Pool* pool;
  struct Slot* slots;      // one per lifted warp (`cta * LIFT_WARPS + warp`), with helpers or `selfHelp`
  uint32_t selfHelp;       // no helpers: a warp's copy jobs shared with its CTA's waiting warps (`helpCta`)
  uint32_t* acc;           // per slot, a warpgroup MMA's 16 x 256 accumulator words for its helpers
  unsigned long long* ring;  // published jobs, `ringSize` positions
  uint32_t ringSize;
  uint32_t* stage;         // this warp's (the issuer's) stage in shared memory (`STAGE_WORDS`)
  // NVGPU_LEAN_ACCEL_TRACE: per warp of the launch, in host memory the harness reads while the kernel
  // runs (null: none kept), `TRACE_WORDS` words: the pc of the last branch target it reached, and of the
  // last mbarrier wait it polled unfinished, the parity it waited for and the barrier's byte offset in
  // `sharedAll`.
  volatile uint32_t* trace;
  // Under the trace, the global memory a launch may reach (`[gLo, gHi)`, the module's `[hiBase, hiEnd)`):
  // an address outside it counted and its first kept in `bad` (count, address, the warp's trace index), and
  // the access sent to `scratch` (64 KB) instead of faulting the host's GPU.
  uint64_t gLo, gHi, hiEnd;
  unsigned long long* bad;
  uint8_t* scratch;
};

__device__ __forceinline__ uint64_t U64(uint32_t lo, uint32_t hi) { return (uint64_t)lo | ((uint64_t)hi << 32); }
__device__ __forceinline__ uint32_t ld32c(const Ctx& x, uint32_t off) { return *(const uint32_t*)(x.const0 + off); }
// A word of a kernel's own constant bank of `n` words, which the launch's constant block holds from
// `at` (`NV.Launch.bankLayout`; `Sem.resolveBanks`: misaligned or past the end reads 0).
#define CBANK(at, n, off) (((off) % 4u == 0u && (off) / 4u < (n)) ? C32((at) + (off)) : 0u)
__device__ __forceinline__ uint8_t* gptr(const Ctx& x, uint64_t a) {
  if (a - x.paramAddr < x.paramSpan) return (uint8_t*)(x.const0 + x.paramBase + (a - x.paramAddr));
  if (x.trace && !(a - x.gLo < x.gHi - x.gLo || a - x.hiBase < x.hiEnd - x.hiBase)) {
    if (atomicAdd(&x.bad[0], 1ull) == 0) {
      x.bad[1] = a;
      x.bad[2] = (unsigned long long)blockIdx.x << 32 | (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) / 32;
    }
    return x.scratch + (a & 0x7fffu);
  }
  return (uint8_t*)(a + (uint64_t)(a >= x.hiBase ? x.hiDelta : x.globalDelta));
}

// The grid's CTA (its linear index) that block `i` of the grid's order runs: a clustered grid's CTAs
// cluster by cluster, each cluster's by rank, so a run of whole clusters is a range of blocks; else the
// grid's own linear order. Clusters tile the grid (its sides are multiples of theirs).
__device__ __forceinline__ uint32_t ctaOf(const Ctx& x, uint32_t i) {
  if (x.clusterSize == 1) return i;
  const uint32_t c = i / x.clusterSize, rank = i % x.clusterSize, ncx = x.gx / x.cx, ncy = x.gy / x.cy;
  const uint32_t px = c % ncx * x.cx + rank % x.cx, py = c / ncx % ncy * x.cy + rank / x.cx % x.cy,
                 pz = c / (ncx * ncy) * x.cz + rank / (x.cx * x.cy);
  return px + x.gx * (py + x.gy * pz);
}

// The linear index of the CTA of cluster rank `rank`.
__device__ __forceinline__ uint64_t peerCta(const Ctx& x, uint32_t rank) {
  uint32_t bx = x.clusterBase % x.gx, by = (x.clusterBase / x.gx) % x.gy, bz = x.clusterBase / (x.gx * x.gy);
  uint32_t px = bx + rank % x.cx, py = by + (rank / x.cx) % x.cy, pz = bz + rank / (x.cx * x.cy);
  return px + (uint64_t)x.gx * (py + (uint64_t)x.gy * pz);
}

// `Exec.sharedAt`: a shared address `(rank << 24) | offset`: this CTA's window when the rank is
// its own, else the cluster peer's.
__device__ __forceinline__ uint8_t* sharedAt(const Ctx& x, uint32_t a) {
  uint32_t rank = a >> 24, off = a & 0xffffffu;
  if (rank == x.clusterRank) return x.shared + off;
  // The peer's CTA: rank 0's coordinates plus the rank's (x fastest, as the cluster rank counts).
  return x.sharedAll + (peerCta(x, rank) - x.windowBase) * x.sharedBytes + off;
}

// A load of `bytes` (1, 2 or 4) from the CTA's shared windows: through the SM's L1 when only the
// CTA's own warps write them (no helper CTAs, no cluster peers), else from the L2 (`__ldcg`),
// where another SM's writes are.
__device__ __forceinline__ uint32_t shLoad(const Ctx& x, const uint8_t* p, uint32_t bytes) {
  if (x.helpers == 0 && x.clusterSize == 1) {
    uint32_t v;
    if (bytes == 4) asm volatile("ld.relaxed.cta.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    else if (bytes == 2) { unsigned short h; asm volatile("ld.relaxed.cta.global.u16 %0, [%1];" : "=h"(h) : "l"(p) : "memory"); v = h; }
    else { unsigned short h; asm volatile("ld.relaxed.cta.global.u8 %0, [%1];" : "=h"(h) : "l"(p) : "memory"); v = h & 0xffu; }
    return v;
  }
  return bytes == 4 ? __ldcg((const unsigned*)p) : bytes == 2 ? (uint32_t)__ldcg((const unsigned short*)p) : (uint32_t)__ldcg(p);
}

// Tensor memory (`NV.Async.Tcgen05`): 128 lanes of 512 four-byte columns, then the column
// allocator's word. The simulator's is per SM, shared by its CTAs (its allocator keeps them
// apart); here each CTA has its own, so columns a CTA allocates may differ from the simulator's
// where CTAs shared an SM, which no output depends on unless the kernel writes its column.
constexpr uint64_t TMEM_BYTES = 4ull * 128 * 512 + 256;
constexpr uint32_t TMEM_ALLOC = 4u * 128 * 512;
// The bits of that word that stand for columns, 32 each (`Space.tmemGranules`).
constexpr uint32_t TMEM_GRANULES = 16;
__device__ __forceinline__ uint32_t tmemByte(uint32_t lane, uint32_t col) { return 4u * (512u * lane + col); }
// A `.tmem` byte: this CTA's below 2^24, the cluster CTA of rank `(b >> 24) - 1`'s above
// (`Tcgen05.peerByte`).
__device__ __forceinline__ uint8_t* tmemAt(const Ctx& x, uint32_t b) {
  if (b < (1u << 24)) return x.tmem + b;
  return x.tmemAll + (peerCta(x, (b >> 24) - 1) - x.windowBase) * TMEM_BYTES + (b & 0xffffffu);
}

// The cluster barrier (`UCGABAR_ARV`/`UCGABAR_WAIT`, the engine's `clusterBars`): per cluster, one
// word of arrived warps (bits 0-19), live warps (20-39) and the phase (40-63). A warp arrives once;
// the phase completes when the arrived reach the live (a warp's exit takes it out of the live, and out
// of the arrived when it arrived in the phase still open, `arrivedIn`: an exited warp counts as arrived,
// once; counted twice, the phase completed one warp early and a warp arriving late waited a phase
// that never completes, cuBLASLt's block-scaled 2-CTA kernel's epilogue warps).
__device__ inline uint32_t clusterStep(unsigned long long* w, bool arrive, uint32_t arrivedIn = 0xffffffffu) {
  unsigned long long old = *(volatile unsigned long long*)w, assumed, nw;
  do {
    assumed = old;
    uint64_t arrived = assumed & 0xfffffull, live = (assumed >> 20) & 0xfffffull, phase = assumed >> 40;
    if (arrive) arrived += 1;
    else {
      live -= 1;
      if ((uint32_t)phase == arrivedIn && arrived > 0) arrived -= 1;
    }
    if (arrived > 0 && arrived >= live) { arrived = 0; phase += 1; }
    nw = arrived | (live << 20) | (phase << 40);
    old = atomicCAS(w, assumed, nw);
  } while (old != assumed);
  return (uint32_t)(assumed >> 40);
}

__device__ __forceinline__ unsigned long long* clusterBar(const Ctx& x) {
  uint32_t bx = x.clusterBase % x.gx, by = (x.clusterBase / x.gx) % x.gy, bz = x.clusterBase / (x.gx * x.gy);
  uint32_t ngx = x.gx / x.cx, ngy = x.gy / x.cy;
  return x.clusterBars + (bx / x.cx + ngx * (by / x.cy + ngy * (bz / x.cz)));
}

// `UCGABAR_ARV`: release, then the warp's arrival (its lowest live lane's); returns the phase it
// arrived in, to every live lane. The live lanes `live` arrive together, once: `UCGABAR_ARV` is a
// warp-wide instruction, and lanes that reached it apart would each arrive.
__device__ inline uint32_t clusterArrive(const Ctx& x, uint32_t live) {
  __syncwarp(live);
  __threadfence();
  uint32_t ph = 0;
  if (threadIdx.x % 32 == __ffs(live) - 1) ph = clusterStep(clusterBar(x), true);
  return __shfl_sync(live, ph, __ffs(live) - 1);
}

// `UCGABAR_WAIT`: until the phase arrived in has completed, then acquire.
__device__ inline void clusterWait(const Ctx& x, uint32_t phase) {
  while ((uint32_t)(*(volatile unsigned long long*)clusterBar(x) >> 40) == phase) {}
  __threadfence();
}

// A warp's exit: out of its cluster's live warps (`arrivedIn`: the phase it last arrived in, if any).
__device__ inline void clusterExit(const Ctx& x, uint32_t arrivedIn) {
  if (x.clusterSize > 1) clusterStep(clusterBar(x), false, arrivedIn);
}

// ---------------------------------------------------------------------------------------------
// Integer helpers (NV/SASS/Exec.lean, Sem.lean).

__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c, uint32_t lut) {
  uint32_t r = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if ((lut >> k) & 1u) r |= ((k & 4) ? a : ~a) & ((k & 2) ? b : ~b) & ((k & 1) ? c : ~c);
  return r;
}

__device__ __forceinline__ uint32_t shf(bool left, bool sgn, bool wide, bool wrap, bool hiWord, uint32_t lo, uint32_t hi,
                                        uint32_t s) {
  uint64_t x = U64(lo, hi);
  uint64_t bits = wide ? 64 : 32;
  uint64_t n = wrap ? ((uint64_t)s & (bits - 1)) : (uint64_t)s < bits ? (uint64_t)s : bits;
  uint64_t r;
  if (left) r = n >= 64 ? 0 : x << n;
  else if (sgn) r = (uint64_t)((int64_t)x >> (n < 63 ? n : 63));
  else r = n >= 64 ? 0 : x >> n;
  return hiWord ? (uint32_t)(r >> 32) : (uint32_t)r;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint64_t x = U64(a, b);
  uint32_t r = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t s = (sel >> (4 * k)) & 0xfu;
    uint32_t byte = (uint32_t)((x >> (8 * (s & 7u))) & 0xffu);
    if (s & 8u) byte = (byte & 0x80u) ? 0xffu : 0u;
    r |= byte << (8 * k);
  }
  return r;
}

// `cvt.rzi.u32.f32` (F2I.U32.TRUNC.NTZ): toward zero, clamped, NaN to 0.
__device__ __forceinline__ uint32_t f2u32_trunc(float f) { return __float2uint_rz(f); }

// ---------------------------------------------------------------------------------------------
// Binary32 with subnormals flushed (the `.FTZ` forms, NV.Num's `ftz`: inputs flushed, the result
// rounded with subnormals and then flushed). The lifted kernel is compiled with -ftz=false, so the
// `_rn` intrinsics round as IEEE does.

__device__ __forceinline__ uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

// Packed pairs as their CUDA types and back.
__device__ __forceinline__ __half2 u2h(uint32_t x) { return *reinterpret_cast<__half2*>(&x); }
__device__ __forceinline__ __nv_bfloat162 u2bf(uint32_t x) { return *reinterpret_cast<__nv_bfloat162*>(&x); }
__device__ __forceinline__ uint32_t h2u(__half2 x) { return *reinterpret_cast<uint32_t*>(&x); }
__device__ __forceinline__ uint32_t bf2u(__nv_bfloat162 x) { return *reinterpret_cast<uint32_t*>(&x); }

// An integer to bfloat16 (`I2F.BF16`, `Num.ofInt`), rounded once: `mode` 0 nearest even, 1 toward
// zero, 2 down, 3 up.
__device__ inline uint32_t i2bf16(uint64_t mag, bool neg, int mode) {
  if (mag == 0) return 0;
  const int msb = 63 - __clzll((long long)mag);
  uint64_t kept = mag;
  int e = msb;
  if (msb > 7) {
    const int sh = msb - 7;
    kept = mag >> sh;
    const uint64_t rem = mag & ((1ull << sh) - 1), half = 1ull << (sh - 1);
    const bool up = mode == 0 ? (rem > half || (rem == half && (kept & 1))) : mode == 1 ? false
                  : (mode == 3) != neg ? rem != 0 : false;
    if (up && ++kept == 256) { kept = 128; e += 1; }
  } else {
    kept = mag << (7 - msb);
  }
  return (neg ? 0x8000u : 0u) | (uint32_t)(e + 127) << 7 | (uint32_t)(kept & 0x7f);
}

__device__ __forceinline__ uint32_t flush32(uint32_t x) { return (x & 0x7f800000u) == 0 ? (x & 0x80000000u) : x; }
__device__ __forceinline__ float fl(uint32_t x) { return __uint_as_float(x); }
__device__ __forceinline__ uint32_t fadd32(bool ftz, uint32_t a, uint32_t b) {
  if (!ftz) return __float_as_uint(__fadd_rn(fl(a), fl(b)));
  return flush32(__float_as_uint(__fadd_rn(fl(flush32(a)), fl(flush32(b)))));
}
__device__ __forceinline__ uint32_t fmul32(bool ftz, uint32_t a, uint32_t b) {
  if (!ftz) return __float_as_uint(__fmul_rn(fl(a), fl(b)));
  return flush32(__float_as_uint(__fmul_rn(fl(flush32(a)), fl(flush32(b)))));
}
__device__ __forceinline__ uint32_t ffma32(bool ftz, uint32_t a, uint32_t b, uint32_t c) {
  if (!ftz) return __float_as_uint(__fmaf_rn(fl(a), fl(b), fl(c)));
  return flush32(__float_as_uint(__fmaf_rn(fl(flush32(a)), fl(flush32(b)), fl(flush32(c)))));
}

// ---------------------------------------------------------------------------------------------
// The special-function unit (NV.Num.MufuWord, NV.Num.Mufu): Carleton's interpolation with the
// tables of NV/Num/MufuTables.lean (mufu_tables.cuh, generated from it by lift.py).

#include "mufu_tables.cuh"

// Whether this GPU's own MUFU gives the model's results: on the A100 (sm_80) and the GH200 (sm_90)
// EX2, RCP, RSQ, SQRT and LG2 agree with the functions below on all 2^32 inputs (NaNs by class;
// the model's NaN is 0x7fffffff, to which a native result is canonicalised). `LIFT_SOFT_MUFU`
// keeps them in software.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900) && !defined(LIFT_SOFT_MUFU)
#define LIFT_NATIVE_MUFU(op, x)                                                         \
  {                                                                                     \
    uint32_t r_;                                                                        \
    asm(op ".approx.ftz.f32 %0, %1;" : "=r"(r_) : "r"(x));                              \
    return isNaN32(r_) ? 0x7fffffffu : r_;                                              \
  }
#else
#define LIFT_NATIVE_MUFU(op, x)
#endif

__device__ __forceinline__ uint64_t mufuSquare(uint64_t w) {
  uint64_t diag = 0;
  for (int i = 0; i < 16; ++i) if ((w >> i) & 1) diag += 1ull << (2 * i);
  const uint64_t m19 = 0x7ffff;
  uint64_t err = diag & m19;
  for (int i = 0; i < 9; ++i)
    if ((w >> i) & 1) {
      uint64_t row = (w << (i + 1)) & 0xffffffffull;
      err += (row - (row & ((1ull << (2 * i + 2)) - 1))) & m19;
    }
  uint64_t sq = w * w;
  return err <= sq ? sq - err : 0;
}

struct MufuPoly { const uint32_t (*t)[3]; int a0, a1; bool neg1, neg2; int weight; uint64_t bias; };

__device__ __forceinline__ uint64_t mufuEval(const MufuPoly& p, int index, uint64_t xl, uint64_t sq) {
  uint64_t c0 = p.t[index][0], c1 = p.t[index][1], c2 = p.t[index][2];
  uint64_t t1 = p.a1 < 64 ? (c1 * xl) << p.a1 : 0;
  uint64_t t2 = c2 * sq;
  uint64_t s = (p.a0 < 64 ? c0 << p.a0 : 0) + (p.neg1 ? 0 - t1 : t1) + (p.neg2 ? 0 - t2 : t2);
  return s + (p.bias >> (64 - p.weight + 23));
}
__device__ __forceinline__ uint32_t mufuFrac(const MufuPoly& p, uint64_t sum) {
  return (uint32_t)((sum >> (p.weight - 23)) & 0x7fffff);
}

#define MUFU_EX2 MufuPoly{kEx2, 32, 19, false, false, 57, 0x6fc4000000000000ull}
#define MUFU_LG2 MufuPoly{kLg2, 30, 18, false, true, 56, 0x868b000000000000ull}
#define MUFU_RCP MufuPoly{kRcp, 30, 17, true, false, 56, 0x67e7000000000000ull}
#define MUFU_RSQ MufuPoly{kRsqrt, 31, 17, true, false, 57, 0x7fff800000000000ull}
#define MUFU_SQRT MufuPoly{kSqrt, 33, 18, false, true, 58, 0x7fff800000000000ull}

// `x · 2^k` for a normal `x`, rounded to nearest with subnormals, then flushed (MufuWord.ldexp):
// exact in binary64, one rounding to binary32.
__device__ __forceinline__ uint32_t mufuLdexp(uint32_t x, int k) {
  int ef = (x >> 23) & 0xff;
  double m = (double)((x & 0x7fffff) | 0x800000);
  double v = ldexp(m, ef - 150 + k);
  uint32_t r = __float_as_uint(__double2float_rn(v));
  return flush32(r) | (x & 0x80000000u);
}

__device__ __forceinline__ bool isNaN32(uint32_t x) { return (x & 0x7fffffffu) > 0x7f800000u; }

// `MUFU.EX2` (MufuWord.ex2).
__device__ inline uint32_t mufuEx2(uint32_t x) {
  LIFT_NATIVE_MUFU("ex2", x)
  bool neg = x >> 31;
  uint32_t ef = (x >> 23) & 0xff;
  if (isNaN32(x)) return 0x7fffffffu;
  if (ef == 0xff) return neg ? 0u : 0x7f800000u;
  if (ef == 0) return 0x3f800000u;
  if (ef >= 150) return neg ? 0u : 0x7f800000u;
  uint64_t m = (x & 0x7fffff) | 0x800000;
  uint64_t k = 150 - ef;
  uint64_t ip, fp;
  if (k < 24) { ip = m >> k; fp = m & ((1ull << k) - 1); } else { ip = 0; fp = m; }
  uint64_t xb = k <= 23 ? fp << (23 - k) : (k < 47 ? fp >> (k - 23) : 0);
  int64_t i;
  if (neg && xb != 0) { xb = 0xffffffffull - xb; i = -(int64_t)ip - 1; } else { i = neg ? -(int64_t)ip : (int64_t)ip; }
  xb &= 0x7fffff;
  const MufuPoly P = MUFU_EX2;
  uint64_t xl = xb & 0x1ffff;
  uint64_t sum = mufuEval(P, (int)(xb >> 17), xl, mufuSquare(xl));
  uint32_t scale = i > 127 ? 0x7f800000u : (i < -126 ? 0u : (uint32_t)(i + 127) << 23);
  return fmul32(true, scale, 0x3f800000u | mufuFrac(P, sum));
}

// `MUFU.EX2.F16` / `.F16x2`'s binary16 (Approx.ex2 .f16, inputs and results unflushed): 2^x correctly
// rounded, through binary64's exp2, whose error (an ulp of binary64) could round otherwise only for an
// input that close to a binary16 midpoint (none of the 65 536 is: the lift row's ex2h runs every one).
__device__ inline uint32_t mufuEx2F16(uint32_t h) {
  h &= 0xffffu;
  if ((h & 0x7fffu) > 0x7c00u) return 0x7fffu;          // NaN: the canonical one
  if ((h & 0x7fffu) == 0x7c00u) return h >> 15 ? 0u : 0x7c00u;
  if ((h & 0x7fffu) == 0) return 0x3c00u;
  const double x = (double)__half2float(__ushort_as_half((unsigned short)h));
  return __half_as_ushort(__double2half(exp2(x)));
}

// Both halves of a packed pair, high and low (`MUFU.EX2.F16`, `.F16x2`).
__device__ inline uint32_t mufuEx2H2(uint32_t x) {
  return (mufuEx2F16(x >> 16) << 16) | mufuEx2F16(x & 0xffffu);
}

// `MUFU.TANH` (Approx.tanh): binary32 tanh correctly rounded, through binary64's tanh, whose error
// (an ulp of binary64) can round otherwise only for an input that close to a binary32 midpoint.
__device__ inline uint32_t mufuTanh(uint32_t x) {
  if (isNaN32(x)) return 0x7fffffffu;
  return __float_as_uint(__double2float_rn(tanh((double)__uint_as_float(x))));
}

// `MUFU.RCP` (MufuWord.rcp).
__device__ inline uint32_t mufuRcp(uint32_t x) {
  LIFT_NATIVE_MUFU("rcp", x)
  x = flush32(x);
  bool neg = x >> 31;
  uint32_t ef = (x >> 23) & 0xff;
  if (isNaN32(x)) return 0x7fffffffu;
  if (ef == 0xff) return neg ? 0x80000000u : 0u;
  if (ef == 0) return neg ? 0xff800000u : 0x7f800000u;
  const MufuPoly P = MUFU_RCP;
  uint64_t xl = x & 0xffff;
  uint64_t sum = mufuEval(P, (int)((x >> 16) & 0x7f), xl, mufuSquare(2 * xl) / 4);
  uint32_t re = 127;
  if ((sum >> 56) == 0) { re = 126; sum = 2 * sum; }
  return mufuLdexp((neg ? 0x80000000u : 0u) | (re << 23) | mufuFrac(P, sum), 127 - (int)ef);
}

// `MUFU.RCP64H` (`NV.Num.Approx.rcp f64Hi`): the reciprocal of a binary64's high word (sign, exponent,
// 20 fraction bits; the low word taken as zero), correctly rounded to that word, nearest even,
// subnormals flushed in and out; a NaN gives the canonical 0x7fffffff. The quotient 2^43 / m of the
// significand m in [2^20, 2^21) has 23 bits (24 at m = 2^20, the exact power), the last two and the
// remainder the guard and sticky bits; no result overflows (1/x <= 2^1022) and none rounds up out of
// the subnormal range, so a biased exponent below 1 is a flushed zero.
__device__ inline uint32_t mufuRcp64h(uint32_t h) {
  uint32_t s = h & 0x80000000u, e = (h >> 20) & 0x7ffu;
  if (e == 0x7ffu) return (h & 0xfffffu) ? 0x7fffffffu : s;
  if (e == 0u) return s | 0x7ff00000u;
  uint64_t m = (1ull << 20) | (h & 0xfffffu);
  uint64_t q = (1ull << 43) / m, rem = (1ull << 43) % m, r;
  int re;
  if (q >> 23) {
    r = 1ull << 20;
    re = 2046 - (int)e;
  } else {
    r = q >> 2;
    re = 2045 - (int)e;
    if (((q >> 1) & 1u) && ((q & 1u) || rem || (r & 1u))) r++;
    if (r >> 21) { r >>= 1; re++; }
  }
  if (re <= 0) return s;
  return s | ((uint32_t)re << 20) | (uint32_t)(r & 0xfffffu);
}

// `MUFU.RSQ64H` (`NV.Num.Approx.rsqrt f64Hi`): the reciprocal square root of a binary64's high word
// (the low word taken as zero), correctly rounded to that word, nearest even, subnormal inputs
// flushed. A NaN gives the canonical 0x7fffffff; +inf +0; a zero the infinity of its sign; any
// other negative a NaN. With m the 21-bit significand and e its exponent made even (m doubled when
// odd), 1/sqrt(m 2^e) = q 2^(-35 - e/2) for q = isqrt(2^70 / m), of 25 or 26 bits, rounded to 21 with
// the bits below and whether q*q*m misses 2^70 exactly as sticky. No result over- or underflows.
__device__ inline uint32_t mufuRsq64h(uint32_t h) {
  const uint32_t s = h & 0x80000000u, e = (h >> 20) & 0x7ffu, f = h & 0xfffffu;
  if (e == 0x7ffu) return f ? 0x7fffffffu : (s ? 0x7fffffffu : 0u);
  if (e == 0u) return s | 0x7ff00000u;
  if (s) return 0x7fffffffu;
  uint64_t m = (1ull << 20) | f;
  int ex = (int)e - 1043;
  if (ex & 1) { m <<= 1; ex -= 1; }
  // 2^70 = m quo + rem in 64-bit steps: 2^62 = m q1 + r1, then 2^8 r1 = m q2 + rem.
  const uint64_t q1 = (1ull << 62) / m, r1 = (1ull << 62) % m;
  const uint64_t quo = (q1 << 8) + ((r1 << 8) / m), rem = (r1 << 8) % m;
  uint64_t q = (uint64_t)sqrt((double)quo);
  while (q * q > quo) q--;
  while ((q + 1) * (q + 1) <= quo) q++;
  // q*q*m is 2^70 exactly when q*q is quo and the division left nothing.
  const bool sticky = !(q * q == quo && rem == 0);
  int bits = 64 - __clzll(q);
  const int sh = bits - 21;
  uint64_t r = q >> sh;
  const uint64_t rest = q & ((1ull << sh) - 1);
  const uint64_t half = 1ull << (sh - 1);
  if (rest > half || (rest == half && (sticky || (r & 1u)))) r++;
  if (r >> 21) { r >>= 1; bits++; }
  // The value is r 2^(sh - 35 - ex/2), r of 21 bits: its exponent sh + 20 - 35 - ex/2, biased by 1023.
  const int be = (bits - 21) + 20 - 35 - ex / 2 + 1023;
  return ((uint32_t)be << 20) | (uint32_t)(r & 0xfffffu);
}

// `MUFU.RSQ` (MufuWord.rsqrt).
__device__ inline uint32_t mufuRsq(uint32_t x) {
  LIFT_NATIVE_MUFU("rsqrt", x)
  x = flush32(x);
  bool neg = x >> 31;
  uint32_t ef = (x >> 23) & 0xff;
  if (isNaN32(x)) return 0x7fffffffu;
  if (ef == 0xff) return neg ? 0x7fffffffu : 0u;
  if (ef == 0) return neg ? 0xff800000u : 0x7f800000u;
  if (neg) return 0x7fffffffu;
  int l = (int)ef - 127;
  uint32_t fr = x & 0x7fffff;
  if (l % 2 == 0 && fr == 0) return mufuLdexp(0x3f800000u, -(l / 2));
  int index = fr >> 17;
  uint64_t xl = fr & 0x1ffff;
  if (l % 2 != 0) { index += 64; l -= 1; }
  const MufuPoly P = MUFU_RSQ;
  uint64_t sum = 2 * mufuEval(P, index, xl, mufuSquare(xl));
  return mufuLdexp((126u << 23) | mufuFrac(P, sum), -(l / 2));
}

// `MUFU.SQRT` (Mufu.sqrt on a flushed input).
__device__ inline uint32_t mufuSqrt(uint32_t x) {
  LIFT_NATIVE_MUFU("sqrt", x)
  x = flush32(x);
  bool neg = x >> 31;
  uint32_t ef = (x >> 23) & 0xff;
  if (isNaN32(x)) return 0x7fffffffu;
  if (ef == 0xff) return neg ? 0x7fffffffu : 0x7f800000u;
  if ((x & 0x7fffffffu) == 0) return x;
  if (neg) return 0x7fffffffu;
  int l = (int)ef - 127;
  uint32_t fr = x & 0x7fffff;
  int index = fr >> 17;
  uint64_t xl = fr & 0x1ffff;
  if (l & 1) { index += 64; l -= 1; }
  const MufuPoly P = MUFU_SQRT;
  uint64_t sum = mufuEval(P, index, xl, mufuSquare(xl));
  return mufuLdexp(0x3f800000u | mufuFrac(P, sum), l / 2);
}

// `MUFU.LG2` (Mufu.lg2 on a flushed input).
__device__ inline uint32_t mufuLg2(uint32_t x) {
  LIFT_NATIVE_MUFU("lg2", x)
  x = flush32(x);
  bool neg = x >> 31;
  uint32_t ef = (x >> 23) & 0xff;
  if (isNaN32(x)) return 0x7fffffffu;
  if (ef == 0xff) return neg ? 0x7fffffffu : 0x7f800000u;
  if (ef == 0) return 0xff800000u;
  if (neg) return 0x7fffffffu;
  if (x == 0x3f800000u) return 0u;
  const MufuPoly P = MUFU_LG2;
  uint32_t fr = x & 0x7fffff;
  uint64_t xl = fr & 0x1ffff;
  __int128 sum = (__int128)mufuEval(P, (int)(fr >> 17), xl, mufuSquare(xl)) + (__int128)((int)ef - 127) * ((__int128)1 << 56);
  unsigned __int128 v = sum < 0 ? (unsigned __int128)(-sum) : (unsigned __int128)sum;
  v = v >> 20 << 20;
  int re = 127;
  for (int it = 0; it < 64; ++it) {
    if ((v >> 56) == 0 && v != 0) { re -= 1; v = 2 * v; }
    else if ((v >> 57) != 0) { re += 1; v = v / 2; }
    else break;
  }
  bool small = (x & 0x7fffffffu) < 0x3f800000u;
  return (small ? 0x80000000u : 0u) | ((uint32_t)re << 23) | mufuFrac(P, (uint64_t)v);
}

// ---------------------------------------------------------------------------------------------
// The tensor-core datapath (NV.Num.TensorModel.Datapath), for operands of up to 11 fraction bits.

struct Codec { uint64_t pad, man, ex, bias; bool sign, ieee, nanOnly, sub; };

__device__ __forceinline__ Codec codecIeee(int exp, int man) {
  Codec c; c.pad = 0; c.man = man; c.ex = exp; c.bias = (1u << (exp - 1)) - 1;
  c.sign = true; c.ieee = true; c.nanOnly = false; c.sub = true; return c;
}

// `Codec.encode`: significand in bits 0-11, units exponent + 512 in 12-21, sign in 22, class in
// 23-24 (1 infinity, 2 NaN, 3 zero).
__device__ __forceinline__ uint32_t encode(const Codec& c, uint32_t x) {
  uint64_t w = (uint64_t)x >> c.pad;
  uint64_t frac = w & ((1ull << c.man) - 1);
  uint64_t ef = (w >> c.man) & ((1ull << c.ex) - 1);
  uint32_t sign = (c.sign && ((w >> (c.man + c.ex)) & 1)) ? 0x400000u : 0u;
  bool top = ef == (1ull << c.ex) - 1;
  if (top && c.ieee) return frac == 0 ? (0x800000u | sign) : 0x1000000u;
  if (top && c.nanOnly && frac == (1ull << c.man) - 1) return 0x1000000u;
  if (ef == 0 && c.sub) {
    if (frac == 0) return 0x1800000u | sign;
    return sign | ((uint32_t)(513 - c.bias) << 12) | (uint32_t)frac;
  }
  return sign | ((uint32_t)(ef + 512 - c.bias) << 12) | (uint32_t)(frac | (1ull << c.man));
}

// A codec whose element sits above `pad` ignored low bits (TF32 in a binary32 word: 13).
__device__ __forceinline__ Codec codecPad(int exp, int man, int pad) {
  Codec c = codecIeee(exp, man); c.pad = pad; return c;
}

struct Datapath {
  bool shl; uint64_t sh; int64_t alignFrac, minAlignExp; bool rn;
  uint64_t cMan, cExp, cPad; int64_t cBias, cQMin; uint64_t cExpMax;
  uint64_t oMan, oPad; int64_t oQMin; uint64_t signBit, nan;
};

// `TensorModel.prepare` with an IEEE binary32 accumulator (`outF = f32`).
__device__ __forceinline__ Datapath prepareF32(int alignFrac, int minAlignExp, int outFrac, bool rn, int aMan, int bMan) {
  Datapath d;
  int sl = alignFrac - aMan - bMan;
  d.shl = sl >= 0; d.sh = sl >= 0 ? sl : -sl;
  d.alignFrac = alignFrac; d.minAlignExp = minAlignExp; d.rn = rn;
  d.cMan = 23; d.cExp = 8; d.cPad = 0; d.cBias = 127; d.cQMin = 1 - 127 - 23; d.cExpMax = 255;
  d.oMan = outFrac; d.oPad = 23 - outFrac; d.oQMin = 1 - 127 - outFrac;
  d.signBit = 1ull << 31; d.nan = 0x7fffffffull;
  return d;
}

__device__ __forceinline__ uint32_t expSum(uint32_t x, uint32_t y) { return ((x >> 12) & 0x3ffu) + ((y >> 12) & 0x3ffu); }
__device__ __forceinline__ int64_t log2Word(uint64_t x) { return 63 - __clzll((long long)x); }

// `Datapath.round`.
__device__ inline uint64_t roundOut(const Datapath& d, bool neg, uint64_t M, int64_t E) {
  const uint64_t one = 1;
  uint64_t sign = neg ? d.signBit : 0;
  uint64_t man = d.oMan;
  int64_t q0 = E + log2Word(M) - (int64_t)man;
  int64_t q = q0 < d.oQMin ? d.oQMin : q0;
  int64_t k = q - E;
  uint64_t t;
  if (k <= 0) t = M << (uint64_t)(-k);
  else if (k >= 64) t = 0;
  else {
    t = M >> (uint64_t)k;
    uint64_t rem = M & ((one << (uint64_t)k) - 1);
    uint64_t half = one << (uint64_t)(k - 1);
    if (d.rn && (rem > half || (rem == half && (t & 1)))) t = t + 1;
  }
  if (t == (one << (man + 1))) { t = one << man; q = q + 1; }
  if (t == 0) return sign;
  uint64_t ef = t < (one << man) ? 0 : (uint64_t)(q - d.oQMin + 1);
  if (ef >= d.cExpMax) ef = d.cExpMax;
  uint64_t frac = ef == d.cExpMax ? 0 : (t & ((one << man) - 1));
  return sign | (((ef << man) | frac) << d.oPad);
}

// `blockAt` of N products, its operands read once into registers (both of its passes over them
// unrolled).
template <int N>
__device__ inline uint64_t blockAtN(const Datapath& d, const uint32_t* a, const uint32_t* b, uint64_t c) {
  uint32_t x[N], y[N];
#pragma unroll
  for (int i = 0; i < N; ++i) { x[i] = a[i]; y[i] = b[i]; }
  uint32_t emax = (uint32_t)(d.minAlignExp + 1024);
  uint32_t flags = 0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    if (((x[i] | y[i]) >> 23) == 0) {
      uint32_t e = expSum(x[i], y[i]);
      if (e > emax) emax = e;
      flags |= 8;
    } else {
      uint32_t cx = x[i] >> 23, cy = y[i] >> 23;
      if (cx == 2 || cy == 2 || (cx == 3 && cy == 1) || (cx == 1 && cy == 3)) flags |= 1;
      else if (cx == 3 || cy == 3) {}
      else if (((x[i] ^ y[i]) >> 22) & 1) flags |= 4;
      else flags |= 2;
    }
  }
  uint64_t w = c >> d.cPad;
  uint64_t frac = w & ((1ull << d.cMan) - 1);
  uint64_t ef = (w >> d.cMan) & ((1ull << d.cExp) - 1);
  bool cneg = (w >> (d.cMan + d.cExp)) & 1;
  bool cspecial = ef == d.cExpMax;
  bool cnonzero = !cspecial && (ef != 0 || frac != 0);
  flags |= cspecial ? (frac != 0 ? 1u : (cneg ? 4u : 2u)) : (cnonzero ? 8u : 0u);
  if ((flags & 1) || (flags & 6) == 6) return d.nan;
  if (flags & 2) return d.cExpMax << (d.cMan + d.cPad);
  if (flags & 4) return d.signBit | (d.cExpMax << (d.cMan + d.cPad));
  if (!(flags & 8)) return 0;
  uint64_t m = ef == 0 ? frac : (frac | (1ull << d.cMan));
  int64_t e = ef == 0 ? d.cQMin : (int64_t)ef - d.cBias - (int64_t)d.cMan;
  int64_t ce0 = e + (m ? log2Word(m) : 0);
  int64_t ce = !cnonzero ? d.minAlignExp : (ce0 < -126 ? -126 : ce0);
  int64_t k = e - ce + d.alignFrac;
  uint64_t cm = !cnonzero ? 0 : (k >= 0 ? m << (uint64_t)k : m >> (uint64_t)(-k));
  uint32_t cf = (uint32_t)(ce + 1024);
  if (cf > emax) emax = cf;
  int64_t s = 0;
  // A product shifted to the alignment has alignFrac + 2 bits: with alignFrac + 2 + log2 N at most
  // 31, it and the block's sum fit 32 bits (Hopper's 25 and 16 products, Ampere's 24 and 8).
  if (d.alignFrac + 2 + (N > 16 ? 5 : N > 8 ? 4 : N > 4 ? 3 : 2) <= 31) {
    int32_t s32 = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if (((x[i] | y[i]) >> 23) == 0) {
        uint32_t p = (x[i] & 0xfffu) * (y[i] & 0xfffu);
        p = d.shl ? p << d.sh : p >> d.sh;
        const uint32_t dd = emax - expSum(x[i], y[i]);
        const int32_t v = dd >= 32 ? 0 : (int32_t)(p >> dd);
        s32 += (((x[i] ^ y[i]) >> 22) & 1) ? -v : v;
      }
    }
    s = s32;
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if (((x[i] | y[i]) >> 23) == 0) {
        // Significands of at most 12 bits: their product fits 32 bits.
        uint64_t p = (uint64_t)((x[i] & 0xfffu) * (y[i] & 0xfffu));
        p = d.shl ? p << d.sh : p >> d.sh;
        uint32_t dd = emax - expSum(x[i], y[i]);
        int64_t v = dd >= 64 ? 0 : (int64_t)(p >> dd);
        s = (((x[i] ^ y[i]) >> 22) & 1) ? s - v : s + v;
      }
    }
  }
  uint32_t dc = emax - cf;
  int64_t cv = dc >= 64 ? 0 : (int64_t)(cm >> dc);
  s = cneg ? s - cv : s + cv;
  if (s == 0) return 0;
  return roundOut(d, s < 0, s < 0 ? (uint64_t)(-s) : (uint64_t)s, (int64_t)emax - 1024 - d.alignFrac);
}

// `Datapath.blockAt` over all `n` products: `Σ a[i]·b[i] + c`.
__device__ inline uint64_t blockAt(const Datapath& d, const uint32_t* a, const uint32_t* b, int n, uint64_t c) {
  uint32_t emax = (uint32_t)(d.minAlignExp + 1024);
  uint32_t flags = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t x = a[i], y = b[i];
    if (((x | y) >> 23) == 0) {
      uint32_t e = expSum(x, y);
      if (e > emax) emax = e;
      flags |= 8;
    } else {
      uint32_t cx = x >> 23, cy = y >> 23;
      if (cx == 2 || cy == 2 || (cx == 3 && cy == 1) || (cx == 1 && cy == 3)) flags |= 1;
      else if (cx == 3 || cy == 3) {}
      else if (((x ^ y) >> 22) & 1) flags |= 4;
      else flags |= 2;
    }
  }
  uint64_t w = c >> d.cPad;
  uint64_t frac = w & ((1ull << d.cMan) - 1);
  uint64_t ef = (w >> d.cMan) & ((1ull << d.cExp) - 1);
  bool cneg = (w >> (d.cMan + d.cExp)) & 1;
  bool cspecial = ef == d.cExpMax;
  bool cnonzero = !cspecial && (ef != 0 || frac != 0);
  flags |= cspecial ? (frac != 0 ? 1u : (cneg ? 4u : 2u)) : (cnonzero ? 8u : 0u);
  if ((flags & 1) || (flags & 6) == 6) return d.nan;
  if (flags & 2) return d.cExpMax << (d.cMan + d.cPad);
  if (flags & 4) return d.signBit | (d.cExpMax << (d.cMan + d.cPad));
  if (!(flags & 8)) return 0;
  uint64_t m = ef == 0 ? frac : (frac | (1ull << d.cMan));
  int64_t e = ef == 0 ? d.cQMin : (int64_t)ef - d.cBias - (int64_t)d.cMan;
  int64_t ce0 = e + (m ? log2Word(m) : 0);
  int64_t ce = !cnonzero ? d.minAlignExp : (ce0 < -126 ? -126 : ce0);
  int64_t k = e - ce + d.alignFrac;
  uint64_t cm = !cnonzero ? 0 : (k >= 0 ? m << (uint64_t)k : m >> (uint64_t)(-k));
  uint32_t cf = (uint32_t)(ce + 1024);
  if (cf > emax) emax = cf;
  int64_t s = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t x = a[i], y = b[i];
    if (((x | y) >> 23) == 0) {
      uint64_t sx = x & 0xfffu, sy = y & 0xfffu;
      uint64_t p = d.shl ? (sx * sy) << d.sh : (sx * sy) >> d.sh;
      uint32_t dd = emax - expSum(x, y);
      int64_t v = dd >= 64 ? 0 : (int64_t)(p >> dd);
      s = (((x ^ y) >> 22) & 1) ? s - v : s + v;
    }
  }
  uint32_t dc = emax - cf;
  int64_t cv = dc >= 64 ? 0 : (int64_t)(cm >> dc);
  s = cneg ? s - cv : s + cv;
  if (s == 0) return 0;
  return roundOut(d, s < 0, s < 0 ? (uint64_t)(-s) : (uint64_t)s, (int64_t)emax - 1024 - d.alignFrac);
}

// ---------------------------------------------------------------------------------------------
// Warpgroup MMA (NV.Async.Wgmma), 16-bit inputs from shared memory, f32 accumulator.

enum InType { F16 = 0, BF16 = 1, TF32 = 2, E4M3 = 3, E5M2 = 4, S8 = 5, U8 = 6, E2M3 = 7, E3M2 = 8, E2M1 = 9 };
__device__ __forceinline__ bool isInt(uint32_t t) { return t == S8 || t == U8; }
// FP6 and FP4 (`tcgen05.mma .kind::f8f6f4` and the block-scaled kinds): their bits, sub-byte in
// shared memory; read one to a byte (`subRaw`).
__device__ __forceinline__ bool isSub(uint32_t t) { return t >= E2M3; }
__device__ __forceinline__ uint32_t subWidth(uint32_t t) { return t == E2M1 ? 4 : 6; }

// An operand element's bytes, and its codec and fraction bits (`Codec.of`, `NV.Num.Format`).
__device__ __forceinline__ uint32_t elemBytes(uint32_t t) { return t == TF32 ? 4 : t >= E4M3 ? 1 : 2; }
__device__ __forceinline__ Codec codecOf(uint32_t t) {
  switch (t) {
    case BF16: return codecIeee(8, 7);
    case TF32: return codecPad(8, 10, 13);
    case E4M3: { Codec c = codecIeee(4, 3); c.ieee = false; c.nanOnly = true; return c; }
    case E5M2: return codecIeee(5, 2);
    // The OCP FP6 and FP4 formats have neither infinities nor NaNs (`Format.special .finite`).
    case E2M3: { Codec c = codecIeee(2, 3); c.ieee = false; return c; }
    case E3M2: { Codec c = codecIeee(3, 2); c.ieee = false; return c; }
    case E2M1: { Codec c = codecIeee(2, 1); c.ieee = false; return c; }
    default: return codecIeee(5, 10);
  }
}
__device__ __forceinline__ int manOf(uint32_t t) {
  return t == BF16 ? 7 : t == E4M3 || t == E2M3 ? 3 : t == E5M2 || t == E3M2 ? 2 : t == E2M1 ? 1 : 10;
}

// `Swizzle.apply` for wgmma's descriptor modes (`Desc.decode`: 1 b128, 2 b64, 3 b32).
__device__ __forceinline__ uint32_t descSwizzle(int mode, uint32_t a) {
  uint32_t line = a >> 7;
  switch (mode) {
    case 1: return a ^ ((line & 7u) << 4);
    case 2: return a ^ ((line & 3u) << 4);
    case 3: return a ^ ((line & 1u) << 4);
    default: return a;
  }
}

// `Desc.addr`: the shared address of element (mn, k) of an operand of `esz`-byte elements.
__device__ __forceinline__ uint32_t descAddr(uint64_t desc, bool kMajor, int mn, int k, uint32_t* fault,
                                             uint32_t esz = 2) {
  uint32_t start = (uint32_t)(desc & 0x3fff) << 4;
  uint32_t lbo = (uint32_t)((desc >> 16) & 0x3fff) << 4;
  uint32_t sbo = (uint32_t)((desc >> 32) & 0x3fff) << 4;
  // A base offset b counts the swizzle's lines from b lines before the address (`Desc.addr`).
  const uint32_t shift = 128u * ((8u - (uint32_t)((desc >> 49) & 7)) % 8u);
  // tcgen05's 128-byte swizzling with 32-byte atomicity (bits 61-63 = 1; `Tcgen05.sdesc`): MN-major
  // only, an atom 128 bytes of MN by 4 lines of K, 32-byte chunks swapped by the line (`Desc.addrOf`).
  if (((desc >> 61) & 7) == 1) {
    if (kMajor) { atomicOr(fault, 32u); return 0; }
    const uint32_t T = 16 / esz;
    const uint32_t off = (mn % T) * esz + ((mn / T) % 8) * 16 + (mn / (T * 8)) * lbo + (k % 4) * 128 + (k / 4) * sbo;
    const uint32_t a = start + off + shift;
    return (a ^ (((a >> 7) & 3u) << 5)) - shift;
  }
  int mode = (int)((desc >> 62) & 3);
  uint32_t W = mode == 0 ? 0 : mode == 1 ? 128 : mode == 2 ? 64 : 32;
  const uint32_t T = 16 / esz;
  uint32_t off;
  if (kMajor) {
    if (W == 0) off = (mn % 8) * 16 + (mn / 8) * sbo + (k % T) * esz + (k / T) * lbo;
    else off = (mn % 8) * W + (mn / 8) * sbo + k * esz;
  } else {
    if (W == 0) off = (mn % T) * esz + (mn / T) * sbo + (k % 8) * 16 + (k / 8) * lbo;
    else {
      uint32_t w = W / 16;
      off = (mn % T) * esz + ((mn / T) % w) * 16 + (mn / (T * w)) * lbo + (k % 8) * W + (k / 8) * sbo;
    }
  }
  return descSwizzle(mode, start + off + shift) - shift;
}

// ---------------------------------------------------------------------------------------------
// 5th-generation tensor cores (`NV.Async.Tcgen05`, `NV.SASS.Async`).

// `Tcgen05.rowLane`: the lane of row `i` of an M-row operand from lane `l0`.
__device__ __forceinline__ uint32_t rowLane(uint32_t m, uint32_t l0, uint32_t i) {
  return m == 128 ? l0 + i : l0 + 32 * (i / 16) + i % 16;
}

// `UTCATOMSWS.FIND_AND_SET.ALIGN`: claim `n` granules of 32 columns at a multiple of `n` in the
// allocator word (`findSetAlign`); the first granule, or -1.
__device__ inline int tmemAlloc(const Ctx& x, uint32_t n) {
  unsigned* w = (unsigned*)(x.tmem + TMEM_ALLOC);
  if (n == 0 || n > TMEM_GRANULES || (n & (n - 1))) { atomicOr(x.fault, 32u); return -1; }
  unsigned old = *(volatile unsigned*)w, assumed;
  do {
    assumed = old;
    int g = -1;
    for (uint32_t k = 0; k < TMEM_GRANULES / n; ++k)
      if (((uint64_t)assumed >> (k * n)) % (1ull << n) == 0) { g = (int)(k * n); break; }
    if (g < 0) return -1;
    old = atomicCAS(w, assumed, assumed | (unsigned)((((uint64_t)1 << n) - 1) << g));
    if (old == assumed) return g;
  } while (true);
}

// `UTCATOMSWS.AND`: the allocator word ANDed with `mask`; the old word.
__device__ inline uint32_t tmemFree(const Ctx& x, uint32_t mask) {
  return atomicAnd((unsigned*)(x.tmem + TMEM_ALLOC), mask);
}

// `Tcgen05.Shape.pos`: the lane and column of register `i` of thread `t` (shapes: 0 32x32b,
// 1 16x64b, 2 16x128b, 3 16x256b, 4 16x32bx2).
__device__ __forceinline__ void tmemPos(int shape, uint32_t t, uint32_t i, uint32_t l0, uint32_t c0,
                                        uint32_t* lane, uint32_t* col) {
  switch (shape) {
    case 0: *lane = l0 + t; *col = c0 + i; break;
    case 1: *lane = l0 + t / 4 + 8 * (t % 2); *col = c0 + 2 * i + (t / 2) % 2; break;
    case 2: *lane = l0 + t / 4 + 8 * (i % 2); *col = c0 + 4 * (i / 2) + t % 4; break;
    case 3: *lane = l0 + t / 4 + 8 * ((i % 4) / 2); *col = c0 + 8 * (i / 4) + 2 * (t % 4) + i % 2; break;
    default: *lane = l0 + t; *col = c0 + i; break;
  }
}

// `LDTM`/`STTM` for this thread: `regs` registers at `taddr` (`moveReq`); `pack`, two 16-bit
// columns a register. The lanes must be the warp's quarter; an address in lanes 0-31 names it.
static __device__ __noinline__ void tmemMove(const Ctx& x, bool ld, int shape, uint32_t regs, bool pack, uint32_t taddr,
                                uint32_t warp, uint32_t t, uint32_t* r) {
  uint32_t lo = 32 * (warp % 4), a = taddr >> 16, c0 = taddr & 0xffffu, l0 = a < 32 ? lo + a : a;
  uint32_t per = pack ? 2 * regs : regs;
  for (uint32_t j = 0; j < per; ++j) {
    uint32_t lane, col;
    tmemPos(shape, t, j, l0, c0, &lane, &col);
    if (lane < lo || lane >= lo + 32 || col >= 512) { atomicOr(x.fault, 32u); return; }
    uint32_t* w = (uint32_t*)(x.tmem + tmemByte(lane, col));
    if (pack) {
      uint32_t& reg = r[j / 2];
      int sh = 16 * (j % 2);
      if (ld) reg = (reg & ~(0xffffu << sh)) | ((*w & 0xffffu) << sh);
      else *w = (*w & 0xffff0000u) | ((reg >> sh) & 0xffffu);
    } else {
      if (ld) r[j] = *w; else *w = r[j];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// mbarriers in the simulator's word (NV.Async.MBarrierWord): bits 0-19 pending arrivals, 20-39
// expected, 40-60 tx-count (21-bit two's complement), 63 the phase parity.

__device__ __forceinline__ uint64_t mbField(uint64_t w, int lo, int width) { return (w >> lo) & ((1ull << width) - 1); }

// `MBarrierWord.apply`: `kind` 0 init(n), 1 arrive(n) with expect-tx(tx), 2 complete-tx(tx); `*bad` set
// where the simulator's apply faults.
__device__ inline uint64_t mbApply(uint64_t old, int kind, uint32_t n, int64_t tx, bool drop, bool* bad) {
  uint64_t phase = mbField(old, 63, 1), pending = mbField(old, 0, 20), expected = mbField(old, 20, 20);
  int64_t t = (int64_t)mbField(old, 40, 21);
  if (t >= (1 << 20)) t -= (1 << 21);
  const int64_t cmax = (1 << 20) - 1;
  *bad = false;
  if (kind == 0) {
    if (n < 1 || n > (uint32_t)cmax) *bad = true;
    phase = 0; pending = n; expected = n; t = 0;
  } else if (kind == 1) {
    t += tx; if (t < -cmax || t > cmax) *bad = true;
    if (drop) expected -= n;
    if (n) {
      if (n > pending) *bad = true;
      else { pending -= n; if (pending == 0 && t == 0) { phase ^= 1; pending = expected; } }
    }
  } else {
    t -= tx; if (t < -cmax || t > cmax) *bad = true;
    if (pending == 0 && t == 0) { phase ^= 1; pending = expected; }
  }
  uint64_t tw = (uint64_t)(t < 0 ? t + (1 << 21) : t);
  return (pending & 0xfffffull) | ((expected & 0xfffffull) << 20) | ((tw & 0x1fffffull) << 40) | (phase << 63);
}

// An mbarrier operation, atomically: a fault is the one the word it changed gives (a retry's stale read
// raises none). With LIFT_DEBUG, a fault's barrier, word and operation are printed.
// NVGPU_LEAN_ACCEL_TRACE: the launch's first `MB_LOG` mbarrier operations, in host memory the harness
// reads while the kernel runs (`lift_mblog`, null: none kept; `lift_mbcount` counts them).
struct MbEvent { unsigned long long at, word; int32_t tx; uint16_t kind, n; uint32_t block, thread; };
constexpr uint32_t MB_LOG = 1u << 16;
}  // namespace lift
#ifdef LIFT_UREGS  // a lifted kernel's alone (the harness finds them by name: cuModuleGetGlobal)
extern "C" __device__ __attribute__((used)) lift::MbEvent* lift_mblog = nullptr;
extern "C" __device__ __attribute__((used)) unsigned lift_mbcount = 0;
#endif
namespace lift {

__device__ inline uint64_t mbAtomic(unsigned long long* w, int kind, uint32_t n, int64_t tx, bool drop, uint32_t* fault) {
  unsigned long long old = *(volatile unsigned long long*)w, assumed, now;
  bool bad;
  do {
    assumed = old;
    now = (unsigned long long)mbApply(assumed, kind, n, tx, drop, &bad);
    old = atomicCAS(w, assumed, now);
  } while (old != assumed);
#ifdef LIFT_UREGS
  if (lift_mblog) {
    const unsigned i = atomicAdd(&lift_mbcount, 1u);
    if (i < MB_LOG)
      lift_mblog[i] = {(unsigned long long)w, now, (int32_t)tx, (uint16_t)kind, (uint16_t)n, blockIdx.x, threadIdx.x};
  }
#endif
  if (bad) {
    atomicOr(fault, 1u);
#ifdef LIFT_DEBUG
    printf("mbarrier fault: CTA %d thread %d, barrier %p, word %016llx, kind %d n %u tx %lld drop %d\n",
           (int)blockIdx.x, (int)threadIdx.x, (void*)w, (unsigned long long)assumed, kind, n, (long long)tx, (int)drop);
#endif
  }
  return assumed;
}

__device__ __forceinline__ unsigned long long* MB(const Ctx& x, uint32_t a) { return (unsigned long long*)sharedAt(x, a); }

// `SYNCS.EXCH.64`: initialize an mbarrier from its encoded arrival count (`initCount?`).
// `SYNCS.EXCH.64`'s init (`NV.SASS.Async.initOf?`): the count's two fields, and the phase the barrier
// starts in from bit 63 (cuBLAS's kernels start some of theirs in phase 1, their producers' first
// wait passing at once).
__device__ inline void mbExch(const Ctx& x, uint32_t a, uint64_t v) {
  const uint64_t phase = v >> 63, u = v & ~(1ull << 63);
  uint64_t c = (u >> 1) & ((1ull << 20) - 1);
  uint64_t n = (1ull << 20) - c;
  uint64_t cc = (1ull << 20) - n;
  if (!(c >= 1 && ((cc << 1) | (cc << 43)) == u)) { atomicOr(x.fault, 4u); return; }
  __threadfence();
  bool bad;
  atomicExch(MB(x, a), (unsigned long long)(mbApply(0, 0, (uint32_t)n, 0, false, &bad) | (phase << 63)));
  if (bad) atomicOr(x.fault, 1u);
}

// ---------------------------------------------------------------------------------------------
// TMA tiled copies (NV.Async.Tma) with tensor maps in NVIDIA's descriptor layout
// (NV.Async.TensorMap.encode).

struct TensorMapView {
  uint64_t addr; uint64_t dims[5]; uint64_t strides[4]; uint32_t box[5]; uint32_t es[5];
  int rank; int esz; int swizzle; int dt; bool ok;  // dt: the element type's code (`decodeMap`)
  int pack0;  // 4-bit elements a byte in dimension 0: 2 for the dense 4-bit type, else 1
  bool tf32;  // TFLOAT32 or TFLOAT32_FTZ (the tf32 flag, bit 80): a load delivers TF32 (`toTf32`)
};

// `NV.Async.toTf32`: a binary32 word as a TMA load under a TF32 map delivers it (round to nearest even at bit 13,
// denormals too; infinities kept; any NaN 0x7FFFE000).
__device__ __forceinline__ uint32_t toTf32(uint32_t w) {
  if ((w & 0x7F800000u) == 0x7F800000u) return (w & 0x007FFFFFu) ? 0x7FFFE000u : w;
  const uint32_t low = w & 0x1FFFu;
  const bool up = low > 0x1000u || (low == 0x1000u && ((w >> 13) & 1u));
  return (w & 0xFFFFE000u) + (up ? 0x2000u : 0u);
}
__device__ __forceinline__ uint4 toTf32(uint4 v) { return make_uint4(toTf32(v.x), toTf32(v.y), toTf32(v.z), toTf32(v.w)); }

__device__ __forceinline__ uint64_t leAt(const uint8_t* p, int off, int bytes) {
  uint64_t v = 0;
  for (int i = bytes - 1; i >= 0; --i) v = (v << 8) | p[off + i];
  return v;
}

// `w` bits (at most 32) of the descriptor from bit `at`.
__device__ __forceinline__ uint32_t mapBits(const uint8_t* p, int at, int w) {
  return (uint32_t)((leAt(p, at / 8, 8) >> (at % 8)) & ((1ull << w) - 1));
}

// `TensorMap.decode` for a tiled map: the address, rank − 1 (bits 68–70), element type (71–74, tf32
// flag 80), interleave (75–76), swizzle mode (77–78) and atomicity (83–84; the 96-byte flag 86 is
// refused, as the engine's `swizzleOf?`), strides in 16-byte units (96 on, high bits 224 on), dimensions
// − 1 (256 on), element strides − 1 (416 on), box dimension 0 − 1 (440) and 1–4 (448 on); an im2col map
// (bit 64) is refused. `swizzle`: 0 none, 1–3 the 32-, 64-, 128-byte modes, 4–6 the 128-byte mode with a
// 32-byte, 32-byte-flip-8 and 64-byte atomicity (`Swizzle`'s order). The dense 4-bit type (code 11,
// 16 values in 8 bytes in both memories) is its bytes: dimension 0's size, box and coordinates halved
// (`TensorMap.byteView`); the padded packed types (12, 13) are refused.
__device__ inline TensorMapView decodeMap(const uint8_t* p) {
  TensorMapView m;
  // Element bytes by code: u8 u16 u32 s32 u64 s64 f16 f32 f32.ftz f64 bf16.
  const int esz[] = {1, 2, 4, 4, 8, 8, 2, 4, 4, 8, 2, 1, 0, 0, 0, 0};
  uint32_t dt = mapBits(p, 71, 4);
  // Atomicity as `swizzleOf?`: bits 83-84, 1 the 32-byte, 2 its flip-8 form, 3 the 64-byte (bit 85 is no
  // part of it).
  const uint32_t mode = mapBits(p, 77, 2), atom = mapBits(p, 83, 2);
  m.ok = mapBits(p, 75, 2) == 0 && mapBits(p, 86, 1) == 0 && mapBits(p, 64, 1) == 0 &&
         (atom == 0 || mode == 3);
  m.rank = (int)mapBits(p, 68, 3) + 1; m.esz = esz[dt]; m.dt = (int)dt;
  m.tf32 = mapBits(p, 80, 1) != 0 && (dt == 7 || dt == 8);
  m.swizzle = atom == 0 ? (int)mode : (int)(3 + atom);
  m.addr = leAt(p, 0, 8);
  for (int i = 0; i < 5; ++i) m.dims[i] = (uint64_t)mapBits(p, 256 + 32 * i, 32) + 1;
  for (int i = 0; i < 4; ++i)
    m.strides[i] = 16 * ((uint64_t)mapBits(p, 96 + 32 * i, 32) + ((uint64_t)mapBits(p, 224 + 4 * i, 4) << 32));
  m.box[0] = mapBits(p, 440, 8) + 1;
  for (int i = 1; i < 5; ++i) m.box[i] = mapBits(p, 448 + 8 * (i - 1), 8) + 1;
  for (int i = 0; i < 5; ++i) m.es[i] = mapBits(p, 416 + 3 * i, 3) + 1;
  m.pack0 = dt == 11 ? 2 : 1;
  if (m.pack0 == 2) {
    if (m.dims[0] % 2 != 0 || m.box[0] % 2 != 0) m.ok = false;
    m.dims[0] /= 2; m.box[0] /= 2;
  }
  if (m.es[0] != 1 || m.esz == 0 || m.rank > 5) m.ok = false;
  return m;
}

// `paramMap?`: an offset within the parameter block names a parameter's map, else an address in
// device memory: the parameter block's own (`gptr`), or global memory.
__device__ inline TensorMapView mapAt(const Ctx& x, uint64_t a) {
  const uint8_t* p = a + 128 <= x.paramBytes ? x.const0 + x.paramBase + a : gptr(x, a);
  TensorMapView m = decodeMap(p);
  if (!m.ok) atomicOr(x.fault, 8u);
  return m;
}

// `Swizzle.apply` for a tensor map's modes (`decodeMap`'s `swizzle`).
__device__ __forceinline__ uint32_t tmaSwizzle(int mode, uint32_t a) {
  uint32_t line = a >> 7;
  switch (mode) {
    case 1: return a ^ ((line & 1u) << 4);
    case 2: return a ^ ((line & 3u) << 4);
    case 3: return a ^ ((line & 7u) << 4);
    case 4: return a ^ ((line & 3u) << 5);
    case 5: return a ^ ((line & 3u) << 5) ^ ((line & 1u) << 3);
    case 6: return a ^ ((line & 1u) << 6);
    default: return a;
  }
}
// `Swizzle.span`: the bytes a mode permutes within.
__device__ __forceinline__ uint32_t swizzleSpan(int mode) { return mode == 0 ? 0u : mode < 3 ? 16u << mode : 128u; }

// A box's shape (`TensorMap.tile`): its rows (every dimension past the first) of `rowBytes`, `pitch`
// apart in shared memory: the row's bytes, or the swizzle's span when that is wider (`TensorMap.rowPitch`).
struct BoxShape { uint32_t cnt[5]; uint32_t rowBytes, rows, pitch; };

__device__ inline BoxShape boxShape(const TensorMapView& m) {
  BoxShape b;
  for (int i = 0; i < 5; ++i) b.cnt[i] = i < m.rank ? (m.box[i] + m.es[i] - 1) / (m.es[i] ? m.es[i] : 1) : 1;
  b.rowBytes = b.cnt[0] * m.esz;
  b.pitch = max(b.rowBytes, swizzleSpan(m.swizzle));
  b.rows = 1;
  for (int i = 1; i < m.rank; ++i) b.rows *= b.cnt[i];
  return b;
}

// Row `row` of the box at `coords`: its global address at element 0 of the box (`base`), and
// whether it lies inside the tensor in every dimension past the first.
__device__ inline bool boxRow(const TensorMapView& m, const BoxShape& b, const int32_t* coords, uint32_t row,
                              int64_t* base) {
  uint32_t rest = row; bool inb = true; int64_t a = (int64_t)m.addr;
  for (int i = 1; i < m.rank; ++i) {
    uint32_t j = rest % b.cnt[i]; rest /= b.cnt[i];
    int64_t xi = (int64_t)coords[i] + (int64_t)j * m.es[i];
    inb = inb && xi >= 0 && xi < (int64_t)m.dims[i];
    a += xi * (int64_t)m.strides[i - 1];
  }
  *base = a;
  return inb;
}

// One element of a bulk reduction (`UBLKRED`): `op` 0 add, 1 min, 2 max, 3 inc, 4 dec, 5 and,
// 6 or, 7 xor on type `T`, atomically (other CTAs may reduce into the same element).
template <class T>
__device__ inline void redElem(T* d, T v, int op) {
  switch (op) {
    case 0: atomicAdd(d, v); break;
    case 1: atomicMin(d, v); break;
    case 2: atomicMax(d, v); break;
    case 3: atomicInc((unsigned*)d, (unsigned)v); break;
    case 4: atomicDec((unsigned*)d, (unsigned)v); break;
    case 5: atomicAnd(d, v); break;
    case 6: atomicOr(d, v); break;
    default: atomicXor(d, v); break;
  }
}
template <>
__device__ inline void redElem<float>(float* d, float v, int op) { atomicAdd(d, v); }
template <>
__device__ inline void redElem<double>(double* d, double v, int op) { atomicAdd(d, v); }

// `UBLKRED.G.S` (global destination `g`) or `.S.S` (a cluster CTA's shared memory at `dst`, its
// mbarrier at `mbar` signalled): each element of the source at `src` reduced into the destination.
template <class T>
__device__ inline void bulkRed(const Ctx& x, uint8_t* d, uint32_t src, uint32_t size, int op) {
  const uint8_t* s = sharedAt(x, src);
  for (uint32_t i = 0; i < size; i += sizeof(T)) redElem<T>((T*)(d + i), *(const T*)(s + i), op);
  __threadfence();
}


// ---------------------------------------------------------------------------------------------
// Warp-level matrix multiply-accumulate (`mma.sync`, NV.SASS.decodeMma) and matrix moves
// (`ldmatrix`/`stmatrix`, lifted inline by lift.py).

// The tensor-core datapath `mma.sync` into binary32 uses on SM version `sm`
// (`NV.PTX.Sem.Matrix.model`: `NV.Num.{Ampere,Hopper,Blackwell}.{f16f32,tf32f32}`): products per
// fused step, aligned fraction bits, the alignment's smallest exponent. Blocks of 0: none.
struct MmaModel { int blockSize, alignFrac, minAlignExp; };

__device__ __forceinline__ MmaModel mmaModel(uint32_t sm, bool tf32) {
  if (sm >= 80 && sm < 90) return tf32 ? MmaModel{4, 24, -132} : MmaModel{8, 24, -132};
  if (sm == 90 || (sm >= 100 && sm < 130)) return tf32 ? MmaModel{8, 25, -133} : MmaModel{16, 25, -133};
  return MmaModel{0, 0, 0};
}

// Whether this GPU's own `mma.sync` computes as datapath `m` does: its model (`mmaModel` of the
// architecture compiled for) the same. Then an emulated MMA runs on the tensor cores and gives the
// simulator's result (the models are the simulator's, which the hardware matches bit for bit);
// else in software. `LIFT_SOFT_MMA` keeps every MMA in software.
__device__ __forceinline__ bool nativeMma(MmaModel m, bool tf32) {
#if defined(__CUDA_ARCH__) && !defined(LIFT_SOFT_MMA)
  const MmaModel h = mmaModel(__CUDA_ARCH__ / 10, tf32);
  return h.blockSize != 0 && h.blockSize == m.blockSize && h.alignFrac == m.alignFrac && h.minAlignExp == m.minAlignExp;
#else
  return false;
#endif
}

// `mma.sync.aligned.m16n8k16.row.col.f32.{f16|bf16}` on this GPU, `d` the accumulator in and out.
__device__ __forceinline__ void mma16816(bool bf, const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (bf)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// The other `mma.sync` shapes into binary32 (`hmma`'s): m16n8k8 of f16 or bf16 (`w` 16) and
// m16n8k8 and m16n8k4 of tf32 (`w` 32), on this GPU.
template <int K, int AW, int BW>
__device__ __forceinline__ void mmaOther(int w, bool bf, const uint32_t (&a)[AW], const uint32_t (&b)[BW], uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (AW == 2 && BW == 1) {
    if (w == 32)
      asm volatile("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                   : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    else if (bf)
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                   : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    else
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                   : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
  } else if constexpr (AW == 4 && BW == 2) {
    if (w == 32)
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                   : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else
      mma16816(bf, a, b, d);
  }
#endif
}

// `HMMA.{16816|1688|1684}.F32[.BF16|.TF32]` by the whole warp: D = A·B + C, 16 x 8 outputs of K
// products each, every output `Datapath.dot` over blocks of the model's size from C's value
// (`NV.Num.TensorModel.tileWords`). Lane (g, q) = (lane / 4, lane % 4) holds the PTX fragments
// (`aCoord`, `bCoord`, `cCoord`): A's element i in row g + 8·(r mod 2), column q·per + i mod per +
// 4·per·⌊r/2⌋ (r = ⌊i/per⌋, per elements of `w` bits a register); B's in row q·per + i mod per +
// 4·per·r, column g; C's and D's value i in row g + 8·⌊i/2⌋, column 2q + i mod 2. The operands are
// encoded once (`Codec.encode`, `c`; `man` fraction bits) into the warp's stage, A by row and B by
// column.
template <int K, int AW, int BW>
static __device__ __noinline__ void hmma(const Ctx& x, MmaModel m, int w, const Codec& c, int man, const uint32_t (&a)[AW],
                            const uint32_t (&b)[BW], const uint32_t (&cin)[4], uint32_t (&d)[4], uint32_t lane,
                            uint32_t mask) {
  if (mask != 0xffffffffu || m.blockSize == 0) {
    if (lane == __ffs(mask) - 1) atomicOr(x.fault, 32u);
    return;
  }
  if (nativeMma(m, w == 32)) {
    for (int i = 0; i < 4; ++i) d[i] = cin[i];
    mmaOther<K, AW, BW>(w, man == 7, a, b, d);
    return;
  }
  uint32_t* A = x.stage;
  uint32_t* B = x.stage + 16 * K;
  const int per = 32 / w;
  const uint32_t g = lane / 4, q = lane % 4;
  __syncwarp();
  for (int i = 0; i < AW * per; ++i) {
    const uint32_t e = w == 32 ? a[i] : (a[i / per] >> (w * (i % per))) & ((1u << w) - 1);
    const int r = i / per;
    A[(g + 8 * (r % 2)) * K + q * per + i % per + 4 * per * (r / 2)] = encode(c, e);
  }
  for (int i = 0; i < BW * per; ++i) {
    const uint32_t e = w == 32 ? b[i] : (b[i / per] >> (w * (i % per))) & ((1u << w) - 1);
    const int r = i / per;
    B[g * K + q * per + i % per + 4 * per * r] = encode(c, e);
  }
  __syncwarp();
  const Datapath dp = prepareF32(m.alignFrac, m.minAlignExp, 23, false, man, man);
  for (int i = 0; i < 4; ++i) {
    const uint32_t row = g + 8 * (i / 2), col = 2 * q + i % 2;
    uint64_t acc = cin[i];
    for (int s = 0; s < K; s += m.blockSize) acc = blockAt(dp, A + row * K + s, B + col * K + s, min(m.blockSize, K - s), acc);
    d[i] = (uint32_t)acc;
  }
  __syncwarp();
}

// `BSYNC` in a kernel with `BREAK` (`NV.SASS.Sem`: a `BREAK` takes its lanes out of the barrier's
// mask): this lane arrives at barrier `bar` (arrived lanes, broken-out lanes) of mask `m`, waits
// until every lane of the mask that has not broken out or exited (`live`) has arrived, and the
// lanes leave together.
__device__ inline uint32_t bsync(uint32_t* bar, uint32_t m, const volatile uint32_t* live, uint32_t lane) {
  atomicOr(&bar[0], 1u << lane);
  uint32_t need;
  for (unsigned ns = 8;; ns = min(2 * ns, 256u)) {
    need = m & *live & ~*(volatile uint32_t*)&bar[1];
    if ((*(volatile uint32_t*)&bar[0] & need) == need) break;
    __nanosleep(ns);
  }
  __syncwarp(need);
  return need;
}

// `BSYNC` on the warp's B register `*breg` in chunks (lift.py's WARP_BARS, `NV.SASS.Sem`'s barrier): this lane waits at
// `pc` (`wait`, the warp's lanes' waiting instructions) until every live lane the register names waits there, and they
// go on together, the register's live lanes the result; 0 (park) as soon as one of those lanes is not in the chunk's
// call (`inw`). Every lane of them waits here before any goes on (the warp sync after the check), so none clears its
// wait while another still reads it.
__device__ inline uint32_t bsyncWarp(volatile uint32_t* breg, volatile uint32_t* wait, const volatile uint32_t* live,
                                     uint32_t lane, const uint32_t* inw, uint32_t pc) {
  wait[lane] = pc;
  __threadfence_block();
  uint32_t need;
  for (unsigned ns = 8;; ns = min(2 * ns, 256u)) {
    need = *breg & *live;
    if (need & ~*(const volatile uint32_t*)inw) { wait[lane] = 0xffffffffu; return 0u; }
    bool all = true;
    for (uint32_t m = need; m && all; m &= m - 1u) all = wait[__ffs(m) - 1u] == pc;
    if (all) break;
    __nanosleep(ns);
  }
  const uint32_t me = 1u << lane;
  if (need & me) __syncwarp(need);
  wait[lane] = 0xffffffffu;
  return need | me;
}

// `bsync` in chunks: 0 (park: lift.py's print_chunked) as soon as a lane it waits for is not in the current chunk's
// call (`in`), which cannot run until the call returns; else as `bsync`.
__device__ inline uint32_t bsyncIn(uint32_t* bar, uint32_t m, const volatile uint32_t* live, uint32_t lane,
                                   const uint32_t* inw) {
  atomicOr(&bar[0], 1u << lane);
  uint32_t need;
  for (unsigned ns = 8;; ns = min(2 * ns, 256u)) {
    need = m & *live & ~*(volatile uint32_t*)&bar[1];
    if (need & ~*(const volatile uint32_t*)inw) return 0u;
    if ((*(volatile uint32_t*)&bar[0] & need) == need) break;
    __nanosleep(ns);
  }
  __syncwarp(need);
  return need;
}

// `.SAT` on a binary32 result (`NV.Num.satUnit`): NaN and negatives (-0 too) to +0, above one to one.
__device__ __forceinline__ uint32_t sat32(uint32_t u) {
  if ((u & 0x7fffffffu) > 0x7f800000u || (u >> 31)) return 0u;
  return u > 0x3f800000u ? 0x3f800000u : u;
}

// The heavy helpers (a warpgroup or tensor-memory MMA, a TMA copy, the work pool's tasks) are kept
// out of line and static: compiled once a kernel, not at every call site (a TMA and wgmma GEMM's
// lifted kernel compiled in 18 s inlined, 3 s out of line), and not at all when unused.
// ---------------------------------------------------------------------------------------------
// The work pool. An instruction whose work the simulator does in one step (a warpgroup or
// tensor-memory MMA, a TMA or bulk copy) is a job of independent tasks: an MMA's tiles of 16 output
// rows, a copy's 4 KB of rows. With no helpers, or for a copy, the issuer runs every task itself. With
// helpers (CTAs appended to the grid on the SMs the launch leaves idle; main.cu launches the grid
// cooperatively, so they are all resident) the issuer publishes an MMA job on the ring, works its tasks beside them
// when it is a whole warp, and waits for all of them, so the instruction still completes when it
// issues. Every output word or byte is one task's, computed from the same inputs by the same
// functions wherever it runs, so the results do not depend on who ran which task.

constexpr uint32_t NONE = 0xffffffffu;
// Per warp, in dynamic shared memory: an MMA task's operands decoded once (A and B, 16 rows or
// columns of 16), and a helper's copy of the job it works on.
constexpr uint32_t STAGE_WORDS = 512, JOB_WORDS = 192;
constexpr uint32_t WARP_SMEM = 4 * (STAGE_WORDS + JOB_WORDS);
constexpr uint32_t COPY_TASK_BYTES = 4096;
// A warpgroup MMA's accumulator words per warp, for its helpers (16 rows of N <= 256).
constexpr uint32_t ACC_WORDS = 16 * 256;

// An MMA: `rows x cols` outputs, each a 16-term dot product (`Datapath.blockAt`) onto its
// accumulator, in tiles of 16 rows by `tileCols`.
struct MmaJob {
  uint64_t da, db;
  uint32_t aRow0;           // the first A row (a warpgroup MMA: the warp's 16 of the 64)
  uint32_t aSplit, bSplit;  // A rows, B columns from these on are the next cluster rank's (`.2CTA`); NONE
  uint32_t rows, cols, tileCols;
  uint32_t dl, dc, M;       // into tensor memory (`toTmem`): its lane and column, the MMA's M
  uint8_t ty, aK, bK, negA, negB, acc, toTmem, pair, ws;  // ws: `.ws`'s Layouts E and G for M 64, 32
  uint8_t tyB, sat;         // B's type (`ty`, A's); an integer sum clamped (`.satfinite`)
  uint8_t alignFrac, outFrac, posZero;  // a float kind's datapath besides f16's (`kindDot`)
  uint32_t meta;            // sparse A (`tcgen05.mma.sp`): the metadata's lane and column; NONE, dense
  uint32_t sel;             // its sparsity selector
  uint32_t aTmem;           // A in tensor memory (`UTCHMMA tmem[...]`): its lane and column; NONE
  // A block-scaled kind (`tcgen05.mma .kind::mxf8f6f4`, `mxf4`, `mxf4nvf4`) or FP6/FP4 operands
  // (`scaledTask`): `kdim` the instruction's K; `packed` FP4 two to a byte (`mxf4*`); the scale
  // factors' tensor-memory addresses (`sfa`, `sfb`), `vec` of them a row from byte `idA` / `idB` of
  // their words, UE4M3 when `sfE4` (else UE8M0). Every other MMA sets `scaled` and `packed` 0.
  uint8_t scaled, packed, kdim, vec, idA, idB, sfE4, pad8;
  uint32_t sfa, sfb;
};

// A copy: a TMA box (`kind` 0 load, 1 store) or bytes (`kind` 2).
struct CopyJob {
  TensorMapView m;
  int32_t c[5];
  uint32_t kind;
  uint32_t smem;            // the box's shared address
  uint32_t ranks;           // a load's destinations: with bit 16 (`.MULTICAST`), bit k names cluster
                            // rank k, at `smem`'s offset; else `smem` itself
  uint8_t* dst;             // kind 2
  const uint8_t* src;
  uint32_t size;
};

struct Job {
  Ctx x;                    // the issuer's
  uint32_t kind, tasks;     // kind 0 MMA, 1 copy
  uint32_t* buf;            // an MMA's outputs outside tensor memory: `cols` words a row
  union { MmaJob mma; CopyJob copy; };
};
static_assert(sizeof(Job) <= 4 * JOB_WORDS && sizeof(Job) % 8 == 0, "a job fits a warp's copy");

// One per lifted warp: its job; the job's claims, `(generation << 32) | next task`; the tasks
// others finished.
struct Slot {
  unsigned long long claim;
  unsigned done, pad;
  Job job;
};

// The launch's pool: the ring's head (the first position no helper has passed) and tail, each
// entry `position << 20 | slot`; the lifted warps not yet exited. Each on its own line.
struct Pool {
  unsigned long long head, pad0[15];
  unsigned long long tail, pad1[15];
  unsigned live, pad2[31];
};

__device__ __forceinline__ unsigned long long ldAcq(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned ldAcq(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void stRel(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

// A lifted warp's exit: out of its cluster's live warps and the pool's.
__device__ inline void warpExit(const Ctx& x, uint32_t arrivedIn) {
  clusterExit(x, arrivedIn);
  if (x.helpers) atomicSub(&x.pool->live, 1u);
}

// Element (mn, k) of an MMA's A or B (`Desc.addr`), as stored, 1, 2 or 4 bytes (`MmaJob.ty`,
// `tyB`), a float's sign flipped when negated: from the issuer's CTA's shared memory or, past the
// split, the next cluster rank's; or A from tensor memory.
__device__ inline uint32_t mmaRaw(const Ctx& x, const MmaJob& j, bool isA, uint32_t mn, int k) {
  const uint32_t t = isA ? j.ty : j.tyB, esz = elemBytes(t);
  const uint8_t* p;
  if (isA && j.aTmem != NONE) {
    // A in tensor memory (`Tcgen05.ASrc.tmem`): row `mn` in D's lane for it (a pair's rows from
    // 128 on in the peer's), `4 / esz` elements a column from A's, low first.
    const uint32_t lane = j.aTmem >> 16, col = (j.aTmem & 0xffffu) + (uint32_t)k * esz / 4;
    p = tmemAt(x, j.pair && mn >= 128 ? ((x.clusterRank + 2) << 24) + tmemByte(lane + mn - 128, col)
                                      : tmemByte(j.pair ? lane + mn : rowLane(j.M, lane, mn), col)) + (uint32_t)k * esz % 4;
  } else {
    uint32_t split = isA ? j.aSplit : j.bSplit, rank = x.clusterRank;
    if (mn >= split) { mn -= split; rank += 1; }
    p = sharedAt(x, (rank << 24) | descAddr(isA ? j.da : j.db, isA ? j.aK : j.bK, (int)mn, k, x.fault, esz));
  }
  uint32_t v = shLoad(x, p, esz);
  if ((isA ? j.negA : j.negB) && !isInt(t)) v ^= 1u << (8 * esz - 1);
  return v;
}
// Elements (mn, k0) to (mn, k0 + 7) of a K-major 16-bit operand in shared memory, encoded into
// `out`: one 16-byte load (`shLoad`'s) when they are one aligned core-matrix row (each swizzle
// keeps those whole), else one at a time.
__device__ inline void mmaRow8(const Ctx& x, const MmaJob& j, bool isA, uint32_t mn, int k0, const Codec& c, uint32_t* out) {
  uint32_t split = isA ? j.aSplit : j.bSplit, rank = x.clusterRank, m = mn;
  if (m >= split) { m -= split; rank += 1; }
  const uint8_t* p = sharedAt(x, (rank << 24) | descAddr(isA ? j.da : j.db, true, (int)m, k0, x.fault));
  const uint8_t* q = sharedAt(x, (rank << 24) | descAddr(isA ? j.da : j.db, true, (int)m, k0 + 7, x.fault));
  if (((uintptr_t)p & 15) == 0 && q == p + 14) {
    uint4 v;
    if (x.helpers == 0 && x.clusterSize == 1)
      asm volatile("ld.relaxed.cta.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    else
      v = __ldcg((const uint4*)p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w}, flip = (isA ? j.negA : j.negB) ? 0x80008000u : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = encode(c, ((w[i / 2] ^ flip) >> (16 * (i % 2))) & 0xffffu);
    return;
  }
  for (int i = 0; i < 8; ++i) out[i] = encode(c, mmaRaw(x, j, isA, mn, k0 + i));
}

__device__ inline uint32_t mmaElem(const Ctx& x, const MmaJob& j, bool isA, uint32_t mn, int k, const Codec& c) {
  return encode(c, mmaRaw(x, j, isA, mn, k));
}

// Output `o` of a tile, as row `i` and column `k`: in each 16 x 8 block the warpgroup MMA's
// accumulator fragment (`accPos`), so a warp running a block computes each lane's own values (lane
// `o % 32`, its value `4 · block + o / 32 % 4`); a 16 x 16 tile is two blocks.
__device__ __forceinline__ void tilePos(uint32_t o, uint32_t* i, uint32_t* k) {
  uint32_t l = o % 32, q = (o / 32) % 4;
  *i = l / 4 + 8 * (q / 2);
  *k = 2 * (l % 4) + q % 2 + 8 * (o / 128);
}

// The word output (row, col) of an MMA lands in: `buf`'s, or tensor memory's (`UTCHMMA`'s rows:
// a pair's rows from 128 on in the peer's; with M = 128, Layout B, rows from 64 on in the peer's,
// each CTA's row r in lane r for the first half of the columns and 64 + r for the second).
__device__ inline uint32_t* mmaOut(const Ctx& x, const MmaJob& j, uint32_t* buf, uint32_t row, uint32_t col) {
  if (!j.toTmem) return buf + row * j.cols + col;
  if (j.pair && j.M == 128) {
    const uint32_t half = j.cols / 2, lane = row % 64 + (col >= half ? 64 : 0), c = j.dc + col % half;
    return (uint32_t*)tmemAt(x, row >= 64 ? ((x.clusterRank + 2) << 24) + tmemByte(lane, c) : tmemByte(lane, c));
  }
  // `.ws` with M 64 (Layout E: the columns' halves in lanes 0–63 and 64–127) or 32 (Layout G:
  // their quarters in the lanes' quarters).
  if (j.ws && j.M < 128) {
    const uint32_t parts = 128 / j.M, part = col / (j.cols / parts);
    return (uint32_t*)tmemAt(x, tmemByte(row + j.M * part, j.dc + col - part * (j.cols / parts)));
  }
  uint32_t b = j.pair && row >= 128 ? ((x.clusterRank + 2) << 24) + tmemByte(row - 128, j.dc + col)
                                    : tmemByte(j.pair ? row : rowLane(j.M, j.dl, row), j.dc + col);
  return (uint32_t*)tmemAt(x, b);
}

// A sparse MMA's tile (`Tcgen05.metaCell`, `sparsePos`, 16-bit kinds): A's 16 stored elements a
// row in the stage, encoded; B's 32 rows a column as stored, two to a word; each output gathers
// the 16 of B its row's metadata names and takes their dot with the row (the dense datapath).
template <class Sync>
static __device__ __noinline__ void sparseTask(const Ctx& x, const MmaJob& j, uint32_t* buf, uint32_t row0, uint32_t col0,
                                  uint32_t nr, uint32_t nc, uint32_t r, uint32_t n, uint32_t* st, Sync sync,
                                  const Codec& c, const Datapath& dp) {
  uint32_t* A = st;
  uint32_t* B = st + 256;
  sync();
  for (uint32_t e = r; e < 16 * nr; e += n) A[e] = encode(c, mmaRaw(x, j, true, row0 + e / 16, (int)(e % 16)));
  for (uint32_t e = r; e < 16 * nc; e += n)
    B[e] = mmaRaw(x, j, false, col0 + e / 16, (int)(2 * (e % 16))) |
           mmaRaw(x, j, false, col0 + e / 16, (int)(2 * (e % 16) + 1)) << 16;
  sync();
  const uint32_t ml = j.meta >> 16, mc = (j.meta & 0xffffu) + j.sel;
  for (uint32_t o = r; o < 16 * j.tileCols; o += n) {
    const uint32_t i = o / 16, k = o % 16;
    if (i >= nr || k >= nc) continue;
    // Row `row0 + i`'s fields: chunks 0-3 in the lane of its 16-row group's row 8·0 + i % 8, 4-7
    // in that of row 8 + i % 8, at bit 16 ((i % 16) / 8).
    const uint32_t g = row0 + i - (row0 + i) % 16, h = 16 * ((row0 + i) % 16 / 8);
    uint32_t w[2];
    for (int q = 0; q < 2; ++q)
      w[q] = __ldcg((const uint32_t*)tmemAt(x, tmemByte(rowLane(j.M, ml, g + 8 * q + (row0 + i) % 8), mc)));
    uint32_t y[16];
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const uint32_t f = (w[s / 8] >> (h + 4 * ((s / 2) % 4))) & 15u;
      const uint32_t pos = 4 * (s / 2) + (s % 2 == 0 ? f & 3u : (f >> 2) & 3u);
      y[s] = encode(c, (B[16 * k + pos / 2] >> (16 * (pos % 2))) & 0xffffu);
    }
    uint32_t* d = mmaOut(x, j, buf, row0 + i, col0 + k);
    *d = (uint32_t)blockAtN<16>(dp, A + 16 * i, y, j.acc ? __ldcg(d) : 0u);
  }
}

// Binary32 bits to tf32 in its 32-bit container (`F2FP.TF32.F32.PACK_B[.RZ]`, Sem's cvt to tf32): to nearest
// even, or toward zero (`rz`); a NaN the canonical one.
__device__ __forceinline__ uint32_t f32ToTf32(uint32_t x, bool rz) {
  return (x & 0x7fffffffu) > 0x7f800000u ? 0x7fffe000u : (rz ? x : x + 0xfffu + ((x >> 13) & 1u)) & 0xffffe000u;
}

// Binary32 bits to E2M1 (`cvt.rn.satfinite{.relu}.e2m1x2.f32`'s one element, Sem's `NV.Num.cvt`): to
// nearest, ties to the even code, past 6 the largest (sign kept), a NaN +6 (E2M1 has none), `relu` a
// negative +0. Magnitudes by code: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ uint32_t f32ToE2m1(uint32_t bits, bool relu) {
  const float a = fabsf(__uint_as_float(bits));
  if (a != a) return 0x7u;
  if (relu && (bits >> 31)) return 0u;
  const uint32_t c = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                   : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.0f ? 6u : 7u;
  return ((bits >> 31) << 3) | c;
}

// Binary32 to an FP8 format, as NV.Num.cvt with `.satfinite` (Sem's F2FP): E4M3 (3 fraction bits, bias 7, no
// infinity, largest 448) or E5M2 (2, bias 15, largest 57344); rounded to nearest even, beyond the largest finite value
// (infinity included) to it with its sign, a zero keeping its sign; NaN the canonical 0x7f; with `relu` a negative
// result +0. For a host GPU without the conversion (before sm_89).
__device__ inline uint32_t f32ToF8(uint32_t bits, bool e4m3, bool relu) {
  const float f = __uint_as_float(bits);
  if (f != f) return 0x7fu;
  const uint32_t neg = bits >> 31;
  if (relu && neg) return 0u;
  const int man = e4m3 ? 3 : 2, bias = e4m3 ? 7 : 15, emin = 1 - bias;
  const uint32_t top = e4m3 ? 0x7eu : 0x7bu;
  const double a = fabs((double)f);
  uint32_t c = top;
  if (!isinf(a)) {
    int e = emin;
    if (a >= ldexp(1.0, emin)) { frexp(a, &e); e -= 1; }
    // In units of the binade's spacing; a carry into the next binade lands on its first code, and a subnormal's
    // count is its code (2^man of them being the least normal).
    const uint64_t q = (uint64_t)rint(ldexp(a, man - e));
    const uint64_t code = a < ldexp(1.0, emin) ? q : ((uint64_t)(e + bias) << man) + (q - (1ull << man));
    c = code > top ? top : (uint32_t)code;
  }
  return (neg << 7) | c;
}

// An FP8 value (E4M3 or E5M2, the byte's low 8 bits) as binary16, as NV.Num.cvt: exact; NaN the canonical 0x7fff.
__device__ inline uint32_t f8ToF16(uint32_t byte, bool e4m3) {
  const uint32_t neg = (byte >> 7) & 1u, mag = byte & 0x7fu;
  float v;
  if (e4m3) {
    if (mag == 0x7fu) return 0x7fffu;
    const uint32_t e = mag >> 3, m = mag & 7u;
    v = e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9);
  } else {
    const uint32_t e = mag >> 2, m = mag & 3u;
    if (e == 31u) return m ? 0x7fffu : (neg ? 0xfc00u : 0x7c00u);
    v = e ? ldexpf((float)(4u + m), (int)e - 17) : ldexpf((float)m, -16);
  }
  return __half_as_ushort(__float2half_rn(neg ? -v : v));
}

// Element `s` of a row of `esz`-byte elements packed into words.
__device__ __forceinline__ uint32_t packedAt(const uint32_t* w, uint32_t s, uint32_t esz) {
  const uint32_t bit = 8 * esz * s;
  return esz == 4 ? w[s] : (w[bit / 32] >> (bit % 32)) & ((1u << (8 * esz)) - 1u);
}

// One output of a kind other than f16's: K products of A's row and B's column (packed, as stored)
// onto `acc`: a float kind's on `dp` (one block of the instruction's K: `tf32f32`'s 8, `f8f32`'s
// 32; a zero sum +0 where `posZero`), an integer kind's exactly, wrapped or clamped (`dotInt`).
template <int K>
__device__ inline uint32_t kindDot(const MmaJob& j, const uint32_t* a, const uint32_t* b, const Datapath& dp,
                                   const Codec& ca, const Codec& cb, uint32_t acc) {
  const uint32_t ea = elemBytes(j.ty), eb = elemBytes(j.tyB);
  if (isInt(j.ty)) {
    int64_t sum = (int32_t)acc;
#pragma unroll
    for (int s = 0; s < K; ++s) {
      const uint32_t x = packedAt(a, s, ea), y = packedAt(b, s, eb);
      sum += (int64_t)(j.ty == S8 ? (int32_t)(int8_t)x : (int32_t)x) * (j.tyB == S8 ? (int32_t)(int8_t)y : (int32_t)y);
    }
    if (j.sat) return (uint32_t)(int32_t)max((int64_t)INT32_MIN, min((int64_t)INT32_MAX, sum));
    return (uint32_t)sum;
  }
  uint32_t x[K], y[K];
#pragma unroll
  for (int s = 0; s < K; ++s) { x[s] = encode(ca, packedAt(a, s, ea)); y[s] = encode(cb, packedAt(b, s, eb)); }
  const uint32_t r = (uint32_t)blockAtN<K>(dp, x, y, acc);
  return j.posZero && r == 0x80000000u ? 0u : r;
}

// An MMA tile of a kind other than f16's (TF32, FP8 or 8-bit integer inputs: `tcgen05.mma` of
// `.kind::tf32`, `::f8f6f4`, `::i8`, warpgroup MMAs of them): A's rows and B's columns, 32 bytes
// each, staged as stored, each lane's outputs decoded from them (`own`: the lanes' accumulators,
// as `mmaTask`'s).
template <class Sync>
static __device__ __noinline__ void kindTask(const Ctx& x, const MmaJob& j, uint32_t* buf, uint32_t row0, uint32_t col0,
                                uint32_t nr, uint32_t nc, uint32_t r, uint32_t n, uint32_t* st, Sync sync,
                                uint32_t* own, bool aStaged = false) {
  const uint32_t ea = elemBytes(j.ty), eb = elemBytes(j.tyB), K = 32 / ea;
  uint32_t* A = st;
  uint32_t* B = st + 128;
  sync();
  // `aStaged`: A's rows are in the stage already (a warpgroup MMA's A from registers, `hgmmaRS`).
  for (uint32_t w = aStaged ? 8 * nr + r : r; w < 8 * (nr + nc); w += n) {
    const bool isA = w < 8 * nr;
    const uint32_t e = isA ? ea : eb, per = 4 / min(e, 4u), q = isA ? w : w - 8 * nr, mn = q / 8;
    uint32_t v = 0;
    for (uint32_t i = 0; i < per; ++i)
      v |= mmaRaw(x, j, isA, isA ? j.aRow0 + row0 + mn : col0 + mn, (int)((q % 8) * per + i)) << (8 * e * i);
    (isA ? A : B)[q] = v;
  }
  sync();
  const Codec ca = codecOf(j.ty), cb = codecOf(j.tyB);
  const Datapath dp = prepareF32(j.alignFrac, -133, j.outFrac, false, manOf(j.ty), manOf(j.tyB));
  for (uint32_t o = r; o < 16 * j.tileCols; o += n) {
    uint32_t i, k;
    tilePos(o, &i, &k);
    if (i >= nr || k >= nc) continue;
    const uint32_t v = 4 * ((col0 + k) / 8) + (o / 32) % 4;
    uint32_t* d = own ? own + v : mmaOut(x, j, buf, row0 + i, col0 + k);
    const uint32_t c = !j.acc ? 0u : own ? *d : __ldcg(d);
    *d = K == 8 ? kindDot<8>(j, A + 8 * i, B + 8 * k, dp, ca, cb, c) : kindDot<32>(j, A + 8 * i, B + 8 * k, dp, ca, cb, c);
  }
}

// Element (mn, k) of an FP6 or FP4 operand (`Tcgen05.Inst.op`), its bits, negated by the operand's
// sign: K-major in shared memory, 16 to a 16-byte chunk at bit `width · (k % 16)`, or packed (`mxf4*`)
// 32 to a chunk, two to a byte, low first; A in tensor memory one to a byte (an FP4 one in bits 2-5,
// an FP6 one in 0-5), or packed two to a byte, low first.
__device__ inline uint32_t subRaw(const Ctx& x, const MmaJob& j, bool isA, uint32_t mn, int k) {
  const uint32_t t = isA ? j.ty : j.tyB, w = subWidth(t), mask = (1u << w) - 1u;
  uint32_t v;
  if (isA && j.aTmem != NONE) {
    const uint32_t bits = j.packed ? 4 : 8, per = 32 / bits;
    const uint32_t lane = j.aTmem >> 16, col = (j.aTmem & 0xffffu) + (uint32_t)k / per;
    const uint32_t word = __ldcg((const unsigned*)tmemAt(
        x, j.pair && mn >= 128 ? ((x.clusterRank + 2) << 24) + tmemByte(lane + mn - 128, col)
                               : tmemByte(j.pair ? lane + mn : rowLane(j.M, lane, mn), col)));
    v = (word >> (bits * ((uint32_t)k % per))) & ((1u << bits) - 1u);
    if (bits == 8) v = (v >> (t == E2M1 ? 2 : 0)) & mask;
  } else {
    const uint32_t perChunk = j.packed ? 32 : 16;
    uint32_t split = isA ? j.aSplit : j.bSplit, rank = x.clusterRank;
    if (mn >= split) { mn -= split; rank += 1; }
    const uint32_t chunk = descAddr(isA ? j.da : j.db, true, (int)mn, (int)(16 * ((uint32_t)k / perChunk)), x.fault, 1);
    const uint32_t bit = w * ((uint32_t)k % perChunk);
    const uint8_t* p = sharedAt(x, (rank << 24) | chunk);
    uint32_t pair = shLoad(x, p + bit / 8, 1);
    if (bit % 8 + w > 8) pair |= shLoad(x, p + bit / 8 + 1, 1) << 8;
    v = (pair >> (bit % 8)) & mask;
  }
  if (isA ? j.negA : j.negB) v ^= 1u << (w - 1);
  return v;
}

// Scale factor `idx` of row `R` of A (`isA`) or of column `C` of B as row `R`'s lane quarter sees it
// (`Tcgen05.sfaByte`, `sfbByte`): a pair's rows from 128 on read the peer's tensor memory.
__device__ inline uint32_t sfByte(const Ctx& x, const MmaJob& j, bool isA, uint32_t R, uint32_t C, uint32_t idx) {
  const uint32_t a = isA ? j.sfa : j.sfb, l0 = a >> 16, c0 = a & 0xffffu, rr = R % 128;
  const uint32_t lane = isA ? l0 + rr : l0 + 32 * (rr / 32) + C % 32, col = isA ? c0 + rr / 32 : c0 + C / 32;
  const uint32_t b = tmemByte(lane, col);
  const uint32_t w = __ldcg((const unsigned*)tmemAt(x, R >= 128 ? ((x.clusterRank + 2) << 24) + b : b));
  return (w >> (8 * ((isA ? j.idA : j.idB) + idx))) & 0xffu;
}

// An operand code (`encode`) times a UE8M0 scale factor (`BlockFormat.value`): its exponent moved by
// the factor's, NaN under the NaN factor; zeros and an infinite element as they are.
__device__ __forceinline__ uint32_t scaleCode(uint32_t e, uint32_t s) {
  if (s == 0xffu) return 0x1000000u;
  if (e >> 23) return e;
  return (uint32_t)((int32_t)e + (((int32_t)s - 127) << 12));
}

// `Scaled.term`: a finite value `m · 2^e` (signed `m`) and its raw exponent; false for NaN.
struct STerm { int64_t m; int32_t e, raw; };
__device__ __forceinline__ bool termE2M1(uint32_t b, STerm* t) {
  const uint32_t ef = (b >> 1) & 3u, fr = b & 1u;
  const int64_t m = ef ? 2 + fr : fr;
  t->m = (b >> 3) & 1u ? -m : m;
  t->e = ef ? (int32_t)ef - 2 : -1;
  t->raw = t->e + 1;
  return true;
}
__device__ __forceinline__ bool termScale(uint32_t b, bool e4, STerm* t) {
  if (!e4) {
    if (b == 0xffu) return false;
    t->m = 1; t->e = (int32_t)b - 127; t->raw = t->e;
    return true;
  }
  b &= 0x7fu;
  const uint32_t ef = b >> 3, fr = b & 7u;
  if (ef == 15 && fr == 7) return false;
  t->m = ef ? 8 + fr : fr;
  t->e = ef ? (int32_t)ef - 10 : -9;
  t->raw = t->e + 3;
  return true;
}
// `m · 2^e` in units of `2^q`, toward zero (`Scaled.trunc`).
__device__ __forceinline__ __int128 sTrunc(__int128 m, int32_t e, int32_t q) {
  if (m == 0) return 0;
  if (e >= q) return e - q >= 100 ? (m < 0 ? -((__int128)1 << 100) : ((__int128)1 << 100)) : m * ((__int128)1 << (e - q));
  if (q - e >= 120) return 0;
  return m < 0 ? -((-m) >> (q - e)) : m >> (q - e);
}
// Units of `2^q` toward zero into binary32, `+0` for zero (`Scaled.toF32`).
__device__ inline uint32_t sToF32(__int128 u, int32_t q) {
  if (u == 0) return 0u;
  const bool neg = u < 0;
  unsigned __int128 mag = neg ? (unsigned __int128)(-u) : (unsigned __int128)u;
  int64_t e = q;
  while (mag >> 63) { mag >>= 1; e += 1; }
  const Datapath d = prepareF32(25, -133, 23, false, 0, 0);
  const uint32_t r = (uint32_t)roundOut(d, neg, (uint64_t)mag, e);
  return r == 0x80000000u ? 0u : r;
}

// `Scaled.dot`: `Σ a[k]·b[k]·sa[k / blk]·sb[k / blk] + c` over 64 E2M1 values (`a`, `b`, one to a
// byte) with scale factors of UE4M3 (`e4`, `nvfp4`: groups of 4) or UE8M0, `c` binary32 bits: the
// B200's block-scaled FP4 datapath (`NV.Num.Scaled`).
__device__ inline uint32_t scaledDot(const uint8_t* a, const uint8_t* b, const uint32_t* sa, const uint32_t* sb,
                                     uint32_t blk, bool e4, uint32_t c) {
  const uint32_t nan = 0x7fffffffu;
  int64_t pm[64];
  int32_t pe[64], praw[64], psr[64];
  for (int k = 0; k < 64; ++k) {
    STerm x, y, s, t;
    termE2M1(a[k], &x);
    termE2M1(b[k], &y);
    if (!termScale(sa[k / blk], e4, &s) || !termScale(sb[k / blk], e4, &t)) return nan;
    pm[k] = x.m * y.m * s.m * t.m;
    pe[k] = x.e + y.e + s.e + t.e;
    praw[k] = x.raw + y.raw + s.raw + t.raw;
    psr[k] = s.raw + t.raw;
  }
  const uint32_t cef = (c >> 23) & 0xffu, cfr = c & 0x7fffffu;
  const bool cneg = c >> 31;
  if (cef == 0xffu) return cfr ? nan : (cneg ? 0xff800000u : 0x7f800000u);
  const int64_t cm0 = cef ? (int64_t)(cfr | 0x800000u) : (int64_t)cfr;
  const int64_t cm = cneg ? -cm0 : cm0;
  const int32_t ce = cef ? (int32_t)cef - 150 : -149, craw = ce + 23;
  bool anyP = false;
  int32_t r = 0, sMax = 0;
  bool anyS = false;
  for (int k = 0; k < 64; ++k)
    if (pm[k]) {
      if (!anyP || praw[k] > r) r = praw[k];
      if (!anyS || psr[k] > sMax) sMax = psr[k];
      anyP = anyS = true;
    }
  if (!anyP) return cm == 0 ? 0u : c;
  // The exact sum of products [g0, g1) at their smallest exponent.
  auto groupSum = [&](int g0, int g1, int64_t* m, int32_t* e) {
    bool any = false;
    int32_t e0 = 0;
    for (int k = g0; k < g1; ++k)
      if (pm[k] && (!any || pe[k] < e0)) { e0 = pe[k]; any = true; }
    int64_t sum = 0;
    if (any)
      for (int k = g0; k < g1; ++k)
        if (pm[k]) sum += pm[k] * ((int64_t)1 << (pe[k] - e0));
    *m = sum; *e = e0;
  };
  if (cm != 0 && craw >= r) {
    const int32_t q = craw - 35;
    __int128 u = sTrunc(cm, ce, q);
    for (int g = 0; g < 64; g += 16) { int64_t m; int32_t e; groupSum(g, g + 16, &m, &e); u += sTrunc(m, e, q); }
    return sToF32(u, q);
  }
  const int32_t q = max((cm != 0 ? max(r, craw) : r) - 39, sMax - 35);
  if (e4) {
    __int128 u = sTrunc(cm, ce, q);
    for (int g = 0; g < 64; g += 4) { int64_t m; int32_t e; groupSum(g, g + 4, &m, &e); u += sTrunc(m, e, q); }
    return sToF32(u, q);
  }
  __int128 bv[4];
  int32_t bs[4];
  bool hasS[4];
  const __int128 c0 = sTrunc(cm, ce, q);
  __int128 u = c0;
  for (int g = 0; g < 4; ++g) {
    int64_t m; int32_t e;
    groupSum(16 * g, 16 * g + 16, &m, &e);
    bool hasR = false;
    int32_t gr = 0;
    hasS[g] = false;
    bs[g] = 0;
    for (int k = 16 * g; k < 16 * g + 16; ++k)
      if (pm[k]) {
        if (!hasR || praw[k] > gr) gr = praw[k];
        if (!hasS[g] || psr[k] > bs[g]) bs[g] = psr[k];
        hasR = hasS[g] = true;
      }
    const int32_t q2 = hasR && cm != 0 && craw >= gr ? max(q, craw - 35) : q;
    bv[g] = sTrunc(m, e, q2) * ((__int128)1 << (q2 - q));
    u += bv[g];
  }
  const uint32_t out = sToF32(u, q);
  if ((out & 0x7fffffffu) == 0 || (out & 0x7fffffffu) >= 0x800000u) return out;
  // A subnormal result: the groups of a lower scale pair below 2^-174 drop out.
  const __int128 threshold = q < -174 ? ((__int128)1 << min(-174 - q, 120)) : 1;
  u = c0;
  for (int g = 0; g < 4; ++g) {
    const __int128 ab = bv[g] < 0 ? -bv[g] : bv[g];
    if (!(hasS[g] && bs[g] < sMax && ab < threshold)) u += bv[g];
  }
  return sToF32(u, q);
}

// The operand byte `scaledTask` stages for element (mn, k): an 8-bit element as stored (`mmaRaw`), an
// FP6 or FP4 one's bits (`subRaw`).
__device__ __forceinline__ uint32_t elemByte(const Ctx& x, const MmaJob& j, bool isA, uint32_t mn, int k) {
  return isSub(isA ? j.ty : j.tyB) ? subRaw(x, j, isA, mn, k) : mmaRaw(x, j, isA, mn, k);
}

// An MMA tile of FP6/FP4 operands or of a block-scaled kind (`tcgen05.mma .kind::f8f6f4` with
// sub-byte types, `::mxf8f6f4`, `::mxf4`, `::mxf4nvf4`): A's rows and B's columns staged one
// element a byte (K of them), each output then `f8f32`'s block (32 products: an UE8M0 factor moves
// each element's exponent, `BlockFormat.value`) or `scaledDot` (64 packed FP4 products).
template <class Sync>
static __device__ __noinline__ void scaledTask(const Ctx& x, const MmaJob& j, uint32_t* buf, uint32_t row0,
                                               uint32_t col0, uint32_t nr, uint32_t nc, uint32_t r, uint32_t n,
                                               uint32_t* st, Sync sync, uint32_t* own) {
  const uint32_t K = j.kdim, W = K / 4;
  uint32_t* A = st;
  uint32_t* B = st + 16 * W;
  sync();
  for (uint32_t w = r; w < W * (nr + nc); w += n) {
    const bool isA = w < W * nr;
    const uint32_t q = isA ? w : w - W * nr, mn = q / W, k0 = 4 * (q % W);
    const uint32_t row = isA ? j.aRow0 + row0 + mn : col0 + mn;
    uint32_t v = 0;
    for (uint32_t i = 0; i < 4; ++i) v |= elemByte(x, j, isA, row, (int)(k0 + i)) << (8 * i);
    (isA ? A : B)[q] = v;
  }
  sync();
  const Codec ca = codecOf(j.ty), cb = codecOf(j.tyB);
  const Datapath dp = prepareF32(25, -133, 23, false, manOf(j.ty), manOf(j.tyB));
  for (uint32_t o = r; o < 16 * j.tileCols; o += n) {
    uint32_t i, k;
    tilePos(o, &i, &k);
    if (i >= nr || k >= nc) continue;
    const uint32_t v = 4 * ((col0 + k) / 8) + (o / 32) % 4;
    uint32_t* d = own ? own + v : mmaOut(x, j, buf, row0 + i, col0 + k);
    const uint32_t c = !j.acc ? 0u : own ? *d : __ldcg(d);
    const uint8_t* ar = (const uint8_t*)(A + W * i);
    const uint8_t* br = (const uint8_t*)(B + W * k);
    const uint32_t R = row0 + i, C = col0 + k;
    if (j.packed) {
      uint32_t sa[4], sb[4];
      for (uint32_t q = 0; q < j.vec; ++q) { sa[q] = sfByte(x, j, true, R, C, q); sb[q] = sfByte(x, j, false, R, C, q); }
      *d = scaledDot(ar, br, sa, sb, 64 / j.vec, j.sfE4, c);
      continue;
    }
    uint32_t xs[32], ys[32];
    const uint32_t sa = j.scaled ? sfByte(x, j, true, R, C, 0) : 0, sb = j.scaled ? sfByte(x, j, false, R, C, 0) : 0;
    for (int s2 = 0; s2 < 32; ++s2) {
      xs[s2] = encode(ca, ar[s2]);
      ys[s2] = encode(cb, br[s2]);
      if (j.scaled) { xs[s2] = scaleCode(xs[s2], sa); ys[s2] = scaleCode(ys[s2], sb); }
    }
    const uint32_t res = (uint32_t)blockAtN<32>(dp, xs, ys, c);
    *d = res == 0x80000000u ? 0u : res;
  }
}

// MMA task `t`, a tile, run by `n` lanes of one warp (`r` this lane's rank, `sync` the warp's
// barrier) with its operands decoded once into the warp's stage `st`; `aKept`: the stage holds the
// tile's A already (the warp's previous task was the same rows'). `own`: the lanes'
// accumulators, when the issuing warp runs a warpgroup MMA's task whole (its outputs are the lanes'
// own values, `tilePos`).
template <class Sync>
static __device__ __noinline__ void mmaTask(const Ctx& x, const MmaJob& j, uint32_t* buf, uint32_t t, uint32_t r, uint32_t n,
                               uint32_t* st, Sync sync, uint32_t* own, bool aKept) {
  const int man = j.ty == BF16 ? 7 : 10;
  const Codec c = j.ty == BF16 ? codecIeee(8, 7) : codecIeee(5, 10);
  const Datapath dp = prepareF32(25, -133, 23, false, man, man);
  const uint32_t blocks = (j.cols + j.tileCols - 1) / j.tileCols;
  const uint32_t row0 = 16 * (t / blocks), col0 = j.tileCols * (t % blocks);
  const uint32_t nr = min(16u, j.rows - row0), nc = min(j.tileCols, j.cols - col0);
  // A whole warp on a GPU whose `mma.sync` computes as this datapath does: each 16 x 8 block of
  // the tile one `mma.sync.m16n8k16`, its fragments the lanes' (`tilePos`: block-major, as
  // `accPos`), rows and columns past the tile's edge zero and not stored.
#if LIFT_JOBS_MMA >= 2
  if (j.meta != NONE) {
    sparseTask(x, j, buf, row0, col0, nr, nc, r, n, st, sync, c, dp);
    return;
  }
  if (j.scaled || j.packed || isSub(j.ty) || isSub(j.tyB)) {
    scaledTask(x, j, buf, row0, col0, nr, nc, r, n, st, sync, own);
    return;
  }
#endif
  if (j.ty > BF16) {
    kindTask(x, j, buf, row0, col0, nr, nc, r, n, st, sync, own);
    return;
  }
  if (n == 32 && nativeMma(MmaModel{16, 25, -133}, false)) {
    const uint32_t g = r / 4, q = r % 4;
    uint32_t a[4];
    for (int h = 0; h < 4; ++h) {
      const uint32_t i = g + 8 * (h % 2);
      const int k = 2 * q + 8 * (h / 2);
      a[h] = i < nr ? mmaRaw(x, j, true, j.aRow0 + row0 + i, k) | mmaRaw(x, j, true, j.aRow0 + row0 + i, k + 1) << 16 : 0u;
    }
    for (uint32_t c0 = 0; c0 < j.tileCols; c0 += 8) {
      uint32_t b[2], d[4];
      const uint32_t col = c0 + g;
      for (int h = 0; h < 2; ++h) {
        const int k = 2 * q + 8 * h;
        b[h] = col < nc ? mmaRaw(x, j, false, col0 + col, k) | mmaRaw(x, j, false, col0 + col, k + 1) << 16 : 0u;
      }
      for (int v = 0; v < 4; ++v) {
        const uint32_t i = g + 8 * (v / 2), k = c0 + 2 * q + v % 2;
        d[v] = 0u;
        if (j.acc && i < nr && k < nc)
          d[v] = own ? own[4 * ((col0 + k) / 8) + v] : __ldcg(mmaOut(x, j, buf, row0 + i, col0 + k));
      }
      mma16816(j.ty == BF16, a, b, d);
      for (int v = 0; v < 4; ++v) {
        const uint32_t i = g + 8 * (v / 2), k = c0 + 2 * q + v % 2;
        if (i >= nr || k >= nc) continue;
        if (own) own[4 * ((col0 + k) / 8) + v] = d[v];
        else *mmaOut(x, j, buf, row0 + i, col0 + k) = d[v];
      }
    }
    return;
  }
  uint32_t* A = st;
  uint32_t* B = st + 256;
  sync();
  if (j.aK && j.bK && j.aTmem == NONE) {
    // K-major: a lane eight elements of a row at a time.
    for (uint32_t u = aKept ? 2 * nr + r : r; u < 2 * (nr + nc); u += n) {
      const uint32_t row = u / 2, k0 = 8 * (u % 2);
      if (row < nr) mmaRow8(x, j, true, j.aRow0 + row0 + row, (int)k0, c, A + 16 * row + k0);
      else mmaRow8(x, j, false, col0 + row - nr, (int)k0, c, B + 16 * (row - nr) + k0);
    }
  } else {
    for (uint32_t e = aKept ? 16 * nr + r : r; e < 16 * (nr + nc); e += n) {
      if (e < 16 * nr) A[e] = mmaElem(x, j, true, j.aRow0 + row0 + e / 16, (int)(e % 16), c);
      else B[e - 16 * nr] = mmaElem(x, j, false, col0 + (e - 16 * nr) / 16, (int)((e - 16 * nr) % 16), c);
    }
  }
  sync();
  for (uint32_t o = r; o < 16 * j.tileCols; o += n) {
    uint32_t i, k;
    tilePos(o, &i, &k);
    if (i >= nr || k >= nc) continue;
    if (own) {
      uint32_t v = 4 * ((col0 + k) / 8) + (o / 32) % 4;
      own[v] = (uint32_t)blockAtN<16>(dp, A + 16 * i, B + 16 * k, j.acc ? own[v] : 0u);
    } else {
      uint32_t* d = mmaOut(x, j, buf, row0 + i, col0 + k);
      *d = (uint32_t)blockAtN<16>(dp, A + 16 * i, B + 16 * k, j.acc ? __ldcg(d) : 0u);
    }
  }
}

// Up to 16 bytes from `s` to `d`: one move when whole and both are aligned, else byte by byte.
// Loads from the L2 (another SM may have written them, the issuer's or a helper's); plain stores,
// which keep this SM's L1 coherent with them.
__device__ __forceinline__ void copy16(uint8_t* d, const uint8_t* s, uint32_t n) {
  if (n == 16 && ((uintptr_t)d & 15) == 0 && ((uintptr_t)s & 15) == 0) *(uint4*)d = __ldcg((const uint4*)s);
  else for (uint32_t b = 0; b < n; ++b) d[b] = __ldcg(s + b);
}

// A box copy's rows per task: about 4 KB of them, at least one.
__device__ __forceinline__ uint32_t rowsPerTask(const BoxShape& b) { return max(1u, COPY_TASK_BYTES / max(b.rowBytes, 1u)); }

// Copy task `t` by `n` lanes (`r` this lane's rank): 4 KB of bytes, or the box's rows in as many
// bytes, a lane a 16-byte unit of a row at a time, or one lane a row at a time.
static __device__ __noinline__ void copyTask(const Ctx& x, const CopyJob& j, uint32_t t, uint32_t r, uint32_t n) {
  if (j.kind == 2) {
    const uint32_t lo = t * COPY_TASK_BYTES, hi = min(j.size, lo + COPY_TASK_BYTES);
    for (uint32_t b = lo + 16 * r; b < hi; b += 16 * n) copy16(j.dst + b, j.src + b, min(16u, hi - b));
    return;
  }
  const TensorMapView& m = j.m;
  const BoxShape bs = boxShape(m);
  const uint32_t per = rowsPerTask(bs), units = (bs.rowBytes + 15) / 16;
  const uint32_t row0 = t * per, rows = min(per, bs.rows - row0), off0 = j.smem & 0xffffffu;
  uint8_t* own = sharedAt(x, j.smem) - off0;  // the window holding the box
  // A load's destination windows.
  auto each = [&](auto f) {
    if (j.kind != 0 || !(j.ranks & 0x10000u)) { f(own); return; }
    for (uint32_t k = 0; k < 16; ++k)
      if ((j.ranks >> k) & 1u) f(sharedAt(x, (k << 24) | off0) - off0);
  };
  // Unit `b0` (its byte in the row) of row `row` (`inb`: inside the tensor, at `base`): a 16-byte
  // move when whole, else element by element (`TensorMap.tile`: elements outside the tensor read
  // as zeros and are not stored; the swizzle permutes whole 16-byte units).
  auto unit = [&](uint32_t row, uint32_t b0, bool inb, int64_t base) {
    const uint32_t nb = min(16u, bs.rowBytes - b0), lin = off0 + row * bs.pitch + b0;
    const int64_t x0 = (int64_t)j.c[0] + b0 / m.esz, x1 = x0 + nb / m.esz;
    if (inb && x0 >= 0 && x1 <= (int64_t)m.dims[0] && (lin & 15) == 0 && m.swizzle != 5) {
      uint8_t* g = gptr(x, (uint64_t)(base + x0 * m.esz));
      const uint32_t off = tmaSwizzle(m.swizzle, lin);
      if (j.kind == 0 && m.tf32) {
        // Whole 4-byte elements (`esz` 4), aligned in both memories here.
        uint32_t v[4];
        for (uint32_t q = 0; q < nb / 4; ++q) v[q] = toTf32(__ldcg((const uint32_t*)g + q));
        each([&](uint8_t* w) { for (uint32_t q = 0; q < nb / 4; ++q) ((uint32_t*)(w + off))[q] = v[q]; });
      } else if (j.kind == 0) each([&](uint8_t* w) { copy16(w + off, g, nb); });
      else copy16(g, own + off, nb);
      return;
    }
    for (uint32_t e = b0 / m.esz; e < (b0 + nb) / m.esz; ++e) {
      const int64_t xe = (int64_t)j.c[0] + e;
      const bool in = inb && xe >= 0 && xe < (int64_t)m.dims[0];
      const uint32_t off = tmaSwizzle(m.swizzle, off0 + row * bs.pitch + e * m.esz);
      uint8_t* g = in ? gptr(x, (uint64_t)(base + xe * m.esz)) : nullptr;
      if (j.kind == 0 && m.tf32) {
        uint32_t v = 0;
        for (int b = 0; b < 4; ++b) v |= in ? (uint32_t)__ldcg(g + b) << (8 * b) : 0u;
        v = toTf32(v);
        each([&](uint8_t* w) { for (int b = 0; b < 4; ++b) w[off + b] = (uint8_t)(v >> (8 * b)); });
        continue;
      }
      for (int b = 0; b < m.esz; ++b) {
        if (j.kind == 0) {
          const uint8_t v = in ? __ldcg(g + b) : 0;
          each([&](uint8_t* w) { w[off + b] = v; });
        } else if (in) {
          g[b] = __ldcg(own + off + b);
        }
      }
    }
  };
  // One lane (an issuer running a task itself): row by row, a whole row of up to 16 units loaded
  // before it is stored, so its loads are in flight together.
  if (n == 1) {
    for (uint32_t row = row0; row < row0 + rows; ++row) {
      int64_t base;
      const bool inb = boxRow(m, bs, j.c, row, &base);
      const uint32_t lin = off0 + row * bs.pitch;
      const int64_t x0 = j.c[0], x1 = x0 + bs.rowBytes / m.esz;
      uint8_t* g = inb ? gptr(x, (uint64_t)(base + x0 * m.esz)) : nullptr;
      if (inb && x0 >= 0 && x1 <= (int64_t)m.dims[0] && (lin & 15) == 0 && bs.rowBytes % 16 == 0 && units <= 16 && m.swizzle != 5 &&
          ((uintptr_t)g & 15) == 0) {
        uint4 v[16];
#pragma unroll
        for (uint32_t k = 0; k < 16; ++k)
          if (k < units) v[k] = __ldcg((const uint4*)(j.kind == 0 ? g + 16 * k : own + tmaSwizzle(m.swizzle, lin + 16 * k)));
#pragma unroll
        for (uint32_t k = 0; k < 16; ++k)
          if (k < units) {
            if (j.kind == 0) {
              const uint4 u = m.tf32 ? toTf32(v[k]) : v[k];
              each([&](uint8_t* w) { *(uint4*)(w + tmaSwizzle(m.swizzle, lin + 16 * k)) = u; });
            }
            else *(uint4*)(g + 16 * k) = v[k];
          }
        continue;
      }
      for (uint32_t b0 = 0; b0 < bs.rowBytes; b0 += 16) unit(row, b0, inb, base);
    }
    return;
  }
  for (uint32_t u = r; u < rows * units; u += n) {
    const uint32_t row = row0 + u / units;
    int64_t base;
    const bool inb = boxRow(m, bs, j.c, row, &base);
    unit(row, 16 * (u % units), inb, base);
  }
}

template <class Sync>
__device__ inline void runTask(const Job& j, uint32_t t, uint32_t r, uint32_t n, uint32_t* st, Sync sync,
                               uint32_t* own, bool aKept = false) {
#if LIFT_JOBS_MMA
  if (j.kind == 0) mmaTask(j.x, j.mma, j.buf, t, r, n, st, sync, own, aKept);
#endif
#if LIFT_JOBS_COPY
  if (j.kind != 0) copyTask(j.x, j.copy, t, r, n);
#endif
}

// The next task of slot `s`'s job of generation `gen`, if one is left.
__device__ inline int claimTask(Slot* s, unsigned long long gen, uint32_t tasks) {
  unsigned long long c = ldAcq(&s->claim);
  while ((c >> 32) == gen && (uint32_t)c < tasks) {
    unsigned long long old = atomicCAS(&s->claim, c, c + 1);
    if (old == c) return (int)(uint32_t)c;
    c = old;
  }
  return -1;
}

// The issuer runs job `j`, which each of its `n` lanes (`mask`; `r`, this lane's rank) built alike
// in warp `warp`: with no helpers, every task itself; else published on the ring, its tasks claimed
// beside the helpers when `work`, and waited for. `back(mine)` then runs on every lane, `mine`
// the tasks below 64 the issuer ran itself.
template <class Sync, class Back>
static __device__ __noinline__ void runJob(const Ctx& x, const Job& j, uint32_t warp, uint32_t r, uint32_t n, uint32_t mask,
                              Sync sync, uint32_t* own, bool work, Back back) {
  // No helpers: a copy job, or an MMA into tensor memory, of more than one task published in the
  // warp's slot, its tasks claimed beside the CTA's warps that wait on an mbarrier meanwhile
  // (`helpCta`), and waited for.
  if (x.helpers == 0 && x.selfHelp && (j.kind == 1 || (j.kind == 0 && j.mma.toTmem && !own)) && j.tasks > 1 && n == 1) {
    Slot* s = x.slots + x.cta * LIFT_WARPS + warp;
    s->job = j;
    s->done = 0;
    const unsigned long long gen = (ldAcq(&s->claim) >> 32) + 1;
    stRel(&s->claim, gen << 32);
    // The issuer is one lane, a waiting warp 32: it runs a task itself only once no warp has
    // claimed one for four naps.
    uint32_t self = 0, idle = 0;
    for (unsigned long long c; (uint32_t)(c = ldAcq(&s->claim)) < j.tasks;) {
      if (idle >= 4) {
        const int t = claimTask(s, gen, j.tasks);
        if (t < 0) break;
        runTask(j, (uint32_t)t, 0, 1, x.stage, sync, own);
        ++self;
        idle = 0;
        continue;
      }
      __nanosleep(256);
      idle = ldAcq(&s->claim) == c ? idle + 1 : 0;
    }
    for (unsigned ns = 32; ldAcq(&s->done) + self < j.tasks; ns = min(2 * ns, 256u)) __nanosleep(ns);
    // Closed: a waiting warp that reads the claim now finds no task.
    stRel(&s->claim, (gen << 32) | 0xffffffffull);
    back(0);
    return;
  }
  // A copy job runs on its issuer alone even beside helpers: run by helpers, the lifted Mosaic
  // recurrence kernels' results varied from run to run (a race between their copies and the kernels'
  // own waits not yet found), and an MMA's software tiles, not its copies, are what helpers speed up.
  if (x.helpers == 0 || j.kind == 1) {
    // In order, so a row of tiles decodes its A once.
    const uint32_t blocks = j.kind == 0 ? (j.mma.cols + j.mma.tileCols - 1) / j.mma.tileCols : 1;
    for (uint32_t t = 0; t < j.tasks; ++t) runTask(j, t, r, n, x.stage, sync, own, t % blocks != 0);
    return;
  }
  const uint32_t slot = x.cta * LIFT_WARPS + warp, leader = __ffs(mask) - 1;
  Slot* s = x.slots + slot;
  unsigned long long gen = 0;
  // What the issuing lanes wrote for the job (a warpgroup MMA's starting accumulators in `buf`) is
  // the helpers' before it is published: each lane's writes fenced, then every lane past them.
  __threadfence();
  sync();
  if (r == 0) {
    s->job = j;
    s->done = 0;
    gen = (ldAcq(&s->claim) >> 32) + 1;
    stRel(&s->claim, gen << 32);
    const unsigned long long pos = atomicAdd(&x.pool->tail, 1ull);
    for (unsigned ns = 32; pos - ldAcq(&x.pool->head) >= x.ringSize; ns = min(2 * ns, 1024u)) __nanosleep(ns);
    stRel(&x.ring[pos % x.ringSize], (pos << 20) | slot);
  }
  gen = __shfl_sync(mask, gen, leader);
  uint32_t self = 0;
  unsigned long long mine = 0;
  while (work) {
    int t = 0;
    if (r == 0) t = claimTask(s, gen, j.tasks);
    t = __shfl_sync(mask, t, leader);
    if (t < 0) break;
    runTask(j, (uint32_t)t, r, n, x.stage, sync, own);
    self += 1;
    if (t < 64) mine |= 1ull << t;
  }
  if (r == 0)
    for (unsigned ns = 32; ldAcq(&s->done) + self < j.tasks; ns = min(2 * ns, 256u)) __nanosleep(ns);
  sync();
  back(mine);
}

// A warp waiting on an mbarrier (`SYNCS.PHASECHK`, before it polls again) with lanes `act`, when the
// launch has no helpers: a task of a copy job or an MMA into tensor memory another warp of its
// CTA has published (`runJob`), if one is left, run by its lanes (an MMA's operands decoded into
// this warp's stage).
static __device__ __noinline__ void helpCta(const Ctx& x, uint32_t warp, uint32_t lane, uint32_t act) {
  if (x.helpers != 0 || !x.selfHelp) return;
  const uint32_t leader = __ffs(act) - 1, n = __popc(act), r = __popc(act & ((1u << lane) - 1));
  for (uint32_t w = 0; w < LIFT_WARPS; ++w) {
    if (w == warp) continue;
    Slot* s = x.slots + x.cta * LIFT_WARPS + w;
    unsigned long long c = 0;
    if (lane == leader) c = ldAcq(&s->claim);
    c = __shfl_sync(act, c, leader);
    if ((uint32_t)c == 0xffffffffu || (c >> 32) == 0) continue;
    const Job* j = &s->job;
    const uint32_t kind = __ldcg(&j->kind);
    if (kind != 1 && !(kind == 0 && __ldcg(&j->mma.toTmem))) continue;
    const uint32_t tasks = __ldcg(&j->tasks);
    while (true) {
      int t = 0;
      if (lane == leader) t = claimTask(s, c >> 32, tasks);
      t = __shfl_sync(act, t, leader);
      if (t < 0) break;
      Ctx jx;
      for (uint32_t k = 0; k < sizeof(Ctx) / 4; ++k) ((uint32_t*)&jx)[k] = __ldcg((const uint32_t*)&j->x + k);
      if (kind == 1) {
#if LIFT_JOBS_COPY
        CopyJob cj;
        for (uint32_t k = 0; k < sizeof(CopyJob) / 4; ++k) ((uint32_t*)&cj)[k] = __ldcg((const uint32_t*)&j->copy + k);
        copyTask(jx, cj, (uint32_t)t, r, n);
#endif
      } else {
#if LIFT_JOBS_MMA
        MmaJob mj;
        for (uint32_t k = 0; k < sizeof(MmaJob) / 4; ++k) ((uint32_t*)&mj)[k] = __ldcg((const uint32_t*)&j->mma + k);
        mmaTask(jx, mj, (uint32_t*)nullptr, (uint32_t)t, r, n, x.stage, [act] { __syncwarp(act); }, (uint32_t*)nullptr, false);
#endif
      }
      __threadfence();
      __syncwarp(act);
      if (lane == leader) atomicAdd(&s->done, 1u);
    }
    return;
  }
}

// A helper CTA's warps: the job at the ring's head, its tasks claimed one by one until none is
// left, then passed; asleep while the ring is empty; gone once every lifted warp has exited.
static __device__ __noinline__ void serve(const Ctx& x, uint32_t* smem) {
  const uint32_t threads = blockDim.x * blockDim.y * blockDim.z;
  const uint32_t flat = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const uint32_t lane = flat % 32, warp = flat / 32, n = min(32u, threads - 32 * warp);
  const uint32_t mask = n == 32 ? 0xffffffffu : (1u << n) - 1u;
  uint32_t* st = smem + warp * (STAGE_WORDS + JOB_WORDS);
  Job& jc = *(Job*)(st + STAGE_WORDS);
  auto sync = [&]() { __syncwarp(mask); };
  unsigned ns = 64;
  while (true) {
    unsigned long long h = 0, e = 0;
    unsigned live = 1;
    if (lane == 0) {
      h = ldAcq(&x.pool->head);
      e = ldAcq(&x.ring[h % x.ringSize]);
      if ((e >> 20) != h) live = ldAcq(&x.pool->live);
    }
    h = __shfl_sync(mask, h, 0);
    e = __shfl_sync(mask, e, 0);
    live = __shfl_sync(mask, live, 0);
    if ((e >> 20) != h) {
      if (live == 0) return;
      __nanosleep(ns);
      ns = min(2 * ns, 4096u);
      continue;
    }
    ns = 64;
    Slot* s = x.slots + (uint32_t)(e & 0xfffffu);
    unsigned long long c = 0;
    if (lane == 0) c = ldAcq(&s->claim);
    c = __shfl_sync(mask, c, 0);
    sync();
    for (uint32_t w = lane; w < sizeof(Job) / 8; w += n)
      ((unsigned long long*)&jc)[w] = __ldcg((const unsigned long long*)&s->job + w);
    sync();
    while (true) {
      int t = 0;
      if (lane == 0) t = claimTask(s, c >> 32, jc.tasks);
      t = __shfl_sync(mask, t, 0);
      if (t < 0) break;
      runTask(jc, (uint32_t)t, lane, n, st, sync, (uint32_t*)nullptr);
      __threadfence();
      sync();
      if (lane == 0) atomicAdd(&s->done, 1u);
    }
    if (lane == 0) atomicCAS(&x.pool->head, h, h + 1);
  }
}

// Elements (mn, k) and (mn, k + 1) of a 16-bit operand of this CTA's shared memory (`Desc.addr`),
// low first, negated if asked: one 4-byte load when K-major (the two adjacent, k even), else two.
__device__ inline uint32_t pairAt(const Ctx& x, uint64_t desc, bool kMajor, bool neg, uint32_t mn, int k) {
  const uint32_t own = x.clusterRank << 24, flip = neg ? 0x80008000u : 0u;
  if (kMajor) return shLoad(x, sharedAt(x, own | descAddr(desc, true, (int)mn, k, x.fault)), 4) ^ flip;
  return (shLoad(x, sharedAt(x, own | descAddr(desc, false, (int)mn, k, x.fault)), 2) |
          shLoad(x, sharedAt(x, own | descAddr(desc, false, (int)mn, k + 1, x.fault)), 2) << 16) ^ flip;
}

// `HGMMA.64xNx16.F32[.BF16]`, `HGMMA.64xNx8.F32.TF32`, `QGMMA.64xNx32.F32` and `IGMMA.64xNx32`
// from shared memory, by the whole warp (`wgmma.mma_async.sync.aligned`), each of the warpgroup's
// warps its 16 rows: one job of N/8 tiles of 16 x 8, whose outputs are the lanes' own values
// (`tilePos`). Thread `t` of the warpgroup holds row `16·(t/32) + (t%32)/4 + 8·((v/2) mod 2)`,
// column `2·(t%4) + v mod 2 + 8·(v/4)` of its value v (`accPos`), in `acc`, updated in place
// (`scaleD` false: from zero). Hopper's datapaths into f32 (`NV.Num.Hopper`): f16/bf16 in blocks of
// 16, TF32 of 8, 25 fraction bits aligned, the sum truncated to binary32; FP8 in blocks of 32, 13
// fraction bits aligned and kept; 8-bit integers exactly into s32.
template <int N>
static __device__ __noinline__ void hgmma(const Ctx& x, InType ty, uint64_t da, uint64_t db, bool aK, bool bK, bool negA,
                             bool negB, bool scaleD, uint32_t* acc, uint32_t lane, uint32_t warp, uint32_t mask,
                             InType tyB = F16) {
  if (ty <= BF16) tyB = ty;
  if (mask != 0xffffffffu) { if (lane == __ffs(mask) - 1) atomicOr(x.fault, 32u); return; }
  // On a GPU whose `mma.sync` computes as Hopper's warpgroup MMA does: this warp's 16 rows as N/8
  // `mma.sync.m16n8k16`, whose accumulator fragments are the lanes' values here (`accPos`), the
  // operands read from the descriptors' elements.
  if (ty <= BF16 && nativeMma(mmaModel(90, false), false)) {
    const uint32_t g = lane / 4, q = lane % 4, row0 = 16 * (warp % 4);
    uint32_t a[4];
    for (int r = 0; r < 4; ++r) a[r] = pairAt(x, da, aK, negA, row0 + g + 8 * (r % 2), 2 * q + 8 * (r / 2));
    for (uint32_t nb = 0; nb < N / 8; ++nb) {
      uint32_t b[2], d[4];
      for (int r = 0; r < 2; ++r) b[r] = pairAt(x, db, bK, negB, 8 * nb + g, 2 * q + 8 * r);
      for (int v = 0; v < 4; ++v) d[v] = scaleD ? acc[4 * nb + v] : 0u;
      mma16816(ty == BF16, a, b, d);
      for (int v = 0; v < 4; ++v) acc[4 * nb + v] = d[v];
    }
    return;
  }
  Job j;
  j.x = x; j.kind = 0; j.tasks = N / 8;
  j.buf = x.helpers ? x.acc + (x.cta * LIFT_WARPS + warp) * ACC_WORDS : nullptr;
  MmaJob& m = j.mma;
  m.da = da; m.db = db; m.aRow0 = 16 * (warp % 4); m.aSplit = NONE; m.bSplit = NONE;
  m.rows = 16; m.cols = N; m.tileCols = 8; m.dl = 0; m.dc = 0; m.M = 64;
  m.ty = (uint8_t)ty; m.aK = aK; m.bK = bK; m.negA = negA; m.negB = negB; m.acc = scaleD; m.toTmem = 0; m.pair = 0;
  m.scaled = 0; m.packed = 0;
  m.meta = NONE; m.aTmem = NONE; m.tyB = (uint8_t)tyB; m.sat = 0;
  m.alignFrac = ty >= E4M3 ? 13 : 25; m.outFrac = ty >= E4M3 ? 13 : 23; m.posZero = 0;
  // Value v of this lane is output `lane + 32·(v mod 4)` of block `v/4`.
  auto at = [&](uint32_t v) {
    uint32_t i, k;
    tilePos(lane + 32 * (v % 4), &i, &k);
    return j.buf + i * N + 8 * (v / 4) + k;
  };
  // The helpers' tiles start from the accumulators in `buf`.
  if (x.helpers && scaleD)
    for (uint32_t v = 0; v < N / 2; ++v) *at(v) = acc[v];
  auto sync = [&]() { __syncwarp(mask); };
  runJob(x, j, warp, lane, 32, mask, sync, acc, true, [&](unsigned long long mine) {
    for (uint32_t v = 0; v < N / 2; ++v)
      if (!((mine >> (v / 4)) & 1ull)) acc[v] = __ldcg(at(v));
  });
}

// `HGMMA.64xNx16.F32[.BF16] Rd, Ra, gdesc[...]` and `HGMMA.64xNx8.F32.TF32`: as `hgmma`, A from
// registers (`wgmma`'s RS form): this lane's four, each two halves of A's fragment (`Wgmma.aPos`,
// `mma.sync`'s), or with TF32 one value each, negated by the operand's sign. The warp runs every
// tile itself, A decoded once into its stage.
template <int N>
static __device__ __noinline__ void hgmmaRS(const Ctx& x, InType ty, const uint32_t* areg, uint64_t db, bool bK,
                               bool negA, bool negB, bool scaleD, uint32_t* acc, uint32_t lane, uint32_t warp,
                               uint32_t mask) {
  if (mask != 0xffffffffu) { if (lane == __ffs(mask) - 1) atomicOr(x.fault, 32u); return; }
  const uint32_t g = lane / 4, q = lane % 4;
  if (ty == TF32) {
    // Value v at row g + 8·(v mod 2), column q + 4·(v/2) (`Wgmma.aPos` of 32-bit values), staged as
    // stored, 8 words a row (`kindTask`'s A), each tile then decoded with B from its descriptor.
    uint32_t* st = x.stage;
    for (int v = 0; v < 4; ++v) st[8 * (g + 8 * (v % 2)) + q + 4 * (v / 2)] = areg[v] ^ (negA ? 0x80000000u : 0u);
    MmaJob m;
    m.da = 0; m.db = db; m.aRow0 = 0; m.aSplit = NONE; m.bSplit = NONE;
    m.rows = 16; m.cols = N; m.tileCols = 8; m.dl = 0; m.dc = 0; m.M = 64;
    m.ty = (uint8_t)TF32; m.tyB = (uint8_t)TF32; m.aK = 1; m.bK = bK; m.negA = 0; m.negB = negB; m.acc = scaleD;
    m.scaled = 0; m.packed = 0;
    m.toTmem = 0; m.pair = 0; m.ws = 0; m.sat = 0; m.meta = NONE; m.aTmem = NONE;
    m.alignFrac = 25; m.outFrac = 23; m.posZero = 0;
    for (uint32_t t = 0; t < N / 8; ++t)
      kindTask(x, m, (uint32_t*)nullptr, 0u, 8 * t, 16u, 8u, lane, 32u, st, [] { __syncwarp(); }, acc, true);
    return;
  }
  uint32_t a[4];
  for (int r = 0; r < 4; ++r) a[r] = areg[r] ^ (negA ? 0x80008000u : 0u);
  if (nativeMma(mmaModel(90, false), false)) {
    for (uint32_t nb = 0; nb < N / 8; ++nb) {
      uint32_t b[2], d[4];
      for (int r = 0; r < 2; ++r) b[r] = pairAt(x, db, bK, negB, 8 * nb + g, 2 * q + 8 * r);
      for (int v = 0; v < 4; ++v) d[v] = scaleD ? acc[4 * nb + v] : 0u;
      mma16816(ty == BF16, a, b, d);
      for (int v = 0; v < 4; ++v) acc[4 * nb + v] = d[v];
    }
    return;
  }
  const Codec c = ty == BF16 ? codecIeee(8, 7) : codecIeee(5, 10);
  uint32_t* st = x.stage;
  for (int v = 0; v < 8; ++v)
    st[16 * (g + 8 * ((v / 2) % 2)) + 2 * q + v % 2 + 8 * (v / 4)] = encode(c, (a[v / 2] >> (16 * (v % 2))) & 0xffffu);
  __syncwarp();
  MmaJob m;
  m.da = 0; m.db = db; m.aRow0 = 0; m.aSplit = NONE; m.bSplit = NONE;
  m.rows = 16; m.cols = N; m.tileCols = 8; m.dl = 0; m.dc = 0; m.M = 64;
  m.ty = (uint8_t)ty; m.tyB = (uint8_t)ty; m.aK = 1; m.bK = bK; m.negA = 0; m.negB = negB; m.acc = scaleD;
  m.scaled = 0; m.packed = 0;
  m.toTmem = 0; m.pair = 0; m.ws = 0; m.sat = 0; m.meta = NONE; m.aTmem = NONE;
  m.alignFrac = 25; m.outFrac = 23; m.posZero = 0;
  for (uint32_t t = 0; t < N / 8; ++t)
    mmaTask(x, m, (uint32_t*)nullptr, t, lane, 32, st, [] { __syncwarp(); }, acc, true);
}

// `UTCHMMA[.2CTA]`, `UTCQMMA`, `UTCIMMA`: one `tcgen05.mma` (`kind` 0: `.kind::f16`, f16, bf16
// or tf32 inputs into f32; 1: `::f8f6f4` of FP8 inputs, E4M3 and E5M2, into f32; 2: `::i8`, u8 and
// s8 into s32), A and B from shared memory, issued by one thread (`Tcgen05.Inst.op`): D = A·B
// (+ D), the B200's datapaths (`NV.Num.Blackwell`; `f16f32` Hopper's), in tiles of 16 x 16. `pair`: `.cta_group::2`, M 256 (rows
// and columns from 128 and N/2 on the peer, the next rank) or 128 (rows from 64, `mmaOut`'s Layout
// B). `meta`: sparse A's metadata (`tcgen05.mma.sp`, `sparseTask`), of `.cta_group::1`; 0, none.
// `aTmem`: A's `tcgen05` address when it is in tensor memory (`mmaRaw`); NONE, from `da`.
// Others set the fault flag.
static __device__ __noinline__ void utcmma(const Ctx& x, uint64_t da, uint64_t db, uint32_t d, uint32_t idesc, bool accumulate,
                              bool pair, uint32_t lane, uint32_t warp, bool ws = false, uint64_t zeroMask = 0,
                              uint32_t meta = 0, uint32_t kind = 0, uint32_t aTmem = NONE, uint32_t sfa = NONE,
                              uint32_t sfb = NONE, uint32_t vec = 0) {
  auto f = [&](int lo, int w) { return (idesc >> lo) & ((1u << w) - 1); };
  // `kind` 3 `.kind::mxf8f6f4`, 4 `::mxf4` or `::mxf4nvf4` (`UTCOMMA`): block-scaled, their factors at
  // `sfa`, `sfb`, `vec` a row; their descriptor `IDesc.decodeScaled`'s.
  const bool scaled = kind >= 3, packed = kind == 4;
  uint32_t dtype = scaled ? 1 : f(4, 2), atype = f(7, 3), btype = packed ? f(10, 2) : f(10, 3);
  bool negA = f(13, 1), negB = f(14, 1), transA = f(15, 1), transB = f(16, 1);
  uint32_t N = f(17, 6) << 3, M = scaled ? f(27, 2) << 7 : f(24, 5) << 4;
  const uint32_t idA = f(29, 2), idB = f(4, 2), sfCode = kind == 3 ? f(23, 1) : f(23, 2);
  const bool sfBad = scaled && (f(26, 1) || f(31, 1) || (packed && f(3, 1)) || (kind == 3 ? sfCode != 1 : sfCode > 1) ||
                                idA + vec > 4 || idB + vec > 4 || vec == 0 || idA % vec || idB % vec || ws ||
                                (pair ? M != 256 : M != 128) || sfa == NONE || sfb == NONE);
  // `.ws`: M 32, 64 or 128, N 64, 128 or 256, a zero-column mask that zeroes or shifts nothing.
  const bool wsBad = ws && (pair || (M != 32 && M != 64 && M != 128) || (N != 64 && N != 128 && N != 256) ||
                            ((zeroMask >> 39) & 1) || ((zeroMask >> 56) & 63));
  const bool sparse = f(2, 1);
  // The f8f6f4 kinds' types (Table 52): E4M3 0, E5M2 1, E2M3 3, E3M2 4, E2M1 5; `mxf4*`'s E2M1 1.
  auto f8 = [](uint32_t t) { return t <= 1 || (t >= 3 && t <= 5); };
  const bool spBad = sparse ? ws || pair || f(0, 2) > 1 || (meta >> 16) != (d >> 16) : meta != 0;
  // The kind's types (Table 51): f16 0, bf16 1, tf32 2, alike; E4M3 0, E5M2 1, in any mix; u8 0,
  // s8 1, in any mix. FP6 and FP4 inputs, an f16 D and `.satfinite` on a float kind fault.
  const bool typeBad = kind == 0 ? atype > 2 || btype != atype || dtype != 1 || f(3, 1)
                     : kind == 1 ? !f8(atype) || !f8(btype) || dtype != 1 || f(3, 1)
                     : kind == 3 ? !f8(atype) || !f8(btype)
                     : kind == 4 ? atype != 1 || btype != 1
                                 : atype > 1 || btype > 1 || dtype != 2 || negA || negB;
  // A in tensor memory: in D's lanes; not with `.ws` or a pair of M = 128. A shared-memory
  // descriptor's version (bits 46-48, "fixed constant 0b001") may be 0, taken as 1, as the engine
  // takes it (`Tcgen05.sdesc`, inferred): Mosaic GPU's descriptors (dew_gmm's) leave it 0.
  const bool aBad = aTmem != NONE && (ws || (pair && M == 128) || (aTmem >> 16) != (d >> 16));
  // FP6 and FP4 operands are K-major (`Inst.op`).
  const bool subBad = (kind == 1 || kind == 3) && ((atype >= 3 && transA) || (btype >= 3 && transB));
  // MN-major operands (PTX §9.7.18.10.3, Table 65): 32-bit ones (TF32) only with 128-byte swizzling of 32-byte
  // atomicity (descriptor mode 1), 8- and 16-bit ones with any swizzling but that; K-major ones with it are not
  // modelled (`Inst.op`).
  auto atom32 = [](uint64_t sd) { return ((sd >> 61) & 7) == 1; };
  const bool tf32 = kind == 0 && atype == 2;
  const bool swzBad = (aTmem == NONE && (transA ? tf32 != atom32(da) : atom32(da))) ||
                      (transB ? tf32 != atom32(db) : atom32(db));
  bool bad = wsBad || spBad || typeBad || aBad || sfBad || subBad || swzBad || (sparse && (kind != 0 || atype == 2)) ||
             (!scaled && f(30, 2)) ||
             (ws ? false : pair ? (M != 256 && M != 128) : (M != 64 && M != 128)) || N < 8 || N > 256 ||
             (aTmem == NONE && ((((da >> 61) & 7) & 1 && ((da >> 61) & 7) != 1) || ((da >> 46) & 7) > 1)) ||
             (((db >> 61) & 7) & 1 && ((db >> 61) & 7) != 1) || ((db >> 46) & 7) > 1;
  uint32_t dl = d >> 16, dc = d & 0xffffu;
  const uint32_t parts = (pair && M == 128) || (ws && M == 64) ? 2 : ws && M == 32 ? 4 : 1;
  if (bad || dc + N / parts > 512 || (M == 64 && !ws ? (dl != 0 && dl != 16) : dl != 0)) {
    atomicOr(x.fault, 32u);
    return;
  }
  Job j;
  j.x = x; j.kind = 0; j.buf = nullptr; j.tasks = (M / 16) * ((N + 15) / 16);
  MmaJob& m = j.mma;
  m.da = da; m.db = db; m.aRow0 = 0; m.aSplit = pair ? M / 2 : NONE; m.bSplit = pair ? N / 2 : NONE;
  m.rows = M; m.cols = N; m.tileCols = 16; m.dl = dl; m.dc = dc; m.M = M;
  auto ty = [&](uint32_t t) {
    return (uint8_t)(kind == 0 ? (t == 2 ? TF32 : t == 1 ? BF16 : F16)
                     : kind == 1 || kind == 3 ? (t == 1 ? E5M2 : t == 3 ? E2M3 : t == 4 ? E3M2 : t == 5 ? E2M1 : E4M3)
                     : kind == 4 ? E2M1 : (t == 1 ? S8 : U8));
  };
  m.ty = ty(atype); m.tyB = ty(btype); m.sat = scaled ? 0 : f(3, 1);
  m.scaled = scaled; m.packed = packed; m.kdim = packed ? 64 : 32; m.vec = (uint8_t)vec;
  m.idA = (uint8_t)idA; m.idB = (uint8_t)idB; m.sfE4 = packed && sfCode == 0; m.sfa = sfa; m.sfb = sfb;
  // The B200's datapaths: binary32 alignment; a zero FP8 sum +0 (`Blackwell.f8f32`).
  m.alignFrac = 25; m.outFrac = 23; m.posZero = kind == 1 || kind == 3;
  m.aK = !transA; m.bK = !transB; m.negA = negA; m.negB = negB;
  m.acc = accumulate; m.toTmem = 1; m.pair = pair; m.ws = ws;
  m.meta = sparse ? meta : NONE; m.sel = f(0, 2); m.aTmem = aTmem;
  runJob(x, j, warp, 0, 1, 1u << lane, [] {}, (uint32_t*)nullptr, false, [](unsigned long long) {});
  __threadfence();
}

// `UTCCP` (`Tcgen05.Cp.op`): source row `r`'s 16-byte chunks, those of row `r` of a K-major operand of
// bytes through the descriptor `sd`, each unpacked (`unpack` 1: sixteen 6-bit elements, one to a byte;
// 2: sixteen 4-bit ones, in bits 2-5 of theirs) and stored in each of the row's lanes from `dst`'s
// column on. `shape`: 0 `.128x256b`, 1 `.4x256b`, 2 `.128x128b`, 3 `.64x128b.warpx2::02_13`, 4
// `::01_23`, 5 `.32x128b.warpx4` (`CpShape.lanes`). `pair` copies the peer's shared memory into its
// tensor memory too. Complete when issued, as `utcmma`. Issued by one lane.
static __device__ __noinline__ void utccp(const Ctx& x, uint32_t dst, uint64_t sd, uint32_t shape, uint32_t unpack,
                                          bool pair) {
  const uint32_t rows = shape == 0 || shape == 2 ? 128 : shape == 1 ? 4 : shape <= 4 ? 64 : 32;
  const uint32_t n = shape <= 1 ? 2 : 1, c0 = dst & 0xffffu;
  if (c0 + 4 * n > 512 || ((sd >> 46) & 7) > 1 || ((sd >> 52) & 1) || ((sd >> 61) & 1)) {
    atomicOr(x.fault, 32u);
    return;
  }
  for (uint32_t cta = 0; cta < (pair ? 2u : 1u); ++cta)
    for (uint32_t r = 0; r < rows; ++r) {
      uint32_t ls[4], nl = 1;
      ls[0] = r;
      if (shape == 1) ls[0] = 32 * r;
      else if (shape == 3) { ls[1] = r + 64; nl = 2; }
      else if (shape == 4) { ls[0] = 64 * (r / 32) + r % 32; ls[1] = ls[0] + 32; nl = 2; }
      else if (shape == 5) { ls[1] = r + 32; ls[2] = r + 64; ls[3] = r + 96; nl = 4; }
      for (uint32_t j = 0; j < n; ++j) {
        const uint32_t a = descAddr(sd, true, (int)r, (int)(16 * j), x.fault, 1) & ~15u;
        const unsigned* src = (const unsigned*)sharedAt(x, ((x.clusterRank + cta) << 24) | a);
        uint32_t w[4];
        for (int q = 0; q < 4; ++q) w[q] = __ldcg(src + q);
        if (unpack) {
          const uint32_t bits = unpack == 1 ? 6 : 4, sh = unpack == 1 ? 0 : 2;
          const unsigned __int128 v = (unsigned __int128)w[0] | (unsigned __int128)w[1] << 32 |
                                      (unsigned __int128)w[2] << 64 | (unsigned __int128)w[3] << 96;
          for (int q = 0; q < 4; ++q) {
            uint32_t o = 0;
            for (int e = 0; e < 4; ++e)
              o |= ((uint32_t)(v >> (bits * (4 * q + e))) & ((1u << bits) - 1)) << sh << (8 * e);
            w[q] = o;
          }
        }
        for (uint32_t k = 0; k < nl; ++k) {
          const uint32_t b = tmemByte(ls[k], c0 + 4 * j);
          uint32_t* t = (uint32_t*)tmemAt(x, cta ? ((x.clusterRank + 2) << 24) + b : b);
          for (int q = 0; q < 4; ++q) t[q] = w[q];
        }
      }
    }
  __threadfence();
}

// `UTCSHIFT.DOWN` (`Tcgen05.shiftOp`): at `dst`'s column and the seven after, in each lane quarter,
// lane `32 q + i` takes lane `32 q + i + 1`'s word for i < 31, the quarter's last lane its own; the
// peer's tensor memory too with `pair`. Issued by one lane.
static __device__ __noinline__ void utcshift(const Ctx& x, uint32_t dst, bool pair) {
  const uint32_t l0 = dst >> 16, c0 = dst & 0xffffu;
  if (l0 % 32 || l0 >= 128 || c0 + 8 > 512) { atomicOr(x.fault, 32u); return; }
  for (uint32_t cta = 0; cta < (pair ? 2u : 1u); ++cta)
    for (uint32_t q = 0; q < 4; ++q)
      for (uint32_t i = 0; i < 31; ++i)
        for (uint32_t c = 0; c < 8; ++c) {
          const uint32_t to = tmemByte(32 * q + i, c0 + c), from = tmemByte(32 * q + i + 1, c0 + c);
          const uint32_t peer = (x.clusterRank + 2) << 24;
          *(uint32_t*)tmemAt(x, cta ? peer + to : to) = *(const uint32_t*)tmemAt(x, cta ? peer + from : from);
        }
  __threadfence();
}

// `UTMALDG`: the box into shared memory at `smem` (zeros outside the tensor), of this CTA or, with
// bit 16 of `ranks` (`.MULTICAST`), of each cluster rank its bits 0-15 name, at `smem`'s offset; then
// a complete-tx of its bytes on the mbarrier at `mbar` (at its offset in each). Issued by one lane.
// A copy's coordinates in the map's byte view (`decodeMap`): dimension 0's halved for the dense
// 4-bit type, an odd one (a box starting mid-byte) a fault.
__device__ inline bool mapCoords(const Ctx& x, const TensorMapView& m, const int32_t* coords, int32_t* c) {
  for (int i = 0; i < 5; ++i) c[i] = coords[i];
  if (m.pack0 == 1) return true;
  if (coords[0] % 2 != 0) { atomicOr(x.fault, 8u); return false; }
  c[0] = coords[0] / 2;
  return true;
}

static __device__ __noinline__ void tmaLoad(const Ctx& x, const TensorMapView& m, const int32_t* coords, uint32_t smem,
                               uint32_t mbar, uint32_t ranks, uint32_t lane, uint32_t warp) {
  if (!m.ok) return;
  const BoxShape b = boxShape(m);
  Job j;
  j.x = x; j.kind = 1; j.buf = nullptr;
  j.tasks = (b.rows + rowsPerTask(b) - 1) / rowsPerTask(b);
  CopyJob& c = j.copy;
  c.m = m; c.kind = 0; c.smem = smem; c.ranks = ranks;
  if (!mapCoords(x, m, coords, c.c)) return;
  runJob(x, j, warp, 0, 1, 1u << lane, [] {}, (uint32_t*)nullptr, true, [](unsigned long long) {});
  __threadfence();
  const int64_t bytes = (int64_t)b.rows * b.rowBytes;
  if (!(ranks & 0x10000u)) mbAtomic(MB(x, mbar), 2, 0, bytes, false, x.fault);
  else
    for (uint32_t k = 0; k < 16; ++k)
      if ((ranks >> k) & 1u) {
        // `.2CTA` (bit 17): each destination's complete-tx to the member of its CTA pair with the
        // mbarrier's rank parity (`AsyncSem.loadMulticast`).
        const uint32_t sr = (ranks & 0x20000u) ? k / 2 * 2 + ((mbar >> 24) & 1u) : k;
        mbAtomic(MB(x, (sr << 24) | (mbar & 0xffffffu)), 2, 0, bytes, false, x.fault);
      }
}

// `UGETNEXTWORKID.{SELFCAST|BROADCAST} [resp], [mbar]` (`clusterlaunchcontrol.try_cancel`, `NV.SASS.Async
// .getNextWorkId`): every request fails, as the model's (every cluster is launched): 16 zero bytes at
// `resp` (in each cluster CTA's shared memory with `broadcast`), each a complete-tx of 16 on the mbarrier at
// `mbar`'s offset in that CTA. Issued by one lane.
static __device__ __noinline__ void getNextWorkId(const Ctx& x, uint32_t resp, uint32_t mbar, bool broadcast) {
  if (resp % 16) { atomicOr(x.fault, 32u); return; }
  for (uint32_t k = 0; k < (broadcast ? x.clusterSize : 1u); ++k) {
    const uint32_t r = broadcast ? (k << 24) | (resp & 0xffffffu) : resp;
    const uint32_t m = broadcast ? (k << 24) | (mbar & 0xffffffu) : mbar;
    uint32_t* d = (uint32_t*)sharedAt(x, r);
    for (int q = 0; q < 4; ++q) d[q] = 0u;
    __threadfence();
    mbAtomic(MB(x, m), 2, 0, 16, false, x.fault);
  }
}

// `UTMASTG`: the box's elements inside the tensor from shared memory at `smem`. Issued by one lane.
static __device__ __noinline__ void tmaStore(const Ctx& x, const TensorMapView& m, const int32_t* coords, uint32_t smem,
                                uint32_t lane, uint32_t warp) {
  if (!m.ok) return;
  const BoxShape b = boxShape(m);
  Job j;
  j.x = x; j.kind = 1; j.buf = nullptr;
  j.tasks = (b.rows + rowsPerTask(b) - 1) / rowsPerTask(b);
  CopyJob& c = j.copy;
  c.m = m; c.kind = 1; c.smem = smem; c.ranks = 0;
  if (!mapCoords(x, m, coords, c.c)) return;
  runJob(x, j, warp, 0, 1, 1u << lane, [] {}, (uint32_t*)nullptr, true, [](unsigned long long) {});
  __threadfence();
}

// `UTMAREDG.nD.op`: each element of the box in shared memory at `smem` reduced into the tensor, `op`
// as `redElem`'s, the element type the map's (`tensorRedType`: u32 any; s32, u64 add, min, max; u64
// and, or, xor; s64 min, max; f32 add; f16 and bf16 add); elements outside the tensor are skipped, as
// a store's (`TensorMap.tile`). Complete when issued. Issued by one lane.
static __device__ __noinline__ void tmaRed(const Ctx& x, const TensorMapView& m, const int32_t* coords, uint32_t smem,
                                           int op) {
  if (!m.ok) return;
  if (m.pack0 != 1) { atomicOr(x.fault, 8u); return; }
  const BoxShape b = boxShape(m);
  const uint32_t off0 = smem & 0xffffffu;
  const uint8_t* own = sharedAt(x, smem) - off0;
  for (uint32_t row = 0; row < b.rows; ++row) {
    int64_t base;
    if (!boxRow(m, b, coords, row, &base)) continue;
    for (uint32_t e = 0; e < b.cnt[0]; ++e) {
      const int64_t xe = (int64_t)coords[0] + e;
      if (xe < 0 || xe >= (int64_t)m.dims[0]) continue;
      uint8_t* g = gptr(x, (uint64_t)(base + xe * m.esz));
      const uint8_t* s = own + tmaSwizzle(m.swizzle, off0 + row * b.pitch + e * m.esz);
      switch (m.dt) {
        case 2: redElem<unsigned>((unsigned*)g, *(const unsigned*)s, op); break;
        case 3:
          if (op <= 2) redElem<int>((int*)g, *(const int*)s, op);
          else atomicOr(x.fault, 8u);
          break;
        case 4:
          if (op <= 2 || op >= 5) redElem<unsigned long long>((unsigned long long*)g, *(const unsigned long long*)s, op);
          else atomicOr(x.fault, 8u);
          break;
        case 5:
          if (op == 1) atomicMin((long long*)g, *(const long long*)s);
          else if (op == 2) atomicMax((long long*)g, *(const long long*)s);
          else atomicOr(x.fault, 8u);
          break;
        case 6:
          if (op == 0) atomicAdd((__half*)g, *(const __half*)s);
          else atomicOr(x.fault, 8u);
          break;
        case 7: case 8:
          if (op == 0) atomicAdd((float*)g, *(const float*)s);
          else atomicOr(x.fault, 8u);
          break;
        case 10:
          if (op == 0) atomicAdd((__nv_bfloat16*)g, *(const __nv_bfloat16*)s);
          else atomicOr(x.fault, 8u);
          break;
        default: atomicOr(x.fault, 8u);
      }
    }
  }
  __threadfence();
}

// Bulk copies (`UBLKCP`, `NV.SASS.Async.ublkcp`): `size` bytes from `src` to `dst` (shared to shared
// across the cluster, global to shared, or shared to global), complete when issued; then, unless
// `mbar` is NONE, a complete-tx of the bytes on the mbarrier at `mbar`. Issued by one lane.
static __device__ __noinline__ void bulkCopy(const Ctx& x, uint8_t* dst, const uint8_t* src, uint32_t size, uint32_t mbar,
                                uint32_t lane, uint32_t warp) {
  Job j;
  j.x = x; j.kind = 1; j.buf = nullptr; j.tasks = (size + COPY_TASK_BYTES - 1) / COPY_TASK_BYTES;
  CopyJob& c = j.copy;
  c.kind = 2; c.dst = dst; c.src = src; c.size = size;
  runJob(x, j, warp, 0, 1, 1u << lane, [] {}, (uint32_t*)nullptr, true, [](unsigned long long) {});
  __threadfence();
  if (mbar != NONE) mbAtomic(MB(x, mbar), 2, 0, (int64_t)size, false, x.fault);
}

}  // namespace lift

// ---------------------------------------------------------------------------------------------
// The lifted kernel's frame.

#ifndef LIFT_UREGS
#define LIFT_UREGS 64  // the uniform registers a kernel lifted before lift.py counted them names
#endif

// The launch's CTAs come first in the (one-dimensional) grid, its helper CTAs after (`serve`); a
// CTA's coordinates are its index's in the launch's grid (`Ctx.gx`, `gy`).
#define PROLOGUE                                                                                 \
  extern __shared__ uint32_t lift_dyn[];                                                         \
  if (blockIdx.x >= ctx0.ctas) { lift::serve(ctx0, lift_dyn); return; }                         \
  __shared__ uint32_t s_live[LIFT_WARPS];                                                        \
  LIFT_BARS                                                                                      \
  const uint32_t tidx = threadIdx.x, tidy = threadIdx.y, tidz = threadIdx.z;                     \
  const uint32_t flat = tidx + blockDim.x * (tidy + blockDim.y * tidz);                          \
  const uint32_t lane = flat % 32, warp = flat / 32;                                             \
  const uint32_t cta = lift::ctaOf(ctx0, ctx0.ctaBase + blockIdx.x);                             \
  const uint32_t ctaX = cta % ctx0.gx, ctaY = (cta / ctx0.gx) % ctx0.gy, ctaZ = cta / (ctx0.gx * ctx0.gy); \
  lift::Ctx ctx = ctx0;                                                                          \
  ctx.cta = cta;                                                                                 \
  ctx.stage = lift_dyn + warp * (lift::STAGE_WORDS + lift::JOB_WORDS);                           \
  ctx.shared = ctx0.sharedAll + (uint64_t)(cta - ctx0.windowBase) * ctx0.sharedBytes;           \
  {                                                                                              \
    uint32_t _bx = ctaX - ctaX % ctx0.cx, _by = ctaY - ctaY % ctx0.cy, _bz = ctaZ - ctaZ % ctx0.cz; \
    ctx.clusterRank = ctaX % ctx0.cx + ctx0.cx * (ctaY % ctx0.cy + ctx0.cy * (ctaZ % ctx0.cz));    \
    ctx.clusterBase = _bx + ctx0.gx * (_by + ctx0.gy * _bz);                                       \
  }                                                                                              \
  uint32_t cgaPhase = 0; bool cgaArrived = false;                                               \
  ctx.tmem = ctx0.tmemAll + (uint64_t)(cta - ctx0.windowBase) * lift::TMEM_BYTES;               \
  uint32_t r[256], urf[LIFT_UREGS];                                                              \
  uint32_t breg[16];                                                                             \
  uint32_t barResult = 0; /* the last BAR.RED's answer, B2R.RESULT's */                          \
  uint8_t lmem[LIFT_LOCAL];                                                                      \
  bool p[8], upf[8];                                                                             \
  for (int _i = 0; _i < 256; ++_i) r[_i] = 0;                                                    \
  for (int _i = 0; _i < LIFT_UREGS; ++_i) urf[_i] = 0;                                           \
  for (int _i = 0; _i < 8; ++_i) { p[_i] = false; upf[_i] = false; }                             \
  if (lane == 0) {                                                                               \
    uint32_t _n = blockDim.x * blockDim.y * blockDim.z - warp * 32;                              \
    s_live[warp] = _n >= 32 ? 0xffffffffu : ((1u << _n) - 1u);                                   \
  }                                                                                              \
  __syncthreads();                                                                               \
  uint32_t act = s_live[warp];

#define EPILOGUE return;
// A thread's exit; the warp's last lane out takes the warp out of the live warps (`warpExit`).
// In chunks (lift.py's print_chunked) a lane leaving a chunk's call takes itself out of the call's lanes; else nothing.
#ifndef LIFT_LEAVE
#define LIFT_LEAVE
#endif
#define LIFT_EXIT { TRACE(0xffffffffu); if (atomicAnd(&LIVE, ~(1u << lane)) == (1u << lane)) lift::warpExit(ctx, cgaArrived ? cgaPhase : 0xffffffffu); LIFT_LEAVE return; }

// Uniform registers and predicates: each thread's own copy, written by every executing lane with
// the same value (a lane that does not execute a uniform write keeps its old value).
#define UR(i) (urf[(i)])
#define URW(i, e) do { uint32_t _v = (e); urf[(i)] = _v; } while (0)
#define UP(i) (upf[(i)])
#define UPW(i, e) do { bool _v = (e); upf[(i)] = _v; } while (0)
// B registers (`BSSY`'s lanes): each thread's own copy, so lanes that independent thread scheduling
// runs apart cannot overwrite each other's.
#define BREG(b) (breg[(b)])
// A kernel with `BREAK` or a collective `WARPSYNC` (lift.py's LIFT_SHARED_BARS): its convergence barriers'
// state shared by the warp's lanes (`bsync`), per barrier the lanes arrived at its `BSYNC` and those
// that broke out.
#if defined(LIFT_SHARED_BARS) && LIFT_SHARED_BARS
#define LIFT_BARS __shared__ uint32_t s_bar[LIFT_WARPS][16][2];
#else
#define LIFT_BARS
#endif
#define LIVE (s_live[warp])
#define C32(off) lift::ld32c(ctx, (uint32_t)(off))
// A shared address names the CTA by its cluster rank in bits 24 and up (`Exec.sharedAt`): the
// executing CTA's own rank for its own memory.
#define SH(a) (lift::sharedAt(ctx, (uint32_t)(a)))
// A CTA's own shared window is touched by the CTA alone, on one SM: its accesses are relaxed at CTA
// scope, which the SM's L1 serves (volatile accesses would go to the L2 every time). A cluster
// peer's window (distributed shared memory) is written from another SM: accesses to it are at GPU
// scope, so a load does not read a line the L1 kept from before the peer wrote it.
#define LIFT_OWN(p) ((uint64_t)((const uint8_t*)(p) - ctx.shared) < ctx.sharedBytes)
// A statement expression, not a lambda: NVVM's -O0 (the accelerated mode's) emits a lambda as a function of its
// own at every use, a third of a kernel's PTX.
#define LD_SH(T, PT, p) ({ T _v; const auto _lp = (p); \
  if (LIFT_OWN(_lp)) asm volatile("ld.relaxed.cta.global." PT " %0, [%1];" : "=r"(_v) : "l"(_lp) : "memory"); \
  else asm volatile("ld.relaxed.gpu.global." PT " %0, [%1];" : "=r"(_v) : "l"(_lp) : "memory"); _v; })
#define ST_SH(PT, p, v) do { if (LIFT_OWN(p)) asm volatile("st.relaxed.cta.global." PT " [%0], %1;" :: "l"(p), "r"(v) : "memory"); \
  else asm volatile("st.relaxed.gpu.global." PT " [%0], %1;" :: "l"(p), "r"(v) : "memory"); } while (0)
// Local memory: the thread's own window, from address 0 (the simulator's per-thread store).
#define LOC(a) (lmem + (a))
// `Exec.genericTarget`: a generic address in the shared window (SWINHI over a shared address), the
// thread's local window (its base in constant bank 0 at LIFT_LOCALWIN, 16 MB), or global memory.
#define GEN(a) ([&](uint64_t _a) -> uint8_t* {                                                   \
    if ((uint32_t)(_a >> 32) == SWINHI) return lift::sharedAt(ctx, (uint32_t)_a);                \
    uint64_t _lw = lift::U64(C32(LIFT_LOCALWIN), C32(LIFT_LOCALWIN + 4));                         \
    if (_lw != 0 && _a >= _lw && _a < _lw + (1ull << 24)) return lmem + (_a - _lw);               \
    return lift::gptr(ctx, _a);                                                                  \
  }((uint64_t)(a)))
#define G(a) lift::gptr(ctx, (a))
#define TRACE_AT (lift::TRACE_WORDS * (blockIdx.x * ((blockDim.x * blockDim.y * blockDim.z + 31) / 32) + warp))
#define TRACE(pc) do { if (ctx.trace) ctx.trace[TRACE_AT] = (pc); } while (0)
#define TRACE_WAIT(w, parity) do { if (ctx.trace) {                                                        \
    ctx.trace[TRACE_AT + 1] = (parity);                                                                   \
    ctx.trace[TRACE_AT + 2] = (uint32_t)((const uint8_t*)(w) - ctx.sharedAll); } } while (0)
#define FAULT (*ctx.fault)
// `Exec.sharedWindowHi`: the high word of generic shared addresses (`NV.Windows.shared`).
#define SWINHI 0x7ff1u
