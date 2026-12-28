// The accelerated mode's host side: run a lifted kernel (tools/lift/lift.py, compiled to a cubin)
// on one launch the simulator exported (`lake exe sim SPEC --export DIR`), compare its global
// memory afterwards with the simulator's byte for byte, and time it. Built once for every kernel:
// the kernel comes from its cubin (`lift_info`: the threads per CTA it was lifted for, whether it
// reads the clock, its parameter block's place in constant bank 0).
//
// Usage: lift-run CUBIN EXPORT_DIR [REPS] [--helpers N]
//   EXPORT_DIR holds meta.txt, const0.bin, global.bin (before) and final.bin (the simulator's after).
// Prints the mismatching bytes (0 means bit-exact), the first ones, and the kernel's time. A
// kernel that reads the clock and differs is CLOCK-DEPENDENT (exit 5), not a mismatch.
//   --helpers N: at most N helper CTAs (rt.cuh's work pool; default, every one the GPU holds
//   beside the launch's CTAs; 0, none).
//        lift-run CUBIN EXPORT_DIR --out
//   An accelerated backend's run: one run, its global memory after it written to out.bin, and to
//   out-module.bin the module segment's (meta.txt's moduleBase and moduleSize, module.bin before),
//   when there is one. Exits 4 on a fault.
//        lift-run --serve
//   The same runs for an accelerated backend, one process for all of them: a line `CUBIN DIR` on
//   stdin runs `CUBIN DIR --out` (its output to DIR/run.log) and answers `exit N`. Each cubin is
//   loaded once. Its device memory may instead stay on this GPU between runs (resident): lines
//     shm NAME BYTES        map the staging buffer the backend shares (POSIX shared memory)
//     seg S BASE SIZE       segment S (the backend's number) covers [BASE, BASE + SIZE),
//                           its bytes kept where the old and new ranges overlap, new bytes zero
//     put S OFF N           N bytes from the staging buffer to segment S at OFF
//     get S OFF N           N bytes of segment S at OFF to the staging buffer
//     run CUBIN DIR G M     run as above on resident segments G (allocations) and M (module data;
//                           DIR without global.bin and
//                           module.bin); the segments then hold the device's memory, which the
//                           backend reads back (`get`) only where it needs it
//     dirty S PAGE          which PAGE-byte pages of segment S the runs since the backend last
//                           knew it changed: a byte a page (1 changed) to the staging buffer
//   each answered `ok` (or `exit N` for a run; `fail` when a request cannot be met).
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <deque>
#include <poll.h>
#include <unistd.h>

// rt.cuh's types (`Ctx`, the work pool's) do not depend on the block size; its device functions
// are the kernel's, not this program's.
#define LIFT_THREADS 32
#include "rt.cuh"

static FILE* runLog = stdout;
static lift::MbEvent* mbEvents;  // NVGPU_LEAN_ACCEL_TRACE's mbarrier log (host side)
static unsigned long long* traceBad;  // its out-of-range global accesses (`Ctx.bad`)

// A failed CUDA call, in the run's log and on the harness's standard error (serve.log, whose tail a harness that stops
// reports): one that lost the context ends the harness, and its run's log, in a directory under the cache, was all
// that said why (an A10's CUTLASS d884gemm, "harness stopped: exit 1" with serve.log empty).
static void ckSay(const char* what, const char* file, int line) {
  fprintf(runLog, "CUDA %s at %s:%d\n", what, file, line);
  if (runLog != stderr) { fprintf(stderr, "lift-run: CUDA %s at %s:%d\n", what, file, line); fflush(stderr); }
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { ckSay(cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)
#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_ = "?"; cuGetErrorString(e_, &s_); \
  ckSay(s_, __FILE__, __LINE__); return 1; } } while (0)

static bool readFile(const std::string& p, std::vector<uint8_t>* v) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(runLog, "cannot read %s\n", p.c_str()); return false; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  v->resize(n > 0 ? (size_t)n : 0);
  bool ok = v->empty() || fread(v->data(), 1, v->size(), f) == v->size();
  fclose(f);
  if (!ok) fprintf(runLog, "cannot read %s\n", p.c_str());
  return ok;
}

using Meta = std::map<std::string, std::vector<unsigned long long>>;

static Meta readMetaFile(const std::string& p) {
  Meta m;
  std::ifstream f(p);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream s(line);
    std::string k; s >> k;
    if (k == "kernel") continue;
    unsigned long long v;
    while (s >> v) m[k].push_back(v);
  }
  return m;
}

// A meta.txt's lines, kept by its path and parsed again only when its bytes changed: the driver's
// resident launches of one shape reuse a directory whose meta.txt it does not rewrite, and parsing it
// cost each such run about as much as running a small kernel (reading its few hundred bytes does not).
static Meta readMeta(const std::string& p) {
  struct Kept { std::vector<uint8_t> bytes; Meta m; };
  static std::map<std::string, Kept> kept;
  std::vector<uint8_t> bytes;
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return Meta();  // the caller reports what it lacks, as for readMetaFile's empty map
  uint8_t buf[4096];
  for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) bytes.insert(bytes.end(), buf, buf + n);
  fclose(f);
  auto it = kept.find(p);
  if (it != kept.end() && it->second.bytes == bytes) return it->second.m;
  Meta m = readMetaFile(p);
  kept[p] = Kept{std::move(bytes), m};
  return m;
}

// Word `pairs[2i + 1]` at byte `pairs[2i]` of `base`, for every i below `n`.
__global__ void scatterWords(uint8_t* base, const uint32_t* pairs, uint32_t n) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    *(uint32_t*)(base + pairs[2 * i]) = pairs[2 * i + 1];
}

// A lifted kernel loaded from its cubin.
struct Kernel {
  CUmodule mod; CUfunction f; uint32_t threads, paramBase, paramBytes; bool clock, tmem; CUdeviceptr mblog, mbcount;
  // Its blocks a multiprocessor holds by dynamic shared memory, its limit set for that size once (`runDir`): the
  // kernel's own, so a module unloaded and another loaded whose function has the same handle sets and reads its own.
  mutable std::map<size_t, int> occupancy;
};

static int loadKernel(const std::string& cubin, Kernel* k) {
  CUmodule m;
  CU(cuModuleLoad(&m, cubin.c_str()));
  k->mod = m;
  CU(cuModuleGetFunction(&k->f, m, "lifted"));
  CUdeviceptr info; size_t n;
  CU(cuModuleGetGlobal(&info, &n, m, "lift_info"));
  uint32_t v[4];
  CU(cuMemcpyDtoH(v, info, sizeof v));
  k->threads = v[0]; k->clock = v[1] != 0; k->paramBase = v[2]; k->paramBytes = v[3];
  // Tensor memory only for a kernel that says it uses it (`lift_tmem`).
  CUdeviceptr tm;
  k->tmem = cuModuleGetGlobal(&tm, &n, m, "lift_tmem") == CUDA_SUCCESS;
  // The mbarrier log's pointer and count (NVGPU_LEAN_ACCEL_TRACE), when the cubin has them.
  if (cuModuleGetGlobal(&k->mblog, &n, m, "lift_mblog") != CUDA_SUCCESS ||
      cuModuleGetGlobal(&k->mbcount, &n, m, "lift_mbcount") != CUDA_SUCCESS)
    k->mblog = k->mbcount = 0;
  return 0;
}

// Device memory freed when the run ends.
// A run's device buffers, by role: kept between runs and grown when a run needs more, so a run
// allocates and frees nothing (a cudaFree waits for the device: ten of them a launch cost each launch
// of a short kernel more than the kernel). Every buffer is written before a run reads it.
static std::vector<std::pair<void*, size_t>> arenaKept;
struct Arena {
  int next = 0;
  template <class T> cudaError_t alloc(T** p, size_t n) {
    auto& kept = arenaKept;
    const int i = next++;
    if ((int)kept.size() <= i) kept.resize(i + 1, {nullptr, 0});
    n = n ? n : 1;
    if (kept[i].second < n) {
      if (kept[i].first) cudaFree(kept[i].first);
      kept[i] = {nullptr, 0};
      const size_t want = std::max(n, kept[i].second * 2);
      cudaError_t e = cudaMalloc(&kept[i].first, want);
      if (e != cudaSuccess) return e;
      kept[i].second = want;
    }
    *p = (T*)kept[i].first;
    return cudaSuccess;
  }
};

// The resident segments (`--serve`'s `seg`): device memory kept between runs, at the addresses
// their bases name, and beside it the bytes the backend last knew there (`seen`: its puts, and
// the segment as a `dirty` request found it), so `dirty` finds the pages runs changed since.
struct Segment { uint8_t* d = nullptr; uint8_t* seen = nullptr; uint64_t base = 0, size = 0; };

// Whether the context is gone: a failure every later call reports too (a kernel's fault), not one a call
// returned and that was answered for (an allocation the GPU had no room for, a launch's resources), whose error
// is cleared here. Only a lost context ends `--serve`: its exit takes every resident segment with it, and with
// them every later launch of the program (Dew's emulated attention and recurrence cells, 2026-12-26: a refused
// `seg` left its out-of-memory error for the next run's check, which ended the harness).
static bool contextLost() {
  cudaGetLastError();
  return cudaFree(nullptr) != cudaSuccess;
}

// flags[p]: whether page p (`page` bytes, a multiple of 16) of `a` differs from `b`'s.
__global__ void pageDiff(const uint8_t* a, const uint8_t* b, uint64_t size, uint64_t page, uint8_t* flags) {
  const uint64_t lo = (uint64_t)blockIdx.x * page, hi = lo + page < size ? lo + page : size;
  int differ = 0;
  for (uint64_t o = lo + 16ull * threadIdx.x; o < hi && !differ; o += 16ull * blockDim.x) {
    const uint4 x = *(const uint4*)(a + o), y = *(const uint4*)(b + o);
    differ = x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w;
  }
  differ = __syncthreads_or(differ);
  if (threadIdx.x == 0) flags[blockIdx.x] = (uint8_t)differ;
}
static std::map<unsigned, Segment> segs;

// Device memory at fixed addresses (a segment's base, its device's window) whose physical memory is mapped only where
// it is asked for (CUDA's virtual memory management): addresses reserved once (2 TiB), each granule backed when a range
// covering it is (`backTo`), zero, and kept. Backed whole, a segment's span of an emulated B200 whose program had
// reserved the device's size and mapped a little of it, before another range mapped whole (Rime's workspace), was
// 191.5 GB; reallocated and copied as it grew, its old and new copies together took four times its size.
struct GrowBuf {
  CUdeviceptr va = 0;
  size_t g = 0, mapped = 0;
  std::vector<uint8_t> on;  // per granule, whether it is backed
  std::vector<std::pair<CUmemGenericAllocationHandle, size_t>> chunks;
};
static std::map<unsigned, GrowBuf> growD, growSeen;
constexpr size_t kReserve = 2ull << 40;

static bool memProp(CUmemAllocationProp& prop) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  return true;
}

// `b`'s addresses reserved.
static bool reserve(GrowBuf& b) {
  CUmemAllocationProp prop;
  if (!b.g && (!memProp(prop) || cuMemGetAllocationGranularity(&b.g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS))
    b.g = 0;
  if (!b.g) return false;
  if (!b.va && cuMemAddressReserve(&b.va, kReserve, b.g, 0, 0) != CUDA_SUCCESS) b.va = 0;
  return b.va != 0;
}

// Whether byte `off` of `b` is backed.
static bool backed(const GrowBuf& b, uint64_t off) { return b.g && off / b.g < b.on.size() && b.on[off / b.g]; }

// Bytes [off, off + n) of `b` backed, the granules newly backed zero.
static bool backTo(GrowBuf& b, uint64_t off, uint64_t n) {
  if (n == 0) return true;
  CUmemAllocationProp prop;
  if (!reserve(b) || !memProp(prop) || off + n > kReserve) return false;
  const uint64_t k0 = off / b.g, k1 = (off + n + b.g - 1) / b.g;
  if (b.on.size() < k1) b.on.resize(k1, 0);
  CUmemAccessDesc access = {};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (uint64_t k = k0; k < k1;) {
    if (b.on[k]) { k++; continue; }
    uint64_t e = k;
    while (e < k1 && !b.on[e]) e++;
    const size_t bytes = (e - k) * b.g;
    const CUdeviceptr at = b.va + k * b.g;
    CUmemGenericAllocationHandle h;
    if (cuMemCreate(&h, bytes, &prop, 0) != CUDA_SUCCESS) return false;
    if (cuMemMap(at, bytes, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); return false; }
    if (cuMemSetAccess(at, bytes, &access, 1) != CUDA_SUCCESS || cudaMemset((void*)at, 0, bytes) != cudaSuccess) {
      cuMemUnmap(at, bytes);
      cuMemRelease(h);
      return false;
    }
    b.chunks.push_back({h, bytes});
    b.mapped += bytes;
    std::fill(b.on.begin() + k, b.on.begin() + e, 1);
    k = e;
  }
  return true;
}
static double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// A resident run left in flight (`--serve`): launched, its fault word on its way back into its staging slot,
// answered once that has arrived (`finish`), while the runs after it are read and launched. Waiting for each
// run before reading the next cost a launch-heavy program the whole host GPU's round trip a launch.
constexpr int kSlots = 4;
struct Deferred {
  int slot = -1;
  FILE* log = nullptr;
  std::string what;  // its cubin and directory, which a run still going names (`finish`)
  size_t oFault = 0, inBytes = 0;
  double tRead = 0, tMeta = 0, tFiles = 0, tSetup = 0;
  std::chrono::steady_clock::time_point t0;
};
// Per slot: the pinned staging a run uploads from and reads its fault word back into, and the event its
// read-back completes.
static uint8_t* slotHost[kSlots];
static size_t slotBytes[kSlots];
static cudaEvent_t slotDone[kSlots];
static bool slotBusy[kSlots];

// A deferred run's answer: its fault word, its phases in its run log (closed).
static int finish(Deferred& d) {
  // Waited for as cudaEventSynchronize would, polling; a run still going after NVGPU_LEAN_ACCEL_WARN seconds (120
  // unless set; 0 never) said on the harness's standard error (serve.log, whose tail a harness's death reports),
  // then every ten minutes. A lifted kernel that never ends (an XLA input-reduce fusion on the B200 and the A100,
  // to a cell's deadline) otherwise left no word of which one. Past the first second it polls every 10 ms rather
  // than spinning a core.
  {
    static const long warn = getenv("NVGPU_LEAN_ACCEL_WARN") ? atol(getenv("NVGPU_LEAN_ACCEL_WARN")) : 120;
    const auto t = std::chrono::steady_clock::now();
    long next = warn;
    cudaError_t q;
    while ((q = cudaEventQuery(slotDone[d.slot])) == cudaErrorNotReady) {
      const double s = msSince(t) / 1000;
      if (warn > 0 && s >= next) {
        fprintf(stderr, "lift-run: %s still running after %ld s\n", d.what.c_str(), next);
        fflush(stderr);
        next += 600;
      }
      if (s > 1) usleep(10000);
    }
    CK(q);
  }
  slotBusy[d.slot] = false;
  uint32_t fault;
  memcpy(&fault, slotHost[d.slot] + d.oFault, 4);
  const double total = msSince(d.t0);
  fprintf(d.log, "fault flags %#x\n", fault);
  fprintf(d.log, "phases: read %.3f ms (meta %.3f, files %.3f of %zu bytes), setup %.3f ms, run %.3f ms, out 0 ms\n",
          d.tRead, d.tMeta, d.tFiles, d.inBytes, d.tSetup, total - d.tRead - d.tSetup);
  if (d.log != stdout && d.log != stderr) fclose(d.log);
  return fault == 0 ? 0 : 4;
}

// `runDir`'s code for a launch the device had no room for (its threads' local memory): `--serve` makes room and runs
// it again.
constexpr int kLaunchNoRoom = 7;

static int runDir(const Kernel& k, const std::string& dir, bool out1, int reps, long long helpersMax,
                  bool onDevice = false, unsigned gSeg = 0, unsigned mSeg = 1, Deferred* defer = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  double tRead = 0, tSetup = 0, tRun = 0;
  auto meta = readMeta(dir + "/meta.txt");
  const double tMeta = msSince(t0);
  std::vector<uint8_t> const0, global, module, final_;
  // `onDevice`: the segments are on the device already (`--serve`'s `run`).
  if (!readFile(dir + "/const0.bin", &const0) || (!onDevice && !readFile(dir + "/global.bin", &global))) return 1;
  bool hasModule = meta.count("moduleBase") > 0;
  if (hasModule && !onDevice && !readFile(dir + "/module.bin", &module)) return 1;
  if (!out1 && !readFile(dir + "/final.bin", &final_)) return 1;
  // Compared only over one range: the simulator's result (final.txt's finalBase and finalSize, final.bin)
  // must cover exactly the memory the launch declares (meta.txt's globalBase and globalSize, global.bin).
  // Anything else is a different range, and nothing is run against it.
  if (!out1 && !onDevice) {
    auto fin = readMeta(dir + "/final.txt");
    const bool known = fin.count("finalBase") && fin.count("finalSize") && meta.count("globalBase") && meta.count("globalSize");
    const uint64_t gb = known ? meta["globalBase"][0] : 0, gs = known ? meta["globalSize"][0] : 0;
    const uint64_t fb = known ? fin["finalBase"][0] : 0, fs = known ? fin["finalSize"][0] : 0;
    if (!known || fb != gb || fs != gs || global.size() != gs || final_.size() != fs) {
      fprintf(runLog, "not the same range: declared base %#llx size %llu (global.bin %zu bytes), simulator's result "
              "base %#llx size %llu (final.bin %zu bytes)%s\n", (unsigned long long)gb, (unsigned long long)gs,
              global.size(), (unsigned long long)fb, (unsigned long long)fs, final_.size(),
              known ? "" : "; final.txt or meta.txt lacks the range");
      fprintf(runLog, "MISMATCH\n");
      return 3;
    }
  }
  const double tFiles = msSince(t0) - tMeta;
  dim3 grid(meta["grid"][0], meta["grid"][1], meta["grid"][2]);
  dim3 block(meta["block"][0], meta["block"][1], meta["block"][2]);
  const uint32_t threads = block.x * block.y * block.z, warps = (threads + 31) / 32;
  if (threads != k.threads) { fprintf(runLog, "block size %u, lifted for %u\n", threads, k.threads); return 1; }
  uint32_t cx = meta["cluster"][0], cy = meta["cluster"][1], cz = meta["cluster"][2];
  uint32_t csize = cx * cy * cz;
  // Each CTA's shared window starts 1024-aligned, as a CTA's shared memory does (its accesses'
  // alignment is the kernel's to keep within it).
  uint64_t sharedBytes = (meta["shared"][0] + 1023) / 1024 * 1024, globalBase = meta["globalBase"][0];
  uint64_t ctas = (uint64_t)grid.x * grid.y * grid.z;

  // The device's properties, read once (the call takes milliseconds).
  static cudaDeviceProp prop;
  static bool haveProp = false;
  if (!haveProp) {
    int dev; CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    haveProp = true;
  }
  tRead = msSince(t0);
  fprintf(runLog, "device %s sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  Arena arena;
  uint8_t *dGlobal, *dShared, *dConst; uint32_t* dFault;
  if (onDevice) {
    if (segs[gSeg].base != globalBase || segs[gSeg].size < meta["globalSize"][0]) {
      fprintf(runLog, "the resident allocations do not cover the launch's\n");
      return 1;
    }
    dGlobal = segs[gSeg].d;
  } else {
    CK(arena.alloc(&dGlobal, global.size()));
    CK(cudaMemcpy(dGlobal, global.data(), global.size(), cudaMemcpyHostToDevice));
  }

  lift::Ctx ctx{};
  ctx.sharedBytes = sharedBytes;
  ctx.globalDelta = (int64_t)((uint64_t)dGlobal - globalBase);
  ctx.hiBase = ~0ull;
  uint8_t* dModule = nullptr;
  if (hasModule && onDevice) {
    if (segs[mSeg].base != meta["moduleBase"][0] || segs[mSeg].size < meta["moduleSize"][0]) {
      fprintf(runLog, "the resident module data do not cover the launch's\n");
      return 1;
    }
    dModule = segs[mSeg].d;
    ctx.hiBase = meta["moduleBase"][0];
    ctx.hiDelta = (int64_t)((uint64_t)dModule - ctx.hiBase);
  } else if (hasModule) {
    CK(arena.alloc(&dModule, module.size() + 1));
    CK(cudaMemcpy(dModule, module.data(), module.size(), cudaMemcpyHostToDevice));
    ctx.hiBase = meta["moduleBase"][0];
    ctx.hiDelta = (int64_t)((uint64_t)dModule - ctx.hiBase);
  }
  ctx.paramBase = k.paramBase; ctx.paramBytes = k.paramBytes;
  // An export without the block's address (older) reads none there.
  ctx.paramAddr = meta.count("paramAddr") ? meta["paramAddr"][0] : 0;
  ctx.paramSpan = meta.count("paramAddr") ? (uint64_t)k.paramBytes + 128 : 0;
  ctx.clusterSize = csize;
  ctx.cx = cx; ctx.cy = cy; ctx.cz = cz; ctx.gx = grid.x; ctx.gy = grid.y;
  // A cluster's CTAs wait on each other (its barrier, its peers' shared memory): the whole grid is
  // launched cooperatively, so every CTA is resident at once, or the run refuses.
  uint64_t clusters = ctas / csize;
  const size_t dyn = (size_t)warps * lift::WARP_SMEM;
  // The kernel's dynamic shared memory limit and its occupancy, set and read once a kernel and size.
  auto oc = k.occupancy.find(dyn);
  if (oc == k.occupancy.end()) {
    CU(cuFuncSetAttribute(k.f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)dyn));
    int n = 0;
    CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&n, k.f, (int)threads, dyn));
    oc = k.occupancy.emplace(dyn, n).first;
  }
  const int perSM = oc->second;
  const uint64_t resident = (uint64_t)perSM * prop.multiProcessorCount;
  // A clustered grid this GPU cannot hold at once runs as launches of as many whole clusters as it holds,
  // one after another, each cooperative: a cluster launch has a cluster's CTAs run together, not the
  // grid's (an nvjet GEMM's 128 CTAs in clusters of 8, at one CTA per SM of an L4's 58).
  uint64_t wave = ctas;
  if (csize > 1 && resident < ctas) {
    wave = resident / csize * csize;
    if (wave == 0) {
      fprintf(runLog, "a cluster of %u CTAs does not fit at once (%d per SM)\n", csize, perSM);
      return 1;
    }
  }
  // The CTAs' shared windows (and tensor memory) in device memory, each CTA's its own: a grid whose windows would
  // take more than WINDOWS_BYTES runs as launches of as many CTAs as that holds (at least as many as the GPU holds
  // at once), one after another, each launch's windows the same memory, set up again before it (an A100 program's
  // 1 048 576-CTA fusion of 24 KB each asked 25.8 GB of an A10's 23.7). A clustered grid's launches are of whole
  // clusters, whose CTAs are not a range of the grid's: its windows are the whole grid's.
  constexpr uint64_t WINDOWS_BYTES = 1ull << 30;
  const uint64_t perCta = sharedBytes + (k.tmem ? lift::TMEM_BYTES : 0);
  uint64_t windows = ctas;
  if (csize == 1 && perCta * ctas > WINDOWS_BYTES) {
    windows = std::min(ctas, std::max<uint64_t>(std::max<uint64_t>(resident, 1), WINDOWS_BYTES / std::max<uint64_t>(perCta, 1)));
    wave = std::min(wave, windows);
  }
  const bool tiled = windows < ctas;
  CK(arena.alloc(&dShared, sharedBytes * windows));
  ctx.sharedAll = dShared;
  uint8_t* dTmem = nullptr;
  if (k.tmem) CK(arena.alloc(&dTmem, lift::TMEM_BYTES * windows));
  ctx.tmemAll = dTmem;
  // The work pool's helpers: the CTAs the GPU holds beside the launch's, which then must all be
  // resident (a cooperative launch). Fewer helpers than the launch's CTAs serve its issuers one
  // after another and hold them up (the TMA + wgmma GEMM's 128 CTAs with 4 helpers on a GH200: 300
  // ms against 30 without), so a grid that leaves fewer idle runs without.
  uint64_t helpers = wave == ctas && resident >= 2 * ctas ? resident - ctas : 0;
  if (helpersMax >= 0) helpers = std::min(helpers, (uint64_t)helpersMax);
  if (ctas + helpers > 0x7fffffffull) { fprintf(runLog, "a grid of %llu CTAs\n", (unsigned long long)(ctas + helpers)); return 1; }
  // Without helpers, a warp's copies are shared with its CTA's waiting warps through its slot
  // (`helpCta`), when the slots take at most 256 MB.
  const bool selfHelp = !helpers && ctas * warps * sizeof(lift::Slot) <= (256ull << 20);
  const uint64_t slots = helpers || selfHelp ? ctas * warps : 0;
  ctx.ctas = (uint32_t)ctas; ctx.helpers = (uint32_t)helpers; ctx.selfHelp = selfHelp;
  ctx.ringSize = (uint32_t)std::max<uint64_t>(2 * slots, 1);
  lift::Slot* dSlots; CK(arena.alloc(&dSlots, sizeof(lift::Slot) * std::max<uint64_t>(slots, 1)));
  // A warpgroup MMA's accumulator words, per slot, for its helpers alone (`mmaTask`'s `buf`): a grid run
  // without helpers takes none (a B300 program's 98 304-CTA elementwise fusion asked 6.4 GB of an A10's 24).
  uint32_t* dAcc; CK(arena.alloc(&dAcc, 4ull * lift::ACC_WORDS * std::max<uint64_t>(helpers ? slots : 0, 1)));
  unsigned long long* dRing; CK(arena.alloc(&dRing, 8ull * ctx.ringSize));
  ctx.slots = dSlots; ctx.acc = dAcc; ctx.ring = dRing;
  // NVGPU_LEAN_ACCEL_TRACE=N: a launch still running after N seconds is stopped, the branch targets its
  // warps last reached in the run log (a lifted kernel that hangs where the simulator does not).
  const char* traceEnv = getenv("NVGPU_LEAN_ACCEL_TRACE");
  const int traceSeconds = traceEnv ? atoi(traceEnv) : 0;
  const uint64_t traceWarps = (ctas + helpers) * warps, traceBytes = 4ull * lift::TRACE_WORDS * traceWarps;
  uint32_t* traceHost = nullptr;
  if (traceSeconds > 0) {
    CK(cudaHostAlloc((void**)&traceHost, traceBytes, cudaHostAllocMapped));
    memset(traceHost, 0, traceBytes);
    uint32_t* d; CK(cudaHostGetDevicePointer((void**)&d, traceHost, 0));
    ctx.trace = d;
    // Addresses outside the launch's memory (`gptr`), counted beside the host's GPU faulting on them.
    static unsigned long long* badHost = nullptr;
    if (!badHost) CK(cudaHostAlloc((void**)&badHost, 32, cudaHostAllocMapped));
    memset(badHost, 0, 32);
    unsigned long long* db; CK(cudaHostGetDevicePointer((void**)&db, badHost, 0));
    ctx.bad = db;
    traceBad = badHost;
    CK(arena.alloc(&ctx.scratch, 1u << 16));
    ctx.gLo = globalBase;
    ctx.gHi = globalBase + (onDevice ? segs[gSeg].size : global.size());
    ctx.hiEnd = hasModule ? ctx.hiBase + (onDevice ? segs[mSeg].size : module.size()) : ctx.hiBase;
    // Every mbarrier operation too (`lift_mblog`), from the count zeroed before each run.
    static lift::MbEvent* mbHost = nullptr;
    if (!mbHost) CK(cudaHostAlloc((void**)&mbHost, sizeof(lift::MbEvent) * lift::MB_LOG, cudaHostAllocMapped));
    lift::MbEvent* dm; CK(cudaHostGetDevicePointer((void**)&dm, mbHost, 0));
    if (k.mblog) {
      CU(cuMemcpyHtoD(k.mblog, &dm, sizeof dm));
      mbEvents = mbHost;
    }
  }
  // What a run writes before its launch, staged in pinned memory and uploaded with one asynchronous
  // copy (`run`): the constant block with a zero tail (a tensor map read from the parameter block's last
  // bytes reads zeros past them, as the simulator's `Core.stageGlobal`), the clusters' barriers, the
  // empty pool and a zero fault word, which the run reads back into the same staging.
  lift::Pool pool0{};
  pool0.live = (unsigned)(ctas * warps);
  const std::vector<unsigned long long> bars0(clusters, (unsigned long long)(csize * warps) << 20);
  auto up16 = [](size_t n) { return (n + 15) / 16 * 16; };
  const size_t oBars = up16(const0.size() + 256), oPool = oBars + up16(8 * clusters),
               oFault = oPool + up16(sizeof pool0), upBytes = oFault + 16;
  static uint8_t* hostOwn = nullptr;
  static size_t hostOwnBytes = 0;
  // A deferred run stages in a slot of its own (the runs before it may not have uploaded theirs yet); not while
  // tracing, whose run waits on the kernel itself.
  if (defer && (traceSeconds > 0 || !onDevice)) defer = nullptr;
  int slot = -1;
  if (defer) {
    for (int i = 0; i < kSlots && slot < 0; ++i)
      if (!slotBusy[i]) slot = i;
    if (slot < 0) defer = nullptr;
    else if (!slotDone[slot]) CK(cudaEventCreateWithFlags(&slotDone[slot], cudaEventDisableTiming));
  }
  uint8_t*& host = defer ? slotHost[slot] : hostOwn;
  size_t& hostBytes = defer ? slotBytes[slot] : hostOwnBytes;
  if (hostBytes < upBytes) {
    if (host) CK(cudaFreeHost(host));
    host = nullptr, hostBytes = 0;
    CK(cudaMallocHost((void**)&host, 2 * upBytes));
    hostBytes = 2 * upBytes;
  }
  memset(host, 0, upBytes);
  memcpy(host, const0.data(), const0.size());
  memcpy(host + oBars, bars0.data(), 8 * clusters);
  memcpy(host + oPool, &pool0, sizeof pool0);
  uint8_t* dUp; CK(arena.alloc(&dUp, upBytes));
  dConst = dUp;
  dFault = (uint32_t*)(dUp + oFault);
  ctx.const0 = dConst; ctx.fault = dFault;
  ctx.clusterBars = (unsigned long long*)(dUp + oBars);
  ctx.pool = (lift::Pool*)(dUp + oPool);
  const bool cooperative = csize > 1 || helpers > 0;
  fprintf(runLog, "%llu CTAs, %llu helper CTAs (%d per SM)", (unsigned long long)ctas, (unsigned long long)helpers, perSM);
  if (wave < ctas) fprintf(runLog, ", in launches of %llu", (unsigned long long)wave);
  fprintf(runLog, "\n");

  // Each CTA's reserved shared memory as the simulator starts it (`sharedInit<rank>`): its words
  // and their offsets, staged on the device once, written before every run (`scatterWords`).
  // A tiled grid's (`tiled`, no clusters: every CTA rank 0) for its first launch's CTAs, each launch taking as
  // many of them as it has CTAs: offsets in the launch's windows.
  std::vector<uint32_t> init;
  uint32_t initPerCta = 0;
  for (uint64_t c = 0; c < windows; ++c) {
    uint32_t x = c % grid.x, y = (c / grid.x) % grid.y, z = c / ((uint64_t)grid.x * grid.y);
    uint32_t rank = x % cx + cx * (y % cy + cy * (z % cz));
    auto it = meta.find("sharedInit" + std::to_string(rank));
    if (it == meta.end()) continue;
    for (size_t j = 0; j + 1 < it->second.size(); j += 2) {
      if (c * sharedBytes + it->second[j] > 0xfffffffcull) { fprintf(runLog, "shared windows past 4 GB\n"); return 1; }
      init.push_back((uint32_t)(c * sharedBytes + it->second[j]));
      init.push_back((uint32_t)it->second[j + 1]);
    }
  }
  if (windows) initPerCta = (uint32_t)(init.size() / 2 / windows);
  uint32_t* dInit; CK(arena.alloc(&dInit, 4 * init.size()));
  if (!init.empty()) CK(cudaMemcpy(dInit, init.data(), 4 * init.size(), cudaMemcpyHostToDevice));
  const uint32_t nInit = (uint32_t)(init.size() / 2);
  // A run: its starting state written and the kernel launched, all on one stream without waiting, then
  // its fault word read back and the stream waited for once (each synchronous copy or set cost a short
  // kernel's run as much again).
  static cudaEvent_t evA, evB;
  if (!evA) { CK(cudaEventCreate(&evA)); CK(cudaEventCreate(&evB)); }
  auto run = [&](float* ms) -> int {
    memset(host + oFault, 0, 4);  // a run before this one read its fault word back here
    CK(cudaMemcpyAsync(dUp, host, upBytes, cudaMemcpyHostToDevice, 0));
    // The windows' starting state: once for the grid, or before each launch of a tiled one (below).
    auto windowsInit = [&](uint64_t n) -> int {
      CK(cudaMemsetAsync(dShared, 0, sharedBytes * n, 0));
      const uint32_t words = tiled ? (uint32_t)(initPerCta * n) : nInit;
      if (words) {
        scatterWords<<<(words + 255) / 256, 256>>>(dShared, dInit, words);
        CK(cudaGetLastError());
      }
      if (dTmem) CK(cudaMemsetAsync(dTmem, 0, lift::TMEM_BYTES * n, 0));
      return 0;
    };
    if (!tiled && windowsInit(ctas)) return 1;
    if (traceHost && k.mbcount) CU(cuMemsetD32Async(k.mbcount, 0, 1, 0));
    // The pool empty: no job published (no ring entry's position matches), every slot at generation 0.
    CK(cudaMemsetAsync(dSlots, 0, sizeof(lift::Slot) * std::max<uint64_t>(slots, 1), 0));
    CK(cudaMemsetAsync(dRing, 0xff, 8ull * ctx.ringSize, 0));
    if (!defer) CK(cudaEventRecord(evA));
    // The grid's blocks from `base` (`Ctx.ctaBase`), `wave` of them a launch; the helpers after the one
    // launch of a grid that runs whole.
    for (uint64_t base = 0; base < ctas; base += wave) {
      lift::Ctx c = ctx;
      c.ctaBase = (uint32_t)base;
      c.ctas = (uint32_t)std::min(wave, ctas - base);
      if (tiled) {
        // This launch's CTAs [base, base + c.ctas) in the same windows: CTA `cta`'s the (cta - base)-th of them.
        if (windowsInit(c.ctas)) return 1;
        c.windowBase = (uint32_t)base;
      }
      void* args[] = {&c};
      const unsigned all = (unsigned)(c.ctas + helpers);
      const CUresult launched = cooperative
          ? cuLaunchCooperativeKernel(k.f, all, 1, 1, block.x, block.y, block.z, (unsigned)dyn, 0, args)
          : cuLaunchKernel(k.f, all, 1, 1, block.x, block.y, block.z, (unsigned)dyn, 0, args, nullptr);
      // Before any of the grid has run (nothing written yet), a launch with no room comes back to be run again.
      if (launched == CUDA_ERROR_OUT_OF_MEMORY && base == 0) {
        ckSay("out of memory for the launch's local memory", __FILE__, __LINE__);
        return kLaunchNoRoom;
      }
      CU(launched);
    }
    if (!defer) CK(cudaEventRecord(evB));
    CK(cudaMemcpyAsync(host + oFault, dFault, 4, cudaMemcpyDeviceToHost, 0));
    if (defer) {
      CK(cudaEventRecord(slotDone[slot], 0));
      return 0;
    }
    if (traceHost) {
      const auto t = std::chrono::steady_clock::now();
      while (cudaStreamQuery(0) == cudaErrorNotReady)
        if (std::chrono::steady_clock::now() - t > std::chrono::seconds(traceSeconds)) {
          // Per pc, the warps there (of the last wave launched: earlier ones finished); each warp not
          // out, the mbarrier it last waited on, read now (a copy on a stream of its own runs beside the
          // kernel).
          std::map<uint32_t, uint64_t> at;
          const uint32_t* tr = traceHost;
          for (uint64_t w = 0; w < traceWarps; ++w) at[tr[lift::TRACE_WORDS * w]]++;
          // Written out before any CUDA call below, and on standard error too (serve.log, whose tail a harness's
          // death reports): a copy beside the wedged kernel may itself never finish, and the table sat unflushed
          // in the run log (a B200 gemm cell's trace, its harness asleep in the copy's wait to the deadline).
          for (FILE* f : {runLog, stderr}) {
            fprintf(f, "%s: still running after %d s (NVGPU_LEAN_ACCEL_TRACE); warps by the last branch target reached:\n",
                    dir.c_str(), traceSeconds);
            for (const auto& [pc, n] : at) fprintf(f, "  %#06x: %llu\n", pc, (unsigned long long)n);
            fflush(f);
          }
          cudaStream_t side;
          CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
          // The fault flags so far (a refused operation that left its waiters waiting, `FAULT`).
          uint32_t faultNow = 0;
          CK(cudaMemcpyAsync(&faultNow, dFault, 4, cudaMemcpyDeviceToHost, side));
          CK(cudaStreamSynchronize(side));
          fprintf(runLog, "  fault flags so far %#x\n", faultNow);
          // Each mbarrier a stuck warp last waited on: the operations on it, in the order they took effect
          // (`MbEvent`; the log holds the launch's first MB_LOG).
          unsigned nEv = 0;
          if (k.mbcount) {
            CK(cudaMemcpyAsync(&nEv, (void*)k.mbcount, 4, cudaMemcpyDeviceToHost, side));
            CK(cudaStreamSynchronize(side));
          }
          std::map<unsigned long long, int> stuck;
          for (uint64_t w = 0; w < traceWarps; ++w) {
            const uint32_t* e = tr + lift::TRACE_WORDS * w;
            if (e[0] != 0xffffffffu && (e[1] || e[2])) stuck[(unsigned long long)dShared + e[2]] = 1;
          }
          fprintf(runLog, "  %u mbarrier operations\n", nEv);
          // A tiled grid's (`tiled`) windows are its last launch's: a CTA below is the n-th of that launch's.
          if (tiled) fprintf(runLog, "  (a CTA below: of the launch from CTA %llu)\n", (unsigned long long)((ctas - 1) / wave * wave));
          for (const auto& [at, one] : stuck) {
            fprintf(runLog, "  mbarrier at CTA %llu offset %#llx (kind 0 init, 1 arrive, 2 complete-tx):\n",
                    (at - (unsigned long long)dShared) / sharedBytes, (at - (unsigned long long)dShared) % sharedBytes);
            for (unsigned i = 0; i < std::min(nEv, lift::MB_LOG); ++i) {
              const lift::MbEvent& v = mbEvents[i];
              if (v.at == at)
                fprintf(runLog, "    block %u thread %u kind %u n %u tx %d -> %#018llx\n", v.block, v.thread, v.kind,
                        v.n, v.tx, v.word);
            }
          }
          for (uint64_t w = 0; w < traceWarps; ++w) {
            const uint32_t* e = tr + lift::TRACE_WORDS * w;
            if (e[0] == 0xffffffffu) continue;
            unsigned long long word = 0;
            const bool waited = e[2] != 0 || e[1] != 0;
            if (waited) {
              CK(cudaMemcpyAsync(&word, dShared + e[2], 8, cudaMemcpyDeviceToHost, side));
              CK(cudaStreamSynchronize(side));
            }
            fprintf(runLog, "  block %llu warp %llu at %#06x", (unsigned long long)(w / warps),
                    (unsigned long long)(w % warps), e[0]);
            if (waited)
              fprintf(runLog, ", last waited for parity %u of the mbarrier at CTA %llu offset %#x, now %#018llx",
                      e[1], (unsigned long long)(e[2] / sharedBytes), (unsigned)(e[2] % sharedBytes), word);
            fprintf(runLog, "\n");
          }
          fflush(runLog);
          _exit(6);
        } else usleep(10000);
    }
    CK(cudaStreamSynchronize(0));
    if (traceHost && traceBad[0])
      // In the run log and on stderr (a pipelined launch's run log is the next one's: the server's log keeps it).
      for (FILE* f : {runLog, stderr})
        fprintf(f, "%s: %llu global accesses outside the launch's memory, the first at %#llx by block %llu warp %llu "
                "(its last branch target %#06x)\n", dir.c_str(), traceBad[0], traceBad[1], traceBad[2] >> 32,
                traceBad[2] & 0xffffffffull,
                traceHost[lift::TRACE_WORDS * ((traceBad[2] >> 32) * warps + (traceBad[2] & 0xffffffffull))]);
    CK(cudaEventElapsedTime(ms, evA, evB));
    return 0;
  };

  tSetup = msSince(t0) - tRead;
  float first;
  if (const int c = run(&first)) return c == kLaunchNoRoom ? c : 1;
  if (defer) {
    slotBusy[slot] = true;
    defer->slot = slot;
    defer->log = runLog;
    defer->oFault = oFault;
    defer->inBytes = const0.size();
    defer->tRead = tRead, defer->tMeta = tMeta, defer->tFiles = tFiles, defer->tSetup = tSetup;
    defer->t0 = t0;
    return -1;
  }
  tRun = msSince(t0) - tRead - tSetup;
  uint32_t fault;
  memcpy(&fault, host + oFault, 4);
  if (onDevice) {
    fprintf(runLog, "fault flags %#x, kernel time %.3f ms\n", fault, first);
    fprintf(runLog, "phases: read %.3f ms (meta %.3f, files %.3f of %zu bytes), setup %.3f ms, run %.3f ms, out %.3f ms\n",
            tRead, tMeta, tFiles, const0.size(), tSetup, tRun, msSince(t0) - tRead - tSetup - tRun);
    return fault == 0 ? 0 : 4;
  }
  std::vector<uint8_t> out(global.size());
  CK(cudaMemcpy(out.data(), dGlobal, out.size(), cudaMemcpyDeviceToHost));
  if (out1) {
    auto save = [&](const std::string& name, const std::vector<uint8_t>& h) {
      std::ofstream f(dir + "/" + name, std::ios::binary);
      f.write((const char*)h.data(), (std::streamsize)h.size());
      if (!f) { fprintf(runLog, "cannot write %s\n", name.c_str()); return false; }
      return true;
    };
    if (!save("out.bin", out)) return 1;
    if (hasModule) {
      std::vector<uint8_t> m(module.size());
      if (!m.empty()) CK(cudaMemcpy(m.data(), dModule, m.size(), cudaMemcpyDeviceToHost));
      if (!save("out-module.bin", m)) return 1;
    }
    fprintf(runLog, "fault flags %#x, kernel time %.3f ms\n", fault, first);
    fprintf(runLog, "phases: read %.3f ms (meta %.3f, files %.3f of %zu bytes), setup %.3f ms, run %.3f ms, out %.3f ms\n",
            tRead, tMeta, tFiles, const0.size() + global.size() + module.size(), tSetup, tRun,
            msSince(t0) - tRead - tSetup - tRun);
    return fault == 0 ? 0 : 4;
  }
  size_t n = out.size(), bad = 0;
  std::vector<size_t> where;
  for (size_t i = 0; i < n; ++i) if (out[i] != final_[i]) { if (where.size() < 64) where.push_back(i); ++bad; }
  size_t changed = 0;
  for (size_t i = 0; i < n; ++i) if (final_[i] != global[i]) ++changed;
  fprintf(runLog, "fault flags %#x\n", fault);
  fprintf(runLog, "bytes the simulator's run changed: %zu; bytes differing from the simulator's result: %zu of %zu\n", changed, bad, n);
  for (size_t i : where) fprintf(runLog, "  differs at +%#zx (address %#llx): lifted %02x, simulator %02x, before %02x\n",
                                 i, (unsigned long long)(globalBase + i), out[i], final_[i], global[i]);

  std::vector<float> t;
  for (int r = 0; r < reps; ++r) { float ms; if (run(&ms)) return 1; t.push_back(ms); }
  std::sort(t.begin(), t.end());
  if (!t.empty()) fprintf(runLog, "kernel time: first %.3f ms, median of %d %.3f ms, min %.3f ms\n", first, reps, t[t.size() / 2], t[0]);
  const bool exact = bad == 0 && fault == 0;
  fprintf(runLog, "%s\n", exact ? "BIT-EXACT" : k.clock && fault == 0 ? "CLOCK-DEPENDENT" : "MISMATCH");
  return exact ? 0 : k.clock && fault == 0 ? 5 : 3;
}

// The work pool's helper CTAs (`rt.cuh`) a run may add: none unless NVGPU_LEAN_ACCEL_HELPERS asks for
// some (a number, or `all` for as many as the GPU holds beside the launch). They need the whole grid
// resident, which a cooperative launch promises by the occupancy the driver reports; a kernel lifted
// before its barriers were named as immediates (`lift.py`'s `bar_id`) reserved all 16, held one CTA an
// SM where that occupancy said three, and its issuers waited for ever on helpers that never started
// (cuDNN's matmul_dq on an L4). A launch's own warps share its jobs among themselves without them
// (`helpCta`), and on the tier's kernels they bought no measurable time. `--helpers N` sets it for one run.
static long long helpersDefault() {
  const char* v = getenv("NVGPU_LEAN_ACCEL_HELPERS");
  if (!v) return 0;
  return strcmp(v, "all") == 0 ? -1 : atoll(v);
}

// `--serve`'s device among those CUDA shows it (NVGPU_LEAN_HOST_SELECT, harness.h's `hostSelect`): a number modulo their
// count, or the one whose UUID it names (the first where none does).
static void selectDevice() {
  const char* v = getenv("NVGPU_LEAN_HOST_SELECT");
  int n = 0;
  if (!v || !*v || cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return;
  int pick = 0;
  if (!strncmp(v, "GPU-", 4) || !strncmp(v, "MIG-", 4)) {
    for (int d = 0; d < n; d++) {
      cudaDeviceProp prop;
      if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
      const unsigned char* u = (const unsigned char*)prop.uuid.bytes;
      char id[64];
      snprintf(id, sizeof id, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2],
               u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
      if (!strncmp(v, id, strlen(id))) { pick = d; break; }
    }
  } else {
    char* end = nullptr;
    const long k = strtol(v, &end, 10);
    if (end != v && !*end && k >= 0) pick = (int)(k % n);
  }
  cudaSetDevice(pick);
}

int main(int argc, char** argv) {
  selectDevice();
  CK(cudaFree(nullptr));  // the primary context, which the driver calls below share
  if (argc == 2 && std::string(argv[1]) == "--serve") {
    std::map<std::string, Kernel> kernels;
    // The per-thread stack the context starts with: a launch of a kernel with more local memory raises it, and the
    // driver keeps that much for every thread the GPU can hold until it is set lower (`seg`).
    size_t stackStart = 0;
    cudaDeviceGetLimit(&stackStart, cudaLimitStackSize);
    // Room made on the device, no run in flight: the runs' scratch buffers (`arenaKept`, grown to the largest run's and
    // kept) let go, and the lifted modules but `keep` unloaded (each run loads its own again) with the local memory the
    // driver keeps for the largest of their kernels' threads, every thread the GPU holds (an A10's 72 multiprocessors of
    // 1536 threads at 111552 bytes: 12.3 GB of 23.7): the stack set back to the context's first, raised again by the
    // next launch that needs it, where there is room. What the harness holds and what it freed said on serve.log.
    auto makeRoom = [&](const Kernel* keep, const std::string& why) {
      size_t arena = 0, held = 0;
      for (auto& k : arenaKept) {
        arena += k.second;
        if (k.first) cudaFree(k.first);
        k = {nullptr, 0};
      }
      for (auto& [j, g] : growD) held += g.mapped;
      for (auto& [j, g] : growSeen) held += g.mapped;
      size_t free0 = 0, freeB = 0, totalB = 0, stack = 0;
      int local = 0;
      cudaMemGetInfo(&free0, &totalB);
      cudaDeviceGetLimit(&stack, cudaLimitStackSize);
      size_t modules = 0;
      for (auto k = kernels.begin(); k != kernels.end();) {
        if (&k->second == keep) { ++k; continue; }
        int l = 0;
        if (cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, k->second.f) == CUDA_SUCCESS && l > local) local = l;
        cuModuleUnload(k->second.mod);
        k = kernels.erase(k);
        ++modules;
      }
      cudaDeviceSynchronize();
      cudaDeviceSetLimit(cudaLimitStackSize, stackStart);
      cudaMemGetInfo(&freeB, &totalB);
      fprintf(stderr, "lift-run: %s: %zu bytes of segments held, %zu of run buffers let go; %zu lifted modules unloaded "
              "(their kernels' most local memory %d bytes a thread) and the stack limit set from %zu to %zu, freeing %zd; "
              "%zu of %zu free\n", why.c_str(), held, arena, modules, local, stack, stackStart, (ssize_t)(freeB - free0),
              freeB, totalB);
    };
    // Bytes [off, off + n) of segment i backed (`backTo`), in its view and in what the backend knew of it (`seen`); no
    // room, room made (no run is in flight at a request of this kind) and the backing tried again (an A10 the harness
    // held 20 GB of refused an A100 program's 5.4 GB).
    auto backSeg = [&](unsigned i, uint64_t off, uint64_t n) -> bool {
      if (!segs.count(i) || off + n > segs[i].size) return false;
      if (backTo(growD[i], off, n) && backTo(growSeen[i], off, n)) return true;
      if (contextLost()) return false;
      makeRoom(nullptr, "segment " + std::to_string(i) + ", " + std::to_string(n) + " bytes at " + std::to_string(off) + " backed");
      return backTo(growD[i], off, n) && backTo(growSeen[i], off, n);
    };
    uint8_t* stage = nullptr;
    uint64_t stageBytes = 0;
    std::string line;
    // Runs in flight, oldest first: answered in order, each once nothing waits to be read or the slots
    // are full; every one before a request of another kind, which may read or change what they write.
    std::deque<Deferred> pending;
    auto answerOldest = [&]() -> bool {
      Deferred d = pending.front();
      pending.pop_front();
      const int code = finish(d);
      printf("exit %d\n", code);
      fflush(stdout);
      return !contextLost();
    };
    auto inputWaits = [&]() {
      if (std::cin.rdbuf()->in_avail() > 0) return true;
      struct pollfd p = {0, POLLIN, 0};
      return poll(&p, 1, 0) > 0;
    };
    for (;;) {
      while (!pending.empty() && !inputWaits())
        if (!answerOldest()) return 1;
      if (!std::getline(std::cin, line)) break;
      std::istringstream in(line);
      std::string cmd;
      in >> cmd;
      if (cmd != "run")
        while (!pending.empty())
          if (!answerOldest()) return 1;
      // The staging buffer the backend shares: a fixed window that `put` and `get` move bytes
      // through, never a whole segment.
      if (cmd == "shm") {
        std::string name; in >> name >> stageBytes;
        int fd = shm_open(name.c_str(), O_RDWR, 0);
        void* p = fd < 0 ? MAP_FAILED : mmap(nullptr, stageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (fd >= 0) close(fd);
        stage = p == MAP_FAILED ? nullptr : (uint8_t*)p;
        printf(stage ? "ok\n" : "fail\n");
        fflush(stdout);
        continue;
      }
      if (cmd == "seg") {
        // `seg S BASE SIZE`: segment S's addresses, the device's window from BASE; its memory backed as asked for
        // (`back`, and what a put, get, copy or set reaches), zero where new. A segment keeps its base: another is
        // refused.
        unsigned i; uint64_t base, size; in >> i >> base >> size;
        const bool same = !segs.count(i) || segs[i].size == 0 || segs[i].base == base;
        const bool ok = same && size <= kReserve && reserve(growD[i]) && reserve(growSeen[i]);
        if (ok) {
          segs[i].d = (uint8_t*)growD[i].va; segs[i].seen = (uint8_t*)growSeen[i].va;
          segs[i].base = base; segs[i].size = std::max<uint64_t>(segs[i].size, size);
        }
        printf(ok ? "ok\n" : "fail\n");
        fflush(stdout);
        if (!ok && contextLost()) return 1;
        continue;
      }
      if (cmd == "back") {
        unsigned i; uint64_t off, n; in >> i >> off >> n;
        const bool ok = backSeg(i, off, n);
        printf(ok ? "ok\n" : "fail\n");
        fflush(stdout);
        if (!ok && contextLost()) return 1;
        continue;
      }
      if (cmd == "put" || cmd == "get") {
        unsigned i; uint64_t off, n; in >> i >> off >> n;
        bool ok = stage && segs.count(i) && n <= stageBytes && off + n <= segs[i].size && backSeg(i, off, n);
        if (ok && n && cmd == "put")
          // What the backend sends it knows: `seen` takes it too.
          ok = cudaMemcpy(segs[i].d + off, stage, n, cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(segs[i].seen + off, segs[i].d + off, n, cudaMemcpyDeviceToDevice) == cudaSuccess;
        else if (ok && n)
          ok = cudaMemcpy(stage, segs[i].d + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        printf(ok ? "ok\n" : "fail\n");
        fflush(stdout);
        if (!ok && contextLost()) return 1;
        continue;
      }
      if (cmd == "dirty") {
        // `dirty S PAGE [P0 P1]`: the pages of segment S (P0 to P1 of them, else all) runs changed since
        // the backend last knew them, found on this GPU, and those pages as they are now what it knows
        // (it fetches the changed ones next). A read of a few bytes diffs its own pages only.
        unsigned i; uint64_t page, p0 = 0, p1 = ~0ull; in >> i >> page;
        if (!(in >> p0 >> p1)) p0 = 0, p1 = ~0ull;
        const uint64_t all = segs.count(i) && page ? (segs[i].size + page - 1) / page : 0;
        p1 = std::min(p1, all);
        const uint64_t pages = p1 > p0 ? p1 - p0 : 0, off = p0 * page, bytes = pages * page;
        bool ok = stage && segs.count(i) && page % 16 == 0 && segs[i].size % page == 0 && pages <= stageBytes;
        static uint8_t* flags = nullptr;
        static uint64_t flagBytes = 0;
        if (ok && pages > flagBytes) {
          if (flags) cudaFree(flags);
          flags = nullptr, flagBytes = 0;
          ok = cudaMalloc(&flags, pages) == cudaSuccess;
          if (ok) flagBytes = pages;
        }
        // Over the backed runs of pages only: the rest were never written (zero, as the backend knows them).
        (void)off, (void)bytes;
        if (ok && pages) {
          const GrowBuf& gb = growD[i];
          const uint64_t gp = gb.g && gb.g % page == 0 ? gb.g / page : 1;
          ok = cudaMemset(flags, 0, pages) == cudaSuccess;
          for (uint64_t q = p0; ok && q < p1;) {
            if (!backed(gb, q * page)) {
              q = std::max(q + 1, (q / gp + 1) * gp);
              continue;
            }
            uint64_t e = q;
            while (e < p1 && backed(gb, e * page)) e++;
            const uint64_t o = q * page, nb = (e - q) * page;
            pageDiff<<<(unsigned)(e - q), 256>>>(segs[i].d + o, segs[i].seen + o, nb, page, flags + (q - p0));
            ok = cudaGetLastError() == cudaSuccess &&
                 cudaMemcpy(segs[i].seen + o, segs[i].d + o, nb, cudaMemcpyDeviceToDevice) == cudaSuccess;
            q = e;
          }
          ok = ok && cudaMemcpy(stage, flags, pages, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        printf(ok ? "ok\n" : "fail\n");
        fflush(stdout);
        if (!ok && contextLost()) return 1;
        continue;
      }
      // `copy SD DOFF SS SOFF N`: N bytes from segment SS at SOFF to segment SD at DOFF, the ranges apart;
      // `set S OFF V N`: N bytes of segment S at OFF set to V. A device-to-device copy or a set the backend
      // leaves to this GPU, as a run: `seen` is left as it was, so `dirty` finds the pages it changed.
      if (cmd == "copy" || cmd == "set") {
        bool ok;
        if (cmd == "copy") {
          unsigned sd, ss; uint64_t doff, soff, n; in >> sd >> doff >> ss >> soff >> n;
          ok = segs.count(sd) && segs.count(ss) && doff + n <= segs[sd].size && soff + n <= segs[ss].size &&
               backSeg(sd, doff, n) && backSeg(ss, soff, n) && (n == 0 || cudaMemcpy(segs[sd].d + doff, segs[ss].d + soff, n, cudaMemcpyDeviceToDevice) == cudaSuccess);
        } else {
          unsigned i, v; uint64_t off, n; in >> i >> off >> v >> n;
          ok = segs.count(i) && off + n <= segs[i].size && backSeg(i, off, n) &&
               (n == 0 || cudaMemset(segs[i].d + off, (int)(v & 0xff), n) == cudaSuccess);
        }
        printf(ok ? "ok\n" : "fail\n");
        fflush(stdout);
        if (!ok && contextLost()) return 1;
        continue;
      }
      // `run CUBIN DIR` on the resident segments, or `CUBIN DIR` from the files in DIR.
      const bool resident = cmd == "run";
      std::string cubin = resident ? "" : cmd, dir;
      unsigned gSeg = 0, mSeg = 1;
      if (resident) in >> cubin;
      in >> dir;
      if (resident) in >> gSeg >> mSeg;
      FILE* f = fopen((dir + "/run.log").c_str(), "w");
      runLog = f ? f : stderr;
      int code = 0;
      auto it = kernels.find(cubin);
      if (it == kernels.end()) {
        Kernel k;
        code = loadKernel(cubin, &k);
        if (code == 0) it = kernels.emplace(cubin, k).first;
      }
      Deferred d;
      if (code == 0) {
        // Its slot free first: at most kSlots in flight.
        while (resident && pending.size() >= (size_t)kSlots)
          if (!answerOldest()) return 1;
        code = runDir(it->second, dir, true, 0, helpersDefault(), resident, gSeg, mSeg, resident ? &d : nullptr);
        // A launch with no room for its threads' local memory: the runs in flight answered, room made, and once again
        // (a B300 recurrence's lifted kernel on an A10 beside the program's resident segments).
        if (code == kLaunchNoRoom) {
          while (!pending.empty())
            if (!answerOldest()) return 1;
          makeRoom(&it->second, cubin + "'s launch found no room for its local memory");
          code = runDir(it->second, dir, true, 0, helpersDefault(), resident, gSeg, mSeg, resident ? &d : nullptr);
        }
      }
      runLog = stdout;
      if (code == -1) {
        d.what = cubin + " " + dir;
        pending.push_back(d);  // its run log is closed when it is answered
        continue;
      }
      if (f) fclose(f);
      printf("exit %d\n", code);
      fflush(stdout);
      // A failed CUDA call may have left the context unusable: the next request starts afresh.
      if (contextLost()) return 1;
    }
    while (!pending.empty())
      if (!answerOldest()) return 1;
    return 0;
  }
  if (argc < 3) { fprintf(stderr, "usage: lift-run CUBIN EXPORT_DIR [REPS | --out] [--helpers N] | --serve\n"); return 2; }
  bool out1 = false;
  int reps = 20;
  long long helpersMax = helpersDefault();
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--out") out1 = true;
    else if (a == "--helpers" && i + 1 < argc) helpersMax = atoll(argv[++i]);
    else reps = atoi(argv[i]);
  }
  Kernel k;
  if (loadKernel(argv[1], &k)) return 1;
  return runDir(k, argv[2], out1, reps, helpersMax);
}
