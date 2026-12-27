// The accelerated backend (cuda.c's part; included there).
#include <poll.h>
//
// With NVGPU_LEAN_ACCEL naming the host GPU's target (sm_80, sm_90a, …), a launch runs on the
// host's own GPU as the accelerated mode's lifted CUDA (tools/lift) instead of in the simulator:
// the device exports it (nvgpu_launch_export: the harness's const0.bin, kernel.jsonl and meta.txt)
// with the device memory's two segments (global.bin: the allocations, from DEVICE_BASE to the end
// of the last; module.bin: the modules' data), the lifter translates the kernel and the host's nvcc
// compiles it to a cubin once per kernel, block size and lifter, the harness (tools/lift/main.cu's
// `lift-run --serve`, one process for every launch, built once) loads and runs it, and the device
// takes back the pages it changed. It counts no cycles of its own: with NVGPU_LEAN_TIMED=1 the
// device's clock is the simulator's (`accelTimeOf`). A fault the lifted kernel detects, or a kernel
// the lifter cannot translate, fails the launch.
//
// Resident (unless NVGPU_LEAN_ACCEL_CHECK=1 or NVGPU_LEAN_ACCEL_SPILL=1): the harness keeps each
// emulated device's memory, its allocations and its module data, on the host's GPU between
// launches, and the device memory here (the Lean store) is brought up to date only where the host
// reads it. Each 64 KB page is current here, on the host's GPU, or both: a launch first sends the
// pages written here since (`resPush`), and after it the host's GPU holds every page; a read here
// fetches the pages it covers (`resPull`), a write here marks them sent next (`resWrote`). Bytes
// move through a fixed staging window of shared memory, never a whole segment.
//
// Environment: NVGPU_LEAN_LIFT (the tools/lift directory; its mufu_tables.cuh is used when there, as
// in a copy without the repository's NV/Num/MufuTables.lean, else generated), NVGPU_LEAN_ACCEL_NVCC (default nvcc)
// and NVGPU_LEAN_ACCEL_NVCC_FLAGS (its further flags: a wheel's include and library directories),
// NVGPU_LEAN_ACCEL_LIBRARY_PATH (the library path the harness runs with, where the host's libcuda
// is; this library is never on it), NVGPU_LEAN_ACCEL_KEEP (keep every launch's directory under the
// cache's accel/, not only a failed one's).

#include <dirent.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>

extern lean_object *nvgpu_launch_export(lean_obj_arg d, uint32_t k, uint32_t gx, uint32_t gy,
                                        uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                                        uint32_t cx, uint32_t cy, uint32_t cz, uint32_t smem,
                                        lean_obj_arg params, lean_obj_arg dir, lean_obj_arg extra,
                                        uint8_t withKernel, lean_object *w);

#define ACCEL_PAGE 4096

static const char *accelArch(void) { return getenv("NVGPU_LEAN_ACCEL"); }

// FNV-1a over a file's bytes, from `h` (module.h's `fnv` and `slurp`).
static uint64_t fnvFile(const char *path, uint64_t h) {
  size_t n;
  void *p = slurp(path, &n);
  if (!p) return h;
  h = fnv(p, n, h);
  free(p);
  return h;
}

static int spill(const char *path, const void *p, size_t n) {
  FILE *f = fopen(path, "wb");
  if (!f) return 0;
  int ok = fwrite(p, 1, n, f) == n;
  return fclose(f) == 0 && ok;
}

// Run `cmd` through the shell, its output to `log`; on failure the log's end noted.
static int accelRun(const char *what, const char *cmd, const char *log) {  // `what` NULL: nothing noted
  char *full = malloc(strlen(cmd) + strlen(log) + 32);
  sprintf(full, "{ %s; } > '%s' 2>&1", cmd, log);
  int st = system(full);
  free(full);
  if (st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 0) return 1;
  if (!what) return 0;
  size_t n = 0;
  char *out = slurp(log, &n);
  size_t from = n > 600 ? n - 600 : 0;
  note("%s failed: %.*s", what, (int)(n - from), out ? out + from : "");
  free(out);
  return 0;
}

// `argv` run with its output to `log`, stopped (SIGKILL) once it has run `limitS` seconds (0: no limit) or its resident memory
// passes `kb` KiB (0: no limit), as this process watches it: 1 if it exited 0; `*why` 1 where stopped for its time, 2
// for its memory, else 0. What stopped it is this process's own reading, not the program's words for it.
// The resident memory of process `pid` and its descendants, in KiB (/proc's VmRSS of each, the children each thread
// started): nvcc's and the ptxas it runs.
static unsigned long treeRss(pid_t pid, int depth) {
  char path[96], line[128];
  unsigned long rss = 0;
  snprintf(path, sizeof path, "/proc/%d/status", (int)pid);
  FILE *f = fopen(path, "r");
  while (f && fgets(line, sizeof line, f))
    if (sscanf(line, "VmRSS: %lu kB", &rss) == 1) break;
  if (f) fclose(f);
  if (depth > 8) return rss;
  snprintf(path, sizeof path, "/proc/%d/task", (int)pid);
  DIR *tasks = opendir(path);
  for (struct dirent *t; tasks && (t = readdir(tasks));) {
    if (t->d_name[0] == '.') continue;
    char kids[160];
    snprintf(kids, sizeof kids, "/proc/%d/task/%s/children", (int)pid, t->d_name);
    FILE *k = fopen(kids, "r");
    int child;
    while (k && fscanf(k, "%d", &child) == 1) rss += treeRss((pid_t)child, depth + 1);
    if (k) fclose(k);
  }
  if (tasks) closedir(tasks);
  return rss;
}

// The shell command `cmd` run with its output to `log`, in a process group of its own, stopped (SIGKILL to the group)
// once it has run `limitS` seconds (0: no limit) or its processes' resident memory passes `kb` KiB (0: no limit), as
// this process watches them: 1 if it exited 0; `*why` 1 where stopped for its time, 2 for its memory, else 0. What
// stopped it is this process's own reading, not the program's words for it.
static int runCapped(const char *cmd, const char *log, int limitS, unsigned long kb, int *why) {
  *why = 0;
  const pid_t pid = fork();
  if (pid < 0) return 0;
  if (pid == 0) {
    setpgid(0, 0);
    const int fd = open(log, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) dup2(fd, 1), dup2(fd, 2), close(fd);
    execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
    _exit(127);
  }
  setpgid(pid, pid);
  const double t0 = seconds();
  for (;;) {
    int st = 0;
    const pid_t r = waitpid(pid, &st, WNOHANG);
    if (r == pid) return *why == 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    if (r < 0) return 0;
    if (!*why && limitS > 0 && seconds() - t0 >= limitS) *why = 1;
    if (!*why && kb && treeRss(pid, 0) > kb) *why = 2;
    if (*why) kill(-pid, SIGKILL);
    usleep(50000);
  }
}

// The device's bytes [addr, addr + n) as a Lean byte array (the lock held).
static lean_object *accelRead(CUdeviceptr addr, size_t n) {
  if (n == 0) return lean_alloc_sarray(1, 0, 0);
  return ioValue(nvgpu_read(lend(), addr, n, lean_io_mk_world()));
}

// The pages of `after` that differ from `before`, written to the device at `base`.
static int accelTakeBack(CUdeviceptr base, const uint8_t *before, const uint8_t *after, size_t n) {
  size_t i = 0;
  while (i < n) {
    size_t len = n - i < ACCEL_PAGE ? n - i : ACCEL_PAGE;
    if (!memcmp(before + i, after + i, len)) { i += len; continue; }
    size_t j = i + len;
    while (j < n) {
      size_t l2 = n - j < ACCEL_PAGE ? n - j : ACCEL_PAGE;
      if (!memcmp(before + j, after + j, l2)) break;
      j += l2;
    }
    if (devWrite(base + i, after + i, j - i) != CUDA_SUCCESS) return 0;
    i = j;
  }
  return 1;
}

// A launch's directory, removed: its files (a run's directory holds no others), then itself. Done
// here, not by a shell, which cost a launch a fork and an exec.
static void accelRemove(const char *dir) {
  if (getenv("NVGPU_LEAN_ACCEL_KEEP")) return;
  DIR *d = opendir(dir);
  if (!d) return;
  char path[900];
  for (struct dirent *e; (e = readdir(d));) {
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
    snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
    unlink(path);
  }
  closedir(d);
  if (rmdir(dir) != 0) note("could not remove %s", dir);
}

// A digest of the lifter's sources a build is made from: a lifted kernel's (`lift.py`, `rt.cuh`: `kernel`
// 0) or the harness's (`main.cu` too: 1), so a change rebuilds what it is in, and a harness's change
// alone leaves every lifted kernel built. Read once a process: they do not change under a running
// program, and reading them for every launch cost each a quarter of a megabyte hashed.
static uint64_t accelSources(const char *lift, int harness) {
  static uint64_t h[2];
  static int done;
  if (!done) {
    const char *sources[] = {"lift.py", "rt.cuh", "main.cu"};
    char path[700];
    uint64_t d = 1469598103934665603ull;
    for (int i = 0; i < 3; i++) {
      if (i == 2) h[0] = d;
      snprintf(path, sizeof path, "%s/%s", lift, sources[i]);
      d = fnvFile(path, d);
    }
    h[1] = d;
    done = 1;
  }
  return h[harness];
}

// Each kernel's digest (its kernel.jsonl's), by device and kernel identity (`kernelId`): a kernel's lift
// key without reading its file again at every launch.
typedef struct KernelDigest {
  int dev, kid;
  uint64_t h;
  struct KernelDigest *next;
} KernelDigest;
#define DIGEST_BUCKETS 4096
static KernelDigest *kernelDigests[DIGEST_BUCKETS];
static pthread_mutex_t kernelDigestLock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t accelKernelDigest(int dev, int kid, const char *dir) {
  KernelDigest **b = &kernelDigests[((unsigned)kid * 2654435761u ^ (unsigned)dev) % DIGEST_BUCKETS];
  pthread_mutex_lock(&kernelDigestLock);
  for (KernelDigest *e = *b; e; e = e->next)
    if (e->dev == dev && e->kid == kid) {
      uint64_t h = e->h;
      pthread_mutex_unlock(&kernelDigestLock);
      return h;
    }
  pthread_mutex_unlock(&kernelDigestLock);
  char path[700];
  snprintf(path, sizeof path, "%s/kernel.jsonl", dir);
  uint64_t h = fnvFile(path, 1469598103934665603ull);
  KernelDigest *e = malloc(sizeof *e);
  *e = (KernelDigest){dev, kid, h, NULL};
  pthread_mutex_lock(&kernelDigestLock);
  e->next = *b;
  *b = e;
  pthread_mutex_unlock(&kernelDigestLock);
  return h;
}

// The lifted kernel's own compile: NVVM's and ptxas's optimizers off unless NVGPU_LEAN_ACCEL_OPTIMIZE=1.
// A lifted kernel is large generated code a run compiles once and a test-sized launch runs briefly:
// on an A100, NVVM's -O0 compiled one in 2.4 s against 22 s at its default; on the L4,
// test_gpu_training's 630 builds took 2696 s, its lifted kernels ran 3.6 s in all, and ptxas's -O0
// assembled its largest (8050 lines of CUDA) in 118 s against 210 s at -O3. A training loop's kernels
// run long, though: an expert-parallel frontier fit's ran 273 s at -O0 on an A10. So a kernel is built at
// -O0 first, and again with the optimizers in the background once launched `accelTier` times, its
// launches taking the optimized cubin when it is there (NVGPU_LEAN_ACCEL_OPTIMIZE=1: optimized from the
// first build; 0: never). The results are bit-identical either way (-fmad=false, -ftz=false and the
// lifter's own rounding fix every operation).
static int accelOptimized(void) {
  const char *optimize = getenv("NVGPU_LEAN_ACCEL_OPTIMIZE");
  return optimize && strcmp(optimize, "0") != 0;
}

// The launches of a kernel at -O0 after which its optimized build is queued (NVGPU_LEAN_ACCEL_TIER, 8 by
// default); 0 where NVGPU_LEAN_ACCEL_OPTIMIZE names a level.
static unsigned tierLaunches;
static void accelTierRead(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_TIER");
  tierLaunches = getenv("NVGPU_LEAN_ACCEL_OPTIMIZE") ? 0 : v ? (unsigned)atoi(v) : 8;
}
static unsigned accelTier(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, accelTierRead);
  return tierLaunches;
}

// The compiler's identity (its --version), read once a process: a cache shared across toolkits (a
// node's kept store) never serves one nvcc's cubin for another's.
static uint64_t nvccId;
static void accelNvccIdRead(void) {
  const char *nvcc = getenv("NVGPU_LEAN_ACCEL_NVCC") ? getenv("NVGPU_LEAN_ACCEL_NVCC") : "nvcc";
  nvccId = toolDigest(nvcc, 1469598103934665603ull) | 1;
}
static uint64_t accelNvccId(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, accelNvccIdRead);
  return nvccId;
}

// NVVM's flag for a build: none for an optimized one; -O0 for a first one (fast to compile, for launches that
// run briefly), or none with NVGPU_LEAN_ACCEL_NVVM_O0=0. Optimized PTX is no help to a first build's ptxas -O0:
// a cold Dew cell's 100 first builds took 2620 s with it against 606 s without (a Rime persistent GEMM's ptxas
// 171-191 s against 18-26 s; 2026-12-26). A first build ptxas cannot finish is built optimized instead
// (`FIRST_SECONDS`).
static const char *nvvmOpt(int optimized) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_NVVM_O0");
  return optimized || (v && !strcmp(v, "0")) ? "" : "-Xcicc -O0";
}

// How long a first build's ptxas -O0 may run (NVGPU_LEAN_ACCEL_FIRST_SECONDS, 300 by default; 0: no limit)
// before it is stopped and the kernel built optimized: ptxas -O0 on two of an A100 attention cell's lifted
// kernels held 37 GB each for 26 minutes, to the test's deadline (2026-12-26), where a first build's ptxas
// otherwise took at most 134 s (a recurrence backward kernel) and a Rime GEMM's 18-26 s.
static int firstSeconds(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_FIRST_SECONDS");
  return v ? atoi(v) : 300;
}

static int accelJobs(void);

// The address space a first build's ptxas -O0 may take, in KiB (NVGPU_LEAN_ACCEL_FIRST_KB; 0: no limit): by default
// the memory the process may use (its cgroup's limit, else the machine's) shared by the background builds and one
// more. Past it ptxas fails and the kernel is built optimized, as past its time: ptxas -O0 on one
// lifted kernel of Dew's emulated A100 attention routes held 33 GB at 287 s beside two more at 5 and 2.5 GB, in a
// task of 36 GiB.
// A cgroup file's number, 0 where it holds none ("max", absent).
static unsigned long long cgroupNumber(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return 0;
  char b[64] = "";
  unsigned long long v = fgets(b, sizeof b, f) && b[0] >= '0' && b[0] <= '9' ? strtoull(b, NULL, 10) : 0;
  fclose(f);
  return v;
}

// The memory the process's cgroup allows it (the least limit on its path, cgroup v2's memory.max from its own group
// up; else v1's memory.limit_in_bytes), 0 where none is set. The root's memory.max does not exist: a task's limit is
// its own group's (a node's 36 GiB task, whose first build's ptxas reached 24 GB under a cap read from the machine's
// memory).
// The least limit along cgroup path `rel` from `root` up to it: each directory's `file` (cgroup v2's memory.max,
// v1's memory.limit_in_bytes, whose "no limit" is a number past 2^60), 0 where none is set.
static unsigned long long cgroupLeast(const char *root, const char *rel, const char *file) {
  unsigned long long least = 0;
  char path[1100];
  snprintf(path, sizeof path, "%s%s", root, rel);
  const size_t rootLen = strlen(root);
  for (;;) {
    char at[1200];
    snprintf(at, sizeof at, "%s/%s", path, file);
    const unsigned long long v = cgroupNumber(at);
    if (v && v < (1ull << 60) && (!least || v < least)) least = v;
    char *slash = strrchr(path, '/');
    if (strlen(path) <= rootLen || !slash || slash < path + rootLen) break;
    *slash = 0;
  }
  return least;
}

static unsigned long long cgroupMemory(void) {
  unsigned long long least = 0;
  FILE *f = fopen("/proc/self/cgroup", "r");
  char line[1024];
  while (f && fgets(line, sizeof line, f)) {
    line[strcspn(line, "\n")] = 0;
    unsigned long long v = 0;
    if (strncmp(line, "0::", 3) == 0) v = cgroupLeast("/sys/fs/cgroup", line + 3, "memory.max");
    else {
      // v1: "N:controllers:/path", the memory controller's hierarchy.
      char *c = strchr(line, ':'), *p = c ? strchr(c + 1, ':') : NULL;
      if (!c || !p) continue;
      *p = 0;
      int memory = 0;
      // strtok_r: the build workers read their caps at once (`firstKB`).
      char *save = NULL;
      for (char *t = strtok_r(c + 1, ",", &save); t; t = strtok_r(NULL, ",", &save)) memory |= !strcmp(t, "memory");
      if (memory) v = cgroupLeast("/sys/fs/cgroup/memory", p + 1, "memory.limit_in_bytes");
    }
    if (v && (!least || v < least)) least = v;
  }
  if (f) fclose(f);
  return least;
}

static unsigned long firstKB(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_FIRST_KB");
  if (v) return strtoul(v, NULL, 10);
  // The least of the machine's memory, the cgroup's limit and the budget a scheduler gives the process
  // (NVGPU_LEAN_MEMORY_BYTES: a fleet task's reservation, whose scope's cgroup sets no limit).
  unsigned long long total = 0;
  FILE *f = fopen("/proc/meminfo", "r");
  if (f) {
    unsigned long long kb = 0;
    if (fscanf(f, "MemTotal: %llu kB", &kb) == 1) total = kb * 1024;
    fclose(f);
  }
  const unsigned long long cg = cgroupMemory();
  if (cg && (!total || cg < total)) total = cg;
  const char *reserved = getenv("NVGPU_LEAN_MEMORY_BYTES");
  const unsigned long long rb = reserved ? strtoull(reserved, NULL, 10) : 0;
  if (rb && (!total || rb < total)) total = rb;
  const int jobs = accelJobs() > 0 ? accelJobs() : 0;
  return (unsigned long)(total / 1024 / (unsigned long long)(jobs + 1));
}

// The cache's directory for the lifted kernel of a listing whose digest is `kh`, at `threads` a block,
// and its cubin there; the key they are named by returned.
static int accelNeverOptimize(void);

static uint64_t accelCubinPaths(uint64_t kh, unsigned threads, const char *lift, int optimized, char *kdir,
                                size_t kdirSize, char *cubin, size_t cubinSize) {
  // A first build's key versioned under NVGPU_LEAN_ACCEL_OPTIMIZE=0, as its compile's (`accelBuild`): bundles
  // 28566b666086 to 7dab0a06ec0d left a cap's optimized fallback under it.
  const char *opt = optimized ? "" : nvvmOpt(0)[0] ? "-Xcicc -O0" : "first, NVVM optimized";
  const int never = !optimized && accelNeverOptimize();
  // The compiler too: a cache shared by machines on CUDA 12 and 13 drivers (`accel.sh`) keeps each's cubins.
  uint64_t h = fnv(accelArch(), strlen(accelArch()), accelNvccId());
  h = fnv(&threads, sizeof threads, h);
  h = fnv(opt, strlen(opt), h);
  if (never) h = fnv("unoptimized 2", 13, h);
  // nvcc's extra flags (NVGPU_LEAN_ACCEL_NVCC_FLAGS) where there are any: a cache shared by processes with other flags
  // keeps each's cubins (without any, the key is as it was).
  const char *flags = getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS");
  if (flags && *flags) h = fnv(flags, strlen(flags), fnv("flags", 5, h));
  const uint64_t sh = accelSources(lift, 0);
  h = fnv(&kh, sizeof kh, h);
  h = fnv(&sh, sizeof sh, h);
  snprintf(kdir, kdirSize, "%s/accel/%016llx", cacheDir, (unsigned long long)h);
  snprintf(cubin, cubinSize, "%s/lifted.cubin", kdir);
  return h;
}

static int accelNeverOptimize(void) {
  const char *o = getenv("NVGPU_LEAN_ACCEL_OPTIMIZE");
  return o && !strcmp(o, "0");
}

// A built cubin of the kernel whose listing's digest is `kh`, at `threads` a block, where there is one this process
// may run: its optimized build's (unless NVGPU_LEAN_ACCEL_OPTIMIZE=0; a first build its cap sent to the optimizers
// publishes there alone, `accelBuild`), else the first build's of this process's kind (`optimized`). Its path in
// `cubin`, and `*isOptimized` whether the optimized one.
static int accelBuiltCubin(uint64_t kh, unsigned threads, const char *lift, int optimized, char *cubin, size_t cubinSize,
                           int *isOptimized) {
  char kdir[600];
  struct stat st;
  if (!accelNeverOptimize()) {
    accelCubinPaths(kh, threads, lift, 1, kdir, sizeof kdir, cubin, cubinSize);
    if (stat(cubin, &st) == 0) {
      if (isOptimized) *isOptimized = 1;
      return 1;
    }
  }
  accelCubinPaths(kh, threads, lift, optimized, kdir, sizeof kdir, cubin, cubinSize);
  if (isOptimized) *isOptimized = optimized;
  return stat(cubin, &st) == 0;
}

// The kernel listed in `dir`'s kernel.jsonl lifted (or, `dir` NULL, the lifted source `lifted` names: an
// -O0 build's, built again optimized) and compiled at `threads` a block into `kdir`, its cubin left at
// `cubin`; a failure noted unless `quiet` (a background build's: its launch, if one comes, builds again
// and says why).
static int accelBuild(const char *name, const char *dir, const char *lifted, unsigned threads, int optimized,
                      uint64_t kh, const char *kdir, const char *cubin, char *out, size_t outSize, int quiet) {
  if (out && out != cubin) snprintf(out, outSize, "%s", cubin);
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  const char *nvcc = getenv("NVGPU_LEAN_ACCEL_NVCC") ? getenv("NVGPU_LEAN_ACCEL_NVCC") : "nvcc";
  const char *flags = getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS") ? getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS") : "";
  const char *opt = nvvmOpt(optimized);
  const char *asmOpt = optimized ? "" : "-Xptxas -O0";
  const int limit = optimized ? 0 : firstSeconds();
  char cmd[4096], log[760], path[760], what[400], work[700];
  // Built in a directory of its own (`uniq`), published by rename: a cache shared by processes and
  // machines (a fleet's filesystem) never shows another builder's half-written source, PTX or cubin.
  snprintf(work, sizeof work, "%s/w.%s", kdir, uniq());
  snprintf(cmd, sizeof cmd, "mkdir -p '%s'", work);
  if (system(cmd) != 0) {
    if (!quiet) note("cannot create %s", work);
    return 0;
  }
  snprintf(log, sizeof log, "%s/build.log", work);
  int ok = 0;
  // NVGPU_LEAN_VERBOSE: where the build's time went, the lift (lift.py), NVVM (the PTX) and ptxas (the cubin).
  double t0 = seconds(), tLift = 0, tNvvm = 0, tPtxas = 0, tAt;
  // The lift: the kernel as CUDA (lifted.cu). A refusal (its `lift:` line) is kept: a kernel this key
  // failed to lift fails again at once (`accelCubin`), its build.log saying why.
  if (dir)
    snprintf(cmd, sizeof cmd,
             "{ cp '%s/mufu_tables.cuh' '%s/' 2>/dev/null || python3 '%s/lift.py' --tables '%s/mufu_tables.cuh'; } && "
             "python3 '%s/lift.py' --threads %u '%s/kernel.jsonl' > '%s/lifted.cu'",
             lift, work, lift, work, lift, threads, dir, work);
  else
    snprintf(cmd, sizeof cmd,
             "{ cp '%s/mufu_tables.cuh' '%s/' 2>/dev/null || python3 '%s/lift.py' --tables '%s/mufu_tables.cuh'; } && "
             "cp '%s' '%s/lifted.cu'",
             lift, work, lift, work, lifted, work);
  snprintf(what, sizeof what, "lifting kernel %s", name);
  tAt = seconds();
  int lifted_ = accelRun(quiet ? NULL : what, cmd, log);
  tLift = seconds() - tAt;
  if (!lifted_) {
    FILE *lg = fopen(log, "r");
    int refused = 0;
    char line[512];
    while (lg && !refused && fgets(line, sizeof line, lg)) refused = strncmp(line, "lift: ", 6) == 0;
    if (lg) fclose(lg);
    if (refused) {
      snprintf(path, sizeof path, "%s/failed", kdir);
      FILE *mark = fopen(path, "w");
      if (mark) fclose(mark);
    }
    goto done;
  }
  {
    // The compile, kept by what it compiles (the lifted source, the runtime it includes, the target,
    // the flags and the compiler) under accel/cubins: a lifter change that leaves a kernel's CUDA as it
    // was recompiles nothing, where a key of the lifter's sources recompiled every kernel.
    uint64_t c = fnv(accelArch(), strlen(accelArch()), accelNvccId());
    c = fnv(asmOpt, strlen(asmOpt), fnv(opt, strlen(opt), fnv(flags, strlen(flags), c)));
    // Under NVGPU_LEAN_ACCEL_OPTIMIZE=0 an unoptimized compile's key is versioned: bundles 28566b666086 to
    // 7dab0a06ec0d kept a cap's optimized fallback under it, which such a process must not take from a cache they
    // filled. To every other process an optimized cubin there is the same results, and its key is as it was (a new
    // key is a cold build of every kernel on a shared cache).
    if (asmOpt[0] && accelNeverOptimize()) c = fnv("unoptimized 2", 13, c);
    snprintf(path, sizeof path, "%s/lifted.cu", work);
    c = fnvFile(path, c);
    snprintf(path, sizeof path, "%s/mufu_tables.cuh", work);
    c = fnvFile(path, c);
    snprintf(path, sizeof path, "%s/rt.cuh", lift);
    c = fnvFile(path, c);
    char kept[700];
    struct stat st;
    snprintf(kept, sizeof kept, "%s/accel/cubins/%016llx.cubin", cacheDir, (unsigned long long)c);
    // A first build's assembly stopped at a cap: the kernel built optimized, that compile kept under its own key
    // (`kept` again from the optimizers' flags) and published under the optimized build's launch key alone, whose
    // path is `out`. NVGPU_LEAN_ACCEL_OPTIMIZE=0 (never) refuses the kernel instead.
    const int neverOptimize = accelNeverOptimize();
    int fellBack = 0;
    for (int attempt = 0; stat(kept, &st) != 0; attempt++) {
      // The kernel's PTX first (NVVM, seconds), the assembly (ptxas, up to an hour for a large lifted
      // kernel) kept by the PTX's digest too: a runtime change the kernel does not reach (rt.cuh's
      // functions it never calls emit nothing) assembles nothing again, where the source's key alone
      // recompiled every kernel whenever rt.cuh changed (test_gpu_training: 8210 s).
      snprintf(cmd, sizeof cmd,
               "mkdir -p '%s/accel/cubins' && "
               "'%s' -std=c++17 -arch=%s -ftz=false -fmad=false %s %s -ptx -I'%s' -I'%s' -o '%s/lifted.ptx' '%s/lifted.cu'",
               cacheDir, nvcc, accelArch(), opt, flags, work, lift, work, work);
      snprintf(what, sizeof what, "compiling lifted kernel %s", name);
      tAt = seconds();
      int compiled = accelRun(quiet ? NULL : what, cmd, log);
      tNvvm += seconds() - tAt;
      if (!compiled) goto done;
      uint64_t p = fnv(accelArch(), strlen(accelArch()), accelNvccId());
      p = fnv(asmOpt, strlen(asmOpt), fnv(flags, strlen(flags), p));
      snprintf(path, sizeof path, "%s/lifted.ptx", work);
      p = fnvFile(path, p);
      char byPtx[700];
      snprintf(byPtx, sizeof byPtx, "%s/accel/cubins/ptx-%016llx.cubin", cacheDir, (unsigned long long)p);
      if (stat(byPtx, &st) != 0) {
        // Keyed by ptxas's level too: NVVM optimizing a first build and a rebuild alike, their PTX is the same. A
        // first build's two caps, each on its own (either 0 for none): its time (NVGPU_LEAN_ACCEL_FIRST_SECONDS) and
        // its memory (NVGPU_LEAN_ACCEL_FIRST_KB), watched on the assembly itself (`runCapped`: nvcc and the ptxas it
        // runs), so what stopped it is known, not read from ptxas's words.
        const int first = attempt == 0 && !optimized;
        const int timed = first && limit > 0;
        const unsigned long kb = first ? firstKB() : 0;
        const int capped = timed || kb > 0;
        snprintf(what, sizeof what, "assembling lifted kernel %s", name);
        snprintf(cmd, sizeof cmd, "'%s' -arch=%s -fmad=false %s %s -cubin -o '%s/ptx.cubin' '%s/lifted.ptx' && mv '%s/ptx.cubin' '%s'",
                 nvcc, accelArch(), asmOpt, flags, work, work, work, byPtx);
        int assembled, why = 0;
        tAt = seconds();
        if (capped) {
          assembled = runCapped(cmd, log, timed ? limit : 0, kb, &why);
          if (!assembled && !why && !quiet) {  // noted as accelRun would have: the log's end
            size_t n = 0;
            char *o = slurp(log, &n);
            const size_t from = n > 600 ? n - 600 : 0;
            note("%s failed: %.*s", what, (int)(n - from), o ? o + from : "");
            free(o);
          }
        } else assembled = accelRun(quiet ? NULL : what, cmd, log);
        tPtxas += seconds() - tAt;
        if (!assembled && why) {
          char past[96];
          if (why == 1) snprintf(past, sizeof past, "%d s (NVGPU_LEAN_ACCEL_FIRST_SECONDS)", limit);
          else snprintf(past, sizeof past, "%lu KiB (NVGPU_LEAN_ACCEL_FIRST_KB)", kb);
          if (neverOptimize) {
            if (!quiet) note("assembling lifted kernel %s at -O0 ran past %s; NVGPU_LEAN_ACCEL_OPTIMIZE=0 builds it no other way", name, past);
            goto done;
          }
          if (!quiet) note("assembling lifted kernel %s at -O0 ran past %s; building it optimized", name, past);
          opt = asmOpt = "";
          fellBack = 1;
          // The optimized compile's own key, as an optimized build of the same source computes it.
          uint64_t c2 = fnv(accelArch(), strlen(accelArch()), accelNvccId());
          c2 = fnv(asmOpt, strlen(asmOpt), fnv(opt, strlen(opt), fnv(flags, strlen(flags), c2)));
          snprintf(path, sizeof path, "%s/lifted.cu", work);
          c2 = fnvFile(path, c2);
          snprintf(path, sizeof path, "%s/mufu_tables.cuh", work);
          c2 = fnvFile(path, c2);
          snprintf(path, sizeof path, "%s/rt.cuh", lift);
          c2 = fnvFile(path, c2);
          snprintf(kept, sizeof kept, "%s/accel/cubins/%016llx.cubin", cacheDir, (unsigned long long)c2);
          continue;
        }
        if (!assembled) goto done;
      }
      snprintf(cmd, sizeof cmd, "cp '%s' '%s/kept.cubin' && mv '%s/kept.cubin' '%s'", byPtx, work, work, kept);
      if (system(cmd) != 0) goto done;
    }
    // The launch's key names the kept compile (a copy: the cache's directories are removed whole). A fallback's
    // optimized compile goes to the optimized build's key alone (`accelCubinPaths`, optimized), whose path the caller
    // takes (`out`): the first build's key never holds it, and a process that will not optimize never reads it.
    char okdir[600], ocubin[700];
    const char *to = cubin;
    if (fellBack) {
      accelCubinPaths(kh, threads, lift, 1, okdir, sizeof okdir, ocubin, sizeof ocubin);
      snprintf(cmd, sizeof cmd, "mkdir -p '%s'", okdir);
      if (system(cmd) != 0) goto done;
      to = ocubin;
    }
    snprintf(cmd, sizeof cmd, "cp '%s' '%s/lifted.cubin' && mv '%s/lifted.cubin' '%s'", kept, work, work, to);
    ok = system(cmd) == 0;
    if (ok && out && out != to) snprintf(out, outSize, "%s", to);
  }
done:
  if (getenv("NVGPU_LEAN_VERBOSE"))
    fprintf(stderr, "nvgpu-lean: build of %s%s: lift %.3f s, nvvm %.3f s, ptxas %.3f s, %.3f s in all\n", name,
            optimized ? " (optimized)" : "", tLift, tNvvm, tPtxas, seconds() - t0);
  // The source and the log, kept beside the cubin for a reader (each a rename), the rest removed.
  snprintf(cmd, sizeof cmd, "cd '%s' && { [ ! -f lifted.cu ] || mv lifted.cu ../lifted.cu; } && mv build.log ../build.log; cd / && rm -rf '%s'",
           work, work);
  if (system(cmd) != 0) {}
  return ok;
}

// Background builds (NVGPU_LEAN_ACCEL_JOBS of them at once; by default a third of the CPUs, at most 8;
// 0: none): at a module's first accelerated launch on a device, the module's other kernels the program
// has asked for (`cuModuleGetFunction`) and that name their block size (`.reqntid`/`.maxntid`: XLA's
// kernels name theirs) are lifted and compiled here while the launches run, where each was built
// alone at its first launch, one after another (test_gpu_recurrence, cold: 3355 s of builds).
// By their cache key; a launch whose kernel one is building waits for it rather than building it too.
typedef struct Build {
  uint64_t h, kh;
  int state;  // 0 queued, 1 building, 2 done
  unsigned threads;
  int optimized;
  char *name, *dir, *lifted;  // `accelBuild`'s: an export to lift, or an -O0 build's source
  struct Build *next;
} Build;
static Build *builds, **buildsEnd = &builds;
static pthread_mutex_t buildLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t buildChange = PTHREAD_COND_INITIALIZER;
static int buildWorkers;
static unsigned tierDone;  // optimized builds finished in this process (under `buildLock`)

static Build *buildFind(uint64_t h) {
  for (Build *b = builds; b; b = b->next)
    if (b->h == h) return b;
  return NULL;
}

// A build taken (`state` 1) done: its directory removed, its waiters woken (the lock held).
static void buildDone(Build *b) {
  if (b->dir) accelRemove(b->dir);
  free(b->dir);
  free(b->name);
  free(b->lifted);
  b->dir = b->name = b->lifted = NULL;
  b->state = 2;
  pthread_cond_broadcast(&buildChange);
}

static void *buildWorker(void *arg) {
  (void)arg;
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  pthread_mutex_lock(&buildLock);
  for (;;) {
    Build *b = builds;
    while (b && b->state != 0) b = b->next;
    if (!b) {
      pthread_cond_wait(&buildChange, &buildLock);
      continue;
    }
    b->state = 1;
    pthread_mutex_unlock(&buildLock);
    char kdir[600], cubin[700];
    accelCubinPaths(b->kh, b->threads, lift, b->optimized, kdir, sizeof kdir, cubin, sizeof cubin);
    accelBuild(b->name, b->dir, b->lifted, b->threads, b->optimized, b->kh, kdir, cubin, NULL, 0, 1);
    pthread_mutex_lock(&buildLock);
    if (b->lifted) tierDone++;
    buildDone(b);
  }
  return NULL;
}

static int accelJobs(void);

// `b` queued for the background builds, a worker started where fewer than `jobs` run (the lock held).
static void buildQueue(Build *b, int jobs) {
  *buildsEnd = b;
  buildsEnd = &b->next;
  for (pthread_t t; buildWorkers < jobs && pthread_create(&t, NULL, buildWorker, NULL) == 0; buildWorkers++)
    pthread_detach(t);
  pthread_cond_broadcast(&buildChange);
}

static int accelJobs(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_JOBS");
  if (v) return atoi(v);
  const long cpus = sysconf(_SC_NPROCESSORS_ONLN) / 3;
  return cpus < 1 ? 1 : cpus > 8 ? 8 : (int)cpus;
}

static int accelSimulated(const char *name);
static const char *accelScratch(void);

// Each launched kernel's cubin as resolved, by device, kernel identity (`kernelId`) and block size: a
// launch of one takes it from here, without the cache's paths, digests or a stat (171 000 launches of a
// frontier fit spent 0.1 to 0.3 ms each on them). An -O0 one is looked at again for its optimized build
// when a background build finishes (`tierDone`) or every TIER_RECHECK of its launches (another process
// sharing the cache built it).
typedef struct KernelCubin {
  int dev, kid;
  unsigned threads, launches, seen;  // `seen`: `tierDone` when the optimized path was last looked at
  int optimized;
  uint64_t kh, h;                    // its listing's digest, and its -O0 build's key
  char kdir[600], cubin[700];
  struct KernelCubin *next;
} KernelCubin;
#define CUBIN_BUCKETS 4096
#define TIER_RECHECK 256
static KernelCubin *kernelCubins[CUBIN_BUCKETS];

static KernelCubin **kernelCubinAt(int dev, int kid, unsigned threads) {
  KernelCubin **e = &kernelCubins[((unsigned)kid * 2654435761u ^ (unsigned)dev * 40503u ^ threads) % CUBIN_BUCKETS];
  while (*e && !((*e)->dev == dev && (*e)->kid == kid && (*e)->threads == threads)) e = &(*e)->next;
  return e;
}

// Kernel `g` at `threads` a block queued for the background builds (the lock held), unless its cubin
// is built, failed or queued: its listing exported here by the device (a launch of it of one CTA; the
// listing is the kernel's alone). `jobs` the workers there may be.
static void accelPrebuildOne(CUfunction g, unsigned threads, int jobs) {
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  const int k = g->k[gcur], kid = g->kid[gcur];
  if (k < 0 || threads == 0 || threads > 1024 || accelSimulated(g->name)) return;
  pthread_mutex_lock(&buildLock);
  const int known = *kernelCubinAt(gcur, kid, threads) != NULL;
  pthread_mutex_unlock(&buildLock);
  if (known) return;
  char dir[600], kdir[600], cubin[700], path[700];
  // A directory of this call's own: two callers of one kernel (a module's prebuild and a graph's, on two threads)
  // shared one, and the second, finding the first's build queued, removed the directory it would read (FSDP on
  // h100x2: "no such file or directory … pre0-335-256/kernel.jsonl").
  static unsigned calls;
  const unsigned call = __atomic_fetch_add(&calls, 1, __ATOMIC_RELAXED);
  snprintf(dir, sizeof dir, "%s/nvgpu-lean-run-%d-pre%d-%d-%u-%u", accelScratch(), (int)getpid(), gcur, k, threads, call);
  if (mkdirs(dir) != 0) return;
  // Its bank 3 current here, as a launch's export reads it (`accelExport`): else its listing's digest is not the launch's.
  if (g->bank3Bytes && !resPull(g->bank3[gcur], g->bank3Bytes)) {
    accelRemove(dir);
    return;
  }
  enterLean();
  lean_object *msg = ioValue(nvgpu_launch_export(lend(), (uint32_t)k, 1, 1, 1, threads, 1, 1, 1, 1, 1, 0,
                                                 lean_alloc_sarray(1, 0, 0), lean_mk_string(dir),
                                                 lean_mk_string(""), 1, lean_io_mk_world()));
  const int exported = msg && lean_string_size(msg) == 1;
  if (msg) lean_dec(msg);
  if (!exported) {
    accelRemove(dir);
    return;
  }
  struct stat st;
  const uint64_t kh = accelKernelDigest(gcur, kid, dir);
  const uint64_t h = accelCubinPaths(kh, threads, lift, accelOptimized(), kdir, sizeof kdir, cubin, sizeof cubin);
  snprintf(path, sizeof path, "%s/failed", kdir);
  char built[700];
  const int warm = accelBuiltCubin(kh, threads, lift, accelOptimized(), built, sizeof built, NULL);
  pthread_mutex_lock(&buildLock);
  if (warm || stat(path, &st) == 0 || buildFind(h)) {
    pthread_mutex_unlock(&buildLock);
    accelRemove(dir);
    return;
  }
  Build *b = calloc(1, sizeof *b);
  *b = (Build){.h = h, .kh = kh, .threads = threads, .optimized = accelOptimized(), .name = strdup(g->name),
               .dir = strdup(dir)};
  buildQueue(b, jobs);
  pthread_mutex_unlock(&buildLock);
}

// `f`'s module's other kernels queued for the background builds (above), at its first accelerated
// launch on this device (the lock held).
static void accelPrebuild(CUfunction f) {
  CUmodule m = f->mod;
  if (m->prebuilt[gcur]) return;
  m->prebuilt[gcur] = 1;
  const int jobs = accelJobs();
  if (jobs <= 0 || !getenv("NVGPU_LEAN_LIFT")) return;
  accelNvccId();
  // In the order the program asked for them (`funcs` holds the last first), as it likely launches them.
  size_t n = 0;
  for (CUfunction g = m->funcs; g; g = g->next) n++;
  CUfunction *fs = malloc(n * sizeof *fs);
  if (!fs) return;
  size_t i = n;
  for (CUfunction g = m->funcs; g; g = g->next) fs[--i] = g;
  for (i = 0; i < n; i++)
    if (fs[i] != f) accelPrebuildOne(fs[i], (unsigned)fs[i]->maxThreads, jobs);
  free(fs);
}

// A graph's kernels queued for the background builds as its launch starts (the lock not held; taken
// here), each at its node's block size: a program's first launch of a captured step (XLA's command
// buffers) otherwise built its kernels one at a time as each node came, the background workers idle.
static void accelPrebuildGraph(CUgraph g) {
  const int jobs = accelJobs();
  if (!accelArch() || jobs <= 0 || !getenv("NVGPU_LEAN_LIFT")) return;
  for (size_t i = 0; i < g->n; i++) {
    CUgraphNode n = g->nodes[i];
    if (n->child) accelPrebuildGraph(n->child);
    for (unsigned b = 0; b < n->nbodies; b++) accelPrebuildGraph(n->bodies[b]);
    Op *o = n->op;
    if (!n->enabled || !o || o->kind != OP_KERNEL || !o->f) continue;
    if (o->f->k[gcur] < 0 && resolve(o->f) != CUDA_SUCCESS) continue;
    pthread_mutex_lock(&lock);
    accelNvccId();
    accelPrebuildOne(o->f, o->block[0] * o->block[1] * o->block[2], jobs);
    pthread_mutex_unlock(&lock);
  }
}

static int accelCubinMake(const char *name, const char *dir, unsigned threads, uint64_t h, uint64_t kh,
                          const char *kdir, char *cubin, size_t cubinSize);

// An -O0 kernel's launch counted (the lock held): at the `accelTier`-th, its optimized build queued from its
// lifted source (keyed by its -O0 key with the top bit flipped, apart from that build's own); its
// optimized cubin taken where one has appeared.
static void accelTierStep(KernelCubin *e, const char *name) {
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  int jobs;
  if (++e->launches == accelTier() && (jobs = accelJobs()) > 0 && !buildFind(e->h ^ (1ull << 63))) {
    char lifted[700];
    snprintf(lifted, sizeof lifted, "%s/lifted.cu", e->kdir);
    Build *b = calloc(1, sizeof *b);
    *b = (Build){.h = e->h ^ (1ull << 63), .kh = e->kh, .threads = e->threads, .optimized = 1,
                 .name = strdup(name), .lifted = strdup(lifted)};
    buildQueue(b, jobs);
  }
  if (e->seen == tierDone && e->launches % TIER_RECHECK != 0) return;
  e->seen = tierDone;
  char kdir[600], cubin[700];
  struct stat st;
  accelCubinPaths(e->kh, e->threads, lift, 1, kdir, sizeof kdir, cubin, sizeof cubin);
  if (stat(cubin, &st) == 0) {
    snprintf(e->cubin, sizeof e->cubin, "%s", cubin);
    e->optimized = 1;
  }
}

// The lifted kernel's cubin for this launch's kernel (`name`, `dir`'s kernel.jsonl) and block size:
// `cubin` set to it, lifting and compiling it on first use (or waiting for its background build); the
// time that took added to the thread's `profBuilt`, which a profiler's kernel time leaves out.
// Whether the calling thread's last `accelCubin` let the device lock go for a build (its own, or waiting for
// another's): what was read from the device before it may since have changed (`accelKernel`).
static __thread int accelLetGo;

static int accelCubin(const char *name, const char *dir, int kid, unsigned threads, char *cubin, size_t cubinSize) {
  accelLetGo = 0;
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  if (!lift) {
    note("NVGPU_LEAN_ACCEL needs NVGPU_LEAN_LIFT, the tools/lift directory");
    return 0;
  }
  const unsigned tier = accelTier();
  pthread_mutex_lock(&buildLock);
  KernelCubin *e = *kernelCubinAt(gcur, kid, threads);
  if (e) {
    if (tier && !e->optimized) accelTierStep(e, name);
    snprintf(cubin, cubinSize, "%s", e->cubin);
    pthread_mutex_unlock(&buildLock);
    return 1;
  }
  pthread_mutex_unlock(&buildLock);
  char kdir[600];
  const uint64_t kh = accelKernelDigest(gcur, kid, dir);
  struct stat st;
  int optimized = accelOptimized(), ok = 0;
  uint64_t h = 0;
  char firstCubin[700] = "";
  if (tier) {
    // Its optimized build, where one is there.
    accelCubinPaths(kh, threads, lift, 1, kdir, sizeof kdir, cubin, cubinSize);
    optimized = ok = stat(cubin, &st) == 0;
  }
  if (!ok) {
    h = accelCubinPaths(kh, threads, lift, optimized, kdir, sizeof kdir, cubin, cubinSize);
    ok = stat(cubin, &st) == 0;
  }
  snprintf(firstCubin, sizeof firstCubin, "%s", cubin);
  if (!ok) {
    // Built with the device lock (`lock`, which every caller holds) let go: the lift and compile read
    // only the launch's own directory, and meanwhile the other streams and devices launch, copy and
    // run their collectives, where a cold program's first launches each held every other thread
    // through their compiles (a frontier fit: 960 builds, one at a time, the NCCL workers waiting).
    const uint64_t t0 = nvgpuProfNow();
    accelLetGo = 1;
    pthread_mutex_unlock(&lock);
    ok = accelCubinMake(name, dir, threads, h, kh, kdir, cubin, cubinSize);
    pthread_mutex_lock(&lock);
    profBuilt += nvgpuProfNow() - t0;
  }
  if (!ok) return 0;
  // A first build its cap sent to the optimizers (`accelBuild`) names the optimized build's cubin: no optimized build
  // queued for it.
  if (strcmp(cubin, firstCubin) != 0) optimized = 1;
  pthread_mutex_lock(&buildLock);
  KernelCubin **at = kernelCubinAt(gcur, kid, threads);
  if (!*at && (*at = calloc(1, sizeof **at))) {
    **at = (KernelCubin){.dev = gcur, .kid = kid, .threads = threads, .optimized = optimized || !tier, .kh = kh,
                         .h = h, .seen = tierDone};
    snprintf((*at)->kdir, sizeof (*at)->kdir, "%s", kdir);
    snprintf((*at)->cubin, sizeof (*at)->cubin, "%s", cubin);
    if (!(*at)->optimized) accelTierStep(*at, name);
  }
  pthread_mutex_unlock(&buildLock);
  return 1;
}

// `accelCubin`'s kernel not built yet: built here, or waited for where a background build has it.
static int accelCubinMake(const char *name, const char *dir, unsigned threads, uint64_t h, uint64_t kh,
                          const char *kdir, char *cubin, size_t cubinSize) {
  struct stat st;
  // A kernel this key failed to lift before fails again at once (the build is a function of the key):
  // its build.log says why. Each launch of an unliftable kernel retried the whole build.
  char failed[700];
  snprintf(failed, sizeof failed, "%s/failed", kdir);
  if (stat(failed, &st) == 0) {
    // Why, once a kernel in this process: a background build's refusal was quiet, and the launches the
    // simulator then ran said only "not lifted" (a Rime GEMM's eight, 807 s of the gemm matrix's run).
    static uint64_t told[256];
    static unsigned ntold;
    int seen = 0;
    pthread_mutex_lock(&buildLock);
    for (unsigned i = 0; i < ntold && !seen; i++) seen = told[i] == h;
    if (!seen && ntold < 256) told[ntold++] = h;
    pthread_mutex_unlock(&buildLock);
    if (!seen) {
      char path[760];
      size_t n = 0;
      snprintf(path, sizeof path, "%s/build.log", kdir);
      char *log = slurp(path, &n), *why = log ? strstr(log, "lift: ") : NULL;
      note("%s: the lifter refused it (%.*s)", name, why ? (int)strcspn(why, "\n") : 0, why ? why : "");
      free(log);
    }
    return 0;
  }
  // Being built (in the background, or by another launch: the device lock is let go meanwhile, and two
  // devices' first launches of one kernel each built it, side by side): waited for. Queued, or not
  // built at all: built here, marked as building so the others wait.
  pthread_mutex_lock(&buildLock);
  Build *b = buildFind(h);
  while (b && b->state == 1) pthread_cond_wait(&buildChange, &buildLock);
  // Built meanwhile, by the first build's key or, a cap having sent it to the optimizers, the optimized one's.
  if (accelBuiltCubin(kh, threads, getenv("NVGPU_LEAN_LIFT"), accelOptimized(), cubin, cubinSize, NULL)) {
    pthread_mutex_unlock(&buildLock);
    return 1;
  }
  if (b)
    b->state = 1;
  else if ((b = calloc(1, sizeof *b))) {
    *b = (Build){.h = h, .threads = threads, .state = 1};
    *buildsEnd = b;
    buildsEnd = &b->next;
  }
  pthread_mutex_unlock(&buildLock);
  const int ok = accelBuild(name, dir, NULL, threads, accelOptimized(), kh, kdir, cubin, cubin, cubinSize, 0);
  if (b) {
    pthread_mutex_lock(&buildLock);
    buildDone(b);
    pthread_mutex_unlock(&buildLock);
  }
  return ok;
}

// The harness and the resident memory it keeps.
#include "harness.h"

// The last accelerated launch's directory.
static char accelLastDir[600];

// NVGPU_LEAN_TIMED=1: the device's clock kept as the simulator's. A kernel's first launch on a
// device with its grid, block, cluster, dynamic shared memory and parameters but the addresses they hold
// (`accelParamsDigest`) runs in the simulator, timed, from
// the device's memory (`accelHostAll`); every later one runs accelerated and advances the device's
// clock by that launch's cycles. A kernel whose time depends on its data is charged its first
// launch's. The times are kept in the cache too (accel/launch-times.txt, one line a shape: the model, the
// module's image, the kernel, the parameters' digest, the device, the shape, the cycles), so a later run with the same cache
// (`NVGPU_LEAN_ACCEL_PREPARE`'s) simulates none of the shapes it holds. The model
// (`nvgpu_device_model`: the simulator's libraries and the part's whole configuration, clock and
// overrides included) keeps another build's or setting's times from being read as this one's.
typedef struct {
  char key[400];  // the model, the module's image (its cache directory's name) and the kernel's name
  uint64_t params;  // the parameters' digest (`accelParamsDigest`)
  int g;
  uint32_t grid[3], block[3], cluster[3], smem;
  uint64_t cycles;
} AccelTime;
static AccelTime *accelTimes;
static size_t naccelTimes, capAccelTimes;
static int accelTimesLoaded;

// The calling thread's device's model (`nvgpu_device_model`), asked once a device.
static const char *accelModel(void) {
  static char models[MAX_GPUS][80];
  char *m = models[gcur];
  if (!G.lean) return "none";
  if (!m[0]) {
    lean_object *s = ioValue(nvgpu_device_model(lend(), lean_io_mk_world()));
    snprintf(m, sizeof models[0], "%s", s ? lean_string_cstr(s) : "unknown");
    if (s) lean_dec(s);
  }
  return m;
}

// The launch's parameters as its time depends on them: FNV-1a over the parameter block with every
// 8-byte-aligned word that is an address of a device's memory (`gpuAt`) zeroed, so the buffers a launch
// names leave its key alone, and its scalars (a GEMM's K, a sort's length) and a tensor map's sizes and
// strides do not: two launches of one kernel at one grid whose sizes differ are two shapes.
static uint64_t accelParamsDigest(const Op *o) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < o->paramBytes; i += 8) {
    unsigned char w[8] = {0};
    const uint32_t n = o->paramBytes - i < 8 ? o->paramBytes - i : 8;
    memcpy(w, o->params + i, n);
    uint64_t v;
    memcpy(&v, w, sizeof v);
    if (n == 8 && v && gpuAt((CUdeviceptr)v) >= 0) memset(w, 0, sizeof w);
    h = fnv(w, n, h);
  }
  return h;
}

static void accelTimeKey(const Op *o, char *key, size_t n) {
  const char *d = strrchr(o->f->mod->dir, '/');
  snprintf(key, n, "%s/%s/%s", accelModel(), d ? d + 1 : o->f->mod->dir, o->f->name);
}

// The same kernel at the same launch shape, whatever its parameters.
static int sameShape(const AccelTime *t, const char *key, int g, const Op *o) {
  return t->g == g && t->smem == o->smem && !strcmp(t->key, key) && !memcmp(t->grid, o->grid, sizeof t->grid) &&
         !memcmp(t->block, o->block, sizeof t->block) && !memcmp(t->cluster, o->cluster, sizeof t->cluster);
}

static AccelTime *accelTimeAdd(void) {
  if (naccelTimes == capAccelTimes) {
    size_t cap = capAccelTimes ? 2 * capAccelTimes : 64;
    AccelTime *t = realloc(accelTimes, cap * sizeof *t);
    if (!t) return NULL;
    accelTimes = t;
    capAccelTimes = cap;
  }
  return &accelTimes[naccelTimes++];
}

// The times the cache holds, read once.
static void accelTimesLoad(void) {
  if (accelTimesLoaded) return;
  accelTimesLoaded = 1;
  char path[700];
  snprintf(path, sizeof path, "%s/accel/launch-times.txt", cacheDir);
  FILE *f = fopen(path, "r");
  if (!f) return;
  AccelTime t;
  unsigned long long c, ps;
  while (fscanf(f, "%399s %llx %d %u %u %u %u %u %u %u %u %u %u %llu", t.key, &ps, &t.g, &t.grid[0], &t.grid[1],
                &t.grid[2], &t.block[0], &t.block[1], &t.block[2], &t.cluster[0], &t.cluster[1], &t.cluster[2],
                &t.smem, &c) == 14) {
    t.params = ps;
    t.cycles = c;
    AccelTime *n = accelTimeAdd();
    if (n) *n = t;
  }
  fclose(f);
}

// Parameter sets of one kernel at one launch shape simulated before a further one is charged the first's
// time (`accelTimeOf`): a kernel taking a fresh scalar every launch (a step's seed) is simulated
// `ACCEL_PARAM_SETS` times, not every launch.
#define ACCEL_PARAM_SETS 8

// Whether a launch of `o`'s shape and parameters (`accelParamsDigest`) on the calling thread's device has
// been timed, and its cycles; past `ACCEL_PARAM_SETS` parameter sets of its shape, the first set's (noted
// once a kernel).
static int accelTimeOf(const Op *o, uint64_t *cycles) {
  accelTimesLoad();
  char key[400];
  accelTimeKey(o, key, sizeof key);
  const uint64_t params = accelParamsDigest(o);
  size_t sets = 0, first = 0;
  for (size_t i = 0; i < naccelTimes; i++) {
    if (!sameShape(&accelTimes[i], key, gcur, o)) continue;
    if (accelTimes[i].params == params) {
      *cycles = accelTimes[i].cycles;
      return 1;
    }
    if (sets++ == 0) first = i;
  }
  if (sets < ACCEL_PARAM_SETS) return 0;
  static char noted[MAX_GPUS][64][128];
  int seen = 0;
  for (int i = 0; i < 64 && noted[gcur][i][0]; i++) seen |= !strcmp(noted[gcur][i], o->f->name);
  if (!seen) {
    note("%s: launched with over %d parameter sets at one shape; each further one is charged the first's "
         "simulated time", o->f->name, ACCEL_PARAM_SETS);
    for (int i = 0; i < 64; i++)
      if (!noted[gcur][i][0]) {
        snprintf(noted[gcur][i], sizeof noted[gcur][i], "%s", o->f->name);
        break;
      }
  }
  *cycles = accelTimes[first].cycles;
  return 1;
}

static void accelTimeKeep(const Op *o, uint64_t cycles) {
  uint64_t known;
  if (accelTimeOf(o, &known)) return;
  AccelTime *t = accelTimeAdd();
  if (!t) return;
  accelTimeKey(o, t->key, sizeof t->key);
  t->params = accelParamsDigest(o);
  t->g = gcur;
  memcpy(t->grid, o->grid, sizeof t->grid);
  memcpy(t->block, o->block, sizeof t->block);
  memcpy(t->cluster, o->cluster, sizeof t->cluster);
  t->smem = o->smem;
  t->cycles = cycles;
  char path[700];
  snprintf(path, sizeof path, "%s/accel", cacheDir);
  mkdirs(path);
  snprintf(path, sizeof path, "%s/accel/launch-times.txt", cacheDir);
  // One line, one append (O_APPEND): concurrent writers' lines do not interleave on a local filesystem.
  char line[600];
  const int n = snprintf(line, sizeof line, "%s %016llx %d %u %u %u %u %u %u %u %u %u %u %llu\n", t->key,
                         (unsigned long long)t->params, t->g, t->grid[0],
                         t->grid[1], t->grid[2], t->block[0], t->block[1], t->block[2], t->cluster[0], t->cluster[1],
                         t->cluster[2], t->smem, (unsigned long long)t->cycles);
  const int fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
  if (fd < 0) return;
  if (n > 0 && n < (int)sizeof line && write(fd, line, (size_t)n) != n) {}
  close(fd);
}

// The device's memory as a launch exports it (the lock held): its allocations' range and its modules' data. A
// reserved address range counts only as far as memory is mapped into it: a framework's virtual-memory pool
// reserves the device's whole size up front, and counted whole it took more room on the host's GPU than the
// memory a program had.
static void accelExtents(CUdeviceptr *lo, CUdeviceptr *hi, CUdeviceptr *mlo, CUdeviceptr *mhi) {
  *lo = gpuBase(gcur), *hi = *lo, *mlo = *lo + windowBytes(gcur), *mhi = G.moduleNext;
  for (Alloc *a = G.allocs; a; a = a->next)
    if (!a->reserved && a->base + a->size > *hi) *hi = a->base + a->size;
  for (size_t i = 0; i < G.nmaps; i++)
    if (G.maps[i].base + G.maps[i].size > *hi) *hi = G.maps[i].base + G.maps[i].size;
}

// Before a launch the simulator runs while the accelerated mode keeps memory on the host's GPU
// (`after` 0): every device's pages held only there brought here. After it (`after` 1): every
// page of every device sent before the next accelerated launch (the lock held).
static int accelHostAll(int after) {
  int ok = 1;
  for (int d = 0; d < ngpus && ok; d++) {
    int was = gpuEnter(d);
    CUdeviceptr lo, hi, mlo, mhi;
    accelExtents(&lo, &hi, &mlo, &mhi);
    ok = after ? resWrote(lo, hi - lo, 0) && resWrote(mlo, mhi - mlo, 0)
               : resPull(lo, hi - lo) && resPull(mlo, mhi - mlo);
    gpuLeave(was);
  }
  return ok;
}

// Every device's page table, held across a launch the simulator runs (`accelSimHold`, after the host GPU's
// pages are pulled): held, the launch's writes copy the pages they touch (Lean's update in place needs the only
// reference), so the pages it wrote are the ones that are other objects after it, and only those are sent to the
// host's GPU before the next accelerated launch (`accelSimWrote`). Every page of every device was, the whole
// memory after each simulated launch: a 256 MB segment for a 1 MB buffer (0.87 s), GBs in Dew's cells.
_Static_assert(RES_PAGE == 65536, "the resident pages are the Lean store's (NV.pageSize)");
static lean_object *simHeld[MAX_GPUS];

static void accelSimHold(void) {
  for (int d = 0; d < ngpus; d++) {
    int was = gpuEnter(d);
    if (simHeld[d]) lean_dec(simHeld[d]);
    simHeld[d] = G.lean ? nvgpu_global_chunks(lend()) : NULL;
    gpuLeave(was);
  }
}

static void accelSimDrop(void) {
  for (int d = 0; d < ngpus; d++)
    if (simHeld[d]) lean_dec(simHeld[d]), simHeld[d] = NULL;
}

// Page `i` of a page table (`Store.chunks`: chunks of 1024 `Option ByteArray`s): the page's object, or NULL
// unwritten.
static lean_object *simPage(lean_object *chunks, size_t i) {
  if (i >> 10 >= lean_array_size(chunks)) return NULL;
  lean_object *ch = lean_array_get_core(chunks, i >> 10);
  if ((i & 1023) >= lean_array_size(ch)) return NULL;
  lean_object *o = lean_array_get_core(ch, i & 1023);
  return lean_is_scalar(o) ? NULL : lean_ctor_get(o, 0);
}

// After the launch: the pages that are other objects than before it marked this side's (to be sent), in runs
// split where the window ends and the module segment begins; a device held nothing for marked whole.
static int accelSimWrote(void) {
  int ok = 1;
  for (int d = 0; d < ngpus && ok; d++) {
    int was = gpuEnter(d);
    lean_object *before = simHeld[d];
    simHeld[d] = NULL;
    CUdeviceptr base = gpuBase(d), lo, hi, mlo, mhi;
    accelExtents(&lo, &hi, &mlo, &mhi);
    if (!before || !G.lean) {
      ok = resWrote(lo, hi - lo, 0) && resWrote(mlo, mhi - mlo, 0);
    } else {
      lean_object *now = nvgpu_global_chunks(lend());
      const size_t ranges[2][2] = {{0, (hi - base + RES_PAGE - 1) / RES_PAGE},
                                   {(mlo - base) / RES_PAGE, (mhi - base + RES_PAGE - 1) / RES_PAGE}};
      for (int r = 0; r < 2 && ok; r++)
        for (size_t p = ranges[r][0]; p < ranges[r][1] && ok;) {
          // A chunk the launch never wrote is the same object: its pages skipped at once.
          if ((p & 1023) == 0 && p >> 10 < lean_array_size(before) && p >> 10 < lean_array_size(now) &&
              lean_array_get_core(before, p >> 10) == lean_array_get_core(now, p >> 10)) {
            p += 1024;
            continue;
          }
          if (simPage(before, p) == simPage(now, p)) {
            p++;
            continue;
          }
          size_t e = p + 1;
          while (e < ranges[r][1] && simPage(before, e) != simPage(now, e)) e++;
          ok = resWrote(base + p * RES_PAGE, (e - p) * RES_PAGE, 0);
          p = e;
        }
      lean_dec(now);
    }
    if (before) lean_dec(before);
    gpuLeave(was);
  }
  return ok;
}

static double accelNow(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

// Launch `o` on the host's GPU (the lock held). With NVGPU_LEAN_VERBOSE, its phases' times.
// A launch shape's export, kept for every run directory: once a launch of a kernel with this shape has
// been exported by the Lean side and its lifted kernel built, a launch of it in any directory writes
// const0.bin (its parameters into the kept block) and meta.txt (the memory ranges of the moment between
// its kept lines) itself. Keyed by the ranges too, every allocation the program made exported each
// shape in full again (test_gpu_recurrence: 187 394 full exports, 465 s). Kept per
// directory alone, a step of several kernels met each in a directory (RUN_RING, taken in turn) that last
// held another, and exported it in full (test_gpu_recurrence: 582 144 of 1 949 432 launches, 501 s).
// Read and written under the device lock (`runKernel`); at most SHAPE_MAX kept.
typedef struct ShapeExport {
  int dev, kid;
  uint32_t shape[10];              // grid, block, cluster, dynamic shared bytes
  uint32_t paramBytes, paramBase;  // the parameters' size, and their place in the block
  uint8_t *const0;                 // const0.bin as exported, the last launch's parameters in it
  size_t const0Bytes;
  char *metaHead, *metaTail;       // meta.txt as exported, before and after its memory ranges' lines
  int built;                       // a launch of it got its lifted kernel
  struct ShapeExport *next;
} ShapeExport;
#define SHAPE_BUCKETS 4096
#define SHAPE_MAX 16384
static ShapeExport *shapeExports[SHAPE_BUCKETS];
static unsigned shapeCount;

static unsigned shapeBucket(int dev, int kid, const uint32_t *shape) {
  uint64_t h = fnv(&dev, sizeof dev, 1469598103934665603ull);
  h = fnv(&kid, sizeof kid, h);
  return (unsigned)(fnv(shape, 10 * sizeof *shape, h) % SHAPE_BUCKETS);
}

static ShapeExport *shapeFind(int dev, int kid, const uint32_t *shape, uint32_t paramBytes) {
  for (ShapeExport *e = shapeExports[shapeBucket(dev, kid, shape)]; e; e = e->next)
    if (e->dev == dev && e->kid == kid && e->paramBytes == paramBytes && !memcmp(e->shape, shape, sizeof e->shape))
      return e;
  return NULL;
}

// The shape's meta.txt with memory ranges `extra`, written at `path`.
static int shapeMeta(const ShapeExport *se, const char *path, const char *extra) {
  FILE *f = fopen(path, "w");
  if (!f) return 0;
  int ok = fputs(se->metaHead, f) >= 0 && fputs(extra, f) >= 0 && fputs(se->metaTail, f) >= 0;
  return fclose(f) == 0 && ok;
}

// A resident launch's directory: one of RUN_RING per thread and device, taken in turn and kept between
// launches. A pipelined launch's files stay as the harness reads them while the next launches write
// the others (`accelServe`); a directory is taken again once its last request is answered. Each keeps
// the kernel whose kernel.jsonl it holds and the shape whose meta.txt it holds, so a launch of a kept
// shape (`ShapeExport`) writes its constant block alone, or with meta.txt where the directory held
// another shape, without the Lean side (`accelExport`). Nothing is created or removed per launch.
typedef struct {
  char dir[600];
  int kid;                         // the kernel (`kernelId`) whose kernel.jsonl the directory holds (-1: none)
  ShapeExport *se;                 // the shape whose meta.txt it holds (NULL: none kept)
  char extra[256];                 // and the memory ranges in it
  unsigned long long req;          // the harness request that last read the directory (0: none)
} RunDir;
#define RUN_RING 4
static __thread RunDir runDirs[MAX_GPUS][RUN_RING];
static __thread unsigned runNext[MAX_GPUS];
static __thread RunDir *runCur[MAX_GPUS];  // the directory the thread's last launch on a device took

// Where launch directories live: in memory (/dev/shm) where there is one, so a launch's few small files
// touch no disk, else under the cache's accel/scratch-HOST (a cache a fleet shares: another machine's
// pids are not this one's). A process's are named by its pid and removed as it exits.
static const char *accelScratch(void) {
  static char base[600];
  if (!base[0]) {
    struct stat st;
    if (stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode) && access("/dev/shm", W_OK) == 0)
      snprintf(base, sizeof base, "/dev/shm");
    else
      snprintf(base, sizeof base, "%s/accel/scratch-%s", cacheDir, hostName());
  }
  return base;
}

static void accelScratchRemove(void) {
  char prefix[64], path[900];
  snprintf(prefix, sizeof prefix, "nvgpu-lean-run-%d-", (int)getpid());
  DIR *d = opendir(accelScratch());
  if (!d) return;
  for (struct dirent *e; (e = readdir(d));)
    if (!strncmp(e->d_name, prefix, strlen(prefix))) {
      snprintf(path, sizeof path, "%s/%s", accelScratch(), e->d_name);
      accelRemove(path);
    }
  closedir(d);
}

// A run directory's kept export dropped: its next launch exports in full.
static void runDirForget(RunDir *rd) {
  rd->kid = -1;
  rd->se = NULL;
}

// The calling thread's next run directory on this device, created on first use, once the harness has
// answered the request that last read it.
static RunDir *runDirTake(void) {
  RunDir *rd = runCur[gcur] = &runDirs[gcur][runNext[gcur]++ % RUN_RING];
  if (rd->req && !accelDrain(rd->req)) return NULL;
  if (rd->dir[0]) return rd;
  static int registered;
  if (!registered) registered = atexit(accelScratchRemove) == 0;
  mkdirs(accelScratch());
  snprintf(rd->dir, sizeof rd->dir, "%s/nvgpu-lean-run-%d-XXXXXX", accelScratch(), (int)getpid());
  if (!mkdtemp(rd->dir)) {
    note("cannot create a directory under %s", accelScratch());
    rd->dir[0] = 0;
    return NULL;
  }
  runDirForget(rd);
  return rd;
}

// A launch directory's files copied into the cache under a name of their own (`kept`): a failed
// launch's, which `accelLastDir` and its note report.
static int accelKeepFiles(const char *dir, char *kept, size_t keptSize) {
  char from[900], to[900];
  snprintf(kept, keptSize, "%s/accel/run-XXXXXX", cacheDir);
  if (!mkdtemp(kept)) return 0;
  DIR *d = opendir(dir);
  for (struct dirent *e; d && (e = readdir(d));) {
    if (e->d_name[0] == '.') continue;
    snprintf(from, sizeof from, "%s/%s", dir, e->d_name);
    snprintf(to, sizeof to, "%s/%s", kept, e->d_name);
    size_t n = 0;
    char *bytes = slurp(from, &n);
    if (bytes) spill(to, bytes, n);
    free(bytes);
  }
  if (d) closedir(d);
  return 1;
}

// The thread's last run directory on this device as its launch fails: its files kept in the cache
// (`accelKeepFiles`, `dir` then naming them), the directory itself replaced at its next turn.
static void accelKeepRunDir(char *dir, size_t dirSize) {
  RunDir *rd = runCur[gcur];
  if (!rd || !rd->dir[0] || strcmp(dir, rd->dir) != 0) return;
  runDirForget(rd);
  char kept[600];
  if (accelKeepFiles(rd->dir, kept, sizeof kept)) snprintf(dir, dirSize, "%s", kept);
  accelRemove(rd->dir);
  rd->dir[0] = 0;
}

// Where kernel.jsonl's first line puts the parameters in the constant block (`"paramBase":N`): read
// from its first kilobytes, which hold it before the kernel's banks.
static int accelParamBase(const char *dir, uint32_t *base) {
  char path[700], head[2048];
  snprintf(path, sizeof path, "%s/kernel.jsonl", dir);
  FILE *f = fopen(path, "r");
  if (!f) return 0;
  size_t n = fread(head, 1, sizeof head - 1, f);
  fclose(f);
  head[n] = 0;
  const char *p = strstr(head, "\"paramBase\":");
  if (!p) return 0;
  *base = (uint32_t)strtoul(p + strlen("\"paramBase\":"), NULL, 10);
  return 1;
}

// The launch `o` exported to `dir` by the device (`nvgpu_launch_export`: const0.bin, meta.txt, and
// kernel.jsonl with `withKernel`). 0 on failure (reported).
static int accelLeanExport(Op *o, const char *dir, const char *extra, int withKernel) {
  enterLean();
  lean_object *pb = lean_alloc_sarray(1, o->paramBytes, o->paramBytes);
  memcpy(lean_sarray_cptr(pb), o->params, o->paramBytes);
  lean_object *msg = ioValue(nvgpu_launch_export(lend(), (uint32_t)o->f->k[gcur], o->grid[0], o->grid[1],
                                                 o->grid[2], o->block[0], o->block[1], o->block[2],
                                                 o->cluster[0], o->cluster[1], o->cluster[2], o->smem,
                                                 pb, lean_mk_string(dir), lean_mk_string(extra),
                                                 (uint8_t)withKernel, lean_io_mk_world()));
  if (!msg) return 0;
  const int ok = lean_string_size(msg) == 1;
  if (!ok) note("%s", lean_string_cstr(msg));
  lean_dec(msg);
  return ok;
}

// The launch `o` exported for the harness, the calling thread's device's global and module memory
// ranges set: resident (`reuse`), into the thread's next run directory, its kept export used where it
// fits; else into a fresh directory under the cache's accel/. 0 on failure (reported).

static int accelExportRaw(Op *o, char *dir, size_t dirSize, CUdeviceptr *lo, CUdeviceptr *hi, CUdeviceptr *mlo,
                          CUdeviceptr *mhi, int reuse);
// Diagnostic: an export's const0.bin (its parameters zeroed) and meta.txt digested on the resident trace.
static int accelExport(Op *o, char *dir, size_t dirSize, CUdeviceptr *lo, CUdeviceptr *hi, CUdeviceptr *mlo,
                       CUdeviceptr *mhi, int reuse) {
  const int ok = accelExportRaw(o, dir, dirSize, lo, hi, mlo, mhi, reuse);
  if (ok && resTrace()) {
    char path[700];
    uint64_t d[3] = {0xcbf29ce484222325ull, 0xcbf29ce484222325ull, 0xcbf29ce484222325ull};
    size_t n = 0, mn = 0, kn = 0;
    uint32_t base = 0;
    snprintf(path, sizeof path, "%s/const0.bin", dir);
    uint8_t *c0 = (uint8_t *)slurp(path, &n);
    if (c0 && accelParamBase(dir, &base))
      for (size_t i = base; i < n && i < base + o->paramBytes; i++) c0[i] = 0;
    for (size_t i = 0; c0 && i < n; i++) d[0] = (d[0] ^ c0[i]) * 0x100000001b3ull;
    snprintf(path, sizeof path, "%s/meta.txt", dir);
    uint8_t *m = (uint8_t *)slurp(path, &mn);
    for (size_t i = 0; m && i < mn; i++) d[1] = (d[1] ^ m[i]) * 0x100000001b3ull;
    snprintf(path, sizeof path, "%s/kernel.jsonl", dir);
    uint8_t *k = (uint8_t *)slurp(path, &kn);
    for (size_t i = 0; k && i < kn; i++) d[2] = (d[2] ^ k[i]) * 0x100000001b3ull;
    fprintf(stderr, "nvgpu-lean: res d%d export %s: const0 %zu bytes %016llx (base %u), meta %zu %016llx, kernel %zu %016llx\n",
            gcur, o->f->name, n, (unsigned long long)d[0], base, mn, (unsigned long long)d[1], kn, (unsigned long long)d[2]);
    if (m) fprintf(stderr, "nvgpu-lean: res d%d export %s meta: %.*s\n", gcur, o->f->name, (int)(mn < 600 ? mn : 600), (char *)m);
    if (k) {
      size_t h = 0;
      while (h < kn && k[h] != '\n') h++;
      fprintf(stderr, "nvgpu-lean: res d%d export %s header: %.*s\n", gcur, o->f->name, (int)(h < 6000 ? h : 6000), (char *)k);
    }
    if (c0) {
      fprintf(stderr, "nvgpu-lean: res d%d export %s const0:", gcur, o->f->name);
      for (size_t i = 0; i < n; i += 4) {
        uint32_t w = 0;
        memcpy(&w, c0 + i, n - i < 4 ? n - i : 4);
        if (w) fprintf(stderr, " %zx=%x", i, w);
      }
      fprintf(stderr, "\n");
    }
    free(c0);
    free(m);
    free(k);
  }
  return ok;
}
static int accelExportRaw(Op *o, char *dir, size_t dirSize, CUdeviceptr *lo, CUdeviceptr *hi, CUdeviceptr *mlo,
                          CUdeviceptr *mhi, int reuse) {
  // The kernel's identity (`kernelId`), which its module's next load at its home keeps: what it kept
  // serves that load's launches too.
  const int kid = o->f->kid[gcur];
  // The kernel's bank 3 (`__constant__` data), which the export reads from the device's memory (`Api.current`), made
  // current here first: the page holding it may be the host GPU's alone (dropped after a launch sent it, `resDrop`),
  // and the export read zeros there (a cold top-k's raft warpsort, its bank's page dropped at the launch before,
  // took every row's indices alike).
  if (o->f->bank3Bytes && !resPull(o->f->bank3[gcur], o->f->bank3Bytes)) return 0;
  if (o->f->bank3Bytes && resTrace()) {
    lean_object *b3 = ioValue(nvgpu_read(lend(), o->f->bank3[gcur], o->f->bank3Bytes, lean_io_mk_world()));
    uint64_t x = 0xcbf29ce484222325ull;
    for (uint32_t j = 0; b3 && j < o->f->bank3Bytes; j++) x = (x ^ lean_sarray_cptr(b3)[j]) * 0x100000001b3ull;
    fprintf(stderr, "nvgpu-lean: res d%d export %s: bank 3 at %#llx, %u bytes, digest %016llx\n", gcur, o->f->name,
            (unsigned long long)o->f->bank3[gcur], o->f->bank3Bytes, (unsigned long long)x);
    if (b3) lean_dec(b3);
  }
  accelExtents(lo, hi, mlo, mhi);
  char extra[256], path[700];
  snprintf(extra, sizeof extra, "globalBase %llu\nglobalSize %llu\nmoduleBase %llu\nmoduleSize %llu",
           (unsigned long long)*lo, (unsigned long long)(*hi - *lo), (unsigned long long)*mlo,
           (unsigned long long)(*mhi - *mlo));
  if (!reuse) {
    snprintf(dir, dirSize, "%s/accel", cacheDir);
    mkdirs(dir);
    snprintf(dir, dirSize, "%s/accel/run-XXXXXX", cacheDir);
    if (!mkdtemp(dir)) {
      note("cannot create a directory under %s/accel", cacheDir);
      return 0;
    }
    return accelLeanExport(o, dir, extra, 1);
  }
  RunDir *rd = runDirTake();
  if (!rd) return 0;
  snprintf(dir, dirSize, "%s", rd->dir);
  const uint32_t shape[10] = {o->grid[0], o->grid[1], o->grid[2], o->block[0], o->block[1], o->block[2],
                              o->cluster[0], o->cluster[1], o->cluster[2], o->smem};
  // A kept shape: its constant block with this launch's parameters is all that differs from its last
  // launch (`NV.Core.constBank0` writes them at the kernel's parameter base), and meta.txt is the shape's. Not for a
  // kernel with a bank 3, which the program may write between its launches (a host copy to a `__constant__`): its
  // block exported each launch.
  ShapeExport *se = o->f->bank3Bytes ? NULL : shapeFind(gcur, kid, shape, o->paramBytes);
  if (se && se->built) {
    memcpy(se->const0 + se->paramBase, o->params, o->paramBytes);
    snprintf(path, sizeof path, "%s/const0.bin", dir);
    if (!spill(path, se->const0, se->const0Bytes)) return 0;
    if (rd->se == se && !strcmp(rd->extra, extra)) return 1;
    snprintf(path, sizeof path, "%s/meta.txt", dir);
    if (!shapeMeta(se, path, extra)) return 0;
    rd->se = se;
    snprintf(rd->extra, sizeof rd->extra, "%s", extra);
    // Another kernel's listing removed, so nothing lifts it as this one's (the built kernel needs none).
    if (rd->kid != kid) {
      snprintf(path, sizeof path, "%s/kernel.jsonl", dir);
      unlink(path);
      rd->kid = -1;
    }
    return 1;
  }
  const int withKernel = rd->kid != kid;
  runDirForget(rd);
  if (!accelLeanExport(o, dir, extra, withKernel)) return 0;
  rd->kid = kid;
  snprintf(rd->extra, sizeof rd->extra, "%s", extra);
  if (se) {  // kept, its kernel not built yet: this launch's build marks it (`accelKernel`)
    rd->se = se;
    return 1;
  }
  if (shapeCount >= SHAPE_MAX || o->f->bank3Bytes) return 1;
  size_t n = 0, mn = 0;
  uint32_t base = 0;
  snprintf(path, sizeof path, "%s/const0.bin", dir);
  uint8_t *c0 = (uint8_t *)slurp(path, &n);
  snprintf(path, sizeof path, "%s/meta.txt", dir);
  char *meta = (char *)slurp(path, &mn);
  // The ranges' lines as `accelLeanExport` handed them over, once in meta.txt; the lines around them kept.
  char *at = meta ? strstr(meta, extra) : NULL;
  if (!c0 || !at || strstr(at + 1, extra) || !accelParamBase(dir, &base) || base + o->paramBytes > n) {
    free(c0);
    free(meta);
    return 1;
  }
  se = calloc(1, sizeof *se);
  *se = (ShapeExport){.dev = gcur, .kid = kid, .paramBytes = o->paramBytes, .paramBase = base, .const0 = c0,
                      .const0Bytes = n, .metaHead = meta, .metaTail = strdup(at + strlen(extra))};
  *at = 0;
  memcpy(se->shape, shape, sizeof shape);
  const unsigned b = shapeBucket(gcur, kid, shape);
  se->next = shapeExports[b];
  shapeExports[b] = se;
  shapeCount++;
  rd->se = se;
  return 1;
}

// NVGPU_LEAN_ACCEL_PREPARE=1: every launch run by the simulator, its kernel lifted and compiled for
// NVGPU_LEAN_ACCEL's target and the harness built, all into the cache, and (with NVGPU_LEAN_TIMED=1)
// each launch shape's time kept in it (`accelTimeKeep`): a later accelerated run with the same cache
// compiles nothing and simulates nothing it saw here. Needs no GPU.
static int accelPreparing(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_PREPARE");
  return accelArch() && v && strcmp(v, "0") != 0;
}

static int accelPrepareKernel(Op *o) {
  char dir[600], bin[700], sdir[600];
  CUdeviceptr lo, hi, mlo, mhi;
  if (!accelHarness(sdir, sizeof sdir, bin, sizeof bin)) return 0;
  if (!accelExport(o, dir, sizeof dir, &lo, &hi, &mlo, &mhi, 0)) return 0;
  accelPrebuild(o->f);
  int ok = accelCubin(o->f->name, dir, o->f->kid[gcur], o->block[0] * o->block[1] * o->block[2], bin, sizeof bin);
  if (ok) accelRemove(dir);
  return ok;
}

// NVGPU_LEAN_ACCEL_SIMULATE: comma-separated substrings; a kernel whose name holds one is left to the
// simulator, as one the lifter cannot take (a lifted kernel that does not finish on the host's GPU).
static int accelSimulated(const char *name) { return accelListed("NVGPU_LEAN_ACCEL_SIMULATE", name); }

static CUresult accelKernel(Op *o) {
  double tp[6];
  tp[0] = accelNow();
  CUfunction f = o->f;
  if (accelSimulated(f->name)) {
    accelLiftFailed = 2;  // the simulator's by NVGPU_LEAN_ACCEL_SIMULATE: no "not lifted" note
    accelLastDir[0] = 0;
    return CUDA_ERROR_LAUNCH_FAILED;
  }
  // A pipelined launch before this one failed (`accelAsyncFailed`): the device's memory is no longer
  // known, and every launch after it fails, as on a real GPU after an asynchronous error.
  if (accelAsyncFailed) {
    accelLastDir[0] = 0;
    return CUDA_ERROR_LAUNCH_FAILED;
  }
  char dir[600];
  CUdeviceptr lo, hi, mlo, mhi;
  CUresult r = CUDA_ERROR_LAUNCH_FAILED;
  lean_object *g = NULL, *m = NULL;
  char path[700], bin[700];
  // A kernel NVGPU_LEAN_ACCEL_SPILL names, beside resident memory: that memory brought here first, the
  // launch run from files, and the pages it changed taken back where they are kept (`accelTakeBack`'s
  // writes: a page the host's GPU holds is written there, `resPoke`).
  const int spilled = resOn() && (accelListed("NVGPU_LEAN_ACCEL_SPILL", f->name) || accelCheckOf(f->name));
  // A resident launch's directory is its thread's for the device, kept between launches (`runDirs`).
  const int reuse = resOn() && !spilled;
  if (!accelExport(o, dir, sizeof dir, &lo, &hi, &mlo, &mhi, reuse)) goto done;
  tp[1] = accelNow();
  const double exported = tp[1] - tp[0];
  // The kernel's lifted cubin first: a build lets the device lock go (`accelCubin`), and the other streams'
  // launches and copies meanwhile change the device's memory, which the launch must read as it is after
  // them. Its memory taken before the build (resident pages moved to the host's GPU, or a snapshot to run
  // from and take back against) lost those writes: the launch read stale operands, and its pages taken
  // back over their writes (receipt NVGL-mixed-check-b300-1: a read's sources mixed from stale rows,
  // NaN cotangents, and plain XLA fusions differing from the simulator's run of the same memory).
  accelPrebuild(f);
  if (!accelCubin(f->name, dir, o->f->kid[gcur], o->block[0] * o->block[1] * o->block[2], bin, sizeof bin)) {
    accelLiftFailed = 1;
    goto done;
  }
  const double built = accelNow() - tp[1];
  // A build let the device lock go, and the other threads meanwhile loaded modules, allocated and wrote: the
  // launch exported again, as the device is now. Its export before the build ran stale: the memory's ranges
  // (grown, the pages past them neither sent nor mapped: a top-k's scatter of module data read zeros there), and
  // with them every other thing an export reads from the device (a cold top-k's raft warpsort, built for 1.3 to
  // 4 s, ran from its export before the build and took every row's indices alike, wrong in each run whose build no
  // module's load overlapped, which alone exported again; right in each that did, and when built first, checked).
  // A spilled launch's export is a directory of its own (not the thread's run directory): the one before the
  // build removed first.
  if (accelLetGo) {
    if (!reuse) accelRemove(dir);
    if (!accelExport(o, dir, sizeof dir, &lo, &hi, &mlo, &mhi, reuse)) goto done;
  }
  tp[1] = accelNow();
  if (spilled && !accelHostAll(0)) goto done;
  if (reuse) {
    if (runCur[gcur]->se) runCur[gcur]->se->built = 1;
    // Resident: the pages written here since sent, the launch run on the host's GPU's copy, which
    // then holds every page.
    if (!resStart() || !resCover(0, hi - lo, windowBytes(gcur)) || !resCover(1, mhi - mlo, MODULE_BYTES)) {
      // Memory past the host GPU's room (an emulated 80 GB device on a 24 GB A10): the launch is the
      // simulator's, the harness and what it holds kept for the launches that fit.
      if (resRefused) {
        // The span the device's allocations cover, not what they hold: a framework's preallocated pool
        // (XLA_PYTHON_CLIENT_PREALLOCATE, its share of the emulated device) counts whole.
        note("its memory (%.1f GB: allocations %.1f, modules %.1f) has no room on the host's GPU",
             (double)(hi - lo + mhi - mlo) / 1e9, (double)(hi - lo) / 1e9, (double)(mhi - mlo) / 1e9);
        accelLiftFailed = 3;  // its own note, not stream.h's "not lifted"
      }
      goto done;
    }
    ResSeg *sg = &res.seg[gcur][0], *sm = &res.seg[gcur][1];
    if (resTrace()) {
      // Its parameters as 8-byte words (the buffers it names), and its module's data.
      char words[640];
      size_t at = 0;
      for (uint32_t w = 0; w + 8 <= o->paramBytes && at + 24 < sizeof words; w += 8) {
        uint64_t v;
        memcpy(&v, (const uint8_t *)o->params + w, 8);
        at += (size_t)snprintf(words + at, sizeof words - at, " %#llx", (unsigned long long)v);
      }
      words[at] = 0;
      fprintf(stderr, "nvgpu-lean: res d%d launch %s: global %#llx..%#llx, modules %#llx..%#llx, host pages s0 %llu..%llu s1 %llu..%llu, "
              "its module's data from %#llx, thread %ld, params%s\n",
              gcur, f->name, (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)mlo,
              (unsigned long long)mhi, (unsigned long long)sg->hostLo, (unsigned long long)sg->hostHi,
              (unsigned long long)sm->hostLo, (unsigned long long)sm->hostHi, (unsigned long long)f->mod->base[gcur],
              (long)syscall(SYS_gettid), words);
    }
    if (!resMove(0, 0, sg->size / RES_PAGE, 1) || !resMove(1, 0, sm->size / RES_PAGE, 1) || !resDrop(0) ||
        !resDrop(1))
      goto done;
    tp[2] = accelNow();
    char req[1600];
    snprintf(req, sizeof req, "run %s %s %d %d", bin, dir, 2 * gcur, 2 * gcur + 1);
    // Pipelined: sent, its answer read when the harness is next asked anything (`accelServe`), its
    // directory not written again until then (`runDirs`).
    if (!accelServe(req, dir, f->name, 0)) goto done;
    runCur[gcur]->req = accelSent;
    // Any page the launch's memory covers may have changed there: which ones, the harness says when
    // this side next needs them (`resSync`), rather than every page being fetched back.
    sg->runs++, sm->runs++;
    r = CUDA_SUCCESS;
    tp[4] = tp[5] = accelNow();
    if (getenv("NVGPU_LEAN_VERBOSE"))
      fprintf(stderr, "nvgpu-lean: accel %s (resident): export %.6f s, pages sent %.6f s, build %.6f s, sent %.6f s\n",
              f->name, exported, tp[2] - tp[1], built, tp[4] - tp[2]);
    goto done;
  }
  tp[2] = accelNow();
  if (!(g = accelRead(lo, hi - lo)) || !(m = accelRead(mlo, mhi - mlo))) goto done;
  snprintf(path, sizeof path, "%s/global.bin", dir);
  if (!spill(path, lean_sarray_cptr(g), hi - lo)) goto done;
  snprintf(path, sizeof path, "%s/module.bin", dir);
  if (!spill(path, lean_sarray_cptr(m), mhi - mlo)) goto done;
  tp[3] = accelNow();
  char req[1600];
  snprintf(req, sizeof req, "%s %s", bin, dir);
  if (!accelServe(req, dir, f->name, 1)) goto done;
  tp[4] = accelNow();
  size_t n;
  uint8_t *after;
  snprintf(path, sizeof path, "%s/out.bin", dir);
  if (!(after = (uint8_t *)slurp(path, &n)) || n != hi - lo) {
    free(after);
    note("the lifted kernel's global memory is missing or short");
    goto done;
  }
  int ok = accelTakeBack(lo, lean_sarray_cptr(g), after, n);
  free(after);
  if (!ok) goto done;
  snprintf(path, sizeof path, "%s/out-module.bin", dir);
  if (!(after = (uint8_t *)slurp(path, &n)) || n != mhi - mlo) {
    free(after);
    note("the lifted kernel's module memory is missing or short");
    goto done;
  }
  ok = accelTakeBack(mlo, lean_sarray_cptr(m), after, n);
  free(after);
  // Not every page marked this side's after it: a page the take-back wrote to the host's GPU alone
  // (`resPoke`) would be sent over from here as it was before the launch, its output lost (Dew's top-k
  // reference selection, its scatter spilled: every index lost, 466 of 3360 mask bits wrong, 2 of 2 runs).
  if (ok) r = CUDA_SUCCESS;
  tp[5] = accelNow();
  if (getenv("NVGPU_LEAN_VERBOSE"))
    fprintf(stderr, "nvgpu-lean: accel %s: export %.3f s, memory out %.3f s (%.1f MB), build %.3f s, run %.3f s, "
            "memory back %.3f s\n", f->name, exported, tp[3] - tp[2], (double)(hi - lo + mhi - mlo) / 1e6, built,
            tp[4] - tp[3], tp[5] - tp[4]);
done:
  if (g) lean_dec(g);
  if (m) lean_dec(m);
  if (reuse) {
    if (r != CUDA_SUCCESS) accelKeepRunDir(dir, sizeof dir);
  } else if (r == CUDA_SUCCESS && !accelCheckOf(f->name))
    accelRemove(dir);
  snprintf(accelLastDir, sizeof accelLastDir, "%s", dir);
  return r;
}

// NVGPU_LEAN_ACCEL_CHECK (`accelCheckOf`): an accelerated launch run by the simulator too, from the
// same memory, and the two results compared. A launch that differs is reported with its directory (kept, with
// the simulator's result as final.bin, which `tools/lift/lift-run` compares against); the
// simulator's result is the one kept. Slow: it simulates every launch it checks.
static CUresult accelChecked(Op *o) {
  // The lifted cubin built before the memory is read: a build lets the device lock go (`accelCubin`), and
  // the other streams' writes meanwhile belong in the memory both runs start from, not in the snapshot the
  // run is compared with and taken back to (`accelKernel`).
  if (!accelSimulated(o->f->name)) {
    char dir[600], bin[700];
    CUdeviceptr lo, hi, mlo, mhi;
    if (!accelExport(o, dir, sizeof dir, &lo, &hi, &mlo, &mhi, 0)) return CUDA_ERROR_LAUNCH_FAILED;
    accelPrebuild(o->f);
    const int built =
        accelCubin(o->f->name, dir, o->f->kid[gcur], o->block[0] * o->block[1] * o->block[2], bin, sizeof bin);
    accelRemove(dir);
    if (!built) {
      accelLiftFailed = 1;
      return CUDA_ERROR_LAUNCH_FAILED;
    }
  }
  // Beside resident memory, that memory brought here first (`accelKernel` spills a checked kernel).
  if (resOn() && !accelHostAll(0)) return CUDA_ERROR_LAUNCH_FAILED;
  CUdeviceptr lo, hi, mlo, mhi;
  accelExtents(&lo, &hi, &mlo, &mhi);
  (void)mlo, (void)mhi;
  lean_object *before = accelRead(lo, hi - lo);
  if (!before) return CUDA_ERROR_LAUNCH_FAILED;
  CUresult r = accelKernel(o);
  // The pages the take-backs wrote straight to the host's GPU (`resPoke`) brought here before the device's
  // memory is read raw, or run by the simulator: read stale, every page the lifted kernel wrote there
  // differed from the simulator's (receipt nvgpu-walk-6, recurrence_solved_mosaic_gpu_kernel, 6112 bytes).
  const int pulled = !resOn() || accelHostAll(0);
  lean_object *accel = r == CUDA_SUCCESS && pulled ? accelRead(lo, hi - lo) : NULL;
  if (!accel) {
    lean_dec(before);
    return r == CUDA_SUCCESS ? CUDA_ERROR_LAUNCH_FAILED : r;
  }
  // The memory as it was, then the simulator's run.
  if (!accelTakeBack(lo, lean_sarray_cptr(accel), lean_sarray_cptr(before), hi - lo) || (resOn() && !accelHostAll(0)))
    r = CUDA_ERROR_LAUNCH_FAILED;
  lean_dec(before);
  lean_object *sim = NULL;
  if (r == CUDA_SUCCESS) {
    lean_object *pb = lean_alloc_sarray(1, o->paramBytes, o->paramBytes);
    memcpy(lean_sarray_cptr(pb), o->params, o->paramBytes);
    lean_object *res = ioValue(nvgpu_launch(G.lean, (uint32_t)o->f->k[gcur], o->grid[0], o->grid[1], o->grid[2],
                                            o->block[0], o->block[1], o->block[2], o->cluster[0], o->cluster[1],
                                            o->cluster[2], o->smem, pb, LAUNCH_FUNCTIONAL, lean_io_mk_world()));
    if (!res) {
      G.lean = NULL;
      r = CUDA_ERROR_LAUNCH_FAILED;
    } else if (!take(res) || !(sim = accelRead(lo, hi - lo)))
      r = CUDA_ERROR_LAUNCH_FAILED;
  }
  if (sim) {
    const uint8_t *a = lean_sarray_cptr(accel), *s = lean_sarray_cptr(sim);
    size_t n = hi - lo, bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
      if (a[i] != s[i] && bad++ == 0) first = i;
    char path[700];
    snprintf(path, sizeof path, "%s/final.bin", accelLastDir);
    if (bad) {
      spill(path, s, n);
      fprintf(stderr, "nvgpu-lean: accel check: %s differs from the simulator in %zu bytes (first at %#llx): %s\n",
              o->f->name, bad, (unsigned long long)(lo + first), accelLastDir);
    } else {
      accelRemove(accelLastDir);
    }
    lean_dec(sim);
    // The simulator's result, kept, sent before the next accelerated launch.
    if (resOn() && !accelHostAll(1)) r = CUDA_ERROR_LAUNCH_FAILED;
  }
  lean_dec(accel);
  return r;
}
