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
static int accelRun(const char *what, const char *cmd, const char *log) {
  char *full = malloc(strlen(cmd) + strlen(log) + 32);
  sprintf(full, "{ %s; } > '%s' 2>&1", cmd, log);
  int st = system(full);
  free(full);
  if (st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 0) return 1;
  size_t n = 0;
  char *out = slurp(log, &n);
  size_t from = n > 600 ? n - 600 : 0;
  note("%s failed: %.*s", what, (int)(n - from), out ? out + from : "");
  free(out);
  return 0;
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

// A digest of the lifter's sources (`lift.py`, `rt.cuh`, `main.cu`): what is built from them is rebuilt
// when they change. Read once a process: they do not change under a running program, and reading them
// for every launch cost each a quarter of a megabyte hashed.
static uint64_t accelSources(const char *lift) {
  static uint64_t h;
  static int done;
  if (!done) {
    const char *sources[] = {"lift.py", "rt.cuh", "main.cu"};
    char path[700];
    h = 1469598103934665603ull;
    for (int i = 0; i < 3; i++) {
      snprintf(path, sizeof path, "%s/%s", lift, sources[i]);
      h = fnvFile(path, h);
    }
    done = 1;
  }
  return h;
}

// Each kernel's digest (its kernel.jsonl's), by device and kernel: a kernel's lift key without reading
// its file again at every launch.
typedef struct KernelDigest {
  int dev, k;
  uint64_t h;
  struct KernelDigest *next;
} KernelDigest;
static KernelDigest *kernelDigests;
static pthread_mutex_t kernelDigestLock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t accelKernelDigest(int dev, int k, const char *dir) {
  pthread_mutex_lock(&kernelDigestLock);
  for (KernelDigest *e = kernelDigests; e; e = e->next)
    if (e->dev == dev && e->k == k) {
      uint64_t h = e->h;
      pthread_mutex_unlock(&kernelDigestLock);
      return h;
    }
  pthread_mutex_unlock(&kernelDigestLock);
  char path[700];
  snprintf(path, sizeof path, "%s/kernel.jsonl", dir);
  uint64_t h = fnvFile(path, 1469598103934665603ull);
  KernelDigest *e = malloc(sizeof *e);
  *e = (KernelDigest){dev, k, h, NULL};
  pthread_mutex_lock(&kernelDigestLock);
  e->next = kernelDigests;
  kernelDigests = e;
  pthread_mutex_unlock(&kernelDigestLock);
  return h;
}

// The lifted kernel's cubin for this launch's kernel (`name`, `dir`'s kernel.jsonl) and block size:
// `cubin` set to it, lifting and compiling it on first use.
static int accelCubin(const char *name, const char *dir, int k, unsigned threads, char *cubin, size_t cubinSize) {
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  const char *nvcc = getenv("NVGPU_LEAN_ACCEL_NVCC") ? getenv("NVGPU_LEAN_ACCEL_NVCC") : "nvcc";
  const char *flags = getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS") ? getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS") : "";
  if (!lift) {
    note("NVGPU_LEAN_ACCEL needs NVGPU_LEAN_LIFT, the tools/lift directory");
    return 0;
  }
  // The lifted kernel's own compile: NVVM's optimizer off unless NVGPU_LEAN_ACCEL_OPTIMIZE=1. A lifted
  // kernel is large generated code a run compiles once and a test-sized launch runs briefly: on an
  // A100, NVVM's -O0 compiled one in 2.4 s against 22 s at its default, the results bit-identical
  // either way (-fmad=false, -ftz=false and the lifter's own rounding fix every operation).
  const char *optimize = getenv("NVGPU_LEAN_ACCEL_OPTIMIZE");
  const char *opt = optimize && strcmp(optimize, "0") != 0 ? "" : "-Xcicc -O0";
  char path[700];
  uint64_t h = fnv(accelArch(), strlen(accelArch()), 1469598103934665603ull);
  h = fnv(&threads, sizeof threads, h);
  h = fnv(opt, strlen(opt), h);
  const uint64_t kh = accelKernelDigest(gcur, k, dir), sh = accelSources(lift);
  h = fnv(&kh, sizeof kh, h);
  h = fnv(&sh, sizeof sh, h);
  char kdir[600];
  snprintf(kdir, sizeof kdir, "%s/accel/%016llx", cacheDir, (unsigned long long)h);
  snprintf(cubin, cubinSize, "%s/lifted.cubin", kdir);
  struct stat st;
  if (stat(cubin, &st) == 0) return 1;
  // A kernel this key failed to lift or compile before fails again at once (the build is a function
  // of the key): its build.log says why. Each launch of an unliftable kernel retried the whole build.
  char failed[700];
  snprintf(failed, sizeof failed, "%s/failed", kdir);
  if (stat(failed, &st) == 0) return 0;
  char cmd[4096], log[700];
  snprintf(cmd, sizeof cmd, "mkdir -p '%s'", kdir);
  if (system(cmd) != 0) {
    note("cannot create %s", kdir);
    return 0;
  }
  snprintf(log, sizeof log, "%s/build.log", kdir);
  // The lift: the kernel as CUDA (lifted.cu). A refusal (its `lift:` line) is kept, as above.
  snprintf(cmd, sizeof cmd,
           "{ cp '%s/mufu_tables.cuh' '%s/' 2>/dev/null || python3 '%s/lift.py' --tables '%s/mufu_tables.cuh'; } && "
           "python3 '%s/lift.py' --threads %u '%s/kernel.jsonl' > '%s/lifted.cu'",
           lift, kdir, lift, kdir, lift, threads, dir, kdir);
  char what[400];
  snprintf(what, sizeof what, "lifting kernel %s", name);
  if (!accelRun(what, cmd, log)) {
    FILE *lg = fopen(log, "r");
    int refused = 0;
    char line[512];
    while (lg && !refused && fgets(line, sizeof line, lg)) refused = strncmp(line, "lift: ", 6) == 0;
    if (lg) fclose(lg);
    if (refused) {
      FILE *mark = fopen(failed, "w");
      if (mark) fclose(mark);
    }
    return 0;
  }
  // The compile, kept by what it compiles (the lifted source, the runtime it includes, the target,
  // the flags and the compiler) under accel/cubins: a lifter change that leaves a kernel's CUDA as it was
  // recompiles nothing, where a key of the lifter's sources recompiled every kernel.
  // The compiler's own identity too (its --version, read once a process): a cache shared across
  // toolkits (a node's kept store) never serves one nvcc's cubin for another's.
  static uint64_t nvccId;
  if (!nvccId) nvccId = toolDigest(nvcc, 1469598103934665603ull) | 1;
  uint64_t c = fnv(accelArch(), strlen(accelArch()), nvccId);
  c = fnv(opt, strlen(opt), fnv(flags, strlen(flags), c));
  snprintf(path, sizeof path, "%s/lifted.cu", kdir);
  c = fnvFile(path, c);
  snprintf(path, sizeof path, "%s/mufu_tables.cuh", kdir);
  c = fnvFile(path, c);
  snprintf(path, sizeof path, "%s/rt.cuh", lift);
  c = fnvFile(path, c);
  char kept[700];
  snprintf(kept, sizeof kept, "%s/accel/cubins/%016llx.cubin", cacheDir, (unsigned long long)c);
  if (stat(kept, &st) != 0) {
    snprintf(cmd, sizeof cmd,
             "mkdir -p '%s/accel/cubins' && "
             "'%s' -std=c++17 -arch=%s -ftz=false -fmad=false %s %s -cubin -I'%s' -I'%s' -o '%s.%d' '%s/lifted.cu' && "
             "mv '%s.%d' '%s'",
             cacheDir, nvcc, accelArch(), opt, flags, kdir, lift, kept, (int)getpid(), kdir, kept, (int)getpid(), kept);
    snprintf(what, sizeof what, "compiling lifted kernel %s", name);
    if (!accelRun(what, cmd, log)) return 0;
  }
  // The launch's key names the kept compile (a copy: the cache's directories are removed whole).
  snprintf(cmd, sizeof cmd, "cp '%s' '%s.tmp' && mv '%s.tmp' '%s'", kept, cubin, cubin, cubin);
  return system(cmd) == 0;
}

// The harness (tools/lift/main.cu's `lift-run --serve`), one process for every launch: its
// requests' pipe, its answers' and its process; restarted when it has gone.
static struct {
  FILE *in, *out;
  pid_t pid;
} server = {NULL, NULL, -1};

// Resident launches are pipelined: a `run` request is sent and the launch returns, its answer read
// before the harness is next asked anything (`accelDrain`), so the driver exports the next launch
// while the host's GPU runs this one. Requests sent and answers read, each request's directory and
// text by its number (at most ACCEL_PENDING outstanding); `accelAsyncFailed`: a pipelined run failed
// or its answer was lost, which every later launch and synchronize reports, as a real GPU's
// asynchronous errors are.
#define ACCEL_PENDING 64
static unsigned long long accelSent, accelDone;
static int accelAsyncFailed;
static struct {
  char dir[600], req[1600];
} accelPend[ACCEL_PENDING];

static void accelServerStop(void) {
  if (server.in) fclose(server.in);
  if (server.out) fclose(server.out);
  if (server.pid > 0) waitpid(server.pid, NULL, 0);
  server.in = server.out = NULL;
  server.pid = -1;
  // Answers not read are gone with the harness, and with them what those runs wrote.
  if (accelDone < accelSent) {
    note("the accelerated mode's harness stopped with %llu launches unanswered",
         (unsigned long long)(accelSent - accelDone));
    accelAsyncFailed = 1;
    accelDone = accelSent;
  }
}

// The harness's binary (`sdir`/lift-run), built on first use.
static int accelHarness(char *sdir, size_t sdirSize, char *bin, size_t binSize) {
  const char *lift = getenv("NVGPU_LEAN_LIFT");
  const char *nvcc = getenv("NVGPU_LEAN_ACCEL_NVCC") ? getenv("NVGPU_LEAN_ACCEL_NVCC") : "nvcc";
  const char *flags = getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS") ? getenv("NVGPU_LEAN_ACCEL_NVCC_FLAGS") : "";
  if (!lift) {
    note("NVGPU_LEAN_ACCEL needs NVGPU_LEAN_LIFT, the tools/lift directory");
    return 0;
  }
  char cmd[4096], log[700];
  const uint64_t sh = accelSources(lift);
  uint64_t h = fnv(&sh, sizeof sh, fnv(accelArch(), strlen(accelArch()), 1469598103934665603ull));
  snprintf(sdir, sdirSize, "%s/accel/harness-%016llx", cacheDir, (unsigned long long)h);
  snprintf(bin, binSize, "%s/lift-run", sdir);
  struct stat st;
  if (stat(bin, &st) != 0) {
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", sdir);
    if (system(cmd) != 0) {
      note("cannot create %s", sdir);
      return 0;
    }
    snprintf(log, sizeof log, "%s/build.log", sdir);
    // rt.cuh, which main.cu includes for its types, includes the special-function tables. The harness
    // links the host's libcuda where it runs (NVGPU_LEAN_ACCEL_LIBRARY_PATH), not this library: a
    // toolkit from wheels has no driver stub to link against.
    const char *hostLib = getenv("NVGPU_LEAN_ACCEL_LIBRARY_PATH");
    char libFlag[600] = "";
    for (const char *p = hostLib; p && *p;) {  // a library path: directories separated by ':'
      size_t n = strcspn(p, ":"), at = strlen(libFlag);
      if (n > 0 && at + n + 6 < sizeof libFlag) snprintf(libFlag + at, sizeof libFlag - at, " -L'%.*s'", (int)n, p);
      p += n + (p[n] == ':');
    }
    snprintf(cmd, sizeof cmd,
             "{ cp '%s/mufu_tables.cuh' '%s/' 2>/dev/null || python3 '%s/lift.py' --tables '%s/mufu_tables.cuh'; } && "
             "'%s' -std=c++17 -arch=%s %s %s -I'%s' -I'%s' -o '%s.tmp' '%s/main.cu' -lcuda -lrt && mv '%s.tmp' '%s'",
             lift, sdir, lift, sdir, nvcc, accelArch(), flags, libFlag, sdir, lift, bin, lift, bin, bin);
    if (!accelRun("building the accelerated mode's harness", cmd, log)) return 0;
  }
  return 1;
}

static int accelServer(void) {
  if (server.pid > 0 && waitpid(server.pid, NULL, WNOHANG) == 0) return 1;
  server.pid = -1;
  accelServerStop();
  char sdir[600], bin[700], cmd[4096];
  if (!accelHarness(sdir, sizeof sdir, bin, sizeof bin)) return 0;
  int toServer[2], fromServer[2];
  if (pipe(toServer) != 0) return 0;
  if (pipe(fromServer) != 0) {
    close(toServer[0]);
    close(toServer[1]);
    return 0;
  }
  // Never this library: the harness runs on the host's own driver.
  const char *libs = getenv("NVGPU_LEAN_ACCEL_LIBRARY_PATH");
  snprintf(cmd, sizeof cmd, "exec env -u LD_PRELOAD LD_LIBRARY_PATH='%s' '%s' --serve 2>> '%s/serve.log'",
           libs ? libs : "", bin, sdir);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, toServer[0], 0);
  posix_spawn_file_actions_adddup2(&fa, fromServer[1], 1);
  posix_spawn_file_actions_addclose(&fa, toServer[1]);
  posix_spawn_file_actions_addclose(&fa, fromServer[0]);
  char *argv[] = {"/bin/sh", "-c", cmd, NULL};
  extern char **environ;
  int e = posix_spawn(&server.pid, "/bin/sh", &fa, NULL, argv, environ);
  posix_spawn_file_actions_destroy(&fa);
  close(toServer[0]);
  close(fromServer[1]);
  if (e != 0) {
    close(toServer[1]);
    close(fromServer[0]);
    server.pid = -1;
    note("cannot start the accelerated mode's harness: %s", strerror(e));
    return 0;
  }
  fcntl(toServer[1], F_SETFD, FD_CLOEXEC);
  fcntl(fromServer[0], F_SETFD, FD_CLOEXEC);
  server.in = fdopen(toServer[1], "w");
  server.out = fdopen(fromServer[0], "r");
  return server.in && server.out;
}

// The harness's answer to `request` (`CUBIN DIR`, or resident `run CUBIN DIR G M`) for the launch
// exported to `dir` (its output in dir/run.log): whether the run succeeded.
static int accelAnswer(const char *request, const char *dir) {
  int code = -1;
  char path[700];
  // A lifted kernel that does not finish (NVGPU_LEAN_ACCEL_TIMEOUT seconds, 300 by default): the
  // harness is stopped and the launch fails naming it, rather than the program waiting for ever; its
  // kernel can be left to the simulator (NVGPU_LEAN_ACCEL_SIMULATE).
  const char *tv = getenv("NVGPU_LEAN_ACCEL_TIMEOUT");
  int seconds = tv ? atoi(tv) : 300;
  struct pollfd pf = {fileno(server.out), POLLIN, 0};
  if (seconds > 0 && poll(&pf, 1, seconds * 1000) == 0) {
    note("the lifted kernel ran past %d s (NVGPU_LEAN_ACCEL_TIMEOUT); its harness is stopped (%s): name the "
         "kernel in NVGPU_LEAN_ACCEL_SIMULATE to run it in the simulator", seconds, dir);
    // Kept in the cache too (accel/ran-past.log: when, and the request, whose cubin is the kernel's): a
    // child process's notes are often its parent's to keep or drop.
    snprintf(path, sizeof path, "%s/accel/ran-past.log", cacheDir);
    FILE *log = fopen(path, "a");
    if (log) {
      fprintf(log, "%ld pid %d after %d s: %s\n", (long)time(NULL), (int)getpid(), seconds, request);
      fclose(log);
    }
    if (server.pid > 0) kill(server.pid, SIGKILL);
    accelServerStop();
    return 0;
  }
  if (fscanf(server.out, " exit %d", &code) != 1) {
    note("the accelerated mode's harness stopped (its log: %s/accel/harness-*/serve.log)", cacheDir);
    accelServerStop();
    return 0;
  }
  snprintf(path, sizeof path, "%s/run.log", dir);
  if (code == 0) {
    if (getenv("NVGPU_LEAN_VERBOSE")) {
      size_t n = 0;
      char *out = slurp(path, &n), *ph = out ? strstr(out, "phases:") : NULL;
      if (ph) fprintf(stderr, "nvgpu-lean: harness %.*s\n", (int)strcspn(ph, "\n"), ph);
      free(out);
    }
    return 1;
  }
  size_t n = 0;
  char *out = slurp(path, &n);
  size_t from = n > 600 ? n - 600 : 0;
  note("the lifted kernel failed (exit %d): %.*s", code, (int)(n - from), out ? out + from : "");
  free(out);
  return 0;
}

static int accelKeepFiles(const char *dir, char *kept, size_t keptSize);

// The pipelined runs' answers read up to request `upTo` (the lock held): 0 if one of them failed, or
// one before them did (`accelAsyncFailed`).
static int accelDrain(unsigned long long upTo) {
  if (upTo > accelSent) upTo = accelSent;
  while (accelDone < upTo) {
    const unsigned long long i = accelDone % ACCEL_PENDING;
    char dir[600], req[1600];
    snprintf(dir, sizeof dir, "%s", accelPend[i].dir);
    snprintf(req, sizeof req, "%s", accelPend[i].req);
    const int alive = server.pid > 0;
    accelDone++;
    if (!alive || !accelAnswer(req, dir)) {
      accelAsyncFailed = 1;
      // A pipelined launch's directory is taken again by later launches: its files kept in the cache.
      char kept[600];
      if (!strncmp(dir, "/dev/shm/", 9) && accelKeepFiles(dir, kept, sizeof kept))
        note("the failed launch's files: %s (%s)", kept, req);
    }
  }
  return !accelAsyncFailed;
}

// Every pipelined run answered (the lock taken here): 0 if one of them failed. A synchronize's, where
// a program learns of its launches' failures (stream.h).
static int accelFlushed(void) {
  if (!accelArch()) return 1;
  pthread_mutex_lock(&lock);
  int ok = accelDrain(accelSent);
  pthread_mutex_unlock(&lock);
  return ok;
}

// `request` for the launch exported to `dir` sent, and its answer read before the harness is asked
// anything else (`accelDrain`); with `wait`, read now, and the result the run's.
static int accelServe(const char *request, const char *dir, int wait) {
  if (!accelServer() || accelAsyncFailed) return 0;
  // At most ACCEL_PENDING outstanding: the oldest answered first.
  if (accelSent - accelDone >= ACCEL_PENDING && !accelDrain(accelDone + 1)) return 0;
  if (fprintf(server.in, "%s\n", request) < 0 || fflush(server.in) != 0) {
    note("the accelerated mode's harness stopped (its log: %s/accel/harness-*/serve.log)", cacheDir);
    accelServerStop();
    return 0;
  }
  const unsigned long long i = accelSent % ACCEL_PENDING;
  snprintf(accelPend[i].dir, sizeof accelPend[i].dir, "%s", dir);
  snprintf(accelPend[i].req, sizeof accelPend[i].req, "%s", request);
  accelSent++;
  return !wait || accelDrain(accelSent);
}

// ---- Resident device memory ----

#define RES_PAGE (64ull << 10)
#define RES_STAGE (64ull << 20)   // the staging window: what one `put` or `get` moves at most
#define RES_GROW (256ull << 20)   // a segment's size on the host's GPU, rounded up to this

// One segment of an emulated device (0: its allocations, from gpuBase; 1: its module data, after
// the allocations' range): `size` bytes of it on the host's GPU, and per page (`pages` of them,
// grown as the host writes) whether this side (`host`) or the host's GPU (`gpu`) holds bytes the
// other does not. A page neither side has written is zero on both.
typedef struct {
  uint64_t size, pages;
  uint8_t *host, *gpu;
  // The pages `host` marks lie in [hostLo, hostHi) (none when hostLo >= hostHi): a launch sends
  // them looking at that range only, where scanning every page of a device whose program reserved
  // most of its memory (XLA's allocator: a million pages) cost each launch a millisecond.
  uint64_t hostLo, hostHi;
  // Runs on the host's GPU may have written pages since `gpu` was last brought up to date: the
  // harness's `dirty` names them when this side next needs them (`resSync`).
  int unsynced;
} ResSeg;

// Pages [p0, p1) of `q` marked as this side's to send.
static void resMarkHost(ResSeg *q, uint64_t p0, uint64_t p1) {
  if (p0 >= p1) return;
  memset(q->host + p0, 1, p1 - p0);
  if (q->hostLo >= q->hostHi) {
    q->hostLo = p0;
    q->hostHi = p1;
  } else {
    if (p0 < q->hostLo) q->hostLo = p0;
    if (p1 > q->hostHi) q->hostHi = p1;
  }
}
static struct {
  pid_t server;   // the harness process the segments live in (0: none yet)
  uint8_t *stage;
  ResSeg seg[MAX_GPUS][2];
} res;

// Whether `name` holds one of the comma-separated substrings of environment variable `var`.
static int accelListed(const char *var, const char *name) {
  const char *list = getenv(var);
  for (const char *p = list; p && *p;) {
    size_t n = strcspn(p, ",");
    if (n > 0) {
      char part[256];
      snprintf(part, sizeof part, "%.*s", (int)(n < 255 ? n : 255), p);
      if (strstr(name, part)) return 1;
    }
    p += n + (p[n] == ',');
  }
  return 0;
}

// NVGPU_LEAN_ACCEL_SPILL=1: every launch run from its memory spilled to files (global.bin, module.bin),
// which a failed launch's directory keeps; else comma-separated substrings naming the kernels run so,
// the rest resident: a resident run's lifted kernel that faults is found again with its memory kept.
static int accelSpillAll(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_SPILL");
  return v && !strcmp(v, "1");
}

// NVGPU_LEAN_ACCEL_CHECK=1: every launch checked against the simulator (`accelChecked`); else
// comma-separated substrings naming the kernels checked so, the rest resident.
static int accelCheckAll(void) {
  const char *v = getenv("NVGPU_LEAN_ACCEL_CHECK");
  return v && !strcmp(v, "1");
}
static int accelCheckOf(const char *name) {
  return accelCheckAll() || accelListed("NVGPU_LEAN_ACCEL_CHECK", name);
}

static int resOn(void) {
  return accelArch() && !accelCheckAll() && !accelSpillAll();
}

static CUdeviceptr resBase(int i) { return gpuBase(gcur) + (i ? G.part->memBytes : 0); }

// One request to the harness and its `ok` (the lock held), the pipelined runs' answers read first.
static int resAsk(const char *fmt, ...) {
  char ans[16] = "";
  if (!accelDrain(accelSent)) return 0;
  va_list ap;
  va_start(ap, fmt);
  int bad = vfprintf(server.in, fmt, ap) < 0;
  va_end(ap);
  if (bad || fflush(server.in) != 0 || fscanf(server.out, " %15s", ans) != 1 || strcmp(ans, "ok") != 0) {
    note("the accelerated mode's harness refused a resident-memory request (%s)", ans);
    return 0;
  }
  return 1;
}

// Segment `i`'s page bitmaps covering `pages` pages.
static int resGrow(ResSeg *q, uint64_t pages) {
  if (pages <= q->pages) return 1;
  uint8_t *h = realloc(q->host, pages), *gp = realloc(q->gpu, pages);
  if (h) q->host = h;
  if (gp) q->gpu = gp;
  if (!h || !gp) return 0;
  memset(h + q->pages, 0, pages - q->pages);
  memset(gp + q->pages, 0, pages - q->pages);
  q->pages = pages;
  return 1;
}

// The harness running with the staging window mapped. A harness that has gone takes its segments
// with it: if they held pages not copied here, the device's memory is lost; else every page this
// side holds that is not zero is sent again.
static int resStart(void) {
  if (!accelServer()) return 0;
  if (res.server == server.pid) return 1;
  for (int g = 0; g < MAX_GPUS; g++)
    for (int i = 0; i < 2; i++) {
      ResSeg *q = &res.seg[g][i];
      int held = q->unsynced;
      for (uint64_t p = 0; p < q->pages && !held; p++) held = q->gpu[p];
      if (held) {
        note("the accelerated mode's harness stopped with device memory only it held");
        return 0;
      }
      if (res.server) resMarkHost(q, 0, q->pages);
      q->size = 0;
    }
  // The window's name is gone once the harness has it mapped: nothing is left in /dev/shm.
  char name[64];
  snprintf(name, sizeof name, "/nvgpu-lean-%d", (int)getpid());
  if (res.stage) munmap(res.stage, RES_STAGE);
  res.stage = NULL;
  int fd = shm_open(name, O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0 || ftruncate(fd, RES_STAGE) != 0) {
    if (fd >= 0) close(fd);
    shm_unlink(name);
    note("cannot create the staging window %s", name);
    return 0;
  }
  void *p = mmap(NULL, RES_STAGE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  int ok = p != MAP_FAILED && resAsk("shm %s %llu\n", name, (unsigned long long)RES_STAGE);
  shm_unlink(name);
  if (!ok) return 0;
  res.stage = p;
  res.server = server.pid;
  return 1;
}

// Segment `i` of the calling thread's device on the host's GPU covering its first `bytes`, and at
// most `limit` bytes; its new bytes there zero, as are those here no write has reached.
static int resCover(int i, uint64_t bytes, uint64_t limit) {
  ResSeg *q = &res.seg[gcur][i];
  if (q->size && q->size >= bytes) return 1;
  uint64_t size = bytes ? (bytes + RES_GROW - 1) / RES_GROW * RES_GROW : RES_GROW;
  if (size > limit) size = (limit + RES_PAGE - 1) / RES_PAGE * RES_PAGE;
  if (!resGrow(q, size / RES_PAGE)) return 0;
  if (!resAsk("seg %d %llu %llu\n", 2 * gcur + i, (unsigned long long)resBase(i), (unsigned long long)size)) return 0;
  q->size = size;
  return 1;
}

// The segment of the calling thread's device holding `a`.
static ResSeg *resSegOf(CUdeviceptr a, int *i) {
  for (*i = 0; *i < 2; ++*i) {
    CUdeviceptr b = resBase(*i);
    if (a >= b && a < b + (*i ? MODULE_BYTES : G.part->memBytes)) return &res.seg[gcur][*i];
  }
  return NULL;
}

// Segment `i`'s `gpu` flags brought up to date with the runs since: the pages they changed, as the
// harness finds them on its GPU (`dirty`), marked current there. Before this side reads or partly
// writes any page of the segment.
static int resSync(int i) {
  ResSeg *q = &res.seg[gcur][i];
  if (!q->unsynced) return 1;
  uint64_t pages = q->size / RES_PAGE;
  if (!resGrow(q, pages) || !resAsk("dirty %d %llu\n", 2 * gcur + i, (unsigned long long)RES_PAGE)) return 0;
  const uint8_t *changed = res.stage;
  for (uint64_t p = 0; p < pages; p++)
    if (changed[p]) q->gpu[p] = 1;
  q->unsynced = 0;
  return 1;
}

// Pages [p0, p1) of segment `i` moved between here and the host's GPU, in staging-window chunks:
// `toGpu` sends those current here only, else fetches those current there only.
static int resMove(int i, uint64_t p0, uint64_t p1, int toGpu) {
  ResSeg *q = &res.seg[gcur][i];
  if (!toGpu && !resSync(i)) return 0;
  if (p1 > q->pages) p1 = q->pages;
  uint8_t *mine = toGpu ? q->host : q->gpu;
  // Sending: only the range `host` marks, which is then empty if all of it was looked at.
  if (toGpu) {
    const uint64_t a0 = p0, a1 = p1;
    if (q->hostLo >= q->hostHi) return 1;
    if (p0 < q->hostLo) p0 = q->hostLo;
    if (p1 > q->hostHi) p1 = q->hostHi;
    if (a0 <= q->hostLo && a1 >= q->hostHi) q->hostLo = q->hostHi = 0;
    else if (a0 <= q->hostLo && a1 > q->hostLo) q->hostLo = a1 < q->hostHi ? a1 : q->hostHi;
    else if (a1 >= q->hostHi && a0 < q->hostHi) q->hostHi = a0 > q->hostLo ? a0 : q->hostLo;
  }
  for (uint64_t p = p0; p < p1;) {
    if (!mine[p]) {
      p++;
      continue;
    }
    uint64_t e = p;
    while (e < p1 && mine[e] && (e - p + 1) * RES_PAGE <= RES_STAGE) e++;
    uint64_t off = p * RES_PAGE, n = (e - p) * RES_PAGE;
    CUdeviceptr a = resBase(i) + off;
    if (toGpu) {
      lean_object *b = ioValue(nvgpu_read(lend(), a, n, lean_io_mk_world()));
      if (!b) return 0;
      memcpy(res.stage, lean_sarray_cptr(b), n);
      lean_dec(b);
      if (!resAsk("put %d %llu %llu\n", 2 * gcur + i, (unsigned long long)off, (unsigned long long)n)) return 0;
    } else {
      if (!resAsk("get %d %llu %llu\n", 2 * gcur + i, (unsigned long long)off, (unsigned long long)n)) return 0;
      lean_object *b = lean_alloc_sarray(1, n, n);
      memcpy(lean_sarray_cptr(b), res.stage, n);
      if (!take(nvgpu_write(G.lean, a, b))) return 0;
    }
    memset(mine + p, 0, e - p);
    p = e;
  }
  return 1;
}

// The bytes [a, a + n) current here, before the host reads them (the lock held).
static int resPull(CUdeviceptr a, size_t n) {
  int i;
  ResSeg *q;
  if (!res.server || n == 0 || !(q = resSegOf(a, &i))) return 1;
  CUdeviceptr b = resBase(i);
  enterLean();
  return resMove(i, (a - b) / RES_PAGE, (a + n - b + RES_PAGE - 1) / RES_PAGE, 0);
}

// The host is writing [a, a + n) here: `before`, the pages it covers only in part made current
// here first (the rest of each is kept); after, every page it covers marked to send at the next
// launch (the lock held).
static int resWrote(CUdeviceptr a, size_t n, int before) {
  int i;
  ResSeg *q;
  if (!accelArch() || n == 0 || !(q = resSegOf(a, &i))) return 1;
  CUdeviceptr b = resBase(i);
  uint64_t p0 = (a - b) / RES_PAGE, p1 = (a + n - b + RES_PAGE - 1) / RES_PAGE;
  if (!resGrow(q, p1)) return 0;
  if (before) {
    if (!res.server) return 1;
    enterLean();
    // The GPU's changes known first: a page this write covers whole is this side's after it.
    if (!resSync(i)) return 0;
    if ((a - b) % RES_PAGE && !resMove(i, p0, p0 + 1, 0)) return 0;
    if ((a + n - b) % RES_PAGE && !resMove(i, p1 - 1, p1, 0)) return 0;
    memset(q->gpu + p0, 0, p1 - p0);
    return 1;
  }
  resMarkHost(q, p0, p1);
  return 1;
}

// The last accelerated launch's directory.
static char accelLastDir[600];

// NVGPU_LEAN_TIMED=1: the device's clock kept as the simulator's. A kernel's first launch on a
// device with its grid, block, cluster and dynamic shared memory runs in the simulator, timed, from
// the device's memory (`accelHostAll`); every later one runs accelerated and advances the device's
// clock by that launch's cycles. A kernel whose time depends on its data is charged its first
// launch's. The times are kept in the cache too (accel/times.txt, one line a shape: the module's
// image, the kernel, the device, the shape, the cycles), so a later run with the same cache
// (`NVGPU_LEAN_ACCEL_PREPARE`'s) simulates none of the shapes it holds.
typedef struct {
  char key[400];  // the module's image (its cache directory's name) and the kernel's name
  int g;
  uint32_t grid[3], block[3], cluster[3], smem;
  uint64_t cycles;
} AccelTime;
static AccelTime *accelTimes;
static size_t naccelTimes, capAccelTimes;
static int accelTimesLoaded;

static void accelTimeKey(const Op *o, char *key, size_t n) {
  const char *d = strrchr(o->f->mod->dir, '/');
  snprintf(key, n, "%s/%s", d ? d + 1 : o->f->mod->dir, o->f->name);
}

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
  snprintf(path, sizeof path, "%s/accel/times.txt", cacheDir);
  FILE *f = fopen(path, "r");
  if (!f) return;
  AccelTime t;
  unsigned long long c;
  while (fscanf(f, "%399s %d %u %u %u %u %u %u %u %u %u %u %llu", t.key, &t.g, &t.grid[0], &t.grid[1], &t.grid[2],
                &t.block[0], &t.block[1], &t.block[2], &t.cluster[0], &t.cluster[1], &t.cluster[2], &t.smem,
                &c) == 13) {
    t.cycles = c;
    AccelTime *n = accelTimeAdd();
    if (n) *n = t;
  }
  fclose(f);
}

// Whether a launch of `o`'s shape on the calling thread's device has been timed, and its cycles.
static int accelTimeOf(const Op *o, uint64_t *cycles) {
  accelTimesLoad();
  char key[400];
  accelTimeKey(o, key, sizeof key);
  for (size_t i = 0; i < naccelTimes; i++)
    if (sameShape(&accelTimes[i], key, gcur, o)) {
      *cycles = accelTimes[i].cycles;
      return 1;
    }
  return 0;
}

static void accelTimeKeep(const Op *o, uint64_t cycles) {
  uint64_t known;
  if (accelTimeOf(o, &known)) return;
  AccelTime *t = accelTimeAdd();
  if (!t) return;
  accelTimeKey(o, t->key, sizeof t->key);
  t->g = gcur;
  memcpy(t->grid, o->grid, sizeof t->grid);
  memcpy(t->block, o->block, sizeof t->block);
  memcpy(t->cluster, o->cluster, sizeof t->cluster);
  t->smem = o->smem;
  t->cycles = cycles;
  char path[700];
  snprintf(path, sizeof path, "%s/accel", cacheDir);
  mkdirs(path);
  snprintf(path, sizeof path, "%s/accel/times.txt", cacheDir);
  FILE *f = fopen(path, "a");
  if (!f) return;
  fprintf(f, "%s %d %u %u %u %u %u %u %u %u %u %u %llu\n", t->key, t->g, t->grid[0], t->grid[1], t->grid[2],
          t->block[0], t->block[1], t->block[2], t->cluster[0], t->cluster[1], t->cluster[2], t->smem,
          (unsigned long long)t->cycles);
  fclose(f);
}

// Before a launch the simulator runs while the accelerated mode keeps memory on the host's GPU
// (`after` 0): every device's pages held only there brought here. After it (`after` 1): every
// page of every device sent before the next accelerated launch (the lock held).
static int accelHostAll(int after) {
  int ok = 1;
  for (int d = 0; d < ngpus && ok; d++) {
    int was = gpuEnter(d);
    CUdeviceptr lo = gpuBase(d), hi = lo, mlo = lo + G.part->memBytes, mhi = G.moduleNext;
    for (Alloc *a = G.allocs; a; a = a->next)
      if (a->base + a->size > hi) hi = a->base + a->size;
    ok = after ? resWrote(lo, hi - lo, 0) && resWrote(mlo, mhi - mlo, 0)
               : resPull(lo, hi - lo) && resPull(mlo, mhi - mlo);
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
// The launch `o` exported to a fresh directory `dir` under the cache's accel/ (its kernel.jsonl and
// meta.txt: what the lifter and the harness read, not the memory), the calling thread's device's
// global and module memory ranges set. 0 on failure (reported).
// A resident launch's directories, RUN_RING per thread and device, taken in turn and kept between
// launches (`reuse`): a pipelined launch's files stay as the harness reads them while the next
// launches write the others (`accelServe`), a directory taken again once its last request is
// answered. Each holds the kernel whose kernel.jsonl it has, and the last full export's shape, memory
// ranges and constant block: a launch of that kernel and shape over those ranges writes only its
// parameters into the block (`accelExport`), the Lean side not called; nothing is created or removed
// per launch.
#define RUN_RING 4
static __thread struct {
  char dir[600];
  int k;                       // the kernel whose kernel.jsonl the directory holds (-1: none)
  uint32_t shape[10];          // grid, block, cluster, dynamic shared bytes
  char extra[256];             // the memory ranges (meta.txt's last lines)
  uint8_t *const0;             // const0.bin as exported
  size_t const0Bytes;
  uint32_t paramBase, paramBytes;  // where the parameters lie in it, and how many
  unsigned long long req;      // the harness request that last read the directory (0: none)
} runDirs[MAX_GPUS][RUN_RING];
static __thread unsigned runNext[MAX_GPUS];
static __thread int runCur[MAX_GPUS];  // the directory the calling thread's last launch on a device took

// Where a resident launch's directory lives: in memory (/dev/shm) where there is one, so a launch's few
// small files touch no disk, else in the cache. This process's are removed as it exits.
static const char *accelScratch(void) {
  static char base[600];
  if (!base[0]) {
    struct stat st;
    if (stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode) && access("/dev/shm", W_OK) == 0)
      snprintf(base, sizeof base, "/dev/shm");
    else
      snprintf(base, sizeof base, "%s/accel", cacheDir);
  }
  return base;
}

static void accelScratchRemove(void) {
  char prefix[64], path[700];
  snprintf(prefix, sizeof prefix, "nvgpu-lean-run-%d-", (int)getpid());
  DIR *d = opendir("/dev/shm");
  if (!d) return;
  for (struct dirent *e; (e = readdir(d));)
    if (!strncmp(e->d_name, prefix, strlen(prefix))) {
      snprintf(path, sizeof path, "/dev/shm/%s", e->d_name);
      accelRemove(path);
    }
  closedir(d);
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

// The launch's directory as it fails: its files kept in the cache (`accelKeepFiles`), the thread's
// next launch on this device taking a new directory in its place.
static void accelKeepRunDir(char *dir, size_t dirSize) {
  int s = runCur[gcur];
  if (!runDirs[gcur][s].dir[0] || strcmp(dir, runDirs[gcur][s].dir) != 0) return;
  runDirs[gcur][s].dir[0] = 0;
  runDirs[gcur][s].k = -1;
  free(runDirs[gcur][s].const0);
  runDirs[gcur][s].const0 = NULL;
  char kept[600];
  if (!accelKeepFiles(dir, kept, sizeof kept)) return;
  accelRemove(dir);
  snprintf(dir, dirSize, "%s", kept);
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

static int accelExport(Op *o, char *dir, size_t dirSize, CUdeviceptr *lo, CUdeviceptr *hi, CUdeviceptr *mlo,
                       CUdeviceptr *mhi, int reuse) {
  const int k = o->f->k[gcur];
  int withKernel = 1;
  *lo = gpuBase(gcur), *hi = *lo, *mlo = *lo + G.part->memBytes, *mhi = G.moduleNext;
  for (Alloc *a = G.allocs; a; a = a->next)
    if (a->base + a->size > *hi) *hi = a->base + a->size;
  char extra[256];
  snprintf(extra, sizeof extra, "globalBase %llu\nglobalSize %llu\nmoduleBase %llu\nmoduleSize %llu",
           (unsigned long long)*lo, (unsigned long long)(*hi - *lo), (unsigned long long)*mlo,
           (unsigned long long)(*mhi - *mlo));
  const uint32_t shape[10] = {o->grid[0], o->grid[1], o->grid[2], o->block[0], o->block[1], o->block[2],
                              o->cluster[0], o->cluster[1], o->cluster[2], o->smem};
  __typeof__(&runDirs[0][0]) rd = NULL;
  if (reuse) {
    // The next directory in turn, once the harness has answered the request that last read it.
    runCur[gcur] = (int)(runNext[gcur]++ % RUN_RING);
    rd = &runDirs[gcur][runCur[gcur]];
    if (rd->req && !accelDrain(rd->req)) return 0;
    if (!rd->dir[0]) {
      static int registered;
      if (!registered && !strcmp(accelScratch(), "/dev/shm")) registered = atexit(accelScratchRemove) == 0;
      if (!strcmp(accelScratch(), "/dev/shm"))
        snprintf(rd->dir, sizeof rd->dir, "/dev/shm/nvgpu-lean-run-%d-XXXXXX", (int)getpid());
      else
        snprintf(rd->dir, sizeof rd->dir, "%s/accel/run-XXXXXX", cacheDir);
      mkdirs(accelScratch());
      if (!mkdtemp(rd->dir)) {
        note("cannot create a directory under %s", accelScratch());
        rd->dir[0] = 0;
        return 0;
      }
      rd->k = -1;
      rd->const0 = NULL;
    }
    snprintf(dir, dirSize, "%s", rd->dir);
    // This kernel's shape over these ranges exported here before: its constant block with this
    // launch's parameters is all that differs (`NV.Core.constBank0` writes them at the kernel's
    // parameter base; the rest of the block, meta.txt and kernel.jsonl are the shape's).
    if (rd->k == k && rd->const0 && rd->paramBytes == o->paramBytes && !memcmp(rd->shape, shape, sizeof shape) &&
        !strcmp(rd->extra, extra) && rd->paramBase + rd->paramBytes <= rd->const0Bytes) {
      char path[700];
      memcpy(rd->const0 + rd->paramBase, o->params, o->paramBytes);
      snprintf(path, sizeof path, "%s/const0.bin", dir);
      return spill(path, rd->const0, rd->const0Bytes);
    }
    withKernel = rd->k != k;
    rd->k = -1;  // until this launch's files are written
    free(rd->const0);
    rd->const0 = NULL;
  } else {
    snprintf(dir, dirSize, "%s/accel", cacheDir);
    mkdirs(dir);
    snprintf(dir, dirSize, "%s/accel/run-XXXXXX", cacheDir);
    if (!mkdtemp(dir)) {
      note("cannot create a directory under %s/accel", cacheDir);
      return 0;
    }
  }
  enterLean();
  lean_object *pb = lean_alloc_sarray(1, o->paramBytes, o->paramBytes);
  memcpy(lean_sarray_cptr(pb), o->params, o->paramBytes);
  lean_object *msg = ioValue(nvgpu_launch_export(lend(), (uint32_t)o->f->k[gcur], o->grid[0], o->grid[1],
                                                 o->grid[2], o->block[0], o->block[1], o->block[2],
                                                 o->cluster[0], o->cluster[1], o->cluster[2], o->smem,
                                                 pb, lean_mk_string(dir), lean_mk_string(extra),
                                                 (uint8_t)withKernel, lean_io_mk_world()));
  if (!msg) return 0;
  if (lean_string_size(msg) != 1) {
    note("%s", lean_string_cstr(msg));
    lean_dec(msg);
    return 0;
  }
  lean_dec(msg);
  if (rd) {
    rd->k = k;
    // The block kept for the shape's next launches here, if its parameters' place is known.
    char path[700];
    size_t n = 0;
    snprintf(path, sizeof path, "%s/const0.bin", dir);
    uint8_t *c0 = (uint8_t *)slurp(path, &n);
    if (c0 && accelParamBase(dir, &rd->paramBase)) {
      rd->const0 = c0;
      rd->const0Bytes = n;
      rd->paramBytes = o->paramBytes;
      memcpy(rd->shape, shape, sizeof shape);
      snprintf(rd->extra, sizeof rd->extra, "%s", extra);
    } else
      free(c0);
  }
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
  int ok = accelCubin(o->f->name, dir, o->f->k[gcur], o->block[0] * o->block[1] * o->block[2], bin, sizeof bin);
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
    accelLiftFailed = 1;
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
  // launch run from files, and every page sent again before the next resident launch.
  const int spilled = resOn() && (accelListed("NVGPU_LEAN_ACCEL_SPILL", f->name) || accelCheckOf(f->name));
  // A resident launch's directory is its thread's for the device, kept between launches (`runDirs`).
  const int reuse = resOn() && !spilled;
  if (!accelExport(o, dir, sizeof dir, &lo, &hi, &mlo, &mhi, reuse)) goto done;
  tp[1] = accelNow();
  if (spilled && !accelHostAll(0)) goto done;
  if (reuse) {
    // Resident: the pages written here since sent, the launch run on the host's GPU's copy, which
    // then holds every page.
    if (!resStart() || !resCover(0, hi - lo, G.part->memBytes) || !resCover(1, mhi - mlo, MODULE_BYTES)) goto done;
    ResSeg *sg = &res.seg[gcur][0], *sm = &res.seg[gcur][1];
    if (!resMove(0, 0, sg->size / RES_PAGE, 1) || !resMove(1, 0, sm->size / RES_PAGE, 1)) goto done;
    tp[2] = accelNow();
    if (!accelCubin(f->name, dir, o->f->k[gcur], o->block[0] * o->block[1] * o->block[2], bin, sizeof bin)) {
      accelLiftFailed = 1;
      goto done;
    }
    tp[3] = accelNow();
    char req[1600];
    snprintf(req, sizeof req, "run %s %s %d %d", bin, dir, 2 * gcur, 2 * gcur + 1);
    // Pipelined: sent, its answer read when the harness is next asked anything (`accelServe`), its
    // directory not written again until then (`runDirs`).
    if (!accelServe(req, dir, 0)) goto done;
    runDirs[gcur][runCur[gcur]].req = accelSent;
    // Any page the launch's memory covers may have changed there: which ones, the harness says when
    // this side next needs them (`resSync`), rather than every page being fetched back.
    sg->unsynced = sm->unsynced = 1;
    r = CUDA_SUCCESS;
    tp[4] = tp[5] = accelNow();
    if (getenv("NVGPU_LEAN_VERBOSE"))
      fprintf(stderr, "nvgpu-lean: accel %s (resident): export %.6f s, pages sent %.6f s, build %.6f s, sent %.6f s\n",
              f->name, tp[1] - tp[0], tp[2] - tp[1], tp[3] - tp[2], tp[4] - tp[3]);
    goto done;
  }
  if (!(g = accelRead(lo, hi - lo)) || !(m = accelRead(mlo, mhi - mlo))) goto done;
  snprintf(path, sizeof path, "%s/global.bin", dir);
  if (!spill(path, lean_sarray_cptr(g), hi - lo)) goto done;
  snprintf(path, sizeof path, "%s/module.bin", dir);
  if (!spill(path, lean_sarray_cptr(m), mhi - mlo)) goto done;
  tp[2] = accelNow();
  if (!accelCubin(f->name, dir, o->f->k[gcur], o->block[0] * o->block[1] * o->block[2], bin, sizeof bin)) {
    accelLiftFailed = 1;
    goto done;
  }
  tp[3] = accelNow();
  char req[1600];
  snprintf(req, sizeof req, "%s %s", bin, dir);
  if (!accelServe(req, dir, 1)) goto done;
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
  if (ok && (!spilled || accelHostAll(1))) r = CUDA_SUCCESS;
  tp[5] = accelNow();
  if (getenv("NVGPU_LEAN_VERBOSE"))
    fprintf(stderr, "nvgpu-lean: accel %s: export %.3f s, memory out %.3f s (%.1f MB), build %.3f s, run %.3f s, "
            "memory back %.3f s\n", f->name, tp[1] - tp[0], tp[2] - tp[1], (double)(hi - lo + mhi - mlo) / 1e6,
            tp[3] - tp[2], tp[4] - tp[3], tp[5] - tp[4]);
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
  // Beside resident memory, that memory brought here first (`accelKernel` spills a checked kernel).
  if (resOn() && !accelHostAll(0)) return CUDA_ERROR_LAUNCH_FAILED;
  CUdeviceptr lo = gpuBase(gcur), hi = lo;
  for (Alloc *a = G.allocs; a; a = a->next)
    if (a->base + a->size > hi) hi = a->base + a->size;
  lean_object *before = accelRead(lo, hi - lo);
  if (!before) return CUDA_ERROR_LAUNCH_FAILED;
  CUresult r = accelKernel(o);
  lean_object *accel = r == CUDA_SUCCESS ? accelRead(lo, hi - lo) : NULL;
  if (!accel) {
    lean_dec(before);
    return r == CUDA_SUCCESS ? CUDA_ERROR_LAUNCH_FAILED : r;
  }
  // The memory as it was, then the simulator's run.
  if (!accelTakeBack(lo, lean_sarray_cptr(accel), lean_sarray_cptr(before), hi - lo)) r = CUDA_ERROR_LAUNCH_FAILED;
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
  }
  lean_dec(accel);
  return r;
}
