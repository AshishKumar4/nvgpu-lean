// The accelerated backend's harness and the emulated devices' memory resident on the host's GPU
// (accel.h's part; included there): the harness process, its pipelined requests and answers, and the
// page protocol that keeps each device's memory current here and there.

// The harness (tools/lift/main.cu's `lift-run --serve`), one process for every launch: its
// requests' pipe, its answers' and its process; restarted when it has gone.
static struct {
  FILE *in, *out;
  pid_t pid;
  char dir[600];  // its build's directory, where its standard error goes (serve.log)
} server = {NULL, NULL, -1, ""};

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
  char dir[600], req[1600], kernel[200];
  int pipelined;  // sent without waiting: its directory is taken again by later launches
} accelPend[ACCEL_PENDING];

// Why the last harness went, for its notes: its exit or signal (a program stopped from outside takes its harness
// with it) and the end of its log; set where it is reaped, kept for the notes a restart then makes.
static char serverGone[900];

static void serverWhy(int st) {
  size_t n = 0;
  char path[700];
  snprintf(path, sizeof path, "%s/serve.log", server.dir);
  char *log = slurp(path, &n);
  const size_t from = n > 500 ? n - 500 : 0;
  if (WIFSIGNALED(st))
    snprintf(serverGone, sizeof serverGone, "killed by signal %d; %s ends: %.*s", WTERMSIG(st), path,
             (int)(n - from), log ? log + from : "");
  else
    snprintf(serverGone, sizeof serverGone, "exit %d; %s ends: %.*s", WIFEXITED(st) ? WEXITSTATUS(st) : -1, path,
             (int)(n - from), log ? log + from : "");
  free(log);
}

static void accelServerStop(void) {
  if (server.in) fclose(server.in);
  if (server.out) fclose(server.out);
  int st = 0;
  if (server.pid > 0 && waitpid(server.pid, &st, 0) == server.pid) serverWhy(st);
  server.in = server.out = NULL;
  server.pid = -1;
  // Answers not read are gone with the harness, and with them what those runs wrote.
  if (accelDone < accelSent) {
    note("the accelerated mode's harness stopped with %llu launches unanswered: %s",
         (unsigned long long)(accelSent - accelDone), serverGone);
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
  const uint64_t sh = accelSources(lift, 1);
  // The compiler's identity too: its runtime, linked in, needs a driver of its CUDA version (`accel.sh`).
  uint64_t h = fnv(&sh, sizeof sh, fnv(accelArch(), strlen(accelArch()), accelNvccId()));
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
    // Built aside (`uniq`) and renamed into place: a builder on another machine sharing the cache never
    // runs a half-written harness.
    snprintf(cmd, sizeof cmd,
             "mkdir -p '%s/w.%s' && { cp '%s/mufu_tables.cuh' '%s/w.%s/' 2>/dev/null || "
             "python3 '%s/lift.py' --tables '%s/w.%s/mufu_tables.cuh'; } && "
             "'%s' -std=c++17 -arch=%s %s %s -I'%s/w.%s' -I'%s' -o '%s/w.%s/lift-run' '%s/main.cu' -lcuda -lrt && "
             "mv '%s/w.%s/lift-run' '%s'; s=$?; rm -rf '%s/w.%s'; exit $s",
             sdir, uniq(), lift, sdir, uniq(), lift, sdir, uniq(), nvcc, accelArch(), flags, libFlag, sdir, uniq(), lift,
             sdir, uniq(), lift, sdir, uniq(), bin, sdir, uniq());
    if (!accelRun("building the accelerated mode's harness", cmd, log)) return 0;
  }
  return 1;
}

// The harness's GPU, chosen by CUDA itself: its CUDA_VISIBLE_DEVICES is the host's list as the process started
// (NVGPU_LEAN_HOST_DEVICES, which env.sh and the Python emulator keep before the program names its emulated devices;
// unset where none was kept), unchanged, so UUIDs, MIG instances, a list's invalid tail and a container's mask mean
// what CUDA makes of them; and NVGPU_LEAN_HOST_SELECT names which of the devices it then sees the harness takes (main.cu
// `--serve`): the program's first device, by number (modulo the harness's device count: rank 1's harness on one A10 is
// on its GPU 0, on a host allowing 3,5 on 5) or by UUID (the first device where none matches). The program's own list
// names emulated devices, which on a host of fewer GPUs names none: its harness's first CUDA call failed.
static void hostSelect(char **visible, char **select) {
  const char *host = getenv("NVGPU_LEAN_HOST_DEVICES"), *v = getenv("CUDA_VISIBLE_DEVICES");
  *visible = host ? strdup(host) : NULL;
  *select = v && (!host || strcmp(v, host) != 0) ? strndup(v, strcspn(v, ",")) : NULL;
}

static int accelServer(void) {
  if (server.pid > 0) {
    int st = 0;
    const pid_t w = waitpid(server.pid, &st, WNOHANG);
    if (w == 0) return 1;
    if (w == server.pid) serverWhy(st);
  }
  server.pid = -1;
  accelServerStop();
  char sdir[600], bin[700], cmd[4096];
  if (!accelHarness(sdir, sizeof sdir, bin, sizeof bin)) return 0;
  snprintf(server.dir, sizeof server.dir, "%s", sdir);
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
  // A profiling timer the process runs (an LD_PRELOADed sampler's ITIMER_PROF) outlives exec, and SIGPROF's
  // default ends the harness: blocked in it, which exec keeps (a shell's `trap ''` does not hold where the
  // preloaded sampler handles the signal in the shell itself).
  posix_spawnattr_t sa;
  posix_spawnattr_init(&sa);
  sigset_t mask;
  pthread_sigmask(SIG_SETMASK, NULL, &mask);
  sigaddset(&mask, SIGPROF);
  posix_spawnattr_setsigmask(&sa, &mask);
  posix_spawnattr_setflags(&sa, POSIX_SPAWN_SETSIGMASK);
  char *argv[] = {"/bin/sh", "-c", cmd, NULL};
  // The process's environment with the harness's CUDA_VISIBLE_DEVICES and NVGPU_LEAN_HOST_SELECT (`hostSelect`) in place
  // of the program's.
  extern char **environ;
  size_t nenv = 0;
  while (environ[nenv]) nenv++;
  char **envp = calloc(nenv + 3, sizeof *envp), *visible, *select, *visibleVar = NULL, *selectVar = NULL;
  if (!envp) return 0;
  hostSelect(&visible, &select);
  size_t at = 0;
  for (size_t i = 0; i < nenv; i++)
    if (strncmp(environ[i], "CUDA_VISIBLE_DEVICES=", 21) != 0 && strncmp(environ[i], "NVGPU_LEAN_HOST_SELECT=", 23) != 0)
      envp[at++] = environ[i];
  if (visible && asprintf(&visibleVar, "CUDA_VISIBLE_DEVICES=%s", visible) >= 0) envp[at++] = visibleVar;
  if (select && asprintf(&selectVar, "NVGPU_LEAN_HOST_SELECT=%s", select) >= 0) envp[at++] = selectVar;
  envp[at] = NULL;
  int e = posix_spawn(&server.pid, "/bin/sh", &fa, &sa, argv, envp);
  free(envp);
  free(visible);
  free(select);
  free(visibleVar);
  free(selectVar);
  posix_spawn_file_actions_destroy(&fa);
  posix_spawnattr_destroy(&sa);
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
  // Unbuffered: pipelined runs' answers arrive together, and an answer read ahead into a stdio buffer
  // would be invisible to the poll that waits for it (`accelAnswer`), which would then time out on an
  // answer already here. Each answer is a few bytes.
  if (server.out) setvbuf(server.out, NULL, _IONBF, 0);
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
  int got;
  // Read again where a signal interrupted the wait (a program's profiler's, its runtime's own): the harness
  // writes an answer whole, so nothing of it was consumed.
  while ((got = fscanf(server.out, " exit %d", &code)) != 1 && ferror(server.out) && errno == EINTR)
    clearerr(server.out);
  if (got != 1) {
    accelServerStop();
    note("the accelerated mode's harness stopped: %s", serverGone);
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
    char dir[600], req[1600], kernel[200];
    snprintf(dir, sizeof dir, "%s", accelPend[i].dir);
    snprintf(req, sizeof req, "%s", accelPend[i].req);
    snprintf(kernel, sizeof kernel, "%s", accelPend[i].kernel);
    const int pipelined = accelPend[i].pipelined;
    const int alive = server.pid > 0;
    accelDone++;
    if (!alive || !accelAnswer(req, dir)) {
      accelAsyncFailed = 1;
      // A pipelined launch's directory is taken again by later launches: its files kept in the cache.
      // Its failure surfaces at a later launch or synchronize, so the note names the launch that
      // failed and keeps why (`accelAnswer`'s note), not only where its files are.
      char kept[600], why[sizeof lastError];
      snprintf(why, sizeof why, "%s", lastError);
      if (pipelined && accelKeepFiles(dir, kept, sizeof kept))
        note("%s's accelerated launch failed: %s; its files: %s (%s)", kernel, why, kept, req);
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
static int accelServe(const char *request, const char *dir, const char *kernel, int wait) {
  if (!accelServer() || accelAsyncFailed) return 0;
  // At most ACCEL_PENDING outstanding: the oldest answered first.
  if (accelSent - accelDone >= ACCEL_PENDING && !accelDrain(accelDone + 1)) return 0;
  if (fprintf(server.in, "%s\n", request) < 0 || fflush(server.in) != 0) {
    accelServerStop();
    note("the accelerated mode's harness stopped: %s", serverGone);
    return 0;
  }
  const unsigned long long i = accelSent % ACCEL_PENDING;
  snprintf(accelPend[i].dir, sizeof accelPend[i].dir, "%s", dir);
  snprintf(accelPend[i].req, sizeof accelPend[i].req, "%s", request);
  snprintf(accelPend[i].kernel, sizeof accelPend[i].kernel, "%s", kernel);
  accelPend[i].pipelined = !wait;
  accelSent++;
  return !wait || accelDrain(accelSent);
}

// ---- Resident device memory ----

// NVGPU_LEAN_RES_TRACE=1: the resident memory's traffic on standard error, a line each: a host write's marking (its
// range, the pages it marked and those it left for the GPU's newer copy), each page range moved, each resident launch's spans.
static int resTrace(void) {
  static int on = -1;
  if (on < 0) on = getenv("NVGPU_LEAN_RES_TRACE") && strcmp(getenv("NVGPU_LEAN_RES_TRACE"), "0") != 0;
  return on;
}


#define RES_PAGE (64ull << 10)
#define RES_STAGE (64ull << 20)   // the staging window: what one `put` or `get` moves at most
#define RES_GROW (256ull << 20)   // a segment's size on the host's GPU, rounded up to this
#define RES_BACK (2ull << 20)     // what of a segment the harness backs with memory at once (`resBack`)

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
  // Runs on the host's GPU may have written pages since `gpu` was last brought up to date there: a
  // page is known when its `known` generation is the segment's `runs`, which each run on the host's GPU
  // advances, and the harness's `dirty` names the changed pages of a range when this side next needs
  // them (`resSync`): a read of a few bytes asks about its own pages, not the whole segment.
  uint32_t runs, *known;
  // Pages this side moved to or from the host's GPU since the last launch lie in [heldLo, heldHi):
  // the launch drops this side's copies of them (`resDrop`).
  uint64_t heldLo, heldHi;
  // Per RES_BACK bytes of the segment, whether the harness has been asked to back it with memory (`resBack`): its
  // addresses are the device's window whole, its memory only where the device's allocations and mapped ranges are.
  uint8_t *backed;
  uint64_t backedN;
} ResSeg;

static void resHeld(ResSeg *q, uint64_t p0, uint64_t p1) {
  if (q->heldLo >= q->heldHi) q->heldLo = p0, q->heldHi = p1;
  else {
    if (p0 < q->heldLo) q->heldLo = p0;
    if (p1 > q->heldHi) q->heldHi = p1;
  }
}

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
static int accelListed(const char *var, const char *name) { return nameListed(getenv(var), name); }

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

static CUdeviceptr resBase(int i) { return gpuBase(gcur) + (i ? windowBytes(gcur) : 0); }

// One request to the harness and its `ok` (the lock held), the pipelined runs' answers read first.
// The last resident request was refused with the harness alive (`resAsk`): the host GPU had no room for it.
static int resRefused;

static int resAsk(const char *fmt, ...) {
  char ans[16] = "";
  resRefused = 0;
  if (!accelDrain(accelSent)) return 0;
  va_list ap;
  va_start(ap, fmt);
  int bad = vfprintf(server.in, fmt, ap) < 0;
  va_end(ap);
  int got = 0;
  if (!bad && fflush(server.in) == 0)
    while ((got = fscanf(server.out, " %15s", ans)) != 1 && ferror(server.out) && errno == EINTR)
      clearerr(server.out);  // a signal's interruption: nothing of the answer was consumed (`accelAnswer`)
  if (got != 1) {
    // No answer at all: the harness went (out of the host GPU's memory, a fault), and with it what it held.
    accelServerStop();
    note("the accelerated mode's harness stopped at a resident-memory request: %s", serverGone);
    return 0;
  }
  if (bad || strcmp(ans, "ok") != 0) {
    resRefused = !bad && strcmp(ans, "fail") == 0;
    note("the accelerated mode's harness refused a resident-memory request (%s)", ans);
    return 0;
  }
  return 1;
}

// Segment `i`'s page bitmaps covering `pages` pages.
static int resGrow(ResSeg *q, uint64_t pages) {
  if (pages <= q->pages) return 1;
  uint8_t *h = realloc(q->host, pages), *gp = realloc(q->gpu, pages);
  uint32_t *kn = realloc(q->known, pages * sizeof *kn);
  if (h) q->host = h;
  if (gp) q->gpu = gp;
  if (kn) q->known = kn;
  if (!h || !gp || !kn) return 0;
  memset(h + q->pages, 0, pages - q->pages);
  memset(gp + q->pages, 0, pages - q->pages);
  // A new page is zero on both sides: known.
  for (uint64_t p = q->pages; p < pages; p++) kn[p] = q->runs;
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
      int held = 0;
      for (uint64_t p = 0; p < q->pages && !held; p++) held = q->gpu[p] || q->known[p] != q->runs;
      if (held) {
        note("the accelerated mode's harness stopped with device memory only it held: %s", serverGone);
        return 0;
      }
      if (res.server) resMarkHost(q, 0, q->pages);
      q->size = 0;
      if (q->backed) memset(q->backed, 0, q->backedN);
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

// Bytes [off, off + n) of segment `i` (within its size) backed with memory on the host's GPU, zero where new: a
// launch's allocations and mapped ranges before it runs there. The segment spans the device's window from its first
// allocation to its last mapped byte, its addresses all reserved there and its memory only where asked for: a
// program's reservation as large as the device (Rime's workspace, mapped from its start as it needs), placed before
// a range mapped whole, left most of a B200's span holes, and backed whole the span was 191.5 GB, which no host GPU
// had. (The harness backs what a put, get, copy or set reaches by itself.)
static int resBack(int i, uint64_t off, uint64_t n) {
  ResSeg *q = &res.seg[gcur][i];
  if (n == 0) return 1;
  if (off + n > q->size) n = off < q->size ? q->size - off : 0;
  const uint64_t k0 = off / RES_BACK, k1 = (off + n + RES_BACK - 1) / RES_BACK;
  if (k1 > q->backedN) {
    uint8_t *b = realloc(q->backed, k1);
    if (!b) return 0;
    memset(b + q->backedN, 0, k1 - q->backedN);
    q->backed = b, q->backedN = k1;
  }
  for (uint64_t k = k0; k < k1;) {
    if (q->backed[k]) {
      k++;
      continue;
    }
    uint64_t e = k;
    while (e < k1 && !q->backed[e]) e++;
    uint64_t at = k * RES_BACK, len = (e - k) * RES_BACK;
    if (at + len > q->size) len = q->size - at;
    if (!resAsk("back %d %llu %llu\n", 2 * gcur + i, (unsigned long long)at, (unsigned long long)len)) return 0;
    memset(q->backed + k, 1, e - k);
    k = e;
  }
  return 1;
}

// The segment of the calling thread's device holding `a`.
static ResSeg *resSegOf(CUdeviceptr a, int *i) {
  for (*i = 0; *i < 2; ++*i) {
    CUdeviceptr b = resBase(*i);
    if (a >= b && a < b + (*i ? MODULE_BYTES : windowBytes(gcur))) return &res.seg[gcur][*i];
  }
  return NULL;
}

// Pages [p0, p1) of segment `i` brought up to date with the runs since: those not known since the last
// run asked about, as one range, the harness naming the ones the runs changed (`dirty`, which it then
// takes as known there), which are marked current there. Before this side reads or partly writes them.
static int resSync(int i, uint64_t p0, uint64_t p1) {
  ResSeg *q = &res.seg[gcur][i];
  uint64_t pages = q->size / RES_PAGE;
  if (!resGrow(q, pages)) return 0;
  if (p1 > pages) p1 = pages;
  while (p0 < p1 && q->known[p0] == q->runs) p0++;
  while (p1 > p0 && q->known[p1 - 1] == q->runs) p1--;
  if (p0 >= p1) return 1;
  if (!resAsk("dirty %d %llu %llu %llu\n", 2 * gcur + i, (unsigned long long)RES_PAGE, (unsigned long long)p0,
              (unsigned long long)p1))
    return 0;
  const uint8_t *changed = res.stage;
  // A page known already inside the range is left as it is: one this side wrote whole since the run
  // is its own, whatever the run did to it there. So is one this side holds newer and has not sent
  // (`host`): every launch and device operation sends the pages it covers first, so whatever the host's
  // GPU holds of it differs from what it knew by a run before this side's write, which the write took in
  // (fetched first where partial) or replaced. Marked the GPU's, an operation elsewhere in the segment
  // (its `runs`) made it look unknown again, and the next read fetched the run's older bytes over the
  // write (an XLA input uploaded into a reused buffer, its tail the buffer's last f64 values).
  for (uint64_t p = p0; p < p1; p++)
    if (q->known[p] != q->runs) {
      if (changed[p - p0] && !q->host[p]) q->gpu[p] = 1;
      q->known[p] = q->runs;
    }
  return 1;
}

// Pages [p0, p1) of segment `i` moved between here and the host's GPU, in staging-window chunks:
// `toGpu` sends those current here only, else fetches those current there only.
static int resMove(int i, uint64_t p0, uint64_t p1, int toGpu) {
  ResSeg *q = &res.seg[gcur][i];
  if (!toGpu && !resSync(i, p0, p1)) return 0;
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
    if (resTrace())
      fprintf(stderr, "nvgpu-lean: res d%d s%d %s pages %llu..%llu\n", gcur, i, toGpu ? "sent" : "fetched",
              (unsigned long long)p, (unsigned long long)e);
    resHeld(q, p, e);
    memset(mine + p, 0, e - p);
    p = e;
  }
  return 1;
}

// This side's copies of the pages it moved since the last launch dropped, each then the host's GPU's
// alone, as a page a run wrote is, and fetched again when this side next reads it: what the host's GPU
// holds is not held here as well (a training process's emulated devices kept every page its copies,
// collectives and reads had touched: 52 GB on a 53 GB host). Before a launch, after the sends.
static int resDrop(int i) {
  ResSeg *q = &res.seg[gcur][i];
  uint64_t p1 = q->heldHi < q->pages ? q->heldHi : q->pages;
  enterLean();
  for (uint64_t p = q->heldLo; p < p1;) {
    // Current on both sides: neither marks it, and no run has changed it since this side looked.
    if (q->host[p] || q->gpu[p] || q->known[p] != q->runs) {
      p++;
      continue;
    }
    uint64_t e = p;
    while (e < p1 && !q->host[e] && !q->gpu[e] && q->known[e] == q->runs) e++;
    G.lean = nvgpu_release(G.lean, resBase(i) + p * RES_PAGE, (e - p) * RES_PAGE);
    memset(q->gpu + p, 1, e - p);
    p = e;
  }
  q->heldLo = q->heldHi = 0;
  return G.lean != NULL;
}

// A copy within one device's memory (`src` not 0), or a set of its bytes to `value`, made on the host's
// GPU where the device's memory lives there (the harness holding its segments): made here, a copy fetched
// its source's pages from there and the next launch sent its destination's back, which made each
// copy and set of a launch-heavy program cost it two transfers of what it touched. The pages either
// range holds here alone are sent first; the destination's segment then counts the operation as a run
// (`runs`), so `dirty` names the pages it changed when this side next reads them. 1 when made there, 0
// where this side makes it (no harness yet, overlapping ranges, past a segment), -1 on a failure
// (the lock held).
static int resDeviceOp(CUdeviceptr dst, CUdeviceptr src, int value, size_t n) {
  int di, si = 0;
  ResSeg *qd, *qs = NULL;
  if (!resOn() || !res.server || res.server != server.pid || !(qd = resSegOf(dst, &di))) return 0;
  if (src && (!(qs = resSegOf(src, &si)) || (si == di && src < dst + n && dst < src + n))) return 0;
  const uint64_t limD = di ? MODULE_BYTES : windowBytes(gcur), limS = si ? MODULE_BYTES : windowBytes(gcur);
  const uint64_t od = dst - resBase(di), os = src ? src - resBase(si) : 0;
  if (od + n > limD || (src && os + n > limS)) return 0;
  enterLean();
  if (!resCover(di, od + n, limD) || (src && !resCover(si, os + n, limS))) return -1;
  if (!resMove(di, od / RES_PAGE, (od + n + RES_PAGE - 1) / RES_PAGE, 1) ||
      (src && !resMove(si, os / RES_PAGE, (os + n + RES_PAGE - 1) / RES_PAGE, 1)))
    return -1;
  const int ok = src ? resAsk("copy %d %llu %d %llu %llu\n", 2 * gcur + di, (unsigned long long)od, 2 * gcur + si,
                              (unsigned long long)os, (unsigned long long)n)
                     : resAsk("set %d %llu %d %llu\n", 2 * gcur + di, (unsigned long long)od, value & 0xff,
                              (unsigned long long)n);
  if (!ok) return -1;
  qd->runs++;
  return 1;
}

// A host read of at most a page, `n` bytes from `src` into `dst`, taken from the host's GPU where the
// device's memory lives there and no byte of it is newer here (`host`): the host's GPU holds every other
// page's bytes as they are. Brought here instead (`resPull`), a read of a few bytes (an XLA while loop's
// predicate, each iteration) asked which of its pages runs had changed, fetched a whole page, and the next
// launch dropped it again. 1 when read so, 0 where this side reads it (the lock held).
static int resPeek(void *dst, CUdeviceptr src, size_t n) {
  int i;
  ResSeg *q;
  if (!resOn() || !res.server || res.server != server.pid || n == 0 || n > RES_PAGE || !(q = resSegOf(src, &i)))
    return 0;
  const uint64_t off = src - resBase(i), p0 = off / RES_PAGE, p1 = (off + n + RES_PAGE - 1) / RES_PAGE;
  if (off + n > q->size || p1 > q->pages) return 0;
  for (uint64_t p = p0; p < p1; p++)
    if (q->host[p]) return 0;
  if (!resAsk("get %d %llu %llu\n", 2 * gcur + i, (unsigned long long)off, (unsigned long long)n)) return 0;
  memcpy(dst, res.stage, n);
  return 1;
}

// A host write of at most a page, `n` bytes from `src` to `dst`, put straight on the host's GPU where the
// device's memory lives there and no byte of its pages is newer here (`host`); its pages are then the
// host's GPU's alone (`gpu`), fetched whole when this side next reads them. Made here instead, a write of
// a few bytes fetched its partly written pages first and the next launch sent them back. 1 when written
// so, 0 where this side writes it (the lock held).
static int resPoke(CUdeviceptr dst, const void *src, size_t n) {
  int i;
  ResSeg *q;
  if (!resOn() || !res.server || res.server != server.pid || n == 0 || n > RES_PAGE || !(q = resSegOf(dst, &i)))
    return 0;
  const uint64_t off = dst - resBase(i), p0 = off / RES_PAGE, p1 = (off + n + RES_PAGE - 1) / RES_PAGE;
  if (off + n > q->size || p1 > q->pages) return 0;
  for (uint64_t p = p0; p < p1; p++)
    if (q->host[p]) return 0;
  memcpy(res.stage, src, n);
  if (!resAsk("put %d %llu %llu\n", 2 * gcur + i, (unsigned long long)off, (unsigned long long)n)) return 0;
  if (resTrace())
    fprintf(stderr, "nvgpu-lean: res d%d s%d poked %#llx, %zu bytes, thread %ld\n", gcur, i, (unsigned long long)dst, n,
            (long)syscall(SYS_gettid));
  for (uint64_t p = p0; p < p1; p++) {
    q->gpu[p] = 1;
    q->known[p] = q->runs;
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
    // The pages it covers in part made current here (`resMove` asks about them first); a page it covers
    // whole is this side's after it, whatever the runs did to it there.
    if ((a - b) % RES_PAGE && !resMove(i, p0, p0 + 1, 0)) return 0;
    if ((a + n - b) % RES_PAGE && !resMove(i, p1 - 1, p1, 0)) return 0;
    memset(q->gpu + p0, 0, p1 - p0);
    for (uint64_t p = p0; p < p1; p++) q->known[p] = q->runs;
    return 1;
  }
  // A page only the host's GPU holds as it is now (`gpu`: a take-back's write, `resPoke`) is never this side's
  // by a mark over a range: what this side has of it is older, and sent it would undo the GPU's. A write here
  // to such a page brings it here first (`before`), so for a write's own range none is left.
  uint64_t skipped = 0;
  for (uint64_t p = p0; p < p1;) {
    if (q->gpu[p]) {
      p++;
      skipped++;
      continue;
    }
    uint64_t e = p + 1;
    while (e < p1 && !q->gpu[e]) e++;
    resMarkHost(q, p, e);
    p = e;
  }
  if (resTrace())
    fprintf(stderr, "nvgpu-lean: res d%d s%d wrote pages %llu..%llu (%llu left to the GPU's), thread %ld\n", gcur, i,
            (unsigned long long)p0, (unsigned long long)p1, (unsigned long long)skipped, (long)syscall(SYS_gettid));
  return 1;
}
