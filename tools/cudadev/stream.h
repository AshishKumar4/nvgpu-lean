// Streams, events, copies, sets and launches of the emulated driver. Included by cuda.c.
//
// A submission owns its completion and retains the completions it depends on. Dependencies
// are captured under workLock, so later submissions cannot delay earlier legacy-stream work.
// Stream workers execute independently; callbacks receive the device's sticky error, while
// device work and ordinary host functions stop after failure.

typedef struct Completion {
  int refs, done;
} Completion;

static Completion *completionNew(void) {
  Completion *c = calloc(1, sizeof *c);
  c->refs = 1;
  return c;
}
static void completionRetain(Completion *c) {
  if (c) __atomic_add_fetch(&c->refs, 1, __ATOMIC_RELAXED);
}
static void completionRelease(Completion *c) {
  if (c && __atomic_sub_fetch(&c->refs, 1, __ATOMIC_ACQ_REL) == 0) free(c);
}
static void completionReplace(Completion **slot, Completion *c) {
  completionRetain(c);
  completionRelease(*slot);
  *slot = c;
}

typedef enum {
  OP_KERNEL, OP_COPY, OP_SET, OP_HOST, OP_CALLBACK, OP_RECORD, OP_WAIT, OP_FREE, OP_GRAPH,
  OP_MEMOPS, OP_NOP
} OpKind;

typedef struct Op {
  OpKind kind;
  struct Op *next;
  Completion *completion, **before;
  size_t nbefore;
  // A launch: the function, shapes and its parameter block.
  CUfunction f;
  unsigned grid[3], block[3], cluster[3], smem;
  int programmatic;  // may overlap the kernel before it on its stream (PDL): no launch gap of its own
  unsigned char *params;
  uint32_t paramBytes;
  // A copy or set: rows of `width` bytes, `height` rows a slice, `depth` slices; each side's
  // address, row pitch and slice pitch. A set writes `value` of `elem` bytes.
  uintptr_t dst, src;
  size_t width, height, depth, dpitch, spitch, dslice, sslice;
  uint32_t value;
  unsigned elem;
  // A host function or stream callback.
  CUhostFn fn;
  CUstreamCallback cb;
  CUstream stream;
  void *user;
  // An event recording or wait.
  CUevent ev;
  uint64_t seq;
  // A graph launch.
  CUgraphExec exec;
  CUgraph graph;  // immutable snapshot owned by this launch
  // Stream memory operations (cuStreamBatchMemOp's), run in order; an event's flags.
  CUstreamBatchMemOpParams *memops;
  unsigned nmemops;
  unsigned flags;
  int gpu;  // the device it runs on: its stream's (the submitting thread's on the legacy stream)
  // Traced (profiler.h): the call's correlation, the stream's id, when the call made it, and whether
  // it counts in `profPending` until it has run.
  uint32_t corr, profStream;
  uint64_t issued;
  int profCounted;
} Op;

struct CUstream_st {
  Op *head, *tail;
  Completion *last;
  int running;    // its thread is running `head`
  int started, dying;
  unsigned flags;
  int priority;
  unsigned long long id;
  pthread_t thread;
  // Stream capture (graph.h): the graph being captured into, the nodes the next one depends on.
  CUgraph capture;
  CUstream captureOrigin;
  int captureOwnsGraph;
  CUstreamCaptureMode captureMode;
  unsigned long long captureId;
  CUgraphNode *deps;
  size_t ndeps, depsCap;
  int captureBroken;
  struct CUstream_st *nextStream;
  int gpu;  // its context's device
};

struct CUevent_st {
  // Recordings enqueued, numbered from 1. Recordings on different streams finish in any order:
  // `done` is the number below which all have run, `ahead` the later ones that have.
  uint64_t recorded, done;
  uint64_t *ahead;
  size_t nahead, aheadCap;
  uint64_t cycles;          // the device's cycles when recording `cyclesOf` ran, and its clock
  uint64_t cyclesOf, mhz;
  unsigned flags;
  int refs;                 // the handle and every pending recording or wait (atomic)
  // Recorded in a stream capture: the capture's graph and the nodes the recording followed.
  CUgraph capture;
  CUgraphNode *nodes;
  unsigned long long captureId;
  size_t nnodes;
};

// Guards the queues and events; `workCv` is signalled whenever work completes or arrives.
static pthread_mutex_t workLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t workCv = PTHREAD_COND_INITIALIZER;
static uint64_t epoch;  // pieces of work completed: a memory wait rechecks when it moves
static struct CUstream_st *streams;
static unsigned long long streamIds = 2;
static Completion *legacyLast;

static int isLegacy(CUstream s) {
  return s == NULL || s == CU_STREAM_LEGACY || s == CU_STREAM_PER_THREAD;
}

uint32_t nvgpu_profiler_stream(CUstream s) { return isLegacy(s) ? 7 : (uint32_t)s->id; }

void nvgpu_profiler_quiesce(unsigned seconds) {
  struct timespec until;
  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_sec += seconds;
  pthread_mutex_lock(&workLock);
  while (profPending && !sticky && pthread_cond_timedwait(&workCv, &workLock, &until) == 0)
    ;
  pthread_mutex_unlock(&workLock);
}

static CUresult captureOp(CUstream s, Op *o);  // graph.h
static CUresult runExec(Op *o);              // graph.h
static CUresult accelKernel(Op *o);          // accel.h
static CUresult accelChecked(Op *o);         // accel.h
static int accelCheckOf(const char *name);   // accel.h
static int accelLiftFailed;                  // accel.h: the last accelerated launch is the simulator's (1 not lifted, 2 named, 3 no room)
static const char *accelArch(void);          // accel.h
static int accelFlushed(void);               // accel.h: the pipelined launches answered, and all succeeded
static int accelTimeOf(const Op *o, uint64_t *cycles);    // accel.h
static void accelTimeKeep(const Op *o, uint64_t cycles);  // accel.h
static int accelHostAll(int after);                       // accel.h
static void accelSimHold(void);                           // accel.h
static int accelSimWrote(void);                           // accel.h
static void accelSimDrop(void);                           // accel.h
static double accelNow(void);                             // accel.h
static int accelPreparing(void);                          // accel.h
static int accelPrepareKernel(Op *o);                     // accel.h
static void graphFree(CUgraph g);
static void armLaunch(Op *o);                // workLock held
static CUresult captureAlloc(CUstream s, CUdeviceptr *p, size_t n);

// Event and executable references are atomic: work is copied and freed with and without
// `workLock` held.
static void eventRetain(CUevent e) { __atomic_add_fetch(&e->refs, 1, __ATOMIC_RELAXED); }
static void eventRelease(CUevent e) {
  if (__atomic_sub_fetch(&e->refs, 1, __ATOMIC_ACQ_REL) == 0) {
    free(e->ahead);
    free(e->nodes);
    free(e);
  }
}
static void execRelease(CUgraphExec e);  // graph.h
static void execRetain(CUgraphExec e);

// Recording `seq` of `e` has run (workLock held).
static int eventDone(CUevent e, uint64_t seq) {
  if (seq <= e->done) return 1;
  for (size_t i = 0; i < e->nahead; i++)
    if (e->ahead[i] == seq) return 1;
  return 0;
}
static void eventMark(CUevent e, uint64_t seq, uint64_t cycles, uint64_t mhz) {
  if (eventDone(e, seq)) return;
  if (seq >= e->cyclesOf) {
    e->cycles = cycles;
    e->cyclesOf = seq;
    e->mhz = mhz;
  }
  if (e->nahead == e->aheadCap)
    e->ahead = realloc(e->ahead, sizeof *e->ahead * (e->aheadCap = e->aheadCap ? 2 * e->aheadCap : 4));
  e->ahead[e->nahead++] = seq;
  // Advance `done` over the recordings now contiguous.
  for (int moved = 1; moved;) {
    moved = 0;
    for (size_t i = 0; i < e->nahead; i++)
      if (e->ahead[i] == e->done + 1) {
        e->done++;
        e->ahead[i] = e->ahead[--e->nahead];
        moved = 1;
        break;
      }
  }
}

static void opFree(Op *o) {
  if (o->ev) eventRelease(o->ev);
  if (o->kind == OP_GRAPH && o->exec) execRelease(o->exec);
  if (o->graph) graphFree(o->graph);
  completionRelease(o->completion);
  for (size_t i = 0; i < o->nbefore; i++) completionRelease(o->before[i]);
  free(o->before);
  free(o->params);
  free(o->memops);
  free(o);
}

// A copy of `o` (its parameter block too): graphs keep their nodes' work and run copies of it.
static Op *opCopy(const Op *o) {
  Op *c = malloc(sizeof *c);
  *c = *o;
  c->corr = 0, c->profCounted = 0;  // a graph's node runs as its launch's work (profiler.h)
  c->next = NULL;
  c->completion = NULL;
  c->before = NULL;
  c->nbefore = 0;
  if (o->params) {
    c->params = malloc(o->paramBytes ? o->paramBytes : 1);
    memcpy(c->params, o->params, o->paramBytes);
  }
  if (o->memops) {
    c->memops = malloc(sizeof *c->memops * o->nmemops);
    memcpy(c->memops, o->memops, sizeof *c->memops * o->nmemops);
  }
  if (o->ev) eventRetain(o->ev);
  if (o->kind == OP_GRAPH && o->exec) execRetain(o->exec);
  return c;
}

static Op *newOp(OpKind k) {
  Op *o = calloc(1, sizeof *o);
  o->kind = k;
  o->depth = 1;
  o->height = 1;
  o->corr = profCorr;
  if (o->corr) o->issued = nvgpuProfNow();
  return o;
}

// ---- Running work ----

// NVGPU_LEAN_MEMSTAT=S: every S seconds, at a launch, what the process holds and what each device's
// Lean side does: its written pages, modules and kernels (the lock held).
static void memstat(void) {
  static double next = 0;
  const char *v = getenv("NVGPU_LEAN_MEMSTAT");
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  double now = (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
  if (!v || now < next) return;
  next = now + atof(v);
  long rss = 0;
  FILE *f = fopen("/proc/self/statm", "r");
  if (f) {
    long size;
    if (fscanf(f, "%ld %ld", &size, &rss) != 2) rss = 0;
    fclose(f);
  }
  // The C heap's share (glibc's malloc: the process's other libraries, XLA's among them), beside what
  // the Lean side holds below.
  struct mallinfo2 mi = mallinfo2();
  // Of it, what this library allocates for the program: page-locked host memory (cuMemHostAlloc's, owned)
  // and managed memory's host copies.
  size_t hostBytes = 0, managedBytes = 0;
  for (Host *h = hosts; h; h = h->next)
    if (h->owned) hostBytes += h->size;
  for (Managed *m = managedList; m; m = m->next) managedBytes += m->size;
  fprintf(stderr, "nvgpu-lean: memstat rss %ld MB, C heap %zu MB in use (%zu MB mapped), host allocations %zu MB, "
          "managed %zu MB", rss * (sysconf(_SC_PAGESIZE) >> 10) >> 10, (mi.uordblks + mi.hblkhd) >> 20,
          mi.hblkhd >> 20, hostBytes >> 20, managedBytes >> 20);
  for (int d = 0; d < ngpus; d++) {
    if (!gpus[d].lean) continue;
    lean_inc(gpus[d].lean);
    uint64_t pages = nvgpu_device_held(gpus[d].lean, 0);
    lean_inc(gpus[d].lean);
    uint64_t sass = nvgpu_device_held(gpus[d].lean, 1);
    lean_inc(gpus[d].lean);
    uint64_t kernels = nvgpu_device_held(gpus[d].lean, 2);
    fprintf(stderr, "; device %d: %llu MB of pages, %u modules (%llu MB of SASS), %llu kernels, %llu MB allocated", d,
            (unsigned long long)(pages * 65536 >> 20), gpus[d].modulesOpened, (unsigned long long)(sass >> 20),
            (unsigned long long)kernels, (unsigned long long)(gpus[d].inUse >> 20));
  }
  fprintf(stderr, "\n");
}

// XLA's GPU timer's delay kernel (stream_executor's DelayKernel): it spins on a semaphore in pinned host
// memory until the host releases it or its own clock64 timeout, so that the timed work queues behind
// it. Run, it reads host memory a lifted kernel cannot reach (the harness dies) and the simulator spins
// for its timeout; here the emulated clock is the timer, so it completes at once, as if released before
// it began (it writes the semaphore only on a timeout).
static int xlaDelayKernel(const char *name) {
  return strstr(name, "stream_executor") && strstr(name, "DelayKernel") && strstr(name, "GpuSemaphoreState");
}

// NVGPU_LEAN_CAPTURE=NAME[,NAME…] with NVGPU_LEAN_CAPTURE_DIR: each launch of a kernel whose name holds one
// of the names written there before it runs (`nvgpu_launch_capture`: DIR/<n>-<kernel>.nvcap, n counting this
// process's captures), for `lake exe replay` to time alone; the launch itself runs functional (accelerated
// in the accelerated mode), and keeps no time for its shape.
static int captureOf(const char *name) { return nameListed(getenv("NVGPU_LEAN_CAPTURE"), name); }

static int captures;

static CUresult captureLaunch(Op *o) {
  const char *dir = getenv("NVGPU_LEAN_CAPTURE_DIR");
  if (!dir || !*dir) {
    note("%s: NVGPU_LEAN_CAPTURE without NVGPU_LEAN_CAPTURE_DIR", o->f->name);
    return CUDA_ERROR_LAUNCH_FAILED;
  }
  if (ngpus > 1) {
    note("%s: a capture is of one device's launch, not a mesh's", o->f->name);
    return CUDA_ERROR_LAUNCH_FAILED;
  }
  char path[1024];
  snprintf(path, sizeof path, "%s/%d-%.200s.nvcap", dir, captures++, o->f->name);
  lean_object *pb = lean_alloc_sarray(1, o->paramBytes, o->paramBytes);
  memcpy(lean_sarray_cptr(pb), o->params, o->paramBytes);
  lean_object *msg = ioValue(nvgpu_launch_capture(lend(), (uint32_t)o->f->k[gcur], o->grid[0], o->grid[1],
                                                  o->grid[2], o->block[0], o->block[1], o->block[2], o->cluster[0],
                                                  o->cluster[1], o->cluster[2], o->smem, pb, lean_mk_string(path),
                                                  lean_io_mk_world()));
  const int ok = msg && lean_string_size(msg) == 1;
  if (!ok) note("%s: capture to %s failed: %s", o->f->name, path, msg ? lean_string_cstr(msg) : lastError);
  else if (getenv("NVGPU_LEAN_VERBOSE")) fprintf(stderr, "nvgpu-lean: %s: captured to %s\n", o->f->name, path);
  if (msg) lean_dec(msg);
  return ok ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
}

// A launch's run on the current device (`gcur`); `peers`: a gang's other launches (`runGang`) and the devices they run
// on (`peerGpus`), run with it as one launch over every device's memory.
static CUresult runKernelWith(Op *o, Op **peers, const int *peerGpus, int npeers) {
  CUfunction f = o->f;
  if (xlaDelayKernel(f->name)) {
    if (getenv("NVGPU_LEAN_VERBOSE")) fprintf(stderr, "nvgpu-lean: %s: XLA's timer delay, completed at once\n", f->name);
    return CUDA_SUCCESS;
  }
  // Made on this device when it first runs here (a library's kernel runs on any device).
  if (f->k[gcur] < 0) {
    CUresult r = resolve(f);
    if (r != CUDA_SUCCESS) return r;
  }
  pthread_mutex_lock(&lock);
  // What this launch notes, not an earlier one's: a failure names its own reason (a launch after a test's end reported
  // an earlier build's "building it optimized" as why it failed).
  lastError[0] = 0;
  enterLean();
  memstat();
  if (state) state->busy = 1;
  // Traced (profiler.h): this launch's call's, or the graph launch's whose node it is.
  const uint32_t corr = o->corr ? o->corr : profExecCorr;
  const uint64_t began = corr ? nvgpuProfNow() : 0, built = profBuilt;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  uint64_t c0 = G.lean ? nvgpu_device_cycles(lend()) : 0;
  CUresult r = CUDA_SUCCESS;
  // Managed memory the host changed, to the device first (managed.h).
  int gm = gcur;
  if (managedList && !managedPush()) r = CUDA_ERROR_LAUNCH_FAILED;
  gcur = gm;
  // Accelerated, unless timed and this shape's time is not known yet (`accelTimeOf`): then the
  // simulator runs it, from the memory the accelerated launches left.
  // Preparing (`accelPreparing`): every launch simulated, its kernel lifted and compiled.
  uint64_t cycles = 0;
  // A gang is the simulator's (a host GPU would run one part's kernel after the other's), and not captured.
  const int capturing = !npeers && captureOf(f->name);
  const int functional = capturing || functionalFor(f->name);
  uint8_t flags = (functional ? LAUNCH_FUNCTIONAL : 0) | (o->programmatic ? LAUNCH_PROGRAMMATIC : 0);
  // A timed launch's gap before its first CTA, which a programmatic launch overlaps with the kernel
  // before it (`Device.launchStart`); an accelerated launch's kept time leaves it out.
  uint64_t start = G.lean && !functional && !o->programmatic ? nvgpu_device_launch_start(lend()) : 0;
  int preparing = accelPreparing();
  int timed = !npeers && accelArch() && !functional && !preparing && accelTimeOf(o, &cycles);
  int simulated = npeers || !accelArch() || preparing || (!functional && !timed);
  // NVGPU_LEAN_ACCEL_NOSIM=1: an accelerated timed run simulates nothing; a shape without a kept time
  // (`accelTimeOf`) fails its launch.
  if (r == CUDA_SUCCESS && simulated && accelArch() && !preparing && getenv("NVGPU_LEAN_ACCEL_NOSIM") &&
      strcmp(getenv("NVGPU_LEAN_ACCEL_NOSIM"), "0") != 0) {
    note("%s: no time kept for this launch's shape, and NVGPU_LEAN_ACCEL_NOSIM forbids simulating it", o->f->name);
    r = CUDA_ERROR_LAUNCH_FAILED;
  }
  // A captured launch: the device's memory brought here first (the host GPU's pages pulled).
  if (r == CUDA_SUCCESS && capturing)
    r = accelArch() && !preparing && !accelHostAll(0) ? CUDA_ERROR_LAUNCH_FAILED : captureLaunch(o);
  if (r == CUDA_SUCCESS && !simulated) {
    accelLiftFailed = 0;
    r = accelCheckOf(o->f->name) ? accelChecked(o) : accelKernel(o);
    if (r == CUDA_SUCCESS && timed) G.lean = nvgpu_device_wait(G.lean, c0 + start + cycles);
    // A kernel the lifter cannot take (its lift failed, `accelLiftFailed`) is the simulator's instead,
    // as a launch it runs in an accelerated program is, so the program goes on (a test's binary64
    // reference kernels, receipt nvgpu-a10-dewb200-attention-r10); NVGPU_LEAN_ACCEL_STRICT=1 fails it.
    const char *strict = getenv("NVGPU_LEAN_ACCEL_STRICT");
    if (r != CUDA_SUCCESS && accelLiftFailed && !(strict && strcmp(strict, "0") != 0)) {
      // Once a kernel, whatever the verbosity: a launch the simulator runs can take a host CPU minutes where
      // the host's GPU took milliseconds, and a deadline's log otherwise names nothing (an fp64 reference
      // of Dew's attention routes on the emulated A100, 1644 s to its deadline). Why, where it was noted.
      static uint64_t told[1024];
      static unsigned ntold;
      const uint64_t key = fnv(o->f->name, strlen(o->f->name), 1469598103934665603ull);
      int seen = 0;
      for (unsigned i = 0; i < ntold && !seen; i++) seen = told[i] == key;
      if (!seen) {
        if (ntold < 1024) told[ntold++] = key;
        fprintf(stderr, "nvgpu-lean: %s, grid %u %u %u, block %u %u %u: the simulator runs it (%s)\n", o->f->name,
                o->grid[0], o->grid[1], o->grid[2], o->block[0], o->block[1], o->block[2],
                accelLiftFailed == 2 ? "NVGPU_LEAN_ACCEL_SIMULATE names it" : lastError[0] ? lastError : "not lifted");
      }
      if (accelLiftFailed == 1) note("%s: not lifted; the simulator runs it", o->f->name);
      r = CUDA_SUCCESS;
      simulated = 1;
    }
  }
  // The pages the host's GPU wrote, brought back before the simulator runs a launch (timed in the
  // verbose log).
  if (r == CUDA_SUCCESS && simulated && accelArch() && !preparing) {
    double pull0 = accelNow();
    if (!accelHostAll(0)) r = CUDA_ERROR_LAUNCH_FAILED;
    else accelSimHold();
    if (getenv("NVGPU_LEAN_VERBOSE"))
      fprintf(stderr, "nvgpu-lean: %s: pulled the host GPU's pages in %.3f s\n", o->f->name, accelNow() - pull0);
  }
  if (r != CUDA_SUCCESS || !simulated)
    ;
  else if (npeers) {
    // A gang: this launch and its peers', each with its own parameters, on their devices.
    lean_object *gs = lean_alloc_sarray(1, (size_t)npeers + 1, (size_t)npeers + 1);
    lean_object *ps = lean_alloc_array((size_t)npeers + 1, (size_t)npeers + 1);
    for (int i = 0; i <= npeers; i++) {
      Op *x = i ? peers[i - 1] : o;
      lean_sarray_cptr(gs)[i] = (uint8_t)(i ? peerGpus[i - 1] : gcur);
      lean_object *pb = lean_alloc_sarray(1, x->paramBytes, x->paramBytes);
      memcpy(lean_sarray_cptr(pb), x->params, x->paramBytes);
      lean_array_set_core(ps, (size_t)i, pb);
    }
    lean_object *ds = lean_alloc_array(ngpus, ngpus);
    for (int d = 0; d < ngpus; d++) {
      lean_array_set_core(ds, d, gpus[d].lean);
      gpus[d].lean = NULL;
    }
    lean_object *res = ioValue(nvgpu_launch_gang(ds, gs, (uint32_t)f->k[gcur], o->grid[0], o->grid[1], o->grid[2],
                                                 o->block[0], o->block[1], o->block[2], o->cluster[0], o->cluster[1],
                                                 o->cluster[2], o->smem, ps, flags, lean_io_mk_world()));
    if (!takeMesh(res)) r = CUDA_ERROR_LAUNCH_FAILED;
    if (getenv("NVGPU_LEAN_VERBOSE")) fprintf(stderr, "nvgpu-lean: %s: a gang of %d devices\n", f->name, npeers + 1);
  } else if (ngpus > 1) {
    // A mesh: the kernel may reach a peer's memory, so it runs over every device's.
    lean_object *pb = lean_alloc_sarray(1, o->paramBytes, o->paramBytes);
    memcpy(lean_sarray_cptr(pb), o->params, o->paramBytes);
    lean_object *ds = lean_alloc_array(ngpus, ngpus);
    for (int d = 0; d < ngpus; d++) {
      lean_array_set_core(ds, d, gpus[d].lean);
      gpus[d].lean = NULL;
    }
    lean_object *res = ioValue(nvgpu_launch_mesh(ds, (uint32_t)gcur, (uint32_t)f->k[gcur], o->grid[0], o->grid[1],
                                                 o->grid[2], o->block[0], o->block[1], o->block[2],
                                                 o->cluster[0], o->cluster[1], o->cluster[2], o->smem, pb,
                                                 flags, lean_io_mk_world()));
    if (!takeMesh(res)) r = CUDA_ERROR_LAUNCH_FAILED;
  } else {
    lean_object *pb = lean_alloc_sarray(1, o->paramBytes, o->paramBytes);
    memcpy(lean_sarray_cptr(pb), o->params, o->paramBytes);
    lean_object *res = ioValue(nvgpu_launch(G.lean, (uint32_t)f->k[gcur], o->grid[0], o->grid[1], o->grid[2],
                                            o->block[0], o->block[1], o->block[2], o->cluster[0],
                                            o->cluster[1], o->cluster[2], o->smem, pb, flags,
                                            lean_io_mk_world()));
    if (!res) {
      G.lean = NULL;  // the device was the call's, and the call failed
      r = CUDA_ERROR_LAUNCH_FAILED;
    } else if (!take(res))
      r = CUDA_ERROR_LAUNCH_FAILED;
  }
  if (r == CUDA_SUCCESS && simulated && accelArch()) {
    if (!functional && !npeers) accelTimeKeep(o, nvgpu_device_cycles(lend()) - c0 - start);
    // Preparing, the launch is the simulator's: a kernel that cannot be lifted is noted
    // (`accelCubin`) and left out of the cache, and the program goes on as the simulator ran it
    // (its own checks hold or fail on the simulator's results); its accelerated run fails that launch.
    if (preparing) accelPrepareKernel(o);
    else if (!accelSimWrote()) r = CUDA_ERROR_LAUNCH_FAILED;
  }
  if (accelArch()) accelSimDrop();  // a launch that failed: what was held let go
  if (r == CUDA_SUCCESS && managedList) {
    int gm2 = gcur;
    if (!managedPull()) r = CUDA_ERROR_LAUNCH_FAILED;
    gcur = gm2;
  }
  if (state) {
    state->busy = 0;
    state->launches++;
  }
  if (r != CUDA_SUCCESS)
    fprintf(stderr, "nvgpu-lean: launch of %s, grid %u %u %u, block %u %u %u, cluster %u %u %u, %u bytes of dynamic shared memory, failed (%d): %s\n",
            f->name, o->grid[0], o->grid[1], o->grid[2], o->block[0], o->block[1], o->block[2], o->cluster[0],
            o->cluster[1], o->cluster[2], o->smem, (int)r, lastError[0] ? lastError : "no reason noted");
  else if (getenv("NVGPU_LEAN_VERBOSE")) {
    clock_gettime(CLOCK_MONOTONIC, &t1);
    uint64_t c1 = G.lean ? nvgpu_device_cycles(lend()) : c0;
    // Which run gave the device's cycles: the simulator's own (this launch's), a kept time of the
    // launch's shape charged to an accelerated run (`accelTimeOf`), or none (functional); and the host's
    // wall time apart from them.
    const char *how = simulated ? "simulated" : functional ? "accelerated, functional, no cycles"
                      : timed ? "accelerated, cycles kept from its shape's simulated launch" : "accelerated";
    fprintf(stderr, "nvgpu-lean: launch of %s, grid %u %u %u, block %u %u %u, cluster %u %u %u, %u bytes of dynamic shared memory: %.6f s host wall, %llu device cycles (%s)\n",
            f->name, o->grid[0], o->grid[1], o->grid[2], o->block[0], o->block[1], o->block[2], o->cluster[0],
            o->cluster[1], o->cluster[2], o->smem,
            (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec),
            (unsigned long long)(c1 - c0), how);
  }
  const uint64_t cycles1 = corr && G.lean ? nvgpu_device_cycles(lend()) : c0;
  const uint64_t mhz = corr && G.lean ? nvgpu_device_info(lend(), 1) : 0;
  pthread_mutex_unlock(&lock);
  const NvgpuProfHooks *h = __atomic_load_n(&profHooks, __ATOMIC_ACQUIRE);
  if (corr && h && r == CUDA_SUCCESS) {
    NvgpuProfKernel k = {.name = f->name, .correlation = corr, .stream = o->corr ? o->profStream : profExecStream,
                         .device = gcur, .grid = {o->grid[0], o->grid[1], o->grid[2]},
                         .block = {o->block[0], o->block[1], o->block[2]},
                         .cluster = {o->cluster[0], o->cluster[1], o->cluster[2]}, .dynamicShared = o->smem,
                         .staticShared = (uint32_t)f->shared, .localPerThread = (uint32_t)f->local,
                         .registers = (uint32_t)f->regs, .issued = o->corr ? o->issued : profExecIssued,
                         .began = began + (profBuilt - built),  // the run's time, not its kernel's build
                         .ended = nvgpuProfNow(), .cycles = cycles1 - c0, .mhz = mhz};
    h->kernel(&k);
  }
  return r;
}

// Gang launches: a kernel that may wait on another device (`CUfunc_st.sys`: a load or atomic at system scope, a peer's
// flag polled in its memory) launched on several devices runs as one launch with the others (`nvgpu_launch_gang`), so
// that each sees the others' stores while it waits: launches run one at a time otherwise (the device lock), and the
// first would wait forever for a kernel that cannot start. Its peers are the devices it can reach (`peerMask`): those
// whose memory a parameter points into, or a word of a small allocation on its own device that a parameter points to
// (a table of the peers' addresses, as Rime's ragged all-to-all passes them). A launch reaching no other device runs
// alone. Otherwise it waits, with no limit, for a launch on each device its peers reach in turn (two groups of devices
// that do not reach each other are two gangs, though they run the same kernel); the launch that completes the set runs
// them all, and the others take its result. A gang's launches must be one kernel at one shape (the engine runs them
// with the first's code), or each fails, saying so. A peer that never comes is a deadlock, as on the hardware: every
// 10 s the wait names the devices it waits for, and with NVGPU_LEAN_GANG_MS=N the launches that came run as the gang
// after N milliseconds, naming those that did not, as GPUs would have run them (their kernels take the program's own
// way out, a cancellation word it maps, or never end, which the engine reports). NVGPU_LEAN_GANG=0: no gangs.
// A launch waiting for its gang, on device `gpu`: the device its stream's worker runs it on (`gcur`), not `Op.gpu`,
// which a graph's kernel node, made in a capture, does not set.
typedef struct GangSlot {
  Op *o;
  int gpu, taken, done;
  unsigned peers;  // the devices it reaches beside its own (`peerMask`)
  CUresult r;
} GangSlot;
static pthread_mutex_t gangLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gangCv = PTHREAD_COND_INITIALIZER;
static GangSlot *gangSlots[MAX_GPUS];

static int gangOn(void) {
  const char *s = getenv("NVGPU_LEAN_GANG");
  return !(s && !strcmp(s, "0"));
}

// The largest allocation whose words `peerMask` reads for peers' addresses.
enum { PEER_TABLE_BYTES = 64 << 10 };

static void reach(unsigned *m, int dev, uint64_t v) {
  int g = gpuAt((CUdeviceptr)v);
  if (g >= 0 && g != dev) *m |= 1u << g;
}

// The devices other than `dev` launch `o` reaches: those whose memory a parameter's word points into, and those a word
// of a small allocation on `dev` points into, where a parameter points to it.
static unsigned peerMask(const Op *o, int dev) {
  unsigned m = 0;
  for (uint32_t i = 0; i + 8 <= o->paramBytes; i += 8) {
    uint64_t v;
    memcpy(&v, o->params + i, 8);
    if (gpuAt((CUdeviceptr)v) != dev) {
      reach(&m, dev, v);
      continue;
    }
    pthread_mutex_lock(&lock);
    Alloc *a = findAlloc((CUdeviceptr)v);
    size_t n = a && !a->reserved && a->size <= PEER_TABLE_BYTES ? (size_t)(a->base + a->size - v) & ~(size_t)7 : 0;
    pthread_mutex_unlock(&lock);
    if (n == 0) continue;
    uint64_t *w = malloc(n);
    if (w && devRead(w, (CUdeviceptr)v, n) == CUDA_SUCCESS)
      for (size_t k = 0; k < n / 8; k++) reach(&m, dev, w[k]);
    free(w);
  }
  return m;
}

// The same kernel (by name: each device loads its own module) and shape: what one gang must be.
static int sameLaunch(const Op *a, const Op *b) {
  return !strcmp(a->f->name, b->f->name) && a->smem == b->smem && a->paramBytes == b->paramBytes &&
         a->programmatic == b->programmatic && !memcmp(a->grid, b->grid, sizeof a->grid) &&
         !memcmp(a->block, b->block, sizeof a->block) && !memcmp(a->cluster, b->cluster, sizeof a->cluster);
}

static void later(struct timespec *t, long ms) {
  clock_gettime(CLOCK_REALTIME, t);
  t->tv_sec += ms / 1000;
  t->tv_nsec += (ms % 1000) * 1000000L;
  if (t->tv_nsec >= 1000000000L) { t->tv_sec++; t->tv_nsec -= 1000000000L; }
}

static int passed(const struct timespec *t) {
  struct timespec now;
  clock_gettime(CLOCK_REALTIME, &now);
  return now.tv_sec > t->tv_sec || (now.tv_sec == t->tv_sec && now.tv_nsec >= t->tv_nsec);
}

static CUresult runGang(Op *o) {
  const int dev = gcur;
  const unsigned reached = peerMask(o, dev);
  if (reached == 0) return runKernelWith(o, NULL, NULL, 0);
  GangSlot me = {o, dev, 0, 0, reached, CUDA_SUCCESS};
  const char *limit = getenv("NVGPU_LEAN_GANG_MS");
  const long ms = limit && *limit ? atol(limit) : 0;
  struct timespec deadline, say;
  later(&deadline, ms);
  later(&say, 10000);
  pthread_mutex_lock(&gangLock);
  // One gang launch waits a device at a time (another stream's waits its turn).
  while (gangSlots[dev]) pthread_cond_wait(&gangCv, &gangLock);
  gangSlots[dev] = &me;
  pthread_cond_broadcast(&gangCv);
  for (;;) {
    if (me.taken) {
      while (!me.done) pthread_cond_wait(&gangCv, &gangLock);
      pthread_mutex_unlock(&gangLock);
      return me.r;
    }
    // The devices the gang spans: this one, those it reaches, and those their waiting launches reach in turn.
    unsigned span = (1u << dev) | me.peers;
    for (unsigned seen = 0; seen != span;) {
      seen = span;
      for (int d = 0; d < ngpus; d++)
        if ((span >> d & 1) && d != dev && gangSlots[d] && !gangSlots[d]->taken) span |= gangSlots[d]->peers;
    }
    GangSlot *set[MAX_GPUS];
    int n = 0, want = 1, differs = 0;
    char missing[4 * MAX_GPUS] = "";
    set[n++] = &me;
    for (int d = 0; d < ngpus; d++) {
      if (d == dev || !(span >> d & 1)) continue;
      want++;
      if (gangSlots[d] && !gangSlots[d]->taken) {
        set[n++] = gangSlots[d];
        differs = differs || !sameLaunch(gangSlots[d]->o, o);
      } else snprintf(missing + strlen(missing), sizeof missing - strlen(missing), " %d", d);
    }
    const int expired = ms > 0 && passed(&deadline);
    if ((n == want || expired) && differs) {
      // Launches that reach each other but are not one kernel at one shape: the engine cannot run them as one.
      for (int i = 0; i < n; i++) {
        set[i]->taken = 1;
        gangSlots[set[i]->gpu] = NULL;
      }
      for (int i = 1; i < n; i++) {
        set[i]->r = CUDA_ERROR_LAUNCH_FAILED;
        set[i]->done = 1;
      }
      pthread_cond_broadcast(&gangCv);
      pthread_mutex_unlock(&gangLock);
      pthread_mutex_lock(&lock);
      note("%s on device %d: the launches on the devices it reaches are not all of it at its shape, as a gang's must be",
           o->f->name, dev);
      if (!getenv("NVGPU_LEAN_VERBOSE")) fprintf(stderr, "nvgpu-lean: %s\n", lastError);
      pthread_mutex_unlock(&lock);
      return CUDA_ERROR_LAUNCH_FAILED;
    }
    // NVGPU_LEAN_GANG_MS past with launches missing: the gang runs as far as it came, as the launches made would
    // on GPUs, which start each its own (a rank whose host failed launches nothing; the others' kernels, waiting
    // at a barrier for it, take a cancellation exit the program maps, or never end, which the engine reports).
    if (expired && n < want) {
      pthread_mutex_lock(&lock);
      fprintf(stderr, "nvgpu-lean: %s on device %d: no launch of it on device(s)%s within NVGPU_LEAN_GANG_MS=%ld; "
              "the gang runs without them\n", o->f->name, dev, missing, ms);
      pthread_mutex_unlock(&lock);
    }
    if (n == want || expired) {
      Op *peers[MAX_GPUS];
      int peerGpus[MAX_GPUS];
      for (int i = 0; i < n; i++) {
        set[i]->taken = 1;
        gangSlots[set[i]->gpu] = NULL;
        if (i) peers[i - 1] = set[i]->o, peerGpus[i - 1] = set[i]->gpu;
      }
      pthread_cond_broadcast(&gangCv);
      pthread_mutex_unlock(&gangLock);
      CUresult r = runKernelWith(o, peers, peerGpus, n - 1);
      pthread_mutex_lock(&gangLock);
      for (int i = 1; i < n; i++) {
        set[i]->r = r;
        set[i]->done = 1;
      }
      pthread_cond_broadcast(&gangCv);
      pthread_mutex_unlock(&gangLock);
      return r;
    }
    if (passed(&say)) {
      fprintf(stderr, "nvgpu-lean: %s on device %d waits for its launch on device(s)%s (a gang launch)\n", o->f->name,
              dev, missing);
      later(&say, 10000);
    }
    struct timespec until = say;
    if (ms > 0 && (deadline.tv_sec < until.tv_sec || (deadline.tv_sec == until.tv_sec && deadline.tv_nsec < until.tv_nsec)))
      until = deadline;
    pthread_cond_timedwait(&gangCv, &gangLock, &until);
  }
}

static CUresult runKernel(Op *o) {
  CUfunction f = o->f;
  if (ngpus > 1 && gangOn()) {
    // Made on this device first, for its numbers (`CUfunc_st.sys`).
    if (f->k[gcur] < 0) {
      CUresult r = resolve(f);
      if (r != CUDA_SUCCESS) return r;
    }
    if (f->sys) return runGang(o);
  }
  return runKernelWith(o, NULL, NULL, 0);
}

static int onDevice(uintptr_t p) { return isDevice((CUdeviceptr)p); }

// NVGPU_LEAN_D2H_LOG=FILE: each device-to-host copy's bytes appended to FILE as they land, a record a
// copy (a line `d2h ADDRESS BYTES`, then the bytes), for the unwritten check (`fillByte`: two runs,
// two fills; a byte read back as each run's fill is one nothing wrote).
static void logD2H(uintptr_t src, const void *b, size_t n) {
  static pthread_mutex_t held = PTHREAD_MUTEX_INITIALIZER;
  static FILE *f;
  static int opened;
  pthread_mutex_lock(&held);
  if (!opened) {
    opened = 1;
    const char *path = getenv("NVGPU_LEAN_D2H_LOG");
    if (path && *path) f = fopen(path, "ab");
  }
  if (f) {
    fprintf(f, "d2h %#llx %zu\n", (unsigned long long)src, n);
    fwrite(b, 1, n, f);
    fflush(f);
  }
  pthread_mutex_unlock(&held);
}

// One contiguous run of bytes, by where each side is.
static CUresult copyBytes(uintptr_t dst, uintptr_t src, size_t n) {
  if (n == 0) return CUDA_SUCCESS;
  int dd = onDevice(dst), sd = onDevice(src);
  if (dd && sd) return devCopy(dst, src, n);
  if (dd) return devWrite(dst, (const void *)src, n);
  if (sd) {
    CUresult r = devRead((void *)dst, src, n);
    if (r == CUDA_SUCCESS) logD2H(src, (const void *)dst, n);
    return r;
  }
  memmove((void *)dst, (const void *)src, n);
  return CUDA_SUCCESS;
}

static CUresult runCopy(Op *o) {
  if (o->dpitch == o->width && o->spitch == o->width && o->dslice == o->width * o->height &&
      o->sslice == o->width * o->height)
    return copyBytes(o->dst, o->src, o->width * o->height * o->depth);
  for (size_t z = 0; z < o->depth; z++)
    for (size_t y = 0; y < o->height; y++) {
      CUresult r = copyBytes(o->dst + z * o->dslice + y * o->dpitch,
                             o->src + z * o->sslice + y * o->spitch, o->width);
      if (r != CUDA_SUCCESS) return r;
    }
  return CUDA_SUCCESS;
}

// Bytes at `p`, device or host memory (page-locked host memory is addressable, as with unified
// addressing): written from, or read into, `b`.
static CUresult anyWrite(uintptr_t p, const void *b, size_t n) {
  if (onDevice(p)) return devWrite((CUdeviceptr)p, b, n);
  memcpy((void *)p, b, n);
  return CUDA_SUCCESS;
}
static CUresult anyRead(void *b, uintptr_t p, size_t n) {
  if (onDevice(p)) return devRead(b, (CUdeviceptr)p, n);
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  memcpy(b, (const void *)p, n);
  return CUDA_SUCCESS;
}

// Rows of `width` elements of `elem` bytes, each `value`.
static CUresult runSet(Op *o) {
  size_t rowBytes = o->width * o->elem;
  if (!onDevice(o->dst)) {  // host memory
    for (size_t y = 0; y < o->height; y++)
      for (size_t i = 0; i < o->width; i++)
        memcpy((void *)(o->dst + y * o->dpitch + i * o->elem), &o->value, o->elem);
    return CUDA_SUCCESS;
  }
  uint8_t b0 = (uint8_t)o->value;
  int uniform = o->elem == 1 || (o->elem == 2 && (o->value & 0xffff) == b0 * 0x0101u) ||
                (o->elem == 4 && o->value == b0 * 0x01010101u);
  if (uniform && (o->dpitch == rowBytes || o->height == 1))
    return devSet(o->dst, b0, rowBytes * o->height);
  unsigned char *row = NULL;
  if (!uniform) {
    row = malloc(rowBytes ? rowBytes : 1);
    for (size_t i = 0; i < o->width; i++) memcpy(row + i * o->elem, &o->value, o->elem);
  }
  CUresult r = CUDA_SUCCESS;
  for (size_t y = 0; y < o->height && r == CUDA_SUCCESS; y++)
    r = uniform ? devSet(o->dst + y * o->dpitch, b0, rowBytes)
                : devWrite(o->dst + y * o->dpitch, row, rowBytes);
  free(row);
  return r;
}

static int valueMet(uint64_t v, uint64_t want, unsigned flags, int is64) {
  switch (flags & 0x3) {
    case CU_STREAM_WAIT_VALUE_GEQ:
      return is64 ? (int64_t)(v - want) >= 0 : (int32_t)((uint32_t)v - (uint32_t)want) >= 0;
    case CU_STREAM_WAIT_VALUE_EQ: return v == want;
    case CU_STREAM_WAIT_VALUE_AND: return (v & want) != 0;
    default: return (~(v | want) & (is64 ? ~0ull : 0xffffffffull)) != 0;  // NOR, at the word's width
  }
}

// One stream memory operation: a write, or a wait until the word meets the condition (re-read
// whenever work finishes, and of memory the host maps, managed or mapped page-locked, every
// millisecond too: a host thread's store meets it without any work, and the host's bytes are the
// word's newest between launches); flushes and barriers have nothing to do, every write being
// visible at once.
static CUresult runMemOp(const CUstreamBatchMemOpParams *p) {
  switch (p->operation) {
    case CU_STREAM_MEM_OP_WRITE_VALUE_32:
    case CU_STREAM_MEM_OP_WRITE_VALUE_64: {
      const int is64 = p->operation == CU_STREAM_MEM_OP_WRITE_VALUE_64;
      uint64_t v = is64 ? p->writeValue.value64 : p->writeValue.value;
      return anyWrite(p->writeValue.address, &v, is64 ? 8 : 4);
    }
    case CU_STREAM_MEM_OP_WAIT_VALUE_32:
    case CU_STREAM_MEM_OP_WAIT_VALUE_64: {
      const int is64 = p->operation == CU_STREAM_MEM_OP_WAIT_VALUE_64;
      const uint64_t want = is64 ? p->waitValue.value64 : p->waitValue.value;
      const size_t n = is64 ? 8 : 4;
      pthread_mutex_lock(&lock);
      const uint8_t *host = managedHost(p->waitValue.address, n);
      pthread_mutex_unlock(&lock);
      for (;;) {
        pthread_mutex_lock(&workLock);
        uint64_t seen = epoch;
        pthread_mutex_unlock(&workLock);
        uint64_t v = 0;
        if (host) {
          __atomic_thread_fence(__ATOMIC_ACQUIRE);
          memcpy(&v, host, n);
        } else {
          CUresult r = anyRead(&v, p->waitValue.address, n);
          if (r != CUDA_SUCCESS) return r;
        }
        if (valueMet(v, want, p->waitValue.flags, is64)) return CUDA_SUCCESS;
        pthread_mutex_lock(&workLock);
        if (host) {
          struct timespec until;
          clock_gettime(CLOCK_REALTIME, &until);
          until.tv_nsec += 1000000;
          if (until.tv_nsec >= 1000000000) { until.tv_sec++; until.tv_nsec -= 1000000000; }
          if (epoch == seen && !sticky) pthread_cond_timedwait(&workCv, &workLock, &until);
        } else
          while (epoch == seen && !sticky) pthread_cond_wait(&workCv, &workLock);
        CUresult failed = sticky;
        pthread_mutex_unlock(&workLock);
        if (failed) return failed;
      }
    }
    default: return CUDA_SUCCESS;
  }
}

static CUresult runOpKind(Op *o);
static void profCopy(const Op *o, uint32_t corr, uint64_t began);

// NVGPU_LEAN_OPS=1: each operation as its stream's worker starts it, in the order the workers do: its kind, stream
// and device, a kernel's name and its parameter block's first words, a copy's or set's addresses and bytes, an
// event's recording number. Which work ran before which across streams, for an order a program's events should
// have kept (a result one stream's work overwrote).
static void opLog(const Op *o) {
  static int on = -1;
  if (on < 0) on = getenv("NVGPU_LEAN_OPS") && strcmp(getenv("NVGPU_LEAN_OPS"), "0") != 0;
  if (!on) return;
  char what[400] = "";
  switch (o->kind) {
    case OP_KERNEL: {
      int at = snprintf(what, sizeof what, "kernel %s grid %u params", o->f->name, o->grid[0] * o->grid[1] * o->grid[2]);
      for (uint32_t i = 0; i + 8 <= o->paramBytes && i < 48 && at > 0 && at < (int)sizeof what; i += 8) {
        uint64_t w;
        memcpy(&w, o->params + i, 8);
        at += snprintf(what + at, sizeof what - at, " %#llx", (unsigned long long)w);
      }
      break;
    }
    case OP_COPY:
      snprintf(what, sizeof what, "copy %#llx <- %#llx, %zu bytes", (unsigned long long)o->dst, (unsigned long long)o->src,
               o->width * o->height * o->depth);
      break;
    case OP_SET:
      snprintf(what, sizeof what, "set %#llx, %zu bytes of %#x", (unsigned long long)o->dst, o->width * o->height * o->elem,
               o->value);
      break;
    case OP_RECORD: snprintf(what, sizeof what, "record %p #%llu", (void *)o->ev, (unsigned long long)o->seq); break;
    case OP_WAIT: snprintf(what, sizeof what, "wait %p #%llu", (void *)o->ev, (unsigned long long)o->seq); break;
    case OP_GRAPH: snprintf(what, sizeof what, "graph launch"); break;
    case OP_FREE: snprintf(what, sizeof what, "free %#llx", (unsigned long long)o->dst); break;
    default: snprintf(what, sizeof what, "kind %d", (int)o->kind); break;
  }
  fprintf(stderr, "nvgpu-lean: op stream %p t%lx d%d: %s\n", (void *)o->stream, (unsigned long)pthread_self() & 0xffffff, gcur,
          what);
}

// An operation run; a traced copy or set reported (profiler.h) once it has.
static CUresult runOp(Op *o) {
  opLog(o);
  const uint32_t corr = o->kind == OP_COPY || o->kind == OP_SET ? (o->corr ? o->corr : profExecCorr) : 0;
  const uint64_t began = corr ? nvgpuProfNow() : 0;
  const CUresult r = runOpKind(o);
  if (corr && r == CUDA_SUCCESS) profCopy(o, corr, began);
  return r;
}

static CUresult runOpKind(Op *o) {
  switch (o->kind) {
    case OP_KERNEL: return runKernel(o);
    case OP_COPY: return runCopy(o);
    case OP_SET: return runSet(o);
    case OP_HOST: o->fn(o->user); return CUDA_SUCCESS;
    case OP_CALLBACK: o->cb(o->stream, sticky, o->user); return CUDA_SUCCESS;
    case OP_RECORD: {
      uint64_t c = devCycles(), mhz = devMhz();
      pthread_mutex_lock(&workLock);
      eventMark(o->ev, o->seq, c, mhz);
      pthread_mutex_unlock(&workLock);
      return CUDA_SUCCESS;
    }
    case OP_WAIT: {
      // A failed device runs no more work, so the recording may never run: the failure ends the
      // wait.
      pthread_mutex_lock(&workLock);
      while (!eventDone(o->ev, o->seq) && !sticky) pthread_cond_wait(&workCv, &workLock);
      CUresult r = sticky;
      pthread_mutex_unlock(&workLock);
      return r;
    }
    case OP_FREE: return freeRange(o->dst, 0);
    case OP_GRAPH: return runExec(o);
    case OP_MEMOPS:
      for (unsigned i = 0; i < o->nmemops; i++) {
        CUresult r = runMemOp(&o->memops[i]);
        if (r != CUDA_SUCCESS) return r;
      }
      return CUDA_SUCCESS;
    case OP_NOP: return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

static void profCopy(const Op *o, uint32_t corr, uint64_t began) {
  const NvgpuProfHooks *h = __atomic_load_n(&profHooks, __ATOMIC_ACQUIRE);
  if (!h || !h->copy) return;
  const int set = o->kind == OP_SET;
  NvgpuProfCopy c = {.correlation = corr, .stream = o->corr ? o->profStream : profExecStream, .value = o->value,
                     .device = gcur, .set = set, .srcDevice = !set && onDevice(o->src), .dstDevice = onDevice(o->dst),
                     .srcPinned = !set && pinned((void *)o->src) != 0, .dstPinned = pinned((void *)o->dst) != 0,
                     .bytes = set ? (uint64_t)o->width * o->elem * o->height : (uint64_t)o->width * o->height * o->depth,
                     .issued = o->corr ? o->issued : profExecIssued, .began = began, .ended = nvgpuProfNow()};
  h->copy(&c);
}

// The stall report's clock (workLock held): operations queued or running (`busyOps`), and when the work last moved
// (`workSince`): an operation finished, or work arrived with none before it.
static uint64_t busyOps;
static double workSince;
static double wallNow(void);
static void busyAdd(int d) {
  if (d > 0 && busyOps == 0) workSince = wallNow();
  busyOps += (uint64_t)(int64_t)d;
}

// Called once when the context fails (its error made sticky): libraries whose work the failure strands (the emulated
// NCCL's collectives, whose host work a failed context skips, captured in graphs too) end it for their peers.
static void (*failureHooks[8])(CUresult);
static int nFailureHooks;
void nvgpuLeanOnFailure(void (*fn)(CUresult)) {
  pthread_mutex_lock(&workLock);
  int known = 0;
  for (int i = 0; i < nFailureHooks; i++) known |= failureHooks[i] == fn;
  if (!known && nFailureHooks < 8) failureHooks[nFailureHooks++] = fn;
  const CUresult already = sticky;
  pthread_mutex_unlock(&workLock);
  if (already) fn(already);
}
// The context's failure kept (the lock held): 1 when this is it, its hooks then run once the lock is let go
// (`failureTell`).
static int failureKeep(CUresult r) {
  if (r == CUDA_SUCCESS || sticky) return 0;
  sticky = r;
  return 1;
}
static void failureTell(CUresult r) {
  pthread_mutex_lock(&workLock);
  void (*hooks[8])(CUresult);
  const int n = nFailureHooks;
  memcpy(hooks, failureHooks, sizeof hooks);
  pthread_mutex_unlock(&workLock);
  for (int i = 0; i < n; i++) hooks[i](r);
}

// Work done: the device's failure kept, every waiter told.
static void finished(CUresult r) {
  pthread_mutex_lock(&workLock);
  const int failed = failureKeep(r);
  epoch++;
  workSince = wallNow();
  pthread_cond_broadcast(&workCv);
  pthread_mutex_unlock(&workLock);
  if (failed) failureTell(r);
}

// Dependency collection and completion state are protected by workLock.
static void dependsOn(Op *o, Completion *c) {
  if (!c || c->done) return;
  for (size_t i = 0; i < o->nbefore; i++) if (o->before[i] == c) return;
  completionRetain(c);
  o->before = realloc(o->before, sizeof *o->before * (o->nbefore + 1));
  o->before[o->nbefore++] = c;
}
static void waitBefore(Op *o) {
  for (size_t i = 0; i < o->nbefore; i++)
    while (!o->before[i]->done && !sticky) pthread_cond_wait(&workCv, &workLock);
}
// The operations running now, on a stream's worker or inline on the legacy stream's caller (workLock held): what a
// stall report names (`stallWatch`).
enum { RUNNING_MAX = 256 };
// A graph's node this thread runs now (graph.h's `runGraph`), and when it started: what a graph's report names.
static __thread const Op *graphNode;
static __thread double graphNodeSince;
static struct { const Op *o; long tid; double since; const Op *const *node; const double *nodeSince; } running[RUNNING_MAX];

static const char *opKindName(OpKind k) {
  static const char *n[] = {"kernel", "copy", "set", "host function", "callback", "event record", "event wait", "free",
                            "graph", "memory operations", "nop"};
  return (unsigned)k < sizeof n / sizeof *n ? n[k] : "?";
}

static double wallNow(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

// One operation as a stall report shows it (workLock held): its kind, its kernel, what it waits on.
static void stallOp(const Op *o) {
  fprintf(stderr, "%s", opKindName(o->kind));
  if ((o->kind == OP_KERNEL) && o->f) fprintf(stderr, " %s", o->f->name);
  if (o->kind == OP_WAIT && o->ev)
    fprintf(stderr, " for recording %llu of event %p (recorded %llu, done to %llu)", (unsigned long long)o->seq,
            (void *)o->ev, (unsigned long long)o->ev->recorded, (unsigned long long)o->ev->done);
  size_t open = 0;
  for (size_t i = 0; i < o->nbefore; i++) open += !o->before[i]->done;
  if (open) fprintf(stderr, ", %zu of the %zu operations before it not done", open, o->nbefore);
}

// NVGPU_LEAN_STALL_SECONDS (300 unless set; 0 never): no stream work completed for that long while work waits, said
// once a stall on standard error: each operation running and on which thread, each stream's head and queue, the
// device lock's holder, the gang launches waiting. A program whose threads all sat in futex waits, its harness idle,
// to a cell's deadline (Dew's h100x2, b200x2 and a100-80x2 cells) otherwise left no word of what waited on what.
static void *stallWatch(void *arg) {
  (void)arg;
  const char *v = getenv("NVGPU_LEAN_STALL_SECONDS");
  const double limit = v ? atof(v) : 300;
  if (limit <= 0) return NULL;
  double toldFor = -1;
  for (;;) {
    sleep(limit < 60 ? 1 : 15);
    pthread_mutex_lock(&workLock);
    const double now = wallNow();
    // Since the work last moved (`busyAdd`, `finished`, `runSubmitted`): idle time before it counts for nothing.
    const double since = workSince;
    int report = 0;
    if (busyOps > 0 && now - since >= limit && toldFor != since) {
      report = 1;
      toldFor = since;
      fprintf(stderr, "nvgpu-lean: no stream operation has finished in %.0f s; what is waiting:\n", now - since);
      for (int i = 0; i < RUNNING_MAX; i++)
        if (running[i].o) {
          fprintf(stderr, "  thread %ld runs (%.0f s) ", running[i].tid, now - running[i].since);
          stallOp(running[i].o);
          const Op *node = running[i].node ? *running[i].node : NULL;
          if (node) {
            fprintf(stderr, ", at its node (%.0f s) ", now - *running[i].nodeSince);
            stallOp(node);
          }
          fprintf(stderr, "\n");
        }
      for (struct CUstream_st *s = streams; s; s = s->nextStream) {
        if (!s->head) continue;
        size_t n = 0;
        for (Op *o = s->head; o; o = o->next) n++;
        fprintf(stderr, "  stream %llu (device %d): %zu queued, at its head%s ", s->id, s->gpu, n,
                s->running ? " (running)" : "");
        stallOp(s->head);
        fprintf(stderr, "\n");
      }
      fprintf(stderr, "  the device lock held by thread %d\n", lock.__data.__owner);
    }
    pthread_mutex_unlock(&workLock);
    if (report) {
      // The gang launches waiting, copied under the gang lock (a slot lives on its launch's stack, published and
      // retired under that lock), printed after it.
      char names[MAX_GPUS][160];
      int any[MAX_GPUS] = {0};
      pthread_mutex_lock(&gangLock);
      for (int d = 0; d < ngpus && d < MAX_GPUS; d++)
        if (gangSlots[d] && !gangSlots[d]->taken) {
          snprintf(names[d], sizeof names[d], "%s", gangSlots[d]->o->f->name);
          any[d] = 1;
        }
      pthread_mutex_unlock(&gangLock);
      for (int d = 0; d < ngpus && d < MAX_GPUS; d++)
        if (any[d]) fprintf(stderr, "  device %d: a gang launch of %s waits for its peers\n", d, names[d]);
      fflush(stderr);
    }
  }
  return NULL;
}

static void stallWatchStart(void) {
  pthread_t t;
  if (pthread_create(&t, NULL, stallWatch, NULL) == 0) pthread_detach(t);
}

static CUresult runSubmitted(Op *o) {
  static pthread_once_t watch = PTHREAD_ONCE_INIT;
  pthread_once(&watch, stallWatchStart);
  pthread_mutex_lock(&workLock);
  int slot = -1;
  for (int i = 0; i < RUNNING_MAX && slot < 0; i++)
    if (!running[i].o) slot = i;
  if (slot >= 0)
    running[slot].o = o, running[slot].tid = (long)syscall(SYS_gettid), running[slot].since = wallNow(),
    running[slot].node = &graphNode, running[slot].nodeSince = &graphNodeSince;
  waitBefore(o);
  CUresult r = sticky;
  pthread_mutex_unlock(&workLock);
  int was = gcur;
  gcur = o->gpu;
  if (!r || o->kind == OP_CALLBACK) r = runOp(o);
  gcur = was;
  if (o->graph) { graphFree(o->graph); o->graph = NULL; }
  if (o->exec) { execRelease(o->exec); o->exec = NULL; }
  pthread_mutex_lock(&workLock);
  if (slot >= 0) running[slot].o = NULL;
  const int failed = failureKeep(r);
  o->completion->done = 1;
  if (o->profCounted) profPending--;
  epoch++;
  workSince = wallNow();
  pthread_cond_broadcast(&workCv);
  pthread_mutex_unlock(&workLock);
  if (failed) failureTell(r);
  return r;
}

static void *streamThread(void *arg) {
  struct CUstream_st *s = arg;
  pthread_mutex_lock(&workLock);
  for (;;) {
    while (!s->head && !s->dying) pthread_cond_wait(&workCv, &workLock);
    if (!s->head) break;
    Op *o = s->head;
    s->running = 1;
    pthread_mutex_unlock(&workLock);
    runSubmitted(o);
    pthread_mutex_lock(&workLock);
    s->head = o->next;
    if (!s->head) s->tail = NULL;
    s->running = 0;
    busyAdd(-1);
    pthread_cond_broadcast(&workCv);
    pthread_mutex_unlock(&workLock);
    opFree(o);
    pthread_mutex_lock(&workLock);
  }
  for (struct CUstream_st **q = &streams; *q; q = &(*q)->nextStream)
    if (*q == s) {
      *q = s->nextStream;
      break;
    }
  pthread_cond_broadcast(&workCv);
  pthread_mutex_unlock(&workLock);
  completionRelease(s->last);
  free(s->deps);
  free(s);
  return NULL;
}

// Capture and queue insertion share the same submission point as event publication and legacy
// ordering. A recording is never visible before its stream's dependency token is published.
static CUresult submit(CUstream s, Op *o) {
  pthread_mutex_lock(&workLock);
  if (!isLegacy(s) && s->capture) {
    CUresult r = captureOp(s, o);
    pthread_mutex_unlock(&workLock);
    return r;
  }
  if (!isLegacy(s) && s->dying) {
    pthread_mutex_unlock(&workLock);
    opFree(o);
    return CUDA_ERROR_INVALID_HANDLE;
  }
  // Admitted or refused under the lock that a failure's error (`sticky`) is set under: an error returned means
  // nothing queued (a caller frees what it passed: a callback's data), as the driver refuses work once its context
  // has failed.
  if (sticky) {
    const CUresult r = sticky;
    pthread_mutex_unlock(&workLock);
    opFree(o);
    return r;
  }
  o->completion = completionNew();
  o->gpu = isLegacy(s) ? gcur : s->gpu;
  if (o->corr) {
    o->profStream = nvgpu_profiler_stream(s);
    o->profCounted = 1;
    profPending++;
  }
  if (isLegacy(s)) {
    dependsOn(o, legacyLast);
    for (CUstream t = streams; t; t = t->nextStream)
      if (!(t->flags & CU_STREAM_NON_BLOCKING)) dependsOn(o, t->last);
    completionReplace(&legacyLast, o->completion);
  } else {
    if (!(s->flags & CU_STREAM_NON_BLOCKING)) dependsOn(o, legacyLast);
    completionReplace(&s->last, o->completion);
  }
  if (o->kind == OP_RECORD) o->seq = ++o->ev->recorded;
  if (o->kind == OP_WAIT) o->seq = o->ev->recorded;
  if (o->kind == OP_GRAPH) armLaunch(o);
  if (isLegacy(s)) {
    busyAdd(1);
    pthread_mutex_unlock(&workLock);
    CUresult r = runSubmitted(o);
    pthread_mutex_lock(&workLock);
    busyAdd(-1);
    pthread_mutex_unlock(&workLock);
    opFree(o);
    return r;
  }
  o->next = NULL;
  if (s->tail) s->tail->next = o;
  else s->head = o;
  s->tail = o;
  busyAdd(1);
  if (!s->started) {
    s->started = 1;
    pthread_create(&s->thread, NULL, streamThread, s);
    pthread_detach(s->thread);
  }
  pthread_cond_broadcast(&workCv);
  pthread_mutex_unlock(&workLock);
  return CUDA_SUCCESS;
}

static CUresult synchronize(CUstream s, int context) {
  Op *wait = newOp(OP_NOP);
  pthread_mutex_lock(&workLock);
  if (context || isLegacy(s)) {
    dependsOn(wait, legacyLast);
    for (CUstream t = streams; t; t = t->nextStream)
      if (context || !(t->flags & CU_STREAM_NON_BLOCKING)) dependsOn(wait, t->last);
  } else dependsOn(wait, s->last);
  waitBefore(wait);
  pthread_mutex_unlock(&workLock);
  opFree(wait);
  // Accelerated launches are pipelined (accel.h's `accelServe`): their answers read here, so a run that
  // failed on the host's GPU fails the synchronize after it, as an asynchronous error does.
  if (!accelFlushed()) finished(CUDA_ERROR_LAUNCH_FAILED);
  pthread_mutex_lock(&workLock);
  CUresult r = sticky;
  pthread_mutex_unlock(&workLock);
  return r;
}
static CUresult streamSync(CUstream s) { return synchronize(s, 0); }

// ---- Streams ----

CUresult CUDAAPI cuStreamCreate(CUstream *out, unsigned int flags) {
  NEED_INIT();
  struct CUstream_st *s = calloc(1, sizeof *s);
  s->flags = flags;
  s->gpu = gcur;
  pthread_mutex_lock(&workLock);
  s->id = streamIds++;
  s->nextStream = streams;
  streams = s;
  pthread_mutex_unlock(&workLock);
  *out = s;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamCreateWithPriority(CUstream *s, unsigned int f, int p) {
  CUresult r = cuStreamCreate(s, f);
  if (r == CUDA_SUCCESS) (*s)->priority = p;
  return r;
}
CUresult CUDAAPI cuStreamGetPriority(CUstream s, int *p) {
  *p = isLegacy(s) ? 0 : s->priority;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamGetFlags(CUstream s, unsigned int *f) {
  *f = isLegacy(s) ? 0 : s->flags;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamGetId(CUstream s, unsigned long long *id) {
  *id = isLegacy(s) ? (s == CU_STREAM_PER_THREAD ? 1 : 0) : s->id;
  return CUDA_SUCCESS;
}
static int streamGpu(CUstream s) { return isLegacy(s) ? gcur : s->gpu; }
CUresult CUDAAPI cuStreamGetCtx(CUstream s, CUcontext *c) {
  *c = &gpus[streamGpu(s)].primary;
  return CUDA_SUCCESS;
}
// Green contexts (partitions of a device's SMs) are not modelled: no stream belongs to one.
CUresult CUDAAPI cuStreamGetGreenCtx(CUstream s, CUgreenCtx *g) {
  (void)s;
  *g = NULL;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamGetCtx_v2(CUstream s, CUcontext *c, CUgreenCtx *g) {
  if (c) *c = &gpus[streamGpu(s)].primary;
  if (g) *g = NULL;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamGetDevice(CUstream s, CUdevice *d) {
  *d = streamGpu(s);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamDestroy(CUstream s) {
  if (isLegacy(s)) return CUDA_ERROR_INVALID_HANDLE;
  pthread_mutex_lock(&workLock);
  int started = s->started;
  s->dying = 1;
  // Its thread drains its work, leaves `streams` and frees it; a stream never used leaves here.
  if (!started)
    for (struct CUstream_st **q = &streams; *q; q = &(*q)->nextStream)
      if (*q == s) {
        *q = s->nextStream;
        break;
      }
  pthread_cond_broadcast(&workCv);
  pthread_mutex_unlock(&workLock);
  if (!started) {
    free(s->deps);
    free(s);
  }
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamSynchronize(CUstream s) {
  if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return streamSync(s);
}
CUresult CUDAAPI cuStreamQuery(CUstream s) {
  if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
  pthread_mutex_lock(&workLock);
  int busy = 0;
  if (isLegacy(s)) {
    busy = legacyLast && !legacyLast->done;
    for (struct CUstream_st *t = streams; t; t = t->nextStream)
      if (t->last && !t->last->done && !(t->flags & CU_STREAM_NON_BLOCKING)) busy = 1;
  } else
    busy = s->last && !s->last->done;
  CUresult r = sticky ? sticky : busy ? CUDA_ERROR_NOT_READY : CUDA_SUCCESS;
  pthread_mutex_unlock(&workLock);
  return r;
}
CUresult CUDAAPI cuCtxSynchronize(void) {
  if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return synchronize(NULL, 1);
}
CUresult CUDAAPI cuCtxSynchronize_v2(CUcontext c) {
  (void)c;
  return cuCtxSynchronize();
}
CUresult CUDAAPI cuStreamWaitEvent(CUstream s, CUevent e, unsigned int f) {
  NEED_INIT();
  pthread_mutex_lock(&workLock);
  // A wait on an event recorded in a capture still running joins this stream to it (graph.h).
  if (!(f & CU_EVENT_WAIT_EXTERNAL) && e->capture && !isLegacy(s) && !s->capture) {
    struct CUstream_st *origin = NULL;
    for (struct CUstream_st *t = streams; t && !origin; t = t->nextStream)
      if (t->capture == e->capture && t->captureId == e->captureId) origin = t;
    if (origin) {
      s->capture = e->capture;
      s->captureMode = origin->captureMode;
      s->captureId = origin->captureId;
      s->captureOrigin = origin->captureOrigin;
      s->ndeps = 0;
    } else
      e->capture = NULL;  // its capture has ended
  }
  uint64_t seq = e->recorded;
  int capturing = !isLegacy(s) && s->capture;
  if (seq == 0 && !capturing) {
    pthread_mutex_unlock(&workLock);
    return CUDA_SUCCESS;
  }
  eventRetain(e);
  pthread_mutex_unlock(&workLock);
  Op *o = newOp(OP_WAIT);
  o->ev = e;
  o->seq = seq;
  o->flags = f;
  return submit(s, o);
}
CUresult CUDAAPI cuStreamAddCallback(CUstream s, CUstreamCallback cb, void *user, unsigned int f) {
  NEED_INIT();
  (void)f;
  Op *o = newOp(OP_CALLBACK);
  o->cb = cb;
  o->stream = s;
  o->user = user;
  return submit(s, o);
}
CUresult CUDAAPI cuLaunchHostFunc(CUstream s, CUhostFn fn, void *user) {
  NEED_INIT();
  Op *o = newOp(OP_HOST);
  o->fn = fn;
  o->user = user;
  return submit(s, o);
}
CUresult CUDAAPI cuStreamGetAttribute(CUstream s, CUstreamAttrID a, CUstreamAttrValue *v) {
  (void)s;
  memset(v, 0, sizeof *v);
  if (a == CU_LAUNCH_ATTRIBUTE_PRIORITY && !isLegacy(s)) v->priority = s->priority;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamSetAttribute(CUstream s, CUstreamAttrID a, const CUstreamAttrValue *v) {
  if (a == CU_LAUNCH_ATTRIBUTE_PRIORITY && !isLegacy(s)) s->priority = v->priority;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamCopyAttributes(CUstream dst, CUstream src) {
  if (!isLegacy(dst) && !isLegacy(src)) dst->priority = src->priority;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamAttachMemAsync(CUstream s, CUdeviceptr p, size_t n, unsigned int f) {
  (void)s; (void)p; (void)n; (void)f;
  return CUDA_SUCCESS;  // no managed memory: nothing to attach
}

// ---- Events ----

CUresult CUDAAPI cuEventCreate(CUevent *e, unsigned int flags) {
  *e = calloc(1, sizeof(struct CUevent_st));
  (*e)->flags = flags;
  (*e)->refs = 1;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventDestroy(CUevent e) {
  eventRelease(e);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventRecordWithFlags(CUevent e, CUstream s, unsigned int f) {
  NEED_INIT();
  eventRetain(e);
  Op *o = newOp(OP_RECORD);
  o->ev = e;
  o->flags = f;
  return submit(s, o);
}
CUresult CUDAAPI cuEventRecord(CUevent e, CUstream s) {
  return cuEventRecordWithFlags(e, s, 0);
}
CUresult CUDAAPI cuEventSynchronize(CUevent e) {
  pthread_mutex_lock(&workLock);
  uint64_t want = e->recorded;
  while (!eventDone(e, want) && !sticky) pthread_cond_wait(&workCv, &workLock);
  CUresult r = sticky;
  pthread_mutex_unlock(&workLock);
  return r;
}
CUresult CUDAAPI cuEventQuery(CUevent e) {
  pthread_mutex_lock(&workLock);
  CUresult r = sticky ? sticky : !eventDone(e, e->recorded) ? CUDA_ERROR_NOT_READY : CUDA_SUCCESS;
  pthread_mutex_unlock(&workLock);
  return r;
}
// Simulated time between the events: cycles at the clock the recording device ran at (timed runs;
// functional runs count issue steps, not time).
CUresult CUDAAPI cuEventElapsedTime(float *ms, CUevent a, CUevent b) {
  if ((a->flags | b->flags) & CU_EVENT_DISABLE_TIMING) return CUDA_ERROR_INVALID_HANDLE;
  pthread_mutex_lock(&workLock);
  int ready = a->recorded && b->recorded && eventDone(a, a->recorded) && eventDone(b, b->recorded) &&
              a->cyclesOf == a->recorded && b->cyclesOf == b->recorded;
  uint64_t ca = a->cycles, cb = b->cycles, mhz = b->mhz;
  pthread_mutex_unlock(&workLock);
  if (!ready) return CUDA_ERROR_NOT_READY;
  if (!mhz) return CUDA_ERROR_INVALID_VALUE;
  *ms = (float)(((double)cb - (double)ca) / (mhz * 1000.0));
  return CUDA_SUCCESS;
}

// ---- Copies ----

// Enqueue a copy; with host memory the driver does not know (pageable) on either side, the call
// returns once the copy is done, as the driver's does for pageable memory.
static CUresult enqueueCopy(CUstream s, Op *o) {
  int pageable = (!onDevice(o->dst) && !pinned((void *)o->dst)) ||
                 (!onDevice(o->src) && !pinned((void *)o->src));
  int capturing = 0;
  if (!isLegacy(s)) {
    pthread_mutex_lock(&workLock);
    capturing = s->capture != NULL;
    pthread_mutex_unlock(&workLock);
  }
  CUresult r = submit(s, o);
  if (r == CUDA_SUCCESS && pageable && !capturing) r = streamSync(s);
  return r;
}

static Op *copyOp(uintptr_t dst, uintptr_t src, size_t n) {
  Op *o = newOp(OP_COPY);
  o->dst = dst;
  o->src = src;
  o->width = o->dpitch = o->spitch = o->dslice = o->sslice = n;
  return o;
}

// Traced (profiler.h) where a profiler asks: each call's arguments as CUPTI's <name>_params lay them out.
CUresult CUDAAPI cuMemcpyHtoD(CUdeviceptr dst, const void *src, size_t n) {
  NEED_INIT();
  const struct { CUdeviceptr dst; const void *src; size_t n; } p = {dst, src, n};
  PROF_TRACED(cuMemcpyHtoD_v2, p, submit(NULL, copyOp(dst, (uintptr_t)src, n)));
}
CUresult CUDAAPI cuMemcpyDtoH(void *dst, CUdeviceptr src, size_t n) {
  NEED_INIT();
  const struct { void *dst; CUdeviceptr src; size_t n; } p = {dst, src, n};
  PROF_TRACED(cuMemcpyDtoH_v2, p, submit(NULL, copyOp((uintptr_t)dst, src, n)));
}
CUresult CUDAAPI cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  NEED_INIT();
  const struct { CUdeviceptr dst, src; size_t n; } p = {dst, src, n};
  PROF_TRACED(cuMemcpyDtoD_v2, p, submit(NULL, copyOp(dst, src, n)));
}
CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  NEED_INIT();
  const struct { CUdeviceptr dst, src; size_t n; } p = {dst, src, n};
  PROF_TRACED(cuMemcpy, p, submit(NULL, copyOp(dst, src, n)));
}
CUresult CUDAAPI cuMemcpyPeer(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n) {
  (void)dc; (void)sc;
  return cuMemcpy(dst, src, n);
}
CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr dst, const void *src, size_t n, CUstream s) {
  NEED_INIT();
  const struct { CUdeviceptr dst; const void *src; size_t n; CUstream s; } p = {dst, src, n, s};
  PROF_TRACED(cuMemcpyHtoDAsync_v2, p, enqueueCopy(s, copyOp(dst, (uintptr_t)src, n)));
}
CUresult CUDAAPI cuMemcpyDtoHAsync(void *dst, CUdeviceptr src, size_t n, CUstream s) {
  NEED_INIT();
  const struct { void *dst; CUdeviceptr src; size_t n; CUstream s; } p = {dst, src, n, s};
  PROF_TRACED(cuMemcpyDtoHAsync_v2, p, enqueueCopy(s, copyOp((uintptr_t)dst, src, n)));
}
CUresult CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  NEED_INIT();
  const struct { CUdeviceptr dst, src; size_t n; CUstream s; } p = {dst, src, n, s};
  PROF_TRACED(cuMemcpyDtoDAsync_v2, p, enqueueCopy(s, copyOp(dst, src, n)));
}
CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  NEED_INIT();
  const struct { CUdeviceptr dst, src; size_t n; CUstream s; } p = {dst, src, n, s};
  PROF_TRACED(cuMemcpyAsync, p, enqueueCopy(s, copyOp(dst, src, n)));
}
CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc,
                                   size_t n, CUstream s) {
  (void)dc; (void)sc;
  return cuMemcpyAsync(dst, src, n, s);
}

// A side of a 2D/3D copy: its address, and a CUDA array's own pitch and rows a slice (`tex.h`).
static int sideOf(CUmemorytype t, const void *host, CUdeviceptr d, CUarray a, uintptr_t *out, size_t *pitch,
                  size_t *rows) {
  switch (t) {
    case CU_MEMORYTYPE_HOST: *out = (uintptr_t)host; return 1;
    case CU_MEMORYTYPE_DEVICE: *out = d; return 1;
    case CU_MEMORYTYPE_UNIFIED: *out = d; return 1;
    case CU_MEMORYTYPE_ARRAY:
      if (!a) return 0;
      *out = a->base;
      *pitch = a->pitch;
      *rows = arrayRows(a);
      return 1;
    default: return 0;
  }
}

// The copy a `CUDA_MEMCPY3D` describes, or NULL when a side is not one. Copies and graph copy nodes
// both take theirs from here.
static Op *copy3DOp(const CUDA_MEMCPY3D *c) {
  uintptr_t dst, src;
  size_t sp = c->srcPitch ? c->srcPitch : c->WidthInBytes, dp = c->dstPitch ? c->dstPitch : c->WidthInBytes;
  size_t sh = c->srcHeight ? c->srcHeight : c->Height, dh = c->dstHeight ? c->dstHeight : c->Height;
  if (!sideOf(c->dstMemoryType, c->dstHost, c->dstDevice, c->dstArray, &dst, &dp, &dh) ||
      !sideOf(c->srcMemoryType, c->srcHost, c->srcDevice, c->srcArray, &src, &sp, &sh))
    return NULL;
  Op *o = newOp(OP_COPY);
  o->src = src + c->srcZ * sp * sh + c->srcY * sp + c->srcXInBytes;
  o->dst = dst + c->dstZ * dp * dh + c->dstY * dp + c->dstXInBytes;
  o->width = c->WidthInBytes;
  o->height = c->Height ? c->Height : 1;
  o->depth = c->Depth ? c->Depth : 1;
  o->spitch = sp;
  o->dpitch = dp;
  o->sslice = sp * sh;
  o->dslice = dp * dh;
  return o;
}

static CUresult copy3D(const CUDA_MEMCPY3D *c, CUstream s, int async) {
  NEED_INIT();
  Op *o = copy3DOp(c);
  if (!o) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return async ? enqueueCopy(s, o) : submit(NULL, o);
}

static void widen(const CUDA_MEMCPY2D *c, CUDA_MEMCPY3D *d) {
  memset(d, 0, sizeof *d);
  d->srcXInBytes = c->srcXInBytes;
  d->srcY = c->srcY;
  d->srcMemoryType = c->srcMemoryType;
  d->srcHost = c->srcHost;
  d->srcDevice = c->srcDevice;
  d->srcArray = c->srcArray;
  d->srcPitch = c->srcPitch;
  d->dstXInBytes = c->dstXInBytes;
  d->dstY = c->dstY;
  d->dstMemoryType = c->dstMemoryType;
  d->dstHost = c->dstHost;
  d->dstDevice = c->dstDevice;
  d->dstArray = c->dstArray;
  d->dstPitch = c->dstPitch;
  d->WidthInBytes = c->WidthInBytes;
  d->Height = c->Height;
  d->Depth = 1;
}

CUresult CUDAAPI cuMemcpy2D(const CUDA_MEMCPY2D *c) {
  CUDA_MEMCPY3D d;
  widen(c, &d);
  return copy3D(&d, NULL, 0);
}
CUresult CUDAAPI cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *c) { return cuMemcpy2D(c); }
CUresult CUDAAPI cuMemcpy2DAsync(const CUDA_MEMCPY2D *c, CUstream s) {
  CUDA_MEMCPY3D d;
  widen(c, &d);
  return copy3D(&d, s, 1);
}
CUresult CUDAAPI cuMemcpy3D(const CUDA_MEMCPY3D *c) { return copy3D(c, NULL, 0); }
CUresult CUDAAPI cuMemcpy3DAsync(const CUDA_MEMCPY3D *c, CUstream s) { return copy3D(c, s, 1); }

// ---- Sets ----

static CUresult enqueueSet(CUstream s, CUdeviceptr dst, uint32_t v, unsigned elem, size_t width,
                           size_t height, size_t pitch) {
  NEED_INIT();
  Op *o = newOp(OP_SET);
  o->dst = dst;
  o->value = v;
  o->elem = elem;
  o->width = width;
  o->height = height;
  o->dpitch = pitch ? pitch : width * elem;
  return submit(s, o);
}

// A set's traced call, `T` its value's type (CUPTI's cuMemsetD<bits>[Async]_params).
#define SET_TRACED(name, T, s, elem)                                                                   \
  do {                                                                                                 \
    const struct { CUdeviceptr d; T v; size_t n; CUstream s_; } p = {d, v, n, s};                       \
    PROF_TRACED(name, p, enqueueSet(s, d, v, elem, n, 1, 0));                                          \
  } while (0)
CUresult CUDAAPI cuMemsetD8(CUdeviceptr d, unsigned char v, size_t n) { SET_TRACED(cuMemsetD8_v2, unsigned char, NULL, 1); }
CUresult CUDAAPI cuMemsetD16(CUdeviceptr d, unsigned short v, size_t n) { SET_TRACED(cuMemsetD16_v2, unsigned short, NULL, 2); }
CUresult CUDAAPI cuMemsetD32(CUdeviceptr d, unsigned int v, size_t n) { SET_TRACED(cuMemsetD32_v2, unsigned int, NULL, 4); }
CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream s) { SET_TRACED(cuMemsetD8Async, unsigned char, s, 1); }
CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr d, unsigned short v, size_t n, CUstream s) { SET_TRACED(cuMemsetD16Async, unsigned short, s, 2); }
CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr d, unsigned int v, size_t n, CUstream s) { SET_TRACED(cuMemsetD32Async, unsigned int, s, 4); }
CUresult CUDAAPI cuMemsetD2D8(CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h) { return enqueueSet(NULL, d, v, 1, w, h, p); }
CUresult CUDAAPI cuMemsetD2D16(CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h) { return enqueueSet(NULL, d, v, 2, w, h, p); }
CUresult CUDAAPI cuMemsetD2D32(CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h) { return enqueueSet(NULL, d, v, 4, w, h, p); }
CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h, CUstream s) { return enqueueSet(s, d, v, 1, w, h, p); }
CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h, CUstream s) { return enqueueSet(s, d, v, 2, w, h, p); }
CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h, CUstream s) { return enqueueSet(s, d, v, 4, w, h, p); }

// ---- Stream-ordered allocation: memory is taken at once (its address is the program's from the
// call), and given back in stream order ----

CUresult CUDAAPI cuMemAllocAsync(CUdeviceptr *p, size_t n, CUstream s) {
  NEED_INIT();
  pthread_mutex_lock(&workLock);
  int capturing = !isLegacy(s) && s->capture;
  CUresult r = capturing ? captureAlloc(s, p, n) : CUDA_SUCCESS;
  pthread_mutex_unlock(&workLock);
  if (capturing) return r;
  r = allocRange(p, n, ALLOC_ALIGN, 0);
  return r == CUDA_SUCCESS ? filled(r, *p, n) : r;
}
CUresult CUDAAPI cuMemAllocFromPoolAsync(CUdeviceptr *p, size_t n, CUmemoryPool pool, CUstream s) {
  (void)pool;
  return cuMemAllocAsync(p, n, s);
}
CUresult CUDAAPI cuMemFreeAsync(CUdeviceptr p, CUstream s) {
  NEED_INIT();
  Op *o = newOp(OP_FREE);
  o->dst = p;
  return submit(s, o);
}

// ---- Stream memory operations ----

// Stream memory operations as one piece of work (a graph's batch node).
static Op *memOpsOp(const CUstreamBatchMemOpParams *ps, unsigned n) {
  Op *o = newOp(OP_MEMOPS);
  o->memops = malloc(sizeof *o->memops * (n ? n : 1));
  memcpy(o->memops, ps, sizeof *o->memops * n);
  o->nmemops = n;
  return o;
}
static CUresult memOps(CUstream s, const CUstreamBatchMemOpParams *ps, unsigned n) {
  NEED_INIT();
  return submit(s, memOpsOp(ps, n));
}
static CUresult valueOp(CUstream s, CUstreamBatchMemOpType k, CUdeviceptr addr, uint64_t v, unsigned flags) {
  CUstreamBatchMemOpParams p;
  memset(&p, 0, sizeof p);
  p.operation = k;
  if (k == CU_STREAM_MEM_OP_WRITE_VALUE_32 || k == CU_STREAM_MEM_OP_WRITE_VALUE_64) {
    p.writeValue.address = addr;
    p.writeValue.value64 = v;
    p.writeValue.flags = flags;
  } else {
    p.waitValue.address = addr;
    p.waitValue.value64 = v;
    p.waitValue.flags = flags;
  }
  return memOps(s, &p, 1);
}
CUresult CUDAAPI cuStreamWriteValue32(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return valueOp(s, CU_STREAM_MEM_OP_WRITE_VALUE_32, a, v, f); }
CUresult CUDAAPI cuStreamWriteValue64(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return valueOp(s, CU_STREAM_MEM_OP_WRITE_VALUE_64, a, v, f); }
CUresult CUDAAPI cuStreamWaitValue32(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return valueOp(s, CU_STREAM_MEM_OP_WAIT_VALUE_32, a, v, f); }
CUresult CUDAAPI cuStreamWaitValue64(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return valueOp(s, CU_STREAM_MEM_OP_WAIT_VALUE_64, a, v, f); }
CUresult CUDAAPI cuStreamBatchMemOp(CUstream s, unsigned int n, CUstreamBatchMemOpParams *ps, unsigned int f) {
  (void)f;
  return n ? memOps(s, ps, n) : CUDA_SUCCESS;
}

// ---- Launches ----

// The launch's work, its parameter block laid out as the kernel's ELF says, from `args` (one
// pointer per parameter) or `extra` (a packed buffer).
static CUresult kernelOp(Op **out, CUfunction f, const unsigned grid[3], const unsigned block[3],
                         const unsigned cluster[3], unsigned smem, void **args, void **extra) {
  if (!f) return CUDA_ERROR_INVALID_HANDLE;
  CUresult r = resolve(f);
  if (r != CUDA_SUCCESS) return r;
  unsigned threads = block[0] * block[1] * block[2];
  if (!grid[0] || !grid[1] || !grid[2] || !threads) return CUDA_ERROR_INVALID_VALUE;
  if ((int)threads > maxThreadsOf(f)) {
    note("%s: %u threads per block, more than its %d", f->name, threads, maxThreadsOf(f));
    return CUDA_ERROR_INVALID_VALUE;
  }
  int dynMax = f->maxDynShared >= 0 ? f->maxDynShared : 48 * 1024 - f->shared;
  if ((int)smem > dynMax) {
    note("%s: %u bytes of dynamic shared memory, more than its %d", f->name, smem, dynMax);
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (int i = 0; i < 3; i++)
    if (cluster[i] && grid[i] % cluster[i]) {
      note("%s: grid not a whole number of clusters", f->name);
      return CUDA_ERROR_INVALID_CLUSTER_SIZE;
    }
  // A parameter the kernel's parameter block does not hold is a layout the device misread: refused,
  // not launched with the parameter left as zeros.
  for (uint32_t i = 0; args && i < f->nparams; i++)
    if (f->poff[i] + f->psize[i] > f->paramBytes) {
      note("%s: parameter %u (%u bytes at offset %u) outside its %u-byte parameter block", f->name, i,
           f->psize[i], f->poff[i], f->paramBytes);
      return CUDA_ERROR_INVALID_VALUE;
    }
  Op *o = newOp(OP_KERNEL);
  o->f = f;
  memcpy(o->grid, grid, sizeof o->grid);
  memcpy(o->block, block, sizeof o->block);
  for (int i = 0; i < 3; i++) o->cluster[i] = cluster[i] ? cluster[i] : 1;
  o->smem = smem;
  o->paramBytes = f->paramBytes;
  o->params = calloc(1, f->paramBytes ? f->paramBytes : 1);
  if (args) {
    for (uint32_t i = 0; i < f->nparams; i++) memcpy(o->params + f->poff[i], args[i], f->psize[i]);
  } else if (extra) {
    void *buf = NULL;
    size_t sz = 0;
    for (int i = 0; extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
      if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) buf = extra[i + 1];
      if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) sz = *(size_t *)extra[i + 1];
    }
    if (buf) memcpy(o->params, buf, sz < f->paramBytes ? sz : f->paramBytes);
  }
  *out = o;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                unsigned by, unsigned bz, unsigned smem, CUstream s, void **args,
                                void **extra) {
  NEED_INIT();
  const struct { CUfunction f; unsigned gx, gy, gz, bx, by, bz, smem; CUstream s; void **args, **extra; } p = {
      f, gx, gy, gz, bx, by, bz, smem, s, args, extra};
  NvgpuProfCall call;
  const NvgpuProfHooks *h = profEnter(&call, NVGPU_PROF_cuLaunchKernel, "cuLaunchKernel", &p, f ? f->name : NULL);
  unsigned g[3] = {gx, gy, gz}, b[3] = {bx, by, bz}, c[3] = {0, 0, 0};
  Op *o;
  CUresult r = kernelOp(&o, f, g, b, c, smem, args, extra);
  return profExit(h, &call, r == CUDA_SUCCESS ? submit(s, o) : r);
}

CUresult CUDAAPI cuLaunchCooperativeKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                                           unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                           CUstream s, void **args) {
  NEED_INIT();
  const struct { CUfunction f; unsigned gx, gy, gz, bx, by, bz, smem; CUstream s; void **args; } p = {
      f, gx, gy, gz, bx, by, bz, smem, s, args};
  NvgpuProfCall call;
  const NvgpuProfHooks *h =
      profEnter(&call, NVGPU_PROF_cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel", &p, f ? f->name : NULL);
  return profExit(h, &call, cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, s, args, NULL));
}

// A launch with attributes: the cluster shape; events recorded when the kernel is done (the
// programmatic event and the launch-completion event: the kernel's blocks have all started and
// finished by then); programmatic stream serialization (PDL), under which the launch's gap before its
// first CTA overlaps the kernel before it, so a timed device's clock leaves it out. The other
// scheduling hints (priority, memory synchronization domains, access policy) change no result of a
// run that executes work in order.
static CUresult launchKernelEx(const CUlaunchConfig *c, CUfunction f, void **args, void **extra);
CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig *c, CUfunction f, void **args, void **extra) {
  NEED_INIT();
  const struct { const CUlaunchConfig *c; CUfunction f; void **args, **extra; } p = {c, f, args, extra};
  NvgpuProfCall call;
  const NvgpuProfHooks *h = profEnter(&call, NVGPU_PROF_cuLaunchKernelEx, "cuLaunchKernelEx", &p, f ? f->name : NULL);
  return profExit(h, &call, launchKernelEx(c, f, args, extra));
}
static CUresult launchKernelEx(const CUlaunchConfig *c, CUfunction f, void **args, void **extra) {
  unsigned g[3] = {c->gridDimX, c->gridDimY, c->gridDimZ};
  unsigned b[3] = {c->blockDimX, c->blockDimY, c->blockDimZ};
  unsigned cl[3] = {0, 0, 0};
  CUevent after[2] = {NULL, NULL};
  int programmatic = 0;
  for (unsigned i = 0; i < c->numAttrs; i++) {
    const CUlaunchAttribute *a = &c->attrs[i];
    switch (a->id) {
      case CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION:
        cl[0] = a->value.clusterDim.x;
        cl[1] = a->value.clusterDim.y;
        cl[2] = a->value.clusterDim.z;
        break;
      case CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT: after[0] = a->value.programmaticEvent.event; break;
      case CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION:
        programmatic = a->value.programmaticStreamSerializationAllowed != 0;
        break;
#if CUDA_VERSION >= 12030
      case CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT: after[1] = a->value.launchCompletionEvent.event; break;
#endif
      default: break;
    }
  }
  Op *o;
  CUresult r = kernelOp(&o, f, g, b, cl, c->sharedMemBytes, args, extra);
  if (r != CUDA_SUCCESS) return r;
  o->programmatic = programmatic;
  r = submit(c->hStream, o);
  for (int i = 0; i < 2 && r == CUDA_SUCCESS; i++)
    if (after[i]) r = cuEventRecord(after[i], c->hStream);
  return r;
}
