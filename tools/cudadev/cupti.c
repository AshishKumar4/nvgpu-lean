// The emulated device's libcupti (libcupti.so.13 and .12; tools/cudadev/build.sh): CUPTI's callback API
// and activity API as a profiler uses them (XLA's CUPTI tracer: jax.profiler, JAX's profile-guided
// latency estimator), served from the emulated driver's profiler interface (nvgpu_profiler.h). NVIDIA's
// libcupti cannot run over the emulated driver (it reaches the driver through private export tables:
// cuptiSubscribe fails), so the bundle loads this one under its name first (python/emulated_jax.py).
//
// What it serves:
// - one subscriber's callbacks for the driver's launches (cuLaunchKernel, cuLaunchKernelEx,
//   cuLaunchCooperativeKernel) and graph launches, at their entry and exit on the calling thread, with
//   CUPTI's callback data (the call's arguments as generated_cuda_meta.h lays them out, its kernel's
//   name, its context and correlation id);
// - kernel records (CUPTI_ACTIVITY_KIND_KERNEL or CONCURRENT_KERNEL, as CUpti_ActivityKernel10, a later
//   version's added fields zero) in the client's buffers, one per traced launch's kernel and per kernel
//   node of a traced graph launch, carrying the launch call's correlation id. A kernel's duration is the
//   emulated device's: the cycles its clock advanced over the launch at the part's clock (a simulated
//   launch; an accelerated one under NVGPU_LEAN_TIMED=1); an accelerated launch the device does not time
//   lasts as long as the driver took to run it. Kernels of a device follow one another, each starting
//   at its call or at the end of the one before, whichever is later.
// Every other activity kind is accepted and records nothing (copies, sets, memory, overhead); the
// subscriber-scoped (_v2) API and the profiler (counter) APIs answer CUPTI_ERROR_NOT_SUPPORTED, which
// XLA's tracer answers by using the APIs above.
#define _GNU_SOURCE
#include <cupti_activity.h>
#include <cupti_callbacks.h>
#include <cupti_driver_cbid.h>
#include <cupti_result.h>
#include <cupti_version.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "nvgpu_profiler.h"

#define EXPORT __attribute__((visibility("default")))

// One record a slot of the client's buffer, whatever its kind: the newest kernel record a reader may
// know (CUpti_ActivityKernel13 and on, past this header's) fits, its fields past ours read as zero.
#define SLOT 1024
#define MAX_DEVICES 64

static struct {
  void (*hooks)(const NvgpuProfHooks *);
  int (*device)(CUcontext);
  uint32_t (*stream)(CUstream);
  void (*quiesce)(unsigned);
} drv;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

// The subscriber (one at a time) and the driver calls it asked for.
static struct {
  CUpti_CallbackFunc fn;
  void *user;
  uint8_t driver[CUPTI_DRIVER_TRACE_CBID_SIZE];
} sub;
static int subscribed;

// The activity API: the kinds enabled, the client's callbacks, the buffer being filled.
static struct {
  int kernel, concurrent;
  CUpti_BuffersCallbackRequestFunc request;
  CUpti_BuffersCallbackCompleteFunc complete;
  uint8_t *buf;
  size_t size, used;
  size_t dropped;
  int64_t grids;
  uint64_t deviceEnd[MAX_DEVICES];  // when each device's last kernel ended
  CUpti_ActivityThreadIdType threadIds;
} act;

// The emulated driver's interface, found in the libcuda.so.1 the process loaded.
static int driver(void) {
  if (drv.hooks) return 1;
  void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
  if (!h) return 0;
  drv.device = (int (*)(CUcontext))dlsym(h, "nvgpu_profiler_device");
  drv.stream = (uint32_t (*)(CUstream))dlsym(h, "nvgpu_profiler_stream");
  drv.quiesce = (void (*)(unsigned))dlsym(h, "nvgpu_profiler_quiesce");
  drv.hooks = (void (*)(const NvgpuProfHooks *))dlsym(h, "nvgpu_profiler_hooks");
  return drv.hooks && drv.device && drv.stream && drv.quiesce;
}

// A kernel's name, kept for the records that point at it as long as the process lives.
static const char *intern(const char *name) {
  static struct Name {
    char *s;
    struct Name *next;
  } *names[1024];
  uint64_t h = 1469598103934665603ull;
  for (const char *p = name; *p; p++) h = (h ^ (unsigned char)*p) * 0x100000001b3ull;
  struct Name **b = &names[h % 1024];
  for (struct Name *n = *b; n; n = n->next)
    if (!strcmp(n->s, name)) return n->s;
  struct Name *n = malloc(sizeof *n);
  n->s = strdup(name);
  n->next = *b;
  *b = n;
  return n->s;
}

// A filled buffer: taken off under the lock, handed to the client's completion callback after it (the
// client's processing asks this library things, cuptiActivityGetNumDroppedRecords among them).
typedef struct {
  uint8_t *b;
  size_t size, used;
} Filled;
static Filled takeFilled(void) {
  Filled f = {act.buf, act.size, act.used};
  act.buf = NULL;
  return f;
}
static void handOver(Filled f) {
  if (f.b && act.complete) act.complete(NULL, 0, f.b, f.size, f.used);
}

static uint8_t *firstSlot(uint8_t *buffer) {
  return (uint8_t *)(((uintptr_t)buffer + ACTIVITY_RECORD_ALIGNMENT - 1) & ~(uintptr_t)(ACTIVITY_RECORD_ALIGNMENT - 1));
}

// A slot for a record, zeroed: in the buffer being filled, or a new one the client gives, the full one
// then left in `full` (the lock held).
static uint8_t *slot(Filled *full) {
  if (act.buf && act.used + SLOT > act.size) *full = takeFilled();
  if (!act.buf) {
    uint8_t *b = NULL;
    size_t size = 0, most = 0;
    if (act.request) act.request(&b, &size, &most);
    if (!b) return NULL;
    act.buf = b, act.size = size, act.used = (size_t)(firstSlot(b) - b);
    if (act.used + SLOT > act.size) {
      act.buf = NULL;
      return NULL;
    }
  }
  uint8_t *s = act.buf + act.used;
  memset(s, 0, SLOT);
  act.used += SLOT;
  return s;
}

static void onKernel(const NvgpuProfKernel *k) {
  Filled full = {0};
  pthread_mutex_lock(&mu);
  CUpti_ActivityKernel10 *r = act.kernel || act.concurrent ? (CUpti_ActivityKernel10 *)slot(&full) : NULL;
  if (!r) {
    if (act.kernel || act.concurrent) __atomic_add_fetch(&act.dropped, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&mu);
    handOver(full);
    return;
  }
  uint64_t took = k->cycles && k->mhz ? k->cycles * 1000 / k->mhz : k->ended > k->began ? k->ended - k->began : 1;
  uint64_t *end = k->device >= 0 && k->device < MAX_DEVICES ? &act.deviceEnd[k->device] : NULL;
  uint64_t start = end && *end > k->issued ? *end : k->issued;
  if (end) *end = start + took;
  r->kind = act.concurrent ? CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL : CUPTI_ACTIVITY_KIND_KERNEL;
  r->registersPerThread = (uint16_t)k->registers;
  r->start = start;
  r->end = start + took;
  r->completed = r->end;
  r->deviceId = (uint32_t)k->device;
  r->contextId = (uint32_t)k->device + 1;
  r->streamId = k->stream;
  r->gridX = (int32_t)k->grid[0], r->gridY = (int32_t)k->grid[1], r->gridZ = (int32_t)k->grid[2];
  r->blockX = (int32_t)k->block[0], r->blockY = (int32_t)k->block[1], r->blockZ = (int32_t)k->block[2];
  r->staticSharedMemory = (int32_t)k->staticShared;
  r->dynamicSharedMemory = (int32_t)k->dynamicShared;
  r->localMemoryPerThread = k->localPerThread;
  r->correlationId = k->correlation;
  r->gridId = ++act.grids;
  r->name = intern(k->name);
  r->queued = r->submitted = k->issued;
  r->launchType = CUPTI_ACTIVITY_LAUNCH_TYPE_REGULAR;
  r->clusterX = k->cluster[0], r->clusterY = k->cluster[1], r->clusterZ = k->cluster[2];
  pthread_mutex_unlock(&mu);
  handOver(full);
}

static void onCall(int exit, NvgpuProfCall *c) {
  CUpti_CallbackFunc fn = __atomic_load_n(&sub.fn, __ATOMIC_ACQUIRE);
  if (!fn || c->cbid < 0 || c->cbid >= CUPTI_DRIVER_TRACE_CBID_SIZE || !sub.driver[c->cbid]) return;
  CUpti_CallbackData d = {
      .callbackSite = exit ? CUPTI_API_EXIT : CUPTI_API_ENTER,
      .functionName = c->function,
      .functionParams = c->params,
      .functionReturnValue = &c->result,
      .symbolName = c->symbol,
      .context = c->context,
      .contextUid = (uint32_t)c->device + 1,
      .correlationData = &c->data,
      .correlationId = c->correlation,
  };
  fn(sub.user, CUPTI_CB_DOMAIN_DRIVER_API, (CUpti_CallbackId)c->cbid, &d);
}

static const NvgpuProfHooks hooks = {onCall, onKernel};

// The driver's hooks installed while anything is asked of it: a subscriber, or a kernel kind.
static void rehook(void) {
  if (driver()) drv.hooks(subscribed || act.kernel || act.concurrent ? &hooks : NULL);
}

EXPORT CUptiResult CUPTIAPI cuptiGetResultString(CUptiResult r, const char **s) {
  if (!s) return CUPTI_ERROR_INVALID_PARAMETER;
  switch (r) {
    case CUPTI_SUCCESS: *s = "CUPTI_SUCCESS"; break;
    case CUPTI_ERROR_INVALID_PARAMETER: *s = "CUPTI_ERROR_INVALID_PARAMETER"; break;
    case CUPTI_ERROR_NOT_SUPPORTED: *s = "CUPTI_ERROR_NOT_SUPPORTED: not served by the emulated device's libcupti"; break;
    case CUPTI_ERROR_MAX_LIMIT_REACHED: *s = "CUPTI_ERROR_MAX_LIMIT_REACHED"; break;
    case CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED: *s = "CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED"; break;
    case CUPTI_ERROR_NOT_INITIALIZED: *s = "CUPTI_ERROR_NOT_INITIALIZED: the emulated driver is not loaded"; break;
    case CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED: *s = "CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED"; break;
    default: *s = "CUPTI_ERROR_UNKNOWN"; break;
  }
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetVersion(uint32_t *v) {
  if (!v) return CUPTI_ERROR_INVALID_PARAMETER;
  *v = CUPTI_API_VERSION;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetLastError(void) { return CUPTI_SUCCESS; }
EXPORT CUptiResult CUPTIAPI cuptiGetTimestamp(uint64_t *t) {
  if (!t) return CUPTI_ERROR_INVALID_PARAMETER;
  *t = nvgpuProfNow();
  return CUPTI_SUCCESS;
}

// ---- Callbacks ----

EXPORT CUptiResult CUPTIAPI cuptiSubscribe(CUpti_SubscriberHandle *s, CUpti_CallbackFunc fn, void *user) {
  if (!s) return CUPTI_ERROR_INVALID_PARAMETER;
  if (!driver()) return CUPTI_ERROR_NOT_INITIALIZED;
  pthread_mutex_lock(&mu);
  if (subscribed) {
    pthread_mutex_unlock(&mu);
    return CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED;
  }
  memset(sub.driver, 0, sizeof sub.driver);
  sub.user = user;
  __atomic_store_n(&sub.fn, fn, __ATOMIC_RELEASE);
  subscribed = 1;
  *s = (CUpti_SubscriberHandle)&sub;
  rehook();
  pthread_mutex_unlock(&mu);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiSubscribe_v2(CUpti_SubscriberHandle *s, CUpti_CallbackFunc fn, void *user,
                                              CUpti_SubscriberParams *p) {
  (void)s, (void)fn, (void)user, (void)p;
  return CUPTI_ERROR_NOT_SUPPORTED;
}
EXPORT CUptiResult CUPTIAPI cuptiUnsubscribe(CUpti_SubscriberHandle s) {
  if (s != (CUpti_SubscriberHandle)&sub) return CUPTI_ERROR_INVALID_PARAMETER;
  pthread_mutex_lock(&mu);
  __atomic_store_n(&sub.fn, NULL, __ATOMIC_RELEASE);
  memset(sub.driver, 0, sizeof sub.driver);
  subscribed = 0;
  rehook();
  pthread_mutex_unlock(&mu);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiEnableCallback(uint32_t on, CUpti_SubscriberHandle s, CUpti_CallbackDomain d,
                                                CUpti_CallbackId id) {
  if (s != (CUpti_SubscriberHandle)&sub) return CUPTI_ERROR_INVALID_PARAMETER;
  if (d == CUPTI_CB_DOMAIN_DRIVER_API && id < CUPTI_DRIVER_TRACE_CBID_SIZE) sub.driver[id] = on != 0;
  return CUPTI_SUCCESS;  // other domains' callbacks accepted; none is made
}
EXPORT CUptiResult CUPTIAPI cuptiEnableDomain(uint32_t on, CUpti_SubscriberHandle s, CUpti_CallbackDomain d) {
  if (s != (CUpti_SubscriberHandle)&sub) return CUPTI_ERROR_INVALID_PARAMETER;
  if (d == CUPTI_CB_DOMAIN_DRIVER_API) memset(sub.driver, on != 0, sizeof sub.driver);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiEnableAllDomains(uint32_t on, CUpti_SubscriberHandle s) {
  return cuptiEnableDomain(on, s, CUPTI_CB_DOMAIN_DRIVER_API);
}
EXPORT CUptiResult CUPTIAPI cuptiGetCallbackState(uint32_t *on, CUpti_SubscriberHandle s, CUpti_CallbackDomain d,
                                                  CUpti_CallbackId id) {
  if (!on || s != (CUpti_SubscriberHandle)&sub) return CUPTI_ERROR_INVALID_PARAMETER;
  *on = d == CUPTI_CB_DOMAIN_DRIVER_API && id < CUPTI_DRIVER_TRACE_CBID_SIZE && sub.driver[id];
  return CUPTI_SUCCESS;
}

// ---- Identities ----

EXPORT CUptiResult CUPTIAPI cuptiGetDeviceId(CUcontext c, uint32_t *id) {
  if (!id) return CUPTI_ERROR_INVALID_PARAMETER;
  if (!driver()) return CUPTI_ERROR_NOT_INITIALIZED;
  *id = (uint32_t)drv.device(c);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetContextId(CUcontext c, uint32_t *id) {
  if (!id) return CUPTI_ERROR_INVALID_PARAMETER;
  if (!driver()) return CUPTI_ERROR_NOT_INITIALIZED;
  *id = (uint32_t)drv.device(c) + 1;  // a device's one context (the primary)
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetStreamIdEx(CUcontext c, CUstream s, uint8_t perThread, uint32_t *id) {
  (void)c, (void)perThread;
  if (!id) return CUPTI_ERROR_INVALID_PARAMETER;
  if (!driver()) return CUPTI_ERROR_NOT_INITIALIZED;
  *id = drv.stream(s);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetStreamId(CUcontext c, CUstream s, uint32_t *id) {
  return cuptiGetStreamIdEx(c, s, 0, id);
}
// Graphs and their nodes named by their handles (graph node records are not made).
EXPORT CUptiResult CUPTIAPI cuptiGetGraphId(CUgraph g, uint32_t *id) {
  if (!id) return CUPTI_ERROR_INVALID_PARAMETER;
  *id = (uint32_t)((uintptr_t)g >> 4);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetGraphExecId(CUgraphExec g, uint32_t *id) {
  if (!id) return CUPTI_ERROR_INVALID_PARAMETER;
  *id = (uint32_t)((uintptr_t)g >> 4);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetGraphNodeId(CUgraphNode n, uint64_t *id) {
  if (!id) return CUPTI_ERROR_INVALID_PARAMETER;
  *id = (uint64_t)(uintptr_t)n;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiSetThreadIdType(CUpti_ActivityThreadIdType t) {
  act.threadIds = t;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiGetThreadIdType(CUpti_ActivityThreadIdType *t) {
  if (!t) return CUPTI_ERROR_INVALID_PARAMETER;
  *t = act.threadIds;
  return CUPTI_SUCCESS;
}

// ---- Activities ----

static CUptiResult enable(CUpti_ActivityKind k, int on) {
  if (!driver()) return CUPTI_ERROR_NOT_INITIALIZED;
  pthread_mutex_lock(&mu);
  if (k == CUPTI_ACTIVITY_KIND_KERNEL) act.kernel = on;
  if (k == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) act.concurrent = on;
  rehook();
  pthread_mutex_unlock(&mu);
  return CUPTI_SUCCESS;  // a kind that has no records here accepted
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnable(CUpti_ActivityKind k) { return enable(k, 1); }
EXPORT CUptiResult CUPTIAPI cuptiActivityDisable(CUpti_ActivityKind k) { return enable(k, 0); }
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableContext(CUcontext c, CUpti_ActivityKind k) {
  (void)c;
  return enable(k, 1);
}
EXPORT CUptiResult CUPTIAPI cuptiActivityDisableContext(CUcontext c, CUpti_ActivityKind k) {
  (void)c;
  return enable(k, 0);
}
EXPORT CUptiResult CUPTIAPI cuptiActivityRegisterCallbacks(CUpti_BuffersCallbackRequestFunc request,
                                                           CUpti_BuffersCallbackCompleteFunc complete) {
  if (!request || !complete) return CUPTI_ERROR_INVALID_PARAMETER;
  pthread_mutex_lock(&mu);
  act.request = request, act.complete = complete;
  pthread_mutex_unlock(&mu);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityGetNextRecord(uint8_t *buffer, size_t valid, CUpti_Activity **record) {
  if (!buffer || !record) return CUPTI_ERROR_INVALID_PARAMETER;
  uint8_t *next = *record ? (uint8_t *)*record + SLOT : firstSlot(buffer);
  if (next + SLOT > buffer + valid) return CUPTI_ERROR_MAX_LIMIT_REACHED;
  *record = (CUpti_Activity *)next;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityGetNumDroppedRecords(CUcontext c, uint32_t stream, size_t *n) {
  (void)c, (void)stream;
  if (!n) return CUPTI_ERROR_INVALID_PARAMETER;
  *n = __atomic_exchange_n(&act.dropped, 0, __ATOMIC_RELAXED);
  return CUPTI_SUCCESS;
}
// The records so far to the client. Forced, the traced work submitted is let finish first (for at most a
// minute), as a profiler stopping expects its last kernels' records.
EXPORT CUptiResult CUPTIAPI cuptiActivityFlushAll(uint32_t flag) {
  if ((flag & CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) && driver()) drv.quiesce(60);
  pthread_mutex_lock(&mu);
  Filled f = takeFilled();
  pthread_mutex_unlock(&mu);
  handOver(f);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityFlush(CUcontext c, uint32_t stream, uint32_t flag) {
  (void)c, (void)stream;
  return cuptiActivityFlushAll(flag);
}
EXPORT CUptiResult CUPTIAPI cuptiActivityFlushPeriod(uint32_t ms) {
  (void)ms;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivitySetAttribute(CUpti_ActivityAttribute a, size_t *size, void *value) {
  (void)a;
  return size && value ? CUPTI_SUCCESS : CUPTI_ERROR_INVALID_PARAMETER;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityGetAttribute(CUpti_ActivityAttribute a, size_t *size, void *value) {
  (void)a;
  if (!size || !value) return CUPTI_ERROR_INVALID_PARAMETER;
  memset(value, 0, *size);
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityConfigureUnifiedMemoryCounter(CUpti_ActivityUnifiedMemoryCounterConfig *c,
                                                                       uint32_t n) {
  (void)c, (void)n;
  return CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableHWTrace(uint8_t on) {
  (void)on;
  return CUPTI_ERROR_NOT_SUPPORTED;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableLatencyTimestamps(uint8_t on) {
  (void)on;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableLaunchAttributes(uint8_t on) {
  (void)on;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableDriverApi(CUpti_CallbackId id, uint8_t on) {
  (void)id, (void)on;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableRuntimeApi(CUpti_CallbackId id, uint8_t on) {
  (void)id, (void)on;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityEnableAllSyncRecords(uint8_t on) {
  (void)on;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityPushExternalCorrelationId(CUpti_ExternalCorrelationKind k, uint64_t id) {
  (void)k, (void)id;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiActivityPopExternalCorrelationId(CUpti_ExternalCorrelationKind k, uint64_t *id) {
  (void)k;
  if (id) *id = 0;
  return CUPTI_SUCCESS;
}
EXPORT CUptiResult CUPTIAPI cuptiFinalize(void) {
  pthread_mutex_lock(&mu);
  __atomic_store_n(&sub.fn, NULL, __ATOMIC_RELEASE);
  subscribed = 0;
  act.kernel = act.concurrent = 0;
  rehook();
  Filled f = takeFilled();
  pthread_mutex_unlock(&mu);
  handOver(f);
  return CUPTI_SUCCESS;
}

// The profiler (hardware counter) APIs: the emulated device has no counters to sample.
EXPORT CUptiResult CUPTIAPI cuptiDeviceGetChipName(void *p) {
  (void)p;
  return CUPTI_ERROR_NOT_SUPPORTED;
}
EXPORT CUptiResult CUPTIAPI cuptiProfilerInitialize(void *p) {
  (void)p;
  return CUPTI_ERROR_NOT_SUPPORTED;
}
