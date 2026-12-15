// The profiler interface's driver side (cuda.c's part; included there): see nvgpu_profiler.h. With
// no hooks installed (no profiler subscribed through the bundle's libcupti) a traced call costs one
// load. A traced call numbers its work: the operations it creates on its thread (`newOp`) carry its
// correlation, and a graph launch's kernel nodes carry the launch's (`profExecCorr`).

#include "nvgpu_profiler.h"

static const NvgpuProfHooks *profHooks;
static uint32_t profNext;
static __thread uint32_t profCorr;  // the traced call in progress on this thread (0: none)
// A traced graph launch's, while its nodes run on this thread (`runExec`).
static __thread uint32_t profExecCorr, profExecStream;
static __thread uint64_t profExecIssued;
static unsigned long long profPending;  // traced work submitted and not yet run (under workLock)
static __thread uint64_t profBuilt;     // ns this thread spent building lifted kernels (accel.h's `accelCubin`)

void nvgpu_profiler_hooks(const NvgpuProfHooks *h) { __atomic_store_n(&profHooks, h, __ATOMIC_RELEASE); }

int nvgpu_profiler_device(CUcontext c) { return c ? c->device : current ? current->device : gcur; }

// A traced call's entry: its record `c` made and the hooks told, the hooks returned for `profExit`
// (NULL: not traced, or within another traced call, whose work this is).
static const NvgpuProfHooks *profEnter(NvgpuProfCall *c, int cbid, const char *function, const void *params,
                                       const char *symbol) {
  const NvgpuProfHooks *h = __atomic_load_n(&profHooks, __ATOMIC_ACQUIRE);
  if (!h || profCorr) return NULL;
  CUcontext ctx = current ? current : &gpus[gcur].primary;
  *c = (NvgpuProfCall){.cbid = cbid, .function = function, .params = params, .symbol = symbol, .context = ctx,
                       .device = ctx->device, .correlation = __atomic_add_fetch(&profNext, 1, __ATOMIC_RELAXED),
                       .at = nvgpuProfNow()};
  profCorr = c->correlation;
  h->call(0, c);
  return h;
}

static CUresult profExit(const NvgpuProfHooks *h, NvgpuProfCall *c, CUresult r) {
  if (!h) return r;
  profCorr = 0;
  c->result = r;
  h->call(1, c);
  return r;
}

// A traced call returning `expr`, its arguments `params` (CUPTI's <name>_params layout).
#define PROF_TRACED(name, params, expr)                                                                \
  do {                                                                                                 \
    NvgpuProfCall call_;                                                                               \
    const NvgpuProfHooks *h_ = profEnter(&call_, NVGPU_PROF_##name, #name, &(params), NULL);           \
    return profExit(h_, &call_, (expr));                                                               \
  } while (0)
