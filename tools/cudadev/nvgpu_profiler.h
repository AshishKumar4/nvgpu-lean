// The emulated driver's profiler interface: libcuda.so.1 (profiler.h) tells the bundle's libcupti
// (cupti.c), which serves CUPTI's callback and activity APIs to a profiler (XLA's, JAX's PGLE), of
// each traced driver call at its entry and exit and of each traced launch's kernel once it ran.
// Shared by the two libraries; nothing here is CUPTI's own.
#ifndef NVGPU_PROFILER_H
#define NVGPU_PROFILER_H
#include <cuda.h>
#include <stdint.h>
#include <time.h>

// A traced driver call, at its entry and again at its exit (`result` set then). `data` is the
// caller's word from entry to exit (CUPTI's correlationData).
typedef struct {
  int cbid;              // CUPTI's id of the call (cupti_driver_cbid.h; NVGPU_PROF_*)
  const char *function;  // the call's name
  const void *params;    // its arguments, laid out as CUPTI's generated_cuda_meta.h's <name>_params
  const char *symbol;    // a launch's kernel
  CUcontext context;
  int device;
  uint32_t correlation;  // the call's, which its work's kernel records carry
  uint64_t at;           // when it was entered (`nvgpuProfNow`)
  CUresult result;
  uint64_t data;
} NvgpuProfCall;

// A traced copy or set once it ran (a graph node's carrying its graph launch's correlation): where from
// and to (device memory or the host's, page-locked or not), its bytes, a set's value.
typedef struct {
  uint32_t correlation, stream, value;
  int device, set;
  int srcDevice, dstDevice, srcPinned, dstPinned;
  uint64_t bytes;
  uint64_t issued, began, ended;  // as a kernel's (`NvgpuProfKernel`)
} NvgpuProfCopy;

// A traced launch's kernel once it ran: a kernel launch's, or a kernel node's of a traced graph launch
// (the graph launch's correlation).
typedef struct {
  const char *name;
  uint32_t correlation, stream;
  int device;
  uint32_t grid[3], block[3], cluster[3];
  uint32_t dynamicShared, staticShared, localPerThread, registers;
  uint64_t issued, began, ended;  // the host's clock (`nvgpuProfNow`): the call, the run's start and end
  uint64_t cycles, mhz;           // the device's cycles the launch took, at its clock (0: none counted)
} NvgpuProfKernel;

typedef struct {
  void (*call)(int exit, NvgpuProfCall *c);
  void (*kernel)(const NvgpuProfKernel *k);
  void (*copy)(const NvgpuProfCopy *c);
} NvgpuProfHooks;

// The calls traced, by CUPTI's ids for them (cupti_driver_cbid.h).
enum {
  NVGPU_PROF_cuMemsetD8Async = 216,
  NVGPU_PROF_cuMemsetD16Async = 218,
  NVGPU_PROF_cuMemsetD32Async = 220,
  NVGPU_PROF_cuMemsetD8_v2 = 249,
  NVGPU_PROF_cuMemsetD16_v2 = 250,
  NVGPU_PROF_cuMemsetD32_v2 = 251,
  NVGPU_PROF_cuMemcpyHtoD_v2 = 276,
  NVGPU_PROF_cuMemcpyHtoDAsync_v2 = 277,
  NVGPU_PROF_cuMemcpyDtoH_v2 = 278,
  NVGPU_PROF_cuMemcpyDtoHAsync_v2 = 279,
  NVGPU_PROF_cuMemcpyDtoD_v2 = 280,
  NVGPU_PROF_cuMemcpyDtoDAsync_v2 = 281,
  NVGPU_PROF_cuMemcpy = 305,
  NVGPU_PROF_cuMemcpyAsync = 306,
  NVGPU_PROF_cuLaunchKernel = 307,
  NVGPU_PROF_cuLaunchCooperativeKernel = 477,
  NVGPU_PROF_cuGraphLaunch = 514,
  NVGPU_PROF_cuLaunchKernelEx = 652,
};

// libcuda.so.1's: the hooks installed (NULL: none, tracing off); a context's device; a stream's id (the
// legacy stream's 7, as CUPTI numbers it); the traced work submitted run, waiting at most `seconds`.
void nvgpu_profiler_hooks(const NvgpuProfHooks *h);
int nvgpu_profiler_device(CUcontext c);
uint32_t nvgpu_profiler_stream(CUstream s);
void nvgpu_profiler_quiesce(unsigned seconds);

// The clock both sides stamp with, in nanoseconds (CUPTI's timestamps are the host's wall clock).
static inline uint64_t nvgpuProfNow(void) {
  struct timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
#endif
