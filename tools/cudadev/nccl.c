/* The emulated device's NCCL (libnccl.so.2): the collectives a mesh of emulated devices
(NVGPU_LEAN_GPU=b200x8) runs, for the programs that load NCCL to run them (XLA dlopens
libnccl.so.2). Its ABI is NCCL 2.32.6's (nccl.h; the nvidia-nccl-cu13 wheel's), its version that
one's.

Each collective is stream-ordered work: a host function on the caller's stream (cuLaunchHostFunc).
A communicator belongs to a clique, the ranks that share its unique id. The n ranks' calls of
their k-th collective meet in the clique: each waits there until all have arrived, the last
performs it, through the host (the device memory of every rank read, reduced, written), and all
go on. Reductions run in rank order (rank 0's values, then rank 1's, ...), each step in the data
type's arithmetic (16- and 8-bit floats through float, rounded to nearest even after each step),
so a result does not depend on timing; it is not NVIDIA NCCL's ring or tree order. A send is
complete once its data is staged, so a group of sends and receives between two ranks cannot wait
on each other; a receive waits for its send. Work captured into a CUDA graph (XLA's command
buffers) runs at each replay; it is numbered as it runs, so replays meet as calls do.

Ranks must run on streams of their own (not the legacy default stream of one thread), as XLA's
do: a collective waits on its stream's worker for the other ranks' calls.

Windows (ncclCommWindowRegister, NCCL 2.27's symmetric memory, which XLA registers for its
cross-device barriers and clique semaphores) are kept: every rank's buffer, so each rank's pointer
into a peer's (ncclGetPeerDevicePointer) is the peer's own device address, which the emulated devices
read and write as peers do over NVLink. The device-side API (ncclDevComm) and multimem are not
provided: ncclCommQueryProperties says so, as NCCL does for a communicator without them. The
per-call configured collectives (ncclAllReduceConfig, ...) run as the plain ones; a launch completion
event is recorded before the collective, as NCCL does under CUDA before 12.3.

A clique whose ranks are in several processes (a launcher's process a rank, each with its own emulated devices)
meets through files instead (`Shared`): in a directory its unique id names under NVGPU_LEAN_NCCL_DIR (/dev/shm by
default), each rank stages its input of a collective in a file of its own, waits for every rank's, computes its own
output from them in rank order (the same result the one-process clique gives), and links each peer's file it read;
a send is a file its receive takes and removes. A staged input is removed once every peer has linked it, the
directory by the last rank to leave the clique; windows are not provided across processes. */

#include <cuda.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NCCL_VERSION_CODE 23206
#define NCCL_UNIQUE_ID_BYTES 128
typedef struct { char internal[NCCL_UNIQUE_ID_BYTES]; } ncclUniqueId;
typedef enum {
  ncclSuccess = 0, ncclUnhandledCudaError = 1, ncclSystemError = 2, ncclInternalError = 3,
  ncclInvalidArgument = 4, ncclInvalidUsage = 5, ncclRemoteError = 6, ncclInProgress = 7,
  ncclTimeout = 8
} ncclResult_t;
typedef enum { ncclSum = 0, ncclProd = 1, ncclMax = 2, ncclMin = 3, ncclAvg = 4, ncclNumOps = 5 } ncclRedOp_t;
typedef enum {
  ncclInt8 = 0, ncclUint8 = 1, ncclInt32 = 2, ncclUint32 = 3, ncclInt64 = 4, ncclUint64 = 5,
  ncclFloat16 = 6, ncclFloat32 = 7, ncclFloat64 = 8, ncclBfloat16 = 9, ncclFloat8e4m3 = 10,
  ncclFloat8e5m2 = 11, ncclNumTypes = 12
} ncclDataType_t;
typedef enum { ncclScalarDevice = 0, ncclScalarHostImmediate = 1 } ncclScalarResidence_t;
typedef void ncclConfig_t;  // read for nothing: blocking or not, a call here completes
typedef void ncclSimInfo_t;
typedef struct ncclWindow_vidmem *ncclWindow_t;

// The libcuda's device memory through the host (cuda.c), callable from a stream's host function.
CUresult nvgpuLeanRead(void *dst, CUdeviceptr src, size_t n);
void nvgpuLeanOnFailure(void (*fn)(CUresult));
CUresult nvgpuLeanWrite(CUdeviceptr dst, const void *src, size_t n);
uint64_t nvgpuLeanDeviceNs(int g);
void nvgpuLeanDeviceWaitNs(int g, uint64_t ns);
uint64_t nvgpuLeanCollectiveNs(int g, int kind, int ranks, uint64_t bytes);
int nvgpuLeanTraceTag(char *buf, size_t n);

// A line of NVGPU_LEAN_TRACE=2's log (cuda.c's tag first): NCCL's calls and its collectives' work on
// their streams, in the one order the driver's calls are logged in.
static void ncclTrace(const char *fmt, ...) {
  char tag[64];
  if (!nvgpuLeanTraceTag(tag, sizeof tag)) return;
  va_list ap;
  va_start(ap, fmt);
  flockfile(stderr);
  fprintf(stderr, "nvgpu-lean: %sNCCL ", tag);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  funlockfile(stderr);
  va_end(ap);
}

// ---- Values: each type's bytes to double and back ----

static size_t typeBytes(ncclDataType_t t) {
  switch (t) {
    case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
    case ncclFloat16: case ncclBfloat16: return 2;
    case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
    case ncclInt64: case ncclUint64: case ncclFloat64: return 8;
    default: return 0;
  }
}
static int isFloat(ncclDataType_t t) {
  return t == ncclFloat16 || t == ncclFloat32 || t == ncclFloat64 || t == ncclBfloat16 ||
         t == ncclFloat8e4m3 || t == ncclFloat8e5m2;
}

// A float of `ebits` exponent and `mbits` mantissa bits (bias 2^(ebits-1) - 1) to float. e4m3fn
// has no infinities and one NaN pattern (all ones).
static float minifloatTo(uint32_t x, int ebits, int mbits, int fn) {
  uint32_t sign = x >> (ebits + mbits), e = (x >> mbits) & ((1u << ebits) - 1), m = x & ((1u << mbits) - 1);
  int bias = (1 << (ebits - 1)) - 1;
  float v;
  if (e == (1u << ebits) - 1 && (!fn || m == (1u << mbits) - 1))
    v = fn || m ? NAN : INFINITY;
  else if (e == 0) v = ldexpf((float)m, 1 - bias - mbits);
  else v = ldexpf((float)(m | (1u << mbits)), (int)e - bias - mbits);
  return sign ? -v : v;
}
// Float to such a float, rounded to nearest even; past the largest finite, infinity (or for e4m3fn
// the largest finite, as a saturating conversion's NaN-free result is not NCCL's; NaN stays NaN).
static uint32_t minifloatFrom(float f, int ebits, int mbits, int fn) {
  uint32_t sign = signbit(f) ? 1u << (ebits + mbits) : 0;
  int bias = (1 << (ebits - 1)) - 1;
  uint32_t maxE = (1u << ebits) - 1;
  if (isnan(f)) return sign | (maxE << mbits) | ((1u << mbits) - 1);
  float a = fabsf(f);
  // The largest finite: e4m3fn's is exponent all ones with mantissa one short of all ones.
  uint32_t maxFinite = fn ? (maxE << mbits) | ((1u << mbits) - 2) : ((maxE - 1) << mbits) | ((1u << mbits) - 1);
  if (isinf(a)) return fn ? sign | ((maxE << mbits) | ((1u << mbits) - 1)) : sign | (maxE << mbits);
  int ex;
  frexpf(a, &ex);  // a = f * 2^ex, f in [0.5, 1)
  int e = ex - 1 + bias;
  int shift = e <= 0 ? 1 - bias - mbits : ex - 1 - mbits;  // the unit in the last place, as a power
  float q = ldexpf(a, -shift);  // a in units of the last place
  float r = nearbyintf(q);      // ties to even (the default rounding mode)
  uint32_t bits = (uint32_t)r;
  uint32_t code;
  if (e <= 0) code = bits;  // subnormal (or rounded up to the least normal: same encoding rule)
  else {
    // bits in [2^mbits, 2^(mbits+1)]: the rounded significand, carrying into the exponent
    if (bits >> (mbits + 1)) { bits >>= 1; e++; }
    code = ((uint32_t)e << mbits) | (bits & ((1u << mbits) - 1));
  }
  if (code > maxFinite) return fn ? sign | ((maxE << mbits) | ((1u << mbits) - 1)) : sign | (maxE << mbits);
  return sign | code;
}
static float halfTo(uint16_t h) { return minifloatTo(h, 5, 10, 0); }
static uint16_t halfFrom(float f) { return (uint16_t)minifloatFrom(f, 5, 10, 0); }
static float bf16To(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t bf16From(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if (isnan(f)) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
  return (uint16_t)(u >> 16);
}

typedef struct {
  ncclRedOp_t base;  // ncclSum for a PreMulSum
  int premul;        // ncclRedOpCreatePreMulSum's: each input times `scalar` first
  double scalar;
  const void *deviceScalar;  // the scalar in device memory, read at the collective
  ncclDataType_t type;
  int used;
} RedOp;
#define MAX_OPS 64
static RedOp ops[MAX_OPS];
static pthread_mutex_t opLock = PTHREAD_MUTEX_INITIALIZER;

// Element i of `buf` as a double: floats, and integers for a PreMulSum's scale.
static double get(ncclDataType_t t, const void *buf, size_t i) {
  const unsigned char *b = buf;
  switch (t) {
    case ncclInt8: return ((const int8_t *)b)[i];
    case ncclUint8: return b[i];
    case ncclInt32: return ((const int32_t *)b)[i];
    case ncclUint32: return ((const uint32_t *)b)[i];
    case ncclFloat16: return halfTo(((const uint16_t *)b)[i]);
    case ncclBfloat16: return bf16To(((const uint16_t *)b)[i]);
    case ncclFloat32: return ((const float *)b)[i];
    case ncclFloat64: return ((const double *)b)[i];
    case ncclFloat8e4m3: return minifloatTo(b[i], 4, 3, 1);
    case ncclFloat8e5m2: return minifloatTo(b[i], 5, 2, 0);
    case ncclInt64: return (double)((const int64_t *)b)[i];
    case ncclUint64: return (double)((const uint64_t *)b)[i];
    default: return 0;
  }
}
// Stores v, rounded to the type (16- and 8-bit floats through float: v is a float's exact
// operation, so rounding it first to float and then to the type is rounding it once).
static void put(ncclDataType_t t, void *buf, size_t i, double v) {
  unsigned char *b = buf;
  switch (t) {
    case ncclInt8: ((int8_t *)b)[i] = (int8_t)(int64_t)v; break;
    case ncclUint8: b[i] = (uint8_t)(int64_t)v; break;
    case ncclInt32: ((int32_t *)b)[i] = (int32_t)(int64_t)v; break;
    case ncclUint32: ((uint32_t *)b)[i] = (uint32_t)(int64_t)v; break;
    case ncclFloat16: ((uint16_t *)b)[i] = halfFrom((float)v); break;
    case ncclBfloat16: ((uint16_t *)b)[i] = bf16From((float)v); break;
    case ncclFloat32: ((float *)b)[i] = (float)v; break;
    case ncclFloat64: ((double *)b)[i] = v; break;
    case ncclFloat8e4m3: b[i] = (uint8_t)minifloatFrom((float)v, 4, 3, 1); break;
    case ncclFloat8e5m2: b[i] = (uint8_t)minifloatFrom((float)v, 5, 2, 0); break;
    case ncclInt64: ((int64_t *)b)[i] = (int64_t)v; break;
    case ncclUint64: ((uint64_t *)b)[i] = (uint64_t)v; break;
    default: break;
  }
}

// An integer element of `buf` as a 64-bit integer (unsigned ones zero-extended).
static int64_t getInt(ncclDataType_t t, const void *buf, size_t i) {
  switch (t) {
    case ncclInt8: return ((const int8_t *)buf)[i];
    case ncclUint8: return ((const uint8_t *)buf)[i];
    case ncclInt32: return ((const int32_t *)buf)[i];
    case ncclUint32: return ((const uint32_t *)buf)[i];
    default: return ((const int64_t *)buf)[i];
  }
}
static void putInt(ncclDataType_t t, void *buf, size_t i, uint64_t v) {
  switch (t) {
    case ncclInt8: case ncclUint8: ((uint8_t *)buf)[i] = (uint8_t)v; break;
    case ncclInt32: case ncclUint32: ((uint32_t *)buf)[i] = (uint32_t)v; break;
    default: ((uint64_t *)buf)[i] = v; break;
  }
}
static int isSigned(ncclDataType_t t) { return t == ncclInt8 || t == ncclInt32 || t == ncclInt64; }

// acc[i] = acc[i] op x[i] in the type's arithmetic: a float's exact result rounded to its type
// (computed in double, exact for a sum or product of two floats of 24 bits or fewer, then rounded
// once, as float arithmetic rounds), integers wrapping as the hardware's do.
static void combine(ncclDataType_t t, ncclRedOp_t op, void *acc, const void *x, size_t n) {
  if (!isFloat(t)) {
    int s = isSigned(t);
    for (size_t i = 0; i < n; i++) {
      int64_t a = getInt(t, acc, i), b = getInt(t, x, i);
      uint64_t ua = (uint64_t)a, ub = (uint64_t)b, r;
      switch (op) {
        case ncclSum: case ncclAvg: r = ua + ub; break;
        case ncclProd: r = ua * ub; break;
        case ncclMax: r = s ? (uint64_t)(a > b ? a : b) : (ua > ub ? ua : ub); break;
        default: r = s ? (uint64_t)(a < b ? a : b) : (ua < ub ? ua : ub); break;
      }
      putInt(t, acc, i, r);
    }
    return;
  }
  for (size_t i = 0; i < n; i++) {
    double a = get(t, acc, i), b = get(t, x, i), r;
    switch (op) {
      case ncclSum: case ncclAvg: r = a + b; break;
      case ncclProd: r = a * b; break;
      case ncclMax: r = isnan(a) || a > b ? a : b; break;
      default: r = isnan(a) || a < b ? a : b; break;
    }
    put(t, acc, i, r);
  }
}

// ---- Cliques and communicators ----

typedef struct Task Task;
typedef struct Clique Clique;

struct ncclComm {
  Clique *clique;
  int rank, device;
  // Its work numbered as NCCL matches it across ranks, in the order its calls were issued: `seq` its
  // collectives, `sendSeq`/`recvSeq` per peer its sends to it and receives from it. A captured call (a
  // graph's node, run at each replay) is numbered as it runs instead (`runSeq`, ...), its number's top
  // bit set (CAPTURED_SEQ), apart from the issued ones. Numbered as they ran, a rank's collectives on two
  // streams (XLA's async collective streams) could pair with its peer's in another order: rank 0's
  // AllReduce of 2560 elements met rank 1's ReduceScatter (nvgpu-measure-training-21).
  uint64_t seq, runSeq;
  uint64_t *sendSeq, *recvSeq, *runSendSeq, *runRecvSeq;
  uint64_t splits;   // its ncclCommSplit calls so far
  uint64_t windows;  // its ncclCommWindowRegister calls so far
  ncclResult_t asyncError;
  // Across processes (`Shared`): its staged inputs, each once this rank has read it too, not yet read by every peer
  // (`sweep`), under `stagedLock`: its collectives on several streams run their parts at once.
  char **staged;
  int nstaged;
  pthread_mutex_t stagedLock;
  // References: its owner's (from `commNew` until its destroy) and one for each of its enqueued tasks not yet run
  // (`launch`, `runTask`); the last released frees it, so a destroy (an abort's) while its collectives still wait on
  // their streams frees nothing they use.
  int refs;
  // Its registration failed (`shareRegister`): its peers told (`shareAbort`), its init an error.
  int unregistered;
};
typedef struct ncclComm *ncclComm_t;
#define CAPTURED_SEQ (1ull << 63)

// The kinds, numbered as `Device.collectiveNs` takes them (a receive is its send's).
enum { K_ALLREDUCE, K_BROADCAST, K_REDUCE, K_ALLGATHER, K_REDUCESCATTER, K_ALLTOALL, K_SEND, K_RECV };
static const char *const kindNames[] = {"AllReduce", "Broadcast", "Reduce", "AllGather", "ReduceScatter",
                                         "AlltoAll", "Send", "Recv"};

struct Task {
  int kind;
  ncclComm_t comm;
  const void *send;
  void *recv;
  size_t count;
  ncclDataType_t type;
  ncclRedOp_t op;
  int root;  // or the peer of a send or receive
  uint64_t seq;   // its number among its comm's like work (`ncclComm`'s counters)
  int captured;   // enqueued into a stream capture: a graph's node, run at each replay, kept
};

// The k-th collective of a clique: its ranks' tasks as they arrive, done once performed.
typedef struct Round {
  uint64_t seq;
  int arrived, left;
  Task **tasks;
  int done;
  ncclResult_t result;
  struct Round *next;
} Round;

// A send's staged data, until its receive takes it.
typedef struct Staged {
  int from, to;
  uint64_t seq;
  void *data;
  size_t bytes;
  uint64_t sentNs;  // the sender's clock when it sent
  struct Staged *next;
} Staged;

// A window's registration across the clique: the k-th ncclCommWindowRegister of every rank.
typedef struct WinGroup {
  uint64_t round;
  int arrived, left;
  char **buff;
  struct WinGroup *next;
} WinGroup;

typedef struct Split {
  uint64_t round;
  int arrived;
  int *color, *key;
  Clique **made;  // per rank: its new clique (NULL for NCCL_SPLIT_NOCOLOR)
  int *newRank;
  struct Split *next;
} Split;

struct Clique {
  ncclUniqueId id;
  int nranks;
  pthread_mutex_t lock;
  pthread_cond_t changed;
  Round *rounds;
  Staged *staged;
  Split *splits;
  WinGroup *windows;
  // A rank aborted its communicator (ncclCommAbort): work waiting on its peers ends with an error,
  // as NCCL's abort ends it, where it waited for a peer that would never come (the stream stuck, the
  // run hung: nvgpu-measure-training-21, 84 minutes).
  int aborted;
  // The clique it was split from (`ncclCommSplit`; NULL: none): an abort of that one ends its waits too.
  struct Clique *up;
  // Whether its ranks are this process's alone (1) or some in other processes (2; 0: not known yet), found once every
  // rank has registered in its directory (`shareRegister`), and then each rank's process.
  int mode;
  char dir[512];
  pid_t *pids;
  Clique *next;
};
static Clique *cliques;
static pthread_mutex_t cliqueLock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t ids;

static const char *shareBase(void);
static uint64_t idDigest(const ncclUniqueId *id);
static int shareRegister(Clique *c, int rank);
static int cliqueAborted(const Clique *c);
static void shareAbort(Clique *c);
static void commRelease(ncclComm_t comm);
ncclResult_t ncclCommDestroy(ncclComm_t comm);
ncclResult_t ncclCommAbort(ncclComm_t comm);
static void shareLeave(Clique *c, int rank);

// The context failed (`nvgpuLeanOnFailure`): every clique of this process aborted, its peers told. Its host work,
// a collective's included, is skipped from here (in a graph's replay too), and its peers would wait for it for ever.
// Latched under cliqueLock: a clique made after it starts aborted (`cliqueOf`).
static int contextFailed;
static void cliquesFail(CUresult r) {
  // The list's head read with the failure latched, then each clique's lock taken with cliqueLock let go (a split holds
  // its parent's lock while it makes a clique): cliques are only ever added at the head, and never freed.
  pthread_mutex_lock(&cliqueLock);
  contextFailed = 1;
  Clique *head = cliques;
  pthread_mutex_unlock(&cliqueLock);
  for (Clique *c = head; c; c = c->next) {
    pthread_mutex_lock(&c->lock);
    __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&c->changed);
    const int local = c->mode == 1;
    pthread_mutex_unlock(&c->lock);
    if (!local) shareAbort(c);
  }
  fprintf(stderr, "nvgpu-lean NCCL: the context failed (%d); every communicator's clique aborted\n", (int)r);
}

static Clique *cliqueOf(const ncclUniqueId *id, int nranks) {
  pthread_mutex_lock(&cliqueLock);
  Clique *c = cliques;
  while (c && memcmp(&c->id, id, sizeof *id) != 0) c = c->next;
  static int hooked;
  if (!hooked) {
    hooked = 1;
    pthread_mutex_unlock(&cliqueLock);
    nvgpuLeanOnFailure(cliquesFail);  // may run it at once (the context failed already): not under the lock
    pthread_mutex_lock(&cliqueLock);
    c = cliques;
    while (c && memcmp(&c->id, id, sizeof *id) != 0) c = c->next;
  }
  if (!c) {
    c = calloc(1, sizeof *c);
    c->id = *id;
    c->nranks = nranks;
    snprintf(c->dir, sizeof c->dir, "%s/nvgpu-lean-nccl-%016llx-%d", shareBase(), (unsigned long long)idDigest(id), nranks);
    pthread_mutex_init(&c->lock, NULL);
    pthread_cond_init(&c->changed, NULL);
    c->aborted = contextFailed;  // its process's context failed already: its peers told as it registers
    c->next = cliques;
    cliques = c;
  }
  pthread_mutex_unlock(&cliqueLock);
  return c->nranks == nranks ? c : NULL;
}

static ncclComm_t commNew(Clique *c, int rank) {
  ncclComm_t m = calloc(1, sizeof *m);
  m->clique = c;
  m->rank = rank;
  CUdevice d = 0;
  cuCtxGetDevice(&d);
  m->device = d;
  m->sendSeq = calloc((size_t)c->nranks, sizeof *m->sendSeq);
  m->recvSeq = calloc((size_t)c->nranks, sizeof *m->recvSeq);
  m->runSendSeq = calloc((size_t)c->nranks, sizeof *m->runSendSeq);
  m->runRecvSeq = calloc((size_t)c->nranks, sizeof *m->runRecvSeq);
  pthread_mutex_init(&m->stagedLock, NULL);
  m->refs = 1;
  // Registered in the clique's directory, where ranks in other processes find it (`cliqueMode`).
  m->unregistered = !shareRegister(c, rank);
  return m;
}

// ---- Performing a collective (the last rank to arrive, the clique's lock held) ----

static void *hostCopy(const void *p, size_t bytes, ncclResult_t *r) {
  void *b = malloc(bytes ? bytes : 1);
  if (!b || (bytes && nvgpuLeanRead(b, (CUdeviceptr)p, bytes) != CUDA_SUCCESS)) *r = ncclUnhandledCudaError;
  return b;
}
static void deviceWrite(void *p, const void *b, size_t bytes, ncclResult_t *r) {
  if (bytes && nvgpuLeanWrite((CUdeviceptr)p, b, bytes) != CUDA_SUCCESS) *r = ncclUnhandledCudaError;
}

// Rank r's input scaled by a PreMulSum's scalar, in place.
static void premul(const RedOp *o, ncclDataType_t t, void *x, size_t n, ncclResult_t *r) {
  double s = o->scalar;
  if (o->deviceScalar) {
    unsigned char v[8];
    if (nvgpuLeanRead(v, (CUdeviceptr)o->deviceScalar, typeBytes(t)) != CUDA_SUCCESS) *r = ncclUnhandledCudaError;
    s = get(t, v, 0);
  }
  for (size_t i = 0; i < n; i++) put(t, x, i, get(t, x, i) * s);
}

// An average's sum divided by the ranks, in place.
static void averaged(ncclDataType_t t, void *acc, size_t count, int n) {
  for (size_t i = 0; i < count; i++) {
    if (isFloat(t)) put(t, acc, i, get(t, acc, i) / n);
    else if (isSigned(t)) putInt(t, acc, i, (uint64_t)(getInt(t, acc, i) / n));
    else putInt(t, acc, i, (uint64_t)getInt(t, acc, i) / (uint64_t)n);
  }
}

// The reduction of every rank's `offset`..+n elements, into a new host buffer.
static void *reduceAll(Round *rd, int n, size_t offset, size_t count, ncclResult_t *r) {
  Task *t0 = rd->tasks[0];
  ncclDataType_t t = t0->type;
  size_t eb = typeBytes(t), bytes = count * eb;
  ncclRedOp_t op = t0->op;
  const RedOp *pre = op >= ncclNumOps && op < ncclNumOps + MAX_OPS ? &ops[op - ncclNumOps] : NULL;
  ncclRedOp_t base = pre ? pre->base : op;
  void *acc = hostCopy((const char *)rd->tasks[0]->send + offset * eb, bytes, r);
  if (pre) premul(pre, t, acc, count, r);
  for (int k = 1; k < n; k++) {
    void *x = hostCopy((const char *)rd->tasks[k]->send + offset * eb, bytes, r);
    if (pre) premul(pre, t, x, count, r);
    combine(t, base, acc, x, count);
    free(x);
  }
  if (base == ncclAvg) averaged(t, acc, count, n);
  return acc;
}

// The ranks' clocks: the collective starts when the last rank's device reaches it, takes its time on
// the links, and every rank's device waits until it ends.
static void timeRound(Round *rd, int n) {
  Task *t0 = rd->tasks[0];
  uint64_t bytes = t0->count * typeBytes(t0->type);
  if (t0->kind == K_ALLGATHER || t0->kind == K_REDUCESCATTER || t0->kind == K_ALLTOALL) bytes *= (uint64_t)n;
  uint64_t start = 0;
  for (int k = 0; k < n; k++) {
    uint64_t t = nvgpuLeanDeviceNs(rd->tasks[k]->comm->device);
    if (t > start) start = t;
  }
  uint64_t cost = nvgpuLeanCollectiveNs(t0->comm->device, t0->kind, n, bytes);
  for (int k = 0; k < n; k++) nvgpuLeanDeviceWaitNs(rd->tasks[k]->comm->device, start + cost);
  if (getenv("NVGPU_LEAN_VERBOSE"))
    fprintf(stderr, "nvgpu-lean NCCL: %s of %llu bytes over %d ranks: from %.3f ms, %.3f ms\n",
            kindNames[t0->kind], (unsigned long long)bytes, n, start / 1e6, cost / 1e6);
}

static ncclResult_t perform(Round *rd, int n) {
  ncclResult_t r = ncclSuccess;
  Task *t0 = rd->tasks[0];
  size_t eb = typeBytes(t0->type), count = t0->count;
  for (int k = 1; k < n; k++)
    if (rd->tasks[k]->kind != t0->kind || rd->tasks[k]->type != t0->type || rd->tasks[k]->count != count)
      return ncclInvalidUsage;  // the ranks disagree on the collective
  switch (t0->kind) {
    case K_ALLREDUCE: {
      void *acc = reduceAll(rd, n, 0, count, &r);
      for (int k = 0; k < n; k++) deviceWrite(rd->tasks[k]->recv, acc, count * eb, &r);
      free(acc);
      break;
    }
    case K_REDUCE: {
      void *acc = reduceAll(rd, n, 0, count, &r);
      deviceWrite(rd->tasks[t0->root]->recv, acc, count * eb, &r);
      free(acc);
      break;
    }
    case K_BROADCAST: {
      void *b = hostCopy(rd->tasks[t0->root]->send, count * eb, &r);
      for (int k = 0; k < n; k++) deviceWrite(rd->tasks[k]->recv, b, count * eb, &r);
      free(b);
      break;
    }
    case K_ALLGATHER:
      for (int s = 0; s < n; s++) {
        void *b = hostCopy(rd->tasks[s]->send, count * eb, &r);
        for (int k = 0; k < n; k++) deviceWrite((char *)rd->tasks[k]->recv + (size_t)s * count * eb, b, count * eb, &r);
        free(b);
      }
      break;
    case K_REDUCESCATTER:
      for (int k = 0; k < n; k++) {
        void *acc = reduceAll(rd, n, (size_t)k * count, count, &r);
        deviceWrite(rd->tasks[k]->recv, acc, count * eb, &r);
        free(acc);
      }
      break;
    case K_ALLTOALL:
      for (int s = 0; s < n; s++) {
        void *b = hostCopy(rd->tasks[s]->send, (size_t)n * count * eb, &r);
        for (int k = 0; k < n; k++)
          deviceWrite((char *)rd->tasks[k]->recv + (size_t)s * count * eb, (char *)b + (size_t)k * count * eb, count * eb, &r);
        free(b);
      }
      break;
  }
  return r;
}

// ---- Ranks in other processes (`Shared`): a clique's files in a directory its unique id names ----

// Where cliques across processes meet: NVGPU_LEAN_NCCL_DIR, else /dev/shm where it is writable, else TMPDIR (/tmp).
// /dev/shm is memory and a container's may be small (64 MB): a collective's staged inputs there are each removed
// once every rank has read them, and a larger collective wants a directory with room.
static const char *shareBase(void) {
  static char base[400];
  if (!base[0]) {
    const char *v = getenv("NVGPU_LEAN_NCCL_DIR"), *t = getenv("TMPDIR");
    snprintf(base, sizeof base, "%s", v && *v ? v : access("/dev/shm", W_OK) == 0 ? "/dev/shm" : t && *t ? t : "/tmp");
  }
  return base;
}

static uint64_t idDigest(const ncclUniqueId *id) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < sizeof id->internal; i++) h = (h ^ (unsigned char)id->internal[i]) * 0x100000001b3ull;
  return h;
}

// `path` written whole: its bytes under a name of its own first, then renamed, so a reader never sees part of it.
static int writeWhole(const char *path, const void *a, size_t na, const void *b, size_t nb) {
  char tmp[700];
  snprintf(tmp, sizeof tmp, "%s.%d.%lx.part", path, (int)getpid(), (unsigned long)pthread_self());
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600), ok = fd >= 0;
  const void *parts[2] = {a, b};
  const size_t sizes[2] = {na, nb};
  for (int i = 0; i < 2 && ok; i++)
    for (size_t done = 0; ok && done < sizes[i];) {
      ssize_t w = write(fd, (const char *)parts[i] + done, sizes[i] - done);
      if (w <= 0) ok = 0;
      else done += (size_t)w;
    }
  if (fd >= 0 && close(fd) != 0) ok = 0;
  if (ok && rename(tmp, path) != 0) ok = 0;
  if (!ok) {
    fprintf(stderr, "nvgpu-lean NCCL: cannot write %s (%s; NVGPU_LEAN_NCCL_DIR names where cliques across processes "
            "stage their data)\n", path, strerror(errno));
    unlink(tmp);
  }
  return ok;
}

// The ranks this process registered, by clique directory: each leaves its clique at its communicator's destroy, or
// at the process's exit (`shareLeave`).
typedef struct Owned {
  char dir[512];
  int rank, nranks, left;
  struct Owned *next;
} Owned;
static Owned *owned;
static pthread_mutex_t ownedLock = PTHREAD_MUTEX_INITIALIZER;

// Rank `rank` leaves the clique in `dir`: the last of its ranks to leave (counted under the directory's lock) removes
// the directory and every file left in it; one before it removes nothing a peer may still read. 1 when it has left
// (its `left` file made, or the directory gone), 0 where it could not (no descriptor, inode or block free): its owner
// tries again (`shareLeave`, then at exit, `shareExit`).
static int leaveDir(const char *dir, int rank, int nranks) {
  char path[700];
  snprintf(path, sizeof path, "%s/lock", dir);
  int fd = open(path, O_RDWR | O_CREAT, 0600);
  if (fd < 0) return errno == ENOENT;
  flock(fd, LOCK_EX);
  snprintf(path, sizeof path, "%s/left-%d", dir, rank);
  const int mark = open(path, O_WRONLY | O_CREAT, 0600);
  if (mark < 0) {
    flock(fd, LOCK_UN);
    close(fd);
    return 0;
  }
  close(mark);
  int left = 0;
  DIR *d = opendir(dir);
  for (struct dirent *e; d && (e = readdir(d));) left += !strncmp(e->d_name, "left-", 5);
  if (d) closedir(d);
  if (left >= nranks && (d = opendir(dir))) {
    for (struct dirent *e; (e = readdir(d));)
      if (e->d_name[0] != '.') {
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        unlink(path);
      }
    closedir(d);
    rmdir(dir);
  }
  flock(fd, LOCK_UN);
  close(fd);
  return 1;
}

static void shareExit(void) {
  pthread_mutex_lock(&ownedLock);
  for (Owned *o = owned; o; o = o->next)
    if (!o->left) o->left = leaveDir(o->dir, o->rank, o->nranks);
  pthread_mutex_unlock(&ownedLock);
}

// A rank of `c` leaving it (its communicator destroyed): once, in a clique across processes.
static void shareLeave(Clique *c, int rank) {
  pthread_mutex_lock(&ownedLock);
  for (Owned *o = owned; o; o = o->next)
    if (!o->left && o->rank == rank && !strcmp(o->dir, c->dir)) {
      o->left = 1;
      // Aborted, its directory kept until every rank has left (a rank yet to register reads the abort there).
      if (c->mode == 2 || (c->mode == 0 && cliqueAborted(c))) o->left = leaveDir(o->dir, o->rank, o->nranks);
      else if (c->mode == 0) {
        // Never used: its registration alone.
        char path[700];
        snprintf(path, sizeof path, "%s/rank-%d", o->dir, o->rank);
        unlink(path);
        rmdir(o->dir);
      }
    }
  pthread_mutex_unlock(&ownedLock);
}

// The mode of a clique's directory once it is aborted (`shareAbort`), against its 0700.
#define ABORTED_MODE 0711

// The clique ended for every rank (its directory's mode, which their waits read: `cliqueAborted`): an abort's, or a
// rank's that cannot write what its peers would wait for. A change of the directory's mode, not a file made: it needs
// no free inode, block or descriptor, which a full NVGPU_LEAN_NCCL_DIR (the failure it reports) may not have.
static void shareAbort(Clique *c) {
  if (chmod(c->dir, ABORTED_MODE) != 0 && errno != ENOENT)  // gone: every rank has left it
    fprintf(stderr, "nvgpu-lean NCCL: %s not marked aborted: %s\n", c->dir, strerror(errno));
}

// Rank `rank` of `c` registered in its directory: its process's id, which its peers read (`cliqueMode`). 0 where it
// could not be written: the clique aborted, so no peer waits for it.
static int shareRegister(Clique *c, int rank) {
  mkdir(c->dir, 0700);
  if (__atomic_load_n(&c->aborted, __ATOMIC_ACQUIRE)) shareAbort(c);
  char path[700], pid[32];
  snprintf(path, sizeof path, "%s/rank-%d", c->dir, rank);
  const int n = snprintf(pid, sizeof pid, "%d\n", (int)getpid());
  const int failed = !writeWhole(path, pid, (size_t)n, NULL, 0);
  // Failed: the clique aborted (`shareAbort`, which needs nothing free), and this rank gone from it at once, as its
  // last rank out counts (the directory, its abort with it, kept until every rank has left); owned still where it
  // could not leave yet, and left at its destroy or at exit.
  if (failed) shareAbort(c);
  pthread_mutex_lock(&ownedLock);
  static int registered;
  if (!registered) registered = atexit(shareExit) == 0;
  Owned *o = calloc(1, sizeof *o);
  if (o) {
    snprintf(o->dir, sizeof o->dir, "%s", c->dir);
    o->rank = rank;
    o->nranks = c->nranks;
    if (failed) o->left = leaveDir(o->dir, rank, c->nranks);
    o->next = owned;
    owned = o;
  } else if (failed) {
    leaveDir(c->dir, rank, c->nranks);
  }
  pthread_mutex_unlock(&ownedLock);
  return !failed;
}

static double nowSeconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

// Whether `c` or a clique it was split from is aborted: by a rank of this process (`aborted`) or of any (its
// directory's mode, `shareAbort`).
static int cliqueAborted(const Clique *c) {
  struct stat st;
  for (; c; c = c->up)
    if (__atomic_load_n(&c->aborted, __ATOMIC_ACQUIRE) || (stat(c->dir, &st) == 0 && (st.st_mode & 07777) == ABORTED_MODE))
      return 1;
  return 0;
}

// Whether rank `k`'s process is gone.
static int peerGone(const Clique *c, int k) {
  return c->pids && c->pids[k] > 0 && c->pids[k] != getpid() && kill(c->pids[k], 0) != 0 && errno == ESRCH;
}

// Waited for: `dir`/`prefix`-k for every rank k (`one` >= 0: that one alone). ncclRemoteError where the clique is
// aborted (`cliqueAborted`) or a rank's process has gone; `until`, if given, ends the
// wait early when it holds.
static ncclResult_t waitFiles(Clique *c, const char *prefix, int one, const int *until) {
  char path[700];
  useconds_t nap = 50;
  double check = nowSeconds() + 1;
  for (;;) {
    int all = 1;
    for (int k = one >= 0 ? one : 0; k < (one >= 0 ? one + 1 : c->nranks) && all; k++) {
      snprintf(path, sizeof path, "%s/%s-%d", c->dir, prefix, k);
      all = access(path, F_OK) == 0;
    }
    // An abort first: what a rank wrote before it aborted is no success.
    if (cliqueAborted(c)) return ncclRemoteError;
    if (all || (until && __atomic_load_n(until, __ATOMIC_ACQUIRE))) return ncclSuccess;
    if (nowSeconds() > check) {
      for (int k = 0; k < c->nranks; k++)
        if (peerGone(c, k)) {
          fprintf(stderr, "nvgpu-lean NCCL: rank %d's process %d is gone\n", k, (int)c->pids[k]);
          return ncclRemoteError;
        }
      check = nowSeconds() + 1;
    }
    usleep(nap);
    if (nap < 10000) nap *= 2;
  }
}

// Whether `c`'s ranks are this process's alone (1) or some in other processes (2), once every rank has registered; 0
// where that wait failed. A clique of this process's ranks alone runs as before (its registrations removed: no other
// process reads them).
static int cliqueMode(Clique *c) {
  int m = __atomic_load_n(&c->mode, __ATOMIC_ACQUIRE);
  if (m) return m;
  if (waitFiles(c, "rank", -1, &c->mode) != ncclSuccess) return 0;
  pid_t *pids = calloc((size_t)c->nranks, sizeof *pids);
  int others = 0;
  for (int k = 0; k < c->nranks && pids; k++) {
    char path[700], text[32] = "";
    snprintf(path, sizeof path, "%s/rank-%d", c->dir, k);
    FILE *f = fopen(path, "r");
    if (f && fgets(text, sizeof text, f)) pids[k] = (pid_t)atoi(text);
    if (f) fclose(f);
    others |= pids[k] != getpid();
  }
  pthread_mutex_lock(&c->lock);
  if (!c->mode && pids) {
    c->pids = pids;
    pids = NULL;
    __atomic_store_n(&c->mode, others ? 2 : 1, __ATOMIC_RELEASE);
    if (!others) {
      // This process's alone: no other reads its directory, which goes now.
      char path[700];
      for (int k = 0; k < c->nranks; k++) {
        snprintf(path, sizeof path, "%s/rank-%d", c->dir, k);
        unlink(path);
      }
      rmdir(c->dir);
      pthread_mutex_lock(&ownedLock);
      for (Owned *o = owned; o; o = o->next)
        if (!strcmp(o->dir, c->dir)) o->left = 1;
      pthread_mutex_unlock(&ownedLock);
    }
  }
  m = c->mode;
  pthread_mutex_unlock(&c->lock);
  free(pids);
  return m;
}

// A staged input's header: what its rank was asked, which every rank's must match.
typedef struct {
  uint32_t kind, type, root;
  int32_t op;
  uint64_t count, bytes;
} Staging;

// A file's bytes mapped (NULL on failure), its size in `*n`.
static void *mapFile(const char *path, size_t *n) {
  int fd = open(path, O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0) {
    if (fd >= 0) close(fd);
    return NULL;
  }
  *n = (size_t)st.st_size;
  void *p = *n ? mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0) : NULL;
  close(fd);
  return p == MAP_FAILED ? NULL : p;
}

// This rank's staged inputs every peer has read (each linked it, `runShared`) removed, with their links: a file's
// data stays until the last of them goes (and any reader's mapping of it ends). `stagedLock` held.
static void sweep(ncclComm_t m) {
  const int n = m->clique->nranks;
  int kept = 0;
  for (int i = 0; i < m->nstaged; i++) {
    struct stat st;
    if (stat(m->staged[i], &st) == 0 && st.st_nlink < (nlink_t)n) {
      m->staged[kept++] = m->staged[i];
      continue;
    }
    char link_[760];
    for (int k = 0; k < n; k++) {
      snprintf(link_, sizeof link_, "%s.read-%d", m->staged[i], k);
      unlink(link_);
    }
    unlink(m->staged[i]);
    free(m->staged[i]);
  }
  m->nstaged = kept;
}

// A collective, or a send or a receive, of a clique across processes (`Shared`): this rank's part.
static ncclResult_t runShared(Task *t) {
  ncclComm_t m = t->comm;
  Clique *c = m->clique;
  const int n = c->nranks, me = m->rank;
  const size_t eb = typeBytes(t->type), count = t->count;
  ncclResult_t r = ncclSuccess;
  char path[700], prefix[96];
  if (t->kind == K_SEND || t->kind == K_RECV) {
    const int from = t->kind == K_SEND ? me : t->root, to = t->kind == K_SEND ? t->root : me;
    snprintf(prefix, sizeof prefix, "msg-%d-%d-%016llx", from, to, (unsigned long long)t->seq);
    snprintf(path, sizeof path, "%s/%s-%d", c->dir, prefix, from);
    if (t->kind == K_SEND) {
      void *b = hostCopy(t->send, count * eb, &r);
      if (r == ncclSuccess && !writeWhole(path, b, count * eb, NULL, 0)) r = ncclSystemError;
      free(b);
      // Its receiver would wait for ever on what it could not stage (a full NVGPU_LEAN_NCCL_DIR): the clique ends.
      if (r != ncclSuccess) shareAbort(c);
      return r;
    }
    if ((r = waitFiles(c, prefix, from, NULL)) != ncclSuccess) return r;
    size_t got = 0;
    void *b = mapFile(path, &got);
    if (!b && got) return ncclSystemError;
    deviceWrite(t->recv, b, got < count * eb ? got : count * eb, &r);
    if (b) munmap(b, got);
    unlink(path);
    return r;
  }
  const RedOp *pre = t->op >= ncclNumOps && t->op < ncclNumOps + MAX_OPS ? &ops[t->op - ncclNumOps] : NULL;
  const ncclRedOp_t base = pre ? pre->base : t->op;
  const int reduces = t->kind == K_ALLREDUCE || t->kind == K_REDUCE || t->kind == K_REDUCESCATTER;
  // Its input: count elements (n blocks of them for a reduce-scatter's and an all-to-all's), a broadcast's root's alone.
  size_t in = t->kind == K_REDUCESCATTER || t->kind == K_ALLTOALL ? (size_t)n * count : count;
  if (t->kind == K_BROADCAST && me != t->root) in = 0;
  void *mine = hostCopy(t->send, in * eb, &r);
  // A PreMulSum's scalar is its own rank's: applied before its peers read the input.
  if (reduces && pre) premul(pre, t->type, mine, in, &r);
  const Staging head = {(uint32_t)t->kind, (uint32_t)t->type, (uint32_t)t->root, (int32_t)base, count, in * eb};
  pthread_mutex_lock(&m->stagedLock);
  sweep(m);
  pthread_mutex_unlock(&m->stagedLock);
  snprintf(prefix, sizeof prefix, "in-%016llx", (unsigned long long)t->seq);
  snprintf(path, sizeof path, "%s/%s-%d", c->dir, prefix, me);
  if (r == ncclSuccess && !writeWhole(path, &head, sizeof head, mine, in * eb)) r = ncclSystemError;
  free(mine);
  // Its peers would wait for ever on an input it could not stage (a full NVGPU_LEAN_NCCL_DIR): the clique ends.
  if (r != ncclSuccess) {
    shareAbort(c);
    return r;
  }
  if ((r = waitFiles(c, prefix, -1, NULL)) != ncclSuccess) return r;
  // Every rank's input, mapped, its header checked against this rank's.
  const char **data = calloc((size_t)n, sizeof *data);
  size_t *sizes = calloc((size_t)n, sizeof *sizes);
  for (int k = 0; k < n && r == ncclSuccess; k++) {
    char peer[700];
    snprintf(peer, sizeof peer, "%s/%s-%d", c->dir, prefix, k);
    const Staging *h = mapFile(peer, &sizes[k]);
    // Read: linked, so its rank removes it once every peer has (`sweep`).
    if (h && k != me) {
      char link_[760];
      snprintf(link_, sizeof link_, "%s.read-%d", peer, me);
      if (link(peer, link_) != 0 && errno != EEXIST) r = ncclSystemError;
    }
    if (!h || sizes[k] < sizeof *h || sizes[k] != sizeof *h + h->bytes) r = ncclSystemError;
    else if (h->kind != head.kind || h->type != head.type || h->count != head.count || h->root != head.root ||
             (reduces && h->op != head.op))
      r = ncclInvalidUsage;  // the ranks disagree on the collective
    data[k] = (const char *)h;
  }
  const size_t row = count * eb;
  if (r == ncclSuccess) {
    const char **at = calloc((size_t)n, sizeof *at);
    for (int k = 0; k < n; k++) at[k] = data[k] + sizeof(Staging);
    if (reduces && (t->kind != K_REDUCE || me == t->root)) {
      // In rank order, as the one-process clique's (`reduceAll`): this rank's block of a reduce-scatter's.
      const size_t off = t->kind == K_REDUCESCATTER ? (size_t)me * row : 0;
      void *acc = malloc(row ? row : 1);
      memcpy(acc, at[0] + off, row);
      for (int k = 1; k < n; k++) combine(t->type, base, acc, at[k] + off, count);
      if (base == ncclAvg) averaged(t->type, acc, count, n);
      deviceWrite(t->recv, acc, row, &r);
      free(acc);
    } else if (t->kind == K_BROADCAST) {
      deviceWrite(t->recv, at[t->root], row, &r);
    } else if (t->kind == K_ALLGATHER) {
      for (int k = 0; k < n; k++) deviceWrite((char *)t->recv + (size_t)k * row, at[k], row, &r);
    } else if (t->kind == K_ALLTOALL) {
      for (int k = 0; k < n; k++) deviceWrite((char *)t->recv + (size_t)k * row, at[k] + (size_t)me * row, row, &r);
    }
    free(at);
  }
  for (int k = 0; k < n; k++)
    if (data[k]) munmap((void *)data[k], sizes[k]);
  free(data);
  free(sizes);
  // Read here too: from now its removal waits on its peers' reads alone.
  pthread_mutex_lock(&m->stagedLock);
  char **more = realloc(m->staged, (size_t)(m->nstaged + 1) * sizeof *more);
  if (more) {
    m->staged = more;
    m->staged[m->nstaged++] = strdup(path);
  }
  pthread_mutex_unlock(&m->stagedLock);
  return r;
}

// A stream's host function: its rank's part of a collective, or a send or a receive.
static void runTask(void *p) {
  Task *t = p;
  ncclComm_t m = t->comm;
  Clique *c = m->clique;
  int n = c->nranks;
  ncclResult_t r = ncclSuccess;
  size_t bytes = t->count * typeBytes(t->type);
  pthread_mutex_lock(&c->lock);
  if (t->captured)
    t->seq = CAPTURED_SEQ | (t->kind == K_SEND ? m->runSendSeq[t->root]++
                             : t->kind == K_RECV ? m->runRecvSeq[t->root]++ : m->runSeq++);
  // Its stream reached it: from here it waits for its peers' matching work, if they have not.
  ncclTrace("comm %p rank %d: %s #%llu starts on its stream", (void *)m, m->rank, kindNames[t->kind],
            (unsigned long long)t->seq);
  pthread_mutex_unlock(&c->lock);
  const int mode = cliqueMode(c);
  pthread_mutex_lock(&c->lock);
  if (mode != 1) {
    // Ranks in other processes: met through the clique's files, its lock let go meanwhile.
    pthread_mutex_unlock(&c->lock);
    r = mode == 2 ? runShared(t) : ncclSystemError;
    pthread_mutex_lock(&c->lock);
  } else if (t->kind == K_SEND) {
    Staged *s = calloc(1, sizeof *s);
    s->from = m->rank;
    s->to = t->root;
    s->seq = t->seq;
    s->bytes = bytes;
    s->data = hostCopy(t->send, bytes, &r);
    // Sent once its data has crossed: the sender's device waits that long.
    s->sentNs = nvgpuLeanDeviceNs(m->device);
    nvgpuLeanDeviceWaitNs(m->device, s->sentNs + nvgpuLeanCollectiveNs(m->device, K_SEND, c->nranks, bytes));
    s->next = c->staged;
    c->staged = s;
    pthread_cond_broadcast(&c->changed);
  } else if (t->kind == K_RECV) {
    for (;;) {
      Staged **q = &c->staged;
      while (*q && !((*q)->from == t->root && (*q)->to == m->rank && (*q)->seq == t->seq)) q = &(*q)->next;
      if (*q) {
        Staged *s = *q;
        *q = s->next;
        deviceWrite(t->recv, s->data, s->bytes < bytes ? s->bytes : bytes, &r);
        // Received when the data has crossed, after both ends reached the transfer.
        uint64_t now = nvgpuLeanDeviceNs(m->device);
        nvgpuLeanDeviceWaitNs(m->device, (now > s->sentNs ? now : s->sentNs) +
                                         nvgpuLeanCollectiveNs(m->device, K_SEND, c->nranks, s->bytes));
        free(s->data);
        free(s);
        break;
      }
      if (c->aborted) {
        r = ncclRemoteError;
        break;
      }
      pthread_cond_wait(&c->changed, &c->lock);
    }
  } else if (c->aborted) {
    // Aborted: no round joined, whose peers would read this task after it is gone.
    r = ncclRemoteError;
  } else {
    Round *rd = c->rounds;
    while (rd && rd->seq != t->seq) rd = rd->next;
    if (!rd) {
      rd = calloc(1, sizeof *rd);
      rd->seq = t->seq;
      rd->tasks = calloc((size_t)n, sizeof *rd->tasks);
      rd->left = n;
      rd->next = c->rounds;
      c->rounds = rd;
    }
    rd->tasks[m->rank] = t;
    if (++rd->arrived == n) {
      rd->result = perform(rd, n);
      if (rd->result == ncclSuccess) timeRound(rd, n);
      rd->done = 1;
      pthread_cond_broadcast(&c->changed);
    }
    while (!rd->done && !c->aborted) pthread_cond_wait(&c->changed, &c->lock);
    r = rd->done ? rd->result : ncclRemoteError;
    // Aborted before its peers came: its task withdrawn (no rank joins after the abort), the round freed by the last
    // to withdraw.
    if (!rd->done) {
      rd->tasks[m->rank] = NULL;
      if (--rd->arrived == 0) {
        Round **q = &c->rounds;
        while (*q != rd) q = &(*q)->next;
        *q = rd->next;
        free(rd->tasks);
        free(rd);
      }
    } else if (--rd->left == 0) {
      Round **q = &c->rounds;
      while (*q != rd) q = &(*q)->next;
      *q = rd->next;
      free(rd->tasks);
      free(rd);
    }
  }
  pthread_mutex_unlock(&c->lock);
  ncclTrace("comm %p rank %d: %s #%llu done (%d)", (void *)m, m->rank, kindNames[t->kind],
            (unsigned long long)t->seq, (int)r);
  if (r != ncclSuccess) {
    __atomic_store_n(&m->asyncError, r, __ATOMIC_RELEASE);
    fprintf(stderr, "nvgpu-lean NCCL: rank %d: a collective failed (%d)\n", m->rank, r);
  }
  if (!t->captured) {
    free(t);
    commRelease(m);
  }
}

// ---- Groups: a thread's calls between ncclGroupStart and ncclGroupEnd, enqueued at the end ----

typedef struct Pending {
  Task *task;
  CUstream stream;
  struct Pending *next;
} Pending;
static __thread int groupDepth;
static __thread Pending *pending, **pendingTail;  // the list's end (NULL: the list is empty)

// A task's stream reached it (`launch`): run, or, its stream failed before it (a kernel's fault), cancelled.
static void taskCancel(Task *t, CUresult status);
static void CUDA_CB taskCallback(CUstream s, CUresult status, void *p) {
  (void)s;
  Task *t = p;
  if (status == CUDA_SUCCESS) runTask(t);
  else taskCancel(t, status);
}

// A task its stream will not run (it failed before it, or refused it): its clique aborted, as its peers, which may
// already wait for it, would otherwise wait for ever; its comm's error set; the task retired.
static void taskCancel(Task *t, CUresult status) {
  ncclComm_t m = t->comm;
  Clique *c = m->clique;
  pthread_mutex_lock(&c->lock);
  __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&c->changed);
  const int local = c->mode == 1;
  pthread_mutex_unlock(&c->lock);
  if (!local) shareAbort(c);
  __atomic_store_n(&m->asyncError, ncclUnhandledCudaError, __ATOMIC_RELEASE);
  fprintf(stderr, "nvgpu-lean NCCL: rank %d: a %s not run, its stream failed (%d); its clique aborted\n",
          m->rank, kindNames[t->kind], (int)status);
  free(t);
  commRelease(m);
}

// A captured task's graphs all destroyed (its user object's destructor, `launch`): it freed, its comm's reference let go.
static void capturedFree(void *p) {
  Task *t = p;
  ncclComm_t m = t->comm;
  free(t);
  commRelease(m);
}

// The task as stream-ordered work: captured, if its stream is capturing now (a group's work is
// launched at its end, when a capture may have begun), into a graph that runs it at each replay.
static ncclResult_t launch(Task *t, CUstream s) {
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  t->captured = cuStreamIsCapturing(s, &st) == CUDA_SUCCESS && st != CU_STREAM_CAPTURE_STATUS_NONE;
  // Numbered as issued (a captured one as it runs, `runTask`), under its clique's lock: a rank's calls
  // may come from several threads.
  if (!t->captured) {
    ncclComm_t m = t->comm;
    pthread_mutex_lock(&m->clique->lock);
    t->seq = t->kind == K_SEND ? m->sendSeq[t->root]++ : t->kind == K_RECV ? m->recvSeq[t->root]++ : m->seq++;
    pthread_mutex_unlock(&m->clique->lock);
  }
  ncclTrace("comm %p rank %d: %s enqueued on stream %p%s", (void *)t->comm, t->comm->rank, kindNames[t->kind],
            (void *)s, t->captured ? " (captured into its graph)" : "");
  // The task is this call's from here: freed on any failure. Its comm referenced until it has run, or, captured,
  // until its graph lets it go (a graph replayed after the comm's destroy, an abort's, reads it still). Nothing of
  // it is read after a successful submit: an eager run (the legacy stream's callback runs in the call, another
  // stream's worker may finish it first) has freed it.
  const int captured = t->captured;
  ncclComm_t m = t->comm;
  __atomic_add_fetch(&m->refs, 1, __ATOMIC_ACQ_REL);
  if (captured) {
    // Owned by the capture's graph before its node exists (a user object, which the graphs instantiated or updated
    // from it hold too), so no failure leaves the graph with a task nothing owns; freed with the last of them.
    CUgraph g = NULL;
    CUuserObject u;
    if (cuStreamGetCaptureInfo_v3(s, &st, NULL, &g, NULL, NULL, NULL) != CUDA_SUCCESS || !g ||
        cuUserObjectCreate(&u, t, capturedFree, 1, CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) != CUDA_SUCCESS) {
      capturedFree(t);
      return ncclUnhandledCudaError;
    }
    if (cuGraphRetainUserObject(g, u, 1, CU_GRAPH_USER_OBJECT_MOVE) != CUDA_SUCCESS) {
      cuUserObjectRelease(u, 1);  // its destructor frees the task
      return ncclUnhandledCudaError;
    }
    // The graph's now: on a failed submit it is freed with the graph.
    return cuLaunchHostFunc(s, runTask, t) == CUDA_SUCCESS ? ncclSuccess : ncclUnhandledCudaError;
  }
  // A stream callback, not a host function: one runs after a failure on its stream too (a host function is skipped
  // there), so a collective queued behind a kernel that fails still retires its task and tells its peers.
  // Refused, nothing queued (`submit`): cancelled here.
  const CUresult e = cuStreamAddCallback(s, taskCallback, t, 0);
  if (e == CUDA_SUCCESS) return ncclSuccess;
  taskCancel(t, e);
  return ncclUnhandledCudaError;
}

static ncclResult_t enqueue(Task *t, CUstream s) {
  if (groupDepth > 0) {
    if (!pendingTail) pendingTail = &pending;
    Pending *p = calloc(1, sizeof *p);
    p->task = t;
    p->stream = s;
    *pendingTail = p;
    pendingTail = &p->next;
    return ncclSuccess;
  }
  return launch(t, s);
}


static ncclResult_t submit(int kind, const void *send, void *recv, size_t count, ncclDataType_t type,
                           ncclRedOp_t op, int root, ncclComm_t comm, CUstream stream) {
  if (getenv("NVGPU_LEAN_VERBOSE") && comm)
    fprintf(stderr, "nvgpu-lean NCCL: rank %d of %d: %s of %zu elements of type %d\n", comm->rank,
            comm->clique->nranks, kindNames[kind], count, (int)type);
  if (!comm) return ncclInvalidArgument;
  if (!typeBytes(type)) return ncclInvalidArgument;
  if (op >= ncclNumOps && (op >= ncclNumOps + MAX_OPS || !ops[op - ncclNumOps].used)) return ncclInvalidArgument;
  int n = comm->clique->nranks;
  if ((kind == K_BROADCAST || kind == K_REDUCE || kind == K_SEND || kind == K_RECV) && (root < 0 || root >= n))
    return ncclInvalidArgument;
  Task *t = calloc(1, sizeof *t);
  *t = (Task){kind, comm, send, recv, count, type, op, root, 0, 0};
  return enqueue(t, stream);
}

ncclResult_t ncclGroupStart(void) {
  groupDepth++;
  ncclTrace("group start (depth %d)", groupDepth);
  return ncclSuccess;
}

static ncclResult_t resolveSplits(void);

ncclResult_t ncclGroupEnd(void) {
  if (groupDepth == 0) return ncclInvalidUsage;
  if (--groupDepth > 0) return ncclSuccess;
  ncclTrace("group end: its calls enqueued");
  ncclResult_t r = resolveSplits();
  // Sends first: a receive in the same group may wait on its stream for one of them. Each task's
  // kind is read before any is launched: a launched task may run, and be freed, at once.
  int n = 0;
  for (Pending *p = pending; p; p = p->next) n++;
  int *isSend = calloc((size_t)n + 1, sizeof *isSend);
  int i = 0;
  for (Pending *p = pending; p; p = p->next) isSend[i++] = p->task->kind == K_SEND;
  for (int sends = 1; sends >= 0; sends--) {
    i = 0;
    for (Pending *p = pending; p; p = p->next, i++)
      if (isSend[i] == sends && launch(p->task, p->stream) != ncclSuccess) r = ncclUnhandledCudaError;
  }
  free(isSend);
  while (pending) {
    Pending *p = pending;
    pending = p->next;
    free(p);
  }
  pendingTail = NULL;
  return r;
}

ncclResult_t ncclGroupSimulateEnd(ncclSimInfo_t *info) {
  (void)info;
  return ncclGroupEnd();
}

// ---- Communicators ----

ncclResult_t ncclGetVersion(int *version) {
  if (!version) return ncclInvalidArgument;
  *version = NCCL_VERSION_CODE;
  return ncclSuccess;
}

ncclResult_t ncclGetUniqueId(ncclUniqueId *id) {
  if (!id) return ncclInvalidArgument;
  memset(id, 0, sizeof *id);
  uint64_t k = __atomic_add_fetch(&ids, 1, __ATOMIC_RELAXED);
  // The process, its count and the time: unique across the processes of a machine, a reused process id included.
  struct timespec now;
  clock_gettime(CLOCK_REALTIME, &now);
  snprintf(id->internal, sizeof id->internal, "nvgpu-lean-nccl %d %llu %lld.%09ld", (int)getpid(), (unsigned long long)k,
           (long long)now.tv_sec, now.tv_nsec);
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t *comm, int nranks, ncclUniqueId id, int rank) {
  if (!comm || nranks < 1 || rank < 0 || rank >= nranks) return ncclInvalidArgument;
  Clique *c = cliqueOf(&id, nranks);
  if (!c) return ncclInvalidUsage;
  *comm = commNew(c, rank);
  if ((*comm)->unregistered) {
    ncclCommDestroy(*comm);
    *comm = NULL;
    return ncclSystemError;
  }
  ncclTrace("comm %p init: rank %d of %d, device %d", (void *)*comm, rank, nranks, (*comm)->device);
  return ncclSuccess;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t *comm, int nranks, ncclUniqueId id, int rank, ncclConfig_t *config) {
  (void)config;
  return ncclCommInitRank(comm, nranks, id, rank);
}

ncclResult_t ncclCommInitRankScalable(ncclComm_t *comm, int nranks, int rank, int nId, ncclUniqueId *ids_, ncclConfig_t *config) {
  (void)config;
  if (nId < 1 || !ids_) return ncclInvalidArgument;
  return ncclCommInitRank(comm, nranks, ids_[0], rank);
}

ncclResult_t ncclCommInitAll(ncclComm_t *comms, int ndev, const int *devlist) {
  if (!comms || ndev < 1) return ncclInvalidArgument;
  ncclUniqueId id;
  ncclGetUniqueId(&id);
  CUcontext was = NULL;
  cuCtxGetCurrent(&was);
  for (int i = 0; i < ndev; i++) {
    CUcontext ctx;
    if (cuDevicePrimaryCtxRetain(&ctx, devlist ? devlist[i] : i) != CUDA_SUCCESS) return ncclUnhandledCudaError;
    cuCtxSetCurrent(ctx);
    ncclResult_t r = ncclCommInitRank(&comms[i], ndev, id, i);
    if (r != ncclSuccess) return r;
  }
  cuCtxSetCurrent(was);
  return ncclSuccess;
}

static void commFree(ncclComm_t comm) {
  // Its staged inputs every peer has read removed now; the rest by the clique's last rank to leave.
  pthread_mutex_lock(&comm->stagedLock);
  if (comm->nstaged) sweep(comm);
  for (int i = 0; i < comm->nstaged; i++) free(comm->staged[i]);
  free(comm->staged);
  pthread_mutex_unlock(&comm->stagedLock);
  pthread_mutex_destroy(&comm->stagedLock);
  shareLeave(comm->clique, comm->rank);
  free(comm->sendSeq);
  free(comm->recvSeq);
  free(comm->runSendSeq);
  free(comm->runRecvSeq);
  free(comm);
}
// A reference released (`refs`): the last frees it.
static void commRelease(ncclComm_t comm) {
  if (__atomic_sub_fetch(&comm->refs, 1, __ATOMIC_ACQ_REL) == 0) commFree(comm);
}

ncclResult_t ncclCommFinalize(ncclComm_t comm) { return comm ? ncclSuccess : ncclInvalidArgument; }
// Destroyed now, freed once its enqueued work has run (an abort's comm, its collectives still waiting: `commRelease`).
ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  if (!comm) return ncclSuccess;
  commRelease(comm);  // its owner's reference
  return ncclSuccess;
}
ncclResult_t ncclCommAbort(ncclComm_t comm) {
  if (comm) {
    Clique *c = comm->clique;
    pthread_mutex_lock(&c->lock);
    __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&c->changed);
    const int local = c->mode == 1;
    pthread_mutex_unlock(&c->lock);
    // Its peers in other processes told too, whether or not any has been seen yet (a peer still waiting for the
    // ranks to register ends too).
    if (!local) shareAbort(c);
  }
  return ncclCommDestroy(comm);
}

// ncclCommSplit: every rank of the parent calls it; ranks of one color form a clique, ranked by
// key (then by parent rank). Within a group, resolved at its end; outside one, the call waits for
// every rank's.
#define NCCL_SPLIT_NOCOLOR -1
typedef struct SplitCall {
  ncclComm_t parent, *out;
  Split *split;
  uint64_t round;
  int shared;  // its parent's ranks in other processes too: met through split marks (`splitShared`)
  ncclResult_t prepared;  // `splitPrepare`'s result, which `splitFinish` completes
  struct SplitCall *next;
} SplitCall;

// This rank's communicator in `nc`, split from `s`'s parent (its aborts end `nc`'s waits: `up`). An error where its
// registration failed (its peers told: `shareRegister`).
static ncclResult_t splitChild(SplitCall *s, Clique *nc, int rank) {
  pthread_mutex_lock(&nc->lock);
  if (!nc->up) nc->up = s->parent->clique;
  pthread_mutex_unlock(&nc->lock);
  ncclComm_t m = commNew(nc, rank);
  if (m->unregistered) {
    ncclCommDestroy(m);
    return ncclSystemError;
  }
  m->device = s->parent->device;
  *s->out = m;
  return ncclSuccess;
}

// A split of a clique across processes, in two steps, so a thread's group of splits (one a device of its process)
// prepares every one before it waits on any (`resolveSplits`): its own ranks' readiness is what the others wait for.
// Prepared: every rank's color and key read from its split mark, this rank's new clique named by its parent's id, the
// split and the color, as each process names it, made and registered (none for no color), and its word on the parent
// that it has. Finished: every other rank's word waited for. A rank that failed, at its marks or its child, aborts the
// parent instead, which its peers, still in the parent (its directory kept until they leave), read there: each then
// aborts the child it made, so no child waits for a rank that never comes. Past the wait every rank's child is
// registered.
static void splitFinish(SplitCall *s);
static ncclResult_t splitPrepare(SplitCall *s);
static ncclResult_t splitMake(SplitCall *s);
static ncclResult_t splitShared(SplitCall *s) {
  s->prepared = splitPrepare(s);
  splitFinish(s);
  return s->prepared;
}
static ncclResult_t splitPrepare(SplitCall *s) {
  *s->out = NULL;  // none until it is made: `splitFinish` reads it whatever happens first
  const ncclResult_t r = splitMake(s);
  // Failed: the parent aborted now, before any of this thread's group waits in its finish for a ready word this
  // one will never write.
  if (r != ncclSuccess) shareAbort(s->parent->clique);
  return r;
}
static ncclResult_t splitMake(SplitCall *s) {
  Clique *c = s->parent->clique;
  const int n = c->nranks, me = s->parent->rank;
  char prefix[64];
  snprintf(prefix, sizeof prefix, "split-%016llx", (unsigned long long)s->round);
  ncclResult_t r = waitFiles(c, prefix, -1, NULL);
  if (r != ncclSuccess) return r;
  int *color = calloc((size_t)n, sizeof *color), *key = calloc((size_t)n, sizeof *key);
  for (int k = 0; k < n; k++) {
    char path[700];
    snprintf(path, sizeof path, "%s/%s-%d", c->dir, prefix, k);
    FILE *f = fopen(path, "r");
    if (!f || fscanf(f, "%d %d", &color[k], &key[k]) != 2) r = ncclSystemError;
    if (f) fclose(f);
  }
  *s->out = NULL;
  if (r == ncclSuccess && color[me] != NCCL_SPLIT_NOCOLOR) {
    int size = 0, rank = 0;
    for (int k = 0; k < n; k++)
      if (color[k] == color[me]) {
        size++;
        rank += key[k] < key[me] || (key[k] == key[me] && k < me);
      }
    ncclUniqueId id;
    memset(&id, 0, sizeof id);
    snprintf(id.internal, sizeof id.internal, "%.80s|split %llu color %d", c->id.internal, (unsigned long long)s->round,
             color[me]);
    Clique *nc = cliqueOf(&id, size);
    if (!nc) r = ncclInternalError;
    else r = splitChild(s, nc, rank);
  }
  if (r == ncclSuccess) {
    char path[700];
    snprintf(path, sizeof path, "%s/%s-ready-%d", c->dir, prefix, me);
    if (!writeWhole(path, "", 0, NULL, 0)) r = ncclSystemError;
  }
  free(color);
  free(key);
  return r;
}
static void splitFinish(SplitCall *s) {
  Clique *c = s->parent->clique;
  if (s->prepared == ncclSuccess) {
    char ready[96];
    snprintf(ready, sizeof ready, "split-%016llx-ready", (unsigned long long)s->round);
    s->prepared = waitFiles(c, ready, -1, NULL);
  }
  if (s->prepared != ncclSuccess) {
    shareAbort(c);
    if (*s->out) {
      ncclCommAbort(*s->out);
      *s->out = NULL;
    }
  }
}
static __thread SplitCall *splitCalls;

static ncclResult_t splitWait(SplitCall *s) {
  if (s->shared) return splitShared(s);
  Clique *c = s->parent->clique;
  int n = c->nranks, me = s->parent->rank;
  pthread_mutex_lock(&c->lock);
  Split *sp = s->split;
  *s->out = NULL;
  while (sp->arrived < n && !c->aborted) pthread_cond_wait(&c->changed, &c->lock);
  if (sp->arrived < n) {
    pthread_mutex_unlock(&c->lock);
    return ncclRemoteError;
  }
  if (!sp->made) {
    // The last to look makes every color's clique.
    sp->made = calloc((size_t)n, sizeof *sp->made);
    sp->newRank = calloc((size_t)n, sizeof *sp->newRank);
    for (int r = 0; r < n; r++) {
      if (sp->color[r] == NCCL_SPLIT_NOCOLOR || sp->made[r]) continue;
      int size = 0;
      for (int q = 0; q < n; q++) size += sp->color[q] == sp->color[r];
      ncclUniqueId id;
      ncclGetUniqueId(&id);
      Clique *nc = cliqueOf(&id, size);
      for (int q = 0; q < n; q++) {
        if (sp->color[q] != sp->color[r]) continue;
        int rank = 0;
        for (int o = 0; o < n; o++)
          if (sp->color[o] == sp->color[q] && (sp->key[o] < sp->key[q] || (sp->key[o] == sp->key[q] && o < q))) rank++;
        sp->made[q] = nc;
        sp->newRank[q] = rank;
      }
    }
  }
  Clique *nc = sp->made[me];
  int rank = sp->newRank[me];
  pthread_mutex_unlock(&c->lock);
  if (!nc) return ncclSuccess;
  ncclResult_t r = splitChild(s, nc, rank);
  if (r != ncclSuccess) {
    // Its peers in this process wait in the new clique for this rank: told by the parent's abort.
    pthread_mutex_lock(&c->lock);
    __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&c->changed);
    pthread_mutex_unlock(&c->lock);
  }
  return r;
}

// A group's splits: every shared one prepared before any waits for its peers (`splitShared`), as the peers' wait
// includes this thread's other ranks; then each finished, or a local one made (`splitWait`).
static ncclResult_t resolveSplits(void) {
  ncclResult_t r = ncclSuccess;
  for (SplitCall *s = splitCalls; s; s = s->next)
    if (s->shared) s->prepared = splitPrepare(s);
  while (splitCalls) {
    SplitCall *s = splitCalls;
    splitCalls = s->next;
    ncclResult_t e;
    if (s->shared) {
      splitFinish(s);
      e = s->prepared;
    } else {
      e = splitWait(s);
    }
    if (e != ncclSuccess && r == ncclSuccess) r = e;
    free(s);
  }
  return r;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t *newcomm, ncclConfig_t *config) {
  (void)config;
  if (!comm || !newcomm) return ncclInvalidArgument;
  Clique *c = comm->clique;
  int n = c->nranks;
  uint64_t round = comm->splits++;
  pthread_mutex_lock(&c->lock);
  Split *sp = c->splits;
  while (sp && sp->round != round) sp = sp->next;
  if (!sp) {
    sp = calloc(1, sizeof *sp);
    sp->round = round;
    sp->color = calloc((size_t)n, sizeof *sp->color);
    sp->key = calloc((size_t)n, sizeof *sp->key);
    sp->next = c->splits;
    c->splits = sp;
  }
  sp->color[comm->rank] = color;
  sp->key[comm->rank] = key;
  sp->arrived++;
  pthread_cond_broadcast(&c->changed);
  pthread_mutex_unlock(&c->lock);
  SplitCall *s = calloc(1, sizeof *s);
  *s = (SplitCall){.parent = comm, .out = newcomm, .split = sp, .round = round};
  // Ranks in other processes: this rank's color and key in its split mark, which theirs read.
  const int mode = cliqueMode(c);
  if (!mode) {
    free(s);
    *newcomm = NULL;
    return ncclRemoteError;
  }
  if (mode == 2) {
    char path[700], text[64];
    snprintf(path, sizeof path, "%s/split-%016llx-%d", c->dir, (unsigned long long)round, comm->rank);
    const int k = snprintf(text, sizeof text, "%d %d\n", color, key);
    if (!writeWhole(path, text, (size_t)k, NULL, 0)) {
      // Its peers would wait for this mark for ever: the parent aborted.
      shareAbort(c);
      free(s);
      *newcomm = NULL;
      return ncclSystemError;
    }
    s->shared = 1;
  }
  if (groupDepth > 0) {
    s->next = splitCalls;
    splitCalls = s;
    return ncclSuccess;
  }
  ncclResult_t r = splitWait(s);
  free(s);
  return r;
}

ncclResult_t ncclCommShrink(ncclComm_t comm, int *exclude, int nexclude, ncclComm_t *newcomm, ncclConfig_t *config, int flags) {
  (void)flags;
  if (!comm) return ncclInvalidArgument;
  int out = 0;
  for (int i = 0; i < nexclude; i++) out |= exclude[i] == comm->rank;
  return ncclCommSplit(comm, out ? NCCL_SPLIT_NOCOLOR : 0, comm->rank, newcomm, config);
}

ncclResult_t ncclCommCount(const ncclComm_t comm, int *count) {
  if (!comm || !count) return ncclInvalidArgument;
  *count = comm->clique->nranks;
  return ncclSuccess;
}
ncclResult_t ncclCommCuDevice(const ncclComm_t comm, int *device) {
  if (!comm || !device) return ncclInvalidArgument;
  *device = comm->device;
  return ncclSuccess;
}
ncclResult_t ncclCommUserRank(const ncclComm_t comm, int *rank) {
  if (!comm || !rank) return ncclInvalidArgument;
  *rank = comm->rank;
  return ncclSuccess;
}
ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t *e) {
  if (!comm || !e) return ncclInvalidArgument;
  *e = __atomic_load_n(&comm->asyncError, __ATOMIC_ACQUIRE);
  return ncclSuccess;
}

const char *ncclGetErrorString(ncclResult_t r) {
  switch (r) {
    case ncclSuccess: return "no error";
    case ncclUnhandledCudaError: return "unhandled cuda error";
    case ncclSystemError: return "unhandled system error";
    case ncclInternalError: return "internal error";
    case ncclInvalidArgument: return "invalid argument";
    case ncclInvalidUsage: return "invalid usage";
    case ncclRemoteError: return "remote process exited or there was a network error";
    case ncclInProgress: return "NCCL operation in progress";
    default: return "unknown result code";
  }
}
const char *ncclGetLastError(ncclComm_t comm) {
  (void)comm;
  return "";
}

// ---- Reduction operators ----

ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t *op, void *scalar, ncclDataType_t type,
                                      ncclScalarResidence_t residence, ncclComm_t comm) {
  (void)comm;
  if (!op || !scalar || !typeBytes(type)) return ncclInvalidArgument;
  pthread_mutex_lock(&opLock);
  for (int i = 0; i < MAX_OPS; i++)
    if (!ops[i].used) {
      ops[i] = (RedOp){ncclSum, 1, residence == ncclScalarHostImmediate ? get(type, scalar, 0) : 0,
                       residence == ncclScalarHostImmediate ? NULL : scalar, type, 1};
      *op = (ncclRedOp_t)(ncclNumOps + i);
      pthread_mutex_unlock(&opLock);
      return ncclSuccess;
    }
  pthread_mutex_unlock(&opLock);
  return ncclInternalError;
}
ncclResult_t ncclRedOpDestroy(ncclRedOp_t op, ncclComm_t comm) {
  (void)comm;
  if (op < ncclNumOps || op >= ncclNumOps + MAX_OPS) return ncclInvalidArgument;
  ops[op - ncclNumOps].used = 0;
  return ncclSuccess;
}

// ---- Collectives and point-to-point ----

ncclResult_t ncclAllReduce(const void *s, void *r, size_t n, ncclDataType_t t, ncclRedOp_t op, ncclComm_t c, CUstream st) {
  return submit(K_ALLREDUCE, s, r, n, t, op, 0, c, st);
}
ncclResult_t ncclReduce(const void *s, void *r, size_t n, ncclDataType_t t, ncclRedOp_t op, int root, ncclComm_t c, CUstream st) {
  return submit(K_REDUCE, s, r, n, t, op, root, c, st);
}
ncclResult_t ncclBroadcast(const void *s, void *r, size_t n, ncclDataType_t t, int root, ncclComm_t c, CUstream st) {
  return submit(K_BROADCAST, s, r, n, t, ncclSum, root, c, st);
}
ncclResult_t ncclBcast(void *b, size_t n, ncclDataType_t t, int root, ncclComm_t c, CUstream st) {
  return submit(K_BROADCAST, b, b, n, t, ncclSum, root, c, st);
}
ncclResult_t ncclAllGather(const void *s, void *r, size_t n, ncclDataType_t t, ncclComm_t c, CUstream st) {
  return submit(K_ALLGATHER, s, r, n, t, ncclSum, 0, c, st);
}
ncclResult_t ncclReduceScatter(const void *s, void *r, size_t n, ncclDataType_t t, ncclRedOp_t op, ncclComm_t c, CUstream st) {
  return submit(K_REDUCESCATTER, s, r, n, t, op, 0, c, st);
}
ncclResult_t ncclAlltoAll(const void *s, void *r, size_t n, ncclDataType_t t, ncclComm_t c, CUstream st) {
  return submit(K_ALLTOALL, s, r, n, t, ncclSum, 0, c, st);
}
ncclResult_t ncclSend(const void *s, size_t n, ncclDataType_t t, int peer, ncclComm_t c, CUstream st) {
  return submit(K_SEND, s, NULL, n, t, ncclSum, peer, c, st);
}
ncclResult_t ncclRecv(void *r, size_t n, ncclDataType_t t, int peer, ncclComm_t c, CUstream st) {
  return submit(K_RECV, NULL, r, n, t, ncclSum, peer, c, st);
}

// ---- Memory: device memory as cuMemAlloc gives it; registration is not needed here ----

ncclResult_t ncclMemAlloc(void **p, size_t size) {
  CUdeviceptr d;
  if (cuMemAlloc(&d, size ? size : 1) != CUDA_SUCCESS) return ncclUnhandledCudaError;
  *p = (void *)d;
  return ncclSuccess;
}
ncclResult_t ncclMemFree(void *p) {
  return cuMemFree((CUdeviceptr)p) == CUDA_SUCCESS ? ncclSuccess : ncclUnhandledCudaError;
}
ncclResult_t ncclCommRegister(const ncclComm_t comm, void *buff, size_t size, void **handle) {
  (void)comm; (void)buff; (void)size;
  *handle = NULL;
  return ncclSuccess;
}
ncclResult_t ncclCommDeregister(const ncclComm_t comm, void *handle) {
  (void)comm; (void)handle;
  return ncclSuccess;
}

// ---- Windows: every rank's buffer of a registration, each a peer's device address ----

struct ncclWindow_vidmem {
  ncclComm_t comm;
  WinGroup *group;
  char *buff;
};

// Collective: each rank's call waits for its peers' (on their own threads, as XLA's are).
ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void *buff, size_t size, ncclWindow_t *win, int winFlags) {
  (void)size; (void)winFlags;
  if (!comm || !win) return ncclInvalidArgument;
  Clique *c = comm->clique;
  // A peer in another process has no address here.
  if (cliqueMode(c) != 1) {
    fprintf(stderr, "nvgpu-lean NCCL: no windows for a clique across processes\n");
    return ncclInvalidUsage;
  }
  const int n = c->nranks;
  const uint64_t round = comm->windows++;
  pthread_mutex_lock(&c->lock);
  WinGroup *g = c->windows;
  while (g && g->round != round) g = g->next;
  if (!g) {
    g = calloc(1, sizeof *g);
    g->round = round;
    g->left = n;
    g->buff = calloc((size_t)n, sizeof *g->buff);
    g->next = c->windows;
    c->windows = g;
  }
  g->buff[comm->rank] = buff;
  g->arrived++;
  pthread_cond_broadcast(&c->changed);
  while (g->arrived < n && !c->aborted) pthread_cond_wait(&c->changed, &c->lock);
  const int complete = g->arrived == n;
  pthread_mutex_unlock(&c->lock);
  if (!complete) return ncclRemoteError;
  struct ncclWindow_vidmem *w = calloc(1, sizeof *w);
  *w = (struct ncclWindow_vidmem){comm, g, buff};
  *win = w;
  ncclTrace("comm %p rank %d: window %p over %p, %zu bytes", (void *)comm, comm->rank, (void *)w, buff, size);
  return ncclSuccess;
}

ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win) {
  if (!comm || !win) return ncclInvalidArgument;
  Clique *c = comm->clique;
  pthread_mutex_lock(&c->lock);
  if (--win->group->left == 0) {
    WinGroup **q = &c->windows;
    while (*q != win->group) q = &(*q)->next;
    *q = win->group->next;
    free(win->group->buff);
    free(win->group);
  }
  pthread_mutex_unlock(&c->lock);
  free(win);
  return ncclSuccess;
}

ncclResult_t ncclWinGetUserPtr(ncclComm_t comm, ncclWindow_t win, void **outUserPtr) {
  (void)comm;
  if (!win || !outUserPtr) return ncclInvalidArgument;
  *outUserPtr = win->buff;
  return ncclSuccess;
}

ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t win, size_t offset, int peer, void **outPtr) {
  if (!win || !outPtr || peer < 0 || peer >= win->comm->clique->nranks) return ncclInvalidArgument;
  *outPtr = win->group->buff[peer] + offset;
  return ncclSuccess;
}

// Every rank is in the one load/store-accessible team, ranked as in the communicator.
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t win, size_t offset, int lsaRank, void **outPtr) {
  return ncclGetPeerDevicePointer(win, offset, lsaRank, outPtr);
}

ncclResult_t ncclGetLsaMultimemDevicePointer(ncclWindow_t win, size_t offset, void **outPtr) {
  (void)win; (void)offset;
  if (!outPtr) return ncclInvalidArgument;
  *outPtr = NULL;  // no multimem (NVLS)
  return ncclSuccess;
}

// ---- Communicator properties (nccl_device/host.h's ncclCommProperties_t) ----

typedef struct {
  size_t size;
  unsigned int magic, version;
  int rank, nRanks, cudaDev, nvmlDev;
  bool deviceApiSupport, multimemSupport;
  int ginType;
  int nLsaTeams;
  bool hostRmaSupport;
  int railedGinType;
  uint64_t commHash;
  int ginMinStride;
  int ginConnectionType;
  bool ginSupport[64];
  size_t devCommRuntimeVersionSize;
  bool cftSupport, cftMulticastSupport, cftCountedSupport;
} CommProperties;

// No device API, multimem, GIN, host RMA or CFT; one team of every rank. Fields past the caller's
// `size` (an older header's struct) are left alone.
ncclResult_t ncclCommQueryProperties(ncclComm_t comm, CommProperties *props) {
  if (!comm || !props || props->size < offsetof(CommProperties, rank)) return ncclInvalidArgument;
  CommProperties p;
  memset(&p, 0, sizeof p);
  p.rank = comm->rank;
  p.nRanks = comm->clique->nranks;
  p.cudaDev = comm->device;
  p.nvmlDev = comm->device;
  p.nLsaTeams = 1;
  p.commHash = 1469598103934665603ull;  // the unique id's FNV-1a: one per communicator, every rank's the same
  for (size_t i = 0; i < sizeof comm->clique->id; i++)
    p.commHash = (p.commHash ^ (unsigned char)comm->clique->id.internal[i]) * 1099511628211ull;
  const size_t at = offsetof(CommProperties, rank);
  const size_t upto = props->size < sizeof p ? props->size : sizeof p;
  memcpy((char *)props + at, (char *)&p + at, upto - at);
  return ncclSuccess;
}

// ---- Configured collectives (NCCL 2.32's ncclCollConfig_t): the plain ones ----

typedef struct {
  size_t size;
  unsigned int magic, version;
  void *ext;
  int minCTAs, maxCTAs, nvlsCTAs, cgaClusterSize;
  const char *algSelection;
  int forceAlgSelection, CTAPolicy;
  uint64_t userProfilerTag;
  CUevent launchCompletionEvent;
} CollConfig;

// The configuration's launch completion event, recorded on the stream before the collective.
static ncclResult_t configured(const CollConfig *config, CUstream st) {
  if (config && config->size >= offsetof(CollConfig, launchCompletionEvent) + sizeof(CUevent) &&
      config->launchCompletionEvent && cuEventRecord(config->launchCompletionEvent, st) != CUDA_SUCCESS)
    return ncclUnhandledCudaError;
  return ncclSuccess;
}

ncclResult_t ncclAllReduceConfig(const void *s, void *r, size_t n, ncclDataType_t t, ncclRedOp_t op, ncclComm_t c,
                                 CUstream st, const CollConfig *config) {
  ncclResult_t e = configured(config, st);
  return e != ncclSuccess ? e : ncclAllReduce(s, r, n, t, op, c, st);
}
ncclResult_t ncclBroadcastConfig(const void *s, void *r, size_t n, ncclDataType_t t, int root, ncclComm_t c,
                                 CUstream st, const CollConfig *config) {
  ncclResult_t e = configured(config, st);
  return e != ncclSuccess ? e : ncclBroadcast(s, r, n, t, root, c, st);
}
ncclResult_t ncclReduceConfig(const void *s, void *r, size_t n, ncclDataType_t t, ncclRedOp_t op, int root,
                              ncclComm_t c, CUstream st, const CollConfig *config) {
  ncclResult_t e = configured(config, st);
  return e != ncclSuccess ? e : ncclReduce(s, r, n, t, op, root, c, st);
}
ncclResult_t ncclAllGatherConfig(const void *s, void *r, size_t n, ncclDataType_t t, ncclComm_t c, CUstream st,
                                 const CollConfig *config) {
  ncclResult_t e = configured(config, st);
  return e != ncclSuccess ? e : ncclAllGather(s, r, n, t, c, st);
}
ncclResult_t ncclReduceScatterConfig(const void *s, void *r, size_t n, ncclDataType_t t, ncclRedOp_t op,
                                     ncclComm_t c, CUstream st, const CollConfig *config) {
  ncclResult_t e = configured(config, st);
  return e != ncclSuccess ? e : ncclReduceScatter(s, r, n, t, op, c, st);
}
ncclResult_t ncclAlltoAllConfig(const void *s, void *r, size_t n, ncclDataType_t t, ncclComm_t c, CUstream st,
                                const CollConfig *config) {
  ncclResult_t e = configured(config, st);
  return e != ncclSuccess ? e : ncclAlltoAll(s, r, n, t, c, st);
}
