/* The emulated NCCL's cliques across processes (nccl.c's `Shared`): two processes, each rank 0 or 1 of one clique
(its unique id made by the parent before either starts), each on its own emulated device, run an AllReduce, an
AllGather, a ReduceScatter, a Broadcast, a send and a receive each way, and an AllReduce on a communicator split
from the first, and eight AllReduces on two streams at once, and check every result. Then, in a second clique, rank 0
aborts at once and rank 1's AllReduce ends with an error rather than waiting for ever (the abort read whether it came
before or after rank 1 registered). Then every clique's directory (NVGPU_LEAN_NCCL_DIR) is gone, its last rank out
having removed it. Exits nonzero on a wrong result. */
#include <cuda.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct { char internal[128]; } ncclUniqueId;
typedef struct ncclComm *ncclComm_t;
typedef int ncclResult_t;
enum { ncclFloat32 = 7, ncclSum = 0 };
ncclResult_t ncclGetUniqueId(ncclUniqueId *id);
ncclResult_t ncclCommInitRank(ncclComm_t *comm, int nranks, ncclUniqueId id, int rank);
ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t *newcomm, void *config);
ncclResult_t ncclCommDestroy(ncclComm_t comm);
ncclResult_t ncclCommAbort(ncclComm_t comm);
ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t *e);
ncclResult_t ncclAllReduce(const void *s, void *r, size_t n, int t, int op, ncclComm_t c, CUstream st);
ncclResult_t ncclAllGather(const void *s, void *r, size_t n, int t, ncclComm_t c, CUstream st);
ncclResult_t ncclReduceScatter(const void *s, void *r, size_t n, int t, int op, ncclComm_t c, CUstream st);
ncclResult_t ncclBroadcast(const void *s, void *r, size_t n, int t, int root, ncclComm_t c, CUstream st);
ncclResult_t ncclSend(const void *s, size_t n, int t, int peer, ncclComm_t c, CUstream st);
ncclResult_t ncclRecv(void *r, size_t n, int t, int peer, ncclComm_t c, CUstream st);
ncclResult_t ncclGroupStart(void);
ncclResult_t ncclGroupEnd(void);

#define N 1000
#define CK(x) do { if ((x) != 0) { fprintf(stderr, "rank %d: %s failed at line %d\n", rank, #x, __LINE__); return 1; } } while (0)

static int expect(int rank, const char *what, const float *got, size_t n, float (*want)(size_t)) {
  for (size_t i = 0; i < n; i++)
    if (got[i] != want(i)) {
      fprintf(stderr, "rank %d: %s[%zu] is %g, not %g\n", rank, what, i, got[i], want(i));
      return 1;
    }
  return 0;
}
// Rank r's input element i: r + 1 + i / 1000 (exact in binary32 for these sizes).
static float in(int r, size_t i) { return (float)(r + 1) + (float)i / 1024.0f; }
static float sum(size_t i) { return in(0, i) + in(1, i); }
static float gathered(size_t i) { return in((int)(i / N), i % N); }
static float scattered1(size_t i) { return in(0, N + i) + in(1, N + i); }
static float scattered0(size_t i) { return in(0, i) + in(1, i); }
static float root1(size_t i) { return in(1, i); }
static float from0(size_t i) { return in(0, i); }
static float from1(size_t i) { return in(1, i); }

static int rankMain(int rank, ncclUniqueId id) {
  CUdevice dev;
  CUcontext ctx;
  CUstream st;
  CK(cuInit(0));
  CK(cuDeviceGet(&dev, 0));
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  CK(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING));
  ncclComm_t comm, half;
  CK(ncclCommInitRank(&comm, 2, id, rank));
  float host[2 * N], out[2 * N];
  for (size_t i = 0; i < 2 * N; i++) host[i] = in(rank, i);
  CUdeviceptr send, recv;
  CK(cuMemAlloc(&send, sizeof host));
  CK(cuMemAlloc(&recv, sizeof host));
  CK(cuMemcpyHtoD(send, host, sizeof host));
  CK(ncclAllReduce((void *)send, (void *)recv, N, ncclFloat32, ncclSum, comm, st));
  CK(cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(out, recv, N * sizeof(float)));
  if (expect(rank, "AllReduce", out, N, sum)) return 1;
  CK(ncclAllGather((void *)send, (void *)recv, N, ncclFloat32, comm, st));
  CK(cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(out, recv, 2 * N * sizeof(float)));
  if (expect(rank, "AllGather", out, 2 * N, gathered)) return 1;
  CK(ncclReduceScatter((void *)send, (void *)recv, N, ncclFloat32, ncclSum, comm, st));
  CK(cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(out, recv, N * sizeof(float)));
  if (expect(rank, "ReduceScatter", out, N, rank ? scattered1 : scattered0)) return 1;
  CK(ncclBroadcast((void *)send, (void *)recv, N, ncclFloat32, 1, comm, st));
  CK(cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(out, recv, N * sizeof(float)));
  if (expect(rank, "Broadcast", out, N, root1)) return 1;
  // Each rank sends its input to the other and receives the other's, in one group.
  CK(ncclGroupStart());
  CK(ncclSend((void *)send, N, ncclFloat32, 1 - rank, comm, st));
  CK(ncclRecv((void *)recv, N, ncclFloat32, 1 - rank, comm, st));
  CK(ncclGroupEnd());
  CK(cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(out, recv, N * sizeof(float)));
  if (expect(rank, "Recv", out, N, rank ? from0 : from1)) return 1;
  // A communicator split from the first (one color, ranks reversed by key): its AllReduce.
  CK(ncclCommSplit(comm, 0, 1 - rank, &half, NULL));
  CK(ncclAllReduce((void *)send, (void *)recv, N, ncclFloat32, ncclSum, half, st));
  CK(cuStreamSynchronize(st));
  CK(cuMemcpyDtoH(out, recv, N * sizeof(float)));
  if (expect(rank, "split AllReduce", out, N, sum)) return 1;
  // AllReduces on two streams at once, as XLA's async collective streams issue them: each stream's parts run beside
  // the other's, their staged inputs retired as both ranks read them.
  CUstream st2;
  CUdeviceptr recv2;
  CK(cuStreamCreate(&st2, CU_STREAM_NON_BLOCKING));
  CK(cuMemAlloc(&recv2, sizeof host));
  for (int i = 0; i < 4; i++) {
    CK(ncclAllReduce((void *)send, (void *)recv, N, ncclFloat32, ncclSum, comm, st));
    CK(ncclAllReduce((void *)send, (void *)recv2, N, ncclFloat32, ncclSum, comm, st2));
  }
  CK(cuStreamSynchronize(st));
  CK(cuStreamSynchronize(st2));
  CK(cuMemcpyDtoH(out, recv, N * sizeof(float)));
  if (expect(rank, "AllReduce on stream 1", out, N, sum)) return 1;
  CK(cuMemcpyDtoH(out, recv2, N * sizeof(float)));
  if (expect(rank, "AllReduce on stream 2", out, N, sum)) return 1;
  CK(ncclCommDestroy(half));
  CK(ncclCommDestroy(comm));
  return 0;
}

// Rank 0 aborts its communicator of the clique `id` at once; rank 1's AllReduce there must end, with an error.
static int abortMain(int rank, ncclUniqueId id) {
  CUdevice dev;
  CUcontext ctx;
  CUstream st;
  CK(cuInit(0));
  CK(cuDeviceGet(&dev, 0));
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  CK(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING));
  ncclComm_t comm;
  CK(ncclCommInitRank(&comm, 2, id, rank));
  if (rank == 0) return ncclCommAbort(comm) != 0;
  CUdeviceptr buf;
  CK(cuMemAlloc(&buf, N * sizeof(float)));
  CK(ncclAllReduce((void *)buf, (void *)buf, N, ncclFloat32, ncclSum, comm, st));
  CK(cuStreamSynchronize(st));
  ncclResult_t e = 0;
  CK(ncclCommGetAsyncError(comm, &e));
  if (e == 0) {
    fprintf(stderr, "rank 1: an AllReduce with an aborted peer succeeded\n");
    return 1;
  }
  CK(ncclCommDestroy(comm));
  return 0;
}

int main(void) {
  const char *dir = getenv("NVGPU_LEAN_NCCL_DIR");
  if (!dir) {
    fprintf(stderr, "NVGPU_LEAN_NCCL_DIR names the cliques' directory\n");
    return 2;
  }
  ncclUniqueId id;
  if (ncclGetUniqueId(&id) != 0) return 2;
  int bad = 0;
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1 && ncclGetUniqueId(&id) != 0) return 2;
    pid_t kids[2];
    for (int r = 0; r < 2; r++)
      if ((kids[r] = fork()) == 0) _exit(pass ? abortMain(r, id) : rankMain(r, id));
    for (int r = 0; r < 2; r++) {
      int st = 0;
      waitpid(kids[r], &st, 0);
      if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        fprintf(stderr, "%s: rank %d's process failed\n", pass ? "abort" : "collectives", r);
        bad = 1;
      }
    }
  }
  // Every clique's directory removed by its last rank out.
  DIR *d = opendir(dir);
  for (struct dirent *e; d && (e = readdir(d));)
    if (!strncmp(e->d_name, "nvgpu-lean-nccl-", 16)) {
      fprintf(stderr, "%s/%s left behind\n", dir, e->d_name);
      bad = 1;
    }
  if (d) closedir(d);
  if (!bad) printf("NCCL across processes: AllReduce, AllGather, ReduceScatter, Broadcast, send/recv, split, two streams: ok\n");
  return bad;
}
