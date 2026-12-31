// GemmNeon's sm_103a K=96 NVFP4 GEMM fixtures (a check, not a timing): DIR holds kernel.cubin (ptxas 13.4 of
// Rime's emitter; the pair's, its kernel.ptx assembled by tools/cudadev/check.sh), the operands (a.bin, b.bin: E2M1 two to a byte, K-major rows; sfa.bin, sfb.bin: UE4M3 a factor
// every 16 elements, row-major) and the references (ref_f32.bin: Rime's model, ref_f64.bin: binary64). The kernel is
// launched as launch.json says, its arguments from the command line:
//   k96check DIR M N K GRID CLUSTER SMEM ROWS_A ROWS_B
// (ROWS_A/ROWS_B: the operands' rows, M and N). Prints how many outputs equal the f32 reference bit for bit, and the
// largest error against binary64 relative to the output's largest magnitude; exits 1 past 1e-5.
#include <cuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x)                                                                    \
  do {                                                                           \
    CUresult e_ = (x);                                                           \
    if (e_ != CUDA_SUCCESS) {                                                    \
      const char *s_ = "";                                                       \
      cuGetErrorString(e_, &s_);                                                 \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_);             \
      exit(2);                                                                   \
    }                                                                            \
  } while (0)

static void *slurp(const char *dir, const char *name, size_t *n) {
  char path[1024];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
  fseek(f, 0, SEEK_END);
  *n = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  void *p = malloc(*n ? *n : 1);
  if (fread(p, 1, *n, f) != *n) { fprintf(stderr, "short read %s\n", path); exit(2); }
  fclose(f);
  return p;
}

static CUdeviceptr upload(const char *dir, const char *name, size_t *n) {
  void *h = slurp(dir, name, n);
  CUdeviceptr d;
  CK(cuMemAlloc(&d, *n));
  CK(cuMemcpyHtoD(d, h, *n));
  free(h);
  return d;
}

// A rank-2 tensor map over `rows` rows of `kBytes` bytes, a 128 × 128 box, 128-byte swizzling (launch.json's).
static CUtensorMap tmap(CUdeviceptr p, unsigned kBytes, unsigned rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {kBytes, rows}, strides[1] = {kBytes};
  cuuint32_t box[2] = {128, 128}, es[2] = {1, 1};
  CK(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *)p, dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}

int main(int argc, char **argv) {
  if (argc != 10) { fprintf(stderr, "k96check DIR M N K GRID CLUSTER SMEM ROWS_A ROWS_B\n"); return 2; }
  const char *dir = argv[1];
  unsigned M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]), grid = atoi(argv[5]),
           cluster = atoi(argv[6]), smem = atoi(argv[7]), rowsA = atoi(argv[8]), rowsB = atoi(argv[9]);
  CK(cuInit(0));
  CUdevice dev;
  CK(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  size_t n;
  void *cubin = slurp(dir, "kernel.cubin", &n);
  CUmodule mod;
  CK(cuModuleLoadData(&mod, cubin));
  CUfunction fn;
  CK(cuModuleGetFunction(&fn, mod, "rime_gemm_s4_e2m1_f32_plain_nvfp4_persist_sm_103a"));
  CK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
  size_t na, nb, nsa, nsb;
  CUdeviceptr a = upload(dir, "a.bin", &na), b = upload(dir, "b.bin", &nb), sfa = upload(dir, "sfa.bin", &nsa),
              sfb = upload(dir, "sfb.bin", &nsb), out;
  CK(cuMemAlloc(&out, (size_t)M * N * 4));
  CK(cuMemsetD8(out, 0, (size_t)M * N * 4));
  CUtensorMap ta = tmap(a, K / 2, rowsA), tb = tmap(b, K / 2, rowsB);
  void *args[] = {&ta, &tb, &sfa, &sfb, &out, &M, &N, &K};
  CUlaunchAttribute at = {.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION};
  at.value.clusterDim.x = cluster, at.value.clusterDim.y = 1, at.value.clusterDim.z = 1;
  CUlaunchConfig lc = {.gridDimX = grid, .gridDimY = 1, .gridDimZ = 1, .blockDimX = 256, .blockDimY = 1,
                       .blockDimZ = 1, .sharedMemBytes = smem, .hStream = 0, .attrs = &at, .numAttrs = 1};
  CK(cuLaunchKernelEx(&lc, fn, args, NULL));
  CK(cuCtxSynchronize());
  float *got = malloc((size_t)M * N * 4);
  CK(cuMemcpyDtoH(got, out, (size_t)M * N * 4));
  size_t n32, n64;
  float *r32 = slurp(dir, "ref_f32.bin", &n32);
  double *r64 = slurp(dir, "ref_f64.bin", &n64);
  size_t same = 0, cnt = (size_t)M * N;
  double big = 0, worst = 0;
  for (size_t i = 0; i < cnt; i++) {
    same += !memcmp(&got[i], &r32[i], 4);
    if (fabs(r64[i]) > big) big = fabs(r64[i]);
  }
  for (size_t i = 0; i < cnt; i++) {
    double e = fabs((double)got[i] - r64[i]) / (big > 0 ? big : 1);
    if (e > worst) worst = e;
  }
  printf("k96check %s: %zu of %zu equal to the f32 reference, largest error %.3g of the largest |out| %.6g\n", dir,
         same, cnt, worst, big);
  return worst > 1e-5;
}
