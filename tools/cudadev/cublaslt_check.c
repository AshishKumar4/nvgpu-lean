// cuBLASLt on the CUDA device (the emulated one, or a GPU): for each case named on the command line, its
// heuristic's algorithms and the product run with the first, compared with the host's in double.
//   cublaslt_check CASE...   (f32, f64, tf32, bf16 — bfloat16 inputs, float32 outputs —: column-major
//                             64 x 64 x 64; f64-batch: 1 x 1 x 16, eight of them)
// The inputs are eighths and quarters, exact in bfloat16 and TF32, so every product sums exactly as the host's
// does: a case agrees when every output equals the host's. Exit 0 when every case agrees; the first that does
// not stops the run (a failed launch leaves the device failed), with its status.
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const char *name;
  cudaDataType in, out;
  cublasComputeType_t compute;
  int m, n, k, batch;
} Case;

static const Case cases[] = {
  {"f32", CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 64, 64, 64, 1},
  {"f64", CUDA_R_64F, CUDA_R_64F, CUBLAS_COMPUTE_64F, 64, 64, 64, 1},
  {"f64-batch", CUDA_R_64F, CUDA_R_64F, CUBLAS_COMPUTE_64F, 1, 1, 16, 8},
  {"tf32", CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, 64, 64, 64, 1},
  {"bf16", CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, 64, 64, 64, 1},
};

static size_t bytesOf(cudaDataType t) { return t == CUDA_R_64F ? 8 : t == CUDA_R_32F ? 4 : 2; }

// `v` as `t` at `p[i]` (v exact in every type here).
static void put(void *p, size_t i, cudaDataType t, double v) {
  float f = (float)v;
  uint32_t u;
  memcpy(&u, &f, 4);
  if (t == CUDA_R_64F) ((double *)p)[i] = v;
  else if (t == CUDA_R_32F) ((float *)p)[i] = f;
  else ((uint16_t *)p)[i] = (uint16_t)(u >> 16);
}

static double get(const void *p, size_t i, cudaDataType t) {
  return t == CUDA_R_64F ? ((const double *)p)[i] : ((const float *)p)[i];
}

static int run(cublasLtHandle_t h, const Case *c) {
  int m = c->m, n = c->n, k = c->k, batch = c->batch;
  size_t ei = bytesOf(c->in), eo = bytesOf(c->out);
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, d;
  cublasLtMatmulPreference_t p;
  cublasLtMatmulDescCreate(&op, c->compute, c->out);
  cublasLtMatrixLayoutCreate(&a, c->in, m, k, m);
  cublasLtMatrixLayoutCreate(&b, c->in, k, n, k);
  cublasLtMatrixLayoutCreate(&d, c->out, m, n, m);
  long long sa = (long long)m * k, sb = (long long)k * n, sd = (long long)m * n;
  if (batch > 1) {
    cublasLtMatrixLayout_t ls[3] = {a, b, d};
    long long ss[3] = {sa, sb, sd};
    for (int i = 0; i < 3; i++) {
      cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof batch);
      cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &ss[i], sizeof ss[i]);
    }
  }
  size_t ws = 32 << 20;
  cublasLtMatmulPreferenceCreate(&p);
  cublasLtMatmulPreferenceSetAttribute(p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws);
  cublasLtMatmulHeuristicResult_t r[8];
  int found = 0;
  cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(h, op, a, b, d, d, p, 8, r, &found);
  printf("%s: heuristic %s, %d algorithms\n", c->name, cublasLtGetStatusString(s), found);
  if (s || !found) return 1;

  size_t na = sa * batch, nb = sb * batch, nd = sd * batch;
  double *A = malloc(na * 8), *B = malloc(nb * 8), *D = malloc(nd * 8);
  char *ha = malloc(na * ei), *hb = malloc(nb * ei), *hd = malloc(nd * eo);
  for (size_t i = 0; i < na; i++) put(ha, i, c->in, A[i] = (double)((int)(i * 7 % 17) - 8) / 8);
  for (size_t i = 0; i < nb; i++) put(hb, i, c->in, B[i] = (double)((int)(i * 5 % 13) - 6) / 4);
  for (int q = 0; q < batch; q++)
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++) {
        double v = 0;
        for (int l = 0; l < k; l++) v += A[q * sa + l * m + i] * B[q * sb + j * k + l];
        D[q * sd + j * m + i] = v;
      }
  void *da, *db, *dd, *w;
  cudaMalloc(&da, na * ei); cudaMalloc(&db, nb * ei); cudaMalloc(&dd, nd * eo); cudaMalloc(&w, ws);
  cudaMemcpy(da, ha, na * ei, cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb, nb * ei, cudaMemcpyHostToDevice);
  cudaMemset(dd, 0, nd * eo);
  float one32 = 1, zero32 = 0;
  double one64 = 1, zero64 = 0;
  const void *alpha = eo == 4 ? (const void *)&one32 : (const void *)&one64;
  const void *beta = eo == 4 ? (const void *)&zero32 : (const void *)&zero64;
  s = cublasLtMatmul(h, op, alpha, da, a, db, b, beta, dd, d, dd, d, &r[0].algo, w, ws, 0);
  cudaError_t e = cudaDeviceSynchronize();
  if (s || e) {
    printf("%s: matmul %s, synchronize %s\n", c->name, cublasLtGetStatusString(s), cudaGetErrorName(e));
    return 1;
  }
  cudaMemcpy(hd, dd, nd * eo, cudaMemcpyDeviceToHost);
  size_t off = 0;
  for (size_t i = 0; i < nd; i++)
    if (get(hd, i, c->out) != D[i]) off++;
  printf("%s: %zu of %zu outputs differ from the host's\n", c->name, off, nd);
  return off != 0;
}

int main(int argc, char **argv) {
  cublasLtHandle_t h;
  cublasStatus_t s = cublasLtCreate(&h);
  printf("cuBLASLt %zu (CUDA runtime %zu): create %s\n", cublasLtGetVersion(), cublasLtGetCudartVersion(),
         cublasLtGetStatusString(s));
  if (s) return 1;
  for (int i = 1; i < argc; i++) {
    const Case *c = NULL;
    for (size_t j = 0; j < sizeof cases / sizeof cases[0]; j++)
      if (!strcmp(argv[i], cases[j].name)) c = &cases[j];
    if (!c) { fprintf(stderr, "no case %s\n", argv[i]); return 2; }
    if (run(h, c)) return 1;
  }
  return 0;
}
