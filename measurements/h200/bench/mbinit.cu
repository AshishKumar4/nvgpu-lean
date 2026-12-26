// Whether an mbarrier's init must be published to the async proxy before bulk copies complete on it (Rime's TF32
// attention backward hung on an H100 until fence.mbarrier_init followed the init). Thread 0 initialises the
// barrier for one arrival; then, by variant, nothing (none), thread 0 fence.proxy.async.shared::cta (proxy0, the
// CUDA Programming Guide's TMA example), every thread fence.proxy.async.shared::cta (proxyall, Rime's), or thread 0
// fence.mbarrier_init.release.cluster (initfence); __syncthreads; thread 0 expect_tx 16384 bytes and four 4096-byte
// bulk copies completing on it; every thread waits on the phase with a budget of 2^26 cycles. Each line: the variant,
// the CTAs, the CTAs over 20 launches whose wait ran out, and those whose data came back wrong.
// kind=tensor (sm_90 on): Rime's attention backward's prologue. In 58 KB of dynamic shared memory, 1024-aligned,
// barriers at +0 (KV), +64 and +72 (Q stages); thread 0 initialises the first two, warp 0 the third (every lane);
// by variant nothing, every thread fence.proxy.async.shared::cta, or that and thread 0 fence.mbarrier_init after its
// inits; __syncthreads; thread 0 expect_tx 16384 on KV and four 32 x 32 TF32 boxes (SWIZZLE_128B) from K and V,
// [64, 32] fp32 tensors, at +0x400.. +0x3400, then expect_tx 16384 on Q stage 0 and four boxes from Q and dO at
// +0x4400.. +0x7400; every thread waits on KV, then on Q stage 0, each with the budget.
#include "common.cuh"
#include <cuda.h>

__global__ void mbinit(const float* src, int variant, int* out) {
  __shared__ __align__(128) float buf[4096];
  __shared__ __align__(8) unsigned long long bar;
  const unsigned b = smem_addr(&bar);
  if (threadIdx.x == 0) {
    mbar_init(b, 1);
    if (variant == 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (variant == 3) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (variant == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    mbar_expect_tx(b, 16384);
    for (int i = 0; i < 4; ++i) bulk_g2s(smem_addr(buf + i * 1024), src + i * 1024, 4096, b);
  }
  const u64 t0 = clk();
  unsigned done = 0;
  while (!done && clk() - t0 < (1ull << 26))
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(b) : "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    int wrong = 0;
    if (done)
      for (int i = 0; i < 4096; ++i) wrong |= buf[i] != (float)i;
    out[blockIdx.x] = !done ? 1 : wrong ? 2 : 0;
  }
}

__device__ __forceinline__ void tile2d(unsigned dst, const CUtensorMap* m, int x, int y, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(m), "r"(x), "r"(y), "r"(bar) : "memory");
}

__device__ __forceinline__ unsigned waitBudget(unsigned b) {
  const u64 t0 = clk();
  unsigned done = 0;
  while (!done && clk() - t0 < (1ull << 26))
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(b) : "memory");
  return done;
}

__global__ void rimeinit(const __grid_constant__ CUtensorMap k, const __grid_constant__ CUtensorMap v,
                         const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap d, int variant,
                         int* out) {
  extern __shared__ unsigned char dyn[];
  const unsigned base = (smem_addr(dyn) + 1023) & ~1023u;
  const unsigned kv = base, q0 = base + 64, q1 = base + 72;
  if (threadIdx.x == 0) {
    mbar_init(kv, 1);
    mbar_init(q0, 1);
  }
  if (threadIdx.x < 32) mbar_init(q1, 1);
  if (threadIdx.x == 0 && variant == 2) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (variant >= 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    mbar_expect_tx(kv, 16384);
    tile2d(base + 0x400, &k, 0, 0, kv);
    tile2d(base + 0x1400, &k, 32, 0, kv);
    tile2d(base + 0x2400, &v, 0, 0, kv);
    tile2d(base + 0x3400, &v, 32, 0, kv);
    mbar_expect_tx(q0, 16384);
    tile2d(base + 0x4400, &q, 0, 0, q0);
    tile2d(base + 0x5400, &q, 32, 0, q0);
    tile2d(base + 0x6400, &d, 0, 0, q0);
    tile2d(base + 0x7400, &d, 32, 0, q0);
  }
  const unsigned a = waitBudget(kv);
  const unsigned b = a ? waitBudget(q0) : 0;
  __syncthreads();
  if (threadIdx.x == 0) out[blockIdx.x] = !a ? 1 : !b ? 3 : 0;
}

typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static void tensorCases(int sms, int* out) {
  void* fn = nullptr; cudaDriverEntryPointQueryResult qr;
  CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &qr));
  CUtensorMap m[4];
  for (int i = 0; i < 4; ++i) {
    float* t; CK(cudaMalloc(&t, 64 * 32 * sizeof(float))); CK(cudaMemset(t, 0, 64 * 32 * sizeof(float)));
    cuuint64_t dims[2] = {64, 32}, strides[1] = {256};
    cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
    CUresult e = ((Encode)fn)(&m[i], CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, 2, t, dims, strides, box, es,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (e) { printf("encode %d\n", (int)e); exit(1); }
  }
  const int smem = 58368 + 1024;
  CK(cudaFuncSetAttribute(rimeinit, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const char* names[] = {"none", "proxyall", "initfence"};
  for (int v = 0; v < 3; ++v)
    for (int ctas : {1, 32, sms}) {
      int stuck = 0, stuckq = 0;
      for (int rep = 0; rep < 20; ++rep) {
        CK(cudaMemset(out, 0, 4 * sms * sizeof(int)));
        rimeinit<<<ctas, 128, smem>>>(m[0], m[1], m[2], m[3], v, out);
        CK(cudaDeviceSynchronize());
        std::vector<int> r(ctas);
        CK(cudaMemcpy(r.data(), out, ctas * sizeof(int), cudaMemcpyDeviceToHost));
        for (int x : r) { stuck += x == 1; stuckq += x == 3; }
      }
      printf("mbinit kind=tensor variant=%s ctas=%d stuck=%d stuck_q=%d\n", names[v], ctas, stuck, stuckq);
      fflush(stdout);
    }
}

int main() {
  float* src; int* out;
  CK(cudaMalloc(&src, 4096 * sizeof(float)));
  std::vector<float> h(4096);
  for (int i = 0; i < 4096; ++i) h[i] = (float)i;
  CK(cudaMemcpy(src, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaMalloc(&out, 4 * sms * sizeof(int)));
  const char* names[] = {"none", "proxy0", "proxyall", "initfence"};
  for (int v = 0; v < 4; ++v)
    for (int ctas : {1, sms, 4 * sms}) {
      int stuck = 0, wrong = 0;
      for (int rep = 0; rep < 20; ++rep) {
        CK(cudaMemset(out, 0, 4 * sms * sizeof(int)));
        mbinit<<<ctas, 128>>>(src, v, out);
        CK(cudaDeviceSynchronize());
        std::vector<int> r(ctas);
        CK(cudaMemcpy(r.data(), out, ctas * sizeof(int), cudaMemcpyDeviceToHost));
        for (int x : r) { stuck += x == 1; wrong += x == 2; }
      }
      printf("mbinit variant=%s ctas=%d stuck=%d wrong=%d\n", names[v], ctas, stuck, wrong);
      fflush(stdout);
    }
  tensorCases(sms, out);
  return 0;
}
