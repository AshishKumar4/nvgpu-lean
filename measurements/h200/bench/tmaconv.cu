// What a TMA copy does to 4-byte floats under each 4-byte float tensor-map type (the driver documents no conversion):
// 64 crafted binary32 patterns (around TF32's rounding point, ties to an even and an odd kept bit, denormals, the
// largest finite value, infinities, NaNs) copied global -> shared by `cp.async.bulk.tensor.1d` under FLOAT32,
// FLOAT32_FTZ, TFLOAT32 and TFLOAT32_FTZ, and shared -> global the same way. Each line: the direction, the type, the
// input and what arrived, in hex.
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                    \
  do {                                                                                           \
    auto e_ = (x);                                                                               \
    if ((int)e_ != 0) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)e_); exit(1); } \
  } while (0)

constexpr int N = 64;

__global__ void load(const __grid_constant__ CUtensorMap map, uint32_t* out) {
  __shared__ alignas(128) uint32_t s[N];
  __shared__ alignas(8) uint64_t bar;
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s), ba = (uint32_t)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(ba));
    asm volatile("fence.mbarrier_init.release.cluster;");
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(ba), "r"(N * 4));
    asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];"
                 ::"r"(sa), "l"(&map), "r"(0), "r"(ba) : "memory");
    uint32_t done = 0;
    while (!done)
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(ba) : "memory");
    for (int i = 0; i < N; ++i) out[i] = s[i];
  }
}

__global__ void store(const __grid_constant__ CUtensorMap map, const uint32_t* in) {
  __shared__ alignas(128) uint32_t s[N];
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < N; ++i) s[i] = in[i];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("cp.async.bulk.tensor.1d.global.shared::cta.bulk_group [%0, {%1}], [%2];" ::"l"(&map), "r"(0), "r"(sa)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
}

int main() {
  CK(cuInit(0));
  CUdevice dev;
  CK(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  uint32_t in[N];
  int n = 0;
  // Around TF32's rounding point (its 10 explicit mantissa bits keep bit 13 and up): below, at and above a tie with
  // the kept bit even (0x1000) and odd (0x3000), for both signs; a carry into the exponent; denormals; the largest
  // finite value (RN to infinity); the smallest normal; infinities and NaNs (quiet with low payload, signalling).
  const uint32_t lows[] = {0x0000, 0x0001, 0x0FFF, 0x1000, 0x1001, 0x1FFF, 0x2000, 0x2FFF, 0x3000, 0x3001, 0x1800, 0x0800};
  for (uint32_t l : lows) in[n++] = 0x3F800000u | l;
  for (uint32_t l : lows) in[n++] = 0xBF800000u | l;
  const uint32_t more[] = {0x3FFFF000u, 0x3FFFEFFFu, 0x3FFFFFFFu, 0x00000001u, 0x00001000u, 0x00003000u, 0x007FFFFFu,
                           0x00400000u, 0x80000001u, 0x807FF000u, 0x00800000u, 0x00801000u, 0x00803000u, 0x7F7FFFFFu,
                           0x7F7FF000u, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00001u, 0x7F800001u, 0x7FBFFFFFu,
                           0xFFC01234u, 0x00000000u, 0x80000000u, 0x4049C001u, 0x4049D000u, 0x4049F000u, 0x3EAAAAABu,
                           0x3DCCCCCDu, 0x3F7FF000u, 0x3F7FFFFFu, 0x40001000u, 0x40003000u, 0x40002FFFu, 0x3F801800u,
                           0x3F802800u, 0xC0001000u, 0xC0003000u, 0x7F000000u, 0x00FFFFFFu};
  for (uint32_t v : more) if (n < N) in[n++] = v;
  while (n < N) in[n] = 0x3F800000u | (uint32_t)n, ++n;
  CUdeviceptr src, dst;
  CK(cuMemAlloc(&src, N * 4));
  CK(cuMemAlloc(&dst, N * 4));
  uint32_t* din;
  CK(cudaMalloc(&din, N * 4));
  CK(cudaMemcpy(din, in, N * 4, cudaMemcpyHostToDevice));
  const struct { CUtensorMapDataType t; const char* name; } types[] = {
      {CU_TENSOR_MAP_DATA_TYPE_FLOAT32, "FLOAT32"},
      {CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ, "FLOAT32_FTZ"},
      {CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, "TFLOAT32"},
      {CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ, "TFLOAT32_FTZ"}};
  for (const auto& ty : types)
    for (int dir = 0; dir < 2; ++dir) {
      CUtensorMap map;
      cuuint64_t dims[1] = {N};
      cuuint64_t strides[1] = {N * 4};
      cuuint32_t box[1] = {N}, es[1] = {1};
      CK(cuMemcpyHtoD(src, in, N * 4));
      CK(cuMemsetD32(dst, 0xDEADBEEFu, N));
      CK(cuTensorMapEncodeTiled(&map, ty.t, 1, (void*)(dir == 0 ? src : dst), dims, strides, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      if (dir == 0) load<<<1, 32>>>(map, (uint32_t*)dst);
      else store<<<1, 32>>>(map, din);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      uint32_t got[N];
      CK(cuMemcpyDtoH(got, dst, N * 4));
      for (int i = 0; i < N; ++i)
        printf("%s %s %08x %08x%s\n", dir == 0 ? "load" : "store", ty.name, in[i], got[i], got[i] != in[i] ? " *" : "");
    }
  return 0;
}
